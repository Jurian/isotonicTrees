// prediction.cpp
//
// Sends rows of new data down a finished tree.
//
// leafRowsOf() works on the tree object of the R side. It first prepares
// the walk: it locates the data of every feature, numbers the rows of the
// node table by their node number and stores, for every internal node, the
// column it is split on, the rows of its two children and, for a split on an
// unordered factor, the level codes that go to the first child, or the
// columns and weights of an oblique split. This
// preparation is proportional to the number of nodes and builds no Tree or
// Node objects. The function then walks every row of the new data from the
// root to a leaf and returns the row of the node table of that leaf. The
// cross-validation (cross_validation.h) calls it with the left-out rows of a
// fold and the data the tree was grown on.
//
// predictLeaves() walks all rows of new data and returns the node numbers of
// their leaves. It is called from predict.isotonicTree() in R, which checks
// the new data and brings it into the form that is expected here. The checks
// in this file guard against a tree object that was changed by hand.

#include "prediction.h"
#include "oblique_split.h"

// The data of one feature. Exactly one of the two pointers is set: `real` for
// a numeric column, `integer` for an integer, logical or factor column.
struct FeatureColumn {
  const double* real = nullptr;
  const int* integer = nullptr;
  int nLevels = 0;

  // The value of a row as a number
  double valueAt(const size_t row) const {
    return this->real != nullptr ? this->real[row] : static_cast<double>(this->integer[row]);
  }
};

std::vector<int> leafRowsOf(const Rcpp::List &tree, const Rcpp::List &newdata, const std::vector<size_t> &rows) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::List features = tree["features"];
  const Rcpp::CharacterVector featureNames = features.names();
  const size_t nFeatures = features.length();

  if (static_cast<size_t>(newdata.length()) != nFeatures) {
    Rcpp::stop("newdata must hold one vector per feature of the tree.");
  }

  // The data of every feature, and the position of every feature by name
  std::vector<FeatureColumn> columns(nFeatures);
  std::unordered_map<std::string, size_t> columnOf;

  // Every row must lie within the vectors
  size_t needed = 0;
  for (const size_t row : rows) {
    needed = std::max(needed, row + 1);
  }

  for (size_t i = 0; i < nFeatures; i++) {
    const SEXP column = newdata[i];

    if (static_cast<size_t>(Rf_xlength(column)) < needed) {
      Rcpp::stop("Every vector of newdata must hold the rows that are asked for.");
    }

    switch (TYPEOF(column)) {
    case REALSXP:
      columns[i].real = REAL(column);
      break;
    case INTSXP:
      columns[i].integer = INTEGER(column);
      if (Rf_isFactor(column)) columns[i].nLevels = Rf_length(Rf_getAttrib(column, R_LevelsSymbol));
      break;
    case LGLSXP:
      columns[i].integer = LOGICAL(column);
      break;
    default:
      Rcpp::stop("Unsupported column type in newdata.");
    }

    columnOf[Rcpp::as<std::string>(featureNames[i])] = i;
  }

  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::IntegerVector parent = nodes["parent"];
  const Rcpp::IntegerVector left = nodes["left"];
  const Rcpp::IntegerVector right = nodes["right"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const Rcpp::CharacterVector splitVar = nodes["splitVar"];
  const Rcpp::NumericVector splitValue = nodes["splitValue"];
  const Rcpp::List splitCodes = nodes["splitCodes"];
  const int nNodes = node.length();

  // Only a tree with oblique splits has this column
  const bool anyOblique = nodes.containsElementNamed("splitWeights");
  const Rcpp::List splitWeights = anyOblique ? Rcpp::List(nodes["splitWeights"]) : Rcpp::List(nNodes);

  // The row of the node table that holds each node number, and the root
  int largest = 0;
  for (int k = 0; k < nNodes; k++) {
    if (node[k] < 1) Rcpp::stop("The node table holds an invalid node number.");
    largest = std::max(largest, static_cast<int>(node[k]));
  }

  std::vector<int> rowOf(largest + 1, -1);
  int root = -1;
  for (int k = 0; k < nNodes; k++) {
    rowOf[node[k]] = k;
    if (parent[k] == NA_INTEGER) root = k;
  }

  if (root < 0) {
    Rcpp::stop("The node table has no root.");
  }

  // What the walk needs of every node. A leaf keeps -1 as its children.
  std::vector<int> leftRow(nNodes, -1), rightRow(nNodes, -1);
  std::vector<size_t> splitCol(nNodes, 0);
  std::vector<std::vector<bool>> leftCodes(nNodes);
  std::vector<std::vector<size_t>> obliqueCols(nNodes);
  std::vector<std::vector<double>> obliqueWeights(nNodes);

  for (int k = 0; k < nNodes; k++) {
    if (leaf[k]) continue;

    const bool known = left[k] >= 1 && left[k] <= largest && right[k] >= 1 && right[k] <= largest;
    if (!known || rowOf[left[k]] < 0 || rowOf[right[k]] < 0) {
      Rcpp::stop("The node table refers to a child that it does not hold.");
    }
    leftRow[k] = rowOf[left[k]];
    rightRow[k] = rowOf[right[k]];

    if (!Rf_isNull(splitWeights[k])) {
      const Rcpp::NumericVector weights(splitWeights[k]);
      const Rcpp::CharacterVector names = weights.names();
      for (R_xlen_t j = 0; j < weights.length(); j++) {
        const auto position = columnOf.find(Rcpp::as<std::string>(names[j]));
        if (position == columnOf.end()) {
          Rcpp::stop("The tree is split on a feature that it does not describe.");
        }
        obliqueCols[k].push_back(position->second);
        obliqueWeights[k].push_back(weights[j]);
      }
      continue;
    }

    const auto found = columnOf.find(Rcpp::as<std::string>(splitVar[k]));
    if (found == columnOf.end()) {
      Rcpp::stop("The tree is split on a feature that it does not describe.");
    }
    splitCol[k] = found->second;

    // An unordered factor split lists the level codes of its first child
    const SEXP codes = splitCodes[k];
    if (!Rf_isNull(codes)) {
      const FeatureColumn &column = columns[splitCol[k]];
      if (column.integer == nullptr || column.nLevels == 0) {
        Rcpp::stop("A split on the levels of a factor needs a factor in newdata.");
      }

      // Indexed by the level code, which counts from 1
      leftCodes[k].assign(column.nLevels + 1, false);
      const Rcpp::IntegerVector listed(codes);
      for (const int code : listed) {
        if (code >= 1 && code <= column.nLevels) leftCodes[k][code] = true;
      }
    }
  }

  std::vector<int> result(rows.size());
  std::vector<double> terms;

  for (size_t i = 0; i < rows.size(); i++) {

    if ((i & 65535) == 0) Rcpp::checkUserInterrupt();

    const size_t row = rows[i];

    int k = root;
    int steps = 0;

    while (leftRow[k] >= 0) {

      // A path in a tree visits every node at most once
      if (++steps > nNodes) {
        Rcpp::stop("The node table does not describe a tree.");
      }

      const FeatureColumn &column = columns[splitCol[k]];
      bool toLeft;

      if (!obliqueWeights[k].empty()) {
        terms.clear();
        for (const size_t i : obliqueCols[k]) terms.push_back(columns[i].valueAt(row));
        toLeft = goesLeft(obliqueScore(obliqueWeights[k], terms), splitValue[k]);
      } else if (!leftCodes[k].empty()) {
        const int code = column.integer[row];
        toLeft = code >= 1 && code <= column.nLevels && leftCodes[k][code];
      } else {
        toLeft = goesLeft(column.valueAt(row), splitValue[k]);
      }

      k = toLeft ? leftRow[k] : rightRow[k];
    }

    result[i] = k;
  }

  return result;
}

// [[Rcpp::export]]
Rcpp::IntegerVector predictLeaves(const Rcpp::List &tree, const Rcpp::List &newdata, const int nRows) {

  for (R_xlen_t i = 0; i < newdata.length(); i++) {
    if (Rf_xlength(newdata[i]) != nRows) {
      Rcpp::stop("Every vector of newdata must have nRows elements.");
    }
  }

  std::vector<size_t> rows(nRows);
  std::iota(rows.begin(), rows.end(), 0);
  const std::vector<int> leafRow = leafRowsOf(tree, newdata, rows);

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::IntegerVector node = nodes["node"];
  Rcpp::IntegerVector result(nRows);
  for (int row = 0; row < nRows; row++) {
    result[row] = node[leafRow[row]];
  }

  return result;
}
