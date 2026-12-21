// utils.cpp
//
// Helper functions that every tree type shares.
//
// childFeatureSpaces() derives the feature spaces of the two children of a
// node from the split that was chosen for it. nodeColumns() describes the
// nodes of a finished tree as a named list of columns: structure, size, split
// and the bounds of every feature, with node numbers counted from 1 for the R
// side. A tree type adds its own columns to that list and passes it to
// asDataFrame(), which sets the data frame attributes. featureInfo() describes
// the type and the factor levels of every feature, so that the tree object on
// the R side carries them. printFeatureSpace() prints the bounds of a node for
// the verbose output.

#include <climits>
#include <cmath>
#include <set>
#include <string>
#include "utils.h"

void printFeatureSpace(const Node* node, const Rcpp::CharacterVector &colNames) {
  for (int i = 0; i < colNames.length(); i++) {

    FeatureSpace space = node->featureSpaces[i];

    Rcpp::Rcout << colNames[i] << "\t";

    Rcpp::Rcout << "min: ";
    if (space.isInfLeft) Rcpp::Rcout << "-INF, ";
    else Rcpp::Rcout << space.min << ", ";
    Rcpp::Rcout << "max: ";
    if (space.isInfRight) Rcpp::Rcout << "INF" << std::endl;
    else Rcpp::Rcout << space.max << std::endl;
  }
}

void childFeatureSpaces(
    const Node* parent,
    const SplitPoint &split,
    const Rcpp::DataFrame &X,
    std::vector<FeatureSpace> &left,
    std::vector<FeatureSpace> &right) {

  // Both children start from the corner elements of the parent node
  left = parent->featureSpaces;
  right = parent->featureSpaces;

  // The regions of the children of an oblique split are no boxes. They keep
  // the bounds of the parent.
  if (split.type == SplitPoint::Type::OBLIQUE) return;

  const size_t i = split.colIndex;

  if (split.type != SplitPoint::Type::FACTOR) {
    // Ordered column: rows below the split value go to the first child
    left[i].max = split.splitValue;
    left[i].isInfRight = false;

    right[i].min = split.splitValue;
    right[i].isInfLeft = false;
    return;
  }

  // Unordered factor: divide the levels that can occur in the parent
  const Rcpp::IntegerVector column = X[i];
  const Rcpp::CharacterVector levels = column.attr("levels");
  const size_t nLevels = levels.length();

  std::vector<bool> goesLeft(nLevels, false);
  for (size_t level : split.factorValues) {
    goesLeft[level] = true;
  }

  const std::vector<bool> &parentLevels = parent->featureSpaces[i].levels;
  left[i].levels.assign(nLevels, false);
  right[i].levels.assign(nLevels, false);

  for (size_t level = 0; level < nLevels; level++) {
    const bool inParent = parentLevels.empty() || parentLevels[level];
    left[i].levels[level] = inParent && goesLeft[level];
    right[i].levels[level] = inParent && !goesLeft[level];
  }
}

Rcpp::List nodeColumns(const Tree* tree, const Rcpp::DataFrame &X) {

  const size_t n = tree->nodes.size();
  const size_t nFeatures = X.ncol();
  const Rcpp::CharacterVector colNames = X.names();

  Rcpp::IntegerVector node(n), parent(n), left(n), right(n), size(n);
  Rcpp::LogicalVector leaf(n);
  Rcpp::CharacterVector splitVar(n), splitLevels(n);
  Rcpp::NumericVector splitValue(n);

  // The level codes of an unordered factor split, counted from 1 as in R. The
  // elements of all other nodes stay NULL.
  Rcpp::List splitCodes(n);

  // The weights of an oblique split, named by feature. The elements of all
  // other nodes stay NULL.
  Rcpp::List splitWeights(n);

  for (size_t k = 0; k < n; k++) {
    const Node* nd = tree->nodes[k];

    // Node numbers are counted from 1 on the R side
    node[k] = nd->id + 1;
    parent[k] = nd->parent == nullptr ? NA_INTEGER : static_cast<int>(nd->parent->id + 1);
    leaf[k] = nd->isLeaf;
    size[k] = nd->size;

    splitVar[k] = NA_STRING;
    splitLevels[k] = NA_STRING;
    splitValue[k] = NA_REAL;
    left[k] = NA_INTEGER;
    right[k] = NA_INTEGER;

    if (!nd->isLeaf) {
      left[k] = nd->child1->id + 1;
      right[k] = nd->child2->id + 1;
      if (nd->split.type == SplitPoint::Type::OBLIQUE) {
        Rcpp::NumericVector weights(nd->split.obliqueWeights.begin(), nd->split.obliqueWeights.end());
        Rcpp::CharacterVector names(nd->split.obliqueCols.size());
        for (size_t j = 0; j < nd->split.obliqueCols.size(); j++) names[j] = colNames[nd->split.obliqueCols[j]];
        weights.names() = names;
        splitWeights[k] = weights;
        splitValue[k] = nd->split.splitValue;
        continue;
      }

      splitVar[k] = colNames[nd->split.colIndex];

      if (nd->split.type == SplitPoint::Type::FACTOR) {
        // An unordered factor has no split value. List the levels that go to the left child.
        const Rcpp::IntegerVector column = X[nd->split.colIndex];
        const Rcpp::CharacterVector levels = column.attr("levels");
        std::string joined;
        Rcpp::IntegerVector codes(nd->split.factorValues.size());
        for (size_t j = 0; j < nd->split.factorValues.size(); j++) {
          if (j > 0) joined += ",";
          joined += Rcpp::as<std::string>(levels[nd->split.factorValues[j]]);
          codes[j] = static_cast<int>(nd->split.factorValues[j] + 1);
        }
        splitLevels[k] = joined;
        splitCodes[k] = codes;
      } else {
        splitValue[k] = nd->split.splitValue;
      }
    }
  }

  Rcpp::List columns;
  columns["node"] = node;
  columns["parent"] = parent;
  columns["left"] = left;
  columns["right"] = right;
  columns["leaf"] = leaf;
  columns["n"] = size;
  columns["splitVar"] = splitVar;
  columns["splitValue"] = splitValue;
  columns["splitLevels"] = splitLevels;
  columns["splitCodes"] = splitCodes;
  if (hasObliqueSplit(tree)) columns["splitWeights"] = splitWeights;

  // The corner elements of every node: one lower and one upper bound per feature
  for (size_t i = 0; i < nFeatures; i++) {
    Rcpp::NumericVector lower(n), upper(n);

    for (size_t k = 0; k < n; k++) {
      const FeatureSpace &space = tree->nodes[k]->featureSpaces[i];
      lower[k] = space.isInfLeft ? R_NegInf : space.min;
      upper[k] = space.isInfRight ? R_PosInf : space.max;
    }

    const std::string name = Rcpp::as<std::string>(colNames[i]);
    columns[name + "_min"] = lower;
    columns[name + "_max"] = upper;
  }

  return columns;
}

bool hasObliqueSplit(const Tree* tree) {
  for (const Node* node : tree->nodes) {
    if (!node->isLeaf && node->split.type == SplitPoint::Type::OBLIQUE) return true;
  }
  return false;
}

Rcpp::List asDataFrame(Rcpp::List columns, const size_t nRows) {
  columns.attr("class") = "data.frame";
  columns.attr("row.names") = Rcpp::IntegerVector::create(NA_INTEGER, -static_cast<int>(nRows));
  return columns;
}

std::string affectedRows(const R_xlen_t affected, const R_xlen_t nRows, const bool allMissing) {
  const std::string rows = std::to_string(affected) + " of " + std::to_string(nRows) + " rows. ";
  if (!allMissing) return rows + "Remove or correct those rows first.";
  return rows + "Remove those rows first, for example with na.omit() on a data frame that holds both the features and the response.";
}

void checkFeatures(const Rcpp::DataFrame &X) {

  const R_xlen_t nFeatures = X.ncol();
  if (nFeatures == 0) return;
  const Rcpp::CharacterVector colNames = X.names();

  // The node table and the prediction find a feature by its name
  std::set<std::string> seen;
  for (R_xlen_t i = 0; i < nFeatures; i++) {
    const std::string name = Rcpp::as<std::string>(colNames[i]);
    if (!seen.insert(name).second) {
      Rcpp::stop("Every feature needs a name of its own, but '" + name + "' occurs more than once.");
    }
  }

  for (R_xlen_t i = 0; i < nFeatures; i++) {
    const SEXP column = X[i];
    const std::string name = "Feature '" + Rcpp::as<std::string>(colNames[i]) + "'";
    const int type = TYPEOF(column);
    const bool isFactor = Rf_isFactor(column);

    if (type != REALSXP && type != INTSXP && type != LGLSXP) {
      Rcpp::stop(name + " must be numeric, integer, logical or a factor. Convert a character column with factor().");
    }
    if (!isFactor && Rf_isObject(column)) {
      Rcpp::stop(name + " has a class that is not supported, such as a date. Convert it with as.numeric().");
    }

    const R_xlen_t n = Rf_xlength(column);
    R_xlen_t missing = 0;

    if (type == REALSXP) {
      const double* values = REAL(column);
      for (R_xlen_t row = 0; row < n; row++) {
        if (ISNAN(values[row])) missing++;
      }
    } else if (type == INTSXP) {
      const int* values = INTEGER(column);
      const int nLevels = isFactor ? Rf_length(Rf_getAttrib(column, R_LevelsSymbol)) : 0;
      for (R_xlen_t row = 0; row < n; row++) {
        if (values[row] == NA_INTEGER) {
          missing++;
        } else if (isFactor && (values[row] < 1 || values[row] > nLevels)) {
          Rcpp::stop(name + " is a factor with a level code outside its levels.");
        }
      }
    } else {
      const int* values = LOGICAL(column);
      for (R_xlen_t row = 0; row < n; row++) {
        if (values[row] == NA_LOGICAL) missing++;
      }
    }

    if (missing > 0) {
      Rcpp::stop(name + " has missing values, which are not supported, in " + affectedRows(missing, n, true));
    }
  }
}

size_t checkGrowArguments(
    const Rcpp::DataFrame &X,
    const R_xlen_t nResponses,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize) {

  if (nResponses != X.nrow()) {
    Rcpp::stop("y must have one element per row of X.");
  }
  if (X.nrow() < 1) {
    Rcpp::stop("X must have at least one row.");
  }
  if (monotoneCols.length() != X.ncol()) {
    Rcpp::stop("monotoneCols must have one element per column of X.");
  }
  if (Rcpp::is_true(Rcpp::any(Rcpp::is_na(monotoneCols)))) {
    Rcpp::stop("monotoneCols must not contain missing values.");
  }
  if (!R_FINITE(minLeafSize) || minLeafSize < 1 || minLeafSize > INT_MAX ||
      minLeafSize != std::floor(minLeafSize)) {
    Rcpp::stop("minLeafSize must be a whole number of at least 1.");
  }

  checkFeatures(X);

  return static_cast<size_t>(minLeafSize);
}

double checkStoppingRules(const Rcpp::RObject &maxDepth, const double minImprovement) {

  // NULL and infinity set no limit
  double depth = R_PosInf;
  if (!maxDepth.isNULL()) {
    const bool isNumber = (TYPEOF(maxDepth) == REALSXP || TYPEOF(maxDepth) == INTSXP) &&
      !Rf_isObject(maxDepth) && Rf_xlength(maxDepth) == 1;
    depth = isNumber ? Rcpp::as<double>(maxDepth) : NA_REAL;

    const bool whole = R_FINITE(depth) && depth == std::floor(depth);
    if (ISNAN(depth) || depth < 0 || (!whole && depth != R_PosInf)) {
      Rcpp::stop("maxDepth must be NULL, a whole number of at least 0, or Inf.");
    }
  }

  if (!R_FINITE(minImprovement) || minImprovement < 0 || minImprovement > 1) {
    Rcpp::stop("minImprovement must be a number from 0 to 1.");
  }

  return depth;
}

Rcpp::List featureInfo(const Rcpp::DataFrame &X) {

  const size_t nFeatures = X.ncol();
  Rcpp::List features(nFeatures);

  for (size_t i = 0; i < nFeatures; i++) {
    const SEXP column = X[i];

    std::string type;
    SEXP levels = R_NilValue;

    if (Rf_isFactor(column)) {
      // An ordered factor carries a declared order on its levels
      type = Rf_inherits(column, "ordered") ? "ordered" : "factor";
      levels = Rf_getAttrib(column, R_LevelsSymbol);
    } else if (TYPEOF(column) == INTSXP) {
      type = "integer";
    } else if (TYPEOF(column) == LGLSXP) {
      type = "logical";
    } else {
      type = "numeric";
    }

    features[i] = Rcpp::List::create(Rcpp::Named("type") = type, Rcpp::Named("levels") = levels);
  }

  features.names() = X.names();
  return features;
}
