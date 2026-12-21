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
// the type and the factor levels of every feature. treeObject() assembles the
// tree object of the R side from all of these. printFeatureSpace() prints the
// bounds of a node for the verbose output.

#include <string>
#include "utils.h"
#include "leaf_order.h"

void printFeatureSpace(const Node* node, const Rcpp::CharacterVector &colNames) {
  for (int i = 0; i < colNames.length(); i++) {

    FeatureSpace space = node->featureSpaces[i];

    Rcpp::Rcout << colNames[i] << "\t";

    Rcpp::Rcout << "min: ";
    if (space.min == R_NegInf) Rcpp::Rcout << "-INF, ";
    else Rcpp::Rcout << space.min << ", ";
    Rcpp::Rcout << "max: ";
    if (space.max == R_PosInf) Rcpp::Rcout << "INF" << std::endl;
    else Rcpp::Rcout << space.max << std::endl;
  }
}

void childFeatureSpaces(
    const Node* parent,
    const Split &split,
    std::vector<FeatureSpace> &left,
    std::vector<FeatureSpace> &right) {

  // Both children start from the corner elements of the parent node
  left = parent->featureSpaces;
  right = parent->featureSpaces;

  // The regions of the children of an oblique split are no boxes, and a split
  // on an unordered factor divides its levels. They keep the bounds of the
  // parent.
  if (split.type == Split::Type::OBLIQUE || split.type == Split::Type::FACTOR) return;

  // Ordered column: rows below the split value go to the first child
  left[split.colIndex].max = split.splitValue;
  right[split.colIndex].min = split.splitValue;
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
  bool anyOblique = false;

  for (size_t k = 0; k < n; k++) {
    const Node* nd = tree->nodes[k].get();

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
        anyOblique = true;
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
  if (anyOblique) columns["splitWeights"] = splitWeights;

  // The corner elements of every node: one lower and one upper bound per feature
  for (size_t i = 0; i < nFeatures; i++) {
    Rcpp::NumericVector lower(n), upper(n);

    for (size_t k = 0; k < n; k++) {
      const FeatureSpace &space = tree->nodes[k]->featureSpaces[i];
      lower[k] = space.min;
      upper[k] = space.max;
    }

    const std::string name = Rcpp::as<std::string>(colNames[i]);
    columns[name + "_min"] = lower;
    columns[name + "_max"] = upper;
  }

  return columns;
}

Rcpp::List asDataFrame(Rcpp::List columns, const size_t nRows) {
  columns.attr("class") = "data.frame";
  columns.attr("row.names") = Rcpp::IntegerVector::create(NA_INTEGER, -static_cast<int>(nRows));
  return columns;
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

Rcpp::List treeObject(const Tree &tree, const Rcpp::List &columns, const TrainingData &data, const GrowSettings &settings) {

  const Rcpp::List nodes = asDataFrame(columns, tree.nodes.size());
  const Rcpp::List features = featureInfo(data.X);

  Rcpp::LogicalVector monotone = Rcpp::clone(data.monotoneCols);
  monotone.names() = data.X.names();

  Rcpp::List control = Rcpp::List::create(
    Rcpp::Named("minLeafSize") = static_cast<int>(settings.minLeafSize),
    Rcpp::Named("maxDepth") = settings.maxDepth,
    Rcpp::Named("minImprovement") = settings.minImprovement
  );
  // Kept so that the trees of a cross-validation are grown the same way
  if (settings.obliqueRowsPerFeature > 0.0) control["obliqueRowsPerFeature"] = settings.obliqueRowsPerFeature;
  if (settings.pinballSplits) control["criterion"] = "pinball";

  Rcpp::List result;
  result["type"] = data.regression ? "regression" : "classification";
  result["nodes"] = nodes;
  result["leafOrder"] = leafOrderFrame(nodes, features, data.monotoneCols);
  result["monotone"] = monotone;
  if (!data.regression) result["classes"] = data.classes;
  result["features"] = features;
  result["control"] = control;
  result.attr("class") = "isotonicTree";
  return result;
}
