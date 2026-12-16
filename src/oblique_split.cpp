// oblique_split.cpp
//
// The weights and the weighted sums of oblique splits, and the function that
// grows a tree with such splits for the R side.
//
// The direction of the split follows Al Sadawi and Feelders (2024): least
// squares with weights of zero or more on the rows of the node, after which
// the search over the weighted sum finds the split value.

#include <algorithm>
#include <cmath>
#include <numeric>
#include "oblique_split.h"
#include "nonnegative_least_squares.h"
#include "classification_tree.h"
#include "regression_tree.h"

std::vector<size_t> obliqueColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols) {
  std::vector<size_t> cols;
  for (R_xlen_t i = 0; i < X.ncol(); i++) {
    const SEXP column = X[i];
    const bool isNumber = TYPEOF(column) == REALSXP || (TYPEOF(column) == INTSXP && !Rf_isFactor(column));
    if (isNumber && monotoneCols[i]) cols.push_back(i);
  }
  return cols;
}

std::vector<double> numbersOf(const SEXP column, const std::vector<size_t> &rows) {
  std::vector<double> values(rows.size());
  if (TYPEOF(column) == REALSXP) {
    const double* x = REAL(column);
    for (size_t k = 0; k < rows.size(); k++) values[k] = x[rows[k]];
  } else {
    const int* x = INTEGER(column);
    for (size_t k = 0; k < rows.size(); k++) values[k] = static_cast<double>(x[rows[k]]);
  }
  return values;
}

std::vector<double> obliqueDirection(const std::vector<std::vector<double>> &columns, const std::vector<double> &response) {

  std::vector<double> weights = nonNegativeSlopes(columns, response);

  // The part of a feature in the sum: its weight times the range of its values
  std::vector<double> part(weights.size(), 0.0);
  double largestPart = 0.0;
  for (size_t j = 0; j < weights.size(); j++) {
    if (weights[j] == 0.0) continue;
    const auto range = std::minmax_element(columns[j].begin(), columns[j].end());
    part[j] = weights[j] * (*range.second - *range.first);
    largestPart = std::max(largestPart, part[j]);
  }

  double largest = 0.0;
  for (size_t j = 0; j < weights.size(); j++) {
    if (part[j] <= 1e-8 * largestPart) weights[j] = 0.0;
    largest = std::max(largest, weights[j]);
  }
  if (largest > 0.0) {
    for (double &weight : weights) weight /= largest;
  }
  return weights;
}

double obliqueScore(const std::vector<double> &weights, const std::vector<double> &values) {
  double score = 0.0;
  for (size_t j = 0; j < weights.size(); j++) {
    score += weights[j] * values[j];
  }
  return score;
}

// [[Rcpp::export]]
Rcpp::List growOblique(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const double rowsPerFeature = 10.0,
    const Rcpp::RObject &maxDepth = R_NilValue,
    const double minImprovement = 0.0) {

  const bool isNumber = (TYPEOF(y) == REALSXP || TYPEOF(y) == INTSXP) && !Rf_isObject(y);
  if (!Rf_isFactor(y) && !isNumber) {
    Rcpp::stop("y must be a factor or a numeric or integer vector.");
  }
  const size_t leafSize = checkGrowArguments(X, Rf_xlength(y), monotoneCols, minLeafSize);
  const double depth = checkStoppingRules(maxDepth, minImprovement);
  if (!R_FINITE(rowsPerFeature) || rowsPerFeature <= 0.0) {
    Rcpp::stop("rowsPerFeature must be a number above 0.");
  }

  std::vector<size_t> rows(X.nrow());
  std::iota(rows.begin(), rows.end(), 0);
  const SortedColumns sortedColumns(X, monotoneCols);

  if (isNumber) {
    return growRegressionTree(X, Rcpp::as<Rcpp::NumericVector>(y), rows, sortedColumns, monotoneCols, leafSize, false,
                              depth, minImprovement, std::vector<int>(), false, rowsPerFeature);
  }

  const Rcpp::IntegerVector labels(y);
  const R_xlen_t missing = Rcpp::sum(Rcpp::is_na(labels));
  if (missing > 0) {
    Rcpp::stop("y must not contain missing values. It has them in " + affectedRows(missing, labels.length(), true));
  }
  const Rcpp::CharacterVector classes = labels.attr("levels");
  checkFactorLevels(X, monotoneCols, classes.length());
  return growClassificationTree(X, labels, rows, sortedColumns, monotoneCols, leafSize, false, depth, minImprovement, rowsPerFeature);
}
