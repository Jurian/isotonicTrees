// oblique_split.cpp
//
// The weights and the weighted sums of oblique splits.
//
// The direction of the split follows Al Sadawi and Feelders (2024): least
// squares with weights of zero or more on the rows of the node, after which
// the search over the weighted sum finds the split value. For classes a
// proportional odds model gives a second direction.

#include <algorithm>
#include <cmath>
#include "oblique_split.h"
#include "nonnegative_least_squares.h"
#include "ordinal_slopes.h"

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

/**
 * @brief Turns slopes into the weights of an oblique split.
 *
 * The slopes are divided by the largest of them. A weight whose part of the
 * sum is negligible, less than one part in a hundred million of the largest
 * part, is set to zero.
 *
 * @param columns The features, one vector per feature.
 * @param weights One slope of zero or more per feature.
 * @return One weight per feature.
 */
static std::vector<double> scaledWeights(const std::vector<std::vector<double>> &columns, std::vector<double> weights) {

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

std::vector<std::vector<double>> obliqueDirections(
    const std::vector<std::vector<double>> &columns,
    const std::vector<double> &response,
    const ObliqueMethod method) {

  std::vector<std::vector<double>> directions;
  // Logistic regression starts from the least squares fit, so that is always made
  const std::vector<double> leastSquares = nonNegativeSlopes(columns, response);
  if (method != ObliqueMethod::LOGISTIC) {
    directions.push_back(scaledWeights(columns, leastSquares));
  }
  if (method != ObliqueMethod::LEAST_SQUARES) {
    directions.push_back(scaledWeights(columns, ProportionalOdds(columns, response, ORDINAL_RIDGE).fit(leastSquares, ORDINAL_DESCENT)));
  }
  return directions;
}

double obliqueScore(const std::vector<double> &weights, const std::vector<double> &values) {
  double score = 0.0;
  for (size_t j = 0; j < weights.size(); j++) {
    score += weights[j] * values[j];
  }
  return score;
}
