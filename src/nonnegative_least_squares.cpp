// nonnegative_least_squares.cpp
//
// Least squares with slopes of zero or more.
//
// nonNegativeSlopes() centres and scales the data, computes the sums of
// products of the features, which are then correlations, and passes them to
// solveNonNegative(). That function keeps a set of free features, whose slopes
// may be positive, and holds all other slopes at zero. It repeatedly frees the
// feature along which the error falls fastest and solves the ordinary least
// squares problem of the free features. When that solution has a negative
// slope, the function moves from the current slopes towards it until the first
// slope reaches zero, holds that feature at zero and solves again. It ends when
// the error falls along no feature that is held at zero.
//
// The slopes are never negative, also when the search is cut off by its limit
// on the number of steps.

#include <algorithm>
#include <cmath>
#include "nonnegative_least_squares.h"

// A slope along which the error falls by less than this is left at zero, and a
// feature whose share of its own variance outside the free features is
// smaller than this counts as a combination of them. Both are on the scale of
// correlations.
static const double TOLERANCE = 1e-10;

/**
 * @brief Solve the ordinary least squares problem of some of the features by a Cholesky decomposition.
 *
 * @param gram The sums of products of all features, row by row.
 * @param cross The sums of products of all features with the response.
 * @param free The features that take part.
 * @param solution Receives one slope per feature that takes part.
 * @return False when a feature is a combination of the ones before it, in which case there is no solution.
 */
static bool solveFree(
    const std::vector<double> &gram,
    const std::vector<double> &cross,
    const std::vector<size_t> &free,
    std::vector<double> &solution) {

  const size_t p = cross.size();
  const size_t m = free.size();
  std::vector<double> lower(m * m, 0.0);
  solution.assign(m, 0.0);

  for (size_t i = 0; i < m; i++) {
    for (size_t j = 0; j <= i; j++) {
      double value = gram[free[i] * p + free[j]];
      for (size_t k = 0; k < j; k++) value -= lower[i * m + k] * lower[j * m + k];

      if (i == j) {
        if (value < TOLERANCE) return false;
        lower[i * m + i] = std::sqrt(value);
      } else {
        lower[i * m + j] = value / lower[j * m + j];
      }
    }
  }

  // Forward and backward substitution
  for (size_t i = 0; i < m; i++) {
    double value = cross[free[i]];
    for (size_t k = 0; k < i; k++) value -= lower[i * m + k] * solution[k];
    solution[i] = value / lower[i * m + i];
  }
  for (size_t i = m; i-- > 0;) {
    double value = solution[i];
    for (size_t k = i + 1; k < m; k++) value -= lower[k * m + i] * solution[k];
    solution[i] = value / lower[i * m + i];
  }

  return true;
}

std::vector<double> solveNonNegative(const std::vector<double> &gram, const std::vector<double> &cross) {

  const size_t p = cross.size();
  std::vector<double> slopes(p, 0.0);
  std::vector<bool> isFree(p, false);

  // Features that could not be freed since the last time the slopes changed
  std::vector<bool> refused(p, false);

  const size_t maxSteps = 30 * p + 30;
  for (size_t step = 0; step < maxSteps; step++) {

    // The feature along which the error falls fastest
    size_t entering = p;
    double steepest = TOLERANCE;
    for (size_t j = 0; j < p; j++) {
      if (isFree[j] || refused[j]) continue;
      double descent = cross[j];
      for (size_t k = 0; k < p; k++) descent -= gram[j * p + k] * slopes[k];
      if (descent > steepest) {
        steepest = descent;
        entering = j;
      }
    }
    if (entering == p) break;

    isFree[entering] = true;
    bool first = true;

    while (true) {
      std::vector<size_t> free;
      for (size_t j = 0; j < p; j++) {
        if (isFree[j]) free.push_back(j);
      }
      if (free.empty()) break;

      std::vector<double> solution;
      const bool solved = solveFree(gram, cross, free, solution);

      // In exact arithmetic the slope of the entering feature is positive.
      // When rounding says otherwise, the feature cannot help.
      bool useful = solved;
      if (solved && first) {
        for (size_t i = 0; i < free.size(); i++) {
          if (free[i] == entering && solution[i] <= 0.0) useful = false;
        }
      }
      if (!useful) {
        if (first) {
          isFree[entering] = false;
          refused[entering] = true;
        }
        break;
      }
      if (first) {
        refused.assign(p, false);
        first = false;
      }

      // The largest step towards the solution that keeps every slope at zero or more
      double share = 1.0;
      size_t blocking = p;
      for (size_t i = 0; i < free.size(); i++) {
        if (solution[i] > 0.0) continue;
        const double current = slopes[free[i]];
        const double reach = current > 0.0 ? current / (current - solution[i]) : 0.0;
        if (blocking == p || reach < share) {
          share = reach;
          blocking = free[i];
        }
      }

      if (blocking == p) {
        for (size_t i = 0; i < free.size(); i++) slopes[free[i]] = solution[i];
        break;
      }
      for (size_t i = 0; i < free.size(); i++) {
        const size_t j = free[i];
        slopes[j] += share * (solution[i] - slopes[j]);
        if (j == blocking || slopes[j] <= 0.0) {
          slopes[j] = 0.0;
          if (j == blocking || solution[i] <= 0.0) isFree[j] = false;
        }
      }
    }
  }

  return slopes;
}

double standardize(std::vector<double> &values) {

  const double n = static_cast<double>(values.size());
  double largest = 0.0;
  double mean = 0.0;
  for (const double value : values) {
    mean += value / n;
    largest = std::max(largest, std::fabs(value));
  }

  // Dividing by the largest deviation first keeps the squares from overflowing
  double widest = 0.0;
  for (double &value : values) {
    value -= mean;
    widest = std::max(widest, std::fabs(value));
  }
  // Deviations of the size of the rounding of the mean say nothing
  if (!R_FINITE(widest) || widest <= 1e-12 * largest) {
    values.assign(values.size(), 0.0);
    return 0.0;
  }

  double squares = 0.0;
  for (double &value : values) {
    value /= widest;
    squares += value * value;
  }
  const double length = std::sqrt(squares);
  for (double &value : values) value /= length;
  return widest * length;
}

std::vector<double> nonNegativeSlopes(const std::vector<std::vector<double>> &columns, const std::vector<double> &response) {

  const size_t p = columns.size();
  const size_t n = response.size();

  std::vector<double> y = response;
  const double scaleY = standardize(y);
  if (scaleY == 0.0) return std::vector<double>(p, 0.0);

  std::vector<std::vector<double>> x = columns;
  std::vector<double> scale(p);
  for (size_t j = 0; j < p; j++) scale[j] = standardize(x[j]);

  std::vector<double> gram(p * p, 0.0), cross(p, 0.0);
  for (size_t j = 0; j < p; j++) {
    for (size_t row = 0; row < n; row++) cross[j] += x[j][row] * y[row];
    for (size_t k = 0; k <= j; k++) {
      const double product = sumOfProducts(x[j], x[k]);
      gram[j * p + k] = product;
      gram[k * p + j] = product;
    }
  }

  std::vector<double> slopes = solveNonNegative(gram, cross);
  for (size_t j = 0; j < p; j++) {
    slopes[j] = scale[j] > 0.0 ? slopes[j] * (scaleY / scale[j]) : 0.0;
  }
  return slopes;
}

double sumOfProducts(const std::vector<double> &a, const std::vector<double> &b) {
  // Eight sums side by side, which the processor can work on at the same time
  const size_t n = a.size();
  const size_t width = 8;
  double sums[width] = {0.0};
  size_t i = 0;
  for (; i + width <= n; i += width) {
    for (size_t k = 0; k < width; k++) sums[k] += a[i + k] * b[i + k];
  }
  double total = 0.0;
  for (const double sum : sums) total += sum;
  for (; i < n; i++) total += a[i] * b[i];
  return total;
}

std::vector<std::vector<double>> columnsOf(const Rcpp::NumericMatrix &X) {
  std::vector<std::vector<double>> columns;
  for (int j = 0; j < X.ncol(); j++) {
    const Rcpp::NumericMatrix::ConstColumn column = X(Rcpp::_, j);
    columns.push_back(std::vector<double>(column.begin(), column.end()));
  }
  return columns;
}

// [[Rcpp::export]]
Rcpp::NumericVector nonNegativeFit(const Rcpp::NumericMatrix &X, const Rcpp::NumericVector &y) {

  if (X.nrow() != y.length()) {
    Rcpp::stop("y must have one element per row of X.");
  }
  return Rcpp::wrap(nonNegativeSlopes(columnsOf(X), std::vector<double>(y.begin(), y.end())));
}
