// ordinal_slopes.cpp
//
// The proportional odds model with slopes of zero or more, by Newton steps.
//
// The loss is the negative log-likelihood, which is convex in the thresholds
// and the slopes together. A Newton step minimizes its second order
// approximation. The thresholds have no sign constraint, so they are eliminated
// from that problem first. What is left is a least squares problem in the
// slopes, with the rows weighted by the curvature of their loss, and
// solveNonNegative() solves it with slopes of zero or more.
//
// The curvature of a row in its score has a simple form. For a row of class k
// the loss is -log(F(upper) - F(lower)), with upper and lower the thresholds
// around the class minus the score. It equals
//
//   -log F(upper) - log(1 - F(lower)) - log(1 - exp(lower - upper)),
//
// and the last term holds only the two thresholds. The curvature is therefore
// F(upper)(1 - F(upper)) + F(lower)(1 - F(lower)).

#include <algorithm>
#include <cmath>
#include "ordinal_slopes.h"
#include "nonnegative_least_squares.h"


static const int MAX_STEPS = 25;

// The exponential function with an argument that keeps the result, and
// products with it, away from zero and infinity
static double boundedExp(const double value) {
  return std::exp(std::max(-300.0, std::min(300.0, value)));
}

ProportionalOdds::ProportionalOdds(
    const std::vector<std::vector<double>> &columns,
    const std::vector<double> &response,
    const double ridge)
    : nRows(response.size()), nFeatures(columns.size()), nThresholds(0), ridge(ridge), x(columns), scale(columns.size()), rowClass(response.size()) {

  for (size_t j = 0; j < this->nFeatures; j++) this->scale[j] = standardize(this->x[j]);

  std::vector<double> classes = response;
  std::sort(classes.begin(), classes.end());
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
  if (!classes.empty()) this->nThresholds = classes.size() - 1;

  this->classNumber = classes;
  this->classSize.assign(classes.size(), 0.0);
  for (size_t row = 0; row < this->nRows; row++) {
    this->rowClass[row] = std::lower_bound(classes.begin(), classes.end(), response[row]) - classes.begin();
    this->classSize[this->rowClass[row]]++;
  }
}

void ProportionalOdds::evaluate(State &state) const {

  state.upper.assign(this->nRows, 0.0);
  state.lower.assign(this->nRows, 0.0);
  state.fromBelow.assign(this->nRows, 0.0);
  state.gradient.assign(this->nRows, 0.0);

  // The part of the loss that depends on the distances between the thresholds
  state.loss = 0.0;
  for (size_t k = 1; k < this->nThresholds; k++) {
    const double gap = state.thresholds[k] - state.thresholds[k - 1];
    if (!(gap > 0.0)) {
      state.loss = R_PosInf;
      return;
    }
    state.loss -= this->classSize[k] * std::log(-std::expm1(-gap));
  }

  // The probabilities are multiplied, and a logarithm is taken only when the
  // product gets small, since that is much faster than one per row
  double product = 1.0;
  for (size_t row = 0; row < this->nRows; row++) {
    const size_t k = this->rowClass[row];
    if (k < this->nThresholds) {
      const double odds = boundedExp(state.scores[row] - state.thresholds[k]);
      const double below = 1.0 / (1.0 + odds);
      product *= below;
      state.upper[row] = below * below * odds;
      state.gradient[row] += below * odds;
    }
    if (product < 1e-150) {
      state.loss -= std::log(product);
      product = 1.0;
    }
    if (k > 0) {
      const double odds = boundedExp(state.thresholds[k - 1] - state.scores[row]);
      const double above = 1.0 / (1.0 + odds);
      product *= above;
      state.fromBelow[row] = above * odds;
      state.lower[row] = above * state.fromBelow[row];
      state.gradient[row] -= state.fromBelow[row];
    }
    if (product < 1e-150) {
      state.loss -= std::log(product);
      product = 1.0;
    }
  }
  state.loss -= std::log(product);

  for (const double slope : state.slopes) state.loss += 0.5 * this->ridge * slope * slope;
}

bool ProportionalOdds::newtonStep(const State &state, Step &step) const {

  const size_t p = this->nFeatures;
  const size_t m = this->nThresholds;

  // The derivatives in the thresholds. The matrix of second derivatives has
  // `diagonal` on its diagonal and `beside` next to it, and zeros elsewhere.
  std::vector<double> gradient(m, 0.0), diagonal(m, 0.0), beside(m, 0.0);
  for (size_t row = 0; row < this->nRows; row++) {
    const size_t k = this->rowClass[row];
    if (k < m) diagonal[k] += state.upper[row];
    if (k > 0) diagonal[k - 1] += state.lower[row];
    // A row between two thresholds pulls at both, a row of an outer class at one
    if (k == 0) {
      gradient[0] -= state.gradient[row];
    } else if (k == m) {
      gradient[m - 1] -= state.gradient[row];
    } else {
      gradient[k - 1] += state.fromBelow[row];
      gradient[k] -= state.gradient[row] + state.fromBelow[row];
    }
  }
  for (size_t k = 1; k < m; k++) {
    const double ratio = 1.0 / std::expm1(state.thresholds[k] - state.thresholds[k - 1]);
    const double pull = this->classSize[k] * ratio;
    gradient[k] -= pull;
    gradient[k - 1] += pull;
    diagonal[k] += pull * (1.0 + ratio);
    diagonal[k - 1] += pull * (1.0 + ratio);
    beside[k] = -pull * (1.0 + ratio);
  }

  // Elimination from the first threshold to the last
  for (size_t k = 0; k < m; k++) {
    if (k > 0) diagonal[k] -= beside[k] * beside[k] / diagonal[k - 1];
    if (!(diagonal[k] > 0.0)) return false;
  }
  const auto solveThresholds = [&](std::vector<double> values) {
    for (size_t k = 1; k < m; k++) values[k] -= beside[k] / diagonal[k - 1] * values[k - 1];
    for (size_t k = m; k-- > 0;) {
      if (k + 1 < m) values[k] -= beside[k + 1] * values[k + 1];
      values[k] /= diagonal[k];
    }
    return values;
  };

  // The derivatives in the slopes, and in a slope and a threshold together
  std::vector<double> slopeGradient(p, 0.0), curvature(p * p, 0.0);
  std::vector<std::vector<double>> mixed(p, std::vector<double>(m, 0.0)), solved(p);
  std::vector<double> weighted(this->nRows);
  for (size_t j = 0; j < p; j++) {
    const std::vector<double> &values = this->x[j];
    for (size_t row = 0; row < this->nRows; row++) {
      const size_t k = this->rowClass[row];
      slopeGradient[j] += state.gradient[row] * values[row];
      weighted[row] = (state.upper[row] + state.lower[row]) * values[row];
      if (k < m) mixed[j][k] -= state.upper[row] * values[row];
      if (k > 0) mixed[j][k - 1] -= state.lower[row] * values[row];
    }
    for (size_t i = 0; i <= j; i++) {
      const double sum = sumOfProducts(weighted, this->x[i]);
      curvature[j * p + i] = sum;
      curvature[i * p + j] = sum;
    }
    slopeGradient[j] += this->ridge * state.slopes[j];
    curvature[j * p + j] += this->ridge;
    solved[j] = solveThresholds(mixed[j]);
  }

  // What is left for the slopes once the thresholds follow them, scaled as
  // solveNonNegative() asks
  const std::vector<double> solvedGradient = solveThresholds(gradient);
  std::vector<double> cross(p), size(p);
  for (size_t j = 0; j < p; j++) {
    for (size_t i = 0; i < p; i++) {
      for (size_t k = 0; k < m; k++) curvature[j * p + i] -= mixed[j][k] * solved[i][k];
    }
    size[j] = std::sqrt(std::max(0.0, curvature[j * p + j]));
  }
  double largest = 0.0;
  for (size_t j = 0; j < p; j++) {
    cross[j] = -slopeGradient[j];
    for (size_t i = 0; i < p; i++) cross[j] += curvature[j * p + i] * state.slopes[i];
    for (size_t k = 0; k < m; k++) cross[j] += mixed[j][k] * solvedGradient[k];
    cross[j] = this->scale[j] > 0.0 && size[j] > 0.0 ? cross[j] / size[j] : 0.0;
    largest = std::max(largest, std::fabs(cross[j]));
  }
  std::vector<double> target(p, 0.0);
  if (largest > 0.0) {
    for (size_t j = 0; j < p; j++) {
      cross[j] /= largest;
      for (size_t i = 0; i < p; i++) {
        curvature[j * p + i] = size[j] > 0.0 && size[i] > 0.0 ? curvature[j * p + i] / (size[j] * size[i]) : 0.0;
      }
    }
    target = solveNonNegative(curvature, cross);
    for (size_t j = 0; j < p; j++) target[j] = size[j] > 0.0 ? target[j] * largest / size[j] : 0.0;
  }

  step.slopes.assign(p, 0.0);
  step.thresholds.assign(m, 0.0);
  step.descent = 0.0;
  for (size_t j = 0; j < p; j++) {
    step.slopes[j] = target[j] - state.slopes[j];
    step.descent -= slopeGradient[j] * step.slopes[j];
  }
  for (size_t k = 0; k < m; k++) {
    step.thresholds[k] = -solvedGradient[k];
    for (size_t j = 0; j < p; j++) step.thresholds[k] -= solved[j][k] * step.slopes[j];
    step.descent -= gradient[k] * step.thresholds[k];
  }
  return true;
}

bool ProportionalOdds::advance(State &state, const Step &step) const {

  std::vector<double> change(this->nRows, 0.0);
  for (size_t j = 0; j < this->nFeatures; j++) {
    if (step.slopes[j] == 0.0) continue;
    for (size_t row = 0; row < this->nRows; row++) change[row] += step.slopes[j] * this->x[j][row];
  }

  State next;
  double share = 1.0;
  for (int attempt = 0; attempt < 30; attempt++) {
    next.slopes = state.slopes;
    next.thresholds = state.thresholds;
    next.scores = state.scores;
    for (size_t j = 0; j < this->nFeatures; j++) next.slopes[j] = std::max(0.0, next.slopes[j] + share * step.slopes[j]);
    for (size_t k = 0; k < this->nThresholds; k++) next.thresholds[k] += share * step.thresholds[k];
    for (size_t row = 0; row < this->nRows; row++) next.scores[row] += share * change[row];
    this->evaluate(next);
    if (next.loss <= state.loss - 1e-4 * share * step.descent) {
      state = std::move(next);
      return true;
    }
    share /= 2.0;
  }
  return false;
}

ProportionalOdds::State ProportionalOdds::startFrom(const std::vector<double> &leastSquares) const {

  const size_t m = this->nThresholds;
  const double n = static_cast<double>(this->nRows);
  State state;
  state.slopes.assign(this->nFeatures, 0.0);
  state.scores.assign(this->nRows, 0.0);

  // Without slopes all rows of a class have the same derivatives. `pull` is the
  // fall of the loss when the score of a row of the class rises.
  std::vector<double> pull(m + 1);
  double curvature = 0.0, meanNumber = 0.0, meanPull = 0.0;
  double before = 0.0;
  for (size_t k = 0; k <= m; k++) {
    const double after = before + this->classSize[k];
    if (k < m) state.thresholds.push_back(std::log(after / (n - after)));
    pull[k] = (before + after) / n - 1.0;
    curvature += this->classSize[k] / n * (after * (n - after) + before * (n - before)) / (n * n);
    meanNumber += this->classSize[k] / n * this->classNumber[k];
    meanPull += this->classSize[k] / n * pull[k];
    before = after;
  }

  // A Newton step from zero fits the pull divided by the curvature. Least
  // squares has fitted the number of the class, so its slopes are multiplied
  // by the slope of the one on the other.
  double together = 0.0, spread = 0.0;
  for (size_t k = 0; k <= m; k++) {
    const double distance = this->classNumber[k] - meanNumber;
    together += this->classSize[k] * distance * (pull[k] - meanPull);
    spread += this->classSize[k] * distance * distance;
  }
  const double factor = together / spread / curvature;

  for (size_t j = 0; j < this->nFeatures; j++) {
    state.slopes[j] = factor * leastSquares[j] * this->scale[j];
    if (state.slopes[j] == 0.0) continue;
    for (size_t row = 0; row < this->nRows; row++) state.scores[row] += state.slopes[j] * this->x[j][row];
  }
  this->evaluate(state);
  return state;
}

std::vector<double> ProportionalOdds::fit(const std::vector<double> &leastSquares, const double smallDescent) {

  std::vector<double> slopes(this->nFeatures, 0.0);
  if (this->nThresholds == 0) return slopes;

  State state = this->startFrom(leastSquares);
  Step step;
  for (int i = 0; i < MAX_STEPS; i++) {
    if (!this->newtonStep(state, step) || !(step.descent > 0.0) || !this->advance(state, step)) break;
    if (step.descent < smallDescent * static_cast<double>(this->nRows)) break;
  }

  for (size_t j = 0; j < this->nFeatures; j++) {
    if (this->scale[j] > 0.0) slopes[j] = state.slopes[j] / this->scale[j];
  }
  return slopes;
}

// [[Rcpp::export]]
Rcpp::NumericVector ordinalFit(const Rcpp::NumericMatrix &X, const Rcpp::NumericVector &y, const double ridge = 1e-4, const double smallDescent = 1e-4) {

  if (X.nrow() != y.length()) {
    Rcpp::stop("y must have one element per row of X.");
  }
  const std::vector<std::vector<double>> columns = columnsOf(X);
  const std::vector<double> response(y.begin(), y.end());
  return Rcpp::wrap(ProportionalOdds(columns, response, ridge).fit(nonNegativeSlopes(columns, response), smallDescent));
}
