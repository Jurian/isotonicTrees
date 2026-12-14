// isotonic_quantiles.cpp
//
// Isotonic quantiles on a partial order: one value per element with the
// lowest total pinball loss, where the value of an element is at most that of
// every element that follows it.
//
// solveIsotonicQuantiles() divides the elements at the middle one of the
// distinct observed values with one maximum flow (isotonicLevelSet() of
// isotonic_regression.h) and solves the two parts on their own, as its
// documentation in isotonic_quantiles.h describes. A part needs no flow when
// the quantiles of its elements, each taken alone and moved into the range of
// values of the part, respect the pairs within it.
//
// isotonicQuantiles() makes the solver available in R, with the pairs counted
// from 1. It is internal and serves the tests.

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>
#include <Rcpp.h>
#include "isotonic_quantiles.h"
#include "isotonic_regression.h"

namespace {

/**
 * A part of the elements whose values lie in a range of the distinct
 * observed values, with the pairs between its elements.
 */
struct Part {
  std::vector<size_t> elements;                   // The elements of the part
  std::vector<std::pair<size_t, size_t>> pairs;   // The pairs with both elements in the part
  size_t first;                                   // The position of the lowest value of the range
  size_t last;                                    // The position of the highest value of the range
};

} // namespace

int quantilePercent(const double level) {
  const double hundredths = level * 100.0;
  const double rounded = std::floor(hundredths + 0.5);
  if (!R_FINITE(level) || std::fabs(hundredths - rounded) > 1e-8 || rounded < 1 || rounded > 99) {
    Rcpp::stop("A quantile level must be a multiple of 0.01 from 0.01 to 0.99.");
  }
  return static_cast<int>(rounded);
}

double lowerQuantile(const std::vector<double> &sorted, const int percent) {
  // The smallest count c with 100 * c >= percent * n
  const size_t n = sorted.size();
  const size_t count = (static_cast<size_t>(percent) * n + 99) / 100;
  return sorted[std::max<size_t>(count, 1) - 1];
}

double pinballLoss(const std::vector<double> &sorted, const double value, const int percent) {
  const double level = percent / 100.0;
  long double loss = 0.0;
  for (const double y : sorted) {
    loss += y >= value ? level * (static_cast<long double>(y) - value) : (1.0 - level) * (static_cast<long double>(value) - y);
  }
  return static_cast<double>(loss);
}

std::vector<double> solveIsotonicQuantiles(
    const std::vector<std::vector<double>> &observations,
    const std::vector<std::pair<size_t, size_t>> &pairs,
    const int percent) {

  const size_t n = observations.size();
  std::vector<double> fitted(n, 0.0);
  if (n == 0) return fitted;

  // The distinct observed values, in increasing order. Every fitted value is
  // one of them.
  std::vector<double> values;
  for (const std::vector<double> &group : observations) {
    values.insert(values.end(), group.begin(), group.end());
  }
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());

  // The quantile of every element taken alone
  std::vector<double> own(n);
  for (size_t i = 0; i < n; i++) {
    own[i] = lowerQuantile(observations[i], percent);
  }

  std::vector<Part> pending;
  {
    Part all;
    all.elements.resize(n);
    for (size_t i = 0; i < n; i++) all.elements[i] = i;
    all.pairs.reserve(pairs.size());
    for (const std::pair<size_t, size_t> &pair : pairs) {
      if (pair.first != pair.second) all.pairs.push_back(pair);
    }
    all.first = 0;
    all.last = values.size() - 1;
    pending.push_back(std::move(all));
  }

  std::vector<size_t> positionOf(n, 0);
  std::vector<double> surplus;
  std::vector<std::pair<size_t, size_t>> localPairs;

  while (!pending.empty()) {
    Rcpp::checkUserInterrupt();

    Part part = std::move(pending.back());
    pending.pop_back();

    // Every element alone takes its own quantile, moved into the range of
    // the part. When these values respect the pairs they are the solution.
    const double lowest = values[part.first];
    const double highest = values[part.last];
    for (const size_t i : part.elements) {
      fitted[i] = std::min(std::max(own[i], lowest), highest);
    }
    bool respected = true;
    for (const std::pair<size_t, size_t> &pair : part.pairs) {
      if (fitted[pair.first] > fitted[pair.second]) {
        respected = false;
        break;
      }
    }
    if (respected) continue;

    // The elements whose value is at most the middle value of the range. The
    // surplus of an element is the number of its observations up to that
    // value minus the level times the number of its observations, in
    // hundredths. With an element the set holds every element that precedes
    // it, so the pairs are passed in reverse.
    const size_t middle = part.first + (part.last - part.first) / 2;
    const double z = values[middle];

    surplus.resize(part.elements.size());
    for (size_t l = 0; l < part.elements.size(); l++) {
      const std::vector<double> &group = observations[part.elements[l]];
      positionOf[part.elements[l]] = l;
      const double upTo = static_cast<double>(std::upper_bound(group.begin(), group.end(), z) - group.begin());
      surplus[l] = 100.0 * upTo - static_cast<double>(percent) * static_cast<double>(group.size());
    }
    localPairs.clear();
    for (const std::pair<size_t, size_t> &pair : part.pairs) {
      localPairs.emplace_back(positionOf[pair.second], positionOf[pair.first]);
    }
    const std::vector<bool> upToMiddle = isotonicLevelSet(surplus, localPairs);

    Part lower, upper;
    lower.first = part.first;
    lower.last = middle;
    upper.first = middle + 1;
    upper.last = part.last;
    for (size_t l = 0; l < part.elements.size(); l++) {
      (upToMiddle[l] ? lower : upper).elements.push_back(part.elements[l]);
    }
    for (const std::pair<size_t, size_t> &pair : part.pairs) {
      const bool a = upToMiddle[positionOf[pair.first]];
      const bool b = upToMiddle[positionOf[pair.second]];
      if (a && b) {
        lower.pairs.push_back(pair);
      } else if (!a && !b) {
        upper.pairs.push_back(pair);
      }
    }

    // A range of one value gives that value to its elements, which the check
    // at the start of the loop finds. The values violate a pair of the part,
    // so the range holds at least two values and both ranges are valid.
    if (!lower.elements.empty()) pending.push_back(std::move(lower));
    if (!upper.elements.empty()) pending.push_back(std::move(upper));
  }

  return fitted;
}

// Internal: the isotonic quantiles of groups of observations, for the tests.
// `observations` is a list of numeric vectors, `pairs` a two-column matrix of
// positions counted from 1 in which the value of the first column is at most
// that of the second, and `level` a multiple of 0.01.
// [[Rcpp::export]]
Rcpp::NumericVector isotonicQuantiles(const Rcpp::List &observations, const Rcpp::IntegerMatrix &pairs, const double level) {

  const int percent = quantilePercent(level);
  const size_t n = observations.size();

  std::vector<std::vector<double>> groups(n);
  for (size_t i = 0; i < n; i++) {
    const Rcpp::NumericVector group = Rcpp::as<Rcpp::NumericVector>(observations[i]);
    if (group.length() < 1) Rcpp::stop("Every element must hold at least one observation.");
    for (const double y : group) {
      if (!R_FINITE(y)) Rcpp::stop("The observations must not contain missing or infinite values.");
    }
    groups[i].assign(group.begin(), group.end());
    std::sort(groups[i].begin(), groups[i].end());
  }

  if (pairs.ncol() != 2) Rcpp::stop("pairs must be a matrix with two columns.");
  std::vector<std::pair<size_t, size_t>> constraints;
  for (int p = 0; p < pairs.nrow(); p++) {
    const int a = pairs(p, 0), b = pairs(p, 1);
    if (a == NA_INTEGER || b == NA_INTEGER || a < 1 || b < 1 || a > static_cast<int>(n) || b > static_cast<int>(n)) {
      Rcpp::stop("pairs must hold positions of the elements.");
    }
    constraints.emplace_back(a - 1, b - 1);
  }

  const std::vector<double> fitted = solveIsotonicQuantiles(groups, constraints, percent);
  return Rcpp::NumericVector(fitted.begin(), fitted.end());
}