// isotonic_quantiles.h
//
// Declares solveIsotonicQuantiles(), which fits one quantile per element
// under a partial order with the lowest total pinball loss. It is the
// counterpart of solveIsotonicRegression() of isotonic_regression.h for the
// absolute error and its asymmetric forms. The interface uses standard
// library types only. The implementation and the R function
// isotonicQuantiles() are in isotonic_quantiles.cpp.

#ifndef ISOTONIC_QUANTILES_H
#define ISOTONIC_QUANTILES_H

#include <cstddef>
#include <utility>
#include <vector>

/**
 * @brief Compute the isotonic quantiles of groups of observations on a partial order.
 *
 * Every element holds a group of observations. The function finds one value
 * q per element that minimizes the total pinball loss at the stated level,
 * the sum over all observations y of an element of
 * level * (y - q) for y >= q and (1 - level) * (q - y) for y < q,
 * subject to q[a] <= q[b] for every pair (a, b). At the level one half this
 * is half the absolute error, and the values are monotone medians.
 *
 * The method is exact. For a value z the elements with q <= z form the
 * largest set with the largest surplus among the sets that hold, with an
 * element, every element that precedes it, where the surplus of an element
 * is the number of its observations up to z minus the level times the number
 * of its observations. Such a set is one side of a minimum cut
 * (isotonicLevelSet() of isotonic_regression.h). The sets of two values are
 * nested, so the elements are divided at the middle one of the distinct
 * observed values and the two parts are solved on their own with the values
 * below and above it, until every element has its value.
 *
 * Several assignments can have the lowest loss. The function returns the one
 * in which every element has its lowest value among them. Without pairs this
 * is the lower sample quantile of every element: the smallest observation
 * with at least the share `level` of the observations at or below it.
 *
 * The level is passed in hundredths, so that every surplus is a whole number
 * after multiplication by 100 and the comparison of two cuts is exact.
 *
 * @param observations The observations of every element, sorted in increasing
 *   order. Every element must hold at least one observation.
 * @param pairs The constraints as pairs (a, b) of element positions, counted
 *   from 0, meaning that the value of a is at most that of b.
 * @param percent The level of the quantile in hundredths, from 1 to 99.
 * @return The value of every element, which is one of the observations.
 */
std::vector<double> solveIsotonicQuantiles(
    const std::vector<std::vector<double>> &observations,
    const std::vector<std::pair<size_t, size_t>> &pairs,
    const int percent);

/**
 * @brief Turn a quantile level into hundredths.
 *
 * Stops with a clear message unless the level is a multiple of 0.01 from
 * 0.01 to 0.99.
 *
 * @param level The level as it was passed from R.
 * @return The level in hundredths, from 1 to 99.
 */
int quantilePercent(const double level);

/**
 * @brief The lower sample quantile of sorted observations.
 *
 * @param sorted The observations in increasing order, at least one.
 * @param percent The level of the quantile in hundredths, from 1 to 99.
 * @return The smallest observation with at least the share of the level of
 *   the observations at or below it.
 */
double lowerQuantile(const std::vector<double> &sorted, const int percent);

/**
 * @brief The total pinball loss of sorted observations around one value.
 *
 * @param sorted The observations in increasing order.
 * @param value The value the observations are compared with.
 * @param percent The level of the quantile in hundredths, from 1 to 99.
 * @return The sum over the observations y of level * (y - value) for
 *   y >= value and (1 - level) * (value - y) for y < value.
 */
double pinballLoss(const std::vector<double> &sorted, const double value, const int percent);

#endif // ISOTONIC_QUANTILES_H