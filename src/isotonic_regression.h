// isotonic_regression.h
//
// Declares solveIsotonicRegression(), the C++ entry point of the isotonic
// regression solver. The interface uses standard library types only, so other
// C++ code can call the solver with plain vectors. The implementation and the
// R function isotonicRegression() are in isotonic_regression.cpp.

#ifndef ISOTONIC_REGRESSION_H
#define ISOTONIC_REGRESSION_H

#include <cstddef>
#include <utility>
#include <vector>

/**
 * @brief Compute the isotonic regression of a set of values on a partial order.
 *
 * Finds the fitted values f that minimize the weighted sum of squares
 * sum_i weights[i] * (f[i] - values[i])^2 subject to f[a] <= f[b] for every
 * pair (a, b). The solution is unique.
 *
 * The method is exact. A block of elements gets the weighted mean of its
 * values, unless a part of the block can be split off that lies above that
 * mean without breaking a constraint. The part with the largest surplus over
 * the mean is found as a minimum cut in a flow network, after which the two
 * parts are solved separately.
 *
 * The solver knows nothing about trees. The antitonic regression is obtained by
 * passing every pair in reverse.
 *
 * @param values The value of every element.
 * @param weights The weight of every element. All weights must be positive.
 * @param pairs The constraints as pairs (a, b) of element positions, counted
 *              from 0, meaning that the fitted value of a is at most that of b.
 * @return The fitted value of every element.
 */
std::vector<double> solveIsotonicRegression(
    const std::vector<double> &values,
    const std::vector<double> &weights,
    const std::vector<std::pair<size_t, size_t>> &pairs);

#endif // ISOTONIC_REGRESSION_H
