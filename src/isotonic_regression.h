// isotonic_regression.h
//
// Declares solveIsotonicRegression(), the C++ entry point of the isotonic
// regression solver, and isotonicLevelSet(), which finds the elements whose
// fitted value reaches a level with a single maximum flow. The interface uses
// standard library types only, so other C++ code can call the solver with
// plain vectors. The implementation and the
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

/**
 * @brief Find the elements whose isotonic regression lies at or above a level.
 *
 * The isotonic regression f of values g with weights w is the one of
 * solveIsotonicRegression(). For a level t the set of elements with f >= t
 * is the largest set U that is closed under the order (with a, also every b
 * of a pair (a, b)) and has the largest total surplus, the sum of
 * w * (g - t) over its elements. Such a set is one side of a minimum cut:
 * elements with a positive surplus hang on the source, elements with a
 * negative surplus on the sink, and an edge of infinite capacity from a to b
 * keeps b in the set whenever a is in it. After a maximum flow the elements
 * that cannot reach the sink any more form the largest set with the largest
 * surplus.
 *
 * One maximum flow therefore answers for every element whether its fitted
 * value reaches the level, without the fitted values themselves. A caller
 * that needs only that, as the relabelling of a classification tree does at
 * the level of one half, saves the many flows of the full regression.
 *
 * The comparison is exact when the surpluses are whole numbers, since the
 * flow then adds and subtracts whole numbers only. No tolerance is applied.
 *
 * @param surplus The surplus w * (g - t) of every element, or the same
 *   multiple of it for every element.
 * @param pairs The constraints as pairs (a, b) of element positions, counted
 *   from 0, meaning that the fitted value of a is at most that of b.
 * @return For every element whether its fitted value is at least the level.
 */
std::vector<bool> isotonicLevelSet(
    const std::vector<double> &surplus,
    const std::vector<std::pair<size_t, size_t>> &pairs);

#endif // ISOTONIC_REGRESSION_H
