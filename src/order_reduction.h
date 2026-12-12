// order_reduction.h
//
// Declares reducePairs(), which removes from the pairs of an order the pairs
// that follow from other pairs, and reducedOrder(), which finds the remaining
// pairs of an order that is given as a test on two elements. The isotonic
// regression has the same solution on the remaining pairs and needs far less
// time for it. The interface uses standard library types only. The
// implementation is in order_reduction.cpp.

#ifndef ORDER_REDUCTION_H
#define ORDER_REDUCTION_H

#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

/**
 * @brief Remove the pairs of an order that follow from two other pairs.
 *
 * A pair (a, c) states that the fitted value of a is at most that of c. When
 * the pairs (a, b) and (b, c) are present for some element b, the pair (a, c)
 * states nothing new and is removed. In an order without cycles the remaining
 * pairs have the same transitive closure as all pairs, so they allow exactly
 * the same fitted values, and the isotonic regression on them has the same
 * solution.
 *
 * The order on the leaves of a tree has no cycles. Two leaves part at a split
 * of the tree. When that split is on a monotone feature, the leaf on its
 * right starts where the leaf on its left ends, so only the left leaf can
 * precede the other. When it is on another feature, the two leaves do not
 * overlap there and neither precedes the other. Every pair therefore runs
 * from left to right through the tree.
 *
 * The pairs are returned unchanged in three cases: when they hold a cycle,
 * since removing pairs could then lose a constraint, when there are at most
 * two pairs per element, since little can be gained, and when the memory for
 * the two tables of nElements squared bits is not available.
 *
 * @param nElements The number of elements. Every position in pairs is below
 *   it.
 * @param pairs The pairs (a, b) of element positions, counted from 0.
 * @return The pairs that do not follow from two other pairs, in the order in
 *   which they were given. A pair of an element with itself is left out.
 */
std::vector<std::pair<size_t, size_t>> reducePairs(
    size_t nElements,
    const std::vector<std::pair<size_t, size_t>> &pairs);

/**
 * @brief Compute the pairs of an order that do not follow from two other pairs.
 *
 * The order is given as a test on two elements. The result is what
 * reducePairs() keeps of all pairs that pass the test, found without holding
 * all pairs. Every pair is kept when the order holds a cycle and when the
 * memory for the two tables of nElements squared bits is not available.
 *
 * @param nElements The number of elements.
 * @param precedes Whether the element in the first position precedes the
 *   element in the second position. It is called once for every pair of
 *   distinct positions below nElements.
 * @return The pairs (a, b) of positions, counted from 0, in which a precedes
 *   b and no element lies between the two, sorted by a and then by b.
 */
std::vector<std::pair<size_t, size_t>> reducedOrder(
    size_t nElements,
    const std::function<bool(size_t, size_t)> &precedes);

#endif // ORDER_REDUCTION_H
