// leaf_order.h
//
// Declares the functions that compute the partial order on the leaves of a
// tree from its node table: the pairs that a tree object carries as a data
// frame, all pairs of the order, and the pairs that violate monotonicity. The
// implementation is in leaf_order.cpp.
//
// Leaf a precedes leaf b when a contains points that are smaller than some
// points in b. For the monotone features this holds when the minimal element
// of a lies strictly below the maximal element of b in every feature. The two
// leaves must also overlap in every feature that is not monotone, because the
// monotonicity constraint only compares points with equal values there.
// Without a monotone feature no leaf precedes another. The response is not
// involved, so the order serves every tree type.

#ifndef LEAF_ORDER_H
#define LEAF_ORDER_H

#include <Rcpp.h>

/**
 * @brief Describe the order on the leaves of a grown tree as a data frame.
 *
 * The data frame holds the pairs of leaves that do not follow from two other
 * pairs, as reducedOrder() of order_reduction.h finds them. All other pairs
 * of the order follow from these, so they are enough to make the tree
 * monotone and to test whether it is. nodeLeafOrder() gives all pairs.
 *
 * In a tree with oblique splits a leaf precedes another when the bounds of
 * the two pass the test above and the first lies to the left of the second in
 * the tree. This order holds every pair of the true order and can hold more.
 *
 * @param nodes The node table of the tree, with the columns that
 *   nodeLeafOrder() uses.
 * @param features The description of the features, as featureInfo() of
 *   utils.h gives it.
 * @param monotoneCols For every feature, whether it is monotone.
 * @return A data frame with the columns `lower` and `upper`. Each row holds the
 *         node numbers (counted from 1) of a pair of leaves in which `lower`
 *         precedes `upper`.
 */
Rcpp::List leafOrderFrame(const Rcpp::List &nodes, const Rcpp::List &features, const Rcpp::LogicalVector &monotoneCols);

/**
 * @brief Compute the order on the current leaves of a tree object.
 *
 * Compares every pair of leaves of the node table,
 * also after the tree was pruned. The bounds of a leaf in an ordered feature
 * are read from the columns `<feature>_min` and `<feature>_max`. The levels
 * of an unordered factor that can occur in a leaf are found by following the
 * splits on that factor from the root to the leaf. A tree with the column
 * `splitWeights` has oblique splits and gets the order that leafOrderFrame()
 * describes for such a tree.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   elements `nodes` (the columns `node`, `parent`, `left`, `right`, `leaf`,
 *   `splitVar`, `splitCodes` and the bounds of every feature), `features` and
 *   `monotone`.
 * @return A list with `lower` and `upper`: the node numbers of every pair of
 *   leaves in which `lower` precedes `upper`.
 */
Rcpp::List nodeLeafOrder(const Rcpp::List &tree);

/**
 * @brief Find the pairs of leaves of a tree object that violate monotonicity.
 *
 * Goes through the same pairs as nodeLeafOrder() without storing them, and
 * keeps the pairs in which the first leaf has the higher rank.
 *
 * @param tree A tree object of class `isotonicTree`, used as by
 *   nodeLeafOrder().
 * @param rank For every row of the node table the number that must not
 *   decrease along the order: the class code of the label, or the fitted
 *   value of a regression tree.
 * @return A list with `lower` and `upper`, the node numbers of the violating
 *   pairs, and `pairs`, the number of pairs in the order.
 */
Rcpp::List nodeViolations(const Rcpp::List &tree, const Rcpp::NumericVector &rank);

#endif // LEAF_ORDER_H
