// leaf_order.h
//
// Declares the functions that compute the partial order on the leaves of a
// tree: the test for a single pair of nodes, the list of all ordered pairs of
// leaves, and the same list as a data frame for R. The functions need only
// the Node and Tree structures of class_defs.h, so every tree type can use
// them. The implementation is in leaf_order.cpp.

#ifndef LEAF_ORDER_H
#define LEAF_ORDER_H

#include <utility>
#include <vector>
#include <Rcpp.h>
#include "class_defs.h"

/**
 * @brief Tell whether one node precedes another in the order on the leaves.
 *
 * Node a precedes node b when a contains points that are smaller than some
 * points in b. For the monotone features this holds when the minimal element
 * of a lies strictly below the maximal element of b in every feature. The two
 * nodes must also overlap in every feature that is not monotone, because the
 * monotonicity constraint only compares points with equal values there.
 *
 * The response is not involved, so the order serves every tree type.
 *
 * @param a The node that may come first.
 * @param b The node that may come second.
 * @param monotoneCols For every feature, whether it is monotone.
 * @return True when a precedes b. False when there is no monotone feature.
 */
bool precedes(const Node* a, const Node* b, const Rcpp::LogicalVector &monotoneCols);

/**
 * @brief Compute the order on the leaves of a tree.
 *
 * @param tree The tree whose leaves are compared.
 * @param monotoneCols For every feature, whether it is monotone.
 * @return All pairs (a, b) of distinct leaves for which a precedes b.
 */
std::vector<std::pair<const Node*, const Node*>> leafOrder(const Tree* tree, const Rcpp::LogicalVector &monotoneCols);

/**
 * @brief Describe the order on the leaves as a data frame.
 *
 * @param tree The tree whose leaves are compared.
 * @param monotoneCols For every feature, whether it is monotone.
 * @return A data frame with the columns `lower` and `upper`. Each row holds the
 *         node numbers (counted from 1) of a pair of leaves in which `lower`
 *         precedes `upper`.
 */
Rcpp::List leafOrderFrame(const Tree* tree, const Rcpp::LogicalVector &monotoneCols);

#endif // LEAF_ORDER_H
