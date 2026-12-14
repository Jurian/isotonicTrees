// quantile_tree.h
//
// What a regression tree for a quantile adds to a tree object. Such a tree is
// grown like every regression tree, on the squared error. The value of a node
// is the quantile of the response over its observations in place of the mean,
// and its error is the pinball loss in place of the squared error. A quantile
// cannot be computed from sums, so the tree object keeps the response of
// every training row and the leaf of the grown tree that the row fell in
// (element `training`), next to the level of the quantile (element
// `quantiles`). The functions here read those elements. The implementation is
// in quantile_tree.cpp.

#ifndef QUANTILE_TREE_H
#define QUANTILE_TREE_H

#include <vector>
#include <Rcpp.h>

/**
 * @brief Read the quantile level that a tree is asked for.
 *
 * Stops with a clear message unless the argument is `NULL` or a single
 * multiple of 0.01 from 0.01 to 0.99.
 *
 * @param quantiles The argument `quantiles` as it was passed from R.
 * @return The level in hundredths, or 0 for `NULL`, which asks for the mean.
 */
int quantilesPercent(const Rcpp::RObject &quantiles);

/**
 * @brief The quantile level of a tree object.
 *
 * @param tree The tree object of the R side.
 * @return The level in hundredths, or 0 for a tree without the element
 *   `quantiles`, whose values are means or labels.
 */
int treePercent(const Rcpp::List &tree);

/**
 * @brief Collect the training responses of every leaf of a tree for a quantile.
 *
 * The tree object names for every training row the leaf of the grown tree
 * that the row fell in. The nodes of a tree are numbered in the order in
 * which they were created, a node before the nodes below it and the left
 * subtree before the right one, and pruning removes nodes without
 * renumbering the others. The leaf of a pruned tree that holds a leaf of the
 * grown tree is therefore the node with the largest number up to the number
 * of that leaf, which is how the rows are found here for a tree after
 * pruneTree() or ict() as well.
 *
 * Stops when the tree has no element `training`, when a row does not lead to
 * a leaf, or when a leaf receives another number of rows than its size in the
 * node table.
 *
 * @param tree The tree object of the R side, with the elements `quantiles`
 *   and `training`.
 * @return One vector per row of the node table: the responses of the leaf in
 *   that row in increasing order, and an empty vector for an internal node.
 */
std::vector<std::vector<double>> leafObservations(const Rcpp::List &tree);

#endif // QUANTILE_TREE_H