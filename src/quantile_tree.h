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
//
// A tree can hold several levels. Its node table then has one column per
// level, named by the level in hundredths, such as q10, q50 and q90, and the
// column `value` repeats the main level: one half when it is among the
// levels, and otherwise the level closest to it. The error of a node is the
// pinball loss averaged over the levels.

#ifndef QUANTILE_TREE_H
#define QUANTILE_TREE_H

#include <string>
#include <vector>
#include <Rcpp.h>

/**
 * @brief Read the quantile levels that a tree is asked for.
 *
 * Stops with a clear message unless the argument is `NULL` or holds
 * different multiples of 0.01 from 0.01 to 0.99.
 *
 * @param quantiles The argument `quantiles` as it was passed from R.
 * @return The levels in hundredths in increasing order, and no levels for
 *   `NULL`, which asks for the mean.
 */
std::vector<int> quantilesPercents(const Rcpp::RObject &quantiles);

/**
 * @brief The quantile levels of a tree object.
 *
 * @param tree The tree object of the R side.
 * @return The levels in hundredths in increasing order, and no levels for a
 *   tree without the element `quantiles`, whose values are means or labels.
 */
std::vector<int> treePercents(const Rcpp::List &tree);

/**
 * @brief The position of the main level among the levels of a tree.
 *
 * @param percents The levels in hundredths in increasing order, at least one.
 * @return The position of the level one half, or of the level closest to it,
 *   the lower one of two that are equally close.
 */
size_t mainLevel(const std::vector<int> &percents);

/**
 * @brief The name of the column of the node table for a level.
 *
 * @param percent The level in hundredths.
 * @return The letter q followed by the level, as in q50.
 */
std::string quantileColumn(const int percent);

/**
 * @brief Read the split criterion of a regression tree.
 *
 * Stops with a clear message for an unknown criterion and for the pinball
 * loss in a tree without quantile levels.
 *
 * @param criterion The argument `criterion` as it was passed from R: "squaredError" or "pinball".
 * @param percents The levels of the tree in hundredths, and no levels for a tree of means.
 * @return True for the pinball loss and false for the squared error.
 */
bool pinballCriterion(const std::string &criterion, const std::vector<int> &percents);

/**
 * @brief Stop when a tree for quantiles is given a solver of the user.
 *
 * @param solver The argument `solver` as it was passed from R, `NULL` for the built-in solver.
 */
void checkQuantileSolver(const Rcpp::RObject &solver);

/**
 * @brief Read the quantiles of every node from a node table.
 *
 * @param nodes The node table of a tree for quantiles.
 * @param percents The levels of the tree in hundredths.
 * @return One vector per level, with the value of every row of the node table.
 */
std::vector<std::vector<double>> readQuantileColumns(const Rcpp::List &nodes, const std::vector<int> &percents);

/**
 * @brief The pinball loss of sorted observations around one value per level, averaged over the levels.
 *
 * @param sorted The observations in increasing order.
 * @param values The value of every level.
 * @param percents The levels in hundredths.
 * @return The mean over the levels of pinballLoss() of isotonic_quantiles.h.
 */
double meanPinballLoss(const std::vector<double> &sorted, const std::vector<double> &values, const std::vector<int> &percents);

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