// pruning.h
//
// Cost-complexity pruning of a grown tree (Breiman et al., 1984), with the
// absolute error as risk, as the ICT paper uses it (section 4.4).
// pruningSequence() works on the tree object of the R side, like
// relabelLabels() in relabel.h, and returns the sequence in compact form: the
// complexity at which every internal node is pruned, and one row per tree of
// the sequence. pruneTree() in R cuts the tree back from that.
// pruningSequenceRegression() does the same for a regression tree, with the
// squared error as risk. prunedRows() is the pass over the node table that
// pruneTree() makes for one tree of the sequence. The implementation is in
// pruning.cpp.

#ifndef PRUNING_H
#define PRUNING_H

#include <Rcpp.h>

/**
 * @brief Compute the cost-complexity pruning sequence of a tree.
 *
 * The risk of a node is the absolute error of its observations under the
 * smallest median of its class counts, divided by the number of observations
 * in the tree. The risk of a tree is the sum of the risks of its leaves. For
 * an internal node t of the current tree, with T_t the branch below it,
 *
 *   g(t) = (R(t) - R(T_t)) / (|leaves of T_t| - 1)
 *
 * is the increase in risk per leaf removed when the branch is pruned. The
 * sequence starts at complexity 0 with every branch pruned that does not
 * lower the risk. Each next step takes the smallest g(t) as its complexity
 * and prunes every branch whose g(t) equals it, until only the root is left.
 * The comparisons use the whole-number absolute errors, so ties are exact.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   element `nodes` (the columns `node`, `parent`, `left`, `right`, `leaf`
 *   and `n_<class>`) and `classes`. The labels are not used.
 * @return A list with `pruneAlpha`, per row of the node table the complexity
 *   at which the node becomes a leaf (`NA` for a leaf of the grown tree), and
 *   `alpha`, `leaves` and `error`: per tree of the sequence its complexity,
 *   its number of leaves and its risk, the mean absolute error on the
 *   training data.
 */
Rcpp::List pruningSequence(const Rcpp::List &tree);

/**
 * @brief Compute the cost-complexity pruning sequence of a regression tree.
 *
 * The same sequence as pruningSequence(), with the squared error as risk: the
 * risk of a node is the sum of squared deviations of its observations from
 * their mean, divided by the number of observations in the tree. The squared
 * errors carry rounding, so two ratios g(t) count as equal when they differ by
 * no more than 1e-12 times the errors of their own nodes. The first step, at
 * complexity 0, prunes the branches whose ratio is 0 within that margin.
 *
 * @param tree A tree object of class `isotonicTree` and type regression. The
 *   function uses its element `nodes` (the columns `node`, `parent`, `left`,
 *   `right`, `leaf`, `n` and `sse`). The fitted values are not used.
 * @return A list like that of pruningSequence(), in which `error` is the mean
 *   squared error on the training data.
 */
Rcpp::List pruningSequenceRegression(const Rcpp::List &tree);

/**
 * @brief Find the rows of a node table that a pruned tree keeps.
 *
 * One pass from the top of the node table, in which every row comes after
 * the row of its parent. A node is kept when its parent is kept and is still
 * an internal node. A kept node that is no longer internal is a leaf of the
 * pruned tree, and every node below it falls in that leaf.
 *
 * @param parentRow Per row of the node table the row of its parent, counted
 *   from 1, and `NA` for the root.
 * @param internal Per row whether the node is an internal node of the pruned
 *   tree, provided that it is reached.
 * @return A list with `kept`, per row whether the node is part of the pruned
 *   tree, and `leafRow`, per row the row of the leaf of the pruned tree that
 *   the node is or falls in, counted from 1, and `NA` for an internal node
 *   of the pruned tree.
 */
Rcpp::List prunedRows(const Rcpp::IntegerVector &parentRow, const Rcpp::LogicalVector &internal);

#endif // PRUNING_H