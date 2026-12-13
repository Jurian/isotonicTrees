// ict.h
//
// The ICT algorithm (Algorithm 1 of the ICT paper): relabel the leaves of a
// tree, prune sibling leaves that end up with the same label, and repeat
// until the tree is monotone. ictRounds() works on the tree object of the R
// side, like relabelLeaves() in relabel.h, and uses monotoneLabels() from
// there for the relabelling. It also offers a direct version that needs one
// round. ictRoundsRegression() runs the direct version on a regression tree,
// with fitted values in the place of labels. The implementation is in
// ict.cpp.

#ifndef ICT_H
#define ICT_H

#include <Rcpp.h>

/**
 * @brief Run the ICT algorithm on a tree.
 *
 * While the tree violates monotonicity, the leaves are relabelled with
 * monotoneLabels(). Then every internal node whose two children are leaves
 * with the same label is pruned: its children are removed and it becomes a
 * leaf with the smallest median of its own class distribution. Pruning
 * repeats while such nodes exist, after which the tree is checked again.
 * A tree that is monotone from the start is returned unchanged.
 *
 * In the direct version a pruned node becomes a leaf with the label that its
 * two children share. The pruned tree then predicts what the relabelled tree
 * predicted, so it is monotone after one round.
 *
 * When two leaves are merged into their parent, the parent precedes a leaf
 * exactly when one of the two children did, and a leaf precedes the parent
 * exactly when it preceded one of the two children. The order on the leaves
 * is therefore updated by replacing the children by their parent in every
 * pair, without the feature bounds.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   elements `nodes` (the columns `node`, `left`, `right`, `leaf`, `label`
 *   and `n_<class>`), `leafOrder` and `classes`.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @param direct Whether a pruned node keeps the label that its two children
 *   share. Otherwise it gets the smallest median of its own class
 *   distribution, as in the paper.
 * @return A list with, per row of the node table, `kept` (whether the node is
 *   still part of the tree), `leaf` and `label` (a class code counted from 1),
 *   and further `lower` and `upper`, the node numbers of the pairs of the new
 *   order on the leaves, `rounds`, the number of relabelling rounds, and
 *   `merged`, the number of pruned nodes.
 */
Rcpp::List ictRounds(const Rcpp::List &tree, const Rcpp::RObject &solver, const bool direct);

/**
 * @brief Run the ICT algorithm on a regression tree.
 *
 * The same rounds as the direct version of ictRounds(), with the fitted values of
 * the leaves in the place of the labels. While the tree violates
 * monotonicity, the leaves are relabelled with monotoneValues(), which starts
 * from the mean of every current leaf. Then every internal node whose two
 * children are leaves with the same value is pruned: its children are removed
 * and it becomes a leaf with their common value. The isotonic regression
 * gives pooled leaves exactly the same value, so with the exact solver the
 * pruned tree predicts what the relabelled tree predicted and one round is
 * enough. Two values count as the same when they differ by at most one
 * millionth of the range of the means of the leaves, so that a solver that is
 * accurate to that margin gives the same tree as the exact one. Two such
 * values are replaced by their weighted mean, and a violation that this
 * leaves behind is repaired in a further round.
 *
 * @param tree A tree object of class `isotonicTree` and type regression. The
 *   function uses its elements `nodes` (the columns `node`, `left`, `right`,
 *   `leaf`, `n`, `value` and, when present, `grownValue`) and `leafOrder`.
 *   The mean of a node is its `grownValue`, or its `value` in a tree that was
 *   not relabelled.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return A list with, per row of the node table, `kept` (whether the node is
 *   still part of the tree), `leaf` and `value`, and further `lower` and
 *   `upper`, the node numbers of the pairs of the new order on the leaves,
 *   `rounds`, the number of relabelling rounds, and `merged`, the number of
 *   pruned nodes.
 */
Rcpp::List ictRoundsRegression(const Rcpp::List &tree, const Rcpp::RObject &solver);

#endif // ICT_H
