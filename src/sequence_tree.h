// sequence_tree.h
//
// A SequenceTree holds a grown tree with its pruning sequence, and cuts it back
// at a complexity and makes it monotone by ICT on the state of ict.h, so that
// no tree object is built per step. The implementation is in sequence_tree.cpp.

#ifndef SEQUENCE_TREE_H
#define SEQUENCE_TREE_H

#include <functional>
#include <utility>
#include <vector>
#include <Rcpp.h>
#include "ict.h"
#include "order_pairs.h"

/**
 * @brief A grown tree with its pruning sequence, which is cut back and made monotone per complexity.
 *
 * The tree is read once into an IctState of ict.h, together with the parent
 * of every row of the node table and the order on its leaves. cutBack() then
 * works on a copy of that state for one complexity.
 *
 * The trees of a sequence are nested, and the isotonic regression of one
 * step is carried on to the next step, where only a part of it is computed
 * again. Of a classification tree the leaves that reach one half at every
 * class threshold are carried on in the same way. This holds for complexities
 * that are passed in increasing order. In every other case a step is computed
 * on its own.
 */
class SequenceTree {
public:
  /**
   * @brief The number of rows of the node table.
   */
  int nNodes;

  /**
   * @brief Whether the tree is a regression tree.
   */
  bool regression;

  /**
   * @brief Of a regression tree: the levels of its quantiles in hundredths, and no levels for a tree of means.
   */
  std::vector<int> percents;

  /**
   * @brief Of a tree for quantiles: the responses of every leaf of the grown tree in increasing order, per row.
   */
  std::vector<std::vector<double>> grownObservations;

  /**
   * @brief Of a tree for quantiles: per level the value of every node of the grown tree.
   */
  std::vector<std::vector<double>> grownQuantiles;

  /**
   * @brief Of a tree for quantiles: per level the value of the node in every row after the last call of cutBack().
   *
   * `valueOf` holds the values of the main level.
   */
  std::vector<std::vector<double>> quantileOf;

  /**
   * @brief After cutBack(): the error of a response in a leaf of the monotone tree.
   *
   * Of a classification tree it is the absolute difference of the class
   * codes, of a regression tree the squared difference, and of a tree for
   * quantiles the pinball loss around the quantiles of the leaf, averaged over
   * the levels.
   *
   * @param response The response, a class code counted from 1 for a classification tree.
   * @param leaf The row of the leaf.
   * @param scale The number that the difference of a numeric response is divided by before the error is taken. Not used for a classification tree.
   * @return The error.
   */
  double errorOf(const double response, const int leaf, const double scale) const;

  /**
   * @brief After cutBack(): per row of the node table the row of the leaf of the monotone tree that the node is or falls in.
   *
   * The rows count from 0. An internal node of the monotone tree has -1.
   */
  std::vector<int> leafOf;

  /**
   * @brief After cutBack() on a classification tree: the label of the node in every row, as a class code counted from 1.
   */
  std::vector<int> labelOf;

  /**
   * @brief After cutBack() on a regression tree: the fitted value of the node in every row.
   */
  std::vector<double> valueOf;

  /**
   * @brief After cutBack(): the number of leaves of the monotone tree.
   */
  int leaves;

  /**
   * @brief Reads a grown tree and its pruning sequence.
   *
   * @param tree A tree object of class `isotonicTree` before relabelling. The
   *   constructor uses its elements `nodes` (the columns `node`, `left`,
   *   `right`, `leaf`, and `label` and `n_<class>` or `value` and `n`),
   *   `leafOrder`, `classes` and `type`.
   * @param pruneAlpha Per row of the node table the complexity at which the
   *   node becomes a leaf, `NA` for a leaf of the grown tree, as
   *   pruningSequence() of pruning.h returns it.
   * @param stepAlpha The complexities of the steps of the pruning sequence,
   *   in increasing order, as the search for the step of a complexity relies on.
   * @param direct The version of ICT for a classification tree, as in
   *   ictRoundsClassification(). Not used for a regression tree.
   */
  SequenceTree(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const bool direct);

  /**
   * @brief Cuts the grown tree back at a complexity and makes the result monotone.
   *
   * The tree is cut back as pruneTree() in R does: the step of the sequence
   * is the last one whose complexity is at most the given one, and every node
   * that the sequence prunes at or before that step becomes a leaf. The order
   * on the leaves of the grown tree is carried over by replacing every leaf
   * by the leaf it falls in. The pruned tree then goes through the rounds of
   * ICT, with ictLabels() or ictValues() of ict.h. The result is the tree of
   * pruneTree() and ict() in R, and is left in `leafOf`, `labelOf` or
   * `valueOf`, and `leaves`.
   *
   * A complexity that selects the same step as the last call leaves that
   * result in place, without any work.
   *
   * @param complexity The complexity at which the tree is cut back, at least
   *   that of the first step. Infinity selects the last step.
   */
  void cutBack(const double complexity);

private:
  /**
   * @brief The grown tree, without the order on its leaves.
   */
  IctState grown;

  /**
   * @brief The order on the leaves of the grown tree, as pairs of rows.
   */
  RowPairs grownPairs;

  /**
   * @brief The row of the parent of every row, and -1 for the root.
   */
  std::vector<int> parentRow;

  /**
   * @brief Per row the complexity at which the node becomes a leaf.
   */
  Rcpp::NumericVector pruneAlpha;

  /**
   * @brief The complexities of the steps of the pruning sequence.
   */
  Rcpp::NumericVector stepAlpha;

  /**
   * @brief The version of ICT for a classification tree.
   */
  bool direct;

  /**
   * @brief The label of every node of a grown classification tree.
   */
  std::vector<int> grownLabel;

  /**
   * @brief One vector per class, with the count of that class in every node.
   */
  std::vector<Rcpp::NumericVector> counts;

  /**
   * @brief The fitted value of every node of a grown regression tree.
   */
  std::vector<double> grownValue;

  /**
   * @brief The mean of the observations of every node of a regression tree.
   */
  Rcpp::NumericVector mean;

  /**
   * @brief The number of observations of every node of a regression tree.
   */
  Rcpp::NumericVector size;

  /**
   * @brief Per row whether the node is an internal node of the tree that was cut back.
   */
  std::vector<bool> internal;

  /**
   * @brief The step of the sequence of the last call of cutBack(), and -1 before the first call.
   */
  R_xlen_t currentStep;

  /**
   * @brief Of a regression tree: the isotonic regression of the leaf means of the tree that was cut back, per row.
   *
   * A tree for quantiles uses `quantileFit` in its place.
   *
   * The values of the leaves in `stepLeaves` after relabelling and before the
   * pruning of ICT. They are kept from one step to the next, see updateFit().
   */
  std::vector<double> fit;

  /**
   * @brief The rows of the leaves of the tree that was cut back, in increasing order.
   *
   * They are those that the members kept from step to step describe.
   */
  std::vector<int> stepLeaves;

  /**
   * @brief Of a tree for quantiles: the responses of every leaf of the tree that was cut back, in increasing order, per row.
   *
   * The responses of the leaves in `stepLeaves`. They are kept from one step
   * to the next: a later step merges leaves, and the responses of the new
   * leaf are those of the leaves that it holds, merged in order. The rows of
   * other nodes are empty.
   */
  std::vector<std::vector<double>> stepObservations;

  /**
   * @brief Bring `stepObservations` to the tree that was just cut back.
   *
   * Must be called before `stepLeaves` is brought to that tree.
   *
   * @param incremental Whether `stepObservations` holds the responses of the
   *   leaves in `stepLeaves` of an earlier step of the sequence, and `leafOf`
   *   the leaf of the tree that was cut back for every row. Without, the
   *   responses are collected from the leaves of the grown tree.
   */
  void updateObservations(const bool incremental);

  /**
   * @brief Of a tree for quantiles: per level the monotone quantiles of the leaves of the tree that was cut back, per row.
   *
   * The values of the leaves in `stepLeaves` after relabelling and before the
   * pruning of ICT. They are kept from one step to the next, see
   * updateQuantileFit().
   */
  std::vector<std::vector<double>> quantileFit;

  /**
   * @brief Of a classification tree: per class threshold and per row, whether the adjusted share of the leaf reaches one half.
   *
   * The result of monotoneThresholds() of relabel.h for the leaves in
   * `stepLeaves`, the leaves of the tree that was cut back. It is kept from
   * one step to the next, see updateReach().
   */
  std::vector<std::vector<char>> reach;

  /**
   * @brief The label of every leaf in `stepLeaves` after relabelling, per row.
   */
  std::vector<int> reachLabel;

  /**
   * @brief Bring `reach`, `stepLeaves` and `reachLabel` to the tree that was just cut back.
   *
   * Without the result of an earlier step every class threshold is computed.
   *
   * With the result of an earlier step of the same sequence a threshold is
   * computed again only when leaves that were merged differ at it. The
   * leaves that reach one half at a threshold form the largest set with the
   * largest surplus among the sets that are closed under the order, and the
   * later step allows only those sets that hold all or none of the leaves
   * of a merge. When the earlier set is such a set it remains the largest
   * one with the largest surplus, so the merged leaf takes the answer that
   * its leaves share and every other leaf keeps its own.
   *
   * @param state The tree that was cut back, with the order on its leaves.
   * @param incremental Whether the members hold the result of an earlier
   *   step of the sequence, and `leafOf` the leaf of the tree that was cut
   *   back for every row.
   */
  void updateReach(const IctState &state, const bool incremental);

  /**
   * @brief Bring `fit` and `stepLeaves` to the tree that was just cut back.
   *
   * Without the solution of an earlier step the isotonic regression of the
   * leaf means is computed over all leaves, when their means break the order.
   *
   * With the solution of an earlier step of the same sequence only a part is
   * computed again. A later step merges leaves into a node above them, which
   * is the earlier problem with one constraint more: the merged leaves get
   * one value. Let a and b be the lowest and the highest earlier value among
   * the merged leaves. The leaves whose value is at least a level t form the
   * largest set with the largest surplus over t among the sets that are
   * closed under the order (isotonicLevelSet() of isotonic_regression.h).
   * For a level up to a that set holds all merged leaves, and for a level
   * above b it holds none of them, so it meets the new constraint and
   * remains the set of that level. Every leaf with an earlier value below a
   * or above b therefore keeps its value, and the leaves with a value from a
   * to b stay within that range. They are solved again on their own. Merged
   * leaves that had one value keep it, and nothing is solved. Several merges
   * of one step are handled together: ranges that overlap are joined, and
   * the leaves of every joined range are solved again.
   *
   * The same holds for the monotone quantiles of a tree for quantiles, with
   * the leaves whose value is at most a level in the place of those whose
   * value is at least a level (isotonic_quantiles.h), so carryFit() does the
   * work for both.
   *
   * @param state The tree that was cut back, with the order on its leaves.
   * @param incremental Whether `fit` and `stepLeaves` hold the solution of an
   *   earlier step of the sequence, and `leafOf` the leaf of the tree that
   *   was cut back for every row.
   */
  void updateFit(const IctState &state, const bool incremental);

  /**
   * @brief Bring `quantileFit` and `stepLeaves` to the tree that was just cut back.
   *
   * As updateFit(), for every level of a tree for quantiles on its own.
   *
   * @param state The tree that was cut back, with the order on its leaves.
   * @param incremental Whether `quantileFit` and `stepLeaves` hold the
   *   solution of an earlier step of the sequence, and `leafOf` the leaf of
   *   the tree that was cut back for every row.
   * @param observations The responses of the leaf in every row of the tree
   *   that was cut back, in increasing order. They are lent to the solver
   *   and are unchanged afterwards.
   */
  void updateQuantileFit(const IctState &state, const bool incremental, std::vector<std::vector<double>> &observations);

  /**
   * @brief The monotone values of the leaves of the tree that was just cut back, from those of an earlier step where they hold.
   *
   * The work of updateFit(), which describes it, for any kind of value.
   *
   * @param state The tree that was cut back, with the order on its leaves.
   * @param leaves The rows of its leaves, in increasing order.
   * @param incremental Whether `earlier` holds the solution of an earlier
   *   step for the leaves in `stepLeaves`, and `leafOf` the leaf of the tree
   *   that was cut back for every row.
   * @param earlier The solution of the earlier step, per row.
   * @param own The value of a leaf by itself, by row: its mean or its quantile.
   * @param solve Computes the monotone values of some leaves, given their
   *   rows in increasing order and the order on them as pairs of rows.
   * @return The monotone value of every leaf, per row.
   */
  std::vector<double> carryFit(
      const IctState &state,
      const std::vector<int> &leaves,
      const bool incremental,
      const std::vector<double> &earlier,
      const std::function<double(int)> &own,
      const std::function<std::vector<double>(const std::vector<int>&, const RowPairs&)> &solve) const;
};

#endif // SEQUENCE_TREE_H
