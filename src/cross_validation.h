// cross_validation.h
//
// The cross-validation of selectTree(). A SequenceTree holds a grown tree
// with its pruning sequence, and cuts it back at a complexity and makes it
// monotone by ICT on the state of ict.h, so that no tree object is built per
// step. cvErrors() runs all folds in one call: for every fold it grows a tree
// on the rows of the fold, computes its pruning sequence, sends the left-out
// rows down the tree and adds up their errors for every step. sequenceTable()
// describes the monotone tree of every step of a sequence. cvFoldErrors()
// gives the errors of the left-out rows of one fold for a tree that the
// caller grew, and growOnRows() grows a tree on some of the rows of the data.
// Both serve the tests. The implementation is in cross_validation.cpp.

#ifndef CROSS_VALIDATION_H
#define CROSS_VALIDATION_H

#include <utility>
#include <vector>
#include <functional>
#include <Rcpp.h>
#include "ict.h"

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
 * class threshold are carried on in the same way. This holds for the
 * built-in solver and for complexities that are passed in increasing order.
 * In every other case a step is computed on its own.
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
   * @brief The pinball loss of a response around the quantiles of a leaf, averaged over the levels.
   *
   * @param response The response.
   * @param leaf The row of the leaf, after cutBack().
   * @param scale The number that the difference of the response and a quantile is divided by.
   * @return The mean over the levels of the pinball loss of the scaled difference.
   */
  double pinballOf(const double response, const int leaf, const double scale) const;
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
   * @param solver `NULL` for the built-in solver, or an R function with the
   *   signature of isotonicRegression().
   * @param direct The version of ICT for a classification tree, as in
   *   ictRounds(). Not used for a regression tree.
   */
  SequenceTree(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const Rcpp::RObject &solver,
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
  std::vector<std::pair<int, int>> grownPairs;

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
   * @brief The solver of the isotonic regression.
   */
  Rcpp::RObject solver;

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
   * The values of the leaves in `fitLeaves` after relabelling and before the
   * pruning of ICT. They are kept from one step to the next, see updateFit().
   */
  std::vector<double> fit;

  /**
   * @brief The rows of the leaves of the tree that was cut back, in increasing order.
   */
  std::vector<int> fitLeaves;

  /**
   * @brief Of a tree for quantiles: the responses of every leaf of the tree that was cut back, in increasing order, per row.
   *
   * The responses of the leaves in `fitLeaves`. They are kept from one step
   * to the next: a later step merges leaves, and the responses of the new
   * leaf are those of the leaves that it holds, merged in order. The rows of
   * other nodes are empty.
   */
  std::vector<std::vector<double>> stepObservations;

  /**
   * @brief Bring `stepObservations` to the tree that was just cut back.
   *
   * Must be called before `fitLeaves` is brought to that tree.
   *
   * @param incremental Whether `stepObservations` holds the responses of the
   *   leaves in `fitLeaves` of an earlier step of the sequence, and `leafOf`
   *   the leaf of the tree that was cut back for every row. Without, the
   *   responses are collected from the leaves of the grown tree.
   */
  void updateObservations(const bool incremental);

  /**
   * @brief Of a tree for quantiles: per level the monotone quantiles of the leaves of the tree that was cut back, per row.
   *
   * The values of the leaves in `fitLeaves` after relabelling and before the
   * pruning of ICT. They are kept from one step to the next, see
   * updateQuantileFit().
   */
  std::vector<std::vector<double>> quantileFit;

  /**
   * @brief Of a classification tree: per class threshold and per row, whether the adjusted share of the leaf reaches one half.
   *
   * The result of monotoneThresholds() of relabel.h for the leaves in
   * `reachLeaves`, the leaves of the tree that was cut back. It is kept from
   * one step to the next, see updateReach().
   */
  std::vector<std::vector<char>> reach;

  /**
   * @brief The rows of the leaves that `reach` describes, in increasing order.
   */
  std::vector<int> reachLeaves;

  /**
   * @brief The label of every leaf in `reachLeaves` after relabelling, per row.
   */
  std::vector<int> reachLabel;

  /**
   * @brief Bring `reach`, `reachLeaves` and `reachLabel` to the tree that was just cut back.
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
   * @brief Bring `fit` and `fitLeaves` to the tree that was just cut back.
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
   * @param incremental Whether `fit` and `fitLeaves` hold the solution of an
   *   earlier step of the sequence, and `leafOf` the leaf of the tree that
   *   was cut back for every row.
   */
  void updateFit(const IctState &state, const bool incremental);

  /**
   * @brief Bring `quantileFit` and `fitLeaves` to the tree that was just cut back.
   *
   * As updateFit(), for every level of a tree for quantiles on its own.
   *
   * @param state The tree that was cut back, with the order on its leaves.
   * @param incremental Whether `quantileFit` and `fitLeaves` hold the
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
   *   step for the leaves in `fitLeaves`, and `leafOf` the leaf of the tree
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
      const std::function<std::vector<double>(const std::vector<int>&, const std::vector<std::pair<int, int>>&)> &solve) const;

  /**
   * @brief Compute the isotonic regression of the means of some leaves.
   *
   * @param rows The rows of the leaves, in increasing order.
   * @param pairs The order on those leaves, as pairs of rows.
   * @return The fitted value of every leaf, in the order of `rows`.
   */
  std::vector<double> fitRows(const std::vector<int> &rows, const std::vector<std::pair<int, int>> &pairs) const;
};

/**
 * @brief Compute the cross-validated errors of every step of a pruning sequence.
 *
 * The rows of the data are divided into parts by `fold`. For every part a
 * tree is grown on the rows of the other parts, with growClassificationTree()
 * or growRegressionTree(), and its pruning sequence is computed. The left-out
 * rows go down that tree once. For every complexity in `at` the tree is cut
 * back and made monotone by a SequenceTree, and the error of every left-out
 * row is the error of the leaf that its leaf of the grown tree is or was
 * merged into.
 *
 * The error of a row is the absolute difference of the class codes for a
 * classification tree. For a regression tree it is the squared difference of
 * the values, as a share of the squared range of the response: the
 * difference is divided by the range before it is squared. No squared error
 * is larger than the squared range, since the fitted values lie within the
 * range of the response, so the shares lie between 0 and 1 for every unit of
 * the response and their sums cannot overflow.
 *
 * Per complexity the function keeps the sum of the errors, and their mean and
 * sum of squared deviations from the mean, which are updated row by row
 * (Welford, 1962). The errors of the single rows are not stored.
 *
 * @param X The feature data.
 * @param y A factor for a classification tree, or a numeric or integer vector
 *   for a regression tree, with one element per row of `X`.
 * @param fold Per row of `X` its part, counted from 1.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`.
 * @param minLeafSize The minimum number of samples required in a leaf node, a whole number of at least 1.
 * @param at The complexities at which the trees are cut back. Infinity
 *   selects the last step.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @param direct The version of ICT for a classification tree, as in
 *   ictRounds(). Not used for a regression tree.
 * @param maxDepth The largest depth of a node of the trees, with the root at
 *   depth 0: a whole number of at least 0, or `NULL` or infinity for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the
 *   cost of the root of its tree, from 0 to 1.
 * @param quantiles `NULL` for trees of means, or the quantile levels of the
 *   trees, as for regressionTree(). The error of a row is then the pinball
 *   loss as a share of the range of the response, averaged over the levels,
 *   and `scale` is to be applied once.
 * @param criterion The split criterion of the trees, as for regressionTree().
 * @param keepTrees Whether the result holds the tree of every part, for
 *   cvLeftOutQuantiles().
 * @param obliqueRowsPerFeature The number of rows per feature that a node of
 *   the trees needs for an oblique split, or 0 for trees without oblique
 *   splits. Not available for trees for quantiles.
 * @return A list with, per complexity in `at`, `total`, the sum of the errors
 *   of all rows, and `se`, the standard deviation of the errors divided by
 *   the square root of the number of rows, and further `scale`: 1 for a
 *   classification tree and the range of the response for a regression tree,
 *   by whose square the errors were divided. For trees for quantiles also
 *   `below` and `atOrBelow`, matrices with a row per complexity and a column
 *   per level: the number of left-out rows whose response lies below the
 *   quantile of their leaf, and at or below it. With `keepTrees` also
 *   `trees`, a list with one element per part: a list with the `tree` that
 *   was grown on the rows of the other parts and the `pruneAlpha` and
 *   `alpha` of its pruning sequence, or `NULL` for a part without rows.
 */
Rcpp::List cvErrors(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::IntegerVector &fold,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const Rcpp::NumericVector &at,
    const Rcpp::RObject &solver,
    const bool direct,
    const Rcpp::RObject &maxDepth,
    const double minImprovement,
    const Rcpp::RObject &quantiles,
    const std::string &criterion,
    const bool keepTrees,
    const double obliqueRowsPerFeature);

/**
 * @brief Compute the quantiles that the trees of a cross-validation predict for their left-out rows.
 *
 * The work of cvErrors() for trees for quantiles and a single complexity,
 * with the predictions in the place of their errors: the tree of every part,
 * as cvErrors() kept it, is cut back at the complexity and made monotone by
 * ICT, and the rows of the part receive the quantiles of the leaf that they
 * fall in. selectTree() in R calibrates the quantiles of the selected tree
 * with them.
 *
 * @param X The data frame with the features that was given to cvErrors().
 * @param fold The part of every row, as it was given to cvErrors().
 * @param at The complexity at which the tree of every part is cut back.
 *   Infinity selects the last step.
 * @param trees The element `trees` of the result of cvErrors() with
 *   `keepTrees`.
 * @return A matrix with a row per row of `X` and a column per level, in
 *   increasing order of the levels.
 */
Rcpp::NumericMatrix cvLeftOutQuantiles(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &fold,
    const double at,
    const Rcpp::List &trees);

/**
 * @brief Compute the spread of the leaf that the tree of a cross-validation has for every left-out row.
 *
 * As cvLeftOutQuantiles(), with the standard deviation of the responses in
 * the leaf in the place of its quantiles. The responses are those of the
 * rows that the tree of the part was grown on. selectTree() in R calibrates
 * the quantiles of the selected tree by a factor of the spread with them.
 *
 * @param X The data frame with the features that was given to cvErrors().
 * @param fold The part of every row, as it was given to cvErrors().
 * @param at The complexity at which the tree of every part is cut back.
 *   Infinity selects the last step.
 * @param trees The element `trees` of the result of cvErrors() with
 *   `keepTrees`.
 * @return Per row of `X` the standard deviation of the responses in its
 *   leaf, with the number of responses minus one as the divisor, and 0 for a
 *   leaf with a single response.
 */
Rcpp::NumericVector cvLeftOutSpread(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &fold,
    const double at,
    const Rcpp::List &trees);

/**
 * @brief The work of cvLeftOutQuantiles() and cvLeftOutSpread().
 *
 * The tree of every part is cut back at the complexity and made monotone by
 * ICT, and every row of the part receives what its leaf holds.
 *
 * @param X The data frame with the features that was given to cvErrors().
 * @param fold The part of every row, as it was given to cvErrors().
 * @param at The complexity at which the tree of every part is cut back.
 * @param trees The element `trees` of the result of cvErrors() with
 *   `keepTrees`.
 * @param spread Whether the rows receive the standard deviation of the
 *   responses of their leaf, in a single column, or its quantiles, in a
 *   column per level.
 * @return A matrix with a row per row of `X`.
 */
Rcpp::NumericMatrix leftOutValues(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &fold,
    const double at,
    const Rcpp::List &trees,
    const bool spread);
/**
 * @brief Describe the monotone tree of every step of a pruning sequence.
 *
 * For every step of the sequence the tree is cut back at the complexity of
 * the step and made monotone by a SequenceTree. The function gives the number
 * of leaves of that tree and its error on the training data: the mean
 * absolute error for a classification tree, from the class counts and the
 * labels of its leaves, and the mean squared error for a regression tree,
 * from the squared error of every leaf around its mean and the distance of
 * its value from that mean. These are the leaves and the error of the tree
 * of pruneTree() and ict() in R, without a tree object per step.
 *
 * @param tree A grown tree, an object of class `isotonicTree` before
 *   relabelling, as the constructor of SequenceTree uses it. Of a regression
 *   tree the function also uses the column `sse` of `nodes`.
 * @param pruneAlpha Per row of the node table the complexity at which the
 *   node becomes a leaf, `NA` for a leaf of the grown tree, as
 *   pruneSequence() returns it.
 * @param stepAlpha The complexities of the steps of the pruning sequence, in
 *   increasing order.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @param direct The version of ICT for a classification tree, as in
 *   ictRounds(). Not used for a regression tree.
 * @return A list with, per step, `leaves`, the number of leaves of the
 *   monotone tree, and `error`, its error on the training data.
 */
Rcpp::List sequenceTable(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const Rcpp::RObject &solver,
    const bool direct);

/**
 * @brief Compute the errors of the left-out rows of one fold for every step of a pruning sequence.
 *
 * For every complexity in `at` the tree of the fold is cut back and made
 * monotone by a SequenceTree.
 *
 * A left-out row falls in one leaf of the grown tree, and in every pruned
 * tree it falls in the leaf that this leaf is or was merged into. The rows
 * are therefore sent down the grown tree once, by the caller, and every step
 * looks up the leaf and its label. The error of a row is the absolute
 * difference of the class codes for a classification tree and the squared
 * difference of the values for a regression tree.
 *
 * The result is the same as that of pruneTree(), ict() and predict() in R
 * for every step. The tests use the function to check that.
 *
 * @param tree The tree grown on the rows of the fold, an object of class
 *   `isotonicTree` before relabelling, as the constructor of SequenceTree
 *   uses it.
 * @param pruneAlpha Per row of the node table the complexity at which the
 *   node becomes a leaf, `NA` for a leaf of the grown tree, as
 *   pruneSequence() returns it.
 * @param stepAlpha The complexities of the steps of the pruning sequence of
 *   the fold, in increasing order.
 * @param at The complexities at which the tree is cut back, one per column of
 *   the result. Infinity selects the last step.
 * @param leafRow Per left-out row the row of the node table, counted from 1,
 *   of the leaf of the grown tree that it falls in.
 * @param response Per left-out row its response: the class code counted from
 *   1, or the numeric response of a regression tree.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @param direct The version of ICT for a classification tree, as in
 *   ictRounds(). Not used for a regression tree.
 * @return A matrix with one row per left-out row and one column per
 *   complexity in `at`, holding the errors.
 */
Rcpp::NumericMatrix cvFoldErrors(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const Rcpp::NumericVector &at,
    const Rcpp::IntegerVector &leafRow,
    const Rcpp::NumericVector &response,
    const Rcpp::RObject &solver,
    const bool direct);

/**
 * @brief Grow a tree on some of the rows of the data.
 *
 * Gives the R side access to growClassificationTree() and
 * growRegressionTree(), which grow the tree of a fold from the rows of that
 * fold. The tests use it to compare such a tree with the tree grown on a data
 * frame that holds only those rows.
 *
 * The arguments are validated as by classificationTree() and
 * regressionTree().
 *
 * @param X A DataFrame containing the feature data.
 * @param y A factor for a classification tree, or a numeric or integer vector
 *   for a regression tree, with one element per row of `X`.
 * @param rows The rows of `X` to grow the tree on, counted from 1 and in
 *   increasing order.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`.
 * @param minLeafSize The minimum number of samples required in a leaf node, a whole number of at least 1.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List growOnRows(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::IntegerVector &rows,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize);

#endif // CROSS_VALIDATION_H
