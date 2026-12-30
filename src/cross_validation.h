// cross_validation.h
//
// The cross-validation of selectTree(). cvErrors() runs all folds in one call:
// for every fold it grows a tree on the rows of the fold, computes its pruning
// sequence, sends the left-out rows down the tree and adds up their errors for
// every step, for which a SequenceTree (sequence_tree.h) cuts the tree back and
// makes it monotone. sequenceTable() describes the monotone tree of every step
// of a sequence. cvFoldErrors() gives the errors of the left-out rows of one
// fold for a tree that the caller grew, and growOnRows() grows a tree on some
// of the rows of the data. Both serve the tests. The implementation is in
// cross_validation.cpp.

#ifndef CROSS_VALIDATION_H
#define CROSS_VALIDATION_H

#include <string>
#include <Rcpp.h>

/**
 * @brief Compute the cross-validated errors of every step of a pruning sequence.
 *
 * The rows of the data are divided into parts by `fold`. For every part a
 * tree is grown on the rows of the other parts, with growTree()
 * (tree_growing.h), and its pruning sequence is computed. The left-out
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
 * @param direct The version of ICT for a classification tree, as in
 *   ictRoundsClassification(). Not used for a regression tree.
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
 * @param oblique Whether the trees may have oblique splits, as for
 *   classificationTree() and regressionTree().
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
    const bool direct,
    const Rcpp::RObject &maxDepth,
    const double minImprovement,
    const Rcpp::RObject &quantiles,
    const std::string &criterion,
    const bool keepTrees,
    const Rcpp::RObject &oblique);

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
 * @param direct The version of ICT for a classification tree, as in
 *   ictRoundsClassification(). Not used for a regression tree.
 * @return A list with, per step, `leaves`, the number of leaves of the
 *   monotone tree, and `error`, its error on the training data.
 */
Rcpp::List sequenceTable(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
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
 * @param direct The version of ICT for a classification tree, as in
 *   ictRoundsClassification(). Not used for a regression tree.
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
    const bool direct);

/**
 * @brief Grow a tree on some of the rows of the data.
 *
 * Gives the R side access to growTree(), which grows the tree of a fold from the rows of that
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
