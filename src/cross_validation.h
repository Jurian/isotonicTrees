// cross_validation.h
//
// The work of selectTree() for one fold of the cross-validation: every tree
// of the pruning sequence of the fold is cut back, made monotone by ICT and
// judged on the rows that were left out. cvFoldErrors() does this for all
// steps in one call, on the state of ict.h, so that no tree object is built
// per step. The implementation is in cross_validation.cpp.

#ifndef CROSS_VALIDATION_H
#define CROSS_VALIDATION_H

#include <Rcpp.h>

/**
 * @brief Compute the errors of the left-out rows of one fold for every step of a pruning sequence.
 *
 * For every complexity in `at` the tree of the fold is cut back as
 * pruneTree() in R does: the step of the sequence of the fold is the last one
 * whose complexity is at most the given one, and every node that the sequence
 * prunes at or before that step becomes a leaf. The order on the leaves of
 * the grown tree is carried over by replacing every leaf by the leaf it falls
 * in. The pruned tree then goes through the rounds of ICT, with ictLabels()
 * or ictValues() of ict.h.
 *
 * A left-out row falls in one leaf of the grown tree, and in every pruned
 * tree it falls in the leaf that this leaf is or was merged into. The rows
 * are therefore sent down the grown tree once, by the caller, and every step
 * looks up the leaf and its label. The error of a row is the absolute
 * difference of the class codes for a classification tree and the squared
 * difference of the values for a regression tree.
 *
 * The result is the same as that of pruneTree(), ict() and predict() in R
 * for every step.
 *
 * @param tree The tree grown on the rows of the fold, an object of class
 *   `isotonicTree` before relabelling. The function uses its elements `nodes`
 *   (the columns `node`, `left`, `right`, `leaf`, and `label` and `n_<class>`
 *   or `value` and `n`), `leafOrder`, `classes` and `type`.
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

#endif // CROSS_VALIDATION_H
