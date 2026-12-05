// relabel.h
//
// Relabelling of the leaves of a finished tree, so that the tree becomes
// monotone (section 4.2 of the ICT paper). relabelLeaves() works on the tree
// object of the R side, like predictLeaves() in prediction.h, so it needs no
// Tree or Node objects. It uses the isotonic regression solver of
// isotonic_regression.h, or a solver written in R that the user supplies.
// The implementation is in relabel.cpp.

#ifndef RELABEL_H
#define RELABEL_H

#include <Rcpp.h>

/**
 * @brief Compute the monotone labels of the leaves of a tree.
 *
 * For every class threshold i = 1, ..., k - 1 the cumulative class share
 * F_i(t), the share of the observations in leaf t with a class of at most i,
 * is replaced by its antitonic regression over the order on the leaves, with
 * the leaf sizes as weights. Every leaf is then allocated to the smallest
 * class i whose adjusted share reaches 0.5 (equation 7 of the ICT paper),
 * with a margin of 1 / (4n) for n observations that absorbs rounding without
 * changing any exact result. The resulting labels respect the
 * order on the leaves, and among all labellings that do, they have the lowest
 * absolute error on the training data.
 *
 * Internal nodes keep their label.
 *
 * The regression is computed by solveIsotonicRegression() unless an R
 * function is given as solver. That function is called once per class
 * threshold with the arguments of isotonicRegression() in R: the shares, the
 * leaf sizes and a two-column matrix of leaf positions, counted from 1, in
 * which the fitted value of the first column must be at most that of the
 * second. It must return one finite fitted value per leaf.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   elements `nodes` (the columns `node`, `leaf`, `label` and `n_<class>`),
 *   `leafOrder` and `classes`.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return The label of every node as a class code counted from 1, in the
 *   order of the node table.
 */
Rcpp::IntegerVector relabelLeaves(const Rcpp::List &tree, const Rcpp::RObject &solver);

#endif // RELABEL_H
