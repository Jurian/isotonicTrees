// relabel.h
//
// Relabelling of the leaves of a finished tree, so that the tree becomes
// monotone (section 4.2 of the ICT paper). relabelLeaves() works on the tree
// object of the R side, like predictLeaves() in prediction.h, so it needs no
// Tree or Node objects. It uses the isotonic regression solver of
// isotonic_regression.h. The implementation is in relabel.cpp.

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
 * class i whose adjusted share reaches 0.5. The resulting labels respect the
 * order on the leaves, and among all labellings that do, they have the lowest
 * absolute error on the training data.
 *
 * Internal nodes keep their label.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   elements `nodes` (the columns `node`, `leaf`, `label` and `n_<class>`),
 *   `leafOrder` and `classes`.
 * @return The label of every node as a class code counted from 1, in the
 *   order of the node table.
 */
Rcpp::IntegerVector relabelLeaves(const Rcpp::List &tree);

#endif // RELABEL_H
