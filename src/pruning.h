// pruning.h
//
// Cost-complexity pruning of a grown tree (Breiman et al., 1984), with the
// absolute error as risk, as the ICT paper uses it (section 4.4).
// pruningSequence() works on the tree object of the R side, like
// relabelLeaves() in relabel.h, and returns the sequence in compact form: the
// complexity at which every internal node is pruned, and one row per tree of
// the sequence. pruneTree() in R cuts the tree back from that. The
// implementation is in pruning.cpp.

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
 *   element `nodes` (the columns `node`, `left`, `right`, `leaf` and
 *   `n_<class>`) and `classes`. The labels are not used.
 * @return A list with `pruneAlpha`, per row of the node table the complexity
 *   at which the node becomes a leaf (`NA` for a leaf of the grown tree), and
 *   `alpha`, `leaves` and `error`: per tree of the sequence its complexity,
 *   its number of leaves and its risk, the mean absolute error on the
 *   training data.
 */
Rcpp::List pruningSequence(const Rcpp::List &tree);

#endif // PRUNING_H