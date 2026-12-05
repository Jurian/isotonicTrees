// ict.h
//
// The ICT algorithm (Algorithm 1 of the ICT paper): relabel the leaves of a
// tree, prune sibling leaves that end up with the same label, and repeat
// until the tree is monotone. ictLoop() works on the tree object of the R
// side, like relabelLeaves() in relabel.h, and uses monotoneLabels() from
// there for the relabelling. The implementation is in ict.cpp.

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
 * @return A list with, per row of the node table, `kept` (whether the node is
 *   still part of the tree), `leaf` and `label` (a class code counted from 1),
 *   and further `lower` and `upper`, the node numbers of the pairs of the new
 *   order on the leaves, `rounds`, the number of relabelling rounds, and
 *   `merged`, the number of pruned nodes.
 */
Rcpp::List ictLoop(const Rcpp::List &tree, const Rcpp::RObject &solver);

#endif // ICT_H
