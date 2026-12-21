// relabel.h
//
// Relabelling of the leaves of a finished tree, so that the tree becomes
// monotone (section 4.2 of the ICT paper). monotoneLabels() holds the method
// itself, on plain vectors, so that the rounds of ICT in ict.h can use it as well.
// relabelLeaves() applies it to the tree object of the R side, like
// predictLeaves() in prediction.h, so it needs no Tree or Node objects. The
// isotonic regression is computed by the solver of isotonic_regression.h, or
// by a solver written in R that the user supplies. The implementation is in
// relabel.cpp.

#ifndef RELABEL_H
#define RELABEL_H

#include <cstddef>
#include <utility>
#include <vector>
#include <Rcpp.h>

/**
 * @brief The smallest median of a class distribution.
 *
 * Used for the label of a node from its own class counts, as when a tree is
 * grown, when ICT prunes a node, and for the risk of a node in the pruning
 * sequence.
 *
 * @param counts The number of observations of every class.
 * @return The first class, counted from 1, whose cumulative count reaches
 *   half of the total.
 */
int smallestMedian(const std::vector<double> &counts);

/**
 * @brief Read the class counts of every node from a node table.
 *
 * @param nodes The node table of a tree object, with one column `n_<class>`
 *   per class.
 * @param classes The classes of the tree, in their order.
 * @return One vector per class, with the count of that class in every node,
 *   in the order of the node table.
 */
std::vector<Rcpp::NumericVector> readClassCounts(const Rcpp::List &nodes, const Rcpp::CharacterVector &classes);

/**
 * @brief Find the leaves whose adjusted cumulative share reaches one half, per class threshold.
 *
 * For a class threshold i the cumulative share F_i of a leaf is replaced by
 * its antitonic regression over the order on the leaves, as monotoneLabels()
 * describes. This function gives the leaves for which that adjusted share is
 * at least 0.5. The built-in solver finds them with one maximum flow per
 * threshold (isotonicLevelSet() of isotonic_regression.h) and does not compute
 * the adjusted shares. A solver written in R computes the shares. A leaf gets
 * the first class at whose threshold it is found, and the last class when it
 * is found at none, see firstReached().
 *
 * @param counts The class counts of every leaf: counts[l][c] is the number of
 *   observations of class c + 1 in leaf l. Every leaf must hold at least one
 *   observation.
 * @param order The order on the leaves as pairs (a, b) of leaf positions,
 *   counted from 0, in which leaf a precedes leaf b.
 * @param needed Per class threshold, of which there is one less than there
 *   are classes, whether it is to be computed.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return Per class threshold, for every leaf whether its adjusted share
 *   reaches one half. A threshold that was not needed has an empty vector.
 */
std::vector<std::vector<bool>> monotoneThresholds(
    const std::vector<std::vector<double>> &counts,
    const std::vector<std::pair<size_t, size_t>> &order,
    const std::vector<bool> &needed,
    const Rcpp::RObject &solver);

/**
 * @brief The label of a leaf: the first class at whose threshold its adjusted share reaches one half.
 *
 * @param reaches Per class threshold, for every leaf whether its adjusted share reaches one half.
 * @param leaf The position of the leaf in those vectors.
 * @return The class, counted from 1. The last class when the share reaches one half at no threshold.
 */
template <typename Marks>
int firstReached(const std::vector<Marks> &reaches, const size_t leaf) {
  size_t c = 0;
  while (c < reaches.size() && !reaches[c][leaf]) c++;
  return static_cast<int>(c + 1);
}

/**
 * @brief The class counts of some leaves, as monotoneLabels() and monotoneThresholds() need them.
 *
 * @param counts One vector per class, with the count of that class in every node.
 * @param rows The rows of the leaves in the node table.
 * @return Per leaf, in the order of `rows`, the count of every class.
 */
std::vector<std::vector<double>> leafClassCounts(const std::vector<Rcpp::NumericVector> &counts, const std::vector<int> &rows);
/**
 * @brief Compute the monotone labels of a set of leaves.
 *
 * For every class threshold i = 1, ..., k - 1 the cumulative class share
 * F_i(t), the share of the observations in leaf t with a class of at most i,
 * is replaced by its antitonic regression over the order on the leaves, with
 * the leaf sizes as weights. Every leaf is then allocated to the smallest
 * class i whose adjusted share reaches 0.5 (equation 7 of the ICT paper),
 * with a margin of 1 / (4n) for n observations that absorbs rounding without
 * changing any exact result. The resulting labels respect the order on the
 * leaves, and among all labellings that do, they have the lowest absolute
 * error on the training data.
 *
 * With the built-in solver the adjusted shares are not computed: the leaves
 * whose adjusted share reaches 0.5 are found directly, with one maximum flow
 * per class threshold, by monotoneThresholds(). The
 * labels are the same. An R function that is given as solver computes the
 * regression itself. That function is called once per class
 * threshold with the arguments of isotonicRegression() in R: the shares, the
 * leaf sizes and a two-column matrix of leaf positions, counted from 1, in
 * which the fitted value of the first column must be at most that of the
 * second. It must return one finite fitted value per leaf.
 *
 * Either solver receives the pairs that reducePairs() of order_reduction.h
 * keeps, which have the same solution as all pairs of the order.
 *
 * @param counts The class counts of every leaf: counts[l][c] is the number of
 *   observations of class c + 1 in leaf l. Every leaf must hold at least one
 *   observation.
 * @param order The order on the leaves as pairs (a, b) of leaf positions,
 *   counted from 0, in which leaf a precedes leaf b.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return The label of every leaf as a class code counted from 1.
 */
std::vector<int> monotoneLabels(
    const std::vector<std::vector<double>> &counts,
    const std::vector<std::pair<size_t, size_t>> &order,
    const Rcpp::RObject &solver);

/**
 * @brief Compute the monotone fitted values of a set of leaves of a regression tree.
 *
 * The fitted values of the leaves are replaced by their isotonic regression
 * over the order on the leaves, with the leaf sizes as weights. The resulting
 * values respect the order on the leaves, and among all values that do, they
 * have the lowest squared error on the training data. Leaves that are pooled
 * get exactly the same value.
 *
 * The regression is computed by solveIsotonicRegression() unless an R
 * function is given as solver. That function is called once with the
 * arguments of isotonicRegression() in R: the values, the leaf sizes and a
 * two-column matrix of leaf positions, counted from 1, in which the fitted
 * value of the first column must be at most that of the second. Either
 * solver receives the pairs that reducePairs() of order_reduction.h keeps,
 * which have the same solution as all pairs of the order.
 *
 * A solver can break the order by a rounding error. Such a break is removed
 * by raising the later leaf of the pair to the value of the earlier leaf,
 * which makes the result exactly monotone. A break of more than one millionth
 * of the range of the values is an error of the solver and stops the call.
 *
 * @param values The fitted value of every leaf.
 * @param weights The size of every leaf, which must be positive.
 * @param order The order on the leaves as pairs (a, b) of leaf positions,
 *   counted from 0, in which leaf a precedes leaf b.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return The monotone fitted value of every leaf.
 */
std::vector<double> monotoneValues(
    const std::vector<double> &values,
    const std::vector<double> &weights,
    const std::vector<std::pair<size_t, size_t>> &order,
    const Rcpp::RObject &solver);

/**
 * @brief Compute the monotone fitted values of some leaves of a node table with monotoneValues().
 *
 * @param mean The mean of the observations of every node.
 * @param size The number of observations of every node.
 * @param rows The rows of the leaves in the node table.
 * @param order The order on those leaves, as pairs of positions in `rows`.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return The monotone fitted value of every leaf, in the order of `rows`.
 */
std::vector<double> leafMonotoneValues(
    const Rcpp::NumericVector &mean,
    const Rcpp::NumericVector &size,
    const std::vector<int> &rows,
    const std::vector<std::pair<size_t, size_t>> &order,
    const Rcpp::RObject &solver);

/**
 * @brief Compute the monotone quantiles of some leaves of a node table with solveIsotonicQuantiles().
 *
 * @param observations The responses of the leaf in every row, in increasing
 *   order. They are lent to the solver and are unchanged afterwards.
 * @param rows The rows of the leaves in the node table.
 * @param order The order on those leaves, as pairs of positions in `rows`.
 * @param percents The levels in hundredths, which are fitted one by one.
 * @return Per level the monotone quantile of every leaf, in the order of `rows`.
 */
std::vector<std::vector<double>> leafMonotoneQuantiles(
    std::vector<std::vector<double>> &observations,
    const std::vector<int> &rows,
    const std::vector<std::pair<size_t, size_t>> &order,
    const std::vector<int> &percents);

/**
 * @brief Compute the monotone fitted values of the leaves of a regression tree.
 *
 * Applies monotoneValues() to the leaves of a tree object. Internal nodes
 * keep their value.
 *
 * @param tree A tree object of class `isotonicTree` and type regression. The
 *   function uses its elements `nodes` (the columns `node`, `leaf`, `n` and
 *   `value`) and `leafOrder`.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @return The fitted value of every node, in the order of the node table.
 */
Rcpp::NumericVector relabelValues(const Rcpp::List &tree, const Rcpp::RObject &solver);

/**
 * @brief Compute the monotone labels of the leaves of a tree.
 *
 * Applies monotoneLabels() to the leaves of a tree object. Internal nodes keep
 * their label.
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

/**
 * @brief Compute the monotone quantiles of the leaves of a regression tree for quantiles.
 *
 * For every level of the tree the quantiles of the leaves are replaced by the
 * values that respect the order on the leaves and have the lowest pinball
 * loss on the training responses (solveIsotonicQuantiles() of
 * isotonic_quantiles.h). The levels are fitted one by one, and the values of
 * two levels do not cross. Internal nodes keep their values. Called from
 * relabel() in R.
 *
 * @param tree The tree object of the R side, with the elements `quantiles`
 *   and `training` (quantile_tree.h).
 * @return A list with one numeric vector per level, named as the columns of
 *   the node table, with the value of every row.
 */
Rcpp::List relabelQuantiles(const Rcpp::List &tree);

#endif // RELABEL_H
