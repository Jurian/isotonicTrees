// ict.h
//
// The ICT algorithm (Algorithm 1 of the ICT paper): relabel the leaves of a
// tree, prune sibling leaves that end up with the same label, and repeat
// until the tree is monotone. ictRounds() works on the tree object of the R
// side, like relabelLeaves() in relabel.h, and uses monotoneLabels() from
// there for the relabelling. It also offers a direct version that needs one
// round. ictRoundsRegression() runs the direct version on a regression tree,
// with fitted values in the place of labels. ictLabels() and ictValues() run
// the same rounds on an IctState that the caller built, which the
// cross-validation of cross_validation.h uses for every pruned tree of a
// fold. The implementation is in ict.cpp.

#ifndef ICT_H
#define ICT_H

#include <utility>
#include <vector>
#include <Rcpp.h>

/**
 * @brief The state of a tree during the rounds of ICT, per row of the node table.
 */
struct IctState {

  /**
   * @brief The number of rows of the node table.
   */
  int nNodes;

  /**
   * @brief The node number of every row.
   */
  std::vector<int> node;

  /**
   * @brief Whether a node is still part of the tree.
   */
  std::vector<bool> kept;

  /**
   * @brief Whether a node is a leaf of the current tree.
   */
  std::vector<bool> isLeaf;

  /**
   * @brief The row of the first child of every node, or -1 for a leaf of the grown tree.
   */
  std::vector<int> leftRow;

  /**
   * @brief The row of the second child of every node, or -1 for a leaf of the grown tree.
   */
  std::vector<int> rightRow;

  /**
   * @brief The order on the current leaves, as pairs of rows.
   *
   * The pairs are sorted and every pair occurs once, as sortPairs() leaves
   * them, so they reach the solver in a fixed sequence.
   */
  std::vector<std::pair<int, int>> pairs;

  /**
   * @brief The number of relabelling rounds so far.
   */
  int rounds;

  /**
   * @brief The number of pruned nodes so far.
   */
  int merged;
};

/**
 * @brief Sort the pairs of an order and keep every pair once.
 *
 * The pairs are sorted by their first row and then by their second row. A
 * vector that is sorted once takes the place of a set, which would allocate
 * memory for every pair.
 *
 * @param pairs The pairs, which are sorted in place.
 */
void sortPairs(std::vector<std::pair<int, int>> &pairs);

/**
 * @brief Read the structure of a tree and the order on its leaves from a tree object.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses the
 *   columns `node`, `left`, `right` and `leaf` of its element `nodes`, and its
 *   element `leafOrder`.
 * @return The state of the tree before the first round.
 */
IctState readState(const Rcpp::List &tree);

/**
 * @brief Run the rounds of ICT on the state of a classification tree.
 *
 * The rounds that ictRounds() describes, on a state that the caller built.
 * The state is updated: after the call it tells which nodes are part of the
 * tree, which are leaves, and the order on those leaves.
 *
 * @param state The state of the tree, which is updated.
 * @param label The label of the node in every row, as a class code counted
 *   from 1.
 * @param counts One vector per class, with the count of that class in the
 *   node of every row.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @param direct Whether a pruned node keeps the label that its two children
 *   share. Otherwise it gets the smallest median of its own class
 *   distribution, as in the paper.
 * @return The label of the node in every row after the rounds.
 */
std::vector<int> ictLabels(
    IctState &state,
    const std::vector<int> &label,
    const std::vector<Rcpp::NumericVector> &counts,
    const Rcpp::RObject &solver,
    const bool direct,
    const std::vector<int>* relabelled = nullptr);

/**
 * @brief Run the rounds of ICT on the state of a regression tree.
 *
 * The rounds that ictRoundsRegression() describes, on a state that the caller
 * built. The state is updated: after the call it tells which nodes are part
 * of the tree, which are leaves, and the order on those leaves.
 *
 * @param state The state of the tree, which is updated.
 * @param value The fitted value of the node in every row.
 * @param mean The mean of the observations of the node in every row.
 * @param size The number of observations of the node in every row.
 * @param solver `NULL` for the built-in solver, or an R function with the
 *   signature of isotonicRegression().
 * @param relabelled A null pointer, or the fitted value of every current
 *   leaf after relabelling, per row, when the caller has computed the
 *   isotonic regression of the leaf means already. The first round then
 *   takes these values in place of a regression of its own.
 * @return The fitted value of the node in every row after the rounds.
 */
std::vector<double> ictValues(
    IctState &state,
    const std::vector<double> &value,
    const Rcpp::NumericVector &mean,
    const Rcpp::NumericVector &size,
    const Rcpp::RObject &solver,
    const std::vector<double>* relabelled = nullptr);

/**
 * @brief Run ICT on the state of a regression tree for quantiles.
 *
 * As ictValues(), with the monotone quantiles of the responses of the leaves
 * (solveIsotonicQuantiles() of isotonic_quantiles.h) in the place of the
 * isotonic regression of the leaf means. A pair of leaves violates the order
 * when it does so at one of the levels, and the leaves are then relabelled
 * at every level. Two sibling leaves are merged when their values are equal
 * at every level, and the merged node keeps those values and receives the
 * responses of both.
 *
 * @param state The state of the tree, which is updated.
 * @param value Per level the fitted value of the node in every row.
 * @param observations The responses of the leaf in every row in increasing
 *   order. They are moved to a merged node, so the vector describes the
 *   leaves of the tree after the rounds.
 * @param percents The levels of the quantiles in hundredths.
 * @param relabelled Optional: per level the monotone quantiles of the leaves
 *   of the state, per row, as the first round would compute them. The first
 *   round then takes them from here.
 * @param keepLeaves Whether two leaves that are merged keep their responses,
 *   so that the vector still describes the leaves of the state as it was
 *   given, next to the nodes that were merged. The responses are copied to
 *   the merged node in that case.
 * @return Per level the fitted value of the node in every row after the
 *   rounds.
 */
std::vector<std::vector<double>> ictQuantiles(
    IctState &state,
    const std::vector<std::vector<double>> &value,
    std::vector<std::vector<double>> &observations,
    const std::vector<int> &percents,
    const std::vector<std::vector<double>>* relabelled = nullptr,
    const bool keepLeaves = false);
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
