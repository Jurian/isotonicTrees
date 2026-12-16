// regression_tree.h
//
// Interface of the regression tree. It declares RegressionEnv, which supplies
// the mean squared error as cost and the number of rows, the sum and the sum
// of squares of the response as the summary of a set of rows, RegressionNode,
// which adds the mean and the sum of squared errors to a node, and the
// functions that grow the tree. The implementation is in regression_tree.cpp.
// The header builds on the shared structures in class_defs.h, the split
// search in split_logic.h, the helpers in utils.h and the order on the leaves
// in leaf_order.h.

#ifndef REGRESSION_TREE_H
#define REGRESSION_TREE_H

#include "class_defs.h"
#include "split_logic.h"
#include "utils.h"
#include "leaf_order.h"

/**
 * @brief Environment for growing a regression tree.
 *
 * The RegressionEnv class holds the data and parameters of a regression tree
 * and supplies the mean squared error as the cost of a set of rows.
 *
 * The split search works on a standardized copy of the response, with mean 0
 * and standard deviation 1 over all rows. The member `y` of Env refers to that
 * copy. Standardizing leaves the best split of every node unchanged. It makes
 * the cost of the root equal to 1, so that the margin of the split search has
 * the same meaning for every scale of the response, and it keeps the sums of
 * squares small, which limits rounding. The mean and the sum of squared
 * errors that a node reports are computed from the response as it was given.
 */
class RegressionEnv : public Env<REALSXP> {
public:
  /**
   * @brief The response as it was given, one value per row.
   */
  const Rcpp::NumericVector &response;

  /**
   * @brief The levels of the quantiles that the nodes report, in hundredths and in increasing order. Empty for the mean.
   *
   * The grower sets them.
   */
  std::vector<int> percents;

  /**
   * @brief Whether the split search works on the pinball loss. The grower sets it.
   *
   * The cost of a set of rows is then the pinball loss of the standardized
   * response around its quantiles, per row and averaged over the levels of
   * `percents`.
   *
   * The summary of a set of rows describes its histogram over the distinct
   * responses of the node that is searched, which prepareNode() lists: per
   * distinct response the number of rows and their sum. With K distinct
   * responses it holds 2K + 2 numbers. The first K are a Fenwick tree of the
   * numbers of rows, and the next K a Fenwick tree of the sums: element i,
   * counted from 1, holds the total over the i & -i distinct responses that
   * end at the i-th. The last two numbers are the number of rows and the sum
   * of the whole set. Adding or removing a row touches about log K elements,
   * and a quantile and the loss around it follow from one walk down the
   * tree, in about log K steps. Every element is a sum over a fixed range of
   * the histogram, so the summary of two disjoint sets is the element-wise
   * sum of their summaries, as the split search requires.
   */
  bool pinballSplits = false;

  /**
   * @brief With the pinball loss: the largest power of two up to the number of distinct responses of the node, where the walk down a Fenwick tree starts.
   */
  size_t topStep = 0;

  /**
   * @brief With the pinball loss: the distinct standardized responses of the node that is searched, in increasing order.
   */
  std::vector<double> distinct;

  /**
   * @brief With the pinball loss: per row of the node that is searched the position of its response in `distinct`.
   *
   * One element per row of the data, of which only the rows of the node are valid.
   */
  std::vector<size_t> rankOf;

  /**
   * @brief Prepares the split search of a node.
   *
   * With the pinball loss it lists the distinct responses of the node and the
   * position of every row among them, which the summaries refer to. It must
   * be called before the cost of rows of the node is asked for. With the
   * squared error it does nothing.
   *
   * @param bucket The row indices of the node.
   */
  void prepareNode(const std::vector<size_t> &bucket);

  /**
   * @brief With the pinball loss: the position in `distinct` of the lower sample quantile of a set of rows.
   *
   * Walks down the Fenwick tree of the numbers of rows.
   *
   * @param summary The summary of a set of rows, which holds at least one row.
   * @param percent The level in hundredths.
   * @param rowsBelow Receives the number of rows of the set with a response below the quantile.
   * @param sumBelow Receives the sum of their responses.
   * @return The position of the smallest response with at least the share of the level of the rows at or below it.
   */
  size_t quantilePosition(const std::vector<double> &summary, const int percent, double &rowsBelow, double &sumBelow) const;

  /**
   * @brief Calculates the quantiles of a given bucket and the pinball loss around them.
   *
   * @param bucket The row indices of the bucket.
   * @param quantiles Receives the lower sample quantile of the response at every level of `percents` (lowerQuantile() of isotonic_quantiles.h).
   * @return The total pinball loss around those quantiles, averaged over the levels.
   */
  double quantileStats(const std::vector<size_t> &bucket, std::vector<double> &quantiles) const;

  /**
   * @brief Constructs the environment of a regression tree.
   *
   * @param X The DataFrame representing the feature matrix.
   * @param standardized The response with mean 0 and standard deviation 1, used by the split search.
   * @param response The response as it was given, used for the statistics of a node.
   * @param sortedColumns The sorted orderings of the columns of `X`.
   * @param monotoneCols Logical vector indicating which columns are monotonic.
   * @param minLeafSize The minimum number of samples required to form a leaf.
   * @param verbose Whether progress is printed to the console.
   */
  RegressionEnv(
    const Rcpp::DataFrame &X,
    const Rcpp::NumericVector &standardized,
    const Rcpp::NumericVector &response,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const bool verbose);

  /**
   * @brief Returns the summary of an empty set of rows: three zeros.
   *
   * The summary of a set of rows in a regression tree holds the number of
   * rows, the sum and the sum of squares of the standardized response. With
   * the pinball loss it describes the histogram over `distinct`, see
   * `pinballSplits`.
   *
   * @return A vector with three zeros, or with two zeros per distinct response and two more.
   */
  std::vector<double> emptySummary() const override;

  /**
   * @brief Adds a row to the summary of a set of rows.
   *
   * @param summary The summary to update.
   * @param row The index of the row that joins the set.
   */
  void addRow(std::vector<double> &summary, const size_t row) const override;

  /**
   * @brief Removes a row from the summary of a set of rows.
   *
   * @param summary The summary to update.
   * @param row The index of the row that leaves the set.
   */
  void removeRow(std::vector<double> &summary, const size_t row) const override;

  /**
   * @brief Calculates the mean squared error of a set of rows around its mean.
   *
   * With n rows, sum s and sum of squares q, the mean squared error is
   * q / n - (s / n)^2. The split search weighs the cost of each child by its
   * share of the rows, so it minimizes the sum of squared errors of the two
   * children, which is the usual criterion of a regression tree.
   *
   * With the pinball loss the cost is the pinball loss of the rows around
   * their quantiles, per row and averaged over the levels.
   *
   * @param summary The number of rows, the sum and the sum of squares of the standardized response, or the summary of the histogram.
   * @return The mean squared error or the mean pinball loss, 0 when there are no rows.
   */
  double costOfSummary(const std::vector<double> &summary) const override;

  /**
   * @brief Whether the levels of an unordered factor can be sorted for the split search.
   *
   * For squared error the best subset of levels is always one of the splits
   * along the levels sorted by their mean response (Fisher, 1958; Breiman et
   * al., 1984, section 8.8). With the pinball loss the levels are sorted by
   * their quantile of the main level. No proof is known to us that the best
   * subset is then among the splits along the sorted levels, so the search of
   * an unordered factor is a heuristic there.
   *
   * @return Always true.
   */
  bool hasLevelOrder() const override;

  /**
   * @brief The share of its cost by which a candidate split must lie below the best split found so far.
   *
   * The pinball loss of a split is a sum of distances to order statistics,
   * and different splits often have exactly the same loss, which the sums
   * then give with different rounding. With a margin of one part in a
   * thousand million the first of such splits is kept: the lowest split
   * value of the first feature.
   *
   * @return 1e-9 for splits on the pinball loss, and 0 otherwise.
   */
  double tieMargin() const override;

  /**
   * @brief The mean response of the rows of a factor level.
   *
   * @param summary The summary of the rows of the level.
   * @return The mean of the standardized response, or its quantile of the main level with the pinball loss.
   */
  double levelKey(const std::vector<double> &summary) const override;

  /**
   * @brief Calculates the mean and the sum of squared errors of a given bucket.
   *
   * Both are computed from the response as it was given.
   *
   * @param bucket A vector of size_t representing the indices of the samples in the bucket.
   * @return A map with keys "value" and "sse" containing the mean of the response and the sum of squared deviations from that mean, respectively.
   */
  std::map<std::string, double> calculateNodeStats(const std::vector<size_t> &bucket) const override;
};


/**
 * @brief Represents a node in a regression tree.
 *
 * The RegressionNode class is a specialized type of Node used for regression tasks.
 * It adds the fitted value and the sum of squared errors of the node.
 */
class RegressionNode : public Node {
public:
  /**
   * @brief The fitted value of this node: the mean of the response over its rows.
   *
   * The mean minimizes the squared error. In a tree for quantiles the value
   * is the quantile of the main level (mainLevel() of quantile_tree.h).
   */
  double value;

  /**
   * @brief In a tree for quantiles: the quantile of the response over the rows of this node at every level.
   */
  std::vector<double> quantiles;

  /**
   * @brief The sum of squared deviations of the response from the fitted value of this node.
   *
   * In a tree for quantiles it holds the total pinball loss around the
   * quantiles, averaged over the levels.
   */
  double sse;

  /**
   * @brief Constructor for regression nodes.
   *
   * Initializes a regression node and computes its fitted value and its sum of squared errors.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of this node.
   * @param bucket The row indices that belong to this node.
   */
  RegressionNode(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket);
};

/**
 * @brief Builds a regression tree recursively.
 *
 * This function searches for the best split of a node, creates the two children
 * and calls itself on each of them. A node without an improving split becomes a leaf.
 *
 * @param tree Pointer to the Tree object.
 * @param parent Pointer to the node to split.
 * @param subIndex The row indices that belong to the node.
 * @param depth The depth of the node, with the root at depth 0. A node at the largest depth of the environment becomes a leaf.
 */
void buildRegressionTree(Tree* tree, Node* parent, const std::vector<size_t> &subIndex, const size_t depth);


/**
 * @brief Grows a regression tree from the given data.
 *
 * The tree is grown with the squared error as split criterion and returned as an
 * object of class `isotonicTree`: a list with the type, the node table, the
 * order on the leaves, the monotone features, the features and the settings.
 * The R documentation lives above the definition in regression_tree.cpp.
 *
 * The arguments are validated before any node is created: the response must
 * be a numeric or integer vector of finite values, and the other arguments
 * must pass checkGrowArguments() (utils.h).
 *
 * @param X A DataFrame containing the feature data. Each column represents a feature.
 * @param y The response, a numeric or integer vector. The length of this vector should match the number of rows in `X`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`. A `TRUE` value indicates that the corresponding feature should be constrained to be monotonic.
 * @param minLeafSize The minimum number of samples required in a leaf node, a whole number of at least 1.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @param maxDepth The largest depth of a node, with the root at depth 0: a whole number of at least 0, or `NULL` or infinity for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the cost of the root, from 0 to 1.
 * @param quantiles `NULL` for a tree of means, or the levels of the quantiles that the nodes report, which must pass quantilesPercents() (quantile_tree.h).
 * @param criterion The split criterion, which must pass pinballCriterion() (quantile_tree.h).
 * @return A list of class `isotonicTree`.
 */
Rcpp::List regressionTree(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const bool verbose,
    const Rcpp::RObject &maxDepth,
    const double minImprovement,
    const Rcpp::RObject &quantiles,
    const std::string &criterion
);

/**
 * @brief Grows a regression tree on some of the rows of the data.
 *
 * The part of regressionTree() that follows the validation of its arguments.
 * The root of the tree holds the given rows, and the other rows of the data
 * take no part: the response is standardized over the given rows only. The
 * columns are sorted over all rows of the data, once for all trees that are
 * grown on rows of the same data, and a node orders its own
 * rows by their position in that order, in which rows with the same value
 * keep the sequence of the data. The tree is therefore the one that
 * regressionTree() grows on a data frame with only the given rows, in the
 * same sequence.
 *
 * Stops when the response of one of the given rows is missing or infinite.
 *
 * @param X A DataFrame containing the feature data, which has passed checkGrowArguments() (utils.h).
 * @param response The response, one value per row of `X`.
 * @param rows The rows of `X` to grow the tree on, counted from 0 and in increasing order. At least one row.
 * @param sortedColumns The sorted orderings of the columns of `X`, computed with the same `monotoneCols`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`.
 * @param minLeafSize The minimum number of samples required in a leaf node.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @param maxDepth The largest depth of a node, with the root at depth 0, which has passed checkStoppingRules() (utils.h). Infinite for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the cost of the root, which has passed checkStoppingRules(). The root is the node of the given rows.
 * @param percents The levels of the quantiles that the nodes report, in hundredths and in increasing order, or no levels for the mean. A tree for quantiles has one column per level and the column `loss` in the place of `sse`, and the elements `quantiles` and `training` (quantile_tree.h); the rows that are not given have no leaf there.
 * @param pinballSplits Whether the splits are chosen on the pinball loss averaged over the levels, which needs at least one level. The settings of the tree then hold the element `criterion`.
 * @param obliqueRowsPerFeature The number of rows per feature that a node needs for an oblique split, or 0 for a tree without oblique splits.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List growRegressionTree(
    const Rcpp::DataFrame &X,
    const Rcpp::NumericVector &response,
    const std::vector<size_t> &rows,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const bool verbose,
    const double maxDepth = R_PosInf,
    const double minImprovement = 0.0,
    const std::vector<int> &percents = std::vector<int>(),
    const bool pinballSplits = false,
    const double obliqueRowsPerFeature = 0.0
);

#endif // REGRESSION_TREE_H
