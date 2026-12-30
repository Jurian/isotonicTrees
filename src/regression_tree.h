// regression_tree.h
//
// Interface of the regression tree. It declares RegressionEnv, which supplies
// the mean squared error as cost and the number of rows, the sum and the sum
// of squares of the response as the summary of a set of rows, RegressionNode,
// which adds the mean and the sum of squared errors to a node, and the
// functions that grow the tree. The implementation is in regression_tree.cpp.

#ifndef REGRESSION_TREE_H
#define REGRESSION_TREE_H

#include "class_defs.h"

/**
 * @brief Environment for growing a regression tree.
 *
 * The RegressionEnv class holds the data and parameters of a regression tree
 * and supplies the mean squared error as the cost of a set of rows.
 *
 * The split search works on a standardized copy of the response, which
 * responseOf() returns. prepareNode() gives it mean 0 and standard
 * deviation 1 over the rows of the node that is searched. Standardizing
 * leaves the best split of a node unchanged. It makes the squared error of
 * every node equal to 1, so that the margin of the split search has the same
 * meaning for every scale of the response and in every node, and it keeps the
 * rounding of the sums of squares small. With one standardization for the
 * whole tree a single extreme response would push the differences between all
 * other responses below that margin. The mean and the sum of squared errors
 * that a node reports are computed from the response as it was given.
 *
 * With GrowSettings::pinballSplits the cost of a set of rows is the pinball
 * loss of the standardized response around its quantiles, per row and
 * averaged over the levels. The summary of a set of rows then describes its
 * histogram over the distinct responses of the node that is searched, which
 * prepareNode() lists: per distinct response the number of rows and their sum.
 * With K distinct responses it holds 2K + 2 numbers. The first K are a Fenwick
 * tree of the numbers of rows, and the next K a Fenwick tree of the sums:
 * element i, counted from 1, holds the total over the i & -i distinct
 * responses that end at the i-th. The last two numbers are the number of rows
 * and the sum of the whole set. Adding or removing a row touches about log K
 * elements, and a quantile and the loss around it follow from one walk down
 * the tree, in about log K steps. Every element is a sum over a fixed range of
 * the histogram, so the summary of two disjoint sets is the element-wise sum
 * of their summaries, as the split search requires.
 */
class RegressionEnv : public Env {
public:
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
   * Standardizes the response over the rows of the node and sets `costUnit`.
   * Responses that differ by no more than their rounding count as equal. With
   * the pinball loss it also lists the distinct responses of the node and the
   * position of every row among them, which the summaries refer to.
   *
   * @param bucket The row indices of the node.
   */
  void prepareNode(const std::vector<size_t> &bucket) override;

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
   * @param quantiles Receives the lower sample quantile of the response at every level of the settings (lowerQuantile() of isotonic_quantiles.h).
   * @return The total pinball loss around those quantiles, averaged over the levels.
   */
  double quantileStats(const std::vector<size_t> &bucket, std::vector<double> &quantiles) const;

  /**
   * @brief Constructs the environment of a regression tree.
   *
   * @param data The data that the tree is grown on, with a numeric response. The statistics of a node are computed from that response.
   * @param settings The settings that the tree is grown with.
   * @param rootDeviation The standard deviation of the response over the rows of the root, 0 for a constant response.
   */
  RegressionEnv(const TrainingData &data, const GrowSettings &settings, const double rootDeviation);

  /**
   * @brief Creates a RegressionNode.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of the node.
   * @param bucket The row indices that belong to the node.
   * @return The new node.
   */
  std::unique_ptr<Node> createNode(Node* parent, std::vector<FeatureSpace> &featureSpaces, const std::vector<size_t> &bucket) const override;

  /**
   * @brief The standardized response of a row.
   *
   * @param row The index of a row of the node that is searched.
   * @return The response, standardized over that node.
   */
  double responseOf(const size_t row) const override;

  /**
   * @brief Returns the summary of an empty set of rows: three zeros.
   *
   * The summary of a set of rows in a regression tree holds the number of
   * rows, the sum and the sum of squares of the standardized response. With
   * the pinball loss it describes the histogram over `distinct`, see
   * the description of this class.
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

private:
  /**
   * @brief The response standardized over the node that is searched. One element per row of the data, of which only the rows of the node are valid.
   */
  Rcpp::NumericVector standardized;

  /**
   * @brief The standard deviation of the response over the rows of the root.
   */
  const double rootDeviation;

  /**
   * @brief Adds a row to a summary or removes it.
   *
   * @param summary The summary to update.
   * @param row The index of the row.
   * @param sign 1 to add the row and -1 to remove it.
   */
  void updateSummary(std::vector<double> &summary, const size_t row, const double sign) const;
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
  double error;

  /**
   * @brief Constructor for regression nodes.
   *
   * Initializes a regression node and computes its fitted value and its sum of squared errors.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of this node.
   * @param bucket The row indices that belong to this node.
   * @param env The environment of the tree.
   */
  RegressionNode(
    Node* parent,
    std::vector<FeatureSpace> &featureSpaces,
    const std::vector<size_t> &bucket,
    const RegressionEnv &env);
};

/**
 * @brief Grows a regression tree from the given data.
 *
 * The tree is grown with the squared error as split criterion and returned as an
 * object of class `isotonicTree`: a list with the type, the node table, the
 * order on the leaves, the monotone features, the features and the settings.
 * The R documentation lives above the definition in regression_tree.cpp.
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
 * @param oblique Whether oblique splits are tried, as for readSettings() (training_data.h).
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
    const std::string &criterion,
    const Rcpp::RObject &oblique
);

/**
 * @brief Grows a regression tree on some of the rows of the data.
 *
 * The response is standardized over the given rows only, so the other rows
 * take no part in any way.
 *
 * A tree for quantiles has one column per level and the column `loss` in the
 * place of `sse`, and the elements `quantiles` and `training`
 * (quantile_tree.h). The rows that are not given have no leaf there.
 *
 * @param data The data, with a numeric response.
 * @param rows The rows of the root, counted from 0 and in increasing order. At least one row.
 * @param settings The settings of the tree.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List growRegressionTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings);

#endif // REGRESSION_TREE_H
