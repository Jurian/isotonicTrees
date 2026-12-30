// regression_tree.h
//
// Interface of the regression tree. It declares RegressionEnv, which supplies
// the mean squared error as cost and the number of rows, the sum and the sum
// of squares of the response as the summary of a set of rows, RegressionNode,
// which adds the mean and the sum of squared errors to a node, and the
// functions that grow the tree. PinballEnv of pinball_env.h derives from
// RegressionEnv. The implementation is in regression_tree.cpp.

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
 * With GrowSettings::pinballSplits a PinballEnv (pinball_env.h) takes the place
 * of this class.
 */
class RegressionEnv : public Env {
public:
  /**
   * @brief Prepares the split search of a node.
   *
   * Standardizes the response over the rows of the node and sets `costUnit`.
   * Responses that differ by no more than their rounding count as equal.
   *
   * @param bucket The row indices of the node.
   */
  void prepareNode(const std::vector<size_t> &bucket) override;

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
   * rows, the sum and the sum of squares of the standardized response.
   *
   * @return A vector with three zeros.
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
   * @param summary The number of rows, the sum and the sum of squares of the standardized response.
   * @return The mean squared error, 0 when there are no rows.
   */
  double costOfSummary(const std::vector<double> &summary) const override;

  /**
   * @brief Whether the levels of an unordered factor can be sorted for the split search.
   *
   * For squared error the best subset of levels is always one of the splits
   * along the levels sorted by their mean response (Fisher, 1958; Breiman et
   * al., 1984, section 8.8).
   *
   * @return Always true.
   */
  bool hasLevelOrder() const override;

  /**
   * @brief The mean response of the rows of a factor level.
   *
   * @param summary The summary of the rows of the level.
   * @return The mean of the standardized response.
   */
  double levelKey(const std::vector<double> &summary) const override;

protected:
  /**
   * @brief The response standardized over the node that is searched. One element per row of the data, of which only the rows of the node are valid.
   */
  Rcpp::NumericVector standardized;

  /**
   * @brief Standardizes the response over the rows of a node.
   *
   * @param bucket The row indices of the node.
   * @return The standard deviation of the response in the node as a share of that in the root, and 1 when the response is constant in the root.
   */
  double standardizeNode(const std::vector<size_t> &bucket);

private:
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
