// pinball_env.h
//
// Declares PinballEnv, the environment of a tree for quantiles whose splits are
// chosen on the pinball loss. It derives from RegressionEnv (regression_tree.h),
// which chooses the splits on the squared error, and differs from it in the
// summary of a set of rows and the cost of that summary. The implementation is
// in pinball_env.cpp.

#ifndef PINBALL_ENV_H
#define PINBALL_ENV_H

#include <vector>
#include "regression_tree.h"

/**
 * @brief Environment for growing a regression tree whose splits are chosen on the pinball loss.
 *
 * The cost of a set of rows is the pinball loss of the standardized response
 * around its quantiles, per row and averaged over the levels. The summary of a
 * set of rows describes its histogram over the distinct responses of the node
 * that is searched, which prepareNode() lists: per distinct response the
 * number of rows and their sum. With K distinct responses it holds 2K + 2
 * numbers. The first K are a Fenwick tree of the numbers of rows, and the next
 * K a Fenwick tree of the sums: element i, counted from 1, holds the total over
 * the i & -i distinct responses that end at the i-th. The last two numbers are
 * the number of rows and the sum of the whole set. Adding or removing a row
 * touches about log K elements, and a quantile and the loss around it follow
 * from one walk down the tree, in about log K steps. Every element is a sum
 * over a fixed range of the histogram, so the summary of two disjoint sets is
 * the element-wise sum of their summaries, as the split search requires.
 */
class PinballEnv : public RegressionEnv {
public:
  /**
   * @brief Constructs the environment, with the arguments of RegressionEnv.
   *
   * @param data The data that the tree is grown on, with a numeric response.
   * @param settings The settings that the tree is grown with, which hold at least one quantile level.
   * @param rootDeviation The standard deviation of the response over the rows of the root, 0 for a constant response.
   */
  PinballEnv(const TrainingData &data, const GrowSettings &settings, const double rootDeviation);

  /**
   * @brief Prepares the split search of a node.
   *
   * Standardizes the response as RegressionEnv does, and lists the distinct
   * responses of the node and the position of every row among them, which the
   * summaries refer to.
   *
   * @param bucket The row indices of the node.
   */
  void prepareNode(const std::vector<size_t> &bucket) override;

  /**
   * @brief Returns the summary of an empty set of rows.
   *
   * @return A vector with two zeros per distinct response and two more.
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
   * @brief Calculates the pinball loss of a set of rows around its quantiles.
   *
   * @param summary The summary of the set.
   * @return The loss per row, averaged over the levels, 0 when there are no rows.
   */
  double costOfSummary(const std::vector<double> &summary) const override;

  /**
   * @brief The share of its cost by which a candidate split must lie below the best split found so far.
   *
   * The pinball loss of a split is a sum of distances to order statistics,
   * and different splits often have exactly the same loss, which the sums
   * then give with different rounding. With a margin of one part in a
   * thousand million the first of such splits is kept: the lowest split
   * value of the first feature.
   *
   * @return Always 1e-9.
   */
  double tieMargin() const override;

  /**
   * @brief The quantile of the main level of the rows of a factor level.
   *
   * No proof is known to us that the best subset of the levels of an unordered
   * factor is among the splits along the levels sorted by this key, so the
   * search of such a factor is a heuristic for the pinball loss.
   *
   * @param summary The summary of the rows of the level.
   * @return The quantile of the standardized response.
   */
  double levelKey(const std::vector<double> &summary) const override;

private:
  /**
   * @brief The largest power of two up to the number of distinct responses of the node, where the walk down a Fenwick tree starts.
   */
  size_t topStep = 0;

  /**
   * @brief The distinct standardized responses of the node that is searched, in increasing order.
   */
  std::vector<double> distinct;

  /**
   * @brief Per row of the node that is searched the position of its response in `distinct`.
   *
   * One element per row of the data, of which only the rows of the node are valid.
   */
  std::vector<size_t> rankOf;

  /**
   * @brief The position in `distinct` of the lower sample quantile of a set of rows.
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
   * @brief Adds a row to a summary or removes it.
   *
   * @param summary The summary to update.
   * @param row The index of the row.
   * @param sign 1 to add the row and -1 to remove it.
   */
  void updateHistogram(std::vector<double> &summary, const size_t row, const double sign) const;
};

#endif // PINBALL_ENV_H
