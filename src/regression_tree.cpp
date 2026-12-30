// regression_tree.cpp
//
// Grows a binary regression tree with the squared error as split criterion,
// and returns it to R as an object of class `isotonicTree`. The file mirrors
// classification_tree.cpp. A tree for quantiles can be grown on the pinball
// loss as well, for which RegressionEnv keeps the histogram of the response
// of a set of rows in two Fenwick trees as its summary.
//
// The exported function regressionTree() reads its arguments into a
// TrainingData and a GrowSettings (training_data.h) and passes all rows of the
// data to growRegressionTree(). That function wraps the data in a
// RegressionEnv, which standardizes the response per node for the split search,
// and grows the nodes with growNodes() (tree_growing.h). Every RegressionNode
// computes its fitted value (the mean of the response over its rows) and its
// sum of squared errors when it is created, or its quantiles and their pinball
// loss. The columns shared by all tree types are then extended with these, and
// treeObject() (utils.h) assembles the tree object.

#include <algorithm>
#include <cmath>
#include <limits>
#include "quantile_tree.h"
#include "isotonic_quantiles.h"
#include "prediction.h"
#include "regression_tree.h"
#include "tree_growing.h"
#include "utils.h"

/**
 * @brief The mean of a set of values and the sum of the squared deviations from it.
 */
struct MeanAndError {
  double mean;
  double sse;
};

// The mean and the squared error of the response over some rows
static MeanAndError meanAndError(const Rcpp::NumericVector &response, const std::vector<size_t> &rows) {

  const double n = static_cast<double>(rows.size());
  double sum = 0.0;
  double lowest = response[rows.front()];
  double highest = lowest;
  for (const size_t row : rows) {
    const double value = response[row];
    sum += value;
    lowest = std::min(lowest, value);
    highest = std::max(highest, value);
  }

  // Equal values have that value as their mean. Taking it directly keeps the
  // rounding of the sum out of the deviations, which matters for very large
  // values. The sum of very large values can also overflow while their mean
  // is an ordinary number, and the mean is then added up from the shares of
  // the rows.
  MeanAndError result = {sum / n, 0.0};
  if (lowest == highest) {
    result.mean = lowest;
  } else if (!R_FINITE(result.mean)) {
    result.mean = 0.0;
    for (const size_t row : rows) {
      result.mean += response[row] / n;
    }
  }

  // The deviations are taken from the mean itself, which loses less precision
  // than subtracting two large sums
  for (const size_t row : rows) {
    const double deviation = response[row] - result.mean;
    result.sse += deviation * deviation;
  }
  return result;
}

RegressionEnv::RegressionEnv(const TrainingData &data, const GrowSettings &settings, const double rootDeviation)
  : Env(data, settings), standardized(data.X.nrow()), rootDeviation(rootDeviation) {}

std::unique_ptr<Node> RegressionEnv::createNode(Node* parent, std::vector<FeatureSpace> &featureSpaces, const std::vector<size_t> &bucket) const {
  return std::make_unique<RegressionNode>(parent, featureSpaces, bucket, *this);
}

void RegressionEnv::prepareNode(const std::vector<size_t> &bucket) {

  const Rcpp::NumericVector &response = this->data.response;
  const MeanAndError stats = meanAndError(response, bucket);
  double deviation = std::sqrt(stats.sse / static_cast<double>(bucket.size()));

  // Differences of the size of the rounding of the responses say nothing
  double largest = 0.0;
  for (const size_t row : bucket) {
    largest = std::max(largest, std::fabs(response[row]));
  }
  if (deviation <= 2.0 * std::numeric_limits<double>::epsilon() * largest) deviation = 0.0;

  for (const size_t row : bucket) {
    this->standardized[row] = deviation > 0.0 ? (response[row] - stats.mean) / deviation : 0.0;
  }

  // The squared error is in squared units of the response, the pinball loss
  // in units of the response
  const double unit = this->rootDeviation > 0.0 ? deviation / this->rootDeviation : 1.0;
  this->costUnit = this->settings.pinballSplits ? unit : unit * unit;

  if (!this->settings.pinballSplits) return;

  this->distinct.clear();
  this->distinct.reserve(bucket.size());
  for (const size_t row : bucket) {
    this->distinct.push_back(this->standardized[row]);
  }
  std::sort(this->distinct.begin(), this->distinct.end());
  this->distinct.erase(std::unique(this->distinct.begin(), this->distinct.end()), this->distinct.end());

  this->rankOf.resize(this->standardized.size());
  for (const size_t row : bucket) {
    this->rankOf[row] = std::lower_bound(this->distinct.begin(), this->distinct.end(), this->standardized[row]) - this->distinct.begin();
  }

  this->topStep = 1;
  while (this->topStep * 2 <= this->distinct.size()) this->topStep *= 2;
}

size_t RegressionEnv::quantilePosition(const std::vector<double> &summary, const int percent, double &rowsBelow, double &sumBelow) const {
  const size_t nValues = this->distinct.size();

  // The number of rows at or below the quantile, as in lowerQuantile()
  const size_t total = static_cast<size_t>(std::llround(summary[2 * nValues]));
  double needed = static_cast<double>(std::max<size_t>((static_cast<size_t>(percent) * total + 99) / 100, 1));

  // The walk passes the largest stretch of distinct responses that holds
  // fewer rows than needed. The numbers of rows are whole, so the
  // comparisons are exact.
  size_t position = 0;
  rowsBelow = 0.0;
  sumBelow = 0.0;
  for (size_t step = this->topStep; step > 0; step /= 2) {
    const size_t next = position + step;
    if (next <= nValues && summary[next - 1] < needed) {
      position = next;
      needed -= summary[next - 1];
      rowsBelow += summary[next - 1];
      sumBelow += summary[nValues + next - 1];
    }
  }
  return std::min(position, nValues - 1);
}

double RegressionEnv::responseOf(const size_t row) const {
  return this->standardized[row];
}

std::vector<double> RegressionEnv::emptySummary() const {
  if (this->settings.pinballSplits) return std::vector<double>(2 * this->distinct.size() + 2, 0.0);
  return std::vector<double>(3, 0.0);
}

void RegressionEnv::addRow(std::vector<double> &summary, const size_t row) const {
  this->updateSummary(summary, row, 1.0);
}

void RegressionEnv::removeRow(std::vector<double> &summary, const size_t row) const {
  this->updateSummary(summary, row, -1.0);
}

void RegressionEnv::updateSummary(std::vector<double> &summary, const size_t row, const double sign) const {
  const double value = this->standardized[row];

  if (this->settings.pinballSplits) {
    const size_t nValues = this->distinct.size();
    for (size_t i = this->rankOf[row] + 1; i <= nValues; i += i & (~i + 1)) {
      summary[i - 1] += sign;
      summary[nValues + i - 1] += sign * value;
    }
    summary[2 * nValues] += sign;
    summary[2 * nValues + 1] += sign * value;
    return;
  }

  summary[0] += sign;
  summary[1] += sign * value;
  summary[2] += sign * (value * value);
}

double RegressionEnv::costOfSummary(const std::vector<double> &summary) const {

  if (this->settings.pinballSplits) {
    const size_t nValues = this->distinct.size();
    const double rows = summary[2 * nValues];
    if (rows == 0.0) return 0.0;
    const double sum = summary[2 * nValues + 1];

    // The rows below the quantile lose their distance to it times one minus
    // the level, and the rows from the quantile up theirs times the level
    double loss = 0.0;
    for (const int percent : this->settings.percents) {
      const double level = percent / 100.0;
      double rowsBelow, sumBelow;
      const double quantile = this->distinct[this->quantilePosition(summary, percent, rowsBelow, sumBelow)];
      const double below = quantile * rowsBelow - sumBelow;
      const double above = (sum - sumBelow) - quantile * (rows - rowsBelow);
      // Rounding of the sums can leave a tiny negative number
      const double ofLevel = (1.0 - level) * below + level * above;
      if (ofLevel > 0.0) loss += ofLevel;
    }
    return loss / (rows * static_cast<double>(this->settings.percents.size()));
  }

  const double n = summary[0];

  if (n == 0.0) {
    return 0.0; // The cost is 0 if there are no elements
  }

  const double mean = summary[1] / n;
  const double cost = summary[2] / n - mean * mean;

  // Rounding can leave a tiny negative number where the exact cost is 0
  return cost > 0.0 ? cost : 0.0;
}

bool RegressionEnv::hasLevelOrder() const {
  return true;
}

double RegressionEnv::tieMargin() const {
  return this->settings.pinballSplits ? 1e-9 : 0.0;
}

double RegressionEnv::levelKey(const std::vector<double> &summary) const {
  if (this->settings.pinballSplits) {
    double rowsBelow, sumBelow;
    return this->distinct[this->quantilePosition(summary, this->settings.percents[mainLevel(this->settings.percents)], rowsBelow, sumBelow)];
  }
  return summary[1] / summary[0];
}

double RegressionEnv::quantileStats(const std::vector<size_t> &bucket, std::vector<double> &quantiles) const {
  std::vector<double> sorted;
  sorted.reserve(bucket.size());
  for (size_t row : bucket) {
    sorted.push_back(this->data.response[row]);
  }
  std::sort(sorted.begin(), sorted.end());

  quantiles.clear();
  for (const int percent : this->settings.percents) {
    quantiles.push_back(lowerQuantile(sorted, percent));
  }
  return meanPinballLoss(sorted, quantiles, this->settings.percents);
}

RegressionNode::RegressionNode(
    Node* parent,
    std::vector<FeatureSpace> &featureSpaces,
    const std::vector<size_t> &bucket,
    const RegressionEnv &env)
  : Node(parent, featureSpaces, bucket) {

  // A tree for quantiles reports the quantiles and the pinball loss
  if (!env.settings.percents.empty()) {
    this->error = env.quantileStats(bucket, this->quantiles);
    this->value = this->quantiles[mainLevel(env.settings.percents)];
    return;
  }

  const MeanAndError stats = meanAndError(env.data.response, bucket);
  this->value = stats.mean;
  this->error = stats.sse;
}

//' Grow a regression tree
//'
//' Grows a binary regression tree for a numeric response with the squared
//' error as split criterion. The fitted value of a node is the mean of the
//' response over its observations. The split that lowers the sum of squared
//' errors of the two children the most is chosen. A node is split only when
//' that split lowers its squared error and both children hold at least
//' `minLeafSize` observations.
//'
//' A factor that is not marked monotone is split by a subset of its levels,
//' which goes to the left child. The best subset is one of the splits along
//' the levels sorted by their mean response, so a factor with many levels is
//' searched quickly. Levels with the same mean keep the sequence of the factor
//' levels. When `minLeafSize` rules out the best of these splits, a subset that
//' lies across the sorted levels could be better than the one that is found.
//' Only the levels that occur in a node take part, and a
//' level that does not occur goes to the right child. A factor marked
//' monotone is split along the order of its levels.
//'
//' @param X A data frame with one column per feature. Missing values are not
//'   supported.
//' @param y A numeric or integer vector with the response, one value per row
//'   of `X`. Missing and infinite values are not supported.
//' @param monotoneCols A logical vector with one element per column of `X`.
//'   `TRUE` marks a feature that is assumed to have an increasing relation
//'   with the response.
//' @param minLeafSize The minimum number of observations in a leaf.
//' @param verbose Whether the splits and leaves are printed while the tree is
//'   grown.
//' @param maxDepth The largest depth of a node, with the root at depth 0. A
//'   node at this depth is not split. The default `NULL` sets no limit, as
//'   does `Inf`.
//' @param minImprovement The smallest improvement of a split, as a share of
//'   the squared error of the root: a split is made only when it lowers the
//'   squared error of the tree, summed over its observations, by at least
//'   this share of that of the root. The default 0 makes every split that
//'   lowers the squared error of its node.
//' @param quantiles `NULL` for a tree whose fitted values are means, or one
//'   or more quantile levels, multiples of 0.01 from 0.01 to 0.99, for a tree
//'   whose fitted values are those quantiles of the response: 0.5 gives
//'   medians, and `c(0.1, 0.5, 0.9)` adds an interval that holds four fifths
//'   of the responses. The tree is grown on the squared error in both cases,
//'   unless `criterion` asks for the pinball loss.
//' @param criterion The split criterion: `"squaredError"`, or `"pinball"` for
//'   a tree for quantiles whose splits are chosen on the pinball loss
//'   averaged over the levels of `quantiles`. For an unordered factor the
//'   search tries the splits along the levels sorted by their quantile,
//'   which may miss the best subset. Candidate splits with exactly the same
//'   loss are common, and which of them is taken depends on the rounding of
//'   sums. `minImprovement` is then a share of the pinball loss of the
//'   root. The settings of the tree hold the criterion in
//'   `control$criterion`.
//' @param oblique Whether a node may also be split on a weighted sum of the
//'   monotone numeric features. `FALSE` tries splits on one feature only.
//'   `TRUE` also tries weighted sums, and [obliqueOptions()] sets how. See the
//'   section on oblique splits of [isotonicTree()].
//' @return An object of class `isotonicTree`, a list with the following
//'   elements.
//'
//'   `type` is `"regression"`.
//'
//'   `nodes` is a data frame with one row per node, in the order in which the
//'   nodes were created. The columns `node`, `parent`, `left` and `right` give
//'   the structure of the tree, `leaf` marks the leaves and `n` is the number
//'   of observations in the node. `splitVar` names the feature an internal
//'   node is split on. `splitValue` is the split value for an ordered feature,
//'   where smaller values go to the left child. `splitLevels` lists the levels
//'   that go to the left child for an unordered factor, and the list column
//'   `splitCodes` holds the codes of those levels. A tree with a split on a
//'   weighted sum has the list column `splitWeights`, with the weights named
//'   by feature. For such a split `splitVar` is missing, and rows whose sum
//'   is below `splitValue` go to the left child. For every feature
//'   there is a `<feature>_min` and a `<feature>_max` column with the bounds of
//'   the node. `value` is the fitted value of the node, the mean of the
//'   response over its observations, and `sse` is the sum of squared
//'   deviations of the response from that mean.
//'
//'   `leafOrder` holds the pairs of the order on the leaves that do not follow
//'   from two other pairs. [leafOrder()] returns all pairs.
//'
//'   `monotone` is the value of `monotoneCols`, named by feature.
//'
//'   `features` is a list with one element per feature, named after the
//'   feature. Every element holds the `type` of the feature (`"numeric"`,
//'   `"integer"`, `"logical"`, `"factor"` or `"ordered"`) and the `levels` of
//'   a factor.
//'
//'   `control` is a list with the settings the tree was grown with.
//'
//'   A tree for quantiles differs in these ways. The node table has one
//'   column per level, named by the level in hundredths, such as `q10`, `q50`
//'   and `q90`. It holds the quantile of the response over the observations
//'   of the node: the smallest observation with at least the share of the
//'   level of the observations at or below it, as `quantile(type = 1)` gives
//'   it. `value` repeats the main level, which is 0.5 when it is among the
//'   levels and otherwise the level closest to it. The column `loss` takes
//'   the place of `sse` and holds the pinball loss of the node, averaged over
//'   the levels: for one level the sum over the observations \eqn{y} of
//'   \eqn{\tau (y - q)} for \eqn{y \ge q} and \eqn{(1 - \tau)(q - y)} for
//'   \eqn{y < q}, with \eqn{q} the quantile and \eqn{\tau} the level, which
//'   is half the absolute error at the level 0.5. The tree further holds
//'   `quantiles`, the levels in increasing order, and `training`, a list with
//'   the response `y` of every training row and the `leaf` of the grown tree
//'   that the row fell in, from which [relabel()] and [ict()] compute
//'   monotone quantiles.
//' @seealso [classificationTree()] for a response with ordered classes,
//'   [print.isotonicTree()] for a compact view of the tree.
//' @examples
//' # The volume of a tree increases with its girth and its height
//' X <- trees[c("Girth", "Height")]
//' grown <- regressionTree(X, trees$Volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
//' grown
//' # The leaves that break the monotone order
//' monotoneViolations(grown)
//' @export
// [[Rcpp::export(signature = {X, y, monotoneCols, minLeafSize, verbose = FALSE, maxDepth = NULL, minImprovement = 0, quantiles = NULL, criterion = "squaredError", oblique = FALSE})]]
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
    const Rcpp::RObject &oblique) {

  if (!isPlainNumber(y)) {
    Rcpp::stop("y must be a numeric or integer vector. Use classificationTree() for a factor.");
  }

  GrowSettings settings = readSettings(minLeafSize, maxDepth, minImprovement, quantiles, criterion, oblique);
  settleObliqueMethod(settings);
  settings.verbose = verbose;
  const TrainingData data(X, y, monotoneCols);

  return growRegressionTree(data, data.allRows(), settings);
}

Rcpp::List growRegressionTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings) {

  // The spread of the response over the rows of the tree sets the unit of the
  // required gain of a split
  const MeanAndError stats = meanAndError(data.response, rows);
  const double deviation = std::sqrt(stats.sse / static_cast<double>(rows.size()));
  if (!R_FINITE(deviation)) {
    Rcpp::stop("The values of y lie too far apart to compute their squared error.");
  }

  RegressionEnv env(data, settings, deviation);
  Tree tree;
  growNodes(env, tree, rows);

  // Columns shared by all tree types, followed by the regression columns: one
  // per quantile level, the value and the error
  const std::vector<int> &percents = settings.percents;
  const size_t nNodes = tree.nodes.size();
  Rcpp::List columns = nodeColumns(&tree, data.X);

  Rcpp::NumericVector value(nNodes), error(nNodes);
  std::vector<Rcpp::NumericVector> quantiles;
  for (size_t j = 0; j < percents.size(); j++) {
    quantiles.push_back(Rcpp::NumericVector(nNodes));
  }
  for (size_t k = 0; k < nNodes; k++) {
    const RegressionNode* node = static_cast<const RegressionNode*>(tree.nodes[k].get());
    value[k] = node->value;
    error[k] = node->error;
    for (size_t j = 0; j < percents.size(); j++) {
      quantiles[j][k] = node->quantiles[j];
    }
  }
  for (size_t j = 0; j < percents.size(); j++) {
    columns[quantileColumn(percents[j])] = quantiles[j];
  }
  columns["value"] = value;
  columns[percents.empty() ? "sse" : "loss"] = error;

  Rcpp::List result = treeObject(tree, columns, data, settings);
  if (percents.empty()) return result;

  // A tree for quantiles keeps the response and the leaf of every row that it
  // was grown on, since a quantile cannot be computed from sums. The rows of
  // the node table follow the node numbers, counted from 1.
  const std::vector<int> leafRow = leafRowsOf(result, data.X, rows);
  Rcpp::IntegerVector grownLeaf(data.X.nrow(), NA_INTEGER);
  for (size_t i = 0; i < rows.size(); i++) {
    grownLeaf[rows[i]] = leafRow[i] + 1;
  }
  Rcpp::NumericVector levels(percents.size());
  for (size_t j = 0; j < percents.size(); j++) {
    levels[j] = percents[j] / 100.0;
  }
  result["quantiles"] = levels;
  result["training"] = Rcpp::List::create(Rcpp::Named("leaf") = grownLeaf, Rcpp::Named("y") = data.response);
  // Adding an element drops the class
  result.attr("class") = "isotonicTree";
  return result;
}
