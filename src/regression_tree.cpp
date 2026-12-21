// regression_tree.cpp
//
// Grows a binary regression tree with the squared error as split criterion,
// and returns it to R as an object of class `isotonicTree`. The file mirrors
// classification_tree.cpp. A tree for quantiles can be grown on the pinball
// loss as well, for which RegressionEnv keeps the histogram of the response
// of a set of rows in two Fenwick trees as its summary.
//
// The exported function regressionTree() validates its arguments and passes
// all rows of the data to growRegressionTree(), which makes a standardized
// copy of the response for the split search, wraps the data and parameters in
// a RegressionEnv and creates the root node from the rows it is given. The
// cross-validation (cross_validation.h) calls it with the rows of a fold.
// buildRegressionTree() then splits nodes recursively: it asks
// findBestSplit() (split_logic.h) for the best improving split, derives the
// feature spaces of the two children and recurses into them. A node without
// an improving split becomes a leaf. Every RegressionNode computes its fitted
// value (the mean of the response over its rows) and its sum of squared
// errors when it is created.
//
// After the tree is grown, the columns shared by all tree types (utils.h) are
// extended with the fitted value and the sum of squared errors and turned
// into the node table, a data frame with one row per node. The returned
// object is a list that holds the node table together with the order on the
// leaves (leaf_order.h), the monotone features, a description of the features
// (utils.h) and the settings of the call.
//
// The file-static pointer `env` gives the node constructor and the recursion
// access to the data of the current call. regressionTree() sets it at the
// start of a call and clears it at the end.

#include <algorithm>
#include <cmath>
#include "quantile_tree.h"
#include "isotonic_quantiles.h"
#include "prediction.h"
#include "regression_tree.h"

static RegressionEnv* env;

RegressionEnv::RegressionEnv(
    const Rcpp::DataFrame &X,
    const Rcpp::NumericVector &standardized,
    const Rcpp::NumericVector &response,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const bool verbose)
  : Env<REALSXP>(X, standardized, sortedColumns, monotoneCols, minLeafSize, 0, verbose), response(response) {}

void RegressionEnv::prepareNode(const std::vector<size_t> &bucket) {
  if (!this->pinballSplits) return;

  this->distinct.clear();
  this->distinct.reserve(bucket.size());
  for (const size_t row : bucket) {
    this->distinct.push_back(this->y[row]);
  }
  std::sort(this->distinct.begin(), this->distinct.end());
  this->distinct.erase(std::unique(this->distinct.begin(), this->distinct.end()), this->distinct.end());

  this->rankOf.resize(this->y.size());
  for (const size_t row : bucket) {
    this->rankOf[row] = std::lower_bound(this->distinct.begin(), this->distinct.end(), this->y[row]) - this->distinct.begin();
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

std::vector<double> RegressionEnv::emptySummary() const {
  if (this->pinballSplits) return std::vector<double>(2 * this->distinct.size() + 2, 0.0);
  return std::vector<double>(3, 0.0);
}

void RegressionEnv::addRow(std::vector<double> &summary, const size_t row) const {
  if (this->pinballSplits) {
    const size_t nValues = this->distinct.size();
    const double value = this->y[row];
    for (size_t i = this->rankOf[row] + 1; i <= nValues; i += i & (~i + 1)) {
      summary[i - 1] += 1.0;
      summary[nValues + i - 1] += value;
    }
    summary[2 * nValues] += 1.0;
    summary[2 * nValues + 1] += value;
    return;
  }
  const double value = this->y[row];
  summary[0] += 1.0;
  summary[1] += value;
  summary[2] += value * value;
}

void RegressionEnv::removeRow(std::vector<double> &summary, const size_t row) const {
  if (this->pinballSplits) {
    const size_t nValues = this->distinct.size();
    const double value = this->y[row];
    for (size_t i = this->rankOf[row] + 1; i <= nValues; i += i & (~i + 1)) {
      summary[i - 1] -= 1.0;
      summary[nValues + i - 1] -= value;
    }
    summary[2 * nValues] -= 1.0;
    summary[2 * nValues + 1] -= value;
    return;
  }
  const double value = this->y[row];
  summary[0] -= 1.0;
  summary[1] -= value;
  summary[2] -= value * value;
}

double RegressionEnv::costOfSummary(const std::vector<double> &summary) const {

  if (this->pinballSplits) {
    const size_t nValues = this->distinct.size();
    const double rows = summary[2 * nValues];
    if (rows == 0.0) return 0.0;
    const double sum = summary[2 * nValues + 1];

    // The rows below the quantile lose their distance to it times one minus
    // the level, and the rows from the quantile up theirs times the level
    double loss = 0.0;
    for (const int percent : this->percents) {
      const double level = percent / 100.0;
      double rowsBelow, sumBelow;
      const double quantile = this->distinct[this->quantilePosition(summary, percent, rowsBelow, sumBelow)];
      const double below = quantile * rowsBelow - sumBelow;
      const double above = (sum - sumBelow) - quantile * (rows - rowsBelow);
      // Rounding of the sums can leave a tiny negative number
      const double ofLevel = (1.0 - level) * below + level * above;
      if (ofLevel > 0.0) loss += ofLevel;
    }
    return loss / (rows * static_cast<double>(this->percents.size()));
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
  return this->pinballSplits ? 1e-9 : 0.0;
}

double RegressionEnv::levelKey(const std::vector<double> &summary) const {
  if (this->pinballSplits) {
    double rowsBelow, sumBelow;
    return this->distinct[this->quantilePosition(summary, this->percents[mainLevel(this->percents)], rowsBelow, sumBelow)];
  }
  return summary[1] / summary[0];
}

double RegressionEnv::quantileStats(const std::vector<size_t> &bucket, std::vector<double> &quantiles) const {
  std::vector<double> sorted;
  sorted.reserve(bucket.size());
  for (size_t row : bucket) {
    sorted.push_back(this->response[row]);
  }
  std::sort(sorted.begin(), sorted.end());

  quantiles.clear();
  for (const int percent : this->percents) {
    quantiles.push_back(lowerQuantile(sorted, percent));
  }
  return meanPinballLoss(sorted, quantiles, this->percents);
}

std::map<std::string, double> RegressionEnv::calculateNodeStats(const std::vector<size_t> &bucket) const {
  const size_t n = bucket.size();


  double sum = 0.0;
  double lowest = this->response[bucket.front()];
  double highest = lowest;
  for (size_t row : bucket) {
    const double value = this->response[row];
    sum += value;
    lowest = std::min(lowest, value);
    highest = std::max(highest, value);
  }
  double mean = sum / static_cast<double>(n);

  // Equal values have that value as their mean. Taking it directly keeps the
  // rounding of the sum out of the deviations, which matters for very large
  // values. The sum of very large values can also overflow while their mean
  // is an ordinary number, and the mean is then added up from the shares of
  // the rows.
  if (lowest == highest) {
    mean = lowest;
  } else if (!R_FINITE(mean)) {
    mean = 0.0;
    for (size_t row : bucket) {
      mean += this->response[row] / static_cast<double>(n);
    }
  }

  // The deviations are taken from the mean itself, which loses less precision
  // than subtracting two large sums
  double sse = 0.0;
  for (size_t row : bucket) {
    const double deviation = this->response[row] - mean;
    sse += deviation * deviation;
  }

  return {{"value", mean}, {"sse", sse}};
}


RegressionNode::RegressionNode(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket)
  : Node(parent, featureSpaces, bucket) {

  // A tree for quantiles reports the quantiles and the pinball loss
  if (!env->percents.empty()) {
    this->sse = env->quantileStats(bucket, this->quantiles);
    this->value = this->quantiles[mainLevel(env->percents)];
    return;
  }

  std::map<std::string, double> stats = env->calculateNodeStats(bucket);
  this->value = stats["value"];
  this->sse = stats["sse"];
}

void buildRegressionTree(Tree* tree, Node* parent, const std::vector<size_t> &subIndex, const size_t depth) {

  // Every node created so far is owned by the tree, so an interrupt here frees them all
  Rcpp::checkUserInterrupt();

  std::optional<SplitPoint> bestSplit;

  // A node is split only when both children can reach the minimum leaf size
  // and the node lies above the largest depth
  if (subIndex.size() >= env->minLeafSize * 2 && static_cast<double>(depth) < env->maxDepth) {
    env->prepareNode(subIndex);
    bestSplit = findBestSplit(env, subIndex);
  }

  if (!bestSplit.has_value()) {
    tree->setLeaf(parent);

    if (env->verbose) {
      Rcpp::Rcout << "Leaf of size " << parent->size << std::endl;
      printFeatureSpace(parent, env->X.names());
      Rcpp::Rcout << std::endl;
    }
    return;
  }

  parent->split = *bestSplit;

  std::vector<FeatureSpace> leftDomains;
  std::vector<FeatureSpace> rightDomains;
  childFeatureSpaces(parent, *bestSplit, leftDomains, rightDomains);

  Node* nodeLeft = tree->addNode(new RegressionNode(parent, leftDomains, bestSplit->bucket1));
  parent->child1 = nodeLeft;
  buildRegressionTree(tree, nodeLeft, bestSplit->bucket1, depth + 1);

  Node* nodeRight = tree->addNode(new RegressionNode(parent, rightDomains, bestSplit->bucket2));
  parent->child2 = nodeRight;
  buildRegressionTree(tree, nodeRight, bestSplit->bucket2, depth + 1);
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
//' searched quickly. Only the levels that occur in a node take part, and a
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
//'   `splitCodes` holds the codes of those levels. For every feature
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
// [[Rcpp::export]]
Rcpp::List regressionTree(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const bool verbose = false,
    const Rcpp::RObject &maxDepth = R_NilValue,
    const double minImprovement = 0.0,
    const Rcpp::RObject &quantiles = R_NilValue,
    const std::string &criterion = "squaredError") {

  // The response arrives as a general object, so that anything but a plain
  // vector of numbers gets this message
  const bool isNumber = (TYPEOF(y) == REALSXP || TYPEOF(y) == INTSXP) && !Rf_isObject(y);
  if (!isNumber) {
    Rcpp::stop("y must be a numeric or integer vector. Use classificationTree() for a factor.");
  }
  const Rcpp::NumericVector response = Rcpp::as<Rcpp::NumericVector>(y);

  const size_t leafSize = checkGrowArguments(X, response.length(), monotoneCols, minLeafSize);
  const double depth = checkStoppingRules(maxDepth, minImprovement);
  const std::vector<int> percents = quantilesPercents(quantiles);
  const bool pinballSplits = pinballCriterion(criterion, percents);

  std::vector<size_t> rows(X.nrow());
  std::iota(rows.begin(), rows.end(), 0);

  const SortedColumns sortedColumns(X, monotoneCols);

  return growRegressionTree(X, response, rows, sortedColumns, monotoneCols, leafSize, verbose, depth, minImprovement, percents, pinballSplits);
}

Rcpp::List growRegressionTree(
    const Rcpp::DataFrame &X,
    const Rcpp::NumericVector &response,
    const std::vector<size_t> &rows,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const bool verbose,
    const double maxDepth,
    const double minImprovement,
    const std::vector<int> &percents,
    const bool pinballSplits,
    const double obliqueRowsPerFeature) {

  const size_t nRows = rows.size();
  const size_t nFeatures = X.ncol();

  double sum = 0.0;
  double lowest = response[rows.front()];
  double highest = lowest;
  for (const size_t row : rows) {
    const double value = response[row];
    if (!R_FINITE(value)) {
      R_xlen_t affected = 0;
      R_xlen_t missing = 0;
      for (const size_t other : rows) {
        if (!R_FINITE(response[other])) affected++;
        if (ISNAN(response[other])) missing++;
      }
      Rcpp::stop("y must not contain missing or infinite values. It has them in " + affectedRows(affected, nRows, affected == missing));
    }
    sum += value;
    lowest = std::min(lowest, value);
    highest = std::max(highest, value);
  }

  // The standardized response of the split search: mean 0 and standard
  // deviation 1 over the rows of the tree. A constant response keeps its
  // deviations of 0.
  double mean = sum / static_cast<double>(nRows);

  // Equal values have that value as their mean, as in calculateNodeStats().
  // When the sum overflowed, the mean is added up from the shares of the rows.
  if (lowest == highest) {
    mean = lowest;
  } else if (!R_FINITE(mean)) {
    mean = 0.0;
    for (const size_t row : rows) {
      mean += response[row] / static_cast<double>(nRows);
    }
  }

  double sumOfSquares = 0.0;
  for (const size_t row : rows) {
    const double deviation = response[row] - mean;
    sumOfSquares += deviation * deviation;
  }
  const double deviationScale = std::sqrt(sumOfSquares / static_cast<double>(nRows));
  if (!R_FINITE(deviationScale)) {
    Rcpp::stop("The values of y lie too far apart to compute their squared error.");
  }

  // One element per row of the data, of which only the rows of the tree are
  // read
  Rcpp::NumericVector standardized(X.nrow());
  for (const size_t row : rows) {
    standardized[row] = deviationScale > 0.0 ? (response[row] - mean) / deviationScale : 0.0;
  }

  RegressionEnv localEnv(X, standardized, response, sortedColumns, monotoneCols, minLeafSize, verbose);
  env = &localEnv;

  // The stopping rules. The required gain of a split is a share of the cost
  // of the root over all rows of the tree.
  localEnv.percents = percents;
  localEnv.pinballSplits = pinballSplits;
  localEnv.prepareNode(rows);
  localEnv.maxDepth = maxDepth;
  localEnv.requiredGain = minImprovement * localEnv.computeCost(rows) * static_cast<double>(rows.size());

  if (obliqueRowsPerFeature > 0.0) {
    localEnv.obliqueRowsPerFeature = obliqueRowsPerFeature;
    localEnv.obliqueCols = obliqueColumns(X, monotoneCols);
  }

  std::vector<FeatureSpace> featureSpaces(nFeatures);

  // The tree owns its nodes and frees them when it goes out of scope
  Tree tree(new RegressionNode(nullptr, featureSpaces, rows));

  buildRegressionTree(&tree, tree.nodes[0], rows, 0);

  // Columns shared by all tree types, followed by the regression columns
  const size_t nNodes = tree.nodes.size();
  Rcpp::List columns = nodeColumns(&tree, X);

  Rcpp::NumericVector value(nNodes), sse(nNodes);
  for (size_t k = 0; k < nNodes; k++) {
    const RegressionNode* node = static_cast<const RegressionNode*>(tree.nodes[k]);
    value[k] = node->value;
    sse[k] = node->sse;
  }

  // One column per quantile level, before the value of the main level
  for (size_t j = 0; j < percents.size(); j++) {
    Rcpp::NumericVector quantile(nNodes);
    for (size_t k = 0; k < nNodes; k++) {
      quantile[k] = static_cast<const RegressionNode*>(tree.nodes[k])->quantiles[j];
    }
    columns[quantileColumn(percents[j])] = quantile;
  }
  columns["value"] = value;
  columns[percents.empty() ? "sse" : "loss"] = sse;

  Rcpp::LogicalVector monotone = Rcpp::clone(monotoneCols);
  monotone.names() = X.names();

  const Rcpp::List features = featureInfo(X);

  // The tree object: the node table and everything needed to interpret it
  Rcpp::List result;
  result["type"] = "regression";
  result["nodes"] = asDataFrame(columns, nNodes);
  result["leafOrder"] = leafOrderFrame(result["nodes"], features, monotoneCols);
  result["monotone"] = monotone;
  result["features"] = features;
  result["control"] = Rcpp::List::create(
    Rcpp::Named("minLeafSize") = static_cast<int>(minLeafSize),
    Rcpp::Named("maxDepth") = maxDepth,
    Rcpp::Named("minImprovement") = minImprovement
  );
  // Kept so that the trees of a cross-validation are grown the same way
  if (obliqueRowsPerFeature > 0.0) {
    Rcpp::List control = result["control"];
    control["obliqueRowsPerFeature"] = obliqueRowsPerFeature;
    result["control"] = control;
  }

  // A tree for a quantile keeps the response and the leaf of every row that
  // it was grown on, since a quantile cannot be computed from sums. The rows
  // of the node table follow the node numbers, counted from 1.
  if (!percents.empty()) {
    const std::vector<int> leafRow = leafRowsOf(result, X, rows);
    Rcpp::IntegerVector grownLeaf(X.nrow(), NA_INTEGER);
    for (size_t i = 0; i < rows.size(); i++) {
      grownLeaf[rows[i]] = leafRow[i] + 1;
    }
    Rcpp::NumericVector levels(percents.size());
    for (size_t j = 0; j < percents.size(); j++) {
      levels[j] = percents[j] / 100.0;
    }
    result["quantiles"] = levels;
    if (pinballSplits) {
      Rcpp::List control = result["control"];
      control["criterion"] = "pinball";
      result["control"] = control;
    }
    result["training"] = Rcpp::List::create(Rcpp::Named("leaf") = grownLeaf, Rcpp::Named("y") = response);
  }
  result.attr("class") = "isotonicTree";

  env = nullptr;

  return result;
}
