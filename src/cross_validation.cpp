// cross_validation.cpp
//
// The cross-validation of selectTree(), for all folds and all steps of the
// pruning sequence in one call.
//
// cvErrors() grows the tree of every fold on the rows of that fold, without a
// copy of the data and with one sort of the columns for all folds. It passes
// the tree object from the grower to the pruning sequence, to the walk of the
// left-out rows and to a SequenceTree (sequence_tree.h), without returning to R
// in between. It keeps running sums of the errors per step.
//
// sequenceTable() describes the monotone tree of every step of the sequence
// of the tree that was grown on all rows, for the table of selectTree().
//
// cvFoldErrors() and growOnRows() give the R side access to the steps of one
// fold and to the growers of a tree on some of the rows, for the tests.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "cross_validation.h"
#include "prediction.h"
#include "pruning.h"
#include "quantile_tree.h"
#include "relabel.h"
#include "sequence_tree.h"
#include "tree_growing.h"

/**
 * @brief The mean and the variance of values that are added one by one (Welford, 1962).
 */
class RunningVariance {
public:
  /**
   * @brief Adds a value.
   *
   * @param value The value.
   */
  void add(const double value) {
    this->count += 1.0;
    const double before = value - this->mean;
    this->mean += before / this->count;
    this->squares += before * (value - this->mean);
  }

  /**
   * @brief The standard deviation of the values so far, with one less than their number as divisor.
   *
   * @return The standard deviation, 0 for fewer than two values.
   */
  double deviation() const {
    const double variance = this->count > 1.0 ? this->squares / (this->count - 1.0) : 0.0;
    return std::sqrt(variance > 0.0 ? variance : 0.0);
  }

private:
  double count = 0.0;    // The number of values
  double mean = 0.0;     // Their mean
  double squares = 0.0;  // The sum of their squared deviations from the mean
};

// The leaf of the tree that was cut back for a left-out row, which falls in
// the given row of the node table
static int leafOfLeftOut(const SequenceTree &steps, const int leafRow) {
  const int leaf = steps.leafOf[leafRow];
  if (leaf < 0) Rcpp::stop("A left-out row does not fall in a leaf of the tree of its fold.");
  return leaf;
}

// [[Rcpp::export]]
Rcpp::List cvErrors(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::IntegerVector &fold,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const Rcpp::NumericVector &at,
    const bool direct,
    const Rcpp::RObject &maxDepth = R_NilValue,
    const double minImprovement = 0.0,
    const Rcpp::RObject &quantiles = R_NilValue,
    const std::string &criterion = "squaredError",
    const bool keepTrees = false,
    const Rcpp::RObject &oblique = R_NilValue) {

  GrowSettings settings = readSettings(minLeafSize, maxDepth, minImprovement, quantiles, criterion, oblique);
  const std::vector<int> &percents = settings.percents;

  // The columns are sorted once, for the trees of all folds
  const TrainingData data(X, y, monotoneCols);
  const bool regression = data.regression;
  if (regression) settleObliqueMethod(settings);
  if (!percents.empty() && !regression) {
    Rcpp::stop("quantiles needs a numeric response.");
  }

  const R_xlen_t nRows = X.nrow();
  if (fold.length() != nRows) {
    Rcpp::stop("fold must have one element per row of X.");
  }
  int nFolds = 0;
  for (const int part : fold) {
    if (part == NA_INTEGER || part < 1) Rcpp::stop("fold must hold whole numbers of at least 1.");
    nFolds = std::max(nFolds, part);
  }

  // The range of a numeric response, which its errors are measured against
  const Rcpp::NumericVector &response = data.response;
  const Rcpp::IntegerVector &labels = data.labels;
  double scale = 1.0;
  if (regression) {
    const auto range = std::minmax_element(response.begin(), response.end());
    if (*range.second > *range.first) scale = *range.second - *range.first;
    if (!R_FINITE(scale)) Rcpp::stop("The values of y lie too far apart to compute their squared error.");
  }

  // Per step the sum of the errors over the rows seen so far, and their variance
  const R_xlen_t nSteps = at.length();
  Rcpp::NumericVector total(nSteps);
  std::vector<RunningVariance> spread(nSteps);
  R_xlen_t seen = 0;

  // Of trees for quantiles: per step and level the number of left-out rows
  // with a response below the quantile of their leaf, and at or below it
  Rcpp::IntegerMatrix below(nSteps, percents.size());
  Rcpp::IntegerMatrix atOrBelow(nSteps, percents.size());

  // The tree and the pruning sequence of every part, when they are kept
  Rcpp::List trees(keepTrees ? nFolds : 0);

  for (int v = 1; v <= nFolds; v++) {

    std::vector<size_t> in;
    std::vector<size_t> out;
    for (R_xlen_t row = 0; row < nRows; row++) {
      if (fold[row] == v) {
        out.push_back(row);
      } else {
        in.push_back(row);
      }
    }
    if (out.empty()) continue;
    if (in.empty()) {
      Rcpp::stop("Every part of the cross-validation must leave rows to grow a tree on.");
    }

    // The tree object goes from the grower to the pruning sequence and to
    // the walk of the left-out rows, which fall in one leaf of the grown tree
    const Rcpp::List tree = growTree(data, in, settings);
    const Rcpp::List sequence = regression ? pruningSequenceRegression(tree) : pruningSequence(tree);
    const std::vector<int> leafRow = leafRowsOf(tree, X, out);

    SequenceTree steps(tree, sequence["pruneAlpha"], sequence["alpha"], direct);
    if (keepTrees) {
      trees[v - 1] = Rcpp::List::create(Rcpp::Named("tree") = tree, Rcpp::Named("pruneAlpha") = sequence["pruneAlpha"],
                                        Rcpp::Named("alpha") = sequence["alpha"]);
    }

    for (R_xlen_t s = 0; s < nSteps; s++) {
      Rcpp::checkUserInterrupt();

      steps.cutBack(at[s]);

      for (size_t i = 0; i < out.size(); i++) {
        const int leaf = leafOfLeftOut(steps, leafRow[i]);

        // The error of a numeric response is a share of its range
        const double actual = regression ? response[out[i]] : static_cast<double>(labels[out[i]]);
        const double error = steps.errorOf(actual, leaf, scale);
        total[s] += error;
        spread[s].add(error);

        for (size_t j = 0; j < percents.size(); j++) {
          const double quantile = steps.quantileOf[j][leaf];
          if (actual < quantile) below(s, j)++;
          if (actual <= quantile) atOrBelow(s, j)++;
        }
      }
    }

    seen += out.size();
  }

  // The standard error of the mean error of a step
  Rcpp::NumericVector se(nSteps, NA_REAL);
  if (seen > 1) {
    for (R_xlen_t s = 0; s < nSteps; s++) {
      se[s] = spread[s].deviation() / std::sqrt(static_cast<double>(seen));
    }
  }

  Rcpp::List result = Rcpp::List::create(Rcpp::Named("total") = total, Rcpp::Named("se") = se, Rcpp::Named("scale") = scale);
  if (!percents.empty()) {
    result["below"] = below;
    result["atOrBelow"] = atOrBelow;
  }
  if (keepTrees) result["trees"] = trees;
  return result;
}

Rcpp::NumericMatrix leftOutValues(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &fold,
    const double at,
    const Rcpp::List &trees,
    const bool spread) {

  const R_xlen_t nRows = X.nrow();
  if (fold.length() != nRows) {
    Rcpp::stop("fold must have one element per row of X.");
  }
  for (const int part : fold) {
    if (part == NA_INTEGER || part < 1 || part > trees.length()) {
      Rcpp::stop("fold must name the parts that the trees were kept for.");
    }
  }

  Rcpp::NumericMatrix result;
  R_xlen_t nLevels = 0;
  bool sized = false;

  for (int v = 1; v <= trees.length(); v++) {
    Rcpp::checkUserInterrupt();

    std::vector<size_t> out;
    for (R_xlen_t row = 0; row < nRows; row++) {
      if (fold[row] == v) out.push_back(row);
    }
    if (out.empty()) continue;

    const Rcpp::RObject kept = trees[v - 1];
    if (kept.isNULL()) Rcpp::stop("The tree of a part with rows was not kept.");
    const Rcpp::List part(kept);
    const Rcpp::List tree = part["tree"];

    // As in cvErrors(), for a single complexity
    const std::vector<int> leafRow = leafRowsOf(tree, X, out);
    SequenceTree steps(tree, part["pruneAlpha"], part["alpha"], true);
    if (steps.percents.empty()) Rcpp::stop("The trees of the parts must be trees for quantiles.");
    const R_xlen_t levels = steps.percents.size();
    if (!sized) {
      result = Rcpp::NumericMatrix(nRows, spread ? 1 : levels);
      std::fill(result.begin(), result.end(), NA_REAL);
      nLevels = levels;
      sized = true;
    }
    if (nLevels != levels) {
      Rcpp::stop("The trees of the parts must have the same quantile levels.");
    }
    steps.cutBack(at);

    if (spread) {
      // The standard deviation of the responses of every leaf, from the
      // leaves of the grown tree that it holds
      std::vector<RunningVariance> responses(steps.nNodes);
      for (int k = 0; k < steps.nNodes; k++) {
        for (const double response : steps.grownObservations[k]) {
          responses[steps.leafOf[k]].add(response);
        }
      }
      for (size_t i = 0; i < out.size(); i++) {
        const int leaf = leafOfLeftOut(steps, leafRow[i]);
        result(out[i], 0) = responses[leaf].deviation();
      }
      continue;
    }

    for (size_t i = 0; i < out.size(); i++) {
      const int leaf = leafOfLeftOut(steps, leafRow[i]);
      for (R_xlen_t j = 0; j < result.ncol(); j++) {
        result(out[i], j) = steps.quantileOf[j][leaf];
      }
    }
  }

  return result;
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cvLeftOutQuantiles(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &fold,
    const double at,
    const Rcpp::List &trees) {

  return leftOutValues(X, fold, at, trees, false);
}

// [[Rcpp::export]]
Rcpp::NumericVector cvLeftOutSpread(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &fold,
    const double at,
    const Rcpp::List &trees) {

  const Rcpp::NumericMatrix spread = leftOutValues(X, fold, at, trees, true);
  return Rcpp::NumericVector(spread.begin(), spread.end());
}

// [[Rcpp::export]]
Rcpp::List sequenceTable(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const bool direct) {

  SequenceTree steps(tree, pruneAlpha, stepAlpha, direct);

  // What the error of a leaf is computed from
  const Rcpp::List nodes = tree["nodes"];
  std::vector<Rcpp::NumericVector> counts;
  Rcpp::NumericVector sse, size, mean;
  if (!steps.percents.empty()) {
    size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  } else if (steps.regression) {
    sse = Rcpp::as<Rcpp::NumericVector>(nodes["sse"]);
    size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
    mean = Rcpp::as<Rcpp::NumericVector>(nodes["value"]);
  } else {
    const Rcpp::CharacterVector classes = tree["classes"];
    counts = readClassCounts(nodes, classes);
  }

  const R_xlen_t nSteps = stepAlpha.length();
  Rcpp::IntegerVector leaves(nSteps);
  Rcpp::NumericVector error(nSteps);

  for (R_xlen_t s = 0; s < nSteps; s++) {
    Rcpp::checkUserInterrupt();

    steps.cutBack(stepAlpha[s]);
    leaves[s] = steps.leaves;

    // The sums are kept with extended precision, as sum() in R keeps them
    long double sum = 0.0;
    long double rows = 0.0;

    // A tree for a quantile: the pinball loss of the responses of every leaf
    // of the grown tree around the value of the leaf that holds it
    if (!steps.percents.empty()) {
      std::vector<double> values(steps.percents.size());
      for (int k = 0; k < steps.nNodes; k++) {
        const std::vector<double> &observations = steps.grownObservations[k];
        if (observations.empty()) continue;
        for (size_t j = 0; j < values.size(); j++) {
          values[j] = steps.quantileOf[j][steps.leafOf[k]];
        }
        sum += meanPinballLoss(observations, values, steps.percents);
        rows += observations.size();
      }
      error[s] = static_cast<double>(sum) / static_cast<double>(rows);
      continue;
    }

    for (int k = 0; k < steps.nNodes; k++) {
      if (steps.leafOf[k] != k) continue;

      if (steps.regression) {
        const double distance = steps.valueOf[k] - mean[k];
        sum += sse[k] + size[k] * (distance * distance);
        rows += size[k];
      } else {
        for (size_t c = 0; c < counts.size(); c++) {
          sum += counts[c][k] * std::fabs(static_cast<double>(steps.labelOf[k]) - static_cast<double>(c + 1));
          rows += counts[c][k];
        }
      }
    }
    // Each sum is rounded to a double before the division, as in R
    error[s] = static_cast<double>(sum) / static_cast<double>(rows);
  }

  return Rcpp::List::create(Rcpp::Named("leaves") = leaves, Rcpp::Named("error") = error);
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cvFoldErrors(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const Rcpp::NumericVector &at,
    const Rcpp::IntegerVector &leafRow,
    const Rcpp::NumericVector &response,
    const bool direct) {

  SequenceTree steps(tree, pruneAlpha, stepAlpha, direct);

  if (response.length() != leafRow.length()) {
    Rcpp::stop("response and leafRow must have one element per left-out row.");
  }

  const R_xlen_t nRows = leafRow.length();
  for (R_xlen_t i = 0; i < nRows; i++) {
    if (leafRow[i] == NA_INTEGER || leafRow[i] < 1 || leafRow[i] > steps.nNodes) {
      Rcpp::stop("leafRow must hold rows of the node table.");
    }
  }

  const R_xlen_t nSteps = at.length();
  Rcpp::NumericMatrix errors(nRows, nSteps);

  for (R_xlen_t s = 0; s < nSteps; s++) {
    Rcpp::checkUserInterrupt();

    steps.cutBack(at[s]);

    for (R_xlen_t i = 0; i < nRows; i++) {
      const int leaf = steps.leafOf[leafRow[i] - 1];
      if (leaf < 0) Rcpp::stop("leafRow must hold rows of leaves of the grown tree.");
      errors(i, s) = steps.errorOf(response[i], leaf, 1.0);
    }
  }

  return errors;
}

// [[Rcpp::export]]
Rcpp::List growOnRows(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::IntegerVector &rows,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize) {

  const GrowSettings settings = readSettings(minLeafSize);
  const TrainingData data(X, y, monotoneCols);

  if (rows.length() < 1) {
    Rcpp::stop("rows must hold at least one row.");
  }
  std::vector<size_t> index;
  int previous = 0;
  for (const int row : rows) {
    if (row == NA_INTEGER || row <= previous || row > X.nrow()) {
      Rcpp::stop("rows must hold rows of X in increasing order.");
    }
    index.push_back(static_cast<size_t>(row - 1));
    previous = row;
  }

  return growTree(data, index, settings);
}
