// cross_validation.cpp
//
// The cross-validation of selectTree(), for all folds and all steps of the
// pruning sequence in one call.
//
// A SequenceTree reads the tree of a fold once into an IctState of ict.h,
// together with the parent of every row and the order on its leaves. Every
// step then works on a copy of that state. A pass from the top of the node
// table cuts the tree back, as prunedRows() of pruning.h does for pruneTree()
// in R: a node is kept when its parent is kept and still internal, and every
// node falls in the leaf of the pruned tree at or above it. The pairs of the
// order are renamed to those leaves. The rounds of ICT run on this state,
// with the labels or values of the grown tree, in which the rows of the
// pruned nodes stay in place and are skipped. The rows keep their sequence,
// so the leaves and the pairs reach the solver in the same sequence as from
// the node table of a pruned tree object, and the result is the same.
//
// After the rounds a second pass from the top gives every row the leaf of
// the final tree that it is or falls in, which holds the prediction for the
// left-out rows of that leaf of the grown tree.
//
// cvErrors() grows the tree of every fold on the rows of that fold, without a
// copy of the data and with one sort of the columns for all folds, and passes the tree object from the grower to the pruning
// sequence, to the walk of the left-out rows and to a SequenceTree, without
// returning to R in between. It keeps running sums of the errors per step.
//
// sequenceTable() describes the monotone tree of every step of the sequence
// of the tree that was grown on all rows, for the table of selectTree().
//
// cvFoldErrors() and growOnRows() give the R side access to the steps of one
// fold and to the growers of a tree on some of the rows, for the tests.

#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <utility>
#include <vector>
#include "cross_validation.h"
#include "classification_tree.h"
#include "regression_tree.h"
#include "prediction.h"
#include "pruning.h"
#include "relabel.h"

SequenceTree::SequenceTree(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const Rcpp::RObject &solver,
    const bool direct)
  : pruneAlpha(pruneAlpha), stepAlpha(stepAlpha), solver(solver), direct(direct) {

  const Rcpp::List nodes = tree["nodes"];
  this->regression = tree.containsElementNamed("type") &&
    Rcpp::as<std::string>(tree["type"]) == "regression";

  // The grown tree, with its pairs set apart so that a step copies only the
  // structure
  this->grown = readState(tree);
  this->nNodes = this->grown.nNodes;
  this->grownPairs.swap(this->grown.pairs);

  if (pruneAlpha.length() != this->nNodes) {
    Rcpp::stop("pruneAlpha must have one element per row of the node table.");
  }

  // The parent of every row. Rows come after their parent.
  this->parentRow.assign(this->nNodes, -1);
  for (int k = 0; k < this->nNodes; k++) {
    if (this->grown.isLeaf[k]) continue;
    this->parentRow[this->grown.leftRow[k]] = k;
    this->parentRow[this->grown.rightRow[k]] = k;
  }
  for (int k = 0; k < this->nNodes; k++) {
    if (this->parentRow[k] >= k) Rcpp::stop("The node table must list every node after its parent.");
  }

  // The labels or values of the grown tree
  if (this->regression) {
    const Rcpp::NumericVector value = nodes["value"];
    this->grownValue.assign(value.begin(), value.end());
    this->mean = nodes.containsElementNamed("grownValue") ? Rcpp::as<Rcpp::NumericVector>(nodes["grownValue"]) : value;
    this->size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  } else {
    const Rcpp::CharacterVector classes = tree["classes"];
    const Rcpp::IntegerVector label = nodes["label"];
    this->grownLabel.assign(label.begin(), label.end());
    this->counts = readClassCounts(nodes, classes);
  }

  this->internal.assign(this->nNodes, false);
  this->leafOf.assign(this->nNodes, -1);
  this->leaves = 0;
  this->currentStep = -1;
}

void SequenceTree::cutBack(const double complexity) {

  // The step of the sequence: the last one whose complexity is at most the
  // given one, with a small relative margin, so that a value from the table
  // selects its own step after rounding
  const double limit = complexity * (1 + 1e-12);
  const R_xlen_t step = std::upper_bound(this->stepAlpha.begin(), this->stepAlpha.end(), limit) -
    this->stepAlpha.begin() - 1;
  if (step < 0) Rcpp::stop("A complexity lies below the first step of the pruning sequence.");
  const double chosen = this->stepAlpha[step];

  // The same step as in the last call gives the same tree, which is still in
  // place. Several complexities often select one step: the complexities of a
  // cross-validation come from the sequence of the tree on all rows, and the
  // tree of a fold has a sequence of its own.
  if (step == this->currentStep) return;
  this->currentStep = step;

  // Cut the tree back: one pass from the top decides for every node whether
  // it is still part of the tree and which leaf it falls in
  IctState state = this->grown;
  for (int k = 0; k < this->nNodes; k++) {
    const int p = this->parentRow[k];
    this->internal[k] = !this->grown.isLeaf[k] && !ISNAN(this->pruneAlpha[k]) && !(this->pruneAlpha[k] <= chosen);
    const bool kept = p < 0 || (state.kept[p] && this->internal[p]);
    state.kept[k] = kept;
    state.isLeaf[k] = kept && !this->internal[k];
    this->leafOf[k] = state.isLeaf[k] ? k : (p < 0 ? -1 : this->leafOf[p]);
  }

  // The order on the remaining leaves: every leaf is replaced by its leaf
  // in the pruned tree, since the region of that leaf covers it
  state.pairs.reserve(this->grownPairs.size());
  for (const std::pair<int, int> &pair : this->grownPairs) {
    const int a = this->leafOf[pair.first];
    const int b = this->leafOf[pair.second];
    if (a != b) state.pairs.emplace_back(a, b);
  }
  sortPairs(state.pairs);

  if (this->regression) {
    this->valueOf = ictValues(state, this->grownValue, this->mean, this->size, this->solver);
  } else {
    this->labelOf = ictLabels(state, this->grownLabel, this->counts, this->solver, this->direct);
  }

  // The leaf of the final tree that every row is or falls in. ICT merged
  // further leaves into their parents, which the state records.
  this->leaves = 0;
  for (int k = 0; k < this->nNodes; k++) {
    const int p = this->parentRow[k];
    if (state.kept[k]) {
      this->leafOf[k] = state.isLeaf[k] ? k : -1;
      if (state.isLeaf[k]) this->leaves++;
    } else {
      this->leafOf[k] = p < 0 ? -1 : this->leafOf[p];
    }
  }
}

// [[Rcpp::export]]
Rcpp::List cvErrors(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::IntegerVector &fold,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const Rcpp::NumericVector &at,
    const Rcpp::RObject &solver,
    const bool direct) {

  const bool regression = (TYPEOF(y) == REALSXP || TYPEOF(y) == INTSXP) && !Rf_isObject(y);
  if (!Rf_isFactor(y) && !regression) {
    Rcpp::stop("y must be a factor or a numeric or integer vector.");
  }
  const size_t leafSize = checkGrowArguments(X, Rf_xlength(y), monotoneCols, minLeafSize);
  const R_xlen_t nRows = X.nrow();

  if (fold.length() != nRows) {
    Rcpp::stop("fold must have one element per row of X.");
  }
  int nFolds = 0;
  for (const int part : fold) {
    if (part == NA_INTEGER || part < 1) Rcpp::stop("fold must hold whole numbers of at least 1.");
    nFolds = std::max(nFolds, part);
  }

  // The response: class codes, or numbers with the range that the squared
  // errors are measured against
  Rcpp::IntegerVector labels;
  Rcpp::NumericVector response;
  double scale = 1.0;
  if (regression) {
    response = Rcpp::as<Rcpp::NumericVector>(y);
    double lowest = response[0];
    double highest = lowest;
    for (const double value : response) {
      if (!R_FINITE(value)) Rcpp::stop("y must not contain missing or infinite values.");
      lowest = std::min(lowest, value);
      highest = std::max(highest, value);
    }
    if (highest > lowest) scale = highest - lowest;
    if (!R_FINITE(scale)) Rcpp::stop("The values of y lie too far apart to compute their squared error.");
  } else {
    labels = Rcpp::IntegerVector(y);
    if (Rcpp::is_true(Rcpp::any(Rcpp::is_na(labels)))) {
      Rcpp::stop("y must not contain missing values.");
    }
    const Rcpp::CharacterVector classes = labels.attr("levels");
    checkFactorLevels(X, monotoneCols, classes.length());
  }

  // The columns are sorted once, for the trees of all folds
  const SortedColumns sortedColumns(X, monotoneCols);

  // Per step the sum of the errors, and their mean and sum of squared
  // deviations from the mean over the rows seen so far
  const R_xlen_t nSteps = at.length();
  Rcpp::NumericVector total(nSteps);
  std::vector<double> runningMean(nSteps, 0.0);
  std::vector<double> squares(nSteps, 0.0);
  R_xlen_t seen = 0;

  for (int v = 1; v <= nFolds; v++) {

    std::deque<size_t> in;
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
    const Rcpp::List tree = regression
      ? growRegressionTree(X, response, in, sortedColumns, monotoneCols, leafSize, false)
      : growClassificationTree(X, labels, in, sortedColumns, monotoneCols, leafSize, false);
    const Rcpp::List sequence = regression ? pruningSequenceRegression(tree) : pruningSequence(tree);
    const std::vector<int> leafRow = leafRowsOf(tree, X, out);

    SequenceTree steps(tree, sequence["pruneAlpha"], sequence["alpha"], solver, direct);

    for (R_xlen_t s = 0; s < nSteps; s++) {
      Rcpp::checkUserInterrupt();

      steps.cutBack(at[s]);

      R_xlen_t count = seen;
      for (size_t i = 0; i < out.size(); i++) {
        const int leaf = steps.leafOf[leafRow[i]];
        if (leaf < 0) Rcpp::stop("A left-out row does not fall in a leaf of the tree of its fold.");

        double error;
        if (regression) {
          const double difference = (steps.valueOf[leaf] - response[out[i]]) / scale;
          error = difference * difference;
        } else {
          error = std::fabs(steps.labelOf[leaf] - labels[out[i]]);
        }

        count++;
        total[s] += error;
        const double before = error - runningMean[s];
        runningMean[s] += before / static_cast<double>(count);
        squares[s] += before * (error - runningMean[s]);
      }
    }

    seen += out.size();
  }

  // The standard error of the mean error of a step
  Rcpp::NumericVector se(nSteps, NA_REAL);
  if (seen > 1) {
    for (R_xlen_t s = 0; s < nSteps; s++) {
      const double variance = squares[s] / static_cast<double>(seen - 1);
      se[s] = std::sqrt(variance > 0.0 ? variance : 0.0) / std::sqrt(static_cast<double>(seen));
    }
  }

  return Rcpp::List::create(Rcpp::Named("total") = total, Rcpp::Named("se") = se, Rcpp::Named("scale") = scale);
}

// [[Rcpp::export]]
Rcpp::List sequenceTable(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const Rcpp::RObject &solver,
    const bool direct) {

  SequenceTree steps(tree, pruneAlpha, stepAlpha, solver, direct);

  // What the error of a leaf is computed from
  const Rcpp::List nodes = tree["nodes"];
  std::vector<Rcpp::NumericVector> counts;
  Rcpp::NumericVector sse, size, mean;
  if (steps.regression) {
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
    const Rcpp::RObject &solver,
    const bool direct) {

  SequenceTree steps(tree, pruneAlpha, stepAlpha, solver, direct);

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
      if (steps.regression) {
        const double difference = steps.valueOf[leaf] - response[i];
        errors(i, s) = difference * difference;
      } else {
        errors(i, s) = std::fabs(steps.labelOf[leaf] - response[i]);
      }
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

  const bool isNumber = (TYPEOF(y) == REALSXP || TYPEOF(y) == INTSXP) && !Rf_isObject(y);
  if (!Rf_isFactor(y) && !isNumber) {
    Rcpp::stop("y must be a factor or a numeric or integer vector.");
  }
  const size_t leafSize = checkGrowArguments(X, Rf_xlength(y), monotoneCols, minLeafSize);

  if (rows.length() < 1) {
    Rcpp::stop("rows must hold at least one row.");
  }
  std::deque<size_t> index;
  int previous = 0;
  for (const int row : rows) {
    if (row == NA_INTEGER || row <= previous || row > X.nrow()) {
      Rcpp::stop("rows must hold rows of X in increasing order.");
    }
    index.push_back(static_cast<size_t>(row - 1));
    previous = row;
  }

  const SortedColumns sortedColumns(X, monotoneCols);

  if (isNumber) {
    return growRegressionTree(X, Rcpp::as<Rcpp::NumericVector>(y), index, sortedColumns, monotoneCols, leafSize, false);
  }
  const Rcpp::IntegerVector labels(y);
  if (Rcpp::is_true(Rcpp::any(Rcpp::is_na(labels)))) {
    Rcpp::stop("y must not contain missing values.");
  }
  const Rcpp::CharacterVector classes = labels.attr("levels");
  checkFactorLevels(X, monotoneCols, classes.length());
  return growClassificationTree(X, labels, index, sortedColumns, monotoneCols, leafSize, false);
}
