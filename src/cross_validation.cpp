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
// The trees of a sequence are nested, so the isotonic regression of the leaf
// means of one step is carried on to the next (updateFit()): merged leaves
// that had one value keep it, and otherwise only the leaves within the range
// of the values of the merged leaves are solved again.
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
#include <string>
#include <utility>
#include <vector>
#include "cross_validation.h"
#include "classification_tree.h"
#include "regression_tree.h"
#include "prediction.h"
#include "pruning.h"
#include "relabel.h"
#include "isotonic_quantiles.h"
#include "quantile_tree.h"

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
    this->percents = treePercents(tree);
    if (!this->percents.empty()) {
      if (!solver.isNULL()) {
        Rcpp::stop("The quantiles of a tree are computed by the built-in solver, so solver must be \"maxflow\".");
      }
      this->grownObservations = leafObservations(tree);
      this->grownQuantiles = readQuantileColumns(nodes, this->percents);
    }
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
  const bool later = this->currentStep >= 0 && step > this->currentStep;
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

  if (this->regression && !this->percents.empty()) {
    // The responses of the leaves and the solution of the solver, which is
    // exact, are carried from step to step
    const bool incremental = later && !this->fitLeaves.empty();
    this->updateObservations(incremental);
    this->updateQuantileFit(state, incremental, this->stepObservations);
    this->quantileOf = ictQuantiles(state, this->grownQuantiles, this->stepObservations, this->percents, &this->quantileFit, true);

    // ICT gave the nodes that it merged a copy of the responses below them
    std::vector<bool> isLeaf(this->nNodes, false);
    for (const int k : this->fitLeaves) isLeaf[k] = true;
    for (int k = 0; k < this->nNodes; k++) {
      if (!isLeaf[k] && !this->stepObservations[k].empty()) std::vector<double>().swap(this->stepObservations[k]);
    }
    this->valueOf = this->quantileOf[mainLevel(this->percents)];
  } else if (this->regression) {
    // The built-in solver is exact, so its solution can be carried from step
    // to step. A solver written in R relabels every tree on its own.
    if (this->solver.isNULL()) {
      this->updateFit(state, later && !this->fitLeaves.empty());
      this->valueOf = ictValues(state, this->grownValue, this->mean, this->size, this->solver, &this->fit);
    } else {
      this->valueOf = ictValues(state, this->grownValue, this->mean, this->size, this->solver);
    }
  } else if (this->solver.isNULL()) {
    this->updateReach(state, later && !this->reachLeaves.empty());
    this->labelOf = ictLabels(state, this->grownLabel, this->counts, this->solver, this->direct, &this->reachLabel);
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

void SequenceTree::updateObservations(const bool incremental) {

  if (!incremental) {
    // The responses of every leaf: those of the leaves of the grown tree
    // that it holds
    this->stepObservations.assign(this->nNodes, std::vector<double>());
    for (int k = 0; k < this->nNodes; k++) {
      if (!this->grown.isLeaf[k]) continue;
      std::vector<double> &target = this->stepObservations[this->leafOf[k]];
      target.insert(target.end(), this->grownObservations[k].begin(), this->grownObservations[k].end());
    }
    for (int k = 0; k < this->nNodes; k++) {
      if (!this->grown.isLeaf[k] && !this->stepObservations[k].empty()) {
        std::sort(this->stepObservations[k].begin(), this->stepObservations[k].end());
      }
    }
    return;
  }

  // A leaf of the earlier step that is still a leaf keeps its responses. The
  // others pass theirs to the leaf that now holds them. `pieces` counts the
  // earlier leaves of a new leaf, and `firstPiece` holds the size of the first.
  std::vector<int> pieces(this->nNodes, 0);
  std::vector<size_t> firstPiece(this->nNodes, 0);
  std::vector<int> merged;
  for (const int q : this->fitLeaves) {
    const int p = this->leafOf[q];
    if (p == q) continue;
    std::vector<double> &target = this->stepObservations[p];
    if (pieces[p] == 0) {
      merged.push_back(p);
      target.clear();
    }
    if (pieces[p] == 1) firstPiece[p] = target.size();
    pieces[p]++;
    target.insert(target.end(), this->stepObservations[q].begin(), this->stepObservations[q].end());
    std::vector<double>().swap(this->stepObservations[q]);
  }

  // Two sorted pieces are merged, more are sorted
  for (const int p : merged) {
    std::vector<double> &target = this->stepObservations[p];
    if (pieces[p] == 2) {
      std::inplace_merge(target.begin(), target.begin() + firstPiece[p], target.end());
    } else if (pieces[p] > 2) {
      std::sort(target.begin(), target.end());
    }
  }
}

double SequenceTree::pinballOf(const double response, const int leaf, const double scale) const {
  double loss = 0.0;
  for (size_t j = 0; j < this->percents.size(); j++) {
    const double level = this->percents[j] / 100.0;
    const double difference = (response - this->quantileOf[j][leaf]) / scale;
    loss += difference >= 0.0 ? level * difference : (level - 1.0) * difference;
  }
  return loss / static_cast<double>(this->percents.size());
}

std::vector<double> SequenceTree::fitRows(
    const std::vector<int> &rows,
    const std::vector<std::pair<int, int>> &pairs) const {

  // The leaves and the pairs reach the solver as the rounds of ICT pass them:
  // the leaves in the sequence of the node table, the pairs sorted
  std::vector<int> positionOf(this->nNodes, -1);
  std::vector<double> leafMeans(rows.size()), leafSizes(rows.size());
  for (size_t l = 0; l < rows.size(); l++) {
    positionOf[rows[l]] = static_cast<int>(l);
    leafMeans[l] = this->mean[rows[l]];
    leafSizes[l] = this->size[rows[l]];
  }

  std::vector<std::pair<size_t, size_t>> leafPairs;
  leafPairs.reserve(pairs.size());
  for (const std::pair<int, int> &pair : pairs) {
    leafPairs.emplace_back(positionOf[pair.first], positionOf[pair.second]);
  }

  return monotoneValues(leafMeans, leafSizes, leafPairs, this->solver);
}

void SequenceTree::updateFit(const IctState &state, const bool incremental) {

  std::vector<int> leaves;
  for (int k = 0; k < this->nNodes; k++) {
    if (state.kept[k] && state.isLeaf[k]) leaves.push_back(k);
  }

  std::vector<double> newFit = this->carryFit(
    state, leaves, incremental, this->fit,
    [this](const int k) { return static_cast<double>(this->mean[k]); },
    [this](const std::vector<int> &rows, const std::vector<std::pair<int, int>> &pairs) { return this->fitRows(rows, pairs); });

  this->fit.swap(newFit);
  this->fitLeaves.swap(leaves);
}

void SequenceTree::updateQuantileFit(const IctState &state, const bool incremental, std::vector<std::vector<double>> &observations) {

  std::vector<int> leaves;
  for (int k = 0; k < this->nNodes; k++) {
    if (state.kept[k] && state.isLeaf[k]) leaves.push_back(k);
  }

  const size_t nLevels = this->percents.size();
  if (this->quantileFit.size() != nLevels) this->quantileFit.assign(nLevels, std::vector<double>());

  for (size_t j = 0; j < nLevels; j++) {
    const int percent = this->percents[j];
    std::vector<double> newFit = this->carryFit(
      state, leaves, incremental, this->quantileFit[j],
      [this, j](const int k) { return this->grownQuantiles[j][k]; },
      [this, percent, &observations](const std::vector<int> &rows, const std::vector<std::pair<int, int>> &pairs) {
        // The responses are lent to the solver and taken back
        std::vector<int> positionOf(this->nNodes, -1);
        std::vector<std::vector<double>> groups(rows.size());
        for (size_t l = 0; l < rows.size(); l++) {
          positionOf[rows[l]] = static_cast<int>(l);
          groups[l].swap(observations[rows[l]]);
        }
        std::vector<std::pair<size_t, size_t>> leafPairs;
        leafPairs.reserve(pairs.size());
        for (const std::pair<int, int> &pair : pairs) {
          leafPairs.emplace_back(positionOf[pair.first], positionOf[pair.second]);
        }
        const std::vector<double> solved = solveIsotonicQuantiles(groups, leafPairs, percent);
        for (size_t l = 0; l < rows.size(); l++) {
          groups[l].swap(observations[rows[l]]);
        }
        return solved;
      });
    this->quantileFit[j].swap(newFit);
  }

  this->fitLeaves.swap(leaves);
}

std::vector<double> SequenceTree::carryFit(
    const IctState &state,
    const std::vector<int> &leaves,
    const bool incremental,
    const std::vector<double> &earlier,
    const std::function<double(int)> &own,
    const std::function<std::vector<double>(const std::vector<int>&, const std::vector<std::pair<int, int>>&)> &solve) const {

  std::vector<double> newFit(this->nNodes, 0.0);

  if (!incremental) {
    bool violating = false;
    for (const std::pair<int, int> &pair : state.pairs) {
      if (own(pair.first) > own(pair.second)) {
        violating = true;
        break;
      }
    }

    if (violating) {
      const std::vector<double> solved = solve(leaves, state.pairs);
      for (size_t l = 0; l < leaves.size(); l++) {
        newFit[leaves[l]] = solved[l];
      }
    } else {
      for (const int k : leaves) {
        newFit[k] = own(k);
      }
    }
    return newFit;
  }

  // The lowest and the highest earlier value among the leaves that were
  // merged into every new leaf. A leaf that was a leaf before keeps its value
  // for now.
  std::vector<double> lowest(this->nNodes, 0.0), highest(this->nNodes, 0.0);
  std::vector<bool> merged(this->nNodes, false);
  for (const int q : this->fitLeaves) {
    const int p = this->leafOf[q];
    if (p == q) {
      newFit[q] = earlier[q];
    } else if (!merged[p]) {
      merged[p] = true;
      lowest[p] = earlier[q];
      highest[p] = earlier[q];
    } else {
      lowest[p] = std::min(lowest[p], earlier[q]);
      highest[p] = std::max(highest[p], earlier[q]);
    }
  }

  // Merged leaves with one value keep it. The others open a range of values
  // that has to be solved again.
  std::vector<std::pair<double, double>> ranges;
  for (const int p : leaves) {
    if (!merged[p]) continue;
    newFit[p] = lowest[p];
    if (lowest[p] < highest[p]) ranges.emplace_back(lowest[p], highest[p]);
  }

  if (!ranges.empty()) {

    // Ranges that overlap or touch are joined
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<double, double>> joined;
    for (const std::pair<double, double> &range : ranges) {
      if (!joined.empty() && range.first <= joined.back().second) {
        joined.back().second = std::max(joined.back().second, range.second);
      } else {
        joined.push_back(range);
      }
    }

    // The joined range of every leaf, by the value that it has so far. A new
    // leaf of merged leaves stands at their lowest value, which lies in the
    // same joined range as their highest.
    std::vector<int> rangeOf(this->nNodes, -1);
    std::vector<std::vector<int>> rows(joined.size());
    for (const int k : leaves) {
      const double value = newFit[k];
      size_t from = 0, to = joined.size();
      while (from < to) {
        const size_t middle = (from + to) / 2;
        if (joined[middle].second < value) {
          from = middle + 1;
        } else {
          to = middle;
        }
      }
      if (from < joined.size() && joined[from].first <= value) {
        rangeOf[k] = static_cast<int>(from);
        rows[from].push_back(k);
      }
    }

    // A leaf between two leaves of a range in the order lies in that range
    // as well, so the pairs within a range carry all of its constraints
    std::vector<std::vector<std::pair<int, int>>> pairsOf(joined.size());
    for (const std::pair<int, int> &pair : state.pairs) {
      const int range = rangeOf[pair.first];
      if (range >= 0 && range == rangeOf[pair.second]) pairsOf[range].push_back(pair);
    }

    for (size_t j = 0; j < joined.size(); j++) {
      const std::vector<double> solved = solve(rows[j], pairsOf[j]);
      for (size_t l = 0; l < rows[j].size(); l++) {
        newFit[rows[j][l]] = solved[l];
      }
    }
  }

  return newFit;
}

void SequenceTree::updateReach(const IctState &state, const bool incremental) {

  const size_t nClasses = this->counts.size();
  const size_t nThresholds = nClasses > 0 ? nClasses - 1 : 0;

  std::vector<int> leaves;
  std::vector<int> positionOf(this->nNodes, -1);
  for (int k = 0; k < this->nNodes; k++) {
    if (state.kept[k] && state.isLeaf[k]) {
      positionOf[k] = static_cast<int>(leaves.size());
      leaves.push_back(k);
    }
  }

  // Every leaf takes the earlier answer of the leaves that it holds. A
  // threshold at which the leaves of a merge differ is computed again.
  std::vector<std::vector<char>> newReach(nThresholds, std::vector<char>(this->nNodes, 0));
  std::vector<bool> needed(nThresholds, !incremental);
  bool any = !incremental && nThresholds > 0;

  if (incremental) {
    std::vector<char> seen(this->nNodes);
    for (size_t c = 0; c < nThresholds; c++) {
      std::fill(seen.begin(), seen.end(), 0);
      for (const int q : this->reachLeaves) {
        const int p = this->leafOf[q];
        if (!seen[p]) {
          seen[p] = 1;
          newReach[c][p] = this->reach[c][q];
        } else if (newReach[c][p] != this->reach[c][q]) {
          needed[c] = true;
          any = true;
          break;
        }
      }
    }
  }

  if (any) {
    // The leaves and the pairs reach the solver as the rounds of ICT pass them
    std::vector<std::vector<double>> leafCounts(leaves.size(), std::vector<double>(nClasses, 0.0));
    for (size_t l = 0; l < leaves.size(); l++) {
      for (size_t c = 0; c < nClasses; c++) {
        leafCounts[l][c] = this->counts[c][leaves[l]];
      }
    }

    std::vector<std::pair<size_t, size_t>> leafPairs;
    leafPairs.reserve(state.pairs.size());
    for (const std::pair<int, int> &pair : state.pairs) {
      leafPairs.emplace_back(positionOf[pair.first], positionOf[pair.second]);
    }

    const std::vector<std::vector<bool>> computed = monotoneThresholds(leafCounts, leafPairs, needed);
    for (size_t c = 0; c < nThresholds; c++) {
      if (!needed[c]) continue;
      for (size_t l = 0; l < leaves.size(); l++) {
        newReach[c][leaves[l]] = computed[c][l] ? 1 : 0;
      }
    }
  }

  // A leaf gets the first class at whose threshold its share reaches one half
  std::vector<int> newLabel(this->nNodes, 0);
  for (const int k : leaves) {
    newLabel[k] = static_cast<int>(nClasses);
    for (size_t c = 0; c < nThresholds; c++) {
      if (newReach[c][k]) {
        newLabel[k] = static_cast<int>(c + 1);
        break;
      }
    }
  }

  this->reach.swap(newReach);
  this->reachLeaves.swap(leaves);
  this->reachLabel.swap(newLabel);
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
    const bool direct,
    const Rcpp::RObject &maxDepth = R_NilValue,
    const double minImprovement = 0.0,
    const Rcpp::RObject &quantiles = R_NilValue,
    const std::string &criterion = "squaredError",
    const bool keepTrees = false,
    const double obliqueRowsPerFeature = 0.0) {

  const bool regression = (TYPEOF(y) == REALSXP || TYPEOF(y) == INTSXP) && !Rf_isObject(y);
  if (!Rf_isFactor(y) && !regression) {
    Rcpp::stop("y must be a factor or a numeric or integer vector.");
  }
  const size_t leafSize = checkGrowArguments(X, Rf_xlength(y), monotoneCols, minLeafSize);
  const double depth = checkStoppingRules(maxDepth, minImprovement);
  const std::vector<int> percents = quantilesPercents(quantiles);
  if (!percents.empty() && !regression) {
    Rcpp::stop("quantiles needs a numeric response.");
  }
  if (!R_FINITE(obliqueRowsPerFeature) || obliqueRowsPerFeature < 0.0) {
    Rcpp::stop("obliqueRowsPerFeature must be a number of at least 0.");
  }
  if (obliqueRowsPerFeature > 0.0 && !percents.empty()) {
    Rcpp::stop("Trees for quantiles have no oblique splits.");
  }
  const bool pinballSplits = pinballCriterion(criterion, percents);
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
    const Rcpp::List tree = regression
      ? growRegressionTree(X, response, in, sortedColumns, monotoneCols, leafSize, false, depth, minImprovement, percents, pinballSplits,
                           obliqueRowsPerFeature)
      : growClassificationTree(X, labels, in, sortedColumns, monotoneCols, leafSize, false, depth, minImprovement, obliqueRowsPerFeature);
    const Rcpp::List sequence = regression ? pruningSequenceRegression(tree) : pruningSequence(tree);
    const std::vector<int> leafRow = leafRowsOf(tree, X, out);

    SequenceTree steps(tree, sequence["pruneAlpha"], sequence["alpha"], solver, direct);
    if (keepTrees) {
      trees[v - 1] = Rcpp::List::create(Rcpp::Named("tree") = tree, Rcpp::Named("pruneAlpha") = sequence["pruneAlpha"],
                                        Rcpp::Named("alpha") = sequence["alpha"]);
    }

    for (R_xlen_t s = 0; s < nSteps; s++) {
      Rcpp::checkUserInterrupt();

      steps.cutBack(at[s]);

      R_xlen_t count = seen;
      for (size_t i = 0; i < out.size(); i++) {
        const int leaf = steps.leafOf[leafRow[i]];
        if (leaf < 0) Rcpp::stop("A left-out row does not fall in a leaf of the tree of its fold.");

        double error;
        if (!percents.empty()) {
          // The pinball loss, as a share of the range of the response
          error = steps.pinballOf(response[out[i]], leaf, scale);
          for (size_t j = 0; j < percents.size(); j++) {
            const double quantile = steps.quantileOf[j][leaf];
            if (response[out[i]] < quantile) below(s, j)++;
            if (response[out[i]] <= quantile) atOrBelow(s, j)++;
          }
        } else if (regression) {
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

  const Rcpp::RObject solver = R_NilValue;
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
    SequenceTree steps(tree, part["pruneAlpha"], part["alpha"], solver, true);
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
      // leaves of the grown tree that it holds (Welford, 1962)
      std::vector<double> count(steps.nNodes, 0.0);
      std::vector<double> mean(steps.nNodes, 0.0);
      std::vector<double> squares(steps.nNodes, 0.0);
      for (int k = 0; k < steps.nNodes; k++) {
        const std::vector<double> &observations = steps.grownObservations[k];
        if (observations.empty()) continue;
        const int leaf = steps.leafOf[k];
        for (const double response : observations) {
          count[leaf] += 1.0;
          const double before = response - mean[leaf];
          mean[leaf] += before / count[leaf];
          squares[leaf] += before * (response - mean[leaf]);
        }
      }
      for (size_t i = 0; i < out.size(); i++) {
        const int leaf = steps.leafOf[leafRow[i]];
        if (leaf < 0) Rcpp::stop("A left-out row does not fall in a leaf of the tree of its fold.");
        const double variance = count[leaf] > 1.0 ? squares[leaf] / (count[leaf] - 1.0) : 0.0;
        result(out[i], 0) = std::sqrt(variance > 0.0 ? variance : 0.0);
      }
      continue;
    }

    for (size_t i = 0; i < out.size(); i++) {
      const int leaf = steps.leafOf[leafRow[i]];
      if (leaf < 0) Rcpp::stop("A left-out row does not fall in a leaf of the tree of its fold.");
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
    const Rcpp::RObject &solver,
    const bool direct) {

  SequenceTree steps(tree, pruneAlpha, stepAlpha, solver, direct);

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
      if (!steps.percents.empty()) {
        errors(i, s) = steps.pinballOf(response[i], leaf, 1.0);
      } else if (steps.regression) {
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
  std::vector<size_t> index;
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
