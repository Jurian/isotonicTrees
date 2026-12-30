// sequence_tree.cpp
//
// Cuts a tree back to the steps of its pruning sequence and makes every step
// monotone.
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
// means of one step is carried on to the next (carryFit()): merged leaves
// that had one value keep it, and otherwise only the leaves within the range
// of the values of the merged leaves are solved again.
//
// The base class comes first, followed by the classes of the three tree types.

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>
#include "sequence_tree.h"
#include "node_table.h"
#include "quantile_tree.h"
#include "relabel.h"

SequenceTree::SequenceTree(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha)
  : pruneAlpha(pruneAlpha), stepAlpha(stepAlpha) {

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
  const bool incremental = this->currentStep >= 0 && step > this->currentStep && !this->stepLeaves.empty();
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

  this->relabel(state, incremental);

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

std::vector<double> SequenceTree::carryFit(
    const IctState &state,
    const std::vector<int> &leaves,
    const bool incremental,
    const std::vector<double> &earlier,
    const std::function<double(int)> &own,
    const std::function<std::vector<double>(const std::vector<int>&, const RowPairs&)> &solve) const {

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
      placeInRows(newFit, leaves, solve(leaves, state.pairs));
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
  for (const int q : this->stepLeaves) {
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
      const size_t range = std::lower_bound(joined.begin(), joined.end(), value,
        [](const std::pair<double, double> &one, const double at) { return one.second < at; }) - joined.begin();
      if (range < joined.size() && joined[range].first <= value) {
        rangeOf[k] = static_cast<int>(range);
        rows[range].push_back(k);
      }
    }

    // A leaf between two leaves of a range in the order lies in that range
    // as well, so the pairs within a range carry all of its constraints
    std::vector<RowPairs> pairsOf(joined.size());
    for (const std::pair<int, int> &pair : state.pairs) {
      const int range = rangeOf[pair.first];
      if (range >= 0 && range == rangeOf[pair.second]) pairsOf[range].push_back(pair);
    }

    for (size_t j = 0; j < joined.size(); j++) {
      placeInRows(newFit, rows[j], solve(rows[j], pairsOf[j]));
    }
  }

  return newFit;
}

LabelSequence::LabelSequence(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const bool direct)
  : SequenceTree(tree, pruneAlpha, stepAlpha), direct(direct) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const Rcpp::IntegerVector label = nodes["label"];
  this->grownLabel.assign(label.begin(), label.end());
  this->counts = readClassCounts(nodes, classes);
}

void LabelSequence::relabel(IctState &state, const bool incremental) {
  this->updateReach(state, incremental);
  this->labelOf = ictLabels(state, this->grownLabel, this->counts, this->direct, &this->reachLabel);
}

double LabelSequence::errorOf(const double response, const int leaf, const double scale) const {
  return std::fabs(this->labelOf[leaf] - response);
}

double LabelSequence::trainingError() const {

  long double sum = 0.0;
  long double rows = 0.0;
  for (int k = 0; k < this->nNodes; k++) {
    if (this->leafOf[k] != k) continue;
    for (size_t c = 0; c < this->counts.size(); c++) {
      sum += this->counts[c][k] * this->errorOf(static_cast<double>(c + 1), k, 1.0);
      rows += this->counts[c][k];
    }
  }
  return static_cast<double>(sum) / static_cast<double>(rows);
}

void LabelSequence::updateReach(const IctState &state, const bool incremental) {

  const size_t nClasses = this->counts.size();
  const size_t nThresholds = nClasses > 0 ? nClasses - 1 : 0;

  std::vector<int> leaves = currentLeaves(state);

  // Every leaf takes the earlier answer of the leaves that it holds. A
  // threshold at which the leaves of a merge differ is computed again.
  std::vector<std::vector<char>> newReach(nThresholds, std::vector<char>(this->nNodes, 0));
  std::vector<bool> needed(nThresholds, !incremental);
  bool any = !incremental && nThresholds > 0;

  if (incremental) {
    std::vector<char> seen(this->nNodes);
    for (size_t c = 0; c < nThresholds; c++) {
      std::fill(seen.begin(), seen.end(), 0);
      for (const int q : this->stepLeaves) {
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
    const std::vector<std::vector<bool>> computed = monotoneThresholds(
      leafClassCounts(this->counts, leaves), LeafPositions(leaves, this->nNodes).pairsOf(state.pairs), needed);
    for (size_t c = 0; c < nThresholds; c++) {
      if (needed[c]) placeInRows(newReach[c], leaves, computed[c]);
    }
  }

  // A leaf gets the first class at whose threshold its share reaches one half
  std::vector<int> newLabel(this->nNodes, 0);
  for (const int k : leaves) {
    newLabel[k] = firstReached(newReach, k);
  }

  this->reach.swap(newReach);
  this->stepLeaves.swap(leaves);
  this->reachLabel.swap(newLabel);
}

MeanSequence::MeanSequence(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha)
  : SequenceTree(tree, pruneAlpha, stepAlpha) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::NumericVector value = nodes["value"];
  this->grownValue.assign(value.begin(), value.end());
  this->mean = readGrownValues(nodes);
  this->size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  this->sse = Rcpp::as<Rcpp::NumericVector>(nodes["sse"]);
}

void MeanSequence::relabel(IctState &state, const bool incremental) {

  // The solver is exact, so its solution can be carried from step to step
  std::vector<int> leaves = currentLeaves(state);
  this->fit = this->carryFit(
    state, leaves, incremental, this->fit,
    [this](const int k) { return static_cast<double>(this->mean[k]); },
    [this](const std::vector<int> &rows, const RowPairs &pairs) {
      return leafMonotoneValues(this->mean, this->size, rows, LeafPositions(rows, this->nNodes).pairsOf(pairs));
    });
  this->stepLeaves.swap(leaves);

  this->valueOf = ictValues(state, this->grownValue, this->mean, this->size, &this->fit);
}

double MeanSequence::errorOf(const double response, const int leaf, const double scale) const {
  const double difference = (this->valueOf[leaf] - response) / scale;
  return difference * difference;
}

double MeanSequence::trainingError() const {

  // The squared error of a leaf around its mean, and the distance of its value
  // from that mean
  long double sum = 0.0;
  long double rows = 0.0;
  for (int k = 0; k < this->nNodes; k++) {
    if (this->leafOf[k] != k) continue;
    const double distance = this->valueOf[k] - this->mean[k];
    sum += this->sse[k] + this->size[k] * (distance * distance);
    rows += this->size[k];
  }
  return static_cast<double>(sum) / static_cast<double>(rows);
}

QuantileSequence::QuantileSequence(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha)
  : SequenceTree(tree, pruneAlpha, stepAlpha), percents(treePercents(tree)),
    grownObservations(leafObservations(tree)), grownQuantiles(readQuantileColumns(tree["nodes"], this->percents)) {}

void QuantileSequence::relabel(IctState &state, const bool incremental) {

  // The responses of the leaves and the solution of the solver, which is
  // exact, are carried from step to step
  this->updateObservations(incremental);
  this->updateQuantileFit(state, incremental);
  this->quantileOf = ictQuantiles(state, this->grownQuantiles, this->stepObservations, this->percents, &this->quantileFit, true);

  // ICT gave the nodes that it merged a copy of the responses below them
  std::vector<bool> isLeaf(this->nNodes, false);
  for (const int k : this->stepLeaves) isLeaf[k] = true;
  for (int k = 0; k < this->nNodes; k++) {
    if (!isLeaf[k] && !this->stepObservations[k].empty()) std::vector<double>().swap(this->stepObservations[k]);
  }
}

void QuantileSequence::updateObservations(const bool incremental) {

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
  for (const int q : this->stepLeaves) {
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

void QuantileSequence::updateQuantileFit(const IctState &state, const bool incremental) {

  std::vector<int> leaves = currentLeaves(state);
  this->quantileFit.resize(this->percents.size());

  for (size_t j = 0; j < this->percents.size(); j++) {
    const int percent = this->percents[j];
    this->quantileFit[j] = this->carryFit(
      state, leaves, incremental, this->quantileFit[j],
      [this, j](const int k) { return this->grownQuantiles[j][k]; },
      [this, percent](const std::vector<int> &rows, const RowPairs &pairs) {
        return leafMonotoneQuantiles(this->stepObservations, rows, LeafPositions(rows, this->nNodes).pairsOf(pairs), {percent})[0];
      });
  }

  this->stepLeaves.swap(leaves);
}

double QuantileSequence::errorOf(const double response, const int leaf, const double scale) const {

  double loss = 0.0;
  for (size_t j = 0; j < this->percents.size(); j++) {
    const double level = this->percents[j] / 100.0;
    const double difference = (response - this->quantileOf[j][leaf]) / scale;
    loss += difference >= 0.0 ? level * difference : (level - 1.0) * difference;
  }
  return loss / static_cast<double>(this->percents.size());
}

double QuantileSequence::trainingError() const {

  // The pinball loss of the responses of every leaf of the grown tree around
  // the values of the leaf that holds it
  long double sum = 0.0;
  long double rows = 0.0;
  std::vector<double> values(this->percents.size());
  for (int k = 0; k < this->nNodes; k++) {
    const std::vector<double> &observations = this->grownObservations[k];
    if (observations.empty()) continue;
    for (size_t j = 0; j < values.size(); j++) {
      values[j] = this->quantileOf[j][this->leafOf[k]];
    }
    sum += meanPinballLoss(observations, values, this->percents);
    rows += observations.size();
  }
  return static_cast<double>(sum) / static_cast<double>(rows);
}

void QuantileSequence::countBelow(const double response, const int leaf, const int step, Rcpp::IntegerMatrix &below, Rcpp::IntegerMatrix &atOrBelow) const {
  for (size_t j = 0; j < this->percents.size(); j++) {
    const double quantile = this->quantileOf[j][leaf];
    if (response < quantile) below(step, j)++;
    if (response <= quantile) atOrBelow(step, j)++;
  }
}

std::unique_ptr<SequenceTree> makeSequenceTree(
    const Rcpp::List &tree,
    const Rcpp::NumericVector &pruneAlpha,
    const Rcpp::NumericVector &stepAlpha,
    const bool direct) {

  const bool regression = tree.containsElementNamed("type") && Rcpp::as<std::string>(tree["type"]) == "regression";
  if (!regression) return std::make_unique<LabelSequence>(tree, pruneAlpha, stepAlpha, direct);
  if (treePercents(tree).empty()) return std::make_unique<MeanSequence>(tree, pruneAlpha, stepAlpha);
  return std::make_unique<QuantileSequence>(tree, pruneAlpha, stepAlpha);
}
