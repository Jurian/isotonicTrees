// ict.cpp
//
// Runs the ICT algorithm on the tree object of the R side.
//
// The rounds are the same for classification and regression trees and live in
// runRounds(). It keeps the state of the tree in an IctState, in plain
// vectors indexed by the rows of the node table: whether a node is still part
// of the tree, whether it is a leaf, its children, and the order on the
// current leaves as a set of pairs of rows (IctState is declared in ict.h,
// since the cross-validation of cross_validation.cpp builds one per pruned
// tree). Every round checks the order for
// a violating pair. If there is one, the current leaves are relabelled.
// Pruning then merges every pair of sibling leaves with the same label into
// their parent, which gets a label as described below, and continues
// while new pairs arise. Merging does not change the labels of other leaves,
// so the pairs can be merged in any order. In the order on the leaves, the
// parent takes the place of its merged children, which is applied once per
// round. The rounds end when no pair is violating, which happens at the latest
// when no node can be pruned any more.
//
// What a label is differs per tree type, so runRounds() receives four
// functions: whether a pair of leaves violates the order, how the current
// leaves are relabelled, whether two sibling leaves have the same label, and
// how a merged parent is labelled. ictLabels() supplies them for class labels,
// with monotoneLabels() from relabel.h and the smallest median of the class
// counts. ictValues() supplies them for fitted values, with
// monotoneValues(). ictRounds() and ictRoundsRegression() read the tree
// object, call them and describe the result for the R side.
//
// The label of a merged parent decides how many rounds there are. In the
// algorithm as published the parent gets the label of its own observations,
// which can violate the order again, so that a further round follows. In the
// direct version the parent keeps the label that its two children share. The
// pruned tree then predicts what the relabelled tree predicted, so it is
// monotone and one round is enough. ictRounds() offers both, and
// ictRoundsRegression() always works directly: for the squared error the
// relabelling is unique, and both versions end with the same tree unless a
// mean of a merged parent happens to equal the value of its sibling.
//
// Both functions return what changed. ict() in R removes the pruned nodes
// from the node table and clears the split of every node that became a leaf.

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>
#include "ict.h"
#include "relabel.h"
#include "isotonic_quantiles.h"
#include "quantile_tree.h"

void sortPairs(std::vector<std::pair<int, int>> &pairs) {
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
}

IctState readState(const Rcpp::List &tree) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::List order = tree["leafOrder"];

  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::IntegerVector left = nodes["left"];
  const Rcpp::IntegerVector right = nodes["right"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];

  IctState state;
  state.nNodes = node.length();
  state.rounds = 0;
  state.merged = 0;
  const int nNodes = state.nNodes;

  // The row of every node number
  int largest = 0;
  for (int k = 0; k < nNodes; k++) {
    if (node[k] < 1) Rcpp::stop("The node table holds an invalid node number.");
    largest = std::max(largest, static_cast<int>(node[k]));
  }
  std::vector<int> rowOf(largest + 1, -1);
  for (int k = 0; k < nNodes; k++) {
    rowOf[node[k]] = k;
  }

  state.node.assign(node.begin(), node.end());
  state.kept.assign(nNodes, true);
  state.isLeaf.assign(nNodes, false);
  state.leftRow.assign(nNodes, -1);
  state.rightRow.assign(nNodes, -1);

  for (int k = 0; k < nNodes; k++) {
    state.isLeaf[k] = leaf[k];
    if (!state.isLeaf[k]) {
      const bool known = left[k] >= 1 && left[k] <= largest && right[k] >= 1 && right[k] <= largest;
      if (!known || rowOf[left[k]] < 0 || rowOf[right[k]] < 0) {
        Rcpp::stop("The node table refers to a child that it does not hold.");
      }
      state.leftRow[k] = rowOf[left[k]];
      state.rightRow[k] = rowOf[right[k]];
    }
  }

  // The order on the current leaves, as pairs of rows
  const Rcpp::IntegerVector lower = order["lower"];
  const Rcpp::IntegerVector upper = order["upper"];

  state.pairs.reserve(lower.length());
  for (R_xlen_t p = 0; p < lower.length(); p++) {
    const bool known = lower[p] >= 1 && lower[p] <= largest && upper[p] >= 1 && upper[p] <= largest;
    if (!known || rowOf[lower[p]] < 0 || rowOf[upper[p]] < 0) {
      Rcpp::stop("The leaf order refers to a node that the node table does not hold.");
    }
    state.pairs.emplace_back(rowOf[lower[p]], rowOf[upper[p]]);
  }
  sortPairs(state.pairs);

  return state;
}

/**
 * @brief Run the rounds of the ICT algorithm on the state of a tree.
 *
 * @param state The state of the tree, which is updated.
 * @param violates Whether the leaf in the first row has a higher label than
 *   the leaf in the second row, which it precedes.
 * @param relabel Relabels the current leaves. It receives the rows of the
 *   current leaves and the order on them as pairs of positions in those rows.
 * @param sameLabel Whether the leaves in two rows have the same label.
 * @param labelMerged Labels the node in a row that has just become a leaf,
 *   from its own observations or from its two children, which are still
 *   labelled.
 */
static void runRounds(
    IctState &state,
    const std::function<bool(int, int)> &violates,
    const std::function<void(const std::vector<int>&, const std::vector<std::pair<size_t, size_t>>&)> &relabel,
    const std::function<bool(int, int)> &sameLabel,
    const std::function<void(int)> &labelMerged) {

  const int nNodes = state.nNodes;

  // The node that took the place of a merged leaf. Every other node refers to
  // itself.
  std::vector<int> mergedInto(nNodes);
  for (int k = 0; k < nNodes; k++) {
    mergedInto[k] = k;
  }

  while (true) {

    bool violating = false;
    for (const std::pair<int, int> &pair : state.pairs) {
      if (violates(pair.first, pair.second)) {
        violating = true;
        break;
      }
    }
    if (!violating) break;

    state.rounds++;
    Rcpp::checkUserInterrupt();

    // Relabel the current leaves
    std::vector<int> leafRows;
    std::vector<int> positionOf(nNodes, -1);
    for (int k = 0; k < nNodes; k++) {
      if (state.kept[k] && state.isLeaf[k]) {
        positionOf[k] = static_cast<int>(leafRows.size());
        leafRows.push_back(k);
      }
    }

    std::vector<std::pair<size_t, size_t>> leafPairs;
    leafPairs.reserve(state.pairs.size());
    for (const std::pair<int, int> &pair : state.pairs) {
      leafPairs.emplace_back(positionOf[pair.first], positionOf[pair.second]);
    }

    relabel(leafRows, leafPairs);

    // Prune every node whose two children are leaves with the same label,
    // until no such node is left. The order is needed again only in the next
    // round, so the merges are recorded here and applied to it once.
    bool anyPruned = false;
    bool pruned = true;
    while (pruned) {
      pruned = false;

      for (int k = 0; k < nNodes; k++) {
        if (!state.kept[k] || state.isLeaf[k]) continue;

        const int l = state.leftRow[k];
        const int r = state.rightRow[k];
        if (!state.isLeaf[l] || !state.isLeaf[r] || !sameLabel(l, r)) continue;

        state.kept[l] = false;
        state.kept[r] = false;
        state.isLeaf[k] = true;
        labelMerged(k);

        mergedInto[l] = k;
        mergedInto[r] = k;

        state.merged++;
        pruned = true;
        anyPruned = true;
      }
    }

    // Every merged leaf is replaced in the order by the leaf it ended up in,
    // which can lie several merges above it
    if (anyPruned) {
      std::vector<std::pair<int, int>> renamed;
      renamed.reserve(state.pairs.size());
      for (const std::pair<int, int> &pair : state.pairs) {
        int a = pair.first;
        int b = pair.second;
        while (mergedInto[a] != a) a = mergedInto[a];
        while (mergedInto[b] != b) b = mergedInto[b];
        if (a != b) renamed.emplace_back(a, b);
      }
      sortPairs(renamed);
      state.pairs.swap(renamed);
    }
  }
}

/**
 * @brief Describe the state of a tree after the rounds of ICT for the R side.
 *
 * @param state The state of the tree after the last round.
 * @return A list with `kept` and `leaf` per row of the node table, `lower` and
 *   `upper` with the node numbers of the pairs of the order on the leaves,
 *   and `rounds` and `merged`. The caller adds the labels.
 */
static Rcpp::List stateResult(const IctState &state) {

  Rcpp::LogicalVector keptOut(state.nNodes), leafOut(state.nNodes);
  for (int k = 0; k < state.nNodes; k++) {
    keptOut[k] = state.kept[k];
    leafOut[k] = state.isLeaf[k];
  }

  // The order with node numbers, counted from 1 as in the node table
  Rcpp::IntegerVector lowerOut(state.pairs.size()), upperOut(state.pairs.size());
  size_t p = 0;
  for (const std::pair<int, int> &pair : state.pairs) {
    lowerOut[p] = state.node[pair.first];
    upperOut[p] = state.node[pair.second];
    p++;
  }

  return Rcpp::List::create(
    Rcpp::Named("kept") = keptOut,
    Rcpp::Named("leaf") = leafOut,
    Rcpp::Named("lower") = lowerOut,
    Rcpp::Named("upper") = upperOut,
    Rcpp::Named("rounds") = state.rounds,
    Rcpp::Named("merged") = state.merged
  );
}

std::vector<int> ictLabels(
    IctState &state,
    const std::vector<int> &label,
    const std::vector<Rcpp::NumericVector> &counts,
    const Rcpp::RObject &solver,
    const bool direct,
    const std::vector<int>* relabelled) {

  const size_t nClasses = counts.size();
  std::vector<int> labelOf(label);

  // The class counts of the node in a row
  auto ownCounts = [&](const int k) {
    std::vector<double> own(nClasses, 0.0);
    for (size_t c = 0; c < nClasses; c++) {
      own[c] = counts[c][k];
    }
    return own;
  };

  runRounds(
    state,
    [&](const int a, const int b) { return labelOf[a] > labelOf[b]; },
    [&](const std::vector<int> &leafRows, const std::vector<std::pair<size_t, size_t>> &leafPairs) {
      // The caller may have relabelled the leaves that the first round finds
      if (relabelled != nullptr && state.rounds == 1) {
        for (const int k : leafRows) {
          labelOf[k] = (*relabelled)[k];
        }
        return;
      }

      std::vector<std::vector<double>> leafCounts;
      leafCounts.reserve(leafRows.size());
      for (const int k : leafRows) {
        leafCounts.push_back(ownCounts(k));
      }
      const std::vector<int> newLabels = monotoneLabels(leafCounts, leafPairs, solver);
      for (size_t l = 0; l < leafRows.size(); l++) {
        labelOf[leafRows[l]] = newLabels[l];
      }
    },
    [&](const int l, const int r) { return labelOf[l] == labelOf[r]; },
    [&](const int k) {
      // The direct version keeps the label that the two children share. The
      // tree then stays monotone, and this round is the last.
      labelOf[k] = direct ? labelOf[state.leftRow[k]] : smallestMedian(ownCounts(k));
    }
  );

  return labelOf;
}

std::vector<double> ictValues(
    IctState &state,
    const std::vector<double> &value,
    const Rcpp::NumericVector &mean,
    const Rcpp::NumericVector &size,
    const Rcpp::RObject &solver,
    const std::vector<double>* relabelled) {

  std::vector<double> valueOf(value);

  // Two values count as the same within one millionth of the range of the
  // means of the leaves. Pooled leaves have exactly the same value, and the
  // margin gives the same tree for a solver that is accurate to it.
  double lowest = 0.0, highest = 0.0;
  bool first = true;
  for (int k = 0; k < state.nNodes; k++) {
    if (!R_FINITE(mean[k]) || !R_FINITE(valueOf[k])) {
      Rcpp::stop("The node table holds a value that is missing or not finite.");
    }
    if (!state.kept[k] || !state.isLeaf[k]) continue;
    lowest = first ? mean[k] : std::min(lowest, static_cast<double>(mean[k]));
    highest = first ? mean[k] : std::max(highest, static_cast<double>(mean[k]));
    first = false;
  }
  const double margin = 1e-6 * (highest - lowest);

  runRounds(
    state,
    [&](const int a, const int b) { return valueOf[a] > valueOf[b]; },
    [&](const std::vector<int> &leafRows, const std::vector<std::pair<size_t, size_t>> &leafPairs) {
      // The caller may have relabelled the leaves that the first round finds
      if (relabelled != nullptr && state.rounds == 1) {
        for (const int k : leafRows) {
          valueOf[k] = (*relabelled)[k];
        }
        return;
      }

      std::vector<double> leafMeans(leafRows.size()), leafSizes(leafRows.size());
      for (size_t l = 0; l < leafRows.size(); l++) {
        leafMeans[l] = mean[leafRows[l]];
        leafSizes[l] = size[leafRows[l]];
      }
      const std::vector<double> newValues = monotoneValues(leafMeans, leafSizes, leafPairs, solver);
      for (size_t l = 0; l < leafRows.size(); l++) {
        valueOf[leafRows[l]] = newValues[l];
      }
    },
    [&](const int l, const int r) {
      const double difference = valueOf[l] - valueOf[r];
      return difference <= margin && -difference <= margin;
    },
    [&](const int k) {
      // The merged node keeps the value that its two children share. With the
      // exact solver the two values are identical. Values that are the same
      // within the margin are replaced by their weighted mean.
      const int l = state.leftRow[k];
      const int r = state.rightRow[k];
      if (valueOf[l] == valueOf[r]) {
        valueOf[k] = valueOf[l];
      } else {
        valueOf[k] = (size[l] * valueOf[l] + size[r] * valueOf[r]) / (size[l] + size[r]);
      }
    }
  );

  return valueOf;
}

std::vector<std::vector<double>> ictQuantiles(
    IctState &state,
    const std::vector<std::vector<double>> &value,
    std::vector<std::vector<double>> &observations,
    const std::vector<int> &percents,
    const std::vector<std::vector<double>>* relabelled,
    const bool keepLeaves) {

  std::vector<std::vector<double>> valueOf(value);
  const size_t nLevels = percents.size();

  runRounds(
    state,
    [&](const int a, const int b) {
      for (size_t j = 0; j < nLevels; j++) {
        if (valueOf[j][a] > valueOf[j][b]) return true;
      }
      return false;
    },
    [&](const std::vector<int> &leafRows, const std::vector<std::pair<size_t, size_t>> &leafPairs) {
      // The caller may have relabelled the leaves that the first round finds
      if (relabelled != nullptr && state.rounds == 1) {
        for (size_t j = 0; j < nLevels; j++) {
          for (const int k : leafRows) {
            valueOf[j][k] = (*relabelled)[j][k];
          }
        }
        return;
      }

      // The responses are lent to the solver and taken back
      std::vector<std::vector<double>> groups(leafRows.size());
      for (size_t l = 0; l < leafRows.size(); l++) {
        groups[l].swap(observations[leafRows[l]]);
      }
      for (size_t j = 0; j < nLevels; j++) {
        const std::vector<double> newValues = solveIsotonicQuantiles(groups, leafPairs, percents[j]);
        for (size_t l = 0; l < leafRows.size(); l++) {
          valueOf[j][leafRows[l]] = newValues[l];
        }
      }
      for (size_t l = 0; l < leafRows.size(); l++) {
        groups[l].swap(observations[leafRows[l]]);
      }
    },
    [&](const int l, const int r) {
      for (size_t j = 0; j < nLevels; j++) {
        if (valueOf[j][l] != valueOf[j][r]) return false;
      }
      return true;
    },
    [&](const int k) {
      // The merged node keeps the values that its two children share, and
      // takes over their responses
      const int l = state.leftRow[k];
      const int r = state.rightRow[k];
      for (size_t j = 0; j < nLevels; j++) {
        valueOf[j][k] = valueOf[j][l];
      }
      observations[k].resize(observations[l].size() + observations[r].size());
      std::merge(observations[l].begin(), observations[l].end(), observations[r].begin(), observations[r].end(),
                 observations[k].begin());
      if (!keepLeaves) {
        std::vector<double>().swap(observations[l]);
        std::vector<double>().swap(observations[r]);
      }
    }
  );

  return valueOf;
}

// [[Rcpp::export]]
Rcpp::List ictRounds(const Rcpp::List &tree, const Rcpp::RObject &solver, const bool direct) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const Rcpp::IntegerVector label = nodes["label"];
  const std::vector<Rcpp::NumericVector> counts = readClassCounts(nodes, classes);

  IctState state = readState(tree);
  const std::vector<int> labelOf = ictLabels(state, std::vector<int>(label.begin(), label.end()), counts, solver, direct);

  Rcpp::List result = stateResult(state);
  result["label"] = Rcpp::IntegerVector(labelOf.begin(), labelOf.end());
  return result;
}

// [[Rcpp::export]]
Rcpp::List ictRoundsRegression(const Rcpp::List &tree, const Rcpp::RObject &solver) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::NumericVector value = nodes["value"];
  const Rcpp::NumericVector size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);

  // The mean of every node. A relabelled tree keeps it next to the new value.
  const Rcpp::NumericVector mean = nodes.containsElementNamed("grownValue") ?
    Rcpp::as<Rcpp::NumericVector>(nodes["grownValue"]) : value;

  IctState state = readState(tree);

  // A tree for quantiles is relabelled from the responses of its leaves, at
  // every level. Its value is the quantile of the main level.
  const std::vector<int> percents = treePercents(tree);
  if (!percents.empty()) {
    if (!solver.isNULL()) {
      Rcpp::stop("The quantiles of a tree are computed by the built-in solver, so solver must be \"maxflow\".");
    }
    std::vector<std::vector<double>> observations = leafObservations(tree);
    const std::vector<std::vector<double>> quantileOf =
      ictQuantiles(state, readQuantileColumns(nodes, percents), observations, percents);

    Rcpp::List columns;
    for (size_t j = 0; j < percents.size(); j++) {
      columns[quantileColumn(percents[j])] = Rcpp::NumericVector(quantileOf[j].begin(), quantileOf[j].end());
    }
    const std::vector<double> &main = quantileOf[mainLevel(percents)];

    Rcpp::List result = stateResult(state);
    result["value"] = Rcpp::NumericVector(main.begin(), main.end());
    result["quantiles"] = columns;
    return result;
  }

  const std::vector<double> valueOf = ictValues(state, std::vector<double>(value.begin(), value.end()), mean, size, solver);

  Rcpp::List result = stateResult(state);
  result["value"] = Rcpp::NumericVector(valueOf.begin(), valueOf.end());
  return result;
}