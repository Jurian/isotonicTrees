// ict.cpp
//
// Runs the ICT algorithm on the tree object of the R side.
//
// ictLoop() keeps the state of the tree in plain vectors indexed by the rows
// of the node table: whether a node is still part of the tree, whether it is
// a leaf, its label, and the order on the current leaves as a set of pairs of
// rows. Every round checks the order for a violating pair. If there is one,
// the current leaves are relabelled by monotoneLabels() from relabel.h, using
// the class counts of the node table. Pruning then merges every pair of
// sibling leaves with equal labels into their parent, which gets the
// ordinary smallest median of its own class counts, and continues while new
// pairs arise. Merging does not change the labels of other leaves, so the
// pairs can be merged in any order. The loop ends when no pair is violating,
// which happens at the latest when no node can be pruned any more.
//
// The function returns what changed. ict() in R removes the pruned nodes from
// the node table and clears the split of every node that became a leaf.

#include <set>
#include <utility>
#include <vector>
#include "ict.h"
#include "relabel.h"

/**
 * @brief The smallest median of a class distribution.
 *
 * @param counts The number of observations of every class.
 * @return The first class, counted from 1, whose cumulative count reaches
 *   half of the total.
 */
static int smallestMedian(const std::vector<double> &counts) {
  double total = 0.0;
  for (const double count : counts) total += count;

  double cumulative = 0.0;
  for (size_t c = 0; c < counts.size(); c++) {
    cumulative += counts[c];
    if (2 * cumulative >= total) return static_cast<int>(c + 1);
  }
  return static_cast<int>(counts.size());
}

// [[Rcpp::export]]
Rcpp::List ictLoop(const Rcpp::List &tree, const Rcpp::RObject &solver) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::List order = tree["leafOrder"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const size_t nClasses = classes.length();

  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::IntegerVector left = nodes["left"];
  const Rcpp::IntegerVector right = nodes["right"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const Rcpp::IntegerVector label = nodes["label"];
  const int nNodes = node.length();
  const std::vector<Rcpp::NumericVector> counts = readClassCounts(nodes, classes);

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

  // The state of every node: part of the tree, leaf, label and children
  std::vector<bool> kept(nNodes, true);
  std::vector<bool> isLeaf(nNodes, false);
  std::vector<int> labelOf(nNodes, 0);
  std::vector<int> leftRow(nNodes, -1), rightRow(nNodes, -1);

  for (int k = 0; k < nNodes; k++) {
    isLeaf[k] = leaf[k];
    labelOf[k] = label[k];
    if (!isLeaf[k]) {
      const bool known = left[k] >= 1 && left[k] <= largest && right[k] >= 1 && right[k] <= largest;
      if (!known || rowOf[left[k]] < 0 || rowOf[right[k]] < 0) {
        Rcpp::stop("The node table refers to a child that it does not hold.");
      }
      leftRow[k] = rowOf[left[k]];
      rightRow[k] = rowOf[right[k]];
    }
  }

  // The order on the current leaves, as pairs of rows
  const Rcpp::IntegerVector lower = order["lower"];
  const Rcpp::IntegerVector upper = order["upper"];
  std::set<std::pair<int, int>> pairs;

  for (R_xlen_t p = 0; p < lower.length(); p++) {
    const bool known = lower[p] >= 1 && lower[p] <= largest && upper[p] >= 1 && upper[p] <= largest;
    if (!known || rowOf[lower[p]] < 0 || rowOf[upper[p]] < 0) {
      Rcpp::stop("The leaf order refers to a node that the node table does not hold.");
    }
    pairs.emplace(rowOf[lower[p]], rowOf[upper[p]]);
  }

  int rounds = 0;
  int merged = 0;

  while (true) {

    bool violating = false;
    for (const std::pair<int, int> &pair : pairs) {
      if (labelOf[pair.first] > labelOf[pair.second]) {
        violating = true;
        break;
      }
    }
    if (!violating) break;

    rounds++;
    Rcpp::checkUserInterrupt();

    // Relabel the current leaves
    std::vector<int> leafRows;
    std::vector<int> positionOf(nNodes, -1);
    for (int k = 0; k < nNodes; k++) {
      if (kept[k] && isLeaf[k]) {
        positionOf[k] = static_cast<int>(leafRows.size());
        leafRows.push_back(k);
      }
    }

    std::vector<std::vector<double>> leafCounts(leafRows.size(), std::vector<double>(nClasses, 0.0));
    for (size_t l = 0; l < leafRows.size(); l++) {
      for (size_t c = 0; c < nClasses; c++) {
        leafCounts[l][c] = counts[c][leafRows[l]];
      }
    }

    std::vector<std::pair<size_t, size_t>> leafPairs;
    leafPairs.reserve(pairs.size());
    for (const std::pair<int, int> &pair : pairs) {
      leafPairs.emplace_back(positionOf[pair.first], positionOf[pair.second]);
    }

    const std::vector<int> newLabels = monotoneLabels(leafCounts, leafPairs, solver);
    for (size_t l = 0; l < leafRows.size(); l++) {
      labelOf[leafRows[l]] = newLabels[l];
    }

    // Prune every node whose two children are leaves with the same label,
    // until no such node is left
    bool pruned = true;
    while (pruned) {
      pruned = false;

      for (int k = 0; k < nNodes; k++) {
        if (!kept[k] || isLeaf[k]) continue;

        const int l = leftRow[k];
        const int r = rightRow[k];
        if (!isLeaf[l] || !isLeaf[r] || labelOf[l] != labelOf[r]) continue;

        kept[l] = false;
        kept[r] = false;
        isLeaf[k] = true;

        std::vector<double> ownCounts(nClasses, 0.0);
        for (size_t c = 0; c < nClasses; c++) {
          ownCounts[c] = counts[c][k];
        }
        labelOf[k] = smallestMedian(ownCounts);

        // The parent takes the place of its children in the order
        std::set<std::pair<int, int>> renamed;
        for (const std::pair<int, int> &pair : pairs) {
          const int a = (pair.first == l || pair.first == r) ? k : pair.first;
          const int b = (pair.second == l || pair.second == r) ? k : pair.second;
          if (a != b) renamed.emplace(a, b);
        }
        pairs.swap(renamed);

        merged++;
        pruned = true;
      }
    }
  }

  Rcpp::LogicalVector keptOut(nNodes), leafOut(nNodes);
  Rcpp::IntegerVector labelOut(nNodes);
  for (int k = 0; k < nNodes; k++) {
    keptOut[k] = kept[k];
    leafOut[k] = isLeaf[k];
    labelOut[k] = labelOf[k];
  }

  // The order with node numbers, counted from 1 as in the node table
  Rcpp::IntegerVector lowerOut(pairs.size()), upperOut(pairs.size());
  size_t p = 0;
  for (const std::pair<int, int> &pair : pairs) {
    lowerOut[p] = node[pair.first];
    upperOut[p] = node[pair.second];
    p++;
  }

  return Rcpp::List::create(
    Rcpp::Named("kept") = keptOut,
    Rcpp::Named("leaf") = leafOut,
    Rcpp::Named("label") = labelOut,
    Rcpp::Named("lower") = lowerOut,
    Rcpp::Named("upper") = upperOut,
    Rcpp::Named("rounds") = rounds,
    Rcpp::Named("merged") = merged
  );
}
