// pruning.cpp
//
// Computes the cost-complexity pruning sequence of a grown tree.
//
// The absolute error of every node under the smallest median of its own class
// counts is computed once, as a whole number. The pruning loop then keeps,
// for every row of the node table, whether the node is still an internal node
// of the current tree. Each round walks the current tree from the root and
// computes for every internal node the number of leaves and the absolute
// error of its branch, and from those the ratio g(t), kept as a fraction of
// two whole numbers. The branches with the smallest ratio are pruned
// together, and the round repeats while a branch with that same ratio is
// left. Every round adds one tree to the sequence. Pruning a node collapses
// the internal nodes below it at the same complexity, so a node is internal
// in the tree for complexity alpha exactly when it is reached from the root
// through internal nodes and its pruneAlpha exceeds alpha.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <vector>
#include "pruning.h"
#include "relabel.h"

/**
 * @brief A ratio of two whole numbers, with an exact comparison.
 */
struct Ratio {

  /**
   * @brief The numerator.
   */
  int64_t numerator;

  /**
   * @brief The denominator, always positive.
   */
  int64_t denominator;

  /**
   * @brief Whether this ratio is smaller than another one.
   *
   * @param other The ratio to compare with.
   * @return True when this ratio is smaller.
   */
  bool lessThan(const Ratio &other) const {
    return this->numerator * other.denominator < other.numerator * this->denominator;
  }

  /**
   * @brief Whether this ratio equals another one.
   *
   * @param other The ratio to compare with.
   * @return True when the ratios are equal.
   */
  bool equals(const Ratio &other) const {
    return this->numerator * other.denominator == other.numerator * this->denominator;
  }
};

// [[Rcpp::export]]
Rcpp::List pruningSequence(const Rcpp::List &tree) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const size_t nClasses = classes.length();

  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::IntegerVector left = nodes["left"];
  const Rcpp::IntegerVector right = nodes["right"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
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

  // The children of every internal node, and the root as the one row that is
  // nobody's child
  std::vector<int> leftRow(nNodes, -1), rightRow(nNodes, -1);
  std::vector<bool> isChild(nNodes, false);
  for (int k = 0; k < nNodes; k++) {
    if (leaf[k]) continue;
    const bool known = left[k] >= 1 && left[k] <= largest && right[k] >= 1 && right[k] <= largest;
    if (!known || rowOf[left[k]] < 0 || rowOf[right[k]] < 0) {
      Rcpp::stop("The node table refers to a child that it does not hold.");
    }
    leftRow[k] = rowOf[left[k]];
    rightRow[k] = rowOf[right[k]];
    isChild[leftRow[k]] = true;
    isChild[rightRow[k]] = true;
  }
  int root = -1;
  for (int k = 0; k < nNodes; k++) {
    if (!isChild[k]) {
      if (root >= 0) Rcpp::stop("The node table holds more than one root.");
      root = k;
    }
  }
  if (root < 0) Rcpp::stop("The node table holds no root.");

  // The absolute error of every node under the smallest median of its counts
  std::vector<int64_t> nodeError(nNodes, 0);
  int64_t observations = 0;
  for (int k = 0; k < nNodes; k++) {
    std::vector<double> own(nClasses, 0.0);
    for (size_t c = 0; c < nClasses; c++) {
      own[c] = counts[c][k];
    }
    const int median = smallestMedian(own);
    for (size_t c = 0; c < nClasses; c++) {
      const int64_t count = static_cast<int64_t>(std::llround(own[c]));
      nodeError[k] += count * std::abs(static_cast<int64_t>(c + 1) - median);
      if (k == root) observations += count;
    }
  }
  if (observations <= 0) Rcpp::stop("The tree holds no observations.");

  // Whether a node is an internal node of the current tree. Nodes below a
  // pruned node keep the value they had, but are never reached again.
  std::vector<bool> internal(nNodes, false);
  for (int k = 0; k < nNodes; k++) {
    internal[k] = !leaf[k];
  }
  Rcpp::NumericVector pruneAlpha(nNodes, NA_REAL);

  // The number of leaves and the absolute error of the branch below every
  // node of the current tree
  std::vector<int64_t> branchLeaves(nNodes, 0), branchError(nNodes, 0);
  std::function<void(int)> measure = [&](const int k) {
    if (!internal[k]) {
      branchLeaves[k] = 1;
      branchError[k] = nodeError[k];
      return;
    }
    measure(leftRow[k]);
    measure(rightRow[k]);
    branchLeaves[k] = branchLeaves[leftRow[k]] + branchLeaves[rightRow[k]];
    branchError[k] = branchError[leftRow[k]] + branchError[rightRow[k]];
  };

  // Makes a node a leaf of the current tree at complexity alpha, together
  // with the internal nodes below it
  std::function<void(int, double)> collapse = [&](const int k, const double alpha) {
    if (!internal[k]) return;
    internal[k] = false;
    pruneAlpha[k] = alpha;
    collapse(leftRow[k], alpha);
    collapse(rightRow[k], alpha);
  };

  // The internal nodes of the current tree, from the root down
  std::function<void(int, std::vector<int>&)> internalNodes = [&](const int k, std::vector<int> &found) {
    if (!internal[k]) return;
    found.push_back(k);
    internalNodes(leftRow[k], found);
    internalNodes(rightRow[k], found);
  };

  std::vector<double> alphas;
  std::vector<int> leaves;
  std::vector<double> errors;

  // The first tree is that for complexity 0, so the first round prunes the
  // branches with a ratio of 0 only
  bool first = true;

  while (true) {
    Rcpp::checkUserInterrupt();

    measure(root);
    std::vector<int> candidates;
    internalNodes(root, candidates);

    // The smallest ratio among the internal nodes of the current tree
    Ratio smallest = {0, 1};
    bool found = false;
    for (const int k : candidates) {
      const Ratio ratio = {nodeError[k] - branchError[k], branchLeaves[k] - 1};
      if (!found || ratio.lessThan(smallest)) {
        smallest = ratio;
        found = true;
      }
    }

    const Ratio zero = {0, 1};
    if (!found || (first && !smallest.equals(zero))) {
      // Nothing to prune at this complexity: record the current tree
      if (first) {
        measure(root);
        alphas.push_back(0.0);
        leaves.push_back(static_cast<int>(branchLeaves[root]));
        errors.push_back(static_cast<double>(branchError[root]) / observations);
        first = false;
      }
      if (!found) break;
      continue;
    }

    // Prune every branch with the smallest ratio. Pruning one branch can give
    // a node above it the same ratio, so the round repeats until no branch
    // with that ratio is left.
    const double alpha = static_cast<double>(smallest.numerator) /
      static_cast<double>(smallest.denominator) / static_cast<double>(observations);
    while (true) {
      bool pruned = false;
      for (const int k : candidates) {
        if (!internal[k]) continue;
        const Ratio ratio = {nodeError[k] - branchError[k], branchLeaves[k] - 1};
        if (ratio.equals(smallest)) {
          collapse(k, alpha);
          pruned = true;
        }
      }
      if (!pruned) break;
      measure(root);
      candidates.clear();
      internalNodes(root, candidates);
    }

    alphas.push_back(alpha);
    leaves.push_back(static_cast<int>(branchLeaves[root]));
    errors.push_back(static_cast<double>(branchError[root]) / observations);
    first = false;
  }

  return Rcpp::List::create(
    Rcpp::Named("pruneAlpha") = pruneAlpha,
    Rcpp::Named("alpha") = Rcpp::NumericVector(alphas.begin(), alphas.end()),
    Rcpp::Named("leaves") = Rcpp::IntegerVector(leaves.begin(), leaves.end()),
    Rcpp::Named("error") = Rcpp::NumericVector(errors.begin(), errors.end())
  );
}