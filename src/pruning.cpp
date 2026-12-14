// pruning.cpp
//
// Computes the cost-complexity pruning sequence of a grown tree.
//
// weakestLink() holds the method for every tree type. It receives the error
// of every node as a number: for a classification tree the absolute error
// under the smallest median of the class counts, for a regression tree the
// sum of squared errors around the mean. The pruning loop keeps, for every
// row of the node table, whether the node is still an internal node of the
// current tree. Each round walks the current tree from the root and computes
// for every internal node the number of leaves and the error of its branch,
// and from those the ratio g(t), kept as a fraction of two numbers. The
// branches with the smallest ratio are pruned together, and the round repeats
// while a branch with that same ratio is left. Every round adds one tree to
// the sequence. Pruning a node collapses the internal nodes below it at the
// same complexity, so a node is internal in the tree for complexity alpha
// exactly when it is reached from the root through internal nodes and its
// pruneAlpha exceeds alpha.
//
// Two ratios are compared by cross-multiplication, within a tolerance. The
// absolute errors of a classification tree are whole numbers, which a double
// holds exactly, so pruningSequence() passes a tolerance of 0 and ties are
// exact. The squared errors of a regression tree carry rounding, so
// pruningSequenceRegression() passes a small share of the error of the root.
//
// prunedRows() serves pruneTree() on the R side, which cuts a tree back to a
// tree of the sequence. Cross-validation does that for every step of the
// sequence in every fold, so the pass over the node table is done here.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <vector>
#include "pruning.h"
#include "relabel.h"

/**
 * @brief A ratio of two numbers, compared within a tolerance.
 */
struct Ratio {

  /**
   * @brief The numerator.
   */
  double numerator;

  /**
   * @brief The denominator, always positive.
   */
  double denominator;

  /**
   * @brief Whether this ratio is smaller than another one by more than the tolerance.
   *
   * @param other The ratio to compare with.
   * @param tolerance The difference between two ratios that counts as none.
   * @return True when this ratio is smaller.
   */
  bool lessThan(const Ratio &other, const double tolerance) const {
    return this->numerator * other.denominator <
      other.numerator * this->denominator - tolerance * this->denominator * other.denominator;
  }

  /**
   * @brief Whether this ratio equals another one within the tolerance.
   *
   * @param other The ratio to compare with.
   * @param tolerance The difference between two ratios that counts as none.
   * @return True when neither ratio is smaller than the other.
   */
  bool equals(const Ratio &other, const double tolerance) const {
    return !this->lessThan(other, tolerance) && !other.lessThan(*this, tolerance);
  }
};

/**
 * @brief Compute the weakest-link pruning sequence from the error of every node.
 *
 * @param tree A tree object of class `isotonicTree`. The function uses the
 *   columns `node`, `left`, `right` and `leaf` of its element `nodes`.
 * @param nodeError The error of every node when it is a leaf, in the order of
 *   the node table.
 * @param observations The number of observations in the tree, which turns
 *   errors into risks.
 * @param tolerance The difference between two ratios g(t) that counts as
 *   none, in the unit of the errors. 0 compares exactly.
 * @return A list with `pruneAlpha`, `alpha`, `leaves` and `error`, as
 *   described for pruningSequence().
 */
static Rcpp::List weakestLink(
    const Rcpp::List &tree,
    const std::vector<double> &nodeError,
    const double observations,
    const double tolerance) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::IntegerVector left = nodes["left"];
  const Rcpp::IntegerVector right = nodes["right"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const int nNodes = node.length();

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
  if (!(observations > 0)) Rcpp::stop("The tree holds no observations.");

  // Whether a node is an internal node of the current tree. Nodes below a
  // pruned node keep the value they had, but are never reached again.
  std::vector<bool> internal(nNodes, false);
  for (int k = 0; k < nNodes; k++) {
    internal[k] = !leaf[k];
  }
  Rcpp::NumericVector pruneAlpha(nNodes, NA_REAL);

  // The number of leaves and the error of the branch below every node of the
  // current tree
  std::vector<double> branchLeaves(nNodes, 0.0), branchError(nNodes, 0.0);
  std::function<void(int)> measure = [&](const int k) {
    if (!internal[k]) {
      branchLeaves[k] = 1.0;
      branchError[k] = nodeError[k];
      return;
    }
    measure(leftRow[k]);
    measure(rightRow[k]);
    branchLeaves[k] = branchLeaves[leftRow[k]] + branchLeaves[rightRow[k]];
    branchError[k] = branchError[leftRow[k]] + branchError[rightRow[k]];
  };

  // The ratio g(t) of an internal node of the current tree. A branch never has
  // a higher error than its root, so a negative difference is rounding.
  auto ratioOf = [&](const int k) {
    const double gain = nodeError[k] - branchError[k];
    return Ratio{gain > 0.0 ? gain : 0.0, branchLeaves[k] - 1.0};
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
    Ratio smallest = {0.0, 1.0};
    bool found = false;
    for (const int k : candidates) {
      const Ratio ratio = ratioOf(k);
      if (!found || ratio.numerator * smallest.denominator < smallest.numerator * ratio.denominator) {
        smallest = ratio;
        found = true;
      }
    }

    const Ratio zero = {0.0, 1.0};
    if (!found || (first && !smallest.equals(zero, tolerance))) {
      // Nothing to prune at this complexity: record the current tree
      if (first) {
        measure(root);
        alphas.push_back(0.0);
        leaves.push_back(static_cast<int>(branchLeaves[root]));
        errors.push_back(branchError[root] / observations);
        first = false;
      }
      if (!found) break;
      continue;
    }

    // Prune every branch with the smallest ratio. Pruning one branch can give
    // a node above it the same ratio, so the round repeats until no branch
    // with that ratio is left. The first round has complexity 0 by definition.
    const double alpha = first ? 0.0 : smallest.numerator / smallest.denominator / observations;
    while (true) {
      bool pruned = false;
      for (const int k : candidates) {
        if (!internal[k]) continue;
        if (ratioOf(k).equals(smallest, tolerance)) {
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
    errors.push_back(branchError[root] / observations);
    first = false;
  }

  return Rcpp::List::create(
    Rcpp::Named("pruneAlpha") = pruneAlpha,
    Rcpp::Named("alpha") = Rcpp::NumericVector(alphas.begin(), alphas.end()),
    Rcpp::Named("leaves") = Rcpp::IntegerVector(leaves.begin(), leaves.end()),
    Rcpp::Named("error") = Rcpp::NumericVector(errors.begin(), errors.end())
  );
}

// [[Rcpp::export]]
Rcpp::List pruningSequence(const Rcpp::List &tree) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const size_t nClasses = classes.length();
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const Rcpp::IntegerVector parent = nodes["parent"];
  const int nNodes = leaf.length();
  const std::vector<Rcpp::NumericVector> counts = readClassCounts(nodes, classes);

  // The absolute error of every node under the smallest median of its counts,
  // a whole number. The root holds all observations.
  std::vector<double> nodeError(nNodes, 0.0);
  double observations = 0.0;
  for (int k = 0; k < nNodes; k++) {
    std::vector<double> own(nClasses, 0.0);
    for (size_t c = 0; c < nClasses; c++) {
      own[c] = counts[c][k];
    }
    const int median = smallestMedian(own);
    int64_t error = 0;
    int64_t size = 0;
    for (size_t c = 0; c < nClasses; c++) {
      const int64_t count = static_cast<int64_t>(std::llround(own[c]));
      error += count * std::abs(static_cast<int64_t>(c + 1) - median);
      size += count;
    }
    nodeError[k] = static_cast<double>(error);
    if (parent[k] == NA_INTEGER) observations = static_cast<double>(size);
  }

  return weakestLink(tree, nodeError, observations, 0.0);
}

// [[Rcpp::export]]
Rcpp::List pruningSequenceRegression(const Rcpp::List &tree) {

  const Rcpp::List nodes = tree["nodes"];
  // A tree for a quantile has the pinball loss of every node in the place
  // of its squared error
  const Rcpp::NumericVector sse = nodes.containsElementNamed("loss") ? nodes["loss"] : nodes["sse"];
  const Rcpp::NumericVector size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  const Rcpp::IntegerVector parent = nodes["parent"];
  const int nNodes = sse.length();

  // The sum of squared errors of every node around its own mean. The root
  // holds all observations, and its error sets the scale of the tolerance.
  std::vector<double> nodeError(nNodes, 0.0);
  double observations = 0.0;
  double rootError = 0.0;
  for (int k = 0; k < nNodes; k++) {
    if (!R_FINITE(sse[k]) || sse[k] < 0.0) {
      Rcpp::stop("The node table holds an error that is missing or negative.");
    }
    nodeError[k] = sse[k];
    if (parent[k] == NA_INTEGER) {
      observations = size[k];
      rootError = sse[k];
    }
  }

  return weakestLink(tree, nodeError, observations, 1e-10 * rootError);
}

// [[Rcpp::export]]
Rcpp::List prunedRows(const Rcpp::IntegerVector &parentRow, const Rcpp::LogicalVector &internal) {

  const R_xlen_t nRows = parentRow.length();
  if (internal.length() != nRows) {
    Rcpp::stop("parentRow and internal must have one element per row of the node table.");
  }

  Rcpp::LogicalVector kept(nRows);
  Rcpp::IntegerVector leafRow(nRows);

  for (R_xlen_t k = 0; k < nRows; k++) {
    const int p = parentRow[k];
    const bool isInternal = internal[k] == TRUE;

    if (p == NA_INTEGER) {
      // The root
      kept[k] = TRUE;
      leafRow[k] = isInternal ? NA_INTEGER : static_cast<int>(k + 1);
      continue;
    }
    if (p < 1 || p > k) {
      Rcpp::stop("The node table must list every node after its parent.");
    }

    kept[k] = kept[p - 1] == TRUE && internal[p - 1] == TRUE;
    leafRow[k] = (kept[k] == TRUE && !isInternal) ? static_cast<int>(k + 1) : leafRow[p - 1];
  }

  return Rcpp::List::create(
    Rcpp::Named("kept") = kept,
    Rcpp::Named("leafRow") = leafRow
  );
}