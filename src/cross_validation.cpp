// cross_validation.cpp
//
// One fold of the cross-validation of selectTree(), for all steps of the
// pruning sequence in one call.
//
// The tree of the fold is read once into an IctState of ict.h, together with
// the parent of every row and the order on its leaves. Every step then works
// on a copy of that state. A pass from the top of the node table cuts the
// tree back, as prunedRows() of pruning.h does for pruneTree() in R: a node
// is kept when its parent is kept and still internal, and every node falls in
// the leaf of the pruned tree at or above it. The pairs of the order are
// renamed to those leaves. The rounds of ICT run on this state, with the
// labels or values of the grown tree, in which the rows of the pruned nodes
// stay in place and are skipped. The rows keep their sequence, so the leaves
// and the pairs reach the solver in the same sequence as from the node table
// of a pruned tree object, and the result is the same.
//
// After the rounds a second pass from the top gives every row the leaf of
// the final tree that it is or falls in, which holds the prediction for the
// left-out rows of that leaf of the grown tree.

#include <cmath>
#include <string>
#include <utility>
#include <vector>
#include "cross_validation.h"
#include "ict.h"
#include "relabel.h"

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

  const Rcpp::List nodes = tree["nodes"];
  const bool regression = tree.containsElementNamed("type") &&
    Rcpp::as<std::string>(tree["type"]) == "regression";

  // The grown tree, with its pairs set apart so that a step copies only the
  // structure
  IctState grown = readState(tree);
  const int nNodes = grown.nNodes;
  const std::vector<std::pair<int, int>> grownPairs(grown.pairs.begin(), grown.pairs.end());
  grown.pairs.clear();

  if (pruneAlpha.length() != nNodes) {
    Rcpp::stop("pruneAlpha must have one element per row of the node table.");
  }
  if (response.length() != leafRow.length()) {
    Rcpp::stop("response and leafRow must have one element per left-out row.");
  }

  // The parent of every row. Rows come after their parent.
  std::vector<int> parentRow(nNodes, -1);
  for (int k = 0; k < nNodes; k++) {
    if (grown.isLeaf[k]) continue;
    parentRow[grown.leftRow[k]] = k;
    parentRow[grown.rightRow[k]] = k;
  }
  for (int k = 0; k < nNodes; k++) {
    if (parentRow[k] >= k) Rcpp::stop("The node table must list every node after its parent.");
  }

  const R_xlen_t nRows = leafRow.length();
  for (R_xlen_t i = 0; i < nRows; i++) {
    if (leafRow[i] == NA_INTEGER || leafRow[i] < 1 || leafRow[i] > nNodes) {
      Rcpp::stop("leafRow must hold rows of the node table.");
    }
  }

  // The labels or values of the grown tree
  std::vector<int> grownLabel;
  std::vector<Rcpp::NumericVector> counts;
  std::vector<double> grownValue;
  Rcpp::NumericVector mean, size;
  if (regression) {
    const Rcpp::NumericVector value = nodes["value"];
    grownValue.assign(value.begin(), value.end());
    mean = nodes.containsElementNamed("grownValue") ? Rcpp::as<Rcpp::NumericVector>(nodes["grownValue"]) : value;
    size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  } else {
    const Rcpp::CharacterVector classes = tree["classes"];
    const Rcpp::IntegerVector label = nodes["label"];
    grownLabel.assign(label.begin(), label.end());
    counts = readClassCounts(nodes, classes);
  }

  const R_xlen_t nSteps = at.length();
  Rcpp::NumericMatrix errors(nRows, nSteps);

  std::vector<bool> internal(nNodes);
  std::vector<int> leafOf(nNodes);

  for (R_xlen_t s = 0; s < nSteps; s++) {
    Rcpp::checkUserInterrupt();

    // The step of the sequence of the fold: the last one whose complexity is
    // at most the given one, with a small relative margin, so that a value
    // from the table selects its own step after rounding
    const double limit = at[s] * (1 + 1e-12);
    R_xlen_t step = -1;
    for (R_xlen_t j = 0; j < stepAlpha.length(); j++) {
      if (stepAlpha[j] <= limit) step = j;
    }
    if (step < 0) Rcpp::stop("A complexity lies below the first step of the pruning sequence.");
    const double chosen = stepAlpha[step];

    // Cut the tree back: one pass from the top decides for every node whether
    // it is still part of the tree and which leaf it falls in
    IctState state = grown;
    for (int k = 0; k < nNodes; k++) {
      const int p = parentRow[k];
      internal[k] = !grown.isLeaf[k] && !ISNAN(pruneAlpha[k]) && !(pruneAlpha[k] <= chosen);
      const bool kept = p < 0 || (state.kept[p] && internal[p]);
      state.kept[k] = kept;
      state.isLeaf[k] = kept && !internal[k];
      leafOf[k] = state.isLeaf[k] ? k : (p < 0 ? -1 : leafOf[p]);
    }

    // The order on the remaining leaves: every leaf is replaced by its leaf
    // in the pruned tree, since the region of that leaf covers it
    for (const std::pair<int, int> &pair : grownPairs) {
      const int a = leafOf[pair.first];
      const int b = leafOf[pair.second];
      if (a != b) state.pairs.emplace(a, b);
    }

    std::vector<int> labelOf;
    std::vector<double> valueOf;
    if (regression) {
      valueOf = ictValues(state, grownValue, mean, size, solver);
    } else {
      labelOf = ictLabels(state, grownLabel, counts, solver, direct);
    }

    // The leaf of the final tree that every row is or falls in. ICT merged
    // further leaves into their parents, which the state records.
    for (int k = 0; k < nNodes; k++) {
      const int p = parentRow[k];
      if (state.kept[k]) {
        leafOf[k] = state.isLeaf[k] ? k : -1;
      } else {
        leafOf[k] = p < 0 ? -1 : leafOf[p];
      }
    }

    for (R_xlen_t i = 0; i < nRows; i++) {
      const int leaf = leafOf[leafRow[i] - 1];
      if (leaf < 0) Rcpp::stop("leafRow must hold rows of leaves of the grown tree.");
      if (regression) {
        const double difference = valueOf[leaf] - response[i];
        errors(i, s) = difference * difference;
      } else {
        errors(i, s) = std::fabs(labelOf[leaf] - response[i]);
      }
    }
  }

  return errors;
}
