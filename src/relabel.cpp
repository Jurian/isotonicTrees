// relabel.cpp
//
// Relabels the leaves of a finished tree so that it becomes monotone.
//
// relabelLeaves() reads the class counts of the leaves and the order on the
// leaves from the tree object of the R side. The order holds pairs (a, b) in
// which leaf a precedes leaf b. A monotone tree needs the cumulative class
// shares to decrease along the order, so the solver, which fits increasing
// values, receives every pair reversed. The solver runs once per class
// threshold. A leaf is allocated to the first threshold at which its adjusted
// share reaches one half.
//
// The function is called from relabel() in R, which keeps the labels from
// growing next to the new ones.

#include <string>
#include <utility>
#include <vector>
#include "relabel.h"
#include "isotonic_regression.h"

// [[Rcpp::export]]
Rcpp::IntegerVector relabelLeaves(const Rcpp::List &tree) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::List order = tree["leafOrder"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const size_t nClasses = classes.length();

  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const Rcpp::IntegerVector label = nodes["label"];
  const int nNodes = node.length();

  // The class counts of every node, one column per class
  std::vector<Rcpp::NumericVector> counts;
  for (size_t c = 0; c < nClasses; c++) {
    const std::string column = "n_" + Rcpp::as<std::string>(classes[c]);
    if (!nodes.containsElementNamed(column.c_str())) {
      Rcpp::stop("The node table lacks the class count column " + column + ".");
    }
    counts.push_back(Rcpp::as<Rcpp::NumericVector>(nodes[column]));
  }

  // The leaves, numbered from 0 in the order of the node table, and the
  // position of every node number among them
  std::vector<int> leafRows;
  int largest = 0;
  for (int k = 0; k < nNodes; k++) {
    if (node[k] < 1) Rcpp::stop("The node table holds an invalid node number.");
    largest = std::max(largest, static_cast<int>(node[k]));
    if (leaf[k]) leafRows.push_back(k);
  }

  const size_t nLeaves = leafRows.size();
  std::vector<int> positionOf(largest + 1, -1);
  for (size_t l = 0; l < nLeaves; l++) {
    positionOf[node[leafRows[l]]] = static_cast<int>(l);
  }

  // The size of every leaf, which is the weight of its cumulative shares
  std::vector<double> weights(nLeaves, 0.0);
  for (size_t l = 0; l < nLeaves; l++) {
    for (size_t c = 0; c < nClasses; c++) {
      weights[l] += counts[c][leafRows[l]];
    }
    if (!(weights[l] > 0)) {
      Rcpp::stop("Every leaf must hold at least one observation.");
    }
  }

  // The constraints of the solver: the share of the later leaf is at most
  // that of the earlier leaf, so every pair of the order is reversed
  const Rcpp::IntegerVector lower = order["lower"];
  const Rcpp::IntegerVector upper = order["upper"];
  std::vector<std::pair<size_t, size_t>> pairs;
  pairs.reserve(lower.length());

  for (int p = 0; p < lower.length(); p++) {
    const bool known = lower[p] >= 1 && lower[p] <= largest && upper[p] >= 1 && upper[p] <= largest;
    if (!known || positionOf[lower[p]] < 0 || positionOf[upper[p]] < 0) {
      Rcpp::stop("The leaf order refers to a node that is not a leaf of the tree.");
    }
    pairs.emplace_back(positionOf[upper[p]], positionOf[lower[p]]);
  }

  // A pooled share is a ratio of whole numbers with a denominator of at most
  // the number of observations, so it lies at least 1 / (2n) away from one
  // half unless it equals one half. The tolerance absorbs the rounding of the
  // solver without moving any share that truly lies below one half.
  const double tolerance = 1e-9;

  std::vector<double> cumulative(nLeaves, 0.0);
  std::vector<double> shares(nLeaves, 0.0);
  std::vector<int> newLabel(nLeaves, static_cast<int>(nClasses));
  std::vector<bool> allocated(nLeaves, false);

  // The last threshold is not needed: its cumulative share is 1 in every leaf
  for (size_t c = 0; c + 1 < nClasses; c++) {
    Rcpp::checkUserInterrupt();

    for (size_t l = 0; l < nLeaves; l++) {
      cumulative[l] += counts[c][leafRows[l]];
      shares[l] = cumulative[l] / weights[l];
    }

    const std::vector<double> fitted = solveIsotonicRegression(shares, weights, pairs);

    for (size_t l = 0; l < nLeaves; l++) {
      if (!allocated[l] && fitted[l] >= 0.5 - tolerance) {
        newLabel[l] = static_cast<int>(c + 1);
        allocated[l] = true;
      }
    }
  }

  // Internal nodes keep their label
  Rcpp::IntegerVector result(nNodes);
  for (int k = 0; k < nNodes; k++) {
    result[k] = label[k];
  }
  for (size_t l = 0; l < nLeaves; l++) {
    result[leafRows[l]] = newLabel[l];
  }

  return result;
}
