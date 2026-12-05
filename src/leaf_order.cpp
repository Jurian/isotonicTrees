// leaf_order.cpp
//
// Computes the partial order on the leaves of a tree that follows from the
// monotonicity constraint. The order is derived from the feature-space bounds
// of the leaves alone, so it serves every tree type.
//
// Leaf a precedes leaf b when a holds points that lie below some points of b.
// precedes() checks this per feature: in every monotone feature the lower
// bound of a must lie strictly below the upper bound of b, and in every other
// feature the two leaves must overlap. leafOrder() compares all pairs of
// distinct leaves, which is quadratic in the number of leaves, and returns the
// pairs that are ordered. leafOrderFrame() turns those pairs into a data frame
// with 1-based node numbers for the R side.

#include "leaf_order.h"
#include "utils.h"

// True when the lower bound of a lies strictly below the upper bound of b
static bool startsBelowEnd(const FeatureSpace &a, const FeatureSpace &b) {
  return a.isInfLeft || b.isInfRight || a.min < b.max;
}

// True when the two feature spaces have values in common
static bool overlap(const FeatureSpace &a, const FeatureSpace &b) {

  // Unordered factor: the two nodes must share a level
  if (!a.levels.empty() && !b.levels.empty()) {
    for (size_t level = 0; level < a.levels.size(); level++) {
      if (a.levels[level] && b.levels[level]) return true;
    }
    return false;
  }

  // Ordered column: the two intervals must intersect
  return startsBelowEnd(a, b) && startsBelowEnd(b, a);
}

bool precedes(const Node* a, const Node* b, const Rcpp::LogicalVector &monotoneCols) {

  bool anyMonotone = false;

  for (size_t i = 0; i < a->featureSpaces.size(); i++) {
    const FeatureSpace &spaceA = a->featureSpaces[i];
    const FeatureSpace &spaceB = b->featureSpaces[i];

    if (monotoneCols[i]) {
      anyMonotone = true;
      if (!startsBelowEnd(spaceA, spaceB)) return false;
    } else {
      if (!overlap(spaceA, spaceB)) return false;
    }
  }

  return anyMonotone;
}

std::vector<std::pair<const Node*, const Node*>> leafOrder(const Tree* tree, const Rcpp::LogicalVector &monotoneCols) {

  std::vector<std::pair<const Node*, const Node*>> pairs;

  for (const Node* a : tree->leaves) {
    // The comparison of all pairs is quadratic in the number of leaves
    Rcpp::checkUserInterrupt();

    for (const Node* b : tree->leaves) {
      if (a != b && precedes(a, b, monotoneCols)) {
        pairs.emplace_back(a, b);
      }
    }
  }

  return pairs;
}

Rcpp::List leafOrderFrame(const Tree* tree, const Rcpp::LogicalVector &monotoneCols) {

  const std::vector<std::pair<const Node*, const Node*>> pairs = leafOrder(tree, monotoneCols);
  const size_t n = pairs.size();

  Rcpp::IntegerVector lower(n), upper(n);
  for (size_t k = 0; k < n; k++) {
    // Node numbers are counted from 1 on the R side
    lower[k] = pairs[k].first->id + 1;
    upper[k] = pairs[k].second->id + 1;
  }

  Rcpp::List columns;
  columns["lower"] = lower;
  columns["upper"] = upper;

  return asDataFrame(columns, n);
}
