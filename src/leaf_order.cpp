// leaf_order.cpp
//
// Computes the partial order on the leaves of a tree that follows from the
// monotonicity constraint. The order is derived from the node table alone, so
// it serves every tree type, before and after pruning.
//
// Leaf a precedes leaf b when a holds points that lie below some points of b.
// LeafRegions reads the regions of the current leaves from the node table, and
// its function precedes() checks this per feature: in every monotone feature
// the lower bound of a must lie strictly below the upper bound of b, and in
// every other feature the two leaves must overlap. Two leaves overlap in an
// unordered factor that the tree splits on when they share a level.
//
// leafOrderFrame() compares all pairs of leaves, which is quadratic in the
// number of leaves, and keeps the pairs that do not follow from two other
// pairs (order_reduction.h). The grower stores these in the tree object.
// nodeLeafOrder() returns all pairs, so that the object does not have to carry
// them, and nodeViolations() returns the pairs that violate monotonicity
// together with the number of pairs.
//
// A tree with oblique splits gets an order that can hold more pairs than the
// true one. The leaves below an oblique split are no boxes, and the bounds
// they keep are those of the node that was split. Two checks are made: the
// test on those bounds, and the rule that a leaf on the high side of an
// oblique split never precedes a leaf on its low side, which holds because the
// weights of the split are never negative. Together with the test on the
// bounds this rule says that a leaf precedes only leaves to its right in the
// tree, so the order has no cycles. A pair that passes both checks counts as
// ordered, also when the weighted sums above the two leaves rule it out. The
// surplus pairs only add constraints, so a tree that is monotone under this
// order is monotone.

#include <algorithm>
#include <string>
#include <vector>
#include "leaf_order.h"
#include "node_table.h"
#include "order_reduction.h"
#include "utils.h"

namespace {

/**
 * The regions of the current leaves of a tree, read from its node table: the
 * bounds of every leaf in every feature, and for an unordered factor that the
 * tree splits on, the levels that can occur in the leaf. The leaves are
 * numbered from 0 in the order of the node table.
 */
class LeafRegions {
public:
  LeafRegions(const Rcpp::List &nodes, const Rcpp::List &features, const Rcpp::LogicalVector &monotoneCols)
    : nFeatures(features.length()), monotone(monotoneCols.begin(), monotoneCols.end()), hasLevels(features.length(), false),
      leafRows(readLeaves(nodes)), oblique(nodes.containsElementNamed("splitWeights")) {

    if (this->monotone.size() != this->nFeatures) {
      Rcpp::stop("The tree must state for every feature whether it is monotone.");
    }
    this->anyMonotone = std::find(this->monotone.begin(), this->monotone.end(), true) != this->monotone.end();

    const Rcpp::IntegerVector node = nodes["node"];
    for (const int k : this->leafRows) {
      this->leafNode.push_back(node[k]);
    }

    this->readBounds(nodes, features);
    this->readLevels(nodes, features);
  }

  size_t size() const {
    return this->leafRows.size();
  }

  // The row of the node table that holds a leaf
  int rowOf(size_t l) const {
    return this->leafRows[l];
  }

  // The node number of a leaf
  int nodeOf(size_t l) const {
    return this->leafNode[l];
  }

  // Whether leaf a precedes leaf b
  bool precedes(size_t a, size_t b) const {

    if (!this->anyMonotone) return false;

    // In a tree with oblique splits a leaf precedes only leaves to its right.
    // Nodes are numbered in the order of their creation, the left subtree
    // before the right one, so these are the leaves with a higher number.
    if (this->oblique && this->leafNode[a] >= this->leafNode[b]) return false;

    const double* lowerA = &this->lower[a * this->nFeatures];
    const double* upperA = &this->upper[a * this->nFeatures];
    const double* lowerB = &this->lower[b * this->nFeatures];
    const double* upperB = &this->upper[b * this->nFeatures];

    for (size_t i = 0; i < this->nFeatures; i++) {
      if (!(lowerA[i] < upperB[i])) return false;
      if (this->monotone[i]) continue;

      if (!(lowerB[i] < upperA[i])) return false;
      if (this->hasLevels[i] && !this->shareLevel(a * this->nFeatures + i, b * this->nFeatures + i)) return false;
    }
    return true;
  }

private:
  size_t nFeatures;                         // The number of features
  std::vector<bool> monotone;               // Per feature whether it is monotone
  bool anyMonotone;                         // Whether one of them is
  std::vector<bool> hasLevels;              // Per feature whether it is an unordered factor that the tree splits on
  std::vector<int> leafRows;                // The row of every leaf in the node table
  std::vector<int> leafNode;                // The node number of every leaf
  bool oblique;                             // Whether the tree has oblique splits
  std::vector<double> lower, upper;         // The bounds, leaf after leaf
  std::vector<std::vector<bool>> levels;    // The levels that can occur, laid out as the bounds. Empty when all can.

  // Whether two leaves share a level of an unordered factor
  bool shareLevel(size_t atA, size_t atB) const {
    const std::vector<bool> &levelsA = this->levels[atA];
    const std::vector<bool> &levelsB = this->levels[atB];
    if (levelsA.empty() || levelsB.empty()) return true;

    for (size_t level = 0; level < levelsA.size(); level++) {
      if (levelsA[level] && levelsB[level]) return true;
    }
    return false;
  }

  void readBounds(const Rcpp::List &nodes, const Rcpp::List &features) {

    const Rcpp::CharacterVector featureNames = features.names();
    this->lower.assign(this->size() * this->nFeatures, 0.0);
    this->upper.assign(this->size() * this->nFeatures, 0.0);

    for (size_t i = 0; i < this->nFeatures; i++) {
      const std::string name = Rcpp::as<std::string>(featureNames[i]);
      const std::string lowerName = name + "_min";
      const std::string upperName = name + "_max";
      if (!nodes.containsElementNamed(lowerName.c_str()) || !nodes.containsElementNamed(upperName.c_str())) {
        Rcpp::stop("The node table lacks the bounds of feature " + name + ".");
      }

      const Rcpp::NumericVector lowerColumn = nodes[lowerName];
      const Rcpp::NumericVector upperColumn = nodes[upperName];
      for (size_t l = 0; l < this->size(); l++) {
        this->lower[l * this->nFeatures + i] = lowerColumn[this->leafRows[l]];
        this->upper[l * this->nFeatures + i] = upperColumn[this->leafRows[l]];
      }
    }
  }

  // Reads the levels of every leaf. Nothing is stored for a tree without a
  // split on an unordered factor.
  void readLevels(const Rcpp::List &nodes, const Rcpp::List &features) {

    if (!nodes.containsElementNamed("splitCodes") || !nodes.containsElementNamed("splitVar")) return;

    const Rcpp::CharacterVector featureNames = features.names();
    const Rcpp::LogicalVector leaf = nodes["leaf"];
    const Rcpp::List splitCodes = nodes["splitCodes"];
    const Rcpp::CharacterVector splitVar = nodes["splitVar"];
    const int nNodes = leaf.length();

    bool anyFactorSplit = false;
    for (int k = 0; k < nNodes; k++) {
      if (!leaf[k] && !Rf_isNull(splitCodes[k])) anyFactorSplit = true;
    }
    if (!anyFactorSplit) return;

    const ChildRows children = readChildren(nodes, NodeRows(nodes));

    // The levels of every node, passed down from the root. A split on an
    // unordered factor divides the levels of its node between the children.
    std::vector<std::vector<std::vector<bool>>> levelsOf(nNodes);
    std::vector<int> pending(1, readRoot(nodes));
    levelsOf[pending[0]].resize(this->nFeatures);

    while (!pending.empty()) {
      const int k = pending.back();
      pending.pop_back();
      if (leaf[k]) continue;

      const int l = children.left[k];
      const int r = children.right[k];
      levelsOf[l] = levelsOf[k];
      levelsOf[r] = levelsOf[k];

      if (!Rf_isNull(splitCodes[k])) {
        const std::string splitName = Rcpp::as<std::string>(splitVar[k]);
        size_t i = 0;
        while (i < this->nFeatures && Rcpp::as<std::string>(featureNames[i]) != splitName) i++;
        if (i == this->nFeatures) Rcpp::stop("The tree is split on a feature that it does not describe.");
        this->hasLevels[i] = true;

        const Rcpp::List info = features[i];
        const size_t nLevels = Rf_xlength(info["levels"]);
        std::vector<bool> own = levelsOf[k][i];
        if (own.empty()) own.assign(nLevels, true);

        std::vector<bool> inLeft(nLevels, false);
        const Rcpp::IntegerVector codes(splitCodes[k]);
        for (const int code : codes) {
          if (code >= 1 && static_cast<size_t>(code) <= nLevels && own[code - 1]) inLeft[code - 1] = true;
        }
        for (size_t level = 0; level < nLevels; level++) {
          if (inLeft[level]) own[level] = false;
        }
        levelsOf[l][i] = inLeft;
        levelsOf[r][i] = own;
      }

      // The levels of this node are not needed any more
      levelsOf[k].clear();
      pending.push_back(l);
      pending.push_back(r);
    }

    this->levels.resize(this->size() * this->nFeatures);
    for (size_t l = 0; l < this->size(); l++) {
      const std::vector<std::vector<bool>> &own = levelsOf[this->leafRows[l]];
      std::copy(own.begin(), own.end(), this->levels.begin() + l * this->nFeatures);
    }
  }
};

} // namespace

Rcpp::List leafOrderFrame(const Rcpp::List &nodes, const Rcpp::List &features, const Rcpp::LogicalVector &monotoneCols) {

  const LeafRegions regions(nodes, features, monotoneCols);
  const std::vector<std::pair<size_t, size_t>> pairs =
    reducedOrder(regions.size(), [&](const size_t a, const size_t b) { return regions.precedes(a, b); });

  Rcpp::IntegerVector lower(pairs.size()), upper(pairs.size());
  for (size_t p = 0; p < pairs.size(); p++) {
    lower[p] = regions.nodeOf(pairs[p].first);
    upper[p] = regions.nodeOf(pairs[p].second);
  }

  Rcpp::List columns;
  columns["lower"] = lower;
  columns["upper"] = upper;
  return asDataFrame(columns, pairs.size());
}

// [[Rcpp::export]]
Rcpp::List nodeLeafOrder(const Rcpp::List &tree) {

  const LeafRegions regions(tree["nodes"], tree["features"], tree["monotone"]);

  std::vector<int> lower, upper;
  for (size_t a = 0; a < regions.size(); a++) {
    Rcpp::checkUserInterrupt();

    for (size_t b = 0; b < regions.size(); b++) {
      if (a != b && regions.precedes(a, b)) {
        lower.push_back(regions.nodeOf(a));
        upper.push_back(regions.nodeOf(b));
      }
    }
  }

  return Rcpp::List::create(Rcpp::Named("lower") = lower, Rcpp::Named("upper") = upper);
}

// [[Rcpp::export]]
Rcpp::List nodeViolations(const Rcpp::List &tree, const Rcpp::NumericVector &rank) {

  const Rcpp::List nodes = tree["nodes"];
  const LeafRegions regions(nodes, tree["features"], tree["monotone"]);
  if (rank.length() != Rf_xlength(nodes["leaf"])) {
    Rcpp::stop("rank must hold one number per row of the node table.");
  }

  std::vector<int> lower, upper;
  double pairs = 0.0;
  for (size_t a = 0; a < regions.size(); a++) {
    Rcpp::checkUserInterrupt();

    for (size_t b = 0; b < regions.size(); b++) {
      if (a == b || !regions.precedes(a, b)) continue;

      pairs += 1.0;
      if (rank[regions.rowOf(a)] > rank[regions.rowOf(b)]) {
        lower.push_back(regions.nodeOf(a));
        upper.push_back(regions.nodeOf(b));
      }
    }
  }

  return Rcpp::List::create(Rcpp::Named("lower") = lower, Rcpp::Named("upper") = upper, Rcpp::Named("pairs") = pairs);
}