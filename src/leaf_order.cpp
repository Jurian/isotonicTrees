// leaf_order.cpp
//
// Computes the partial order on the leaves of a tree that follows from the
// monotonicity constraint. The order is derived from the feature-space bounds
// of the leaves alone, so it serves every tree type.
//
// Leaf a precedes leaf b when a holds points that lie below some points of b.
// precedes() checks this per feature: in every monotone feature the lower
// bound of a must lie strictly below the upper bound of b, and in every other
// feature the two leaves must overlap. leafOrderFrame() compares all pairs of
// distinct leaves, which is quadratic in the number of leaves, with the same
// test on the bounds of the leaves laid side by side, and keeps the
// pairs that do not follow from two other pairs (order_reduction.h). It
// returns them as a data frame with 1-based node numbers, which is the order
// that a tree object carries.
//
// The second half of the file computes the same order from a tree object of
// the R side, so that the object does not have to carry all pairs. LeafRegions
// reads the regions of the current leaves from the node table and applies the
// test of precedes() to them. nodeLeafOrder() returns all pairs, and
// nodeViolations() returns the pairs that violate monotonicity together with
// the number of pairs.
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
#include "leaf_order.h"
#include "order_reduction.h"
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

// The position of every leaf of tree->leaves when the leaves of the tree are
// read from left to right
static std::vector<size_t> leftToRight(const Tree* tree) {
  std::vector<size_t> positionOf(tree->nodes.size(), 0);
  size_t next = 0;
  std::vector<const Node*> pending(1, tree->root);
  while (!pending.empty()) {
    const Node* node = pending.back();
    pending.pop_back();
    if (node->isLeaf) {
      positionOf[node->id] = next++;
      continue;
    }
    pending.push_back(node->child2);
    pending.push_back(node->child1);
  }

  std::vector<size_t> position(tree->leaves.size());
  for (size_t l = 0; l < tree->leaves.size(); l++) {
    position[l] = positionOf[tree->leaves[l]->id];
  }
  return position;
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

Rcpp::List leafOrderFrame(const Tree* tree, const Rcpp::LogicalVector &monotoneCols) {

  const std::vector<Node*> &leaves = tree->leaves;
  const size_t nLeaves = leaves.size();
  const size_t nFeatures = monotoneCols.length();

  // The bounds of every leaf in every feature, side by side, with infinity
  // for a side without a bound. The test of precedes() runs for every pair of
  // leaves, and reads these in place of the nodes. A lower bound lies
  // strictly below an upper bound exactly when startsBelowEnd() holds.
  std::vector<double> lowerBound(nLeaves * nFeatures), upperBound(nLeaves * nFeatures);
  std::vector<bool> monotone(nFeatures), hasLevels(nFeatures, false);
  for (size_t i = 0; i < nFeatures; i++) {
    monotone[i] = monotoneCols[i];
  }
  for (size_t l = 0; l < nLeaves; l++) {
    for (size_t i = 0; i < nFeatures; i++) {
      const FeatureSpace &space = leaves[l]->featureSpaces[i];
      lowerBound[l * nFeatures + i] = space.isInfLeft ? R_NegInf : space.min;
      upperBound[l * nFeatures + i] = space.isInfRight ? R_PosInf : space.max;
      if (!space.levels.empty()) hasLevels[i] = true;
    }
  }
  bool anyMonotone = false;
  for (size_t i = 0; i < nFeatures; i++) {
    if (monotone[i]) anyMonotone = true;
  }

  // In a tree with oblique splits a leaf precedes only leaves to its right
  const bool oblique = hasObliqueSplit(tree);
  const std::vector<size_t> position = oblique ? leftToRight(tree) : std::vector<size_t>();

  const std::vector<std::pair<size_t, size_t>> pairs = reducedOrder(
    nLeaves,
    [&](const size_t a, const size_t b) {
      if (!anyMonotone) return false;
      if (oblique && position[a] >= position[b]) return false;

      const double* lowerA = &lowerBound[a * nFeatures];
      const double* upperA = &upperBound[a * nFeatures];
      const double* lowerB = &lowerBound[b * nFeatures];
      const double* upperB = &upperBound[b * nFeatures];

      for (size_t i = 0; i < nFeatures; i++) {
        if (monotone[i]) {
          if (!(lowerA[i] < upperB[i])) return false;
        } else if (hasLevels[i]) {
          // An unordered factor that the tree splits on: the levels decide
          if (!overlap(leaves[a]->featureSpaces[i], leaves[b]->featureSpaces[i])) return false;
        } else {
          if (!(lowerA[i] < upperB[i] && lowerB[i] < upperA[i])) return false;
        }
      }
      return true;
    }
  );
  const size_t n = pairs.size();

  Rcpp::IntegerVector lower(n), upper(n);
  for (size_t k = 0; k < n; k++) {
    // Node numbers are counted from 1 on the R side
    lower[k] = leaves[pairs[k].first]->id + 1;
    upper[k] = leaves[pairs[k].second]->id + 1;
  }

  Rcpp::List columns;
  columns["lower"] = lower;
  columns["upper"] = upper;

  return asDataFrame(columns, n);
}

namespace {

/**
 * The regions of the current leaves of a tree object, read from its node
 * table: the bounds of every leaf in every feature, and for an unordered
 * factor that the tree splits on, the levels that can occur in the leaf.
 */
class LeafRegions {
public:
  explicit LeafRegions(const Rcpp::List &tree) {

    const Rcpp::List nodes = tree["nodes"];
    const Rcpp::List features = tree["features"];
    const Rcpp::LogicalVector monotoneCols = tree["monotone"];
    const Rcpp::CharacterVector featureNames = features.names();
    this->nFeatures = features.length();

    if (static_cast<size_t>(monotoneCols.length()) != this->nFeatures) {
      Rcpp::stop("The tree must state for every feature whether it is monotone.");
    }
    this->monotone.assign(monotoneCols.begin(), monotoneCols.end());

    const Rcpp::IntegerVector node = nodes["node"];
    const Rcpp::IntegerVector parent = nodes["parent"];
    const Rcpp::IntegerVector left = nodes["left"];
    const Rcpp::IntegerVector right = nodes["right"];
    const Rcpp::LogicalVector leaf = nodes["leaf"];
    const int nNodes = node.length();

    // The leaves, in the order of the node table
    std::vector<int> leafRows;
    for (int k = 0; k < nNodes; k++) {
      if (leaf[k]) {
        leafRows.push_back(k);
        this->leafNode.push_back(node[k]);
      }
    }
    const size_t nLeaves = leafRows.size();

    // The bounds of every leaf in every feature
    this->lower.assign(nLeaves * this->nFeatures, 0.0);
    this->upper.assign(nLeaves * this->nFeatures, 0.0);
    for (size_t i = 0; i < this->nFeatures; i++) {
      const std::string name = Rcpp::as<std::string>(featureNames[i]);
      const std::string lowerName = name + "_min";
      const std::string upperName = name + "_max";
      if (!nodes.containsElementNamed(lowerName.c_str()) || !nodes.containsElementNamed(upperName.c_str())) {
        Rcpp::stop("The node table lacks the bounds of feature " + name + ".");
      }

      const Rcpp::NumericVector lowerColumn = nodes[lowerName];
      const Rcpp::NumericVector upperColumn = nodes[upperName];
      for (size_t l = 0; l < nLeaves; l++) {
        this->lower[l * this->nFeatures + i] = lowerColumn[leafRows[l]];
        this->upper[l * this->nFeatures + i] = upperColumn[leafRows[l]];
      }
    }

    // The levels of every leaf stay empty in a tree without a split on an
    // unordered factor
    this->levels.assign(nLeaves * this->nFeatures, std::vector<bool>());

    // In a tree with oblique splits a leaf precedes only leaves to its right
    if (nodes.containsElementNamed("splitWeights")) {
      this->oblique = true;
      this->readPositions(node, parent, left, right, leaf);
    }
    if (!nodes.containsElementNamed("splitCodes") || !nodes.containsElementNamed("splitVar")) return;

    const Rcpp::List splitCodes = nodes["splitCodes"];
    const Rcpp::CharacterVector splitVar = nodes["splitVar"];

    bool anyFactorSplit = false;
    for (int k = 0; k < nNodes; k++) {
      if (!leaf[k] && !Rf_isNull(splitCodes[k])) anyFactorSplit = true;
    }
    if (!anyFactorSplit) return;

    // The row of every node number, and the root
    int largest = 0;
    for (int k = 0; k < nNodes; k++) {
      if (node[k] < 1) Rcpp::stop("The node table holds an invalid node number.");
      largest = std::max(largest, static_cast<int>(node[k]));
    }
    std::vector<int> rowOf(largest + 1, -1);
    int root = -1;
    for (int k = 0; k < nNodes; k++) {
      rowOf[node[k]] = k;
      if (parent[k] == NA_INTEGER) root = k;
    }
    if (root < 0) Rcpp::stop("The node table has no root.");

    // The levels of every node, passed down from the root. A split on an
    // unordered factor divides the levels of its node between the children.
    std::vector<std::vector<std::vector<bool>>> levelsOf(nNodes);
    levelsOf[root].assign(this->nFeatures, std::vector<bool>());

    std::vector<int> pending(1, root);
    while (!pending.empty()) {
      const int k = pending.back();
      pending.pop_back();
      if (leaf[k]) continue;

      const bool known = left[k] >= 1 && left[k] <= largest && right[k] >= 1 && right[k] <= largest;
      if (!known || rowOf[left[k]] < 0 || rowOf[right[k]] < 0) {
        Rcpp::stop("The node table refers to a child that it does not hold.");
      }
      const int l = rowOf[left[k]];
      const int r = rowOf[right[k]];
      levelsOf[l] = levelsOf[k];
      levelsOf[r] = levelsOf[k];

      if (!Rf_isNull(splitCodes[k])) {
        const std::string splitName = Rcpp::as<std::string>(splitVar[k]);
        size_t i = 0;
        while (i < this->nFeatures && Rcpp::as<std::string>(featureNames[i]) != splitName) i++;
        if (i == this->nFeatures) Rcpp::stop("The tree is split on a feature that it does not describe.");

        const Rcpp::List info = features[i];
        const size_t nLevels = Rf_xlength(info["levels"]);
        const Rcpp::IntegerVector codes(splitCodes[k]);

        std::vector<bool> goesLeft(nLevels, false);
        for (const int code : codes) {
          if (code >= 1 && static_cast<size_t>(code) <= nLevels) goesLeft[code - 1] = true;
        }

        const std::vector<bool> &own = levelsOf[k][i];
        levelsOf[l][i].assign(nLevels, false);
        levelsOf[r][i].assign(nLevels, false);
        for (size_t level = 0; level < nLevels; level++) {
          const bool inNode = own.empty() || own[level];
          levelsOf[l][i][level] = inNode && goesLeft[level];
          levelsOf[r][i][level] = inNode && !goesLeft[level];
        }
      }

      // The levels of this node are not needed any more
      levelsOf[k].clear();
      pending.push_back(l);
      pending.push_back(r);
    }

    for (size_t l = 0; l < nLeaves; l++) {
      if (levelsOf[leafRows[l]].empty()) continue;
      for (size_t i = 0; i < this->nFeatures; i++) {
        this->levels[l * this->nFeatures + i] = levelsOf[leafRows[l]][i];
      }
    }
  }

  size_t size() const {
    return this->leafNode.size();
  }

  // The node number of a leaf
  int nodeOf(size_t l) const {
    return this->leafNode[l];
  }

  // Whether leaf a precedes leaf b, by the test of precedes() for nodes. In a
  // tree with oblique splits, a must also lie to the left of b.
  bool precedes(size_t a, size_t b) const {
    bool anyMonotone = false;
    if (this->oblique && this->position[a] >= this->position[b]) return false;

    for (size_t i = 0; i < this->nFeatures; i++) {
      const size_t atA = a * this->nFeatures + i;
      const size_t atB = b * this->nFeatures + i;

      if (this->monotone[i]) {
        anyMonotone = true;
        if (!(this->lower[atA] < this->upper[atB])) return false;
        continue;
      }

      // Unordered factor: the two leaves must share a level
      const std::vector<bool> &levelsA = this->levels[atA];
      const std::vector<bool> &levelsB = this->levels[atB];
      if (!levelsA.empty() && !levelsB.empty()) {
        bool shared = false;
        for (size_t level = 0; level < levelsA.size() && !shared; level++) {
          shared = levelsA[level] && levelsB[level];
        }
        if (!shared) return false;
        continue;
      }

      // Ordered column: the two intervals must intersect
      if (!(this->lower[atA] < this->upper[atB]) || !(this->lower[atB] < this->upper[atA])) return false;
    }

    return anyMonotone;
  }

private:
  size_t nFeatures;
  std::vector<bool> monotone;
  std::vector<int> leafNode;
  std::vector<double> lower, upper;
  std::vector<std::vector<bool>> levels;
  bool oblique = false;
  std::vector<size_t> position;

  // Fills `position`: the place of every leaf when the leaves of the node
  // table are read from left to right
  void readPositions(
      const Rcpp::IntegerVector &node,
      const Rcpp::IntegerVector &parent,
      const Rcpp::IntegerVector &left,
      const Rcpp::IntegerVector &right,
      const Rcpp::LogicalVector &leaf) {

    const int nNodes = node.length();
    int largest = 0;
    for (int k = 0; k < nNodes; k++) {
      if (node[k] < 1) Rcpp::stop("The node table holds an invalid node number.");
      largest = std::max(largest, static_cast<int>(node[k]));
    }
    std::vector<int> rowOf(largest + 1, -1);
    int root = -1;
    for (int k = 0; k < nNodes; k++) {
      rowOf[node[k]] = k;
      if (parent[k] == NA_INTEGER) root = k;
    }
    if (root < 0) Rcpp::stop("The node table has no root.");

    std::vector<size_t> positionOfRow(nNodes, 0);
    size_t next = 0;
    std::vector<int> pending(1, root);
    while (!pending.empty()) {
      const int k = pending.back();
      pending.pop_back();
      if (leaf[k]) {
        positionOfRow[k] = next++;
        continue;
      }
      const bool known = left[k] >= 1 && left[k] <= largest && right[k] >= 1 && right[k] <= largest;
      if (!known || rowOf[left[k]] < 0 || rowOf[right[k]] < 0) {
        Rcpp::stop("The node table refers to a child that it does not hold.");
      }
      pending.push_back(rowOf[right[k]]);
      pending.push_back(rowOf[left[k]]);
    }

    this->position.clear();
    for (int k = 0; k < nNodes; k++) {
      if (leaf[k]) this->position.push_back(positionOfRow[k]);
    }
  }
};

} // namespace

// [[Rcpp::export]]
Rcpp::List nodeLeafOrder(const Rcpp::List &tree) {

  const LeafRegions regions(tree);
  const size_t nLeaves = regions.size();

  std::vector<int> lower, upper;
  for (size_t a = 0; a < nLeaves; a++) {
    Rcpp::checkUserInterrupt();

    for (size_t b = 0; b < nLeaves; b++) {
      if (a != b && regions.precedes(a, b)) {
        lower.push_back(regions.nodeOf(a));
        upper.push_back(regions.nodeOf(b));
      }
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("lower") = Rcpp::IntegerVector(lower.begin(), lower.end()),
    Rcpp::Named("upper") = Rcpp::IntegerVector(upper.begin(), upper.end())
  );
}

// [[Rcpp::export]]
Rcpp::List nodeViolations(const Rcpp::List &tree, const Rcpp::NumericVector &rank) {

  const LeafRegions regions(tree);
  const size_t nLeaves = regions.size();

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  if (rank.length() != leaf.length()) {
    Rcpp::stop("rank must hold one number per row of the node table.");
  }

  // The rank of every leaf, in the order of the node table
  std::vector<double> leafRank;
  for (R_xlen_t k = 0; k < leaf.length(); k++) {
    if (leaf[k]) leafRank.push_back(rank[k]);
  }

  std::vector<int> lower, upper;
  double pairs = 0.0;
  for (size_t a = 0; a < nLeaves; a++) {
    Rcpp::checkUserInterrupt();

    for (size_t b = 0; b < nLeaves; b++) {
      if (a == b || !regions.precedes(a, b)) continue;

      pairs += 1.0;
      if (leafRank[a] > leafRank[b]) {
        lower.push_back(regions.nodeOf(a));
        upper.push_back(regions.nodeOf(b));
      }
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("lower") = Rcpp::IntegerVector(lower.begin(), lower.end()),
    Rcpp::Named("upper") = Rcpp::IntegerVector(upper.begin(), upper.end()),
    Rcpp::Named("pairs") = pairs
  );
}
