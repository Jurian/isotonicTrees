// node_table.cpp
//
// Reads the structure of a tree from the tree object of the R side, as
// node_table.h describes. Every function that works on a finished tree starts
// here: prediction, relabelling, ICT, pruning and the order on the leaves.

#include <algorithm>
#include "node_table.h"

NodeRows::NodeRows(const Rcpp::List &nodes) {

  const Rcpp::IntegerVector node = nodes["node"];
  const int nNodes = node.length();

  // A missing number is the smallest integer, so it is refused as well
  int largest = 0;
  for (int k = 0; k < nNodes; k++) {
    if (node[k] < 1) Rcpp::stop("The node table holds an invalid node number.");
    largest = std::max(largest, static_cast<int>(node[k]));
  }

  this->rows.assign(static_cast<size_t>(largest) + 1, -1);
  for (int k = 0; k < nNodes; k++) {
    this->rows[node[k]] = k;
  }
}

int NodeRows::rowOf(const int number) const {
  if (number < 1 || static_cast<size_t>(number) >= this->rows.size()) return -1;
  return this->rows[number];
}

ChildRows readChildren(const Rcpp::List &nodes, const NodeRows &nodeRows) {

  const Rcpp::IntegerVector left = nodes["left"];
  const Rcpp::IntegerVector right = nodes["right"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const int nNodes = leaf.length();

  ChildRows children;
  children.left.assign(nNodes, -1);
  children.right.assign(nNodes, -1);

  for (int k = 0; k < nNodes; k++) {
    if (leaf[k]) continue;
    children.left[k] = nodeRows.rowOf(left[k]);
    children.right[k] = nodeRows.rowOf(right[k]);
    if (children.left[k] < 0 || children.right[k] < 0) {
      Rcpp::stop("The node table refers to a child that it does not hold.");
    }
  }

  return children;
}

int readRoot(const Rcpp::List &nodes) {

  const Rcpp::IntegerVector parent = nodes["parent"];
  int root = -1;
  for (int k = 0; k < parent.length(); k++) {
    if (parent[k] == NA_INTEGER) root = k;
  }
  if (root < 0) Rcpp::stop("The node table has no root.");
  return root;
}

Rcpp::NumericVector readGrownValues(const Rcpp::List &nodes) {
  return nodes[nodes.containsElementNamed("grownValue") ? "grownValue" : "value"];
}

std::vector<int> readLeaves(const Rcpp::List &nodes) {

  const Rcpp::LogicalVector leaf = nodes["leaf"];
  std::vector<int> leafRows;
  for (int k = 0; k < leaf.length(); k++) {
    if (leaf[k]) leafRows.push_back(k);
  }
  return leafRows;
}

RowPairs readOrder(const Rcpp::List &tree, const NodeRows &nodeRows) {

  const Rcpp::List order = tree["leafOrder"];
  const Rcpp::IntegerVector lower = order["lower"];
  const Rcpp::IntegerVector upper = order["upper"];

  RowPairs pairs;
  pairs.reserve(lower.length());
  for (R_xlen_t p = 0; p < lower.length(); p++) {
    const int a = nodeRows.rowOf(lower[p]);
    const int b = nodeRows.rowOf(upper[p]);
    if (a < 0 || b < 0) {
      Rcpp::stop("The leaf order refers to a node that the node table does not hold.");
    }
    pairs.emplace_back(a, b);
  }
  return pairs;
}

PositionPairs readLeafPairs(const Rcpp::List &tree, const std::vector<int> &leafRows) {
  const Rcpp::List nodes = tree["nodes"];
  const int nNodes = Rf_length(nodes["leaf"]);
  return LeafPositions(leafRows, nNodes).pairsOf(readOrder(tree, NodeRows(nodes)));
}

void sortPairs(RowPairs &pairs) {
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
}

LeafPositions::LeafPositions(const std::vector<int> &leafRows, const int nNodes) : positionOf(nNodes, -1) {
  for (size_t l = 0; l < leafRows.size(); l++) {
    this->positionOf[leafRows[l]] = static_cast<int>(l);
  }
}

PositionPairs LeafPositions::pairsOf(const RowPairs &order) const {

  PositionPairs pairs;
  pairs.reserve(order.size());
  for (const std::pair<int, int> &pair : order) {
    const int a = this->positionOf[pair.first];
    const int b = this->positionOf[pair.second];
    if (a < 0 || b < 0) {
      Rcpp::stop("The leaf order refers to a node that is not a leaf of the tree.");
    }
    pairs.emplace_back(a, b);
  }
  return pairs;
}
