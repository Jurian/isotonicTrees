// node_table.h
//
// Reads the structure of a tree from the tree object of the R side. Its node
// table refers to nodes by their number, and a pruned tree keeps the numbers
// of the grown tree, so a number is in general not a row. The functions here
// turn the numbers into rows of the node table, counted from 0, and check
// them, since a tree object can be changed by hand.
//
// NodeRows finds the row of a node number. readChildren(), readRoot(),
// readLeaves() and readOrder() give the children, the root, the leaves and the
// order on the leaves as rows. LeafPositions translates pairs of rows into
// pairs of positions among a set of leaves, which is what the solvers expect,
// readLeafPairs() reads the order in that form, and placeInRows() puts what a
// solver found for the leaves back in their rows. The implementation is in
// node_table.cpp.

#ifndef NODE_TABLE_H
#define NODE_TABLE_H

#include <cstddef>
#include <utility>
#include <vector>
#include <Rcpp.h>
#include "order_pairs.h"

/**
 * @brief Finds the row of the node table that holds a node number.
 */
class NodeRows {
public:
  /**
   * @brief Reads the node numbers. Stops when one of them is below 1.
   *
   * @param nodes The node table of a tree object, with the column `node`.
   */
  explicit NodeRows(const Rcpp::List &nodes);

  /**
   * @brief The row of a node number.
   *
   * @param number The node number, which may be missing or unknown.
   * @return The row, counted from 0, or -1 when the node table does not hold the number.
   */
  int rowOf(const int number) const;

private:
  /**
   * @brief The row of every node number, and -1 for a number that is not used.
   */
  std::vector<int> rows;
};

/**
 * @brief The children of every node, as rows of the node table.
 */
struct ChildRows {

  /**
   * @brief The row of the first child of every node, or -1 for a leaf.
   */
  std::vector<int> left;

  /**
   * @brief The row of the second child of every node, or -1 for a leaf.
   */
  std::vector<int> right;
};

/**
 * @brief Read the children of every node. Stops when an internal node has a child that the node table does not hold.
 *
 * @param nodes The node table, with the columns `left`, `right` and `leaf`.
 * @param nodeRows The rows of the node numbers of the same node table.
 * @return The rows of the children, in the order of the node table.
 */
ChildRows readChildren(const Rcpp::List &nodes, const NodeRows &nodeRows);

/**
 * @brief Find the root, the node without a parent. Stops when there is none.
 *
 * @param nodes The node table, with the column `parent`.
 * @return The row of the root.
 */
int readRoot(const Rcpp::List &nodes);

/**
 * @brief Read the mean of the observations of every node of a regression tree.
 *
 * A relabelled tree keeps the means in the column `grownValue`, next to its
 * new values. In any other tree they are the column `value`.
 *
 * @param nodes The node table.
 * @return The mean of every node.
 */
Rcpp::NumericVector readGrownValues(const Rcpp::List &nodes);

/**
 * @brief Find the leaves.
 *
 * @param nodes The node table, with the column `leaf`.
 * @return The rows of the leaves, in increasing order.
 */
std::vector<int> readLeaves(const Rcpp::List &nodes);

/**
 * @brief Read the order on the leaves. Stops when it refers to a node that the node table does not hold.
 *
 * @param tree A tree object, with the element `leafOrder`.
 * @param nodeRows The rows of the node numbers of its node table.
 * @return The pairs of the order as rows, in the sequence in which the tree object holds them.
 */
RowPairs readOrder(const Rcpp::List &tree, const NodeRows &nodeRows);

/**
 * @brief Sort the pairs of an order and keep every pair once.
 *
 * The pairs are sorted by their first row and then by their second row. A
 * vector that is sorted once takes the place of a set, which would allocate
 * memory for every pair.
 *
 * @param pairs The pairs, which are sorted in place.
 */
void sortPairs(RowPairs &pairs);

/**
 * @brief Translates rows of the node table into positions among a set of leaves.
 *
 * The solvers number the leaves from 0 without gaps, in the sequence in which
 * they receive them.
 */
class LeafPositions {
public:
  /**
   * @brief Numbers the leaves.
   *
   * @param leafRows The rows of the leaves. A leaf gets its place in this vector as its position.
   * @param nNodes The number of rows of the node table.
   */
  LeafPositions(const std::vector<int> &leafRows, const int nNodes);

  /**
   * @brief Translate the pairs of an order. Stops when a pair holds a row that is not one of the leaves.
   *
   * @param order The pairs as rows of the node table.
   * @return The pairs as positions among the leaves, in the same sequence.
   */
  PositionPairs pairsOf(const RowPairs &order) const;

private:
  /**
   * @brief The position of every row, and -1 for a row that is not one of the leaves.
   */
  std::vector<int> positionOf;
};

/**
 * @brief Read the order on the leaves as the solvers expect it. Stops as readOrder() and LeafPositions::pairsOf() do.
 *
 * @param tree A tree object, with the elements `nodes` and `leafOrder`.
 * @param leafRows The rows of its leaves, as readLeaves() gives them.
 * @return The pairs as positions among the leaves, in the sequence in which the tree object holds them.
 */
PositionPairs readLeafPairs(const Rcpp::List &tree, const std::vector<int> &leafRows);

/**
 * @brief Put one value per leaf in the rows of the leaves.
 *
 * @param target A vector with one element per row of the node table. The other rows are left as they are.
 * @param leafRows The rows of the leaves.
 * @param values The value of every leaf, in the order of `leafRows`.
 */
template <typename Target, typename Values>
void placeInRows(Target &target, const std::vector<int> &leafRows, const Values &values) {
  for (size_t l = 0; l < leafRows.size(); l++) {
    target[leafRows[l]] = values[l];
  }
}

#endif // NODE_TABLE_H
