// class_defs.h
//
// The data structures that every tree type shares. This header is the best
// place to start reading the C++ code, and every other header of the tree
// code includes it.
//
// A Tree owns its Node objects and keeps them in order of creation. Every Node
// knows its parent and children, the split that divides it and one
// FeatureSpace per feature, which holds the bounds of that feature within the
// node. A Split says how a node is divided: its column, its split value or
// factor levels. A SplitPoint is a candidate split: a Split with its cost and
// the rows of the two children.
//
// Env<RTYPE> refers to the data and the settings of one call (training_data.h)
// and to the response that the split search works on. It is abstract. A tree
// type derives from it and supplies its own nodes, an additive summary of a
// set of rows and the cost of such a summary, which makes the split search
// independent of the response type.
//
// The non-template members are implemented in class_defs.cpp.

#ifndef CLASS_DEFS_H
#define CLASS_DEFS_H

#include <vector>
#include <Rcpp.h>
#include "training_data.h"

/**
 * @brief The range of a feature for a node in a decision tree, unbounded until a split bounds it.
 *
 * A split on an unordered factor or on a weighted sum of features leaves the range as it is.
 */
struct FeatureSpace {
  double min = R_NegInf;  // The lower bound of the feature.
  double max = R_PosInf;  // The upper bound of the feature.
};

/**
 * @brief The value at which two neighbouring values of an ordered column are split.
 *
 * A row goes to the first child when its value lies strictly below the split
 * value (goesLeft() of prediction.h), so the result always lies above `lower`
 * and is at most `upper`. It is the middle of the two values when a finite
 * number can be found there. Two values without a number between them are
 * split at the upper one. An infinite value is separated from its neighbour
 * by a finite number where there is one.
 *
 * @param lower The largest value of the first child.
 * @param upper The smallest value of the second child, larger than `lower`.
 * @return The split value.
 */
double splitValueBetween(const double lower, const double upper);

/**
 * @brief How a node is divided: on a single column, or on a weighted sum of columns.
 */
struct Split {

  /**
   * @brief The kinds of splits: one per type of column, and the split on a weighted sum.
   */
  enum class Type { LOGICAL, FACTOR, INTEGER, REAL, OBLIQUE };

  /**
   * @brief The kind of this split.
   */
  Type type = Type::REAL;

  /**
   * @brief The index of the column that is split. An oblique split has no single column and leaves it at 0.
   */
  size_t colIndex = 0;

  /**
   * @brief The value that is split at. Rows below it go to the first child.
   *
   * For an oblique split it is a value of the weighted sum. A split on an
   * unordered factor does not use it.
   */
  double splitValue = 0.0;

  /**
   * @brief For an unordered factor: the levels, counted from 0, that go to the first child.
   */
  std::vector<size_t> factorValues;

  /**
   * @brief For an oblique split: the columns of the weighted sum.
   */
  std::vector<size_t> obliqueCols;

  /**
   * @brief For an oblique split: the weight of every column of `obliqueCols`, all above zero.
   */
  std::vector<double> obliqueWeights;
};

/**
 * @brief A candidate split of a node: the split with its cost and the rows of the two children.
 */
struct SplitPoint : public Split {

  /**
   * @brief The average of the costs of the two children, weighted by their sizes.
   */
  double cost = 0.0;

  /**
   * @brief The row indices of the first child.
   */
  std::vector<size_t> bucket1;

  /**
   * @brief The row indices of the second child.
   */
  std::vector<size_t> bucket2;

  /**
   * @brief Constructs a candidate split.
   *
   * The caller sets the column and the split value or the levels.
   *
   * @param type The kind of the split.
   * @param cost The cost of the split.
   * @param bucket1 The row indices of the first child.
   * @param bucket2 The row indices of the second child.
   */
  SplitPoint(const Type type, const double cost, std::vector<size_t> bucket1, std::vector<size_t> bucket2);
};

/**
 * @brief Represents a node in a decision tree.
 *
 * The Node class represents a single node in a decision tree, which may be either a root node,
 * an internal node, or a leaf node. Each node stores pointers to its parent and child nodes,
 * as well as information about the size of the node and the feature space it represents.
 */
class Node {
public:
  /**
   * @brief Pointer to the parent node, which is null for the root.
   */
  Node* parent;

  /**
   * @brief Pointer to the first child node (left child), which is null for a leaf.
   */
  Node* child1 = nullptr;

  /**
   * @brief Pointer to the second child node (right child), which is null for a leaf.
   */
  Node* child2 = nullptr;

  /**
   * @brief Flag indicating if this node is a leaf node.
   */
  bool isLeaf = false;

  /**
   * @brief The number of data points that belong to this node.
   */
  size_t size;

  /**
   * @brief The feature space associated with this node.
   *
   * Each element in the vector represents the range of values for a specific feature in the dataset.
   */
  std::vector<FeatureSpace> featureSpaces;

  /**
   * @brief The position of this node in the tree, counted from 0 in order of creation.
   */
  size_t id = 0;

  /**
   * @brief The split that divides this node into its two children. Only meaningful for internal nodes.
   */
  Split split;

  /**
   * @brief Constructor for nodes.
   *
   * Initializes a node with a pointer to its parent, its feature spaces and its rows.
   *
   * @param parent Pointer to the parent node.
   * @param featureSpaces A vector of FeatureSpace objects representing the feature space of this node.
   * @param bucket The row indices that belong to this node.
   */
  Node(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket);

  virtual ~Node() = default;
};

/**
 * @brief Represents a decision tree, which owns its nodes.
 */
class Tree {
public:
  /**
   * @brief All nodes of the tree in order of creation, the root first. The tree owns these nodes.
   */
  std::vector<Node*> nodes;

  /**
   * @brief The leaf nodes of the tree.
   */
  std::vector<Node*> leaves;

  /**
   * @brief Destructor. Frees all nodes of the tree.
   */
  ~Tree();

  /**
   * @brief Adds a node, which gets the next number. The caller links it to its parent.
   *
   * @param node Pointer to the new node.
   * @return The same pointer.
   */
  Node* addNode(Node* node);

  /**
   * @brief Marks a node as a leaf node.
   *
   * @param node Pointer to the node to be marked as a leaf.
   */
  void setLeaf(Node* node);
};

/**
 * @brief Environment for growing a tree: the data, the settings and the cost of a set of rows.
 *
 * A tree type derives from this class.
 *
 * @tparam RTYPE The R type of the response of the split search. `REALSXP` for regression trees
 *               and `INTSXP` for classification trees.
 */
template <int RTYPE>
class Env {
public:
  /**
   * @brief The data that the tree is grown on. The caller owns it, so that the trees of a cross-validation share one object.
   */
  const TrainingData &data;

  /**
   * @brief The response that the split search works on, one value per row of the data.
   */
  const Rcpp::Vector<RTYPE> &y;

  /**
   * @brief The settings that the tree is grown with.
   */
  const GrowSettings &settings;

  /**
   * @brief The gain that a split must reach, over the rows of its node.
   *
   * The gain of a split is the cost of the node minus the cost of the split,
   * times the number of rows of the node. growNodes() of tree_growing.h sets
   * the required gain to a share of the cost of the root times the number of
   * rows of the root, so that a split is judged by what it takes off the cost
   * of the whole tree. With 0 every split that lowers the cost of its node is
   * made.
   */
  double requiredGain = 0.0;

  /**
   * @brief The unit of the costs of the node that is searched, as a share of that of the root.
   *
   * A tree type that measures the costs of every node in a unit of its own
   * sets it in prepareNode(). Costs times this number are in the unit of
   * `requiredGain`.
   */
  double costUnit = 1.0;

  /**
   * @brief The columns that can take part in an oblique split: the monotone numeric and integer columns. Set by growNodes().
   */
  std::vector<size_t> obliqueCols;

  /**
   * @brief Constructs the environment. It keeps references to its arguments.
   *
   * @param data The data that the tree is grown on.
   * @param y The response that the split search works on.
   * @param settings The settings that the tree is grown with.
   */
  Env(const TrainingData &data, const Rcpp::Vector<RTYPE> &y, const GrowSettings &settings) : data(data), y(y), settings(settings) {}

  virtual ~Env() = default;

  /**
   * @brief Creates a node of the tree type, with the statistics that it reports.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of the node.
   * @param bucket The row indices that belong to the node.
   * @return The new node, which the caller hands to a Tree.
   */
  virtual Node* createNode(Node* parent, std::vector<FeatureSpace> &featureSpaces, const std::vector<size_t> &bucket) const = 0;

  /**
   * @brief Prepares the split search of a node, for a tree type whose summaries depend on the node.
   *
   * It is called before the cost of rows of the node is asked for.
   *
   * @param bucket The row indices of the node.
   */
  virtual void prepareNode(const std::vector<size_t> &bucket) {}

  /**
   * @brief Returns the summary of an empty set of rows.
   *
   * A summary holds what the cost of a set of rows depends on, as a vector of
   * numbers. A classification tree uses the number of rows of every class. A
   * tree type with a numeric response can use the number of rows, the sum and
   * the sum of squares of the response.
   *
   * A summary must be additive: the summary of two disjoint sets of rows is
   * the element-wise sum of their summaries. The split search relies on this.
   * It moves one row at a time from one side of a split to the other, and it
   * adds and subtracts the summaries of whole factor levels, so that the cost
   * of a candidate split never needs a pass over the rows.
   *
   * @return The summary of a set without rows.
   */
  virtual std::vector<double> emptySummary() const = 0;

  /**
   * @brief Adds a row to the summary of a set of rows.
   *
   * @param summary The summary to update.
   * @param row The index of the row that joins the set.
   */
  virtual void addRow(std::vector<double> &summary, const size_t row) const = 0;

  /**
   * @brief Removes a row from the summary of a set of rows.
   *
   * @param summary The summary to update.
   * @param row The index of the row that leaves the set.
   */
  virtual void removeRow(std::vector<double> &summary, const size_t row) const = 0;

  /**
   * @brief Computes the cost (impurity) of a set of rows from its summary.
   *
   * Each tree type supplies its own cost, for example the impurity of the ICT paper for classification trees.
   * The split search uses this cost to compare candidate splits.
   *
   * @param summary The summary of the set, as built by emptySummary(), addRow() and removeRow().
   * @return The cost of the set, 0 for a set without rows.
   */
  virtual double costOfSummary(const std::vector<double> &summary) const = 0;

  /**
   * @brief Whether the levels of an unordered factor can be sorted for the split search.
   *
   * For some costs the best subset of the levels of an unordered factor is
   * always one of the splits along the levels sorted by a key, so that m
   * levels need m - 1 candidate splits. This holds for the Gini index with
   * two classes and for the squared error of a numeric response. Without
   * such an order every subset of the levels is tried.
   *
   * @return True when levelKey() gives such an order.
   */
  virtual bool hasLevelOrder() const = 0;

  /**
   * @brief The key by which the levels of an unordered factor are sorted.
   *
   * Only called when hasLevelOrder() is true.
   *
   * @param summary The summary of the rows of one level, which holds at least one row.
   * @return The key of the level.
   */
  virtual double levelKey(const std::vector<double> &summary) const = 0;

  /**
   * @brief The share of its cost by which a candidate split must lie below the best split found so far.
   *
   * With a margin of 0 a candidate replaces the best split whenever its cost
   * is lower. A tree type whose costs of different splits are often equal up
   * to rounding returns a small positive margin, so that of such splits the
   * first one found is kept on every platform.
   *
   * @return The margin as a share of the cost of the best split, 0 by default.
   */
  virtual double tieMargin() const {
    return 0.0;
  }

  /**
   * @brief Computes the cost (impurity) of a set of rows.
   *
   * Builds the summary of the rows and returns its cost.
   *
   * @param bucket The row indices of the set.
   * @return The cost of the set.
   */
  double computeCost(const std::vector<size_t> &bucket) const {
    return this->costOfSummary(this->summaryOf(bucket));
  }

  /**
   * @brief Builds the summary of a set of rows.
   *
   * @param bucket The row indices of the set.
   * @return The summary.
   */
  std::vector<double> summaryOf(const std::vector<size_t> &bucket) const {
    std::vector<double> summary = this->emptySummary();
    for (const size_t row : bucket) {
      this->addRow(summary, row);
    }
    return summary;
  }
};

#endif // CLASS_DEFS_H
