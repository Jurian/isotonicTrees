// class_defs.h
//
// The data structures that every tree type shares. This header is the best
// place to start reading the C++ code, and every other header of the tree
// code includes it.
//
// Env<RTYPE> holds the data and parameters of one call: the features, the
// response, the minimum leaf size and a SortedColumns object with the row
// order of every ordered column. It is abstract. A tree type derives from it
// and supplies the cost of a set of rows, which makes the split search
// independent of the response type.
//
// A Tree owns its Node objects and keeps them in order of creation. Every Node
// knows its parent and children, the split that divides it and one
// FeatureSpace per feature, which holds the bounds of that feature within the
// node. A SplitPoint is a candidate split: its cost, its column, its split
// value or factor levels, and the rows of the two children.
//
// The non-template members are implemented in class_defs.cpp.

#ifndef CLASS_DEFS_H
#define CLASS_DEFS_H

#include <Rcpp.h>

/**
 * @brief Represents the range of a feature for a node in a decision tree.
 *
 * This struct holds information about the minimum and maximum values of a feature,
 * along with flags indicating whether the range is considered infinite on the left or right side.
 */
struct FeatureSpace {
  bool isInfLeft;  // Indicates if the left bound is infinite.
  bool isInfRight; // Indicates if the right bound is infinite.
  double min;      // The minimum value of the feature.
  double max;      // The maximum value of the feature.

  // For an unordered factor: one flag per level that tells whether the level can
  // occur in the node. An empty vector means that every level can occur.
  std::vector<bool> levels;

  /**
   * @brief Default constructor for the FeatureSpace struct.
   *
   * Initializes a FeatureSpace object with the left and right bounds marked as infinite
   * (`isInfLeft` and `isInfRight` are set to true), and the minimum and maximum values set to 0.
   */
  FeatureSpace();
};

/**
 * @brief Manages the ordering of columns in a dataset.
 *
 * The SortedColumns class stores and retrieves the sorted indices for columns in a dataset.
 * It maintains a mapping of column indices to their respective sorted orderings.
 */
class SortedColumns {
public:
  /**
   * @brief Maps each column index to its position in the sorted orderings.
   *
   * This map associates a column index with its corresponding index in the `columnOrderings` vector.
   */
  std::map<size_t, size_t> columnIndex;

  /**
   * @brief Stores the sorted indices for each column.
   *
   * This vector contains vectors of indices that represent the sorted order of the columns.
   * Each inner vector corresponds to a specific column, as indicated by `columnIndex`.
   */
  std::vector<std::vector<size_t>> columnOrderings;

  /**
   * @brief Retrieves the sorted indices for a specified column.
   *
   * This method accesses the sorted indices for the column specified by the index `i`.
   * It uses the `columnIndex` map to find the position of the sorted indices in the `columnOrderings` vector.
   *
   * @param i The index of the column for which to retrieve sorted indices.
   * @return A vector of size_t containing the indices in sorted order.
   *
   * @throws std::out_of_range if the column index `i` is not found in `columnIndex`.
   */
  std::vector<size_t> getOrdering(const size_t i) const;

  /**
   * @brief Sort indices of a given vector in ascending order.
   *
   * This function sorts the indices of the input vector `x` in ascending order
   * based on the values in `x`. The function uses a stable sort to maintain the relative
   * order of equal elements.
   *
   * @param x An R vector of type NumericVector whose indices need to be sorted.
   * @return A vector of size_t containing the sorted indices.
   */
  std::vector<size_t> sort_index(const Rcpp::NumericVector &x);

  /**
   * @brief Sort indices of a given vector in ascending order.
   *
   * This function sorts the indices of the input vector `x` in ascending order
   * based on the values in `x`. The function uses a stable sort to maintain the relative
   * order of equal elements.
   *
   * @param x An R vector of type IntegerVector whose indices need to be sorted.
   * @return A vector of size_t containing the sorted indices.
   */
  std::vector<size_t> sort_index(const Rcpp::IntegerVector &x);

  /**
   * @brief Computes the sorted orderings of the columns of a dataset.
   *
   * Real, integer and monotone factor columns are sorted. Unordered factors and
   * logical columns have no ordering and are skipped.
   *
   * @param X The DataFrame representing the feature matrix.
   * @param monotoneCols Logical vector indicating which columns are monotonic.
   */
  SortedColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols);
};


/**
 * @brief Environment for holding dataset and parameters for tree-based models.
 *
 * The Env class template encapsulates the environment required for training
 * tree-based models. It stores the dataset, target vector, sorted columns,
 * and various parameters necessary for model construction.
 *
 * @tparam RTYPE The R type of the target vector (`y`). Use `REALSXP` for regression trees
 *               and `INTSXP` for classification trees.
 */
template <int RTYPE>
class Env {
public:
  /**
   * @brief The dataset used for training.
   *
   * This reference to an Rcpp DataFrame represents the feature matrix `X`.
   * It contains the predictors used in the tree-based model.
   */
  const Rcpp::DataFrame &X;

  /**
   * @brief The target vector.
   *
   * This reference to an Rcpp vector contains the target variable `y`,
   * which could be either a numeric vector for regression trees or an
   * integer/factor vector for classification trees, depending on the value of `RTYPE`.
   */
  const Rcpp::Vector<RTYPE> &y;

  /**
   * @brief The sorted indices for columns in the dataset.
   *
   * The SortedColumns object holds the sorted orderings of the numerical columns in the
   * dataset, which are used for efficient splitting during tree construction.
   */
  const SortedColumns sortedColumns;

  /**
   * @brief Specifies whether columns are monotone.
   *
   * This logical vector indicates which columns in the dataset are monotonic.
   */
  const Rcpp::LogicalVector &monotoneCols;

  /**
   * @brief The minimum number of samples required to form a leaf.
   *
   * This size_t value sets the minimum leaf size for tree nodes, controlling
   * the granularity of the splits and the potential depth of the tree.
   */
  const size_t minLeafSize;

  /**
   * @brief The number of classes in the target variable.
   *
   * This size_t value indicates the number of unique classes in the target
   * variable. This is relevant for classification tasks (when `RTYPE` is `INTSXP`).
   */
  const size_t nClasses;

  /**
   * @brief Whether progress is printed to the console while the tree is grown.
   */
  const bool verbose;

  /**
   * @brief Constructs the Env object with the provided dataset and parameters.
   *
   * The constructor initializes the environment with the dataset `X`, target
   * vector `y`, sorted columns, monotonicity constraints, and other parameters.
   *
   * @param X The DataFrame representing the feature matrix.
   * @param y The vector representing the target variable.
   * @param monotoneCols Logical vector indicating which columns are monotonic.
   * @param minLeafSize The minimum number of samples required to form a leaf.
   * @param nClasses The number of unique classes in the target variable (used for classification trees).
   * @param verbose Whether progress is printed to the console.
   */
  Env(
    const Rcpp::DataFrame &X,
    const Rcpp::Vector<RTYPE> &y,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const size_t nClasses = 0,
    const bool verbose = false)
    : X(X), y(y), sortedColumns(X, monotoneCols), monotoneCols(monotoneCols), minLeafSize(minLeafSize), nClasses(nClasses), verbose(verbose) {}

  virtual ~Env() = default;

  /**
   * @brief Computes the cost (impurity) of a set of rows.
   *
   * Each tree type supplies its own cost, for example the impurity of the ICT paper for classification trees.
   * The split search uses this cost to compare candidate splits.
   *
   * @param bucket The row indices of the set.
   * @return The cost of the set.
   */
  virtual double computeCost(const std::deque<size_t> &bucket) const = 0;

  /**
   * @brief Computes the cost (impurity) of a set of rows from its class counts.
   *
   * The search over the subsets of an unordered factor works on the class
   * counts per level, so it needs the cost without the rows themselves. A
   * classification tree computes computeCost() through this method. A tree
   * type with a numeric response would need other summaries of a set of rows.
   *
   * @param counts The number of rows of every class, in the order of the classes.
   * @return The cost of the set.
   */
  virtual double costOfCounts(const std::vector<size_t> &counts) const = 0;

  /**
   * @brief Computes the statistics that a tree type stores for a node.
   *
   * @param bucket The row indices that belong to the node.
   * @return A map from the name of each statistic to its value.
   */
  virtual std::map<std::string, double> calculateNodeStats(const std::deque<size_t> &bucket) const = 0;
};

/**
 * @brief Represents a potential split point in a decision tree.
 *
 * The SplitPoint class holds the details of a split point in a decision tree,
 * including the cost of the split, the split value, the indices of the split
 * data, and the type of data being split (logical, factor, integer, or real).
 */
class SplitPoint {
public:
  /**
   * @brief Enumeration of possible data types for the split.
   */
  enum class Type { LOGICAL, FACTOR, INTEGER, REAL };

  /**
   * @brief The cost associated with this split.
   *
   * This represents the impurity reduction or loss function improvement achieved by this split.
   */
  double cost;

  /**
   * @brief The value at which the split occurs.
   *
   * For numerical splits, this is the value at which the data is divided.
   */
  double splitValue;

  /**
   * @brief The values for factor splits.
   *
   * For factor variables, this vector contains the values that determine the split.
   */
  std::vector<size_t> factorValues;

  /**
   * @brief The index of the column being split.
   *
   * Indicates which column in the dataset is being split by this split point.
   */
  size_t colIndex;

  /**
   * @brief The size of the left child after the split.
   *
   * This represents the number of data points that fall into the left child node after the split.
   */
  size_t leftSize;

  /**
   * @brief The size of the right child after the split.
   *
   * This represents the number of data points that fall into the right child node after the split.
   */
  size_t rightSize;

  /**
   * @brief The type of the data being split.
   *
   * Indicates whether the data being split is logical, factor, integer, or real.
   */
  Type type;

  /**
   * @brief Indices of data points in the left child after the split.
   *
   * This deque holds the indices of data points that fall into the left child node.
   */
  std::deque<size_t> bucket1;

  /**
   * @brief Indices of data points in the right child after the split.
   *
   * This deque holds the indices of data points that fall into the right child node.
   */
  std::deque<size_t> bucket2;

  /**
   * @brief Constructs a SplitPoint with a specified type.
   *
   * Initializes the SplitPoint with a given type, setting all other member variables to default values.
   *
   * @param type The type of data being split (logical, factor, integer, or real).
   */
  explicit SplitPoint(Type type);

  /**
   * @brief Sets the split parameters for factor data.
   *
   * This function configures the split by setting the cost, the values for factor variables,
   * and the indices of the data points in the left and right child nodes.
   *
   * @param cost The cost associated with this split.
   * @param factorValues The values for factor variables that define the split.
   * @param bucket1 The indices of data points that fall into the left child node.
   * @param bucket2 The indices of data points that fall into the right child node.
   */
  void setSplit(double cost, std::vector<size_t> factorValues, std::deque<size_t> bucket1, std::deque<size_t> bucket2);

  /**
   * @brief Sets the split parameters for numerical data.
   *
   * This function configures the split by setting the cost, the split value,
   * and the indices of the data points in the left and right child nodes.
   *
   * @param cost The cost associated with this split.
   * @param leftValue The value at the left boundary of the split.
   * @param rightValue The value at the right boundary of the split.
   * @param bucket1 The indices of data points that fall into the left child node.
   * @param bucket2 The indices of data points that fall into the right child node.
   */
  void setSplit(double cost, double leftValue, double rightValue, std::deque<size_t> bucket1, std::deque<size_t> bucket2);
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
   * @brief Pointer to the parent node.
   *
   * For the root node, this pointer is null.
   */
  Node* parent;

  /**
   * @brief Pointer to the first child node (left child).
   *
   * For leaf nodes, this pointer is null.
   */
  Node* child1;

  /**
   * @brief Pointer to the second child node (right child).
   *
   * For leaf nodes, this pointer is null.
   */
  Node* child2;

  /**
   * @brief Flag indicating if this node is the root of the tree.
   */
  bool isRoot;

  /**
   * @brief Flag indicating if this node is a leaf node.
   */
  bool isLeaf;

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
  size_t id;

  /**
   * @brief The index of the column this node is split on. Only meaningful for internal nodes.
   */
  size_t splitCol;

  /**
   * @brief The value this node is split at. Rows below it go to the first child.
   *
   * Only meaningful for internal nodes that are split on an ordered column.
   */
  double splitValue;

  /**
   * @brief The type of the column this node is split on.
   */
  SplitPoint::Type splitType;

  /**
   * @brief The factor levels (counted from 0) that go to the first child.
   *
   * Only filled for internal nodes that are split on an unordered factor.
   */
  std::vector<size_t> splitLevels;

  /**
   * @brief Constructor for nodes.
   *
   * Initializes a node with a pointer to its parent, its feature spaces and its rows.
   *
   * @param parent Pointer to the parent node.
   * @param featureSpaces A vector of FeatureSpace objects representing the feature space of this node.
   * @param bucket The row indices that belong to this node.
   */
  Node(Node* parent, std::vector<FeatureSpace>& featureSpaces, std::deque<size_t> bucket);

  virtual ~Node() = default;

  /**
   * @brief Records the split that divides this node into its two children.
   *
   * @param splitPoint The split that was chosen for this node.
   */
  void setSplit(const SplitPoint& splitPoint);
};

/**
 * @brief Represents a decision tree.
 *
 * The Tree class represents a decision tree, consisting of a root node and a collection of nodes
 * connected in a tree structure. The tree manages the nodes, including adding child nodes
 * and setting leaf nodes.
 */
class Tree {
public:
  /**
   * @brief Pointer to the root node of the tree.
   */
  const Node* root;

  /**
   * @brief The total number of nodes in the tree.
   */
  size_t nNodes;

  /**
   * @brief The total number of leaf nodes in the tree.
   */
  size_t nLeafs;

  /**
   * @brief All nodes of the tree in order of creation. The tree owns these nodes.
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
   * @brief Constructor for the Tree.
   *
   * Initializes the tree with a specified root node, setting the initial count of nodes and leaf nodes.
   *
   * @param root Pointer to the root node of the tree.
   */
  explicit Tree(Node* root);

  /**
   * @brief Marks a node as a leaf node.
   *
   * Updates the node to be a leaf and increments the leaf count in the tree.
   *
   * @param node Pointer to the node to be marked as a leaf.
   */
  void setLeaf(Node* node);

  /**
   * @brief Adds a left child node to a parent node.
   *
   * Links the child node as the left child of the specified parent node and increments the node count.
   *
   * @param parent Pointer to the parent node.
   * @param child Pointer to the child node to be added as the left child.
   */
  void addLeftNode(Node* parent, Node* child);

  /**
   * @brief Adds a right child node to a parent node.
   *
   * Links the child node as the right child of the specified parent node and increments the node count.
   *
   * @param parent Pointer to the parent node.
   * @param child Pointer to the child node to be added as the right child.
   */
  void addRightNode(Node* parent, Node* child);
};

#endif // CLASS_DEFS_H
