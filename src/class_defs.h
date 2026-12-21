// class_defs.h
//
// The data structures that every tree type shares. This header is the best
// place to start reading the C++ code, and every other header of the tree
// code includes it.
//
// Env<RTYPE> holds the data and parameters of one call: the features, the
// response, the minimum leaf size and a SortedColumns object with the row
// order of every ordered column. It is abstract. A tree type derives from it
// and supplies an additive summary of a set of rows and the cost of such a
// summary, which makes the split search independent of the response type.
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
   * @brief Stores the rank of every row within each column.
   *
   * The rank of a row is its position in the sorted order of the column, so
   * `columnRanks[c][columnOrderings[c][k]]` equals `k`. Sorting a few rows by
   * their rank gives the same order as picking them from the sorted column.
   */
  std::vector<std::vector<size_t>> columnRanks;

  /**
   * @brief Retrieves the sorted indices for a specified column.
   *
   * This method accesses the sorted indices for the column specified by the index `i`.
   * It uses the `columnIndex` map to find the position of the sorted indices in the `columnOrderings` vector.
   * The vector is returned by reference, so that no copy is made for every node.
   *
   * @param i The index of the column for which to retrieve sorted indices.
   * @return A vector of size_t containing the indices in sorted order.
   *
   * @throws std::out_of_range if the column index `i` is not found in `columnIndex`.
   */
  const std::vector<size_t> &getOrdering(const size_t i) const;

  /**
   * @brief Retrieves the rank of every row for a specified column.
   *
   * @param i The index of the column.
   * @return A vector with the position of every row in the sorted order of the column.
   *
   * @throws std::out_of_range if the column index `i` is not found in `columnIndex`.
   */
  const std::vector<size_t> &getRanks(const size_t i) const;

  /**
   * @brief Stores the sorted order of a column together with the ranks that follow from it.
   *
   * @param i The index of the column.
   * @param ordering The row indices of the column in sorted order.
   */
  void addOrdering(const size_t i, std::vector<size_t> ordering);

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
   * dataset, which are used for efficient splitting during tree construction. The
   * caller owns it, so that the trees of a cross-validation share one object and
   * the columns are sorted once.
   */
  const SortedColumns &sortedColumns;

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
   * @brief The largest depth of a node, with the root at depth 0.
   *
   * A node at this depth is not split. Infinite when the depth has no limit,
   * which is the value until the grower sets another.
   */
  double maxDepth = R_PosInf;

  /**
   * @brief The gain that a split must reach, over the rows of its node.
   *
   * The gain of a split is the cost of the node minus the cost of the split,
   * times the number of rows of the node. The grower sets the required gain
   * to a share of the cost of the root times the number of rows of the root,
   * so that a split is judged by what it takes off the cost of the whole
   * tree. With 0, the value until the grower sets another, every split that
   * lowers the cost of its node is made.
   */
  double requiredGain = 0.0;

  /**
   * @brief The number of rows per feature that a node needs for an oblique split.
   *
   * With 0, the value until the grower sets another, no oblique split is
   * tried. Otherwise a node with at least this number of rows per feature of
   * `obliqueCols` that varies in the node also tries a split on a weighted
   * sum of those features.
   */
  double obliqueRowsPerFeature = 0.0;

  /**
   * @brief The columns that can take part in an oblique split: the monotone numeric and integer columns.
   */
  std::vector<size_t> obliqueCols;

  /**
   * @brief Constructs the Env object with the provided dataset and parameters.
   *
   * The constructor initializes the environment with the dataset `X`, target
   * vector `y`, sorted columns, monotonicity constraints, and other parameters.
   *
   * @param X The DataFrame representing the feature matrix.
   * @param y The vector representing the target variable.
   * @param sortedColumns The sorted orderings of the columns of `X`, computed with the same `monotoneCols`.
   * @param monotoneCols Logical vector indicating which columns are monotonic.
   * @param minLeafSize The minimum number of samples required to form a leaf.
   * @param nClasses The number of unique classes in the target variable (used for classification trees).
   * @param verbose Whether progress is printed to the console.
   */
  Env(
    const Rcpp::DataFrame &X,
    const Rcpp::Vector<RTYPE> &y,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const size_t nClasses = 0,
    const bool verbose = false)
    : X(X), y(y), sortedColumns(sortedColumns), monotoneCols(monotoneCols), minLeafSize(minLeafSize), nClasses(nClasses), verbose(verbose) {}

  virtual ~Env() = default;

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
    std::vector<double> summary = this->emptySummary();
    for (const size_t row : bucket) {
      this->addRow(summary, row);
    }
    return this->costOfSummary(summary);
  }

  /**
   * @brief Computes the statistics that a tree type stores for a node.
   *
   * @param bucket The row indices that belong to the node.
   * @return A map from the name of each statistic to its value.
   */
  virtual std::map<std::string, double> calculateNodeStats(const std::vector<size_t> &bucket) const = 0;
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
 * @brief Represents a potential split point in a decision tree.
 *
 * The SplitPoint class holds the details of a split point in a decision tree,
 * including the cost of the split, the split value, the indices of the split
 * data, and the type of data being split (logical, factor, integer, or real),
 * or whether the split is on a weighted sum of columns (oblique).
 */
class SplitPoint {
public:
  /**
   * @brief Enumeration of possible data types for the split.
   */
  enum class Type { LOGICAL, FACTOR, INTEGER, REAL, OBLIQUE };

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
   * An oblique split has no single column and leaves it at 0.
   */
  size_t colIndex;

  /**
   * @brief For an oblique split: the columns of the weighted sum.
   */
  std::vector<size_t> obliqueCols;

  /**
   * @brief For an oblique split: the weight of every column of `obliqueCols`, all above zero.
   *
   * `splitValue` is then a value of the weighted sum.
   */
  std::vector<double> obliqueWeights;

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
   * This vector holds the indices of data points that fall into the left child node.
   */
  std::vector<size_t> bucket1;

  /**
   * @brief Indices of data points in the right child after the split.
   *
   * This vector holds the indices of data points that fall into the right child node.
   */
  std::vector<size_t> bucket2;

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
  void setSplit(double cost, std::vector<size_t> factorValues, std::vector<size_t> bucket1, std::vector<size_t> bucket2);

  /**
   * @brief Sets the split parameters for numerical data.
   *
   * This function configures the split by setting the cost, the split value
   * that splitValueBetween() gives, and the indices of the data points in the
   * left and right child nodes.
   *
   * @param cost The cost associated with this split.
   * @param leftValue The value at the left boundary of the split.
   * @param rightValue The value at the right boundary of the split.
   * @param bucket1 The indices of data points that fall into the left child node.
   * @param bucket2 The indices of data points that fall into the right child node.
   */
  void setSplit(double cost, double leftValue, double rightValue, std::vector<size_t> bucket1, std::vector<size_t> bucket2);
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
   * @brief The columns of the weighted sum. Only filled for internal nodes with an oblique split.
   */
  std::vector<size_t> obliqueCols;

  /**
   * @brief The weights of the columns of `obliqueCols`.
   */
  std::vector<double> obliqueWeights;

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
