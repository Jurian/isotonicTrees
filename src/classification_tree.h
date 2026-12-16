// classification_tree.h
//
// Interface of the classification tree. It declares ClassificationEnv, which
// supplies the impurity of the ICT paper (the Gini index combined with
// absolute error) as cost and the class counts of a set of rows,
// ClassificationNode, which adds the class counts, label and impurity to a
// node, and the functions that grow the tree. The implementation is in
// classification_tree.cpp. The header builds on the shared structures in
// class_defs.h, the split search in split_logic.h, the helpers in utils.h and
// the order on the leaves in leaf_order.h.

#ifndef CLASSIFICATION_TREE_H
#define CLASSIFICATION_TREE_H

#include "class_defs.h"
#include "split_logic.h"
#include "utils.h"
#include "leaf_order.h"

/**
 * @brief Environment for growing a classification tree.
 *
 * The ClassificationEnv class holds the data and parameters of a classification tree
 * and supplies the impurity of the ICT paper as the cost of a set of rows.
 */
class ClassificationEnv : public Env<INTSXP> {
public:
  /**
   * @brief Counts the observations of each class in a given bucket.
   *
   * @param bucket A vector of size_t representing the indices of the samples in the bucket.
   * @return The number of observations per class, in the order of the factor levels.
   */
  std::vector<size_t> classCounts(const std::vector<size_t> &bucket) const;

  /**
   * @brief Returns the summary of an empty set of rows: a count of 0 for every class.
   *
   * The summary of a set of rows in a classification tree is the number of
   * rows of every class, in the order of the factor levels.
   *
   * @return A vector with one zero per class.
   */
  std::vector<double> emptySummary() const override;

  /**
   * @brief Adds a row to the class counts of a set of rows.
   *
   * @param summary The class counts to update.
   * @param row The index of the row that joins the set.
   */
  void addRow(std::vector<double> &summary, const size_t row) const override;

  /**
   * @brief Removes a row from the class counts of a set of rows.
   *
   * @param summary The class counts to update.
   * @param row The index of the row that leaves the set.
   */
  void removeRow(std::vector<double> &summary, const size_t row) const override;

  /**
   * @brief Calculates the impurity of a set of rows from its class counts.
   *
   * The impurity is the Gini index combined with absolute error of section
   * 4.1 of the ICT paper: the sum of |j - k| P_j P_k over all ordered pairs of
   * different classes j and k, where P_j is the share of class j in the
   * set. It is computed as 2 * sum_i F_i (1 - F_i), with F_i the share of
   * the classes up to i. With two classes it equals the ordinary Gini index.
   * Env::computeCost() gives the same impurity for a set of row indices.
   *
   * @param summary The number of rows of every class, in the order of the factor levels.
   * @return The impurity, 0 when there are no rows.
   */
  double costOfSummary(const std::vector<double> &summary) const override;

  /**
   * @brief Whether the levels of an unordered factor can be sorted for the split search.
   *
   * With two classes the impurity is the Gini index, and the best subset of
   * levels is one of the splits along the levels sorted by their share of the
   * first class (Breiman et al., 1984, theorem 4.5). With more classes there
   * is no such order.
   *
   * @return True when the labels have exactly two classes.
   */
  bool hasLevelOrder() const override;

  /**
   * @brief The share of the first class among the rows of a factor level.
   *
   * @param summary The class counts of the rows of the level.
   * @return The share of the first class.
   */
  double levelKey(const std::vector<double> &summary) const override;

  /**
   * @brief Calculates the impurity and re-substitution error for a given bucket.
   *
   * @param bucket A vector of size_t representing the indices of the samples in the bucket.
   * @return A map with keys "gini" and "resub" containing the impurity of computeCost() and the re-substitution error, respectively.
   */
  std::map<std::string, double> calculateNodeStats(const std::vector<size_t> &bucket) const override;

  using Env::Env;
};


/**
 * @brief Represents a node in a classification tree.
 *
 * The ClassificationNode class is a specialized type of Node used for classification tasks.
 * It adds the class counts, the allocated class and the impurity of the node.
 */
class ClassificationNode : public Node {
public:
  /**
   * @brief The number of observations of each class in this node, in the order of the factor levels.
   */
  std::vector<size_t> classCounts;

  /**
   * @brief The class allocated to this node, counted from 1.
   *
   * This is the smallest median of the class distribution in the node, which
   * minimizes the absolute error for ordered class labels.
   */
  size_t label;

  /**
   * @brief The impurity of this node, as computed by ClassificationEnv::computeCost().
   */
  double giniIndex;

  /**
   * @brief The re-substitution error of this node.
   */
  double resubstitution;

  /**
   * @brief Constructor for classification nodes.
   *
   * Initializes a classification node and computes its class counts, label and impurity.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of this node.
   * @param bucket The row indices that belong to this node.
   */
  ClassificationNode(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket);
};

/**
 * @brief Builds a classification tree recursively.
 *
 * This function searches for the best split of a node, creates the two children
 * and calls itself on each of them. A node without an improving split becomes a leaf.
 *
 * @param tree Pointer to the Tree object.
 * @param parent Pointer to the node to split.
 * @param subIndex The row indices that belong to the node.
 * @param depth The depth of the node, with the root at depth 0. A node at the largest depth of the environment becomes a leaf.
 */
void buildClassificationTree(Tree* tree, Node* parent, const std::vector<size_t> &subIndex, const size_t depth);


/**
 * @brief Grows a classification tree from the given data.
 *
 * The tree is grown with the impurity of the ICT paper as split criterion and returned as an
 * object of class `isotonicTree`: a list with the node table, the order on the
 * leaves, the monotone features, the classes, the features and the settings.
 * The R documentation lives above the definition in classification_tree.cpp.
 *
 * @param X A DataFrame containing the feature data. Each column represents a feature.
 * The arguments are validated before any node is created: the labels must be
 * a factor without missing values, and the other arguments must pass
 * checkGrowArguments() (utils.h).
 *
 * @param X A DataFrame containing the feature data. Each column represents a feature.
 * @param y The class labels, a factor. The length of this vector should match the number of rows in `X`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`. A `TRUE` value indicates that the corresponding feature should be constrained to be monotonic.
 * @param minLeafSize The minimum number of samples required in a leaf node, a whole number of at least 1.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @param maxDepth The largest depth of a node, with the root at depth 0: a whole number of at least 0, or `NULL` or infinity for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the cost of the root, from 0 to 1.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List classificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const bool verbose,
    const Rcpp::RObject &maxDepth,
    const double minImprovement
);

/**
 * @brief Stop when an unordered factor has too many levels for the split search.
 *
 * With more than two classes a split on an unordered factor tries every
 * subset of the levels in a node, counted with a 64-bit number. A factor that
 * is not monotone and has 64 or more levels in the data is refused. With one
 * or two classes nothing is checked, since the subsets are then never
 * enumerated.
 *
 * @param X A DataFrame containing the feature data.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`.
 * @param nClasses The number of classes of the labels.
 */
void checkFactorLevels(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols, const size_t nClasses);

/**
 * @brief Grows a classification tree on some of the rows of the data.
 *
 * The part of classificationTree() that follows the validation of its
 * arguments. The root of the tree holds the given rows, and the other rows of
 * the data take no part. The columns are sorted over all rows of the data,
 * once for all trees that are grown on rows of the same data,
 * and a node orders its own rows by their position in that order, in which
 * rows with the same value keep the sequence of the data. The tree is
 * therefore the one that classificationTree() grows on a data frame with
 * only the given rows, in the same sequence.
 *
 * @param X A DataFrame containing the feature data, which has passed checkGrowArguments() (utils.h).
 * @param labels The class labels, a factor without missing values, one per row of `X`.
 * @param rows The rows of `X` to grow the tree on, counted from 0 and in increasing order. At least one row.
 * @param sortedColumns The sorted orderings of the columns of `X`, computed with the same `monotoneCols`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`.
 * @param minLeafSize The minimum number of samples required in a leaf node.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @param maxDepth The largest depth of a node, with the root at depth 0, which has passed checkStoppingRules() (utils.h). Infinite for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the cost of the root, which has passed checkStoppingRules(). The root is the node of the given rows.
 * @param obliqueRowsPerFeature The number of rows per feature that a node needs for an oblique split, or 0 for a tree without oblique splits.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List growClassificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &labels,
    const std::vector<size_t> &rows,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const bool verbose,
    const double maxDepth = R_PosInf,
    const double minImprovement = 0.0,
    const double obliqueRowsPerFeature = 0.0
);

#endif // CLASSIFICATION_TREE_H
