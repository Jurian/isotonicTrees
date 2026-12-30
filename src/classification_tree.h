// classification_tree.h
//
// Interface of the classification tree. It declares ClassificationEnv, which
// supplies the impurity of the ICT paper (the Gini index combined with
// absolute error) as cost and the class counts of a set of rows,
// ClassificationNode, which adds the class counts, label and impurity to a
// node, and the functions that grow the tree. The implementation is in
// classification_tree.cpp.

#ifndef CLASSIFICATION_TREE_H
#define CLASSIFICATION_TREE_H

#include "class_defs.h"

/**
 * @brief Environment for growing a classification tree.
 *
 * The ClassificationEnv class supplies the impurity of the ICT paper as the
 * cost of a set of rows.
 */
class ClassificationEnv : public Env {
public:
  /**
   * @brief The number of classes.
   */
  const size_t nClasses;

  /**
   * @brief Constructs the environment of a classification tree.
   *
   * @param data The data that the tree is grown on, with class labels as response.
   * @param settings The settings that the tree is grown with.
   */
  ClassificationEnv(const TrainingData &data, const GrowSettings &settings);

  /**
   * @brief Creates a ClassificationNode.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of the node.
   * @param bucket The row indices that belong to the node.
   * @return The new node.
   */
  std::unique_ptr<Node> createNode(Node* parent, std::vector<FeatureSpace> &featureSpaces, const std::vector<size_t> &bucket) const override;

  /**
   * @brief The class of a row.
   *
   * @param row The index of the row.
   * @return The class code, counted from 1.
   */
  double responseOf(const size_t row) const override;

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
};

/**
 * @brief Represents a node in a classification tree.
 *
 * The ClassificationNode class adds the class counts, the allocated class and
 * the impurity to a node.
 */
class ClassificationNode : public Node {
public:
  /**
   * @brief The number of observations of each class in this node, in the order of the factor levels.
   */
  std::vector<double> classCounts;

  /**
   * @brief The class allocated to this node, counted from 1.
   *
   * This is the smallest median of the class distribution in the node, which
   * minimizes the absolute error for ordered class labels.
   */
  int label;

  /**
   * @brief The impurity of this node, as computed by ClassificationEnv::costOfSummary().
   */
  double impurity;

  /**
   * @brief Initializes a classification node and computes its class counts, label and impurity.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of this node.
   * @param bucket The row indices that belong to this node.
   * @param env The environment of the tree.
   */
  ClassificationNode(
    Node* parent,
    std::vector<FeatureSpace> &featureSpaces,
    const std::vector<size_t> &bucket,
    const ClassificationEnv &env);
};

/**
 * @brief Grows a classification tree from the given data.
 *
 * The tree is grown with the impurity of the ICT paper as split criterion.
 * The R documentation lives above the definition in classification_tree.cpp.
 *
 * @param X A DataFrame containing the feature data. Each column represents a feature.
 * @param y The class labels, a factor with one label per row of `X`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`.
 * @param minLeafSize The minimum number of samples required in a leaf node, a whole number of at least 1.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @param maxDepth The largest depth of a node, with the root at depth 0: a whole number of at least 0, or `NULL` or infinity for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the cost of the root, from 0 to 1.
 * @param oblique Whether oblique splits are tried, as for readSettings() (training_data.h).
 * @return A list of class `isotonicTree`.
 */
Rcpp::List classificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const bool verbose,
    const Rcpp::RObject &maxDepth,
    const double minImprovement,
    const Rcpp::RObject &oblique
);

/**
 * @brief Grows a classification tree on some of the rows of the data.
 *
 * @param data The data, with class labels as response.
 * @param rows The rows of the root, counted from 0 and in increasing order. At least one row.
 * @param settings The settings of the tree.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List growClassificationTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings);

#endif // CLASSIFICATION_TREE_H
