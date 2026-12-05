// classification_tree.h
//
// Interface of the classification tree. It declares ClassificationEnv, which
// supplies the Gini index as cost and the class counts of a set of rows,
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
 * and supplies the Gini index as the cost of a set of rows.
 */
class ClassificationEnv : public Env<INTSXP> {
public:
  /**
   * @brief Counts the observations of each class in a given bucket.
   *
   * @param bucket A deque of size_t representing the indices of the samples in the bucket.
   * @return The number of observations per class, in the order of the factor levels.
   */
  std::vector<size_t> classCounts(const std::deque<size_t> &bucket) const;

  /**
   * @brief Calculates the Gini index for a given bucket.
   *
   * @param bucket A deque of size_t representing the indices of the samples in the bucket.
   * @return The Gini index for the bucket.
   */
  double computeCost(const std::deque<size_t> &bucket) const override;

  /**
   * @brief Calculates the Gini index and re-substitution error for a given bucket.
   *
   * @param bucket A deque of size_t representing the indices of the samples in the bucket.
   * @return A map with keys "gini" and "resub" containing the Gini index and re-substitution error, respectively.
   */
  std::map<std::string, double> calculateNodeStats(const std::deque<size_t> &bucket) const override;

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
   * @brief The Gini index of this node.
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
  ClassificationNode(Node* parent, std::vector<FeatureSpace>& featureSpaces, std::deque<size_t> bucket);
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
 */
void buildClassificationTree(Tree* tree, Node* parent, const std::deque<size_t> &subIndex);


/**
 * @brief Grows a classification tree from the given data.
 *
 * The tree is grown with the Gini index as split criterion and returned as an
 * object of class `isotonicTree`: a list with the node table, the order on the
 * leaves, the monotone features, the classes, the features and the settings.
 * The R documentation lives above the definition in classification_tree.cpp.
 *
 * @param X A DataFrame containing the feature data. Each column represents a feature.
 * @param y An IntegerVector containing the class labels. The length of this vector should match the number of rows in `X`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`. A `TRUE` value indicates that the corresponding feature should be constrained to be monotonic.
 * @param minLeafSize The minimum number of samples required in a leaf node.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List classificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &y,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t &minLeafSize,
    const bool verbose
);

#endif // CLASSIFICATION_TREE_H
