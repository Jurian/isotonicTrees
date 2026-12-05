#ifndef CLASSIFICATION_TREE_H
#define CLASSIFICATION_TREE_H

#include "class_defs.h"    // For class definitions like Node, FeatureSpace, etc.
#include "split_logic.h"   // For functions related to splitting logic
#include "utils.h"         // For utility functions like nodeColumns
#include "leaf_order.h"    // For the order on the leaves

class ClassificationEnv : public Env<INTSXP> {
public:
  /**
   * Count the observations of each class in a given bucket.
   *
   * @param bucket A deque of size_t representing the indices of the samples in the bucket.
   * @return The number of observations per class, in the order of the factor levels.
   */
  std::vector<size_t> classCounts(const std::deque<size_t> &bucket) const;

  /**
   * Calculate the Gini index for a given bucket.
   *
   * @param bucket A deque of size_t representing the indices of the samples in the bucket.
   * @return The Gini index for the bucket.
   */
  double computeCost(const std::deque<size_t> &bucket) const override;

  /**
   * Calculate the Gini index and re-substitution error for a given bucket.
   *
   * @param bucket A deque of size_t representing the indices of the samples in the bucket.
   * @return A map with keys "gini" and "resub" containing the Gini index and re-substitution error, respectively.
   */
  std::map<std::string, double> calculateNodeStats(const std::deque<size_t> &bucket) const override;

  using Env::Env;
};


/**
 * ClassificationNode is a specialized type of Node used for classification tasks.
 */
class ClassificationNode : public Node {
public:
  /**
   * The number of observations of each class in this node, in the order of the factor levels.
   */
  std::vector<size_t> classCounts;

  /**
   * The class allocated to this node, counted from 1.
   *
   * This is the smallest median of the class distribution in the node, which
   * minimizes the absolute error for ordered class labels.
   */
  size_t label;

  /**
   * The Gini index of this node.
   */
  double giniIndex;

  /**
   * The re-substitution error of this node.
   */
  double resubstitution;

  /**
   * Create a classification node and compute its class counts, label and impurity.
   *
   * @param parent Pointer to the parent node, or a null pointer for the root.
   * @param featureSpaces The feature space of this node.
   * @param bucket The row indices that belong to this node.
   */
  ClassificationNode(Node* parent, std::vector<FeatureSpace>& featureSpaces, std::deque<size_t> bucket);
};

/**
 * Build a classification tree recursively.
 *
 * @param tree Pointer to the Tree object.
 * @param parent Pointer to the node to split.
 * @param subIndex The row indices that belong to the node.
 */
void buildClassificationTree(Tree* tree, Node* parent, const std::deque<size_t> &subIndex);


/**
 * Grow a classification tree from the given data.
 *
 * The tree is grown with the Gini index as split criterion and returned as a
 * data frame with one row per node. The R documentation lives above the
 * definition in classification_tree.cpp.
 *
 * @param X A DataFrame containing the feature data. Each column represents a feature.
 * @param y An IntegerVector containing the class labels. The length of this vector should match the number of rows in `X`.
 * @param monotoneCols A LogicalVector indicating monotone constraints for each column in `X`. A `TRUE` value indicates that the corresponding feature should be constrained to be monotonic.
 * @param minLeafSize The minimum number of samples required in a leaf node.
 * @param verbose Whether the splits and leaves are printed while the tree is grown.
 * @return A data frame with one row per node.
 */
Rcpp::List classificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &y,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t &minLeafSize,
    const bool verbose
);

#endif // CLASSIFICATION_TREE_H
