// tree_growing.cpp
//
// Grows the nodes of a tree. growNodes() creates the root and passes it to
// buildTree(), which asks findBestSplit() (split_logic.h) for the best
// improving split, derives the feature spaces of the two children and recurses
// into them. A node without an improving split becomes a leaf.
//
// growTree() chooses the tree type that belongs to the response of the data.

#include <optional>
#include <vector>
#include "tree_growing.h"
#include "classification_tree.h"
#include "oblique_split.h"
#include "regression_tree.h"
#include "split_logic.h"
#include "utils.h"

/**
 * @brief Splits a node and the nodes below it.
 *
 * @param env The environment of the tree.
 * @param tree The tree, which receives the new nodes.
 * @param parent Pointer to the node to split.
 * @param subIndex The row indices that belong to the node.
 * @param depth The depth of the node, with the root at depth 0. A node at the largest depth of the settings becomes a leaf.
 */
static void buildTree(Env &env, Tree &tree, Node* parent, const std::vector<size_t> &subIndex, const size_t depth) {

  // Every node created so far is owned by the tree, so an interrupt here frees them all
  Rcpp::checkUserInterrupt();

  std::optional<SplitPoint> bestSplit;

  // A node is split only when both children can reach the minimum leaf size
  // and the node lies above the largest depth
  if (subIndex.size() >= env.settings.minLeafSize * 2 && static_cast<double>(depth) < env.settings.maxDepth) {
    env.prepareNode(subIndex);
    bestSplit = findBestSplit(&env, subIndex);
  }

  if (!bestSplit.has_value()) {
    parent->isLeaf = true;

    if (env.settings.verbose) {
      Rcpp::Rcout << "Leaf of size " << parent->size << std::endl;
      printFeatureSpace(parent, env.data.X.names());
      Rcpp::Rcout << std::endl;
    }
    return;
  }

  parent->split = *bestSplit;

  std::vector<FeatureSpace> leftDomains;
  std::vector<FeatureSpace> rightDomains;
  childFeatureSpaces(parent, *bestSplit, leftDomains, rightDomains);

  parent->child1 = tree.addNode(env.createNode(parent, leftDomains, bestSplit->bucket1));
  buildTree(env, tree, parent->child1, bestSplit->bucket1, depth + 1);

  parent->child2 = tree.addNode(env.createNode(parent, rightDomains, bestSplit->bucket2));
  buildTree(env, tree, parent->child2, bestSplit->bucket2, depth + 1);
}

void growNodes(Env &env, Tree &tree, const std::vector<size_t> &rows) {

  // The required gain of a split is a share of the cost of the root over all
  // rows of the tree
  env.prepareNode(rows);
  env.requiredGain = env.settings.minImprovement * env.computeCost(rows) * static_cast<double>(rows.size());
  if (env.settings.obliqueRowsPerFeature > 0.0) {
    env.obliqueCols = obliqueColumns(env.data.X, env.data.monotoneCols);
  }

  std::vector<FeatureSpace> featureSpaces(env.data.X.ncol());
  Node* root = tree.addNode(env.createNode(nullptr, featureSpaces, rows));
  buildTree(env, tree, root, rows, 0);
}

Rcpp::List growTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings) {
  return data.regression ? growRegressionTree(data, rows, settings) : growClassificationTree(data, rows, settings);
}
