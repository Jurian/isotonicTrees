// tree_growing.cpp
//
// Chooses the tree type that belongs to the response of the data. The growing
// itself is a template in tree_growing.h.

#include "tree_growing.h"
#include "classification_tree.h"
#include "regression_tree.h"

Rcpp::List growTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings) {
  return data.regression ? growRegressionTree(data, rows, settings) : growClassificationTree(data, rows, settings);
}
