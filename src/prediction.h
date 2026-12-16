// prediction.h
//
// Prediction with a finished tree. The functions work on the tree object of
// the R side, so they serve every tree type and need no Tree or Node objects.
// goesLeft() holds the rule that sends a value to one of the two children of
// a split on an ordered feature. leafRowsOf() sends some rows of a data set
// down the node table, and predictLeaves() sends all rows of new data. The implementation is in prediction.cpp.

#ifndef PREDICTION_H
#define PREDICTION_H

#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include <Rcpp.h>

/**
 * @brief Decide whether a value goes to the first child of a split on an ordered feature.
 *
 * The grower puts a split value halfway between two neighbouring values of
 * the feature, and the rows with the smaller value form the first child. A
 * value below the split value therefore goes to the first child, and a value
 * equal to the split value goes to the second child. Factors that are treated
 * as ordered are compared by their level codes and logical values as 0 and 1.
 *
 * @param value The value of the feature.
 * @param splitValue The split value of the node.
 * @return Whether the value belongs to the first (left) child.
 */
inline bool goesLeft(const double value, const double splitValue) {
  return value < splitValue;
}

/**
 * @brief Find the leaf that some rows of a data set fall in.
 *
 * The function reads the columns of the node table in place. Per call it
 * looks up the column and the children of every node once, and then walks
 * every given row from the root to a leaf. It creates no Tree or Node objects.
 *
 * A split on an ordered feature is decided by goesLeft(). A split on an
 * unordered factor sends a row to the first child when its level code is
 * listed in `splitCodes`. A node with weights in `splitWeights` has an
 * oblique split, which applies goesLeft() to the weighted sum of its features
 * (obliqueScore()).
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   elements `nodes` and `features`.
 * @param newdata A list with one vector per feature of the tree, in the order
 *   of `features`. A factor must have the levels the tree was grown with. The
 *   vectors must be free of missing values. The data a tree was grown on has
 *   this form.
 * @param rows The rows of the data to send down the tree, counted from 0.
 * @return Per given row the row of the node table, counted from 0, of its
 *   leaf.
 */
std::vector<int> leafRowsOf(const Rcpp::List &tree, const Rcpp::List &newdata, const std::vector<size_t> &rows);

/**
 * @brief Find the leaf that every row of new data falls in.
 *
 * Sends all rows down the tree with leafRowsOf().
 *
 * @param tree A tree object of class `isotonicTree`. The function uses its
 *   elements `nodes` and `features`.
 * @param newdata A list with one vector per feature of the tree, in the order
 *   of `features`. A factor must have the levels the tree was grown with. The
 *   vectors must be free of missing values. predict.isotonicTree() on the R
 *   side prepares the data in this form.
 * @param nRows The number of rows of the new data.
 * @return The node number of the leaf of every row.
 */
Rcpp::IntegerVector predictLeaves(const Rcpp::List &tree, const Rcpp::List &newdata, const int nRows);

#endif // PREDICTION_H
