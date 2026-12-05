// prediction.h
//
// Prediction with a finished tree. The functions work on the tree object of
// the R side, so they serve every tree type and need no Tree or Node objects.
// goesLeft() holds the rule that sends a value to one of the two children of
// a split on an ordered feature. predictLeaves() sends rows of new data down
// the node table. The implementation is in prediction.cpp.

#ifndef PREDICTION_H
#define PREDICTION_H

#include <algorithm>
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
 * @brief Find the leaf that every row of new data falls in.
 *
 * The function reads the columns of the node table in place. Per call it
 * looks up the column and the children of every node once, and then walks
 * every row from the root to a leaf. It creates no Tree or Node objects.
 *
 * A split on an ordered feature is decided by goesLeft(). A split on an
 * unordered factor sends a row to the first child when its level code is
 * listed in `splitCodes`.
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
