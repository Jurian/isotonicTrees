// oblique_split.h
//
// What a split on a weighted sum of features needs besides the search itself,
// which is splitOblique() in split_logic.h: the columns that can take part, the
// weights, and the weighted sum of a row. The weights are never negative, so
// the sum never decreases when a feature increases. The header also declares
// growOblique(), which gives the R side access to trees with such splits. The
// implementation is in oblique_split.cpp.

#ifndef OBLIQUE_SPLIT_H
#define OBLIQUE_SPLIT_H

#include <vector>
#include <Rcpp.h>

/**
 * @brief The columns that can take part in an oblique split.
 *
 * These are the numeric and integer columns that are marked monotone. The
 * levels of an ordered factor have no distances, and a logical column has a
 * single split of its own, so both are left out.
 *
 * @param X The feature data.
 * @param monotoneCols Logical vector indicating which columns are monotone.
 * @return The positions of the columns, counted from 0.
 */
std::vector<size_t> obliqueColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols);

/**
 * @brief The values of some rows of a numeric or integer column.
 *
 * @param column The column, a numeric or integer vector.
 * @param rows The rows, counted from 0.
 * @return One number per given row.
 */
std::vector<double> numbersOf(const SEXP column, const std::vector<size_t> &rows);

/**
 * @brief The weights of an oblique split.
 *
 * The weights are the slopes of the least squares fit with slopes of zero or
 * more (nonNegativeSlopes()), divided by the largest of them. A weight whose
 * part of the sum is negligible, less than one part in a hundred million of
 * the largest part, is set to zero.
 *
 * @param columns The features, one vector per feature with one finite value per row.
 * @param response The response, one finite value per row.
 * @return One weight per feature. All are zero when no feature increases with the response.
 */
std::vector<double> obliqueDirection(const std::vector<std::vector<double>> &columns, const std::vector<double> &response);

/**
 * @brief The weighted sum of the features of one row.
 *
 * The growing and the prediction both call this one function, so that a
 * training row gets exactly the same sum in both.
 *
 * @param weights The weights.
 * @param values The values of the features of the row, in the order of the weights.
 * @return The weighted sum.
 */
double obliqueScore(const std::vector<double> &weights, const std::vector<double> &values);

/**
 * @brief Grows a tree that may split on a weighted sum of features.
 *
 * Gives the R side access to growClassificationTree() and
 * growRegressionTree() with oblique splits. It is not exported from the
 * package: such a tree can be printed and can predict, and it cannot be made
 * monotone or pruned yet.
 *
 * @param X The feature data.
 * @param y The response: a factor for a classification tree, or a numeric or integer vector for a regression tree.
 * @param monotoneCols Logical vector indicating which columns are monotone.
 * @param minLeafSize The minimum number of rows in a leaf.
 * @param rowsPerFeature The number of rows per feature that a node needs for an oblique split, a number above 0.
 * @param maxDepth The largest depth of a node, or `NULL` for no limit.
 * @param minImprovement The smallest improvement of a split as a share of the cost of the root.
 * @return A list of class `isotonicTree`. A tree with an oblique split has the column `splitWeights` in its node table and `NULL` as its `leafOrder`.
 */
Rcpp::List growOblique(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const double rowsPerFeature,
    const Rcpp::RObject &maxDepth,
    const double minImprovement
);

#endif // OBLIQUE_SPLIT_H
