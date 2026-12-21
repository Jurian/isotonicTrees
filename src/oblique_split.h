// oblique_split.h
//
// What a split on a weighted sum of features needs besides the search itself,
// which is splitOblique() in split_logic.h: the columns that can take part, the
// weights, and the weighted sum of a row. The weights are never negative, so
// the sum never decreases when a feature increases. A tree gets such splits
// when GrowSettings::obliqueRowsPerFeature is above zero, whatever its leaves
// predict. The implementation is in oblique_split.cpp.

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

#endif // OBLIQUE_SPLIT_H
