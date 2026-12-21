// nonnegative_least_squares.h
//
// Least squares with slopes of zero or more, which gives the direction of an
// oblique split (split_logic.h). The implementation is in
// nonnegative_least_squares.cpp.

#ifndef NONNEGATIVE_LEAST_SQUARES_H
#define NONNEGATIVE_LEAST_SQUARES_H

#include <vector>
#include <Rcpp.h>

/**
 * @brief Solve a least squares problem with slopes of zero or more from its sums of products.
 *
 * Finds the b that minimizes b'Gb / 2 - c'b under b >= 0, by the active set
 * method of Lawson and Hanson (1974). A feature that is a linear combination
 * of the features with a positive slope is left at zero.
 *
 * @param gram The matrix G of sums of products of the features, p times p and symmetric, stored row by row. The features must be scaled so that its diagonal holds ones, or zeros for a constant feature.
 * @param cross The vector c of sums of products of every feature with the response, which must be scaled likewise.
 * @return The p slopes.
 */
std::vector<double> solveNonNegative(const std::vector<double> &gram, const std::vector<double> &cross);

/**
 * @brief The slopes of the least squares fit with an intercept and slopes of zero or more.
 *
 * The features and the response are centred and scaled first, so that the
 * result does not depend on their units, and the slopes are turned back to
 * the units of the data.
 *
 * @param columns The features, one vector per feature with one finite value per row.
 * @param response The response, one finite value per row.
 * @return One slope per feature, all zero when no feature increases with the response.
 */
std::vector<double> nonNegativeSlopes(const std::vector<std::vector<double>> &columns, const std::vector<double> &response);

/**
 * @brief Centre a vector and scale it to a sum of squares of one.
 *
 * @param values The vector, which is changed in place. A constant vector becomes zero.
 * @return The factor that the centred values were divided by, or 0 for a constant vector.
 */
double standardize(std::vector<double> &values);

/**
 * @brief The sum of the products of two vectors of the same length.
 */
double sumOfProducts(const std::vector<double> &a, const std::vector<double> &b);

/**
 * @brief The columns of a matrix.
 *
 * @param X The matrix.
 * @return One vector per column.
 */
std::vector<std::vector<double>> columnsOf(const Rcpp::NumericMatrix &X);

/**
 * @brief Gives the R side access to nonNegativeSlopes(), for the tests.
 *
 * @param X A matrix with one column per feature.
 * @param y The response, one value per row of `X`.
 * @return One slope per column of `X`.
 */
Rcpp::NumericVector nonNegativeFit(const Rcpp::NumericMatrix &X, const Rcpp::NumericVector &y);

#endif // NONNEGATIVE_LEAST_SQUARES_H
