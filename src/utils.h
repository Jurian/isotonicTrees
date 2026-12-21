// utils.h
//
// Declares the helper functions that every tree type shares: deriving the
// feature spaces of the children of a split node, describing the nodes of a
// tree as data frame columns, describing the features of a tree, and printing
// the feature space of a node. The functions work on the structures of
// class_defs.h. The implementation is in utils.cpp.

#ifndef UTILS_H
#define UTILS_H

#include <vector>
#include <algorithm>
#include <Rcpp.h>
#include "class_defs.h"

/**
 * @brief Print the feature space of a node.
 *
 * This function prints the feature space of a node, including the minimum and maximum
 * values for each feature in the node's feature space. If the feature space has
 * infinite bounds, this is also indicated in the output.
 *
 * @param node A pointer to the Node object whose feature space is to be printed.
 * @param colNames A CharacterVector containing the names of the columns/features.
 *
 * @examples
 * # Assuming a Node object and column names are available:
 * printFeatureSpace(node, CharacterVector::create("feature1", "feature2"));
 */
void printFeatureSpace(const Node* node, const Rcpp::CharacterVector &colNames);

/**
 * @brief Derive the feature spaces of the two children of a node from its split.
 *
 * Both children inherit the feature space of the parent. A split on an ordered
 * column moves the upper bound of the first child and the lower bound of the
 * second child to the split value. A split on an unordered factor divides the
 * levels that can occur between the two children. An oblique split leaves both
 * children with the bounds of the parent, which still hold for their rows but
 * do not describe their regions completely.
 *
 * @param parent The node that is split.
 * @param split The split that was chosen for the node.
 * @param X The feature data. It supplies the number of levels of factor columns.
 * @param left Receives the feature space of the first child.
 * @param right Receives the feature space of the second child.
 */
void childFeatureSpaces(
    const Node* parent,
    const SplitPoint &split,
    const Rcpp::DataFrame &X,
    std::vector<FeatureSpace> &left,
    std::vector<FeatureSpace> &right);

/**
 * @brief Describe the nodes of a tree as a list of columns, one element per node.
 *
 * The columns hold what every tree type has in common: the node and its
 * relatives, its size, its split and the bounds of its feature space. The
 * levels of an unordered factor split are stored twice: as text in
 * `splitLevels` for display, and as level codes in the list column
 * `splitCodes` for prediction. A tree type adds its own columns and turns the
 * list into a data frame with asDataFrame().
 *
 * A tree with at least one oblique split also has the list column
 * `splitWeights`, which holds the weights of such a split, named by feature,
 * and `NULL` for every other node. `splitVar` is missing for an oblique split,
 * and `splitValue` is the value of the weighted sum.
 *
 * @param tree The tree to describe.
 * @param X The feature data the tree was grown on. It supplies the column names and factor levels.
 * @return A named list of equally long vectors.
 */
Rcpp::List nodeColumns(const Tree* tree, const Rcpp::DataFrame &X);

/**
 * @brief Whether one of the nodes of a tree has an oblique split.
 *
 * @param tree The tree.
 * @return True when there is such a node.
 */
bool hasObliqueSplit(const Tree* tree);

/**
 * @brief Turn a named list of equally long vectors into a data frame.
 *
 * The column names are kept exactly as they are.
 *
 * @param columns The columns of the data frame.
 * @param nRows The number of rows.
 * @return The same list with the attributes of a data frame.
 */
Rcpp::List asDataFrame(Rcpp::List columns, const size_t nRows);

/**
 * @brief The end of a message about missing values: the number of rows and what to do.
 *
 * @param affected The number of rows with a value that cannot be used.
 * @param nRows The number of rows.
 * @param allMissing Whether all those values are missing. na.omit() keeps infinite values, so it is only advised when this holds.
 * @return Text such as "3 of 209 rows. Remove those rows first, ...".
 */
std::string affectedRows(const R_xlen_t affected, const R_xlen_t nRows, const bool allMissing);

/**
 * @brief Stop with a clear message when the features cannot be used to grow a tree.
 *
 * Every column must have a name of its own. It
 * must be a numeric, integer or logical vector or a factor, and
 * must be free of missing values. A column of another class, such as a date,
 * is refused, since the tree would treat it as a plain number while new data
 * of that class could not be predicted. The level codes of a factor must lie
 * within its levels. Every tree type calls this function before it reads the
 * data, so the split search can rely on these properties.
 *
 * @param X The feature data.
 */
void checkFeatures(const Rcpp::DataFrame &X);

/**
 * @brief Check the arguments that every tree type receives for growing a tree.
 *
 * Stops with a clear message unless there is one response per row, at least
 * one row, one value without missing values per column in `monotoneCols`, a
 * minimum leaf size that is a whole number of at least 1, and features that
 * pass checkFeatures(). The response itself is checked by the tree type.
 *
 * @param X The feature data.
 * @param nResponses The number of elements of the response.
 * @param monotoneCols Logical vector indicating which columns are monotone.
 * @param minLeafSize The minimum leaf size as it was passed from R.
 * @return The minimum leaf size as a whole number.
 */
size_t checkGrowArguments(
    const Rcpp::DataFrame &X,
    const R_xlen_t nResponses,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize);

/**
 * @brief Check the rules that stop the growing of a tree early.
 *
 * Stops with a clear message unless the largest depth is `NULL`, a whole
 * number of at least 0 or infinite, and the smallest improvement is a number
 * from 0 to 1.
 *
 * @param maxDepth The largest depth of a node, with the root at depth 0, as it was passed from R. `NULL` and infinity set no limit.
 * @param minImprovement The smallest improvement of a split, as a share of the cost of the root.
 * @return The largest depth as a number, which is infinite when there is no limit.
 */
double checkStoppingRules(const Rcpp::RObject &maxDepth, const double minImprovement);

/**
 * @brief Describe the features a tree was grown on.
 *
 * The description travels with the tree to the R side, so that the tree knows
 * the type and the factor levels of every feature without the data.
 *
 * @param X The feature data the tree was grown on.
 * @return A list with one element per feature, named after the feature. Every
 *   element is a list with `type` ("numeric", "integer", "logical", "factor"
 *   or "ordered") and `levels`, the levels of a factor and `NULL` for every
 *   other type. "ordered" marks a factor of class `ordered`, whose levels
 *   carry a declared order.
 */
Rcpp::List featureInfo(const Rcpp::DataFrame &X);

#endif // UTILS_H
