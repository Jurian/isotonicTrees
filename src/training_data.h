// training_data.h
//
// What a tree is grown from: the data and the settings of a call. Both are
// checked when they are read, so the code that grows a tree can rely on them.
// Every function that grows a tree for the R side starts with a TrainingData
// and with readSettings(). The trees of a cross-validation share one
// TrainingData, whose columns are sorted once. The implementation is in
// training_data.cpp.

#ifndef TRAINING_DATA_H
#define TRAINING_DATA_H

#include <string>
#include <vector>
#include <Rcpp.h>

/**
 * @brief How the weights of an oblique split are computed: by least squares, by logistic regression, or by both, of which the better split is taken.
 */
enum class ObliqueMethod { BOTH, LEAST_SQUARES, LOGISTIC };

/**
 * @brief The settings that a tree is grown with.
 */
struct GrowSettings {

  /**
   * @brief The minimum number of rows in a leaf.
   */
  size_t minLeafSize = 1;

  /**
   * @brief The largest depth of a node, with the root at depth 0. Infinite for no limit.
   *
   * A node at this depth is not split.
   */
  double maxDepth = R_PosInf;

  /**
   * @brief The smallest improvement of a split as a share of the cost of the root, from 0 to 1.
   */
  double minImprovement = 0.0;

  /**
   * @brief The levels of the quantiles that a regression tree reports, in hundredths and in increasing order. Empty for the mean.
   */
  std::vector<int> percents;

  /**
   * @brief Whether the splits of a tree for quantiles are chosen on the pinball loss averaged over the levels.
   */
  bool pinballSplits = false;

  /**
   * @brief The number of rows per feature that a node needs for an oblique split. With 0 no oblique split is tried.
   */
  double obliqueRowsPerFeature = 0.0;

  /**
   * @brief How the weights of an oblique split are computed. A regression tree has least squares only, see settleObliqueMethod().
   */
  ObliqueMethod obliqueMethod = ObliqueMethod::BOTH;
  /**
   * @brief Whether the splits and leaves are printed while the tree is grown.
   */
  bool verbose = false;
};

/**
 * @brief Read and check the settings of a call from R.
 *
 * Stops with a clear message unless the minimum leaf size is a whole number
 * of at least 1, the largest depth is `NULL`, a whole number of at least 0 or
 * infinite, the smallest improvement is a number from 0 to 1, the quantiles
 * and the criterion pass quantilesPercents() and pinballCriterion()
 * (quantile_tree.h), and the choice of oblique splits is a logical value or
 * the result of obliqueOptions() (R/options.R).
 *
 * @param minLeafSize The minimum number of rows in a leaf.
 * @param maxDepth The largest depth of a node. `NULL` and infinity set no limit.
 * @param minImprovement The smallest improvement of a split.
 * @param quantiles `NULL` for a tree of means or labels, or the quantile levels of a regression tree.
 * @param criterion The split criterion: "squaredError" or "pinball".
 * @param oblique Whether oblique splits are tried: `NULL` or `FALSE` for no, `TRUE` for yes with 5 rows per feature and both methods, or the result of obliqueOptions().
 * @return The settings, without printing.
 */
GrowSettings readSettings(
    const double minLeafSize,
    const Rcpp::RObject &maxDepth = R_NilValue,
    const double minImprovement = 0.0,
    const Rcpp::RObject &quantiles = R_NilValue,
    const std::string &criterion = "squaredError",
    const Rcpp::RObject &oblique = R_NilValue);

/**
 * @brief Settles how a regression tree computes the weights of an oblique split.
 *
 * Logistic regression needs classes, so both methods become least squares
 * alone. Stops when only logistic regression was asked for.
 *
 * @param settings The settings of a regression tree, which are changed in place.
 */
void settleObliqueMethod(GrowSettings &settings);

/**
 * @brief The choice of oblique splits as the result of obliqueOptions(), for the tree object.
 *
 * @param settings The settings of a tree with oblique splits.
 * @return An R object of class `obliqueOptions`.
 */
Rcpp::List obliqueOptionsOf(const GrowSettings &settings);

/**
 * @brief Manages the ordering of columns in a dataset.
 *
 * The SortedColumns class stores the sorted indices of every ordered column of a dataset.
 */
class SortedColumns {
public:
  /**
   * @brief Per column the row indices in sorted order. Empty for a column without an order.
   */
  std::vector<std::vector<size_t>> columnOrderings;

  /**
   * @brief Per column the rank of every row. Empty for a column without an order.
   *
   * The rank of a row is its position in the sorted order of the column, so
   * `columnRanks[c][columnOrderings[c][k]]` equals `k`. Sorting a few rows by
   * their rank gives the same order as picking them from the sorted column.
   */
  std::vector<std::vector<size_t>> columnRanks;

  /**
   * @brief Computes the sorted orderings of the columns of a dataset.
   *
   * Real, integer and monotone factor columns are sorted. Unordered factors and
   * logical columns have no ordering and are skipped.
   *
   * @param X The DataFrame representing the feature matrix.
   * @param monotoneCols Logical vector indicating which columns are monotonic.
   */
  SortedColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols);

  /**
   * @brief Creates an object without columns.
   */
  SortedColumns() = default;
};

/**
 * @brief The features and the response that trees are grown on.
 */
class TrainingData {
public:
  /**
   * @brief The features, one column per feature.
   */
  const Rcpp::DataFrame X;

  /**
   * @brief Whether every feature is monotone.
   */
  const Rcpp::LogicalVector monotoneCols;

  /**
   * @brief Whether the response is numeric, which asks for a regression tree.
   */
  const bool regression;

  /**
   * @brief The response of a regression tree, one finite value per row. Empty for a classification tree.
   */
  Rcpp::NumericVector response;

  /**
   * @brief The class labels of a classification tree, a factor with one label per row. Empty for a regression tree.
   */
  Rcpp::IntegerVector labels;

  /**
   * @brief The classes of a classification tree in their order. Empty for a regression tree.
   */
  Rcpp::CharacterVector classes;

  /**
   * @brief The sorted orderings of the columns of `X`.
   */
  SortedColumns sortedColumns;

  /**
   * @brief Reads and checks the data, and sorts the columns.
   *
   * Stops with a clear message unless
   * - the response is a factor or a numeric or integer vector, without
   *   missing or infinite values and with one element per row,
   * - the square of the range of a numeric response can be told from zero,
   *   unless the response is constant,
   * - there is at least one row,
   * - `monotoneCols` holds one value without missing values per column,
   * - every feature has a name of its own and is a numeric, integer or
   *   logical vector or a factor, without missing values. A column of another
   *   class, such as a date, is refused, since the tree would treat it as a
   *   plain number while new data of that class could not be predicted. The
   *   level codes of a factor must lie within its levels,
   * - an unordered factor has fewer than 64 levels in the data when there are
   *   more than two classes. A split then tries every subset of the levels in
   *   a node, counted with a 64-bit number. With one or two classes the
   *   subsets are never enumerated.
   *
   * @param X The features.
   * @param y The response.
   * @param monotoneCols Whether every feature is monotone.
   */
  TrainingData(const Rcpp::DataFrame &X, const Rcpp::RObject &y, const Rcpp::LogicalVector &monotoneCols);

  /**
   * @brief All rows of the data.
   *
   * @return The row indices, counted from 0.
   */
  std::vector<size_t> allRows() const;
};

/**
 * @brief Whether an R object is a plain numeric or integer vector: no factor, date or other class.
 *
 * @param x The object.
 * @return True for such a vector.
 */
bool isPlainNumber(const SEXP x);

#endif // TRAINING_DATA_H
