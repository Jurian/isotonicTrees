// split_logic.h
//
// The search for the best split of a node. All functions are templates on the
// R type of the response, so the declarations and the definitions are both in
// this header and split_logic.cpp is empty. A tree type calls findBestSplit()
// with its own Env, which supplies the cost of a set of rows.
//
// The cost of a split is the average of the costs of its two children,
// weighted by their sizes. A split is a candidate only when both children
// hold at least the minimum leaf size. findBestSplit() asks splitColumn() for
// the best candidate of every column, keeps the one with the lowest cost and
// returns it only when that cost lies below the cost of the node itself.
//
// splitColumn() picks the search that matches the column type. A real or
// integer column is walked in ascending order, using the row order that was
// computed once per tree, and a split is tried between every two neighbouring
// rows with different values. A factor that is marked monotone is treated as
// ordinal and searched like an integer column on its level codes. Any other
// factor is unordered: every subset of up to half its levels is tried as the
// left side, so the work grows exponentially with the number of levels. A
// logical column has a single split, with FALSE on the left.
//
// The longer loops call Rcpp::checkUserInterrupt() at regular intervals.

#ifndef SPLIT_LOGIC_H
#define SPLIT_LOGIC_H

#include <optional>
#include <algorithm>
#include <deque>
#include <set>
#include <string>
#include <vector>
#include "class_defs.h"

/**
 * @brief Splits a column with real values and evaluates the cost of the split.
 *
 * This function iterates through possible split points in a column of real values, computing the
 * cost of each split and returning the best split point.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnReal(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with logical values and evaluates the cost of the split.
 *
 * This function evaluates a split based on logical values in a column and computes the associated cost.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnLogical(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with factor values and evaluates the cost of the split.
 *
 * This function iterates through possible splits in a factor column, considering all combinations of factor levels.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnFactor(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with integer values and evaluates the cost of the split.
 *
 * This function evaluates potential split points in a column of integer values and computes the associated cost.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnInteger(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with ordinal values and evaluates the cost of the split.
 *
 * This function is a specialized version for ordinal data, similar to integer splitting but accounting for ordinality.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnOrdinal(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i);

/**
 * @brief Finds the best split of a single column.
 *
 * This function calls the split function that matches the type of the column: real, integer,
 * logical, ordinal (a factor marked monotone) or unordered factor.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template<int RTYPE>
std::optional<SplitPoint> splitColumn(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i);

/**
 * @brief Finds the best split across all columns for a given subset of data.
 *
 * This function evaluates potential splits for each column and returns the best split point across all columns.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A deque of indices representing the subset of data to consider for splitting.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template<int RTYPE>
std::optional<SplitPoint> findBestSplit(const Env<RTYPE>* env, const std::deque<size_t> &subIndex);


// ---------------------------------------------------------------------------
// Template definitions
// ---------------------------------------------------------------------------

/**
 * @brief Returns the rows of a node in ascending order of one column.
 *
 * The ordering of the whole column is computed once per tree. This function
 * keeps the rows that belong to the node and preserves that ordering.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex The row indices that belong to the node.
 * @param i The index of the column that determines the order.
 * @return The row indices of the node, sorted by their value in column i.
 */
template <int RTYPE>
std::deque<size_t> sortedSubset(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {

  const std::vector<size_t> sorted_index = env->sortedColumns.getOrdering(i);
  std::vector<bool> inNode(sorted_index.size(), false);

  for (size_t row : subIndex) {
    inNode[row] = true;
  }

  std::deque<size_t> ordered;
  for (size_t row : sorted_index) {
    if (inNode[row]) ordered.push_back(row);
  }

  return ordered;
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnReal(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {

  const size_t n = subIndex.size();
  const Rcpp::NumericVector &x = env->X[i];
  const std::deque<size_t> ordered = sortedSubset(env, subIndex, i);

  // The lower bucket collects the rows below the split, the upper bucket keeps the rest
  std::deque<size_t> lower, upper(ordered);

  std::optional<SplitPoint> bestSplitPoint;
  SplitPoint splitPoint(SplitPoint::Type::REAL);
  double v1, v2; // Values at cursors 1 and 2

  for (size_t j = 0; j + 1 < n; j++) {

    // Every candidate split costs a pass over the node, so a large node needs its own interrupt points
    if ((j & 1023) == 0) Rcpp::checkUserInterrupt();

    v1 = x[ordered[j]];
    v2 = x[ordered[j + 1]];

    lower.push_back(upper.front());
    upper.pop_front();

    if (v1 < v2 && lower.size() >= env->minLeafSize && upper.size() >= env->minLeafSize) {

      double c1 = env->computeCost(lower);
      double c2 = env->computeCost(upper);
      double cost = (c1 * (lower.size() / static_cast<double>(n))) + (c2 * (upper.size() / static_cast<double>(n)));

      // Use std::optional's has_value to check if we need to update the best split point
      if (!bestSplitPoint.has_value() || cost < bestSplitPoint->cost) {
        splitPoint.setSplit(cost, v1, v2, lower, upper);
        bestSplitPoint = splitPoint;  // Update the bestSplitPoint
      }
    }
  }

  return bestSplitPoint;  // Return the optional containing the best split point, or empty if no valid split
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnLogical(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {

  const size_t n = subIndex.size();
  const Rcpp::LogicalVector &x = env->X[i];
  std::optional<SplitPoint> bestSplitPoint;  // Use std::optional to handle the best split point
  SplitPoint splitPoint(SplitPoint::Type::LOGICAL);

  // FALSE orders below TRUE, so the FALSE rows form the lower bucket
  std::deque<size_t> lower, upper;

  for (size_t j = 0; j < n; j++) {
    const size_t row = subIndex[j];
    if (x[row]) {
      upper.push_back(row);
    } else {
      lower.push_back(row);
    }
  }

  if (lower.size() >= env->minLeafSize && upper.size() >= env->minLeafSize) {

    double c1 = env->computeCost(lower);
    double c2 = env->computeCost(upper);
    double cost = (c1 * (lower.size() / static_cast<double>(n))) + (c2 * (upper.size() / static_cast<double>(n)));

    // The split value 0.5 lies between FALSE (0) and TRUE (1)
    splitPoint.setSplit(cost, 0.0, 1.0, lower, upper);
    bestSplitPoint = splitPoint;  // Update the bestSplitPoint
  }

  return bestSplitPoint;
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnFactor(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {

  const size_t n = subIndex.size();
  const Rcpp::IntegerVector &x = env->X[i];
  const Rcpp::CharacterVector levels = x.attr("levels");
  const size_t nLevels = levels.length();

  std::optional<SplitPoint> bestSplitPoint;  // Use std::optional to handle the best split point
  SplitPoint splitPoint(SplitPoint::Type::FACTOR);

  // The number of combinations grows exponentially with the number of levels
  size_t combination = 0;

  // Subsets of up to half the levels cover every two-way partition, since the
  // complement of a subset forms the other side of the split
  for (size_t k = 1; k <= nLevels / 2; k++) {

    // Test all combinations of levels
    std::string bitmask(k, 1);
    bitmask.resize(nLevels, 0);

    // Loop through each combination
    do {
      if ((combination++ & 255) == 0) Rcpp::checkUserInterrupt();

      std::deque<size_t> bucket1, bucket2;
      std::set<size_t> permutation;

      for (size_t j = 0; j < n; j++) {
        const size_t row = subIndex[j];
        size_t level = x[row] - 1;

        // If level of row is in current combination
        if (bitmask[level]) {
          bucket1.push_back(row);
          permutation.insert(level);
        } else {
          bucket2.push_back(row);
        }
      }

      if (bucket1.size() >= env->minLeafSize && bucket2.size() >= env->minLeafSize) {

        double c1 = env->computeCost(bucket1);
        double c2 = env->computeCost(bucket2);
        double cost = (c1 * (bucket1.size() / static_cast<double>(n))) + (c2 * (bucket2.size() / static_cast<double>(n)));

        if (!bestSplitPoint.has_value() || cost < bestSplitPoint->cost) {
          splitPoint.setSplit(cost, std::vector<size_t>(permutation.begin(), permutation.end()), bucket1, bucket2);
          bestSplitPoint = splitPoint;  // Update the bestSplitPoint
        }
      }
    } while (std::prev_permutation(bitmask.begin(), bitmask.end()));

  }

  return bestSplitPoint;
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnInteger(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {

  const size_t n = subIndex.size();
  const Rcpp::IntegerVector &x = env->X[i];
  const std::deque<size_t> ordered = sortedSubset(env, subIndex, i);

  // The lower bucket collects the rows below the split, the upper bucket keeps the rest
  std::deque<size_t> lower, upper(ordered);

  int v1, v2; // Values at cursors 1 and 2
  std::optional<SplitPoint> bestSplitPoint;  // Use std::optional to handle the best split point
  SplitPoint splitPoint(SplitPoint::Type::INTEGER);

  for (size_t j = 0; j + 1 < n; j++) {

    // Every candidate split costs a pass over the node, so a large node needs its own interrupt points
    if ((j & 1023) == 0) Rcpp::checkUserInterrupt();

    v1 = x[ordered[j]];
    v2 = x[ordered[j + 1]];

    lower.push_back(upper.front());
    upper.pop_front();

    if (v1 < v2 && lower.size() >= env->minLeafSize && upper.size() >= env->minLeafSize) {

      double c1 = env->computeCost(lower);
      double c2 = env->computeCost(upper);
      double cost = (c1 * (lower.size() / static_cast<double>(n))) + (c2 * (upper.size() / static_cast<double>(n)));

      if (!bestSplitPoint.has_value() || cost < bestSplitPoint->cost) {
        splitPoint.setSplit(cost, v1, v2, lower, upper);
        bestSplitPoint = splitPoint;  // Update the bestSplitPoint
      }
    }
  }

  return bestSplitPoint;
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnOrdinal(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {
  return splitColumnInteger(env, subIndex, i);
}

// Function to split a column based on its type
template<int RTYPE>
std::optional<SplitPoint> splitColumn(const Env<RTYPE>* env, const std::deque<size_t> &subIndex, const size_t i) {
  switch (TYPEOF(env->X[i])) {
  case REALSXP:
    return splitColumnReal(env, subIndex, i);
  case INTSXP:
    if (Rf_isFactor(env->X[i])) {
      if (env->monotoneCols[i]) return splitColumnOrdinal(env, subIndex, i);
      else return splitColumnFactor(env, subIndex, i);
    } else {
      return splitColumnInteger(env, subIndex, i);
    }
  case LGLSXP:
    return splitColumnLogical(env, subIndex, i);
  default:
    ::Rf_error("c++ exception: unknown column type");
  }
}

template<int RTYPE>
std::optional<SplitPoint> findBestSplit(const Env<RTYPE>* env, const std::deque<size_t> &subIndex) {
  std::optional<SplitPoint> bestSplitPoint;  // Use std::optional to handle the absence of a valid split

  for (int i = 0; i < env->X.ncol(); i++) {
    std::optional<SplitPoint> splitPoint = splitColumn(env, subIndex, i);

    if (splitPoint.has_value()) {
      if (!bestSplitPoint.has_value() || splitPoint->cost < bestSplitPoint->cost) {
        bestSplitPoint = splitPoint;
        bestSplitPoint->colIndex = i;
      }
    }
  }

  // A split is kept only when it lowers the cost of the node itself
  if (bestSplitPoint.has_value()) {
    const double nodeCost = env->computeCost(subIndex);
    if (!(bestSplitPoint->cost < nodeCost - 1e-12)) {
      bestSplitPoint.reset();
    }
  }

  if (env->verbose) {
    if (bestSplitPoint.has_value()) {
      Rcpp::Rcout << "Best split for subset size " << subIndex.size() << ", column " << bestSplitPoint->colIndex
            << ", left size: " << bestSplitPoint->leftSize
            << ", right size: " << bestSplitPoint->rightSize
            << ", cost: " << bestSplitPoint->cost << std::endl;
    } else {
      Rcpp::Rcout << "No improving split found with minimum leaf size " << env->minLeafSize << std::endl;
    }
  }

  return bestSplitPoint;  // Return the optional, which can be checked for validity
}


#endif // SPLIT_LOGIC_H
