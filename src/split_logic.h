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
// returns it only when that cost lies below the cost of the node itself. A
// node without any cost is not searched.
//
// splitColumn() picks the search that matches the column type. A real or
// integer column is walked in ascending order, using the row order that was
// computed once per tree, and a split is tried between every two neighbouring
// rows with different values. A factor that is marked monotone is treated as
// ordinal and searched like an integer column on its level codes. Any other
// factor is unordered: its class counts per level are computed once per node,
// and only the levels that occur in the node take part. With two classes the
// best subset is found exactly among m - 1 splits along the levels sorted by
// their share of the first class. With more classes every subset of the m
// levels is tried, 2^(m-1) - 1 in all, in Gray-code order so that each costs
// only an update of the class counts. That work still grows exponentially
// with the number of levels. A level that is absent from the node goes to the
// right child. A logical column has a single split, with FALSE on the left.
//
// The longer loops call Rcpp::checkUserInterrupt() at regular intervals.

#ifndef SPLIT_LOGIC_H
#define SPLIT_LOGIC_H

#include <optional>
#include <algorithm>
#include <cstdint>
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
 * @brief Finds the best split of an unordered factor column.
 *
 * The class counts of every level are computed once for the node, and only
 * the m levels that occur in the node take part. With two classes, the best
 * subset is found exactly among the m - 1 splits along the levels sorted by
 * their share of the first class. With more classes, all 2^(m-1) - 1 subsets
 * are tried in Gray-code order, each at the cost of an update of the class
 * counts. The left side of the returned split holds at most half of the
 * present levels, and a level that is absent from the node goes to the right.
 * The search is exact in both cases. With more than two classes it needs
 * fewer than 64 present levels, which classificationTree() checks before the
 * tree is grown.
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
  const size_t nClasses = env->nClasses;
  const Rcpp::IntegerVector &x = env->X[i];
  const Rcpp::CharacterVector levels = x.attr("levels");
  const size_t nLevels = levels.length();

  // The class counts of every level in the node, from one pass over its rows
  std::vector<std::vector<size_t>> levelCounts(nLevels, std::vector<size_t>(nClasses, 0));
  std::vector<size_t> levelSize(nLevels, 0);
  for (const size_t row : subIndex) {
    const size_t level = x[row] - 1;
    levelCounts[level][env->y[row] - 1]++;
    levelSize[level]++;
  }

  // Only the levels that occur in the node take part. A level that is absent
  // from the node goes to the right child.
  std::vector<size_t> present;
  for (size_t level = 0; level < nLevels; level++) {
    if (levelSize[level] > 0) present.push_back(level);
  }
  const size_t m = present.size();
  if (m < 2) return std::nullopt;

  std::vector<size_t> totalCounts(nClasses, 0);
  for (const size_t level : present) {
    for (size_t c = 0; c < nClasses; c++) totalCounts[c] += levelCounts[level][c];
  }

  // The cost of the split with the given class counts on the left side
  std::vector<size_t> rightCounts(nClasses, 0);
  auto splitCost = [&](const std::vector<size_t> &leftCounts, const size_t leftSize) {
    for (size_t c = 0; c < nClasses; c++) rightCounts[c] = totalCounts[c] - leftCounts[c];
    const double leftShare = leftSize / static_cast<double>(n);
    return leftShare * env->costOfCounts(leftCounts) + (1.0 - leftShare) * env->costOfCounts(rightCounts);
  };

  // The best left side found, as a mark per present level
  std::vector<bool> bestLeft;
  double bestCost = 0.0;
  std::vector<size_t> leftCounts(nClasses, 0);

  if (nClasses == 2) {

    // With two classes the impurity is the Gini index, and the best subset is
    // one of the m - 1 splits along the levels sorted by their share of the
    // first class (Breiman et al., 1984, theorem 4.5)
    std::vector<size_t> order(m);
    for (size_t j = 0; j < m; j++) order[j] = j;
    std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
      const std::vector<size_t> &countsA = levelCounts[present[a]];
      const std::vector<size_t> &countsB = levelCounts[present[b]];
      return countsA[0] * levelSize[present[b]] < countsB[0] * levelSize[present[a]];
    });

    size_t leftSize = 0;
    std::vector<bool> left(m, false);
    for (size_t j = 0; j + 1 < m; j++) {
      const size_t level = present[order[j]];
      left[order[j]] = true;
      leftSize += levelSize[level];
      for (size_t c = 0; c < nClasses; c++) leftCounts[c] += levelCounts[level][c];

      if (leftSize >= env->minLeafSize && n - leftSize >= env->minLeafSize) {
        const double cost = splitCost(leftCounts, leftSize);
        if (bestLeft.empty() || cost < bestCost) {
          bestCost = cost;
          bestLeft = left;
        }
      }
    }

  } else {

    // With more than two classes every subset is tried. The last present
    // level stays on the right, so that a subset and its complement are not
    // both tried. The subsets of the other levels are visited in Gray-code
    // order: each step moves one level from one side to the other, so the
    // class counts of the left side are updated without a pass over the rows.
    // The subsets are counted with a 64-bit number, which classificationTree()
    // guarantees by refusing a factor with 64 or more levels before growing.
    const uint64_t nSubsets = (static_cast<uint64_t>(1) << (m - 1)) - 1;

    size_t leftSize = 0;
    std::vector<bool> left(m, false);
    for (uint64_t step = 1; step <= nSubsets; step++) {
      if ((step & 4095) == 0) Rcpp::checkUserInterrupt();

      // The level that moves is the lowest set bit of the step number
      size_t moved = 0;
      while (((step >> moved) & 1) == 0) moved++;

      const size_t level = present[moved];
      left[moved] = !left[moved];
      if (left[moved]) {
        leftSize += levelSize[level];
        for (size_t c = 0; c < nClasses; c++) leftCounts[c] += levelCounts[level][c];
      } else {
        leftSize -= levelSize[level];
        for (size_t c = 0; c < nClasses; c++) leftCounts[c] -= levelCounts[level][c];
      }

      if (leftSize >= env->minLeafSize && n - leftSize >= env->minLeafSize) {
        const double cost = splitCost(leftCounts, leftSize);
        if (bestLeft.empty() || cost < bestCost) {
          bestCost = cost;
          bestLeft = left;
        }
      }
    }
  }

  if (bestLeft.empty()) return std::nullopt;

  // For readability, the left side holds at most half of the present levels
  size_t onLeft = 0;
  for (const bool side : bestLeft) onLeft += side;
  if (2 * onLeft > m) bestLeft.flip();

  std::vector<bool> isLeft(nLevels, false);
  std::vector<size_t> leftLevels;
  for (size_t j = 0; j < m; j++) {
    if (bestLeft[j]) {
      isLeft[present[j]] = true;
      leftLevels.push_back(present[j]);
    }
  }

  // The rows are divided into the two children once, for the best subset
  std::deque<size_t> bucket1, bucket2;
  for (const size_t row : subIndex) {
    if (isLeft[x[row] - 1]) {
      bucket1.push_back(row);
    } else {
      bucket2.push_back(row);
    }
  }

  SplitPoint splitPoint(SplitPoint::Type::FACTOR);
  splitPoint.setSplit(bestCost, leftLevels, bucket1, bucket2);
  return splitPoint;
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
    // checkFeatures() refuses such a column before the tree is grown
    Rcpp::stop("A feature must be numeric, integer, logical or a factor.");
  }
}

template<int RTYPE>
std::optional<SplitPoint> findBestSplit(const Env<RTYPE>* env, const std::deque<size_t> &subIndex) {
  std::optional<SplitPoint> bestSplitPoint;  // Use std::optional to handle the absence of a valid split

  // A split is kept only when it lowers the cost of the node itself by more
  // than the margin. A node whose cost is within the margin of zero cannot be
  // improved, so its columns are not searched at all.
  const double margin = 1e-12;
  const double nodeCost = env->computeCost(subIndex);

  if (nodeCost > margin) {
    for (int i = 0; i < env->X.ncol(); i++) {
      std::optional<SplitPoint> splitPoint = splitColumn(env, subIndex, i);

      if (splitPoint.has_value()) {
        if (!bestSplitPoint.has_value() || splitPoint->cost < bestSplitPoint->cost) {
          bestSplitPoint = splitPoint;
          bestSplitPoint->colIndex = i;
        }
      }
    }

    if (bestSplitPoint.has_value() && !(bestSplitPoint->cost < nodeCost - margin)) {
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
