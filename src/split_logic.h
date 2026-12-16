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
// the best candidate of every column, keeps the one with the lowest cost (a
// candidate replaces the best one only when it is lower by Env::tieMargin()) and
// returns it only when that cost lies below the cost of the node itself. A
// node without any cost is not searched.
//
// splitColumn() picks the search that matches the column type. A real or
// integer column is walked in ascending order, using the row order that was
// computed once per tree, and a split is tried between every two neighbouring
// rows with different values. The summaries of the two sides (see Env in
// class_defs.h) are updated one row at a time, so a column costs one pass
// over the rows of the node. A factor that is marked monotone is treated as
// ordinal and searched like an integer column on its level codes. Any other
// factor is unordered: the summary of each level is computed once per node,
// and only the levels that occur in the node take part. With two classes, or
// with a numeric response, the best subset is found among m - 1 splits along
// the levels sorted by a key that the tree type supplies: the share of the
// first class, or the mean response. Otherwise every subset of the m
// levels is tried, 2^(m-1) - 1 in all, in Gray-code order so that each costs
// only an update of the summary. That work still grows exponentially
// with the number of levels. A level that is absent from the node goes to the
// right child. A logical column has a single split, with FALSE on the left.
//
// When the Env asks for it, splitOblique() adds one candidate per node: a split
// on a weighted sum of the monotone numeric columns, with weights of zero or
// more (oblique_split.h). The sum is searched like a numeric column. The split
// replaces the best split on a single column only when its cost is lower by
// more than rounding can explain.
//
// The longer loops call Rcpp::checkUserInterrupt() at regular intervals.

#ifndef SPLIT_LOGIC_H
#define SPLIT_LOGIC_H

#include <optional>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>
#include "class_defs.h"
#include "oblique_split.h"

/**
 * @brief Splits a column with real values and evaluates the cost of the split.
 *
 * This function iterates through possible split points in a column of real values, computing the
 * cost of each split and returning the best split point.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnReal(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with logical values and evaluates the cost of the split.
 *
 * This function evaluates a split based on logical values in a column and computes the associated cost.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnLogical(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i);

/**
 * @brief Finds the best split of an unordered factor column.
 *
 * The summary of every level is computed once for the node, and only the m
 * levels that occur in the node take part. When the tree type has an order on
 * the levels (Env::hasLevelOrder(): two classes, or a numeric response), the
 * best subset is found among the m - 1 splits along the levels sorted by
 * Env::levelKey(). Otherwise all 2^(m-1) - 1 subsets are tried in Gray-code
 * order, each at the cost of an update of the summary. The left side of the
 * returned split holds at most half of the present levels, and a level that
 * is absent from the node goes to the right. Trying every subset needs fewer
 * than 64 present levels, which classificationTree() checks before the tree
 * is grown.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnFactor(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with integer values and evaluates the cost of the split.
 *
 * This function evaluates potential split points in a column of integer values and computes the associated cost.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnInteger(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i);

/**
 * @brief Splits a column with ordinal values and evaluates the cost of the split.
 *
 * This function is a specialized version for ordinal data, similar to integer splitting but accounting for ordinality.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE>
std::optional<SplitPoint> splitColumnOrdinal(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i);

/**
 * @brief Finds the best split of a single column.
 *
 * This function calls the split function that matches the type of the column: real, integer,
 * logical, ordinal (a factor marked monotone) or unordered factor.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @param i The index of the column to split.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template<int RTYPE>
std::optional<SplitPoint> splitColumn(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i);

/**
 * @brief Finds the best split on a weighted sum of the monotone numeric columns.
 *
 * The weights are the slopes of a least squares fit of the response on the
 * rows of the node, held at zero or more (obliqueDirection()). With such
 * weights the sum never decreases when one of the features increases. For a
 * classification tree the response is the number of the class. Only the
 * columns of Env::obliqueCols that vary and are finite over the node take
 * part, and the node needs Env::obliqueRowsPerFeature rows for each of them.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex The row indices that belong to the node.
 * @return The best split, or an empty optional when the node is too small, fewer than two columns get a weight above zero, or no split leaves enough rows on both sides.
 */
template<int RTYPE>
std::optional<SplitPoint> splitOblique(const Env<RTYPE>* env, const std::vector<size_t> &subIndex);

/**
 * @brief Finds the best split across all columns for a given subset of data.
 *
 * This function evaluates potential splits for each column and returns the best split point across all columns.
 * When Env::obliqueRowsPerFeature is above zero, an oblique split competes with them.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template<int RTYPE>
std::optional<SplitPoint> findBestSplit(const Env<RTYPE>* env, const std::vector<size_t> &subIndex);


// ---------------------------------------------------------------------------
// Template definitions
// ---------------------------------------------------------------------------

/**
 * @brief Finds the best split of rows that are sorted by a value.
 *
 * The rows are walked in ascending order, and a split is tried between every
 * two neighbouring rows with different values. The summaries of the two sides
 * are updated one row at a time, so the whole search takes one pass over the
 * rows.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param ordered The row indices of the node in ascending order of the value.
 * @param valueAt A function that gives the value of the k-th row of `ordered`, counted from 0.
 * @param type The type that the returned split records.
 * @param minGap Two neighbouring values that differ by this or less count as equal.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE, typename ValueAt>
std::optional<SplitPoint> splitSortedRows(
    const Env<RTYPE>* env,
    const std::vector<size_t> &ordered,
    const ValueAt &valueAt,
    const SplitPoint::Type type,
    const double minGap = 0.0);

/**
 * @brief Finds the best split of an ordered column.
 *
 * Sorts the rows of the node by the column and passes them to
 * splitSortedRows(). splitColumnReal() and splitColumnInteger() call this
 * function with the values of their column.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex The row indices that belong to the node.
 * @param i The index of the column to split.
 * @param x The values of the column, a numeric or an integer vector.
 * @param type The type that the returned split records for the column.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
template <int RTYPE, typename Column>
std::optional<SplitPoint> splitColumnOrdered(
    const Env<RTYPE>* env,
    const std::vector<size_t> &subIndex,
    const size_t i,
    const Column &x,
    const SplitPoint::Type type);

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
std::vector<size_t> sortedSubset(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {

  const std::vector<size_t> &ordering = env->sortedColumns.getOrdering(i);
  const size_t n = subIndex.size();
  const size_t total = ordering.size();

  std::vector<size_t> ordered;
  ordered.reserve(n);

  // A small node sorts its own rows by their rank in the column, which takes
  // about n log n steps. A large node picks its rows from the sorted column,
  // which takes one pass over all rows of the data. The ranks are distinct, so
  // both ways give the same order.
  if (static_cast<double>(n) * (std::log2(static_cast<double>(n) + 1.0) + 1.0) < static_cast<double>(total)) {
    const std::vector<size_t> &ranks = env->sortedColumns.getRanks(i);
    ordered.assign(subIndex.begin(), subIndex.end());
    std::sort(ordered.begin(), ordered.end(), [&ranks](const size_t a, const size_t b) { return ranks[a] < ranks[b]; });
    return ordered;
  }

  std::vector<bool> inNode(total, false);
  for (const size_t row : subIndex) {
    inNode[row] = true;
  }
  for (const size_t row : ordering) {
    if (inNode[row]) ordered.push_back(row);
  }

  return ordered;
}

template <int RTYPE, typename Column>
std::optional<SplitPoint> splitColumnOrdered(
    const Env<RTYPE>* env,
    const std::vector<size_t> &subIndex,
    const size_t i,
    const Column &x,
    const SplitPoint::Type type) {

  const std::vector<size_t> ordered = sortedSubset(env, subIndex, i);
  return splitSortedRows(env, ordered, [&](const size_t k) { return static_cast<double>(x[ordered[k]]); }, type);
}

template <int RTYPE, typename ValueAt>
std::optional<SplitPoint> splitSortedRows(
    const Env<RTYPE>* env,
    const std::vector<size_t> &ordered,
    const ValueAt &valueAt,
    const SplitPoint::Type type,
    const double minGap) {

  const size_t n = ordered.size();

  // The lower summary collects the rows below the split, the upper summary
  // keeps the rest. Moving one row updates both, so no candidate split needs
  // a pass over the rows.
  std::vector<double> lower = env->emptySummary();
  std::vector<double> upper = env->emptySummary();
  for (const size_t row : ordered) {
    env->addRow(upper, row);
  }

  // The best split is remembered by the size of its lower side
  bool found = false;
  double bestCost = 0.0;
  size_t bestLowerSize = 0;

  for (size_t j = 0; j + 1 < n; j++) {

    if ((j & 4095) == 0) Rcpp::checkUserInterrupt();

    env->addRow(lower, ordered[j]);
    env->removeRow(upper, ordered[j]);

    const size_t lowerSize = j + 1;
    const size_t upperSize = n - lowerSize;

    // A split lies between two neighbouring rows with different values
    if (valueAt(j) < valueAt(j + 1) && (minGap == 0.0 || valueAt(j + 1) - valueAt(j) > minGap) &&
        lowerSize >= env->minLeafSize && upperSize >= env->minLeafSize) {

      const double c1 = env->costOfSummary(lower);
      const double c2 = env->costOfSummary(upper);
      const double cost = (c1 * (lowerSize / static_cast<double>(n))) + (c2 * (upperSize / static_cast<double>(n)));

      if (!found || cost < bestCost * (1.0 - env->tieMargin())) {
        found = true;
        bestCost = cost;
        bestLowerSize = lowerSize;
      }
    }
  }

  if (!found) return std::nullopt;

  // The rows are divided into the two children once, for the best split
  const double leftValue = valueAt(bestLowerSize - 1);
  const double rightValue = valueAt(bestLowerSize);
  std::vector<size_t> bucket1(ordered.begin(), ordered.begin() + bestLowerSize);
  std::vector<size_t> bucket2(ordered.begin() + bestLowerSize, ordered.end());

  SplitPoint splitPoint(type);
  splitPoint.setSplit(bestCost, leftValue, rightValue, std::move(bucket1), std::move(bucket2));
  return splitPoint;
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnReal(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {
  const Rcpp::NumericVector &x = env->X[i];
  return splitColumnOrdered(env, subIndex, i, x, SplitPoint::Type::REAL);
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnLogical(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {

  const size_t n = subIndex.size();
  const Rcpp::LogicalVector &x = env->X[i];
  std::optional<SplitPoint> bestSplitPoint;  // Use std::optional to handle the best split point
  SplitPoint splitPoint(SplitPoint::Type::LOGICAL);

  // FALSE orders below TRUE, so the FALSE rows form the lower bucket
  std::vector<size_t> lower, upper;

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
    splitPoint.setSplit(cost, 0.0, 1.0, std::move(lower), std::move(upper));
    bestSplitPoint = std::move(splitPoint);  // Update the bestSplitPoint
  }

  return bestSplitPoint;
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnFactor(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {

  const size_t n = subIndex.size();
  const Rcpp::IntegerVector &x = env->X[i];
  const Rcpp::CharacterVector levels = x.attr("levels");
  const size_t nLevels = levels.length();

  // The summary of every level in the node, from one pass over its rows. For
  // a classification tree a summary holds the class counts.
  const size_t nSummary = env->emptySummary().size();
  std::vector<std::vector<double>> levelCounts(nLevels, env->emptySummary());
  std::vector<size_t> levelSize(nLevels, 0);
  for (const size_t row : subIndex) {
    const size_t level = x[row] - 1;
    env->addRow(levelCounts[level], row);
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

  // Summaries are additive, so the two sides of a split follow from the
  // summaries of the levels by adding and subtracting them element by element
  std::vector<double> totalCounts = env->emptySummary();
  for (const size_t level : present) {
    for (size_t c = 0; c < nSummary; c++) totalCounts[c] += levelCounts[level][c];
  }

  // The cost of the split with the given summary on the left side
  std::vector<double> rightCounts = env->emptySummary();
  auto splitCost = [&](const std::vector<double> &leftCounts, const size_t leftSize) {
    for (size_t c = 0; c < nSummary; c++) rightCounts[c] = totalCounts[c] - leftCounts[c];
    const double leftShare = leftSize / static_cast<double>(n);
    return leftShare * env->costOfSummary(leftCounts) + (1.0 - leftShare) * env->costOfSummary(rightCounts);
  };

  // The best left side found, as a mark per present level
  std::vector<bool> bestLeft;
  double bestCost = 0.0;
  std::vector<double> leftCounts = env->emptySummary();

  if (env->hasLevelOrder()) {

    // The tree type supplies a key by which the levels can be sorted, so that
    // the best subset is one of the m - 1 splits along the sorted levels. With
    // two classes the key is the share of the first class (Breiman et al.,
    // 1984, theorem 4.5), with a numeric response it is the mean.
    std::vector<double> key(m);
    for (size_t j = 0; j < m; j++) key[j] = env->levelKey(levelCounts[present[j]]);

    std::vector<size_t> order(m);
    for (size_t j = 0; j < m; j++) order[j] = j;
    std::sort(order.begin(), order.end(), [&key](const size_t a, const size_t b) { return key[a] < key[b]; });

    size_t leftSize = 0;
    std::vector<bool> left(m, false);
    for (size_t j = 0; j + 1 < m; j++) {
      const size_t level = present[order[j]];
      left[order[j]] = true;
      leftSize += levelSize[level];
      for (size_t c = 0; c < nSummary; c++) leftCounts[c] += levelCounts[level][c];

      if (leftSize >= env->minLeafSize && n - leftSize >= env->minLeafSize) {
        const double cost = splitCost(leftCounts, leftSize);
        if (bestLeft.empty() || cost < bestCost * (1.0 - env->tieMargin())) {
          bestCost = cost;
          bestLeft = left;
        }
      }
    }

  } else {

    // Without an order on the levels every subset is tried. The last present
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
        for (size_t c = 0; c < nSummary; c++) leftCounts[c] += levelCounts[level][c];
      } else {
        leftSize -= levelSize[level];
        for (size_t c = 0; c < nSummary; c++) leftCounts[c] -= levelCounts[level][c];
      }

      if (leftSize >= env->minLeafSize && n - leftSize >= env->minLeafSize) {
        const double cost = splitCost(leftCounts, leftSize);
        if (bestLeft.empty() || cost < bestCost * (1.0 - env->tieMargin())) {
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
  std::vector<size_t> bucket1, bucket2;
  for (const size_t row : subIndex) {
    if (isLeft[x[row] - 1]) {
      bucket1.push_back(row);
    } else {
      bucket2.push_back(row);
    }
  }

  SplitPoint splitPoint(SplitPoint::Type::FACTOR);
  splitPoint.setSplit(bestCost, leftLevels, std::move(bucket1), std::move(bucket2));
  return splitPoint;
}
template <int RTYPE>
std::optional<SplitPoint> splitColumnInteger(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {

  const Rcpp::IntegerVector &x = env->X[i];
  return splitColumnOrdered(env, subIndex, i, x, SplitPoint::Type::INTEGER);
}

template <int RTYPE>
std::optional<SplitPoint> splitColumnOrdinal(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {
  return splitColumnInteger(env, subIndex, i);
}

// Function to split a column based on its type
template<int RTYPE>
std::optional<SplitPoint> splitColumn(const Env<RTYPE>* env, const std::vector<size_t> &subIndex, const size_t i) {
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
std::optional<SplitPoint> splitOblique(const Env<RTYPE>* env, const std::vector<size_t> &subIndex) {

  const size_t n = subIndex.size();

  // The columns that vary over the node and have no infinite value there
  std::vector<size_t> cols;
  std::vector<std::vector<double>> values;
  for (const size_t i : env->obliqueCols) {
    std::vector<double> column = numbersOf(env->X[i], subIndex);
    const auto range = std::minmax_element(column.begin(), column.end());
    if (*range.first < *range.second && std::isfinite(*range.first) && std::isfinite(*range.second)) {
      cols.push_back(i);
      values.push_back(std::move(column));
    }
  }
  if (cols.size() < 2 || static_cast<double>(n) < env->obliqueRowsPerFeature * static_cast<double>(cols.size())) {
    return std::nullopt;
  }

  std::vector<double> response(n);
  for (size_t k = 0; k < n; k++) response[k] = static_cast<double>(env->y[subIndex[k]]);
  const std::vector<double> direction = obliqueDirection(values, response);

  // A sum of one column is an ordinary split, which is searched already
  std::vector<size_t> used;
  std::vector<size_t> weightCols;
  std::vector<double> weights;
  for (size_t j = 0; j < cols.size(); j++) {
    if (direction[j] > 0.0) {
      used.push_back(j);
      weightCols.push_back(cols[j]);
      weights.push_back(direction[j]);
    }
  }
  if (used.size() < 2) return std::nullopt;

  // The weighted sum of every row of the node, and the largest size of its terms
  std::vector<double> scores(n), terms(used.size());
  double largest = 0.0;
  for (size_t k = 0; k < n; k++) {
    double size = 0.0;
    for (size_t j = 0; j < used.size(); j++) {
      terms[j] = values[used[j]][k];
      size += std::fabs(weights[j] * terms[j]);
    }
    scores[k] = obliqueScore(weights, terms);
    largest = std::max(largest, size);
  }
  if (!std::isfinite(largest)) return std::nullopt;

  std::vector<size_t> position(n);
  for (size_t k = 0; k < n; k++) position[k] = k;
  std::stable_sort(position.begin(), position.end(), [&scores](const size_t a, const size_t b) { return scores[a] < scores[b]; });
  std::vector<size_t> ordered(n);
  for (size_t k = 0; k < n; k++) ordered[k] = subIndex[position[k]];

  // Sums that differ by no more than rounding can explain count as equal
  std::optional<SplitPoint> splitPoint = splitSortedRows(
    env, ordered, [&](const size_t k) { return scores[position[k]]; }, SplitPoint::Type::OBLIQUE, 1e-12 * largest);

  if (splitPoint.has_value()) {
    splitPoint->obliqueCols = std::move(weightCols);
    splitPoint->obliqueWeights = std::move(weights);
  }
  return splitPoint;
}

template<int RTYPE>
std::optional<SplitPoint> findBestSplit(const Env<RTYPE>* env, const std::vector<size_t> &subIndex) {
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
        if (!bestSplitPoint.has_value() || splitPoint->cost < bestSplitPoint->cost * (1.0 - env->tieMargin())) {
          // The rows of the two children move along, without a copy
          bestSplitPoint = std::move(splitPoint);
          bestSplitPoint->colIndex = i;
        }
      }
    }

    // An oblique split must be better by more than rounding can explain, so
    // that a split on one column is kept when the two divide the rows alike
    if (env->obliqueRowsPerFeature > 0.0) {
      std::optional<SplitPoint> oblique = splitOblique(env, subIndex);
      if (oblique.has_value() &&
          (!bestSplitPoint.has_value() || oblique->cost < bestSplitPoint->cost * (1.0 - 1e-9) - margin)) {
        bestSplitPoint = std::move(oblique);
      }
    }

    if (bestSplitPoint.has_value() && !(bestSplitPoint->cost < nodeCost - margin)) {
      bestSplitPoint.reset();
    }

    // The split must also take the required share off the cost of the tree
    if (bestSplitPoint.has_value() &&
        (nodeCost - bestSplitPoint->cost) * static_cast<double>(subIndex.size()) < env->requiredGain) {
      bestSplitPoint.reset();
    }
  }

  if (env->verbose) {
    if (bestSplitPoint.has_value()) {
      Rcpp::Rcout << "Best split for subset size " << subIndex.size();
      if (bestSplitPoint->type == SplitPoint::Type::OBLIQUE) {
        Rcpp::Rcout << ", oblique";
      } else {
        Rcpp::Rcout << ", column " << bestSplitPoint->colIndex;
      }
      Rcpp::Rcout << ", left size: " << bestSplitPoint->leftSize
            << ", right size: " << bestSplitPoint->rightSize
            << ", cost: " << bestSplitPoint->cost << std::endl;
    } else {
      Rcpp::Rcout << "No improving split found with minimum leaf size " << env->minLeafSize << std::endl;
    }
  }

  return bestSplitPoint;  // Return the optional, which can be checked for validity
}


#endif // SPLIT_LOGIC_H
