// split_logic.h
//
// The search for the best split of a node: the best of the splits on every
// single column and, when the settings ask for it, a split on a weighted sum of
// columns. The search serves every tree type, since the Env supplies the cost
// of a set of rows. The implementation is in split_logic.cpp.

#ifndef SPLIT_LOGIC_H
#define SPLIT_LOGIC_H

#include <optional>
#include <vector>
#include "class_defs.h"

/**
 * @brief Finds the best split across all columns for a given subset of data.
 *
 * This function evaluates potential splits for each column and returns the best split point across all columns.
 * When GrowSettings::obliqueRowsPerFeature is above zero, an oblique split competes with them.
 *
 * @param env Pointer to the environment containing the data and configuration.
 * @param subIndex A vector of indices representing the subset of data to consider for splitting.
 * @return An optional SplitPoint representing the best split found, or an empty optional if no valid split is found.
 */
std::optional<SplitPoint> findBestSplit(const Env* env, const std::vector<size_t> &subIndex);

#endif // SPLIT_LOGIC_H
