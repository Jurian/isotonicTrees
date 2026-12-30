// tree_growing.h
//
// Grows the nodes of a tree of any type. growNodes() creates the root from the
// rows it is given and splits nodes until no split improves them. What differs
// per tree type, the cost of a set of rows and the statistics of a node, comes
// from the Env. growTree() grows the tree that belongs to the response of the
// data, a classification or a regression tree. The implementation is in
// tree_growing.cpp.

#ifndef TREE_GROWING_H
#define TREE_GROWING_H

#include <vector>
#include <Rcpp.h>
#include "class_defs.h"

/**
 * @brief Grows all nodes of a tree on some of the rows of the data.
 *
 * A node orders its rows by their position in the sorted columns of the
 * data, in which rows with the same value keep the sequence of the data. The
 * tree is therefore the one that grows on a data frame with only the given
 * rows, in the same sequence.
 *
 * @param env The environment of the tree, whose required gain and oblique columns are set here.
 * @param tree The tree, which receives the nodes. It must be empty.
 * @param rows The rows of the root, counted from 0 and in increasing order. At least one row.
 */
void growNodes(Env &env, Tree &tree, const std::vector<size_t> &rows);

/**
 * @brief Grows a classification or a regression tree on some of the rows of the data.
 *
 * @param data The data, whose response decides on the type of the tree.
 * @param rows The rows of the root, counted from 0 and in increasing order. At least one row.
 * @param settings The settings of the tree.
 * @return A list of class `isotonicTree`.
 */
Rcpp::List growTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings);

#endif // TREE_GROWING_H
