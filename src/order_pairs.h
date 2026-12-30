// order_pairs.h
//
// The two ways in which the code writes down an order: as pairs of positions,
// which the solvers use, and as pairs of rows of the node table, which the code
// that works on a finished tree uses. LeafPositions of node_table.h translates
// the second into the first.

#ifndef ORDER_PAIRS_H
#define ORDER_PAIRS_H

#include <cstddef>
#include <utility>
#include <vector>

/**
 * @brief The pairs (a, b) of an order in which a precedes b, as positions among the elements of a solver, counted from 0.
 */
using PositionPairs = std::vector<std::pair<size_t, size_t>>;

/**
 * @brief The pairs (a, b) of an order in which a precedes b, as rows of the node table, counted from 0.
 */
using RowPairs = std::vector<std::pair<int, int>>;

#endif // ORDER_PAIRS_H
