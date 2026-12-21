// relabel.cpp
//
// Relabels the leaves of a finished tree so that it becomes monotone.
//
// monotoneLabels() works on the class counts of a set of leaves and the order
// on them. The order holds pairs (a, b) in which leaf a precedes leaf b. A
// monotone tree needs the cumulative class shares to decrease along the
// order, so the solver, which fits increasing values, receives every pair
// reversed. The solver runs once per class threshold. A leaf is allocated to
// the first threshold at which its adjusted share reaches one half. The
// built-in solver does not compute the adjusted shares for this: the leaves
// whose share reaches one half are one side of a minimum cut, so one maximum
// flow per threshold is enough (isotonicLevelSet() of isotonic_regression.h).
// A solver written in R returns the adjusted shares, which are then compared
// with one half.
//
// Most pairs of the order follow from other pairs: when a precedes b and b
// precedes c, the pair of a and c constrains nothing. reducePairs() of
// order_reduction.h removes such pairs before the solver runs, which leaves
// the solution as it is and saves most of the time on a large tree.
//
// The solver is the exact solver of isotonic_regression.h, unless the user
// passes an R function. Such a function is called back through
// Rcpp::Function with the pairs as a matrix counted from 1, and its result is
// checked before it is used.
//
// relabelLeaves() reads the leaves, their class counts and the order on them
// from the tree object of the R side and calls monotoneLabels(). It is called
// from relabel() in R, which keeps the labels from growing next to the new
// ones. The rounds of ICT in ict.cpp call monotoneLabels() directly.
//
// monotoneValues() and relabelValues() do the same for a regression tree. The
// fitted values of the leaves take the place of the labels, and a single
// isotonic regression over the order on the leaves, weighted by the leaf
// sizes, replaces the regressions per class threshold.
//
// leafClassCounts(), leafMonotoneValues() and leafMonotoneQuantiles() collect
// what the regression needs for some leaves of a node table. Relabelling, the
// rounds of ICT and the cross-validation all use them.

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>
#include "relabel.h"
#include "node_table.h"
#include "isotonic_regression.h"
#include "order_reduction.h"
#include "isotonic_quantiles.h"
#include "quantile_tree.h"

/**
 * @brief Whether the solver is one written in R. Stops when it is neither that nor `NULL`.
 *
 * @param solver The solver that the caller gave.
 * @return True for an R function and false for `NULL`, the built-in solver.
 */
static bool isCustom(const Rcpp::RObject &solver) {
  if (!solver.isNULL() && !Rf_isFunction(solver)) {
    Rcpp::stop("solver must be NULL or a function.");
  }
  return !solver.isNULL();
}

/**
 * @brief Run a solver written in R and check its result.
 *
 * @param solver The R function, with the signature of isotonicRegression().
 * @param values The values to fit, one per leaf.
 * @param weights The weight of every leaf.
 * @param pairs The constraints as pairs of positions counted from 0. The solver receives them as a two-column matrix counted from 1.
 * @return The fitted value of every leaf.
 */
static std::vector<double> callSolver(
    const Rcpp::RObject &solver,
    const std::vector<double> &values,
    const std::vector<double> &weights,
    const std::vector<std::pair<size_t, size_t>> &pairs) {

  Rcpp::IntegerMatrix pairMatrix(pairs.size(), 2);
  for (size_t p = 0; p < pairs.size(); p++) {
    pairMatrix(p, 0) = static_cast<int>(pairs[p].first + 1);
    pairMatrix(p, 1) = static_cast<int>(pairs[p].second + 1);
  }

  const Rcpp::Function call(solver);
  const Rcpp::RObject result = call(
    Rcpp::NumericVector(values.begin(), values.end()),
    Rcpp::NumericVector(weights.begin(), weights.end()),
    pairMatrix
  );

  if (!Rf_isNumeric(result) || Rf_xlength(result) != static_cast<R_xlen_t>(values.size())) {
    Rcpp::stop("The solver must return a numeric vector with one value per leaf.");
  }

  const Rcpp::NumericVector fitted = Rcpp::as<Rcpp::NumericVector>(result);
  for (const double value : fitted) {
    if (!std::isfinite(value)) {
      Rcpp::stop("The solver returned a value that is missing or not finite.");
    }
  }

  return std::vector<double>(fitted.begin(), fitted.end());
}

int smallestMedian(const std::vector<double> &counts) {
  double total = 0.0;
  for (const double count : counts) total += count;

  double cumulative = 0.0;
  for (size_t c = 0; c < counts.size(); c++) {
    cumulative += counts[c];
    if (2 * cumulative >= total) return static_cast<int>(c + 1);
  }
  return static_cast<int>(counts.size());
}

std::vector<Rcpp::NumericVector> readClassCounts(const Rcpp::List &nodes, const Rcpp::CharacterVector &classes) {

  std::vector<Rcpp::NumericVector> counts;
  for (R_xlen_t c = 0; c < classes.length(); c++) {
    const std::string column = "n_" + Rcpp::as<std::string>(classes[c]);
    if (!nodes.containsElementNamed(column.c_str())) {
      Rcpp::stop("The node table lacks the class count column " + column + ".");
    }
    counts.push_back(Rcpp::as<Rcpp::NumericVector>(nodes[column]));
  }

  return counts;
}

std::vector<std::vector<bool>> monotoneThresholds(
    const std::vector<std::vector<double>> &counts,
    const std::vector<std::pair<size_t, size_t>> &order,
    const std::vector<bool> &needed,
    const Rcpp::RObject &solver) {

  const bool custom = isCustom(solver);
  const size_t nLeaves = counts.size();
  const size_t nClasses = nLeaves > 0 ? counts[0].size() : 0;
  const size_t nThresholds = nClasses > 0 ? nClasses - 1 : 0;

  std::vector<std::vector<bool>> reaches(nThresholds);
  if (std::find(needed.begin(), needed.end(), true) == needed.end()) return reaches;

  // The size of every leaf, which is the weight of its cumulative shares
  std::vector<double> weights(nLeaves, 0.0);
  double observations = 0.0;
  for (size_t l = 0; l < nLeaves; l++) {
    for (size_t c = 0; c < nClasses; c++) {
      weights[l] += counts[l][c];
    }
    if (!(weights[l] > 0)) {
      Rcpp::stop("Every leaf must hold at least one observation.");
    }
    observations += weights[l];
  }

  // The share of the later leaf is at most that of the earlier leaf, so
  // every pair of the order is reversed. Pairs that follow from two other
  // pairs are left out.
  std::vector<std::pair<size_t, size_t>> pairs;
  pairs.reserve(order.size());
  for (const std::pair<size_t, size_t> &pair : order) {
    pairs.emplace_back(pair.second, pair.first);
  }
  pairs = reducePairs(nLeaves, pairs);

  // The allocation rule is equation (7) of the ICT paper: the smallest class
  // whose adjusted share reaches one half. Every value of the exact
  // regression is the mean share of a block of leaves, weighted by the leaf
  // sizes, so it is a ratio a / b of whole numbers with b at most n, the number
  // of observations in the leaves. A ratio below one half has 2a <= b - 1 and
  // therefore lies at least 1 / (2n) below one half. No exact value lies in
  // [0.5 - 1 / (4n), 0.5), so testing against 0.5 - 1 / (4n) gives the labels
  // of the paper. The margin absorbs rounding, and it gives the same labels
  // for any solver written in R that is accurate to within 1 / (4n), ties at
  // exactly one half included. The argument needs whole-number leaf sizes as
  // weights.
  const double tolerance = 1.0 / (4.0 * observations);

  // The built-in solver works on the surplus of a leaf over one half, which is
  // its cumulative count minus half its size. Both are doubled, which makes
  // every surplus a whole number and the comparison exact.
  std::vector<double> cumulative(nLeaves, 0.0);
  std::vector<double> values(nLeaves, 0.0);
  for (size_t c = 0; c < nThresholds; c++) {
    Rcpp::checkUserInterrupt();

    for (size_t l = 0; l < nLeaves; l++) {
      cumulative[l] += counts[l][c];
      values[l] = custom ? cumulative[l] / weights[l] : 2.0 * cumulative[l] - weights[l];
    }
    if (!needed[c]) continue;

    if (custom) {
      const std::vector<double> fitted = callSolver(solver, values, weights, pairs);
      reaches[c].resize(nLeaves);
      for (size_t l = 0; l < nLeaves; l++) {
        reaches[c][l] = fitted[l] >= 0.5 - tolerance;
      }
    } else {
      reaches[c] = isotonicLevelSet(values, pairs);
    }
  }

  return reaches;
}

std::vector<int> monotoneLabels(
    const std::vector<std::vector<double>> &counts,
    const std::vector<std::pair<size_t, size_t>> &order,
    const Rcpp::RObject &solver) {

  // The last threshold is not needed: its cumulative share is 1 in every leaf
  const size_t nClasses = counts.empty() ? 0 : counts[0].size();
  const std::vector<bool> needed(nClasses > 0 ? nClasses - 1 : 0, true);
  const std::vector<std::vector<bool>> reaches = monotoneThresholds(counts, order, needed, solver);

  std::vector<int> labels(counts.size());
  for (size_t l = 0; l < labels.size(); l++) {
    labels[l] = firstReached(reaches, l);
  }
  return labels;
}

std::vector<std::vector<double>> leafClassCounts(const std::vector<Rcpp::NumericVector> &counts, const std::vector<int> &rows) {

  std::vector<std::vector<double>> leafCounts(rows.size(), std::vector<double>(counts.size(), 0.0));
  for (size_t l = 0; l < rows.size(); l++) {
    for (size_t c = 0; c < counts.size(); c++) {
      leafCounts[l][c] = counts[c][rows[l]];
    }
  }
  return leafCounts;
}

std::vector<double> leafMonotoneValues(
    const Rcpp::NumericVector &mean,
    const Rcpp::NumericVector &size,
    const std::vector<int> &rows,
    const std::vector<std::pair<size_t, size_t>> &order,
    const Rcpp::RObject &solver) {

  std::vector<double> leafMeans(rows.size()), leafSizes(rows.size());
  for (size_t l = 0; l < rows.size(); l++) {
    leafMeans[l] = mean[rows[l]];
    leafSizes[l] = size[rows[l]];
  }
  return monotoneValues(leafMeans, leafSizes, order, solver);
}

std::vector<std::vector<double>> leafMonotoneQuantiles(
    std::vector<std::vector<double>> &observations,
    const std::vector<int> &rows,
    const std::vector<std::pair<size_t, size_t>> &order,
    const std::vector<int> &percents) {

  // The responses are lent to the solver and taken back
  std::vector<std::vector<double>> groups(rows.size());
  for (size_t l = 0; l < rows.size(); l++) {
    groups[l].swap(observations[rows[l]]);
  }

  std::vector<std::vector<double>> fitted;
  for (const int percent : percents) {
    fitted.push_back(solveIsotonicQuantiles(groups, order, percent));
  }

  for (size_t l = 0; l < rows.size(); l++) {
    groups[l].swap(observations[rows[l]]);
  }
  return fitted;
}
// [[Rcpp::export]]
Rcpp::IntegerVector relabelLeaves(const Rcpp::List &tree, const Rcpp::RObject &solver) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::CharacterVector classes = tree["classes"];
  const Rcpp::IntegerVector label = nodes["label"];
  const int nNodes = label.length();
  const std::vector<int> leafRows = readLeaves(nodes);
  // The order on the leaves, as positions among the leaves
  const std::vector<std::pair<size_t, size_t>> leafPairs =
    LeafPositions(leafRows, nNodes).pairsOf(readOrder(tree, NodeRows(nodes)));

  const std::vector<int> newLabel = monotoneLabels(leafClassCounts(readClassCounts(nodes, classes), leafRows), leafPairs, solver);

  // Internal nodes keep their label
  Rcpp::IntegerVector result(nNodes);
  for (int k = 0; k < nNodes; k++) {
    result[k] = label[k];
  }
  for (size_t l = 0; l < leafRows.size(); l++) {
    result[leafRows[l]] = newLabel[l];
  }

  return result;
}

std::vector<double> monotoneValues(
    const std::vector<double> &values,
    const std::vector<double> &weights,
    const std::vector<std::pair<size_t, size_t>> &order,
    const Rcpp::RObject &solver) {

  const bool custom = isCustom(solver);

  const size_t nLeaves = values.size();
  if (nLeaves == 0) return std::vector<double>();

  for (size_t l = 0; l < nLeaves; l++) {
    if (!(weights[l] > 0)) {
      Rcpp::stop("Every leaf must hold at least one observation.");
    }
  }

  // The fitted value of an earlier leaf is at most that of a later leaf, so
  // the pairs of the order are the constraints of the solver as they are.
  // Pairs that follow from two other pairs are left out.
  const std::vector<std::pair<size_t, size_t>> pairs = reducePairs(nLeaves, order);

  std::vector<double> fitted = custom ? callSolver(solver, values, weights, pairs) : solveIsotonicRegression(values, weights, pairs);
  // A break of the order by a rounding error is removed by raising the later
  // leaf. Values only rise, and never above the largest one, so the passes
  // end. A larger break is an error of the solver.
  double lowest = values[0], highest = values[0];
  for (const double value : values) {
    lowest = std::min(lowest, value);
    highest = std::max(highest, value);
  }
  const double allowed = 1e-6 * (highest - lowest);

  bool changed = true;
  while (changed) {
    Rcpp::checkUserInterrupt();
    changed = false;

    for (const std::pair<size_t, size_t> &pair : pairs) {
      const double excess = fitted[pair.first] - fitted[pair.second];
      if (excess > 0.0) {
        if (excess > allowed) {
          Rcpp::stop("The solver returned values that break the order on the leaves.");
        }
        fitted[pair.second] = fitted[pair.first];
        changed = true;
      }
    }
  }

  return fitted;
}

// [[Rcpp::export]]
Rcpp::NumericVector relabelValues(const Rcpp::List &tree, const Rcpp::RObject &solver) {

  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::NumericVector size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  const Rcpp::NumericVector value = nodes["value"];
  const int nNodes = value.length();

  const std::vector<int> leafRows = readLeaves(nodes);
  for (const int k : leafRows) {
    if (!R_FINITE(value[k])) {
      Rcpp::stop("The node table holds a value that is missing or not finite.");
    }
  }
  // The order on the leaves, as positions among the leaves
  const std::vector<std::pair<size_t, size_t>> leafPairs =
    LeafPositions(leafRows, nNodes).pairsOf(readOrder(tree, NodeRows(nodes)));

  const std::vector<double> newValue = leafMonotoneValues(value, size, leafRows, leafPairs, solver);

  // Internal nodes keep their value
  Rcpp::NumericVector result = Rcpp::clone(value);
  for (size_t l = 0; l < leafRows.size(); l++) {
    result[leafRows[l]] = newValue[l];
  }

  return result;
}

// [[Rcpp::export]]
Rcpp::List relabelQuantiles(const Rcpp::List &tree) {

  const std::vector<int> percents = treePercents(tree);
  if (percents.empty()) Rcpp::stop("The tree has no quantile levels.");

  const Rcpp::List nodes = tree["nodes"];
  std::vector<std::vector<double>> values = readQuantileColumns(nodes, percents);

  // The leaves, in the order of the node table, and the order on them, whose
  // pairs reach the solver sorted as in the rounds of ICT
  const std::vector<int> leafRows = readLeaves(nodes);
  std::vector<std::pair<int, int>> order = readOrder(tree, NodeRows(nodes));
  sortPairs(order);
  const std::vector<std::pair<size_t, size_t>> leafPairs =
    LeafPositions(leafRows, static_cast<int>(values[0].size())).pairsOf(order);

  std::vector<std::vector<double>> observations = leafObservations(tree);
  const std::vector<std::vector<double>> fitted = leafMonotoneQuantiles(observations, leafRows, leafPairs, percents);

  // Every level is fitted on its own. Internal nodes keep their values.
  Rcpp::List result;
  for (size_t j = 0; j < percents.size(); j++) {
    for (size_t l = 0; l < leafRows.size(); l++) {
      values[j][leafRows[l]] = fitted[j][l];
    }
    result[quantileColumn(percents[j])] = Rcpp::NumericVector(values[j].begin(), values[j].end());
  }
  return result;
}
