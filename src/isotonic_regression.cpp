// isotonic_regression.cpp
//
// Computes the isotonic regression of a set of weighted values on a partial
// order: the fitted values with the smallest weighted sum of squares among
// all fitted values that respect the order. The solver is exact and has no
// knowledge of trees.
//
// isotonicLevelSet() answers for one level which elements have a fitted
// value of at least that level, with a single maximum flow on all elements.
//
// The file has three parts. FlowNetwork computes a maximum flow with Dinic's
// algorithm and reports the source side of a minimum cut. It is private to
// this file, and one network is reused for all blocks of a regression.
//
// solveIsotonicRegression() is the C++ entry point. It starts with all
// elements in one block and repeatedly takes a pending block. A block whose
// values respect the constraints within it keeps its values. A block with
// elements that no chain of constraints links is divided into its linked
// groups, which are solved in turn. Any other block gets the weighted mean of
// its values when no part of it can rise above that mean without breaking a
// constraint. Otherwise the part with the largest surplus over the mean is
// found as a minimum cut, the block is split into a lower and an upper part,
// and both parts are solved in turn.
//
// isotonicRegression() is the function exported to R. It validates the
// values and weights, reads the pairs from a matrix or data frame, converts
// their positions from 1-based to 0-based and calls the solver.

#include "isotonic_regression.h"

#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {

const double INFINITE_CAPACITY = std::numeric_limits<double>::infinity();

/**
 * A flow network that computes a maximum flow with Dinic's algorithm.
 *
 * Every edge is stored together with its reverse edge at the next position, so
 * that the reverse of edge e is edge e ^ 1. The search for augmenting paths
 * uses an explicit stack, because the constraints can form long chains.
 *
 * One network serves all blocks of an isotonic regression: reset() empties it
 * and keeps its memory. The solver computes very many small flows, and a
 * network that allocated its memory for each of them would spend more time on
 * that than on the flows. The edges of a node are listed in the order in
 * which they were added, so the flow that is found does not depend on the
 * memory that is reused.
 */
class FlowNetwork {
public:
  // Empties the network and gives it the stated number of nodes
  void reset(size_t nNodes) {
    this->nNodes = nNodes;
    this->origin.clear();
    this->target.clear();
    this->residual.clear();
    this->degree.assign(nNodes, 0);
    this->listed = false;
  }

  void addEdge(size_t from, size_t to, double capacity) {
    this->origin.push_back(from);
    this->target.push_back(to);
    this->residual.push_back(capacity);
    this->degree[from]++;

    this->origin.push_back(to);
    this->target.push_back(from);
    this->residual.push_back(0.0);
    this->degree[to]++;

    this->listed = false;
  }

  // Capacities up to the tolerance count as used up
  double maxFlow(size_t source, size_t sink, double tolerance) {
    this->listEdges();
    double total = 0.0;

    while (this->assignLevels(source, sink, tolerance)) {
      Rcpp::checkUserInterrupt();
      this->nextEdge.assign(this->nNodes, 0);

      double pushed = this->augment(source, sink, tolerance);
      while (pushed > 0.0) {
        total += pushed;
        pushed = this->augment(source, sink, tolerance);
      }
    }

    return total;
  }

  // The nodes that can still be reached from the source after a maximum flow.
  // They form the source side of a minimum cut. The result is valid until the
  // network is used again.
  const std::vector<char> &reachable(size_t source, double tolerance) {
    this->listEdges();
    this->reached.assign(this->nNodes, 0);
    this->queue.clear();
    this->reached[source] = 1;
    this->queue.push_back(source);

    for (size_t head = 0; head < this->queue.size(); head++) {
      const size_t node = this->queue[head];
      for (size_t k = this->first[node]; k < this->first[node + 1]; k++) {
        const size_t edge = this->edges[k];
        if (this->residual[edge] > tolerance && !this->reached[this->target[edge]]) {
          this->reached[this->target[edge]] = 1;
          this->queue.push_back(this->target[edge]);
        }
      }
    }

    return this->reached;
  }

  // The nodes from which the sink can still be reached after a maximum flow.
  // The other nodes form the largest source side of a minimum cut. The result
  // is valid until the network is used again.
  const std::vector<char> &reaching(size_t sink, double tolerance) {
    this->listEdges();
    this->reached.assign(this->nNodes, 0);
    this->queue.clear();
    this->reached[sink] = 1;
    this->queue.push_back(sink);

    for (size_t head = 0; head < this->queue.size(); head++) {
      const size_t node = this->queue[head];
      for (size_t k = this->first[node]; k < this->first[node + 1]; k++) {
        // The reverse of an edge that leaves this node leads to it
        const size_t edge = this->edges[k] ^ 1;
        const size_t from = this->target[this->edges[k]];
        if (this->residual[edge] > tolerance && !this->reached[from]) {
          this->reached[from] = 1;
          this->queue.push_back(from);
        }
      }
    }

    return this->reached;
  }

private:
  size_t nNodes = 0;               // The number of nodes
  std::vector<size_t> origin;      // The node every edge leaves
  std::vector<size_t> target;      // The node every edge leads to
  std::vector<double> residual;    // The capacity every edge has left
  std::vector<size_t> degree;      // The number of edges that leave every node
  std::vector<size_t> first;       // The position in `edges` of the first edge of every node
  std::vector<size_t> edges;       // The edges that leave every node, node after node
  std::vector<int> level;          // The distance of every node from the source
  std::vector<size_t> nextEdge;    // The first edge of every node that is still worth trying
  std::vector<size_t> queue;       // The nodes of a breadth-first search, in the order they were found
  std::vector<size_t> path;        // The edges of the path that is being built
  std::vector<char> reached;       // The result of reachable() or reaching()
  bool listed = false;             // Whether `first` and `edges` describe the current edges

  // Lists the edges that leave every node, in the order in which they were added
  void listEdges() {
    if (this->listed) return;

    this->first.assign(this->nNodes + 1, 0);
    for (size_t node = 0; node < this->nNodes; node++) {
      this->first[node + 1] = this->first[node] + this->degree[node];
    }

    // nextEdge serves as the position at which the next edge of a node is written
    this->nextEdge.assign(this->first.begin(), this->first.end() - 1);
    this->edges.resize(this->target.size());
    for (size_t edge = 0; edge < this->target.size(); edge++) {
      this->edges[this->nextEdge[this->origin[edge]]++] = edge;
    }

    this->listed = true;
  }

  // Breadth-first search for the distance of every node from the source
  bool assignLevels(size_t source, size_t sink, double tolerance) {
    this->level.assign(this->nNodes, -1);
    this->queue.clear();
    this->level[source] = 0;
    this->queue.push_back(source);

    for (size_t head = 0; head < this->queue.size(); head++) {
      const size_t node = this->queue[head];
      for (size_t k = this->first[node]; k < this->first[node + 1]; k++) {
        const size_t edge = this->edges[k];
        if (this->residual[edge] > tolerance && this->level[this->target[edge]] < 0) {
          this->level[this->target[edge]] = this->level[node] + 1;
          this->queue.push_back(this->target[edge]);
        }
      }
    }

    return this->level[sink] >= 0;
  }

  // Send flow along one path from the source to the sink that moves one level
  // further at every step. Returns the amount sent, or 0 when no path is left.
  double augment(size_t source, size_t sink, double tolerance) {
    this->path.clear();
    size_t node = source;

    while (node != sink) {
      bool advanced = false;

      while (this->nextEdge[node] < this->degree[node]) {
        const size_t edge = this->edges[this->first[node] + this->nextEdge[node]];
        if (this->residual[edge] > tolerance && this->level[this->target[edge]] == this->level[node] + 1) {
          this->path.push_back(edge);
          node = this->target[edge];
          advanced = true;
          break;
        }
        this->nextEdge[node]++;
      }

      if (!advanced) {
        if (node == source) return 0.0;

        // Dead end: step back and skip the edge that led here
        const size_t edge = this->path.back();
        this->path.pop_back();
        node = this->target[edge ^ 1];
        this->nextEdge[node]++;
      }
    }

    // The first edge of a path leaves the source and has a finite capacity
    double amount = INFINITE_CAPACITY;
    for (size_t edge : this->path) amount = std::min(amount, this->residual[edge]);
    for (size_t edge : this->path) {
      this->residual[edge] -= amount;
      this->residual[edge ^ 1] += amount;
    }

    return amount;
  }
};

/**
 * Divides a block into groups of elements that are linked by constraints.
 *
 * @param block The elements of the block.
 * @param blockOf The block of every element.
 * @param position The position of every element of the block within it.
 * @param successors For every element the elements that must get a fitted value at least as large.
 * @return The group of every element of the block, counted from 0 in the order of their first elements.
 */
std::vector<size_t> linkedGroups(
    const std::vector<size_t> &block,
    const std::vector<size_t> &blockOf,
    const std::vector<size_t> &position,
    const std::vector<std::vector<size_t>> &successors) {

  // Every element refers to an earlier one of its group, and the first
  // element of a group to itself
  std::vector<size_t> linkedTo(block.size());
  for (size_t j = 0; j < block.size(); j++) linkedTo[j] = j;
  auto firstOf = [&](size_t j) {
    while (linkedTo[j] != j) {
      linkedTo[j] = linkedTo[linkedTo[j]];
      j = linkedTo[j];
    }
    return j;
  };

  for (size_t j = 0; j < block.size(); j++) {
    for (size_t successor : successors[block[j]]) {
      if (blockOf[successor] != blockOf[block[j]]) continue;
      const size_t a = firstOf(j);
      const size_t b = firstOf(position[successor]);
      linkedTo[std::max(a, b)] = std::min(a, b);
    }
  }

  std::vector<size_t> group(block.size());
  size_t nGroups = 0;
  for (size_t j = 0; j < block.size(); j++) {
    const size_t first = firstOf(j);
    group[j] = first == j ? nGroups++ : group[first];
  }
  return group;
}

} // namespace

std::vector<double> solveIsotonicRegression(
    const std::vector<double> &values,
    const std::vector<double> &weights,
    const std::vector<std::pair<size_t, size_t>> &pairs) {

  const size_t n = values.size();
  std::vector<double> fitted(n, 0.0);
  if (n == 0) return fitted;

  // For every element, the elements that must get a fitted value at least as large
  std::vector<std::vector<size_t>> successors(n);
  for (const std::pair<size_t, size_t> &pair : pairs) {
    if (pair.first != pair.second) successors[pair.first].push_back(pair.second);
  }

  // The elements start in one block. A block is either finished, in which case
  // all its elements get the weighted mean, or split into a lower and an upper part.
  std::vector<size_t> blockOf(n, 0);  // The block every element belongs to
  std::vector<size_t> position(n);    // The position of every element within its block
  size_t nBlocks = 1;

  std::vector<std::vector<size_t>> pending(1);
  pending[0].resize(n);
  for (size_t i = 0; i < n; i++) pending[0][i] = i;

  // One network for all blocks, which keeps its memory from block to block
  FlowNetwork network;

  while (!pending.empty()) {
    Rcpp::checkUserInterrupt();

    const std::vector<size_t> block = std::move(pending.back());
    pending.pop_back();
    const size_t size = block.size();

    double lowest = values[block[0]], highest = values[block[0]];
    double weightSum = 0.0, valueSum = 0.0;
    for (size_t i : block) {
      lowest = std::min(lowest, values[i]);
      highest = std::max(highest, values[i]);
      weightSum += weights[i];
      valueSum += weights[i] * values[i];
    }

    // Equal values need no pooling, and are returned exactly as they came in
    if (lowest == highest) {
      for (size_t i : block) fitted[i] = lowest;
      continue;
    }

    // Values that respect every constraint within the block are their own
    // isotonic regression, so the block is finished without a flow. Most
    // blocks of the leaves of a tree end this way, since most leaves take no
    // part in a violation.
    bool respected = true;
    for (size_t j = 0; j < size && respected; j++) {
      const size_t i = block[j];
      for (size_t successor : successors[i]) {
        if (blockOf[successor] == blockOf[i] && values[i] > values[successor]) {
          respected = false;
          break;
        }
      }
    }
    if (respected) {
      for (size_t i : block) fitted[i] = values[i];
      continue;
    }

    // Elements that no chain of constraints links have nothing to do with each
    // other, so a block that falls apart into groups is solved group by group.
    // A group with large differences then leaves the others as they are.
    for (size_t j = 0; j < size; j++) {
      position[block[j]] = j;
    }
    const std::vector<size_t> group = linkedGroups(block, blockOf, position, successors);
    const size_t nGroups = 1 + *std::max_element(group.begin(), group.end());
    if (nGroups > 1) {
      std::vector<std::vector<size_t>> parts(nGroups);
      for (size_t j = 0; j < size; j++) {
        parts[group[j]].push_back(block[j]);
      }
      // The first group keeps the number of the block
      for (size_t g = 0; g < nGroups; g++) {
        if (g > 0) {
          for (size_t i : parts[g]) blockOf[i] = nBlocks;
          nBlocks++;
        }
        pending.push_back(std::move(parts[g]));
      }
      continue;
    }

    const double mean = valueSum / weightSum;

    // The surplus of an element is its weighted distance above the mean. The
    // upper part with the largest total surplus is the source side of a minimum
    // cut: elements with a surplus hang on the source, elements with a deficit
    // on the sink, and an edge a -> b of infinite capacity keeps b in the upper
    // part whenever a is in it.
    const size_t source = size, sink = size + 1;
    network.reset(size + 2);
    double totalSurplus = 0.0;

    for (size_t j = 0; j < size; j++) {
      const size_t i = block[j];
      const double surplus = weights[i] * (values[i] - mean);
      if (surplus > 0.0) {
        network.addEdge(source, j, surplus);
        totalSurplus += surplus;
      } else if (surplus < 0.0) {
        network.addEdge(j, sink, -surplus);
      }
    }

    for (size_t j = 0; j < size; j++) {
      const size_t i = block[j];
      for (size_t successor : successors[i]) {
        if (blockOf[successor] == blockOf[i]) {
          network.addEdge(j, position[successor], INFINITE_CAPACITY);
        }
      }
    }

    // Rounding makes a surplus of zero come out as a tiny number
    const double tolerance = 1e-12 * totalSurplus;
    const double flow = network.maxFlow(source, sink, tolerance);
    const std::vector<char> &inUpper = network.reachable(source, tolerance);

    size_t upperSize = 0;
    for (size_t j = 0; j < size; j++) {
      if (inUpper[j]) upperSize++;
    }

    // No part of the block can rise above the mean: the block is finished
    if (totalSurplus - flow <= 1e-10 * totalSurplus || upperSize == 0 || upperSize == size) {
      for (size_t i : block) fitted[i] = mean;
      continue;
    }

    // The lower part keeps the number of the block, the upper part gets a new one.
    // The constraints between the two parts hold from here on, since the lower
    // part stays at or below the mean and the upper part at or above it.
    std::vector<size_t> lower, upper;
    const size_t upperBlock = nBlocks++;
    for (size_t j = 0; j < size; j++) {
      const size_t i = block[j];
      if (inUpper[j]) {
        blockOf[i] = upperBlock;
        upper.push_back(i);
      } else {
        lower.push_back(i);
      }
    }

    pending.push_back(std::move(lower));
    pending.push_back(std::move(upper));
  }

  return fitted;
}

std::vector<bool> isotonicLevelSet(
    const std::vector<double> &surplus,
    const std::vector<std::pair<size_t, size_t>> &pairs) {

  const size_t n = surplus.size();
  const size_t source = n, sink = n + 1;

  FlowNetwork network;
  network.reset(n + 2);

  for (size_t i = 0; i < n; i++) {
    if (surplus[i] > 0.0) {
      network.addEdge(source, i, surplus[i]);
    } else if (surplus[i] < 0.0) {
      network.addEdge(i, sink, -surplus[i]);
    }
  }
  for (const std::pair<size_t, size_t> &pair : pairs) {
    if (pair.first != pair.second) network.addEdge(pair.first, pair.second, INFINITE_CAPACITY);
  }

  network.maxFlow(source, sink, 0.0);
  const std::vector<char> &reachesSink = network.reaching(sink, 0.0);

  std::vector<bool> atLeast(n);
  for (size_t i = 0; i < n; i++) {
    atLeast[i] = !reachesSink[i];
  }
  return atLeast;
}

// Read the pairs from R, where the positions are counted from 1
static std::vector<std::pair<size_t, size_t>> readPairs(const Rcpp::RObject &pairs, const size_t n) {

  std::vector<std::pair<size_t, size_t>> result;
  if (pairs.isNULL()) return result;

  // Read as real numbers, so that a position that is not whole is noticed
  Rcpp::NumericVector lower, upper;

  if (Rf_isMatrix(pairs) && (TYPEOF(pairs) == INTSXP || TYPEOF(pairs) == REALSXP)) {
    const Rcpp::NumericMatrix matrix = Rcpp::as<Rcpp::NumericMatrix>(pairs);
    if (matrix.ncol() != 2) Rcpp::stop("pairs must have two columns.");
    lower = matrix(Rcpp::_, 0);
    upper = matrix(Rcpp::_, 1);
  } else if (Rf_inherits(pairs, "data.frame")) {
    const Rcpp::List columns(pairs);
    if (columns.size() != 2) Rcpp::stop("pairs must have two columns.");
    lower = Rcpp::as<Rcpp::NumericVector>(columns[0]);
    upper = Rcpp::as<Rcpp::NumericVector>(columns[1]);
  } else {
    Rcpp::stop("pairs must be a matrix or a data frame with two columns.");
  }

  // A missing value fails the first comparison
  auto isPosition = [&](const double x) {
    return x >= 1.0 && x <= static_cast<double>(n) && x == std::floor(x);
  };

  result.reserve(lower.length());
  for (R_xlen_t k = 0; k < lower.length(); k++) {
    if (!isPosition(lower[k]) || !isPosition(upper[k])) {
      Rcpp::stop("pairs must hold whole numbers between 1 and the number of values.");
    }
    result.emplace_back(static_cast<size_t>(lower[k]) - 1, static_cast<size_t>(upper[k]) - 1);
  }

  return result;
}

//' Isotonic regression on a partial order
//'
//' Computes the fitted values that are closest to `values` in weighted squared
//' distance, among all sets of fitted values that respect the order given by
//' `pairs`. The solution is unique.
//'
//' The fitted values `f` minimize `sum(weights * (f - values)^2)` subject to
//' `f[lower] <= f[upper]` for every row of `pairs`. The method is exact: a
//' group of elements gets the weighted mean of its values, unless a part of
//' the group can be split off that lies above that mean without breaking a
//' constraint. That part is found as a minimum cut in a flow network.
//'
//' The calculation is subject to rounding. Within a group of elements that
//' the pairs link to each other, a part is split off only when it lies above
//' the mean by more than one part in \eqn{10^{10}} of the total weighted
//' distance of the higher elements to the mean. Smaller differences are
//' pooled, which matters only when the values or the weights of one group
//' differ by about ten orders of magnitude or more.
//'
//' The antitonic regression, in which the fitted values decrease along the
//' order, is obtained by passing the two columns of `pairs` in reverse.
//'
//' The pairs are used as they are given, and the time and memory grow with
//' their number. A pair that follows from two other pairs, as the pair of `a`
//' and `c` follows from the pairs of `a` and `b` and of `b` and `c`, can be
//' left out without changing the solution. [relabel()], [ict()] and
//' [isotonicTree()] leave such pairs out before they call a solver.
//'
//' A function with these three arguments and this return value can serve as
//' the solver of [relabel()], [ict()] and [isotonicTree()]. The last example
//' shows one written in R.
//'
//' @param values A numeric vector with the value of every element.
//' @param weights A numeric vector with a positive weight for every element,
//'   or `NULL` to give every element the weight 1.
//' @param pairs A matrix or data frame with two columns. Every row holds the
//'   positions in `values` of two elements, of which the first must get a
//'   fitted value that is at most the fitted value of the second. The pairs
//'   need not be transitively closed. `NULL` means that there are no
//'   constraints.
//' @return A numeric vector with the fitted value of every element. It carries
//'   the names of `values`.
//' @examples
//' # The example of section 4.2 of the ICT paper: four leaves in a total order,
//' # with the share of the lowest class in every leaf and the leaf sizes
//' share <- c(35 / 55, 5 / 25, 10 / 35, 0 / 35)
//' size <- c(55, 25, 35, 35)
//' order <- cbind(lower = 1:3, upper = 2:4)
//'
//' # The share must decrease along the order, so the pairs are reversed.
//' # The second and third leaf are pooled to 1/4.
//' isotonicRegression(share, size, order[, 2:1])
//'
//' # A solver written in R, which solves the regression as a quadratic program
//' # with the quadprog package. Every column of the constraint matrix states
//' # for one pair that fitted[upper] - fitted[lower] is at least 0.
//' quadraticSolver <- function(values, weights, pairs) {
//'   n <- length(values)
//'   constraints <- matrix(0, nrow = n, ncol = nrow(pairs))
//'   constraints[cbind(pairs[, 1], seq_len(nrow(pairs)))] <- -1
//'   constraints[cbind(pairs[, 2], seq_len(nrow(pairs)))] <- 1
//'   quadprog::solve.QP(
//'     Dmat = diag(weights, nrow = n), dvec = weights * values,
//'     Amat = constraints, bvec = rep(0, nrow(pairs))
//'   )$solution
//' }
//' if (requireNamespace("quadprog", quietly = TRUE)) {
//'   quadraticSolver(share, size, order[, 2:1])
//' }
//' @export
// [[Rcpp::export]]
Rcpp::NumericVector isotonicRegression(
    const Rcpp::NumericVector &values,
    const Rcpp::Nullable<Rcpp::NumericVector> &weights,
    const Rcpp::RObject &pairs) {

  const size_t n = values.length();

  std::vector<double> weightValues(n, 1.0);
  if (weights.isNotNull()) {
    const Rcpp::NumericVector given(weights);
    if (static_cast<size_t>(given.length()) != n) {
      Rcpp::stop("weights must have one element per element of values.");
    }
    for (size_t i = 0; i < n; i++) {
      if (!R_FINITE(given[i]) || given[i] <= 0.0) Rcpp::stop("weights must be positive and finite.");
      weightValues[i] = given[i];
    }
  }

  std::vector<double> valueValues(n);
  for (size_t i = 0; i < n; i++) {
    if (!R_FINITE(values[i])) Rcpp::stop("values must be finite and must not contain missing values.");
    valueValues[i] = values[i];
  }

  // Very large numbers are divided by a power of two when a sum over them
  // could overflow, which leaves their digits as they are
  double largestValue = 0.0, largestWeight = 0.0;
  for (size_t i = 0; i < n; i++) {
    largestValue = std::max(largestValue, std::fabs(valueValues[i]));
    largestWeight = std::max(largestWeight, weightValues[i]);
  }
  const bool rescale = !std::isfinite(2.0 * static_cast<double>(n) * std::max(largestWeight, 1.0) * std::max(largestValue, 1.0));
  int valueExponent = 0, weightExponent = 0;
  if (rescale) {
    std::frexp(largestValue, &valueExponent);
    std::frexp(largestWeight, &weightExponent);
    for (size_t i = 0; i < n; i++) {
      valueValues[i] = std::ldexp(valueValues[i], -valueExponent);
      // A weight must stay above zero
      weightValues[i] = std::max(std::ldexp(weightValues[i], -weightExponent), std::numeric_limits<double>::min());
    }
  }

  std::vector<double> fitted = solveIsotonicRegression(valueValues, weightValues, readPairs(pairs, n));
  if (rescale) {
    // Rounding must not carry a fitted value beyond the largest value
    for (double &value : fitted) {
      value = std::max(-largestValue, std::min(largestValue, std::ldexp(value, valueExponent)));
    }
  }

  Rcpp::NumericVector result(fitted.begin(), fitted.end());
  if (values.hasAttribute("names")) result.attr("names") = values.attr("names");

  return result;
}
