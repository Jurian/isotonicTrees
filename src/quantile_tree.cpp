// quantile_tree.cpp
//
// Reads the quantile level and the training responses of a regression tree
// for a quantile from its tree object, as quantile_tree.h describes.

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>
#include "quantile_tree.h"
#include "isotonic_quantiles.h"
#include "training_data.h"

std::vector<int> quantilesPercents(const Rcpp::RObject &quantiles) {
  std::vector<int> percents;
  if (quantiles.isNULL()) return percents;

  if (!isPlainNumber(quantiles) || Rf_xlength(quantiles) < 1) {
    Rcpp::stop("quantiles must be NULL or quantile levels, multiples of 0.01 from 0.01 to 0.99.");
  }
  const Rcpp::NumericVector levels = Rcpp::as<Rcpp::NumericVector>(quantiles);
  for (const double level : levels) {
    percents.push_back(quantilePercent(level));
  }
  std::sort(percents.begin(), percents.end());
  if (std::adjacent_find(percents.begin(), percents.end()) != percents.end()) {
    Rcpp::stop("quantiles must hold every level once.");
  }
  return percents;
}

std::vector<int> treePercents(const Rcpp::List &tree) {
  if (!tree.containsElementNamed("quantiles")) return std::vector<int>();
  const Rcpp::RObject quantiles = tree["quantiles"];
  return quantilesPercents(quantiles);
}

size_t mainLevel(const std::vector<int> &percents) {
  size_t best = 0;
  for (size_t j = 1; j < percents.size(); j++) {
    if (std::abs(percents[j] - 50) < std::abs(percents[best] - 50)) best = j;
  }
  return best;
}

bool pinballCriterion(const std::string &criterion, const std::vector<int> &percents) {
  if (criterion == "squaredError") return false;
  if (criterion != "pinball") {
    Rcpp::stop("criterion must be \"squaredError\" or \"pinball\".");
  }
  if (percents.empty()) {
    Rcpp::stop("The criterion \"pinball\" needs quantile levels in quantiles.");
  }
  return true;
}

void checkQuantileSolver(const Rcpp::RObject &solver) {
  if (!solver.isNULL()) {
    Rcpp::stop("The quantiles of a tree are computed by the built-in solver, so solver must be \"maxflow\".");
  }
}

std::string quantileColumn(const int percent) {
  return "q" + std::to_string(percent);
}

std::vector<std::vector<double>> readQuantileColumns(const Rcpp::List &nodes, const std::vector<int> &percents) {
  std::vector<std::vector<double>> columns;
  for (const int percent : percents) {
    const std::string name = quantileColumn(percent);
    if (!nodes.containsElementNamed(name.c_str())) {
      Rcpp::stop("The node table lacks the column " + name + " of a quantile level of the tree.");
    }
    const Rcpp::NumericVector column = nodes[name];
    for (const double value : column) {
      if (!R_FINITE(value)) Rcpp::stop("The node table holds a value that is missing or not finite.");
    }
    columns.emplace_back(column.begin(), column.end());
  }
  return columns;
}

double meanPinballLoss(const std::vector<double> &sorted, const std::vector<double> &values, const std::vector<int> &percents) {
  double loss = 0.0;
  for (size_t j = 0; j < percents.size(); j++) {
    loss += pinballLoss(sorted, values[j], percents[j]);
  }
  return loss / static_cast<double>(percents.size());
}

std::vector<std::vector<double>> leafObservations(const Rcpp::List &tree) {

  if (!tree.containsElementNamed("training")) {
    Rcpp::stop("The tree does not hold its training responses, which its quantiles are computed from.");
  }
  const Rcpp::List nodes = tree["nodes"];
  const Rcpp::List training = tree["training"];
  const Rcpp::IntegerVector node = nodes["node"];
  const Rcpp::LogicalVector leaf = nodes["leaf"];
  const Rcpp::NumericVector size = Rcpp::as<Rcpp::NumericVector>(nodes["n"]);
  const Rcpp::IntegerVector grownLeaf = training["leaf"];
  const Rcpp::NumericVector y = training["y"];
  const R_xlen_t nNodes = node.length();

  if (grownLeaf.length() != y.length()) {
    Rcpp::stop("The training rows of the tree must have one leaf and one response each.");
  }
  for (R_xlen_t k = 1; k < nNodes; k++) {
    if (node[k] <= node[k - 1]) Rcpp::stop("The node table must list the nodes by increasing node number.");
  }

  std::vector<std::vector<double>> observations(nNodes);
  for (R_xlen_t i = 0; i < grownLeaf.length(); i++) {
    // A row that took no part in growing the tree has no leaf
    if (grownLeaf[i] == NA_INTEGER) continue;

    // The node with the largest number up to that of the grown leaf
    const R_xlen_t row = std::upper_bound(node.begin(), node.end(), grownLeaf[i]) - node.begin() - 1;
    if (row < 0 || !leaf[row] || !R_FINITE(y[i])) {
      Rcpp::stop("The training rows of the tree do not match its node table.");
    }
    observations[row].push_back(y[i]);
  }

  for (R_xlen_t k = 0; k < nNodes; k++) {
    if (!leaf[k]) continue;
    if (static_cast<double>(observations[k].size()) != size[k] || observations[k].empty()) {
      Rcpp::stop("The training rows of the tree do not match its node table.");
    }
    std::sort(observations[k].begin(), observations[k].end());
  }

  return observations;
}