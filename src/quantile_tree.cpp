// quantile_tree.cpp
//
// Reads the quantile level and the training responses of a regression tree
// for a quantile from its tree object, as quantile_tree.h describes.

#include <algorithm>
#include <vector>
#include "quantile_tree.h"
#include "isotonic_quantiles.h"

int quantilesPercent(const Rcpp::RObject &quantiles) {
  if (quantiles.isNULL()) return 0;

  const bool isNumber = (TYPEOF(quantiles) == REALSXP || TYPEOF(quantiles) == INTSXP) && !Rf_isObject(quantiles);
  if (!isNumber || Rf_xlength(quantiles) < 1) {
    Rcpp::stop("quantiles must be NULL or a quantile level, a multiple of 0.01 from 0.01 to 0.99.");
  }
  if (Rf_xlength(quantiles) > 1) {
    Rcpp::stop("A tree for several quantile levels is not supported yet. Pass a single level.");
  }
  return quantilePercent(Rcpp::as<double>(quantiles));
}

int treePercent(const Rcpp::List &tree) {
  if (!tree.containsElementNamed("quantiles")) return 0;
  const Rcpp::RObject quantiles = tree["quantiles"];
  return quantilesPercent(quantiles);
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