// class_defs.cpp
//
// Implements the data structures that every tree type shares. They are
// declared and documented in class_defs.h.
//
// FeatureSpace holds the bounds of one feature within a node. SortedColumns
// computes the ascending row order of every ordered column once per data set, so
// that the split search can walk a column without sorting it again. Unordered
// factors have no such order and are skipped. splitValueBetween() finds the
// value at which two neighbouring values are split. SplitPoint stores a candidate
// split together with the rows of its two children. Node stores the place of a
// node in the tree and the split that divides it. Tree keeps all nodes in
// order of creation, numbers them and frees them in its destructor, so the
// tree owns every node that is added to it.
//
// Env is a class template, so its constructor is defined in class_defs.h.

#include <cmath>
#include <limits>
#include "class_defs.h"

FeatureSpace::FeatureSpace() : isInfLeft(true), isInfRight(true), min(0), max(0) {}

// The row indices of a column in ascending order. The sort is stable, so rows
// with the same value keep the sequence of the data.
template <typename Column>
static std::vector<size_t> sortIndex(const Column &x) {
  std::vector<size_t> index(x.length());
  std::iota(index.begin(), index.end(), 0);
  std::stable_sort(index.begin(), index.end(), [&x](size_t i1, size_t i2) { return x[i1] < x[i2]; });
  return index;
}

SortedColumns::SortedColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols)
  : columnOrderings(X.ncol()), columnRanks(X.ncol()) {

  for (size_t i = 0; i < this->columnOrderings.size(); i++) {
    const SEXP column = X[i];
    std::vector<size_t> &ordering = this->columnOrderings[i];

    if (TYPEOF(column) == REALSXP) {
      ordering = sortIndex(Rcpp::NumericVector(column));
    } else if (TYPEOF(column) == INTSXP && (!Rf_isFactor(column) || monotoneCols[i])) {
      // Integer columns and ordinal factors
      ordering = sortIndex(Rcpp::IntegerVector(column));
    }

    this->columnRanks[i].resize(ordering.size());
    for (size_t k = 0; k < ordering.size(); k++) {
      this->columnRanks[i][ordering[k]] = k;
    }
  }
}
double splitValueBetween(const double lower, const double upper) {

  auto separates = [&](const double value) { return lower < value && value <= upper; };

  double middle = (lower + upper) / 2;
  if (std::isfinite(middle) && separates(middle)) return middle;

  // The sum of two very large values overflows, that of their halves does not
  middle = lower / 2 + upper / 2;
  if (std::isfinite(middle) && separates(middle)) return middle;

  // An infinite value on one side or on both. A finite split value leaves room
  // for the infinite value in the region above it.
  if (separates(0.0) && std::isinf(lower) && std::isinf(upper)) return 0.0;
  const double largest = std::numeric_limits<double>::max();
  if (std::isinf(upper) && separates(largest)) return largest;

  // No number lies between the two values, or the lower one is infinite
  return upper;
}

SplitPoint::SplitPoint(const Type type, const double cost, std::vector<size_t> bucket1, std::vector<size_t> bucket2)
  : cost(cost), bucket1(std::move(bucket1)), bucket2(std::move(bucket2)) {
  this->type = type;
}

Node::Node(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket)
  : parent(parent), size(bucket.size()), featureSpaces(std::move(featureSpaces)) {}

Tree::Tree(Node* root) {
  this->addNode(root);
}

Tree::~Tree() {
  for (Node* node : this->nodes) {
    delete node;
  }
}

Node* Tree::addNode(Node* node) {
  node->id = this->nodes.size();
  this->nodes.push_back(node);
  return node;
}

void Tree::setLeaf(Node* node) {
  node->isLeaf = true;
  this->leaves.push_back(node);
}
