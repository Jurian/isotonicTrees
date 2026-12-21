// class_defs.cpp
//
// Implements the data structures that every tree type shares. They are
// declared and documented in class_defs.h.
//
// FeatureSpace holds the bounds of one feature within a node. SortedColumns
// computes the ascending row order of every ordered column once per data set, so
// that the split search can walk a column without sorting it again. Unordered
// factors have no such order and are skipped. SplitPoint stores a candidate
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

SortedColumns::SortedColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols)
  : columnIndex(), columnOrderings(), columnRanks() {
  const size_t nFeatures = X.ncol();

  for (size_t i = 0; i < nFeatures; i++) {

    switch (TYPEOF(X[i])) {
    case REALSXP: {
      Rcpp::NumericVector nv = X[i];
      this->addOrdering(i, this->sort_index(nv));
      break;
    }
    case INTSXP: {
      // Skip non monotone factors
      if (Rf_isFactor(X[i]) && !monotoneCols[i]) break;

      // Sort both integer and ordinal (factor) columns
      Rcpp::IntegerVector iv = X[i];
      this->addOrdering(i, this->sort_index(iv));
      break;
    }
    }
  }
}

void SortedColumns::addOrdering(const size_t i, std::vector<size_t> ordering) {
  std::vector<size_t> ranks(ordering.size());
  for (size_t k = 0; k < ordering.size(); k++) {
    ranks[ordering[k]] = k;
  }

  this->columnIndex[i] = this->columnOrderings.size();
  this->columnOrderings.push_back(std::move(ordering));
  this->columnRanks.push_back(std::move(ranks));
}

const std::vector<size_t> &SortedColumns::getOrdering(const size_t i) const {
  return this->columnOrderings.at(this->columnIndex.at(i));
}

const std::vector<size_t> &SortedColumns::getRanks(const size_t i) const {
  return this->columnRanks.at(this->columnIndex.at(i));
}

std::vector<size_t> SortedColumns::sort_index(const Rcpp::NumericVector &x) {

  std::vector<size_t> idx(x.length());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&x](size_t i1, size_t i2) { return x[i1] < x[i2]; });

  return idx;
}

std::vector<size_t> SortedColumns::sort_index(const Rcpp::IntegerVector &x) {

  std::vector<size_t> idx(x.length());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&x](size_t i1, size_t i2) { return x[i1] < x[i2]; });

  return idx;
}

// The Env constructor is defined in class_defs.h, since Env is a template.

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

// Definition of SplitPoint constructor with type
SplitPoint::SplitPoint(Type type) : cost(0), splitValue(0), colIndex(0), leftSize(0), rightSize(0), type(type) {}

// Definition of SplitPoint::setSplit with factor values
void SplitPoint::setSplit(double cost, std::vector<size_t> factorValues, std::vector<size_t> bucket1, std::vector<size_t> bucket2) {
  this->cost = cost;
  this->factorValues = std::move(factorValues);
  this->leftSize = bucket1.size();
  this->rightSize = bucket2.size();
  this->bucket1 = std::move(bucket1);
  this->bucket2 = std::move(bucket2);
}

// Definition of SplitPoint::setSplit with split values
void SplitPoint::setSplit(double cost, double leftValue, double rightValue, std::vector<size_t> bucket1, std::vector<size_t> bucket2) {
  this->cost = cost;
  this->splitValue = splitValueBetween(leftValue, rightValue);
  this->leftSize = bucket1.size();
  this->rightSize = bucket2.size();
  this->bucket1 = std::move(bucket1);
  this->bucket2 = std::move(bucket2);
}

Node::Node(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket)
  : parent(parent), child1(nullptr), child2(nullptr), isRoot(parent == nullptr), isLeaf(false), size(bucket.size()),
    featureSpaces(std::move(featureSpaces)), id(0), splitCol(0), splitValue(0), splitType(SplitPoint::Type::REAL) {}

void Node::setSplit(const SplitPoint& splitPoint) {
  this->splitCol = splitPoint.colIndex;
  this->splitValue = splitPoint.splitValue;
  this->splitType = splitPoint.type;
  this->splitLevels = splitPoint.factorValues;
  this->obliqueCols = splitPoint.obliqueCols;
  this->obliqueWeights = splitPoint.obliqueWeights;
}

// Definition of Tree constructor
Tree::Tree(Node* root) : root(root), nNodes(1), nLeafs(0) {
  // The parameter is used here, since the member root points to a const Node
  root->id = 0;
  this->nodes.push_back(root);
}

// Definition of Tree destructor
Tree::~Tree() {
  for (Node* node : this->nodes) {
    delete node;
  }
}

// Definition of Tree::setLeaf
void Tree::setLeaf(Node* node) {
  node->isLeaf = true;
  this->leaves.push_back(node);
  this->nLeafs++;
}

// Definition of Tree::addLeftNode
void Tree::addLeftNode(Node* parent, Node* child) {
  parent->child1 = child;
  child->id = this->nodes.size();
  this->nodes.push_back(child);
  this->nNodes++;
}

// Definition of Tree::addRightNode
void Tree::addRightNode(Node* parent, Node* child) {
  parent->child2 = child;
  child->id = this->nodes.size();
  this->nodes.push_back(child);
  this->nNodes++;
}
