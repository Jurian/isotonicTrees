#include "class_defs.h"




FeatureSpace::FeatureSpace() : isInfLeft(true), isInfRight(true), min(0), max(0) {}







SortedColumns::SortedColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols) : columnIndex(), columnOrderings() {
  const size_t nFeatures = X.ncol();

  for(size_t i = 0; i < nFeatures; i++) {

    switch( TYPEOF(X[i]) ) {
    case REALSXP: {
      Rcpp::NumericVector nv = X[i];
      columnIndex[i] = columnOrderings.size();
      columnOrderings.push_back(sort_index(nv));
      break;
    }
    case INTSXP: {
      // Skip non monotone factors
      if( Rf_isFactor(X[i]) && !monotoneCols[i] ) break;

      // Sort both integer and ordinal (factor) columns
      Rcpp::IntegerVector iv = X[i];
      columnIndex[i] = columnOrderings.size();
      columnOrderings.push_back(sort_index(iv));
      break;
    }
    }
  }
}

std::vector<size_t> SortedColumns::getOrdering(const size_t i) const {
  return columnOrderings.at(columnIndex.at(i));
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





// Definition of SplitPoint constructor with type
SplitPoint::SplitPoint(Type type) : cost(0), splitValue(0), colIndex(0), leftSize(0), rightSize(0), type(type) {}

// Definition of SplitPoint::setSplit with factor values
void SplitPoint::setSplit(double cost, std::vector<size_t> factorValues, std::deque<size_t> bucket1, std::deque<size_t> bucket2) {
  this->cost = cost;
  this->factorValues = std::move(factorValues);
  this->leftSize = bucket1.size();
  this->rightSize = bucket2.size();
  this->bucket1 = std::move(bucket1);
  this->bucket2 = std::move(bucket2);
}

// Definition of SplitPoint::setSplit with split values
void SplitPoint::setSplit(double cost, double leftValue, double rightValue, std::deque<size_t> bucket1, std::deque<size_t> bucket2) {
  this->cost = cost;
  this->splitValue = (leftValue + rightValue) / 2;
  this->leftSize = bucket1.size();
  this->rightSize = bucket2.size();
  this->bucket1 = std::move(bucket1);
  this->bucket2 = std::move(bucket2);
}




Node::Node(Node* parent, std::vector<FeatureSpace>& featureSpaces, std::deque<size_t> bucket)
  : parent(parent), child1(nullptr), child2(nullptr), isRoot(parent == nullptr), isLeaf(false), size(bucket.size()),
    featureSpaces(std::move(featureSpaces)), id(0), splitCol(0), splitValue(0), splitType(SplitPoint::Type::REAL) {}

void Node::setSplit(const SplitPoint& splitPoint) {
  this->splitCol = splitPoint.colIndex;
  this->splitValue = splitPoint.splitValue;
  this->splitType = splitPoint.type;
  this->splitLevels = splitPoint.factorValues;
}



// Definition of Tree constructor
Tree::Tree(Node* root) : root(root), nNodes(1), nLeafs(0) {
  root->id = 0;
  nodes.push_back(root);
}

// Definition of Tree destructor
Tree::~Tree() {
  for (Node* node : nodes) {
    delete node;
  }
}

// Definition of Tree::setLeaf
void Tree::setLeaf(Node* node) {
  node->isLeaf = true;
  leaves.push_back(node);
  nLeafs++;
}

// Definition of Tree::addLeftNode
void Tree::addLeftNode(Node* parent, Node* child) {
  parent->child1 = child;
  child->id = nodes.size();
  nodes.push_back(child);
  nNodes++;
}

// Definition of Tree::addRightNode
void Tree::addRightNode(Node* parent, Node* child) {
  parent->child2 = child;
  child->id = nodes.size();
  nodes.push_back(child);
  nNodes++;
}




