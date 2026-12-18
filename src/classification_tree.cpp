// classification_tree.cpp
//
// Grows a binary classification tree with the Gini index combined with
// absolute error as split criterion (section 4.1 of the ICT paper), and
// returns it to R as an object of class `isotonicTree`.
//
// The exported function classificationTree() validates its arguments and
// passes all rows of the data to growClassificationTree(), which wraps the
// data and parameters in a ClassificationEnv and creates the root node from
// the rows it is given. The cross-validation (cross_validation.h) calls it
// with the rows of a fold.
// buildClassificationTree() then splits nodes recursively: it asks
// findBestSplit() (split_logic.h) for the best improving split, derives the
// feature spaces of the two children and recurses into them. A node without
// an improving split becomes a leaf. Every ClassificationNode computes its
// class counts, its Gini index, its re-substitution error and its label (the
// smallest median of its class distribution) when it is created.
//
// After the tree is grown, the columns shared by all tree types (utils.h) are
// extended with the label, the class counts and the Gini index and turned
// into the node table, a data frame with one row per node. The returned
// object is a list that holds the node table together with the order on the
// leaves (leaf_order.h), the monotone features, the classes, a description of
// the features (utils.h) and the settings of the call.
//
// The file-static pointer `env` gives the node constructor and the recursion
// access to the data of the current call. classificationTree() sets it at the
// start of a call and clears it at the end.

#include "classification_tree.h"

static ClassificationEnv* env;

std::vector<size_t> ClassificationEnv::classCounts(const std::vector<size_t> &bucket) const {
  std::vector<size_t> counts(this->nClasses, 0);

  for (size_t row : bucket) {
    counts[this->y[row] - 1]++;  // Subtract 1 because y is 1-indexed
  }

  return counts;
}

std::vector<double> ClassificationEnv::emptySummary() const {
  return std::vector<double>(this->nClasses, 0.0);
}

void ClassificationEnv::addRow(std::vector<double> &summary, const size_t row) const {
  summary[this->y[row] - 1] += 1.0;  // Subtract 1 because y is 1-indexed
}

void ClassificationEnv::removeRow(std::vector<double> &summary, const size_t row) const {
  summary[this->y[row] - 1] -= 1.0;
}

double ClassificationEnv::costOfSummary(const std::vector<double> &counts) const {
  // The counts are whole numbers, which a double holds exactly
  double n = 0.0;
  for (const double count : counts) n += count;

  if (n == 0.0) {
    return 0.0; // The impurity is 0 if there are no elements
  }

  // The paper defines the impurity as the sum of |j - k| P_j P_k over all
  // ordered pairs of different classes j and k. The distance |j - k| counts
  // the thresholds i with min(j, k) <= i < max(j, k), so the sum equals
  // 2 * sum_i F_i (1 - F_i) over the thresholds i = 1, ..., k - 1, where F_i is
  // the share of the observations with a class of at most i. That form takes
  // one pass over the classes.
  double impurity = 0.0;
  double cumulative = 0.0;
  for (size_t c = 0; c + 1 < counts.size(); c++) {
    cumulative += counts[c];
    const double share = cumulative / n;
    impurity += share * (1.0 - share);
  }

  return 2.0 * impurity;
}

bool ClassificationEnv::hasLevelOrder() const {
  return this->nClasses == 2;
}

double ClassificationEnv::levelKey(const std::vector<double> &counts) const {
  double n = 0.0;
  for (const double count : counts) n += count;
  return counts[0] / n;
}

std::map<std::string, double> ClassificationEnv::calculateNodeStats(const std::vector<size_t> &bucket) const {
  const size_t n = bucket.size();

  const std::vector<size_t> counts = this->classCounts(bucket);
  const size_t maxCount = *std::max_element(counts.begin(), counts.end());

  // Calculate re-substitution error
  double resubError = 1.0 - (maxCount / static_cast<double>(n));

  // Return the results in a map
  return {{"gini", this->computeCost(bucket)}, {"resub", resubError}};
}


ClassificationNode::ClassificationNode(Node* parent, std::vector<FeatureSpace>& featureSpaces, const std::vector<size_t> &bucket)
  : Node(parent, featureSpaces, bucket) {

  this->classCounts = env->classCounts(bucket);

  std::map<std::string, double> stats = env->calculateNodeStats(bucket);
  this->giniIndex = stats["gini"];
  this->resubstitution = stats["resub"];

  // Allocate to the smallest median: the first class whose cumulative count reaches half of the node
  this->label = this->classCounts.size();
  size_t cumulative = 0;
  for (size_t i = 0; i < this->classCounts.size(); i++) {
    cumulative += this->classCounts[i];
    if (2 * cumulative >= this->size) {
      this->label = i + 1;
      break;
    }
  }
}

void buildClassificationTree(Tree* tree, Node* parent, const std::vector<size_t> &subIndex, const size_t depth) {

  // Every node created so far is owned by the tree, so an interrupt here frees them all
  Rcpp::checkUserInterrupt();

  std::optional<SplitPoint> bestSplit;

  // A node is split only when both children can reach the minimum leaf size
  // and the node lies above the largest depth
  if (subIndex.size() >= env->minLeafSize * 2 && static_cast<double>(depth) < env->maxDepth) {
    bestSplit = findBestSplit(env, subIndex);
  }

  if (!bestSplit.has_value()) {
    tree->setLeaf(parent);

    if (env->verbose) {
      Rcpp::Rcout << "Leaf of size " << parent->size << std::endl;
      printFeatureSpace(parent, env->X.names());
      Rcpp::Rcout << std::endl;
    }
    return;
  }

  parent->setSplit(*bestSplit);

  std::vector<FeatureSpace> leftDomains;
  std::vector<FeatureSpace> rightDomains;
  childFeatureSpaces(parent, *bestSplit, env->X, leftDomains, rightDomains);

  Node* nodeLeft = new ClassificationNode(parent, leftDomains, bestSplit->bucket1);
  tree->addLeftNode(parent, nodeLeft);
  buildClassificationTree(tree, nodeLeft, bestSplit->bucket1, depth + 1);

  Node* nodeRight = new ClassificationNode(parent, rightDomains, bestSplit->bucket2);
  tree->addRightNode(parent, nodeRight);
  buildClassificationTree(tree, nodeRight, bestSplit->bucket2, depth + 1);
}

//' Grow a classification tree
//'
//' Grows a binary classification tree with the split criterion of the ICT
//' paper: the Gini index combined with absolute error,
//' \eqn{i(t) = \sum_{j \neq k} |j - k| \hat{P}_j(t) \hat{P}_k(t)}, where
//' \eqn{\hat{P}_j(t)} is the share of class \eqn{j} in node \eqn{t} and the
//' classes are numbered in their order. A misclassification between distant
//' classes therefore counts more than one between neighbouring classes. With
//' two classes this is the ordinary Gini index. The split with the largest
//' reduction in impurity is chosen. A node is split only when that split lowers
//' its impurity and both children hold at least `minLeafSize` observations.
//'
//' A factor that is not marked monotone is split by a subset of its levels,
//' which goes to the left child, and the best subset is searched exactly. Only
//' the \eqn{m} levels that occur in a node take part, and a level that does not
//' occur goes to the right child. With two classes the search sorts the levels
//' by their share of the first class and tries \eqn{m - 1} subsets. With more
//' classes it tries all \eqn{2^{m-1} - 1} subsets, so the time doubles with every
//' level: about a second per node at 24 levels. [isotonicTree()] gives a
//' hint before growing when a factor has more than 20 levels, and a factor
//' with 64 or more levels cannot be searched at all and gives an error. A
//' factor marked monotone is split along the order of its levels.
//'
//' @param X A data frame with one column per feature. Missing values are not
//'   supported.
//' @param y A factor with the class labels, one per row of `X`. The order of
//'   its levels is the order of the classes.
//' @param monotoneCols A logical vector with one element per column of `X`.
//'   `TRUE` marks a feature that is assumed to have an increasing relation
//'   with the class label.
//' @param minLeafSize The minimum number of observations in a leaf.
//' @param verbose Whether the splits and leaves are printed while the tree is
//'   grown.
//' @param maxDepth The largest depth of a node, with the root at depth 0. A
//'   node at this depth is not split. The default `NULL` sets no limit, as`n//'   does `Inf`.
//' @param minImprovement The smallest improvement of a split, as a share of
//'   the impurity of the root: a split is made only when it lowers the
//'   impurity of the tree, summed over its observations, by at least
//'   this share of that of the root. The default 0 makes every split that
//'   lowers the impurity of its node.
//' @return An object of class `isotonicTree`, a list with the following
//'   elements.
//'
//'   `type` is `"classification"`.
//'
//'   `nodes` is a data frame with one row per node, in the order in which the
//'   nodes were created. The columns `node`, `parent`, `left` and `right` give
//'   the structure of the tree, `leaf` marks the leaves and `n` is the number
//'   of observations in the node. `splitVar` names the feature an internal
//'   node is split on. `splitValue` is the split value for an ordered feature,
//'   where smaller values go to the left child. `splitLevels` lists the levels
//'   that go to the left child for an unordered factor, and the list column
//'   `splitCodes` holds the codes of those levels. For every feature
//'   there is a `<feature>_min` and a `<feature>_max` column with the bounds of
//'   the node. `label` is the class allocated to the node, which is the
//'   smallest median of its class distribution. The `n_<class>` columns hold
//'   the class counts and `gini` holds the impurity of the node under the
//'   split criterion.
//'
//'   `leafOrder` holds the pairs of the order on the leaves that do not follow
//'   from two other pairs. [leafOrder()] returns all pairs.
//'
//'   `monotone` is the value of `monotoneCols`, named by feature.
//'
//'   `classes` holds the levels of `y`, in their order.
//'
//'   `features` is a list with one element per feature, named after the
//'   feature. Every element holds the `type` of the feature (`"numeric"`,
//'   `"integer"`, `"logical"`, `"factor"` or `"ordered"`) and the `levels` of
//'   a factor.
//'
//'   `control` is a list with the settings the tree was grown with.
//' @seealso [print.isotonicTree()] for a compact view of the tree.
//' @examples
//' # The volume of a tree increases with its girth and its height
//' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
//' X <- trees[c("Girth", "Height")]
//' grown <- classificationTree(X, volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
//' grown
//' # The leaves that break the monotone order
//' monotoneViolations(grown)
//' @export
// [[Rcpp::export]]
Rcpp::List classificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const bool verbose = false,
    const Rcpp::RObject &maxDepth = R_NilValue,
    const double minImprovement = 0.0) {

  // The labels arrive as a general object, so that anything but a factor
  // gets this message
  if (!Rf_isFactor(y)) {
    Rcpp::stop("y must be a factor.");
  }
  const Rcpp::IntegerVector labels(y);

  const size_t leafSize = checkGrowArguments(X, labels.length(), monotoneCols, minLeafSize);
  const double depth = checkStoppingRules(maxDepth, minImprovement);
  const R_xlen_t missing = Rcpp::sum(Rcpp::is_na(labels));
  if (missing > 0) {
    Rcpp::stop("y must not contain missing values. It has them in " + affectedRows(missing, labels.length(), true));
  }

  const Rcpp::CharacterVector classes = labels.attr("levels");
  checkFactorLevels(X, monotoneCols, classes.length());

  std::vector<size_t> rows(X.nrow());
  std::iota(rows.begin(), rows.end(), 0);

  const SortedColumns sortedColumns(X, monotoneCols);

  return growClassificationTree(X, labels, rows, sortedColumns, monotoneCols, leafSize, verbose, depth, minImprovement);
}

void checkFactorLevels(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols, const size_t nClasses) {

  const size_t nFeatures = X.ncol();

  // With more than two classes, a split on an unordered factor tries every
  // subset of the levels in the node, counted with a 64-bit number. A node
  // never holds more levels than the data, so a factor with 64 or more levels
  // in the data is refused here, before any node is split. With one or two
  // classes the subsets are never enumerated: a node of one class has no
  // impurity and is not searched, and two classes take the sorted shortcut.
  if (nClasses > 2) {
    for (size_t j = 0; j < nFeatures; j++) {
      if (!Rf_isFactor(X[j]) || monotoneCols[j]) continue;
      const Rcpp::IntegerVector column = X[j];
      const Rcpp::CharacterVector levels = column.attr("levels");
      std::vector<bool> seen(levels.length(), false);
      size_t present = 0;
      for (const int code : column) {
        if (code != NA_INTEGER && !seen[code - 1]) {
          seen[code - 1] = true;
          present++;
        }
      }
      if (present >= 64) {
        const Rcpp::CharacterVector names = X.names();
        Rcpp::stop("The unordered factor '" + Rcpp::as<std::string>(names[j]) + "' has " + std::to_string(present) +
                   " levels. With more than two classes a split on it tries every subset of its levels, which " +
                   "cannot be done for 64 or more levels. Convert it with ordered() if its levels have an order, " +
                   "or group its levels into fewer.");
      }
    }
  }
}

Rcpp::List growClassificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::IntegerVector &labels,
    const std::vector<size_t> &rows,
    const SortedColumns &sortedColumns,
    const Rcpp::LogicalVector &monotoneCols,
    const size_t minLeafSize,
    const bool verbose,
    const double maxDepth,
    const double minImprovement,
    const double obliqueRowsPerFeature) {

  const Rcpp::CharacterVector classes = labels.attr("levels");
  const size_t nClasses = classes.length();
  const size_t nFeatures = X.ncol();

  ClassificationEnv localEnv(X, labels, sortedColumns, monotoneCols, minLeafSize, nClasses, verbose);
  env = &localEnv;

  // The stopping rules. The required gain of a split is a share of the cost
  // of the root over all rows of the tree.
  localEnv.maxDepth = maxDepth;
  localEnv.requiredGain = minImprovement * localEnv.computeCost(rows) * static_cast<double>(rows.size());

  if (obliqueRowsPerFeature > 0.0) {
    localEnv.obliqueRowsPerFeature = obliqueRowsPerFeature;
    localEnv.obliqueCols = obliqueColumns(X, monotoneCols);
  }

  std::vector<FeatureSpace> featureSpaces(nFeatures);

  // The tree owns its nodes and frees them when it goes out of scope
  Tree tree(new ClassificationNode(nullptr, featureSpaces, rows));

  buildClassificationTree(&tree, tree.nodes[0], rows, 0);

  // Columns shared by all tree types, followed by the classification columns
  const size_t nNodes = tree.nodes.size();
  Rcpp::List columns = nodeColumns(&tree, X);

  Rcpp::IntegerVector label(nNodes);
  Rcpp::NumericVector gini(nNodes);
  std::vector<Rcpp::IntegerVector> counts;
  for (size_t c = 0; c < nClasses; c++) {
    counts.push_back(Rcpp::IntegerVector(nNodes));
  }

  for (size_t k = 0; k < nNodes; k++) {
    const ClassificationNode* node = static_cast<const ClassificationNode*>(tree.nodes[k]);
    label[k] = node->label;
    gini[k] = node->giniIndex;
    for (size_t c = 0; c < nClasses; c++) {
      counts[c][k] = node->classCounts[c];
    }
  }

  label.attr("levels") = classes;
  label.attr("class") = "factor";

  columns["label"] = label;
  for (size_t c = 0; c < nClasses; c++) {
    columns["n_" + Rcpp::as<std::string>(classes[c])] = counts[c];
  }
  columns["gini"] = gini;

  Rcpp::LogicalVector monotone = Rcpp::clone(monotoneCols);
  monotone.names() = X.names();

  // The tree object: the node table and everything needed to interpret it
  Rcpp::List result;
  result["type"] = "classification";
  result["nodes"] = asDataFrame(columns, nNodes);
  result["leafOrder"] = leafOrderFrame(&tree, monotoneCols);
  result["monotone"] = monotone;
  result["classes"] = classes;
  result["features"] = featureInfo(X);
  result["control"] = Rcpp::List::create(
    Rcpp::Named("minLeafSize") = static_cast<int>(minLeafSize),
    Rcpp::Named("maxDepth") = maxDepth,
    Rcpp::Named("minImprovement") = minImprovement
  );
  // Kept so that the trees of a cross-validation are grown the same way
  if (obliqueRowsPerFeature > 0.0) {
    Rcpp::List control = result["control"];
    control["obliqueRowsPerFeature"] = obliqueRowsPerFeature;
    result["control"] = control;
  }
  result.attr("class") = "isotonicTree";

  env = nullptr;

  return result;
}
