// classification_tree.cpp
//
// Grows a binary classification tree with the Gini index combined with
// absolute error as split criterion (section 4.1 of the ICT paper), and
// returns it to R as an object of class `isotonicTree`.
//
// The exported function classificationTree() reads its arguments into a
// TrainingData and a GrowSettings (training_data.h) and passes all rows of the
// data to growClassificationTree(). That function wraps the data in a
// ClassificationEnv and grows the nodes with growNodes() (tree_growing.h).
// Every ClassificationNode computes its class counts, its impurity and its
// label (the smallest median of its class distribution) when it is created.
// The columns shared by all tree types are then extended with the label, the
// class counts and the impurity, and treeObject() (utils.h) assembles the tree
// object.

#include "classification_tree.h"
#include "relabel.h"
#include "tree_growing.h"
#include "utils.h"

ClassificationEnv::ClassificationEnv(const TrainingData &data, const GrowSettings &settings)
  : Env(data, settings), nClasses(data.classes.length()) {}

std::unique_ptr<Node> ClassificationEnv::createNode(Node* parent, std::vector<FeatureSpace> &featureSpaces, const std::vector<size_t> &bucket) const {
  return std::make_unique<ClassificationNode>(parent, featureSpaces, bucket, *this);
}

double ClassificationEnv::responseOf(const size_t row) const {
  return static_cast<double>(this->data.labels[row]);
}

std::vector<double> ClassificationEnv::emptySummary() const {
  return std::vector<double>(this->nClasses, 0.0);
}

void ClassificationEnv::addRow(std::vector<double> &summary, const size_t row) const {
  summary[this->data.labels[row] - 1] += 1.0;  // Subtract 1 because the class codes count from 1
}

void ClassificationEnv::removeRow(std::vector<double> &summary, const size_t row) const {
  summary[this->data.labels[row] - 1] -= 1.0;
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

ClassificationNode::ClassificationNode(
    Node* parent,
    std::vector<FeatureSpace> &featureSpaces,
    const std::vector<size_t> &bucket,
    const ClassificationEnv &env)
  : Node(parent, featureSpaces, bucket), classCounts(env.summaryOf(bucket)) {

  this->label = smallestMedian(this->classCounts);
  this->impurity = env.costOfSummary(this->classCounts);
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
//' by their share of the first class and tries \eqn{m - 1} subsets. Levels with
//' the same share keep the sequence of the factor levels. When `minLeafSize`
//' rules out the best of these subsets, a subset that lies across the sorted
//' levels could be better than the one that is found. With more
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
//'   node at this depth is not split. The default `NULL` sets no limit, as
//'   does `Inf`.
//' @param minImprovement The smallest improvement of a split, as a share of
//'   the impurity of the root: a split is made only when it lowers the
//'   impurity of the tree, summed over its observations, by at least
//'   this share of that of the root. The default 0 makes every split that
//'   lowers the impurity of its node.
//' @param oblique Whether a node may also be split on a weighted sum of the
//'   monotone numeric features. `FALSE` tries splits on one feature only.
//'   `TRUE` also tries weighted sums, and [obliqueOptions()] sets how. See the
//'   section on oblique splits of [isotonicTree()].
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
//'   `splitCodes` holds the codes of those levels. A tree with a split on a
//'   weighted sum has the list column `splitWeights`, with the weights named
//'   by feature. For such a split `splitVar` is missing, and rows whose sum
//'   is below `splitValue` go to the left child. For every feature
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
//' @seealso [treeTypes] for the types of trees and their defaults,
//'   [print.isotonicTree()] for a compact view of the tree.
//' @examples
//' # The volume of a tree increases with its girth and its height
//' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
//' X <- trees[c("Girth", "Height")]
//' grown <- classificationTree(X, volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
//' grown
//' # The leaves that break the monotone order
//' monotoneViolations(grown)
//' @export
// [[Rcpp::export(signature = {X, y, monotoneCols, minLeafSize, verbose = FALSE, maxDepth = NULL, minImprovement = 0, oblique = FALSE})]]
Rcpp::List classificationTree(
    const Rcpp::DataFrame &X,
    const Rcpp::RObject &y,
    const Rcpp::LogicalVector &monotoneCols,
    const double minLeafSize,
    const bool verbose,
    const Rcpp::RObject &maxDepth,
    const double minImprovement,
    const Rcpp::RObject &oblique) {

  if (!Rf_isFactor(y)) {
    Rcpp::stop("y must be a factor.");
  }

  GrowSettings settings = readSettings(minLeafSize, maxDepth, minImprovement, R_NilValue, "squaredError", oblique);
  settings.verbose = verbose;
  const TrainingData data(X, y, monotoneCols);

  return growClassificationTree(data, data.allRows(), settings);
}

Rcpp::List growClassificationTree(const TrainingData &data, const std::vector<size_t> &rows, const GrowSettings &settings) {

  ClassificationEnv env(data, settings);
  Tree tree;
  growNodes(env, tree, rows);

  // Columns shared by all tree types, followed by the classification columns
  const size_t nNodes = tree.nodes.size();
  Rcpp::List columns = nodeColumns(&tree, data.X);

  Rcpp::IntegerVector label(nNodes);
  Rcpp::NumericVector gini(nNodes);
  std::vector<Rcpp::IntegerVector> counts;
  for (size_t c = 0; c < env.nClasses; c++) {
    counts.push_back(Rcpp::IntegerVector(nNodes));
  }

  for (size_t k = 0; k < nNodes; k++) {
    const ClassificationNode* node = static_cast<const ClassificationNode*>(tree.nodes[k].get());
    label[k] = node->label;
    gini[k] = node->impurity;
    for (size_t c = 0; c < env.nClasses; c++) {
      counts[c][k] = static_cast<int>(node->classCounts[c]);
    }
  }

  label.attr("levels") = data.classes;
  label.attr("class") = "factor";

  columns["label"] = label;
  for (size_t c = 0; c < env.nClasses; c++) {
    columns["n_" + Rcpp::as<std::string>(data.classes[c])] = counts[c];
  }
  columns["gini"] = gini;

  return treeObject(tree, columns, data, settings);
}
