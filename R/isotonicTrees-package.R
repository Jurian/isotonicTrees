#' @details
#' The predictions of a tree made by [isotonicTree()] never decrease when a
#' monotone feature increases, such as a price that rises with the size of a
#' house. A feature without such a relation can be left out of the constraint
#' and still be used in the tree.
#'
#' [isotonicTree()] is the function to start with. It grows a tree, selects
#' its size by cross-validation and makes it monotone in a single call. The
#' help page [treeTypes] is the best place to read on: it describes the trees
#' for classes, for the mean and for quantiles, their default settings with
#' the reasons for them, and the alternatives.
#'
#' @section Settings:
#' The arguments of [isotonicTree()] take a plain value for the common case.
#' The functions [quantileOptions()], [pruneOptions()] and [obliqueOptions()]
#' hold the further choices for quantiles, for the selection of the size and
#' for splits on a weighted sum of features.
#'
#' @section Using a tree:
#' A tree can be printed, plotted with [plot()][plot.isotonicTree] and used
#' for new data with [predict()][predict.isotonicTree]. [plotPartition()] draws
#' a tree on two features as a partition of the plane. [leafOrder()] and
#' [monotoneViolations()] show the order on the leaves and the pairs of leaves
#' that violate it.
#'
#' @section The separate steps:
#' The steps of [isotonicTree()] are also available one by one.
#' [classificationTree()] and [regressionTree()] grow a tree,
#' [pruneSequence()] and [pruneTree()] give the trees of its pruning sequence,
#' and [selectTree()] selects one of them by cross-validation. [relabel()] and
#' [ict()] make a tree monotone with solvers that are built into the package in
#' C++. The one for means can also be used on its own, for any set of values
#' with an order between them, through [isotonicRegression()].
#'
#' @examples
#' # The volume of a tree increases with its girth and its height
#' set.seed(1)
#' tree <- isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3)
#' tree
#' plot(tree)
#' predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
"_PACKAGE"

## usethis namespace: start
#' @importFrom Rcpp sourceCpp
## usethis namespace: end

## usethis namespace: start
#' @useDynLib isotonicTrees, .registration = TRUE
## usethis namespace: end
NULL
