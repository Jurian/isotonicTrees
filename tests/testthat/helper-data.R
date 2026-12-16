# Data sets, grown trees and check functions shared by the test files.
# testthat runs this file before every test file. A parallel test process runs
# it before R has attached its default packages, so functions and data of those
# packages are named with their package.

# Whether a suggested package can be used. Setting the environment variable
# ISOTONICTREES_HIDE_SUGGESTS to a comma-separated list of package names makes
# the tests behave as if those packages were not installed.
hasSuggested <- function(package) {
  hidden <- strsplit(Sys.getenv("ISOTONICTREES_HIDE_SUGGESTS"), ",")[[1]]
  requireNamespace(package, quietly = TRUE) && !(package %in% hidden)
}
skipWithout <- function(package) {
  testthat::skip_if_not(hasSuggested(package), paste(package, "is not available"))
}

# Switches the hints of the package on until the calling test ends. setup.R
# switches them off for the test run.
showHints <- function(env = parent.frame()) {
  before <- options(isotonicTrees.hints = TRUE)
  withr::defer(options(before), env)
}

# --- iris: four numeric features ----------------------------------------------

iris.X <- datasets::iris[, 1:4]
iris.y <- datasets::iris$Species
iris.tree <- classificationTree(X = iris.X, y = iris.y, monotoneCols = rep(TRUE, ncol(iris.X)), minLeafSize = 10)

# --- credit: numeric and two-level factor features ----------------------------

credit <- data.frame(
  age     = c(22, 46, 24, 25, 29, 45, 63, 36, 23, 50),
  married = factor(c("no", "no", "yes", "no", "yes", "yes", "yes", "yes", "no", "yes")),
  house   = factor(c("no", "yes", "yes", "no", "yes", "yes", "yes", "no", "yes", "yes")),
  income  = c(28000, 32000, 24000, 27000, 32000, 30000, 58000, 52000, 40000, 28000),
  gender  = factor(c("male", "female", "male", "male", "female", "female", "male", "male", "female", "female")),
  class   = factor(c("bad", "bad", "bad", "bad", "bad", "good", "good", "good", "good", "good"))
)
credit.X <- credit[, 1:4]
credit.y <- credit$class
credit.tree <- classificationTree(X = credit.X, y = credit.y, monotoneCols = rep(FALSE, ncol(credit.X)), minLeafSize = 2)

credit.ordered <- credit.X
credit.ordered$married <- factor(credit.ordered$married, levels = c("no", "yes"), ordered = TRUE)
credit.ordered$house <- factor(credit.ordered$house, levels = c("no", "yes"), ordered = TRUE)

# --- a three-level factor that separates the classes --------------------------

set.seed(5)
levels.X <- data.frame(f = factor(sample(c("a", "b", "c"), 60, replace = TRUE)), z = stats::runif(60))
levels.y <- factor(ifelse(levels.X$f == "b", "lo", "hi"), levels = c("lo", "hi"))
unordered.tree <- classificationTree(X = levels.X, y = levels.y, monotoneCols = c(FALSE, FALSE), minLeafSize = 5)
ordered.tree <- classificationTree(X = levels.X, y = levels.y, monotoneCols = c(TRUE, FALSE), minLeafSize = 5)

# --- monotone benchmark data: Boston Housing and CPU Performance --------------
# Pre-processing as in section 5.2 of the ICT paper. The data come from MASS,
# so the tests that use them are skipped without it.

# A numeric response is cut into four classes of roughly equal size
fourClasses <- function(response) {
  cut(response, breaks = stats::quantile(response, 0:4 / 4), include.lowest = TRUE, labels = c("q1", "q2", "q3", "q4"))
}

# A feature with a decreasing relation to the response is flipped, so that
# every feature has an increasing relation
makeIncreasing <- function(X, response) {
  for (feature in names(X)) {
    x <- X[[feature]]
    if (stats::cor(x, response) < 0) X[[feature]] <- max(x) - x + min(x)
  }
  X
}

if (hasSuggested("MASS")) {
  boston.response <- MASS::Boston$medv
  boston.X <- makeIncreasing(MASS::Boston[, names(MASS::Boston) != "medv"], boston.response)
  boston.y <- fourClasses(boston.response)
  boston.tree <- classificationTree(X = boston.X, y = boston.y, monotoneCols = rep(TRUE, ncol(boston.X)), minLeafSize = 20)

  # Vendor name, model name and the published estimate are not features
  cpus.response <- MASS::cpus$perf
  cpus.X <- makeIncreasing(MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")], cpus.response)
  cpus.y <- fourClasses(cpus.response)
  cpus.tree <- classificationTree(X = cpus.X, y = cpus.y, monotoneCols = rep(TRUE, ncol(cpus.X)), minLeafSize = 10)

  # Boston on two features. lstat is flipped, so larger values mean a smaller
  # share of lower-status households.
  rooms.X <- boston.X[, c("rm", "lstat")]
  rooms.tree <- classificationTree(X = rooms.X, y = boston.y, monotoneCols = c(TRUE, TRUE), minLeafSize = 20)

  # The benchmark trees with their data
  benchmarks <- list(
    boston = list(tree = boston.tree, X = boston.X, y = boston.y),
    cpus = list(tree = cpus.tree, X = cpus.X, y = cpus.y),
    rooms = list(tree = rooms.tree, X = rooms.X, y = boston.y)
  )
}

# --- trees built by hand ------------------------------------------------------

# The example of sections 2 and 4.2 of the ICT paper: four leaves t4 to t7 in
# a total order, with t5 labelled 3 and t6 labelled 2
paper.classes <- c("1", "2", "3")
paper.counts <- rbind(c(50, 50, 50), c(40, 20, 20), c(10, 30, 30),
                      c(35, 15, 5), c(5, 5, 15), c(10, 20, 5), c(0, 10, 25))
paper.tree <- structure(list(
  nodes = data.frame(
    node = 1:7, parent = c(NA, 1L, 1L, 2L, 2L, 3L, 3L), left = c(2L, 4L, 6L, NA, NA, NA, NA),
    right = c(3L, 5L, 7L, NA, NA, NA, NA), leaf = c(FALSE, FALSE, FALSE, TRUE, TRUE, TRUE, TRUE),
    n = as.integer(rowSums(paper.counts)),
    label = factor(c("2", "1", "2", "1", "3", "2", "3"), levels = paper.classes),
    n_1 = paper.counts[, 1], n_2 = paper.counts[, 2], n_3 = paper.counts[, 3]
  ),
  leafOrder = data.frame(lower = 4:6, upper = 5:7),
  monotone = c(X1 = TRUE, X2 = TRUE),
  classes = paper.classes,
  features = list(X1 = list(type = "numeric", levels = NULL), X2 = list(type = "numeric", levels = NULL)),
  control = list(minLeafSize = 1L)
), class = "isotonicTree")

# Two leaves that pool to a share of exactly one half
tie.tree <- structure(list(
  nodes = data.frame(
    node = 1:3, parent = c(NA, 1L, 1L), left = c(2L, NA, NA), right = c(3L, NA, NA),
    leaf = c(FALSE, TRUE, TRUE), n = c(8L, 4L, 4L),
    label = factor(c("1", "2", "1"), levels = c("1", "2")),
    n_1 = c(4, 1, 3), n_2 = c(4, 3, 1)
  ),
  leafOrder = data.frame(lower = 2L, upper = 3L),
  monotone = c(X1 = TRUE), classes = c("1", "2"),
  features = list(X1 = list(type = "numeric", levels = NULL)),
  control = list(minLeafSize = 1L)
), class = "isotonicTree")

# --- check functions ----------------------------------------------------------

# Predicting the training data must reproduce what the grower recorded: every
# row ends in a leaf, the class counts of the rows in a leaf equal the class
# counts of that leaf, and every row lies within the bounds of its leaf. The
# first function adds this to collected checks (helper-checks.R), the second is
# an expectation of its own.
checkConsistentPredictions <- function(checks, tree, X, y) {
  nodes <- tree$nodes
  leafNodes <- nodes$node[nodes$leaf]
  leaves <- predict(tree, X, type = "node")
  at <- match(leaves, nodes$node)

  checks$same(length(leaves), nrow(X))
  checks$true(all(leaves %in% leafNodes))

  counts <- table(factor(leaves, levels = leafNodes), y)
  recorded <- as.matrix(nodes[nodes$leaf, paste0("n_", tree$classes)])
  checks$true(all(counts == recorded))

  for (feature in names(X)) {
    x <- X[[feature]]
    if (!is.numeric(x)) next
    checks$true(all(x >= nodes[[paste0(feature, "_min")]][at]))
    checks$true(all(x < nodes[[paste0(feature, "_max")]][at]))
  }

  labels <- predict(tree, X)
  checks$true(is.factor(labels))
  checks$same(levels(labels), tree$classes)
  checks$same(labels, nodes$label[at])
}
expectConsistentPredictions <- function(tree, X, y) {
  checks <- newChecks()
  checkConsistentPredictions(checks, tree, X, y)
  expectChecks(checks)
}

# The absolute error of a tree on its training data, from the class counts of
# its leaves: every observation of class j in a leaf with label c costs |j - c|
absoluteError <- function(tree) {
  nodes <- tree$nodes[tree$nodes$leaf, ]
  counts <- as.matrix(nodes[paste0("n_", tree$classes)])
  sum(counts * abs(outer(as.integer(nodes$label), seq_along(tree$classes), "-")))
}

# The kinds of conditions, "message" or "warning", that an expression signals
conditionsOf <- function(expression) {
  caught <- character(0)
  withCallingHandlers(
    expression,
    message = function(m) { caught <<- c(caught, "message"); invokeRestart("muffleMessage") },
    warning = function(w) { caught <<- c(caught, "warning"); invokeRestart("muffleWarning") }
  )
  caught
}

# Draws on a device that discards the drawing
drawQuietly <- function(expression) {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  invisible(expression)
}

# The pairs of an order on leaves, sorted, as a data frame of integers
sortPairs <- function(pairs) {
  pairs <- pairs[order(pairs$lower, pairs$upper), , drop = FALSE]
  data.frame(lower = as.integer(pairs$lower), upper = as.integer(pairs$upper))
}

# The order on the leaves, computed from scratch from the bounds of the leaves.
# Only for trees on numeric features.
orderFromBounds <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  both <- expand.grid(a = seq_len(nrow(leaves)), b = seq_len(nrow(leaves)))
  both <- both[both$a != both$b, ]
  ordered <- rep(any(tree$monotone), nrow(both))
  for (feature in names(tree$features)) {
    lower <- leaves[[paste0(feature, "_min")]]
    upper <- leaves[[paste0(feature, "_max")]]
    startsBelow <- lower[both$a] < upper[both$b]
    if (tree$monotone[[feature]]) {
      ordered <- ordered & startsBelow
    } else {
      ordered <- ordered & startsBelow & lower[both$b] < upper[both$a]
    }
  }
  sortPairs(data.frame(lower = leaves$node[both$a[ordered]], upper = leaves$node[both$b[ordered]]))
}
