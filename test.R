# Manual checks for the classification tree.
# Run from the package root.

devtools::load_all(".")
library(rpart)

# --- iris: four numeric features ---------------------------------------------

iris.X <- iris[, 1:4]
iris.y <- iris$Species

iris.tree <- classificationTree(X = iris.X, y = iris.y, monotoneCols = rep(TRUE, ncol(iris.X)), minLeafSize = 10)
print(iris.tree)

# The tree object carries its classes, features and settings
stopifnot(
  inherits(iris.tree, "isotonicTree"),
  identical(names(iris.tree), c("nodes", "leafOrder", "monotone", "classes", "features", "control")),
  is.data.frame(iris.tree$nodes),
  identical(iris.tree$classes, levels(iris.y)),
  identical(names(iris.tree$features), names(iris.X)),
  iris.tree$features$Sepal.Length$type == "numeric",
  iris.tree$control$minLeafSize == 10
)

# Reference tree with the same criterion (Gini) and the same minimum leaf size.
# The first two splits should be identical. rpart stops earlier further down.
iris.rpart <- rpart(
  Species ~ ., data = iris, method = "class", parms = list(split = "gini"),
  control = rpart.control(minsplit = 20, minbucket = 10, cp = 0, maxcompete = 0, maxsurrogate = 0, xval = 0)
)
print(iris.rpart)

# --- credit: numeric and two-level factor features ---------------------------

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
print(credit.tree)
stopifnot(
  credit.tree$features$married$type == "factor",
  identical(credit.tree$features$married$levels, levels(credit$married)),
  is.null(credit.tree$features$age$levels)
)

# A bare node table is no tree
stopifnot(inherits(try(leafOrder(credit.tree$nodes), silent = TRUE), "try-error"))

# The two trees should be identical: income < 36000, then age < 37
credit.rpart <- rpart(
  class ~ age + married + house + income, data = credit, method = "class", parms = list(split = "gini"),
  control = rpart.control(minsplit = 4, minbucket = 2, cp = 0, maxcompete = 0, maxsurrogate = 0, xval = 0)
)
print(credit.rpart)

# --- a three-level factor that separates the classes -------------------------

set.seed(5)
levels.X <- data.frame(f = factor(sample(c("a", "b", "c"), 60, replace = TRUE)), z = runif(60))
levels.y <- factor(ifelse(levels.X$f == "b", "lo", "hi"), levels = c("lo", "hi"))

# Unordered: one split that sends level b to the left child
unordered.tree <- classificationTree(X = levels.X, y = levels.y, monotoneCols = c(FALSE, FALSE), minLeafSize = 5)
print(unordered.tree)
stopifnot(sum(unordered.tree$nodes$leaf) == 2, unordered.tree$nodes$splitLevels[1] == "b")

# Declared monotone: the factor is treated as ordered (a < b < c), so two splits are needed
ordered.tree <- classificationTree(X = levels.X, y = levels.y, monotoneCols = c(TRUE, FALSE), minLeafSize = 5)
print(ordered.tree$nodes[, c("node", "parent", "leaf", "n", "splitVar", "splitValue", "label", "f_min", "f_max")])
stopifnot(sum(ordered.tree$nodes$leaf) == 3)

# --- monotone benchmark data: Boston Housing and CPU Performance --------------
# Pre-processing as in section 5.2 of the ICT paper.

# A numeric response is cut into four classes of roughly equal size
fourClasses <- function(response) {
  cut(response, breaks = quantile(response, 0:4 / 4), include.lowest = TRUE, labels = c("q1", "q2", "q3", "q4"))
}

# A feature with a decreasing relation to the response is flipped, so that
# every feature has an increasing relation
makeIncreasing <- function(X, response) {
  for (feature in names(X)) {
    x <- X[[feature]]
    if (cor(x, response) < 0) X[[feature]] <- max(x) - x + min(x)
  }
  X
}

boston.response <- MASS::Boston$medv
boston.X <- makeIncreasing(MASS::Boston[, names(MASS::Boston) != "medv"], boston.response)
boston.y <- fourClasses(boston.response)

boston.tree <- classificationTree(X = boston.X, y = boston.y, monotoneCols = rep(TRUE, ncol(boston.X)), minLeafSize = 20)
cat("Boston:", sum(boston.tree$nodes$leaf), "leaves,", nrow(leafOrder(boston.tree)), "ordered pairs,",
    nrow(monotoneViolations(boston.tree)), "violating pairs\n")
print(monotoneViolations(boston.tree))

# Vendor name, model name and the published estimate are not features
cpus.response <- MASS::cpus$perf
cpus.X <- makeIncreasing(MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")], cpus.response)
cpus.y <- fourClasses(cpus.response)

cpus.tree <- classificationTree(X = cpus.X, y = cpus.y, monotoneCols = rep(TRUE, ncol(cpus.X)), minLeafSize = 10)
cat("CPU:", sum(cpus.tree$nodes$leaf), "leaves,", nrow(leafOrder(cpus.tree)), "ordered pairs,",
    nrow(monotoneViolations(cpus.tree)), "violating pairs\n")
print(monotoneViolations(cpus.tree))

# Boston on two features, drawn as a partition. lstat is flipped, so larger
# values on its axis mean a smaller share of lower-status households.
rooms.X <- boston.X[, c("rm", "lstat")]
rooms.tree <- classificationTree(X = rooms.X, y = boston.y, monotoneCols = c(TRUE, TRUE), minLeafSize = 20)
cat("Boston, rm and lstat:", sum(rooms.tree$nodes$leaf), "leaves,", nrow(monotoneViolations(rooms.tree)), "violating pairs\n")
plotPartition(rooms.tree, rooms.X, boston.y, corners = TRUE, violations = TRUE, main = "Boston: rooms and flipped lstat")

# --- tree diagrams ------------------------------------------------------------

plot(iris.tree, main = "iris")
plot(credit.tree, main = "credit")
plot(unordered.tree, main = "Unordered factor")
plot(ordered.tree, main = "Factor treated as ordered")
plot(rooms.tree, main = "Boston: rooms and flipped lstat")
plot(boston.tree, main = "Boston: all features")

# --- prediction ---------------------------------------------------------------

# Predicting the training data must reproduce what the grower recorded: every
# row ends in a leaf, the class counts of the rows in a leaf equal the class
# counts of that leaf, and every row lies within the bounds of its leaf.
checkPredictions <- function(tree, X, y) {
  nodes <- tree$nodes
  leafNodes <- nodes$node[nodes$leaf]
  leaves <- predict(tree, X, type = "node")
  at <- match(leaves, nodes$node)

  stopifnot(length(leaves) == nrow(X), all(leaves %in% leafNodes))

  counts <- table(factor(leaves, levels = leafNodes), y)
  recorded <- as.matrix(nodes[nodes$leaf, paste0("n_", tree$classes)])
  stopifnot(all(counts == recorded))

  for (feature in names(X)) {
    x <- X[[feature]]
    if (!is.numeric(x)) next
    stopifnot(all(x >= nodes[[paste0(feature, "_min")]][at]), all(x < nodes[[paste0(feature, "_max")]][at]))
  }

  labels <- predict(tree, X)
  stopifnot(is.factor(labels), identical(levels(labels), tree$classes), identical(labels, nodes$label[at]))
}

checkPredictions(iris.tree, iris.X, iris.y)
checkPredictions(credit.tree, credit.X, credit.y)
checkPredictions(unordered.tree, levels.X, levels.y)
checkPredictions(ordered.tree, levels.X, levels.y)
checkPredictions(boston.tree, boston.X, boston.y)
checkPredictions(cpus.tree, cpus.X, cpus.y)
checkPredictions(rooms.tree, rooms.X, boston.y)

# A value equal to a split value goes to the right child, a value just below
# it to the left child. The root of the iris tree splits Petal.Length at 2.45
# and its left child, node 2, is a leaf.
onSplit <- iris.X[c(1, 1), ]
onSplit$Petal.Length <- c(2.45, 2.45 - 1e-9)
stopifnot(identical(predict(iris.tree, onSplit, type = "node") == 2L, c(FALSE, TRUE)))

# The order and the number of columns of the new data do not matter, integers
# are accepted for a numeric feature and a factor may be given as text
shuffled <- cbind(extra = 1, credit.X[, 4:1])
shuffled$age <- as.integer(shuffled$age)
shuffled$married <- as.character(shuffled$married)
stopifnot(identical(predict(credit.tree, shuffled), predict(credit.tree, credit.X)))

# A factor with its levels in another order is matched by level name
reversed <- levels.X
reversed$f <- factor(reversed$f, levels = c("c", "b", "a"))
stopifnot(
  identical(predict(unordered.tree, reversed), predict(unordered.tree, levels.X)),
  identical(predict(ordered.tree, reversed), predict(ordered.tree, levels.X))
)

# No rows give an empty result
stopifnot(length(predict(iris.tree, iris.X[0, ])) == 0, length(predict(iris.tree, iris.X[0, ], type = "node")) == 0)

# New data the tree cannot handle is refused with an error
fails <- function(expression) inherits(try(expression, silent = TRUE), "try-error")
unseenLevel <- transform(credit.X[1, ], married = "widowed")
missingValue <- transform(credit.X[1, ], income = NA_real_)
stopifnot(
  fails(predict(credit.tree, unseenLevel)),
  fails(predict(credit.tree, missingValue)),
  fails(predict(credit.tree, credit.X[, c("age", "income")])),
  fails(predict(credit.tree, transform(credit.X, age = as.character(age)))),
  fails(predict(credit.tree, as.matrix(credit.X)))
)
cat("Prediction checks passed\n")

# --- the partition through plot() ---------------------------------------------

# The data may hold more columns than the two features of the tree
plot(rooms.tree, type = "partition", X = boston.X, y = boston.y, corners = TRUE,
     main = "Boston: partition through plot()")

# Without the data, or for a tree on more than two features, there is no partition
stopifnot(
  fails(plot(rooms.tree, type = "partition")),
  fails(plot(iris.tree, type = "partition", X = iris.X, y = iris.y)),
  fails(plot(unordered.tree, type = "partition", X = levels.X, y = levels.y)),
  fails(plotPartition(rooms.tree, boston.X[, "rm", drop = FALSE], boston.y))
)

# --- isotonic regression on a partial order ----------------------------------

# The example of section 4.2 of the ICT paper. Four leaves t4 to t7 in a total
# order, with their class counts for the classes 1, 2 and 3.
paper.counts <- rbind(t4 = c(35, 15, 5), t5 = c(5, 5, 15), t6 = c(10, 20, 5), t7 = c(0, 10, 25))
paper.n <- rowSums(paper.counts)
paper.F1 <- paper.counts[, 1] / paper.n
paper.F2 <- (paper.counts[, 1] + paper.counts[, 2]) / paper.n
paper.order <- cbind(lower = 1:3, upper = 2:4)

# The cumulative shares must decrease along the order, so the pairs are reversed.
# The paper pools t5 and t6 to 1/4 for the first class and to 2/3 for the first two.
paper.F1star <- isotonicRegression(paper.F1, paper.n, paper.order[, 2:1])
paper.F2star <- isotonicRegression(paper.F2, paper.n, paper.order[, 2:1])
print(rbind(F1 = paper.F1, F1star = paper.F1star, F2 = paper.F2, F2star = paper.F2star))
stopifnot(
  all.equal(unname(paper.F1star), c(35 / 55, 1 / 4, 1 / 4, 0)),
  all.equal(unname(paper.F2star), c(50 / 55, 2 / 3, 2 / 3, 10 / 35))
)

# A total order without weights: the result of stats::isoreg()
set.seed(11)
chain.values <- cumsum(rnorm(200))
chain.pairs <- cbind(1:199, 2:200)
stopifnot(all.equal(isotonicRegression(chain.values, NULL, chain.pairs), isoreg(chain.values)$yf))

# Values that respect the order already are returned unchanged
stopifnot(identical(isotonicRegression(sort(chain.values), NULL, chain.pairs), sort(chain.values)))

# Random partial orders: points in the plane, where one point precedes another
# when it is smaller in both coordinates. The exact solver is compared with the
# quadratic programming solver.
randomOrder <- function(n) {
  x <- runif(n)
  y <- runif(n)
  pairs <- which(outer(x, x, "<") & outer(y, y, "<"), arr.ind = TRUE)
  unname(pairs)
}

set.seed(12)
largestDifference <- 0
for (repetition in 1:200) {
  n <- sample(2:40, 1)
  pairs <- randomOrder(n)
  values <- round(rnorm(n), 1)  # Rounded, so that ties occur
  weights <- sample(1:20, n, replace = TRUE)

  exact <- isotonicRegression(values, weights, pairs)
  quadratic <- isotonicRegressionQP(values, weights, pairs)

  # The fitted values respect every pair, and the two solvers agree
  stopifnot(all(exact[pairs[, 1]] <= exact[pairs[, 2]]))
  largestDifference <- max(largestDifference, abs(exact - quadratic))
}
cat("Largest difference between the exact and the quadratic solver:", largestDifference, "\n")
stopifnot(largestDifference < 1e-8)

# --- relabelling --------------------------------------------------------------

# The absolute error of a tree on its training data, from the class counts of
# its leaves: every observation of class j in a leaf with label c costs |j - c|
absoluteError <- function(tree) {
  nodes <- tree$nodes[tree$nodes$leaf, ]
  counts <- as.matrix(nodes[paste0("n_", tree$classes)])
  sum(counts * abs(outer(as.integer(nodes$label), seq_along(tree$classes), "-")))
}

# The example of sections 2 and 4.2 of the ICT paper, built by hand: four
# leaves t4 to t7 in a total order, with t5 labelled 3 and t6 labelled 2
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

paper.relabelled <- relabel(paper.tree)
print(paper.relabelled)
stopifnot(
  nrow(monotoneViolations(paper.tree)) == 1,
  nrow(monotoneViolations(paper.relabelled)) == 0,
  identical(as.character(paper.relabelled$nodes$label[4:7]), c("1", "2", "2", "3")),
  identical(paper.relabelled$nodes$grownLabel, paper.tree$nodes$label),
  absoluteError(paper.tree) == 65,
  absoluteError(paper.relabelled) == 70,
  isTRUE(paper.relabelled$control$relabelled)
)

# Relabelling twice changes nothing, and a monotone tree keeps its labels
stopifnot(
  identical(relabel(paper.relabelled), paper.relabelled),
  identical(relabel(iris.tree)$nodes$label, iris.tree$nodes$label)
)

# The benchmark trees become monotone, at a small cost in training error
for (name in c("boston", "cpus", "rooms")) {
  grown <- get(paste0(name, ".tree"))
  relabelled <- relabel(grown)
  changed <- sum(relabelled$nodes$label != relabelled$nodes$grownLabel)
  cat(name, ": ", changed, " leaves relabelled, absolute error ", absoluteError(grown), " -> ",
      absoluteError(relabelled), "\n", sep = "")
  stopifnot(
    nrow(monotoneViolations(relabelled)) == 0,
    absoluteError(relabelled) >= absoluteError(grown),
    identical(relabelled$nodes$label[!relabelled$nodes$leaf], grown$nodes$label[!grown$nodes$leaf])
  )
}

# Predictions follow the new labels
rooms.relabelled <- relabel(rooms.tree)
checkPredictions(rooms.relabelled, rooms.X, boston.y)
stopifnot(any(predict(rooms.relabelled, rooms.X) != predict(rooms.tree, rooms.X)))

# Optimality: on small trees, no monotone labelling of the leaves has a lower
# absolute error than the relabelling. Every labelling is tried.
bestMonotoneError <- function(tree) {
  nodes <- tree$nodes
  leaves <- nodes$node[nodes$leaf]
  counts <- as.matrix(nodes[nodes$leaf, paste0("n_", tree$classes)])
  k <- length(tree$classes)
  labellings <- as.matrix(expand.grid(rep(list(seq_len(k)), length(leaves))))
  lower <- match(tree$leafOrder$lower, leaves)
  upper <- match(tree$leafOrder$upper, leaves)
  monotone <- rowSums(labellings[, lower, drop = FALSE] > labellings[, upper, drop = FALSE]) == 0
  costs <- abs(outer(seq_len(k), seq_len(k), "-"))
  errors <- apply(labellings[monotone, , drop = FALSE], 1, function(labels) sum(counts * costs[labels, ]))
  min(errors)
}

set.seed(13)
withViolations <- 0
for (repetition in 1:40) {
  # Noisy labels in four classes, so that most trees violate monotonicity.
  # Every second tree is monotone in one feature only.
  n <- 100
  small.X <- data.frame(a = runif(n), b = runif(n))
  small.y <- cut(small.X$a + small.X$b + rnorm(n, sd = 1.5), 4, labels = c("c1", "c2", "c3", "c4"))
  small.monotone <- if (repetition %% 2 == 0) c(TRUE, TRUE) else c(TRUE, FALSE)
  small.tree <- classificationTree(small.X, small.y, small.monotone, minLeafSize = 12)
  if (sum(small.tree$nodes$leaf) > 8) next
  withViolations <- withViolations + (nrow(monotoneViolations(small.tree)) > 0)
  stopifnot(abs(absoluteError(relabel(small.tree)) - bestMonotoneError(small.tree)) < 1e-9)
}
cat("Optimality checked on 40 small trees,", withViolations, "of them with violations\n")
stopifnot(withViolations >= 20)

# --- isotonicTree(): growing and making monotone in one call -----------------

stopifnot(
  identical(isotonicTree(boston.X, boston.y, minLeafSize = 20),
            ict(classificationTree(boston.X, boston.y, rep(TRUE, ncol(boston.X)), 20))),
  identical(isotonicTree(boston.X, boston.y, monotone = c("rm", "lstat"), minLeafSize = 20),
            isotonicTree(boston.X, boston.y, monotone = names(boston.X) %in% c("rm", "lstat"), minLeafSize = 20))
)

# The messages and warnings about plain factors
conditionsOf <- function(expression) {
  caught <- character(0)
  withCallingHandlers(
    expression,
    message = function(m) { caught <<- c(caught, "message"); invokeRestart("muffleMessage") },
    warning = function(w) { caught <<- c(caught, "warning"); invokeRestart("muffleWarning") }
  )
  caught
}

credit.ordered <- credit.X
credit.ordered$married <- factor(credit.ordered$married, levels = c("no", "yes"), ordered = TRUE)
credit.ordered$house <- factor(credit.ordered$house, levels = c("no", "yes"), ordered = TRUE)

stopifnot(
  # Default: the plain factors are left out of the constraint, with a message
  identical(conditionsOf(isotonicTree(credit.X, credit.y, minLeafSize = 2)), "message"),
  # A plain factor marked monotone explicitly gives a warning
  identical(conditionsOf(isotonicTree(credit.X, credit.y, monotone = c("age", "married"), minLeafSize = 2)),
            "warning"),
  # Ordered factors are monotone without a word
  identical(conditionsOf(isotonicTree(credit.ordered, credit.y, minLeafSize = 2)), character(0)),
  fails(isotonicTree(credit.X, credit.y, monotone = "salary"))
)

quiet.tree <- suppressMessages(isotonicTree(credit.X, credit.y, minLeafSize = 2))
ordered.credit.tree <- isotonicTree(credit.ordered, credit.y, minLeafSize = 2)
stopifnot(
  identical(unname(quiet.tree$monotone), c(TRUE, FALSE, FALSE, TRUE)),
  identical(unname(ordered.credit.tree$monotone), rep(TRUE, 4)),
  ordered.credit.tree$features$married$type == "ordered",
  quiet.tree$features$married$type == "factor"
)
checkPredictions(ordered.credit.tree, credit.ordered, credit.y)
print(ordered.credit.tree)
plot(ordered.credit.tree, main = "Credit with ordered factors")
cat("Relabelling checks passed\n")

# --- the solver argument ------------------------------------------------------

# The quadratic programming solver gives the same labels as the built-in one
for (name in c("paper", "boston", "cpus", "rooms")) {
  grown <- get(paste0(name, ".tree"))
  exact <- relabel(grown)
  quadratic <- relabel(grown, solver = isotonicRegressionQP)
  stopifnot(identical(quadratic$nodes$label, exact$nodes$label), quadratic$control$solver == "custom",
            exact$control$solver == "maxflow")
}
stopifnot(identical(
  isotonicTree(boston.X, boston.y, minLeafSize = 20, solver = isotonicRegressionQP)$nodes,
  isotonicTree(boston.X, boston.y, minLeafSize = 20)$nodes
))

# A solver receives the shares, the leaf sizes and the reversed pairs counted from 1
seen <- list()
recordingSolver <- function(values, weights, pairs) {
  seen[[length(seen) + 1]] <<- list(values = values, weights = weights, pairs = pairs)
  isotonicRegression(values, weights, pairs)
}
relabel(paper.tree, solver = recordingSolver)
stopifnot(
  length(seen) == 2,
  all.equal(seen[[1]]$values, c(35 / 55, 5 / 25, 10 / 35, 0)),
  all.equal(seen[[2]]$values, c(50 / 55, 10 / 25, 30 / 35, 10 / 35)),
  identical(seen[[1]]$weights, c(55, 25, 35, 35)),
  identical(seen[[1]]$pairs, cbind(2:4, 1:3))
)

# A solver that returns the wrong thing is refused, and an unknown name too
stopifnot(
  fails(relabel(paper.tree, solver = function(values, weights, pairs) values[-1])),
  fails(relabel(paper.tree, solver = function(values, weights, pairs) rep(NA_real_, length(values)))),
  fails(relabel(paper.tree, solver = "pava")),
  fails(isotonicTree(boston.X, boston.y, solver = 42))
)
cat("Solver checks passed\n")

# An approximate solver gives the exact labels when its error stays within
# 1 / (4n), also at a tie: here the two leaves pool to a share of exactly 1/2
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
stopifnot(identical(as.character(relabel(tie.tree)$nodes$label), c("1", "1", "1")))

# Solvers that miss the exact answer by up to 0.8 / (4n), downwards or at random
observationsOf <- function(tree) sum(tree$nodes$n[tree$nodes$leaf])
slightlyLow <- function(n) function(values, weights, pairs) isotonicRegression(values, weights, pairs) - 0.8 / (4 * n)
slightlyNoisy <- function(n) function(values, weights, pairs) {
  isotonicRegression(values, weights, pairs) + runif(length(values), -0.8, 0.8) / (4 * n)
}
set.seed(14)
for (name in c("tie", "paper", "boston", "cpus", "rooms")) {
  grown <- get(paste0(name, ".tree"))
  n <- observationsOf(grown)
  exact <- relabel(grown)$nodes$label
  stopifnot(
    identical(relabel(grown, solver = slightlyLow(n))$nodes$label, exact),
    identical(relabel(grown, solver = slightlyNoisy(n))$nodes$label, exact)
  )
}

# A solver that misses by far more than 1 / (2n) can change the labels. This
# one ignores the constraints, so the leaves keep the labels from growing.
ignoresOrder <- function(values, weights, pairs) values
stopifnot(
  identical(relabel(boston.tree, solver = ignoresOrder)$nodes$label, boston.tree$nodes$label),
  !identical(relabel(boston.tree, solver = ignoresOrder)$nodes$label, relabel(boston.tree)$nodes$label)
)
cat("Tolerance checks passed\n")

# --- ICT: relabelling and pruning ---------------------------------------------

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

# The order computed from bounds agrees with the grower's order
for (name in c("iris", "boston", "cpus", "rooms")) {
  grown <- get(paste0(name, ".tree"))
  stopifnot(identical(orderFromBounds(grown), sortPairs(grown$leafOrder)))
}

# Algorithm 1 of the paper, written out in R. The order is recomputed from the
# bounds after every prune, and one node is pruned at a time.
smallestMedianOf <- function(counts) which(2 * cumsum(counts) >= sum(counts))[1]
referenceICT <- function(tree) {
  tree$nodes <- withGrownLabel(tree$nodes)
  repeat {
    if (nrow(monotoneViolations(tree)) == 0) return(tree)
    tree <- relabel(tree)
    repeat {
      nodes <- tree$nodes
      leftRow <- match(nodes$left, nodes$node)
      rightRow <- match(nodes$right, nodes$node)
      candidates <- which(!nodes$leaf & nodes$leaf[leftRow] & nodes$leaf[rightRow] &
                            nodes$label[leftRow] == nodes$label[rightRow])
      if (length(candidates) == 0) break
      k <- candidates[1]
      children <- c(leftRow[k], rightRow[k])
      counts <- unlist(nodes[k, paste0("n_", tree$classes)])
      nodes$leaf[k] <- TRUE
      nodes$label[k] <- tree$classes[smallestMedianOf(counts)]
      nodes[k, c("left", "right", "splitVar", "splitValue", "splitLevels")] <- NA
      nodes$splitCodes[k] <- list(NULL)
      nodes <- nodes[-children, ]
      row.names(nodes) <- NULL
      tree$nodes <- nodes
      tree$leafOrder <- orderFromBounds(tree)
    }
  }
}

# Sibling leaves with the same label
equalSiblings <- function(tree) {
  nodes <- tree$nodes
  leftRow <- match(nodes$left, nodes$node)
  rightRow <- match(nodes$right, nodes$node)
  sum(!nodes$leaf & nodes$leaf[leftRow] & nodes$leaf[rightRow] & nodes$label[leftRow] == nodes$label[rightRow],
      na.rm = TRUE)
}

# Checks ict() on a grown tree against the reference and the invariants
checkICT <- function(grown, X, y) {
  result <- ict(grown)
  reference <- referenceICT(grown)
  stopifnot(
    identical(result$nodes, reference$nodes),
    identical(sortPairs(result$leafOrder), sortPairs(reference$leafOrder)),
    identical(sortPairs(result$leafOrder), orderFromBounds(result)),
    nrow(monotoneViolations(result)) == 0,
    nrow(monotoneViolations(grown)) == 0 || equalSiblings(result) == 0,
    sum(result$nodes$leaf) == sum(grown$nodes$leaf) - result$control$ict$merged
  )
  checkPredictions(result, X, y)
  result
}

# The paper example has no sibling leaves with the same label after
# relabelling, so ICT gives the relabelled tree
paper.ict <- ict(paper.tree)
stopifnot(
  identical(paper.ict$nodes, relabel(paper.tree)$nodes),
  paper.ict$control$ict$rounds == 1,
  paper.ict$control$ict$merged == 0
)

# A tree that is monotone when grown is returned as it is, also when sibling
# leaves share a label, as in the paper
iris.ict <- ict(iris.tree)
stopifnot(
  identical(iris.ict$nodes$label, iris.tree$nodes$label),
  identical(iris.ict$nodes$node, iris.tree$nodes$node),
  equalSiblings(iris.ict) > 0,
  iris.ict$control$ict$rounds == 0
)

# The benchmark trees
for (name in c("boston", "cpus", "rooms")) {
  grown <- get(paste0(name, ".tree"))
  X <- get(paste0(name, ".X"))
  y <- if (name == "cpus") cpus.y else boston.y
  result <- checkICT(grown, X, y)
  cat(name, ": leaves ", sum(grown$nodes$leaf), " -> ", sum(result$nodes$leaf), ", ",
      result$control$ict$rounds, " rounds, absolute error grown ", absoluteError(grown),
      ", relabelled ", absoluteError(relabel(grown)), ", ICT ", absoluteError(result), "\n", sep = "")
}

# Random trees with noisy labels, monotone in both or in one feature
set.seed(15)
withMerges <- 0
withRounds <- 0
for (repetition in 1:40) {
  n <- 200
  random.X <- data.frame(a = runif(n), b = runif(n))
  random.y <- cut(random.X$a + random.X$b + rnorm(n, sd = 1), 4, labels = c("c1", "c2", "c3", "c4"))
  random.monotone <- if (repetition %% 2 == 0) c(TRUE, TRUE) else c(TRUE, FALSE)
  random.tree <- classificationTree(random.X, random.y, random.monotone, minLeafSize = 8)
  result <- checkICT(random.tree, random.X, random.y)
  withMerges <- withMerges + (result$control$ict$merged > 0)
  withRounds <- withRounds + (result$control$ict$rounds > 1)
}
cat("ICT checked on 40 random trees:", withMerges, "with pruning,", withRounds, "with more than one round\n")
stopifnot(withMerges >= 10, withRounds >= 1)

print(isotonicTree(rooms.X, boston.y, minLeafSize = 20))
cat("ICT checks passed\n")

# --- titles -------------------------------------------------------------------

stopifnot(
  treeTitle(credit.tree) == "Classification tree",
  treeTitle(iris.tree) == "Classification tree, monotone",
  treeTitle(rooms.tree) == "Classification tree, not monotone",
  treeTitle(relabel(rooms.tree)) == "Relabelled classification tree",
  treeTitle(ict(rooms.tree)) == "Isotonic classification tree",
  treeTitle(isotonicTree(rooms.X, boston.y, minLeafSize = 20)) == "Isotonic classification tree",
  partitionTitle(ict(rooms.tree)) == "Leaves of the isotonic classification tree",
  capture.output(print(ict(rooms.tree)))[1] ==
    paste0("Isotonic classification tree: ", nrow(ict(rooms.tree)$nodes), " nodes, ", sum(ict(rooms.tree)$nodes$leaf), " leaves")
)
plot(ict(rooms.tree))
plot(ict(rooms.tree), type = "partition", X = rooms.X, y = boston.y)
cat("Title checks passed\n")

# --- split criterion: the Gini index combined with absolute error ------------

# The impurity of the paper, written out as its double sum
paperImpurity <- function(counts) {
  share <- counts / sum(counts)
  distance <- abs(outer(seq_along(share), seq_along(share), "-"))
  sum(distance * outer(share, share))
}
nodeCounts <- function(tree) as.matrix(tree$nodes[paste0("n_", tree$classes)])

for (name in c("iris", "boston", "cpus", "rooms", "credit")) {
  grown <- get(paste0(name, ".tree"))
  stopifnot(isTRUE(all.equal(grown$nodes$gini, apply(nodeCounts(grown), 1, paperImpurity), tolerance = 1e-12)))
}

# The rows of every node, found by sending the data down the tree. Only for
# trees on numeric features.
rowsOfNodes <- function(tree, X) {
  nodes <- tree$nodes
  rows <- vector("list", nrow(nodes))
  rows[[which(is.na(nodes$parent))]] <- seq_len(nrow(X))
  for (k in seq_len(nrow(nodes))) {
    if (nodes$leaf[k]) next
    goLeft <- X[rows[[k]], nodes$splitVar[k]] < nodes$splitValue[k]
    rows[[match(nodes$left[k], nodes$node)]] <- rows[[k]][goLeft]
    rows[[match(nodes$right[k], nodes$node)]] <- rows[[k]][!goLeft]
  }
  rows
}

# The lowest cost of any admissible split of a set of rows, by brute force
bestSplitCost <- function(X, y, rows, minLeafSize) {
  best <- Inf
  for (feature in names(X)) {
    x <- X[rows, feature]
    for (value in sort(unique(x))[-1]) {
      left <- x < value
      if (sum(left) < minLeafSize || sum(!left) < minLeafSize) next
      cost <- mean(left) * paperImpurity(table(y[rows][left])) + mean(!left) * paperImpurity(table(y[rows][!left]))
      best <- min(best, cost)
    }
  }
  best
}

# Every split of the numeric benchmark trees has the lowest cost of all
# admissible splits of its node, and every leaf that could be split has no
# split that lowers its impurity
for (name in c("boston", "cpus", "rooms")) {
  grown <- get(paste0(name, ".tree"))
  X <- get(paste0(name, ".X"))
  y <- if (name == "cpus") cpus.y else boston.y
  rows <- rowsOfNodes(grown, X)
  stopifnot(identical(lengths(rows), as.integer(grown$nodes$n)))
  for (k in seq_len(nrow(grown$nodes))) {
    minLeafSize <- grown$control$minLeafSize
    if (length(rows[[k]]) < 2 * minLeafSize) next
    best <- bestSplitCost(X, y, rows[[k]], minLeafSize)
    if (grown$nodes$leaf[k]) {
      stopifnot(!(best < grown$nodes$gini[k] - 1e-12))
    } else {
      children <- match(c(grown$nodes$left[k], grown$nodes$right[k]), grown$nodes$node)
      chosen <- sum(grown$nodes$n[children] * grown$nodes$gini[children]) / grown$nodes$n[k]
      stopifnot(abs(chosen - best) < 1e-12)
    }
  }
}

# With two classes the criterion is the ordinary Gini index, so the credit
# tree keeps the splits of rpart: income < 36000, then age < 37
stopifnot(
  identical(credit.tree$nodes$splitVar[!credit.tree$nodes$leaf][1:2], c("income", "age")),
  identical(credit.tree$nodes$splitValue[!credit.tree$nodes$leaf][1:2], c(36000, 37))
)
cat("Criterion checks passed\n")

# --- formula interface --------------------------------------------------------

# The message of the first error or warning of an expression
messageOf <- function(expression) {
  tryCatch({ expression; "" }, error = conditionMessage, warning = conditionMessage)
}

boston.data <- data.frame(boston.X, quartile = boston.y)
formula.tree <- isotonicTree(quartile ~ ., data = boston.data, minLeafSize = 20)
stopifnot(
  identical(formula.tree, isotonicTree(boston.X, boston.y, minLeafSize = 20)),
  identical(isotonicTree(quartile ~ rm + lstat, data = boston.data, minLeafSize = 20),
            isotonicTree(boston.X[c("rm", "lstat")], boston.y, minLeafSize = 20)),
  identical(isotonicTree(quartile ~ . - crim - zn, data = boston.data, minLeafSize = 20),
            isotonicTree(boston.X[setdiff(names(boston.X), c("crim", "zn"))], boston.y, minLeafSize = 20)),
  identical(isotonicTree(quartile ~ rm + lstat + chas, data = boston.data, monotone = c("rm", "lstat"),
                         minLeafSize = 20)$monotone,
            c(rm = TRUE, lstat = TRUE, chas = FALSE)),
  identical(predict(formula.tree, boston.data), predict(formula.tree, boston.X))
)

# Feature names for monotone in the default interface as well
stopifnot(identical(isotonicTree(boston.X, boston.y, monotone = "rm", minLeafSize = 20)$monotone,
                    setNames(names(boston.X) == "rm", names(boston.X))))

# Formulas that are not supported, and other wrong calls
stopifnot(
  grepl("Not supported: log(crim)", messageOf(isotonicTree(quartile ~ log(crim) + rm, data = boston.data)), fixed = TRUE),
  grepl("Not supported: rm:lstat", messageOf(isotonicTree(quartile ~ rm * lstat, data = boston.data)), fixed = TRUE),
  grepl("left side", messageOf(isotonicTree(~ rm, data = boston.data))),
  grepl("left side", messageOf(isotonicTree(log(quartile) ~ rm, data = boston.data))),
  grepl("Not supported: nothere", messageOf(isotonicTree(quartile ~ nothere, data = boston.data))),
  grepl("data must be a data frame", messageOf(isotonicTree(quartile ~ rm))),
  grepl("monotone names columns", messageOf(isotonicTree(quartile ~ rm, data = boston.data, monotone = "lstat"))),
  grepl("x must be a data frame or a formula", messageOf(isotonicTree(as.matrix(boston.X), boston.y))),
  grepl("minleafsize", messageOf(isotonicTree(quartile ~ rm, data = boston.data, minleafsize = 3)))
)
cat("Formula checks passed\n")