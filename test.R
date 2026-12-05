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
