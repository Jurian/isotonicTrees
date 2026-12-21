# Regression trees: growing, the node table, prediction and the leaf order

set.seed(21)
reg.n <- 600
reg.X <- data.frame(
  a = runif(reg.n), b = round(runif(reg.n), 1), c = sample(20L, reg.n, replace = TRUE),
  l = sample(c(TRUE, FALSE), reg.n, replace = TRUE),
  f = factor(sample(letters[1:12], reg.n, replace = TRUE))
)
reg.y <- reg.X$a + reg.X$b + reg.X$c / 20 + reg.X$l * 0.4 + (reg.X$f %in% c("a", "e", "h")) * 0.6 +
  rnorm(reg.n, sd = 0.3)
reg.free <- regressionTree(reg.X, reg.y, rep(FALSE, 5), 15)
reg.monotone <- regressionTree(reg.X, reg.y, c(TRUE, TRUE, TRUE, TRUE, FALSE), 15)

# The tree that rpart grows with the same stopping rule and no pruning
rpartFit <- function(X, y, minLeafSize) {
  control <- rpart::rpart.control(minsplit = 2 * minLeafSize, minbucket = minLeafSize, cp = 0, xval = 0,
                                  maxcompete = 0, maxsurrogate = 0)
  rpart::rpart(y ~ ., data = cbind(X, y = y), method = "anova", control = control)
}

# The fitted values and the leaves of a regression tree agree with rpart
expectSameAsRpart <- function(X, y, minLeafSize) {
  tree <- regressionTree(X, y, rep(FALSE, ncol(X)), minLeafSize)
  reference <- rpartFit(X, y, minLeafSize)
  expect_equal(sum(tree$nodes$leaf), sum(reference$frame$var == "<leaf>"))
  expect_equal(predict(tree, X), as.numeric(predict(reference)))
}

test_that("a regression tree is an isotonicTree object of type regression", {
  expect_s3_class(reg.free, "isotonicTree")
  expect_identical(names(reg.free), c("type", "nodes", "leafOrder", "monotone", "features", "control"))
  expect_identical(reg.free$type, "regression")
  expect_true(all(c("value", "sse") %in% names(reg.free$nodes)))
  expect_false(any(c("label", "gini") %in% names(reg.free$nodes)))
  expect_identical(reg.free$control$minLeafSize, 15L)
  expect_true(all(reg.free$nodes$n[reg.free$nodes$leaf] >= 15))
})

test_that("the node table records the mean and the squared error of the rows of every node", {
  for (tree in list(reg.free, reg.monotone)) {
    nodes <- tree$nodes
    leaves <- nodes[nodes$leaf, ]
    at <- predict(tree, reg.X, type = "node")
    expect_true(all(at %in% leaves$node))

    key <- as.character(leaves$node)
    expect_equal(as.integer(table(at)[key]), leaves$n)
    expect_equal(as.numeric(tapply(reg.y, at, mean)[key]), leaves$value)
    expect_equal(as.numeric(tapply(reg.y, at, function(v) sum((v - mean(v))^2))[key]), leaves$sse)

    # The root holds all rows, and a split never raises the squared error
    expect_equal(nodes$value[1], mean(reg.y))
    expect_equal(nodes$sse[1], sum((reg.y - mean(reg.y))^2))
    inner <- nodes[!nodes$leaf, ]
    children <- nodes$sse[match(inner$left, nodes$node)] + nodes$sse[match(inner$right, nodes$node)]
    expect_true(all(children < inner$sse))

    expect_identical(predict(tree, reg.X), leaves$value[match(at, leaves$node)])
    expect_identical(predict(tree, reg.X, type = "response"), predict(tree, reg.X))
  }
})

test_that("a regression tree agrees with rpart", {
  skipWithout("rpart")
  expectSameAsRpart(reg.X, reg.y, 15)
  expectSameAsRpart(reg.X, reg.y, 60)
  expectSameAsRpart(datasets::trees[c("Girth", "Height")], datasets::trees$Volume, 3)

  skipWithout("MASS")
  boston <- MASS::Boston
  expectSameAsRpart(boston[names(boston) != "medv"], boston$medv, 5)
  expectSameAsRpart(boston[names(boston) != "medv"], boston$medv, 20)
  cpus <- MASS::cpus[c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]
  expectSameAsRpart(cpus, MASS::cpus$perf, 5)
  expectSameAsRpart(cpus, MASS::cpus$perf, 10)
})

test_that("the splits do not depend on the scale and the location of the response", {
  structure <- c("node", "parent", "left", "right", "leaf", "n", "splitVar", "splitValue", "splitLevels")
  for (transform in list(function(y) y * 1e9 + 5e12, function(y) y * 1e-9, function(y) y - 1e6)) {
    moved <- regressionTree(reg.X, transform(reg.y), rep(FALSE, 5), 15)
    expect_identical(moved$nodes[structure], reg.free$nodes[structure])
    expect_equal(moved$nodes$value, transform(reg.free$nodes$value))
  }
})

test_that("an integer response is accepted and a constant response gives the root alone", {
  whole <- as.integer(round(reg.y * 10))
  expect_identical(regressionTree(reg.X, whole, rep(FALSE, 5), 15)$nodes,
                   regressionTree(reg.X, as.numeric(whole), rep(FALSE, 5), 15)$nodes)

  constant <- regressionTree(reg.X, rep(3, reg.n), rep(TRUE, 5), 15)
  expect_equal(nrow(constant$nodes), 1)
  expect_equal(constant$nodes$value, 3)
  expect_equal(constant$nodes$sse, 0)
})

test_that("an unordered factor with many levels is split by the sorted levels", {
  set.seed(22)
  wide <- data.frame(f = factor(sample(sprintf("L%03d", 1:200), 4000, replace = TRUE)), u = runif(4000))
  response <- as.integer(wide$f) %% 7 + rnorm(4000, sd = 0.2)
  tree <- regressionTree(wide, response, c(FALSE, FALSE), 20)
  expect_gt(sum(tree$nodes$leaf), 6)

  # The root sends the levels with the lowest means to one side
  root <- tree$nodes[1, ]
  expect_identical(root$splitVar, "f")
  means <- tapply(response, wide$f, mean)
  left <- levels(wide$f)[root$splitCodes[[1]]]
  right <- setdiff(levels(wide$f), left)
  expect_true(max(means[left]) < min(means[right]) || max(means[right]) < min(means[left]))
})

test_that("the response of a regression tree is validated", {
  monotone <- rep(TRUE, 5)
  expect_error(regressionTree(reg.X, factor(round(reg.y)), monotone, 15), "numeric or integer vector")
  expect_error(regressionTree(reg.X, as.character(reg.y), monotone, 15), "numeric or integer vector")
  expect_error(regressionTree(reg.X, reg.y > 1, monotone, 15), "numeric or integer vector")
  expect_error(regressionTree(reg.X, as.Date("2020-01-01") + seq_len(reg.n), monotone, 15), "numeric or integer vector")
  expect_error(regressionTree(reg.X, c(NA, reg.y[-1]), monotone, 15), "missing or infinite")
  expect_error(regressionTree(reg.X, c(Inf, reg.y[-1]), monotone, 15), "missing or infinite")
  expect_error(regressionTree(reg.X, reg.y[-1], monotone, 15), "one element per row")
  expect_error(regressionTree(reg.X, reg.y, monotone, 0), "whole number of at least 1")
  expect_error(regressionTree(reg.X, reg.y, c(monotone[-1], NA), 15), "monotoneCols must not contain missing values")

  X <- reg.X
  X$a[5] <- NA
  expect_error(regressionTree(X, reg.y, monotone, 15), "Feature 'a' has missing values")
})

test_that("the order on the leaves and its violations follow the fitted values", {
  numeric.X <- reg.X[c("a", "b", "c")]
  tree <- regressionTree(numeric.X, reg.y, c(TRUE, TRUE, FALSE), 15)
  expect_identical(sortPairs(leafOrder(tree)), orderFromBounds(tree))

  # A response that decreases with a monotone feature gives violating pairs
  falling <- regressionTree(numeric.X, -reg.y, c(TRUE, TRUE, FALSE), 15)
  order <- leafOrder(falling)
  value <- function(node) falling$nodes$value[match(node, falling$nodes$node)]
  expected <- order[value(order$lower) > value(order$upper), ]

  violations <- monotoneViolations(falling)
  expect_identical(names(violations), c("lower", "upper", "lowerValue", "upperValue"))
  expect_gt(nrow(violations), 0)
  expect_identical(sortPairs(violations), sortPairs(expected))
  expect_identical(violations$lowerValue, value(violations$lower))
  expect_true(all(violations$lowerValue > violations$upperValue))

  # Without monotone features there is no order and no violation
  expect_equal(nrow(leafOrder(reg.free)), 0)
  expect_equal(nrow(monotoneViolations(reg.free)), 0)
})

test_that("a regression tree prints its fitted values", {
  output <- capture.output(result <- withVisible(print(reg.monotone)))
  expect_false(result$visible)
  expect_match(output[1], "^Regression tree, (not )?monotone: [0-9]+ nodes, [0-9]+ leaves$")
  expect_false(any(grepl("^Classes:", output)))
  expect_true(any(grepl("^Monotone features: a, b, c, l", output)))
  expect_true(any(grepl("^Violating leaf pairs: [0-9]+ of [0-9]+", output)))
  expect_true(any(grepl("value", output)) && any(grepl("sse", output)))
  expect_match(capture.output(print(reg.free))[1], "^Regression tree: ")

  # Values and squared errors keep four significant digits on any scale, without scientific notation
  wide <- regressionTree(reg.X, exp(4 * reg.y), rep(FALSE, 5), 15)
  expect_gt(max(wide$nodes$sse) / min(wide$nodes$sse), 1e6)
  lines <- capture.output(print(wide))
  table <- lines[(which(lines == "") + 1):length(lines)]
  expect_false(any(grepl("e[+-][0-9]", table)))
  expect_true(grepl(paste0(" ", formatValues(mean(exp(4 * reg.y))), " "), table[2], fixed = TRUE))
})

test_that("predict checks its type and the new data for a regression tree", {
  expect_error(predict(reg.free, reg.X, type = "class"), "should be one of")
  expect_error(predict(reg.free, reg.X[c("a", "b")]), "lacks the features")

  # New data may hold other columns, in any order, and factors as characters
  shuffled <- reg.X[sample(reg.n), c("f", "l", "c", "b", "a")]
  shuffled$f <- as.character(shuffled$f)
  shuffled$extra <- 1
  expect_identical(predict(reg.free, shuffled), predict(reg.free, reg.X[row.names(shuffled), ]))
})

test_that("predict on a classification tree keeps its types", {
  labels <- predict(iris.tree, iris.X)
  expect_s3_class(labels, "factor")
  expect_identical(predict(iris.tree, iris.X, type = "response"), labels)
  expect_error(predict(iris.tree, iris.X, type = "class"), "should be one of")
})

test_that("one extreme response does not hide the differences between the others", {
  set.seed(1)
  X <- data.frame(a = runif(200), b = runif(200))
  y <- X$a + X$b + rnorm(200, sd = 0.1)
  leaves <- function(extreme, ...) {
    y[1] <- extreme
    sum(regressionTree(X, y, c(TRUE, TRUE), 7, ...)$nodes$leaf)
  }
  expected <- leaves(1e3)
  expect_gt(expected, 15)
  for (extreme in c(1e6, 1e8, 1e10)) {
    expect_equal(leaves(extreme), expected)
    expect_gt(leaves(extreme, quantiles = c(0.1, 0.5, 0.9), criterion = "pinball"), 15)
  }
})

test_that("the required improvement is a share of the squared error of the root in every node", {
  set.seed(2)
  X <- data.frame(a = runif(300), b = runif(300))
  y <- 3 * X$a + X$b + rnorm(300, sd = 0.3)
  nodes <- regressionTree(X, y, c(TRUE, TRUE), 5, minImprovement = 0.01)$nodes
  inner <- which(!nodes$leaf)
  sse <- function(number) nodes$sse[match(number, nodes$node)]
  gain <- nodes$sse[inner] - sse(nodes$left[inner]) - sse(nodes$right[inner])
  expect_gt(length(inner), 3)
  expect_true(all(gain >= 0.01 * nodes$sse[1] * (1 - 1e-9)))
})
