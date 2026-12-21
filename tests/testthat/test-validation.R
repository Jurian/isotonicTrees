# The checks on the data and the arguments before a tree is grown

set.seed(11)
valid.n <- 120
valid.X <- data.frame(u = runif(valid.n), v = runif(valid.n))
valid.y <- factor(sample(c("a", "b", "c"), valid.n, replace = TRUE), levels = c("a", "b", "c"))

test_that("a missing value in a feature is refused for every feature type", {
  columns <- list(
    numeric = runif(valid.n),
    integer = sample(10L, valid.n, replace = TRUE),
    logical = sample(c(TRUE, FALSE), valid.n, replace = TRUE),
    factor = factor(sample(letters[1:4], valid.n, replace = TRUE)),
    ordered = factor(sample(letters[1:4], valid.n, replace = TRUE), ordered = TRUE)
  )
  for (type in names(columns)) {
    X <- data.frame(f = columns[[type]], u = valid.X$u)
    X$f[3] <- NA
    for (monotone in c(TRUE, FALSE)) {
      expect_error(classificationTree(X, valid.y, c(monotone, TRUE), 5), "Feature 'f' has missing values",
                   info = type)
    }
  }
  X <- valid.X
  X$u[7] <- NaN
  expect_error(isotonicTree(X, valid.y, prune = "none"), "Feature 'u' has missing values")
})

test_that("a message about missing values gives the number of rows and advice that works", {
  data <- data.frame(valid.X, y = seq_len(valid.n) / 10, label = valid.y)
  tree <- isotonicTree(y ~ u + v, data = data, prune = "none")
  features <- labels <- response <- data
  features$u[c(3, 9)] <- c(NA, NaN)
  labels$label[4:6] <- NA
  response$y[5] <- NA

  expect_error(isotonicTree(y ~ u + v, data = features), "in 2 of 120 rows.*na.omit")
  expect_error(isotonicTree(label ~ u + v, data = labels), "in 3 of 120 rows.*na.omit")
  expect_error(isotonicTree(y ~ u + v, data = response), "in 1 of 120 rows.*na.omit")
  expect_error(isotonicTree(log(y) ~ u + v, data = response), "in 1 of 120 rows.*na.omit")
  expect_error(predict(tree, features), "in 2 of 120 rows.*na.omit")
  expect_s3_class(isotonicTree(y ~ u + v, data = na.omit(features), prune = "none"), "isotonicTree")

  # na.omit() keeps infinite values
  response$y[5] <- 0
  expect_error(isotonicTree(log(y) ~ u + v, data = response), "in 1 of 120 rows. Remove or correct")
  expect_error(isotonicTree(valid.X, log(response$y)), "in 1 of 120 rows. Remove or correct")
})

test_that("a feature of an unsupported type is refused", {
  X <- data.frame(s = sample(letters[1:4], valid.n, replace = TRUE), u = valid.X$u, stringsAsFactors = FALSE)
  expect_error(classificationTree(X, valid.y, c(FALSE, TRUE), 5), "Feature 's' must be numeric, integer, logical")

  X <- data.frame(d = as.Date("2020-01-01") + sample(1000, valid.n), u = valid.X$u)
  expect_error(classificationTree(X, valid.y, c(TRUE, TRUE), 5), "Feature 'd' has a class that is not supported")

  # The tree still grows after a refused call
  expect_s3_class(classificationTree(valid.X, valid.y, c(TRUE, TRUE), 5), "isotonicTree")
})

test_that("two features with the same name are refused", {
  X <- valid.X
  names(X) <- c("u", "u")
  expect_error(classificationTree(X, valid.y, c(TRUE, TRUE), 5), "'u' occurs more than once")
  expect_error(isotonicTree(X, valid.y, prune = "none"), "'u' occurs more than once")
})

test_that("the class labels must be a factor with one label per row", {
  expect_error(classificationTree(valid.X, as.character(valid.y), c(TRUE, TRUE), 5), "y must be a factor")
  expect_error(classificationTree(valid.X, as.integer(valid.y), c(TRUE, TRUE), 5), "y must be a factor")
  expect_error(classificationTree(valid.X, valid.y[-1], c(TRUE, TRUE), 5), "one element per row")
  expect_error(classificationTree(valid.X[0, ], valid.y[0], c(TRUE, TRUE), 5), "at least one row")
  expect_error(classificationTree(valid.X[0, ], factor(character(0)), c(TRUE, TRUE), 5), "at least one row")

  y <- valid.y
  y[4] <- NA
  expect_error(classificationTree(valid.X, y, c(TRUE, TRUE), 5), "y must not contain missing values")
})

test_that("minLeafSize must be a whole number of at least 1", {
  for (size in list(0, -1, 2.7, NA, NA_integer_, Inf)) {
    expect_error(classificationTree(valid.X, valid.y, c(TRUE, TRUE), size), "whole number of at least 1")
  }
  expect_identical(classificationTree(valid.X, valid.y, c(TRUE, TRUE), 5)$control$minLeafSize, 5L)
  expect_identical(classificationTree(valid.X, valid.y, c(TRUE, TRUE), 5L)$control$minLeafSize, 5L)
})

test_that("monotoneCols must be free of missing values", {
  expect_error(classificationTree(valid.X, valid.y, c(TRUE, NA), 5), "monotoneCols must not contain missing values")
})

test_that("a node of a single class is not searched", {
  # Thirty levels would need 2^29 subsets per node if the search ran
  X <- data.frame(f = factor(sample(sprintf("L%02d", 1:30), valid.n, replace = TRUE)), u = valid.X$u)
  pure <- factor(rep("a", valid.n), levels = c("a", "b", "c"))
  tree <- classificationTree(X, pure, c(FALSE, TRUE), 2)
  expect_equal(nrow(tree$nodes), 1)

  # A factor with a single level as class labels gives the root alone as well
  wide <- data.frame(f = factor(sprintf("L%02d", rep(1:70, length.out = 140))), u = runif(140))
  tree <- classificationTree(wide, factor(rep("a", 140)), c(FALSE, TRUE), 2)
  expect_equal(nrow(tree$nodes), 1)
})

test_that("a named logical monotone is matched to the features by name", {
  byName <- isotonicTree(valid.X, valid.y, monotone = c(v = TRUE, u = FALSE), prune = "none")
  expect_identical(byName$monotone, c(u = FALSE, v = TRUE))

  byPosition <- isotonicTree(valid.X, valid.y, monotone = c(FALSE, TRUE), prune = "none")
  expect_identical(byName$nodes, byPosition$nodes)
  expect_identical(byName$leafOrder, byPosition$leafOrder)

  expect_error(isotonicTree(valid.X, valid.y, monotone = c(v = TRUE, w = FALSE), prune = "none"),
               "name every column of X exactly once")
  expect_error(isotonicTree(valid.X, valid.y, monotone = c(v = TRUE, v = FALSE), prune = "none"),
               "name every column of X exactly once")
  expect_error(isotonicTree(valid.X, valid.y, monotone = c(v = TRUE), prune = "none"),
               "name every column of X exactly once")
})

test_that("the formula accepts column names that are not syntactic names", {
  data <- data.frame(valid.X, y = valid.y)
  names(data)[1] <- "my var"

  plain <- isotonicTree(data[c("my var", "v")], data$y, prune = "none")
  withDot <- isotonicTree(y ~ ., data = data, prune = "none")
  byName <- isotonicTree(y ~ `my var` + v, data = data, prune = "none")
  expect_identical(names(withDot$features), c("my var", "v"))
  expect_identical(withDot$nodes, plain$nodes)
  expect_identical(byName$nodes, plain$nodes)
  expect_identical(predict(withDot, data), predict(plain, data))

  expect_error(isotonicTree(y ~ `my var`:v, data = data, prune = "none"), "Not supported")
  expect_error(isotonicTree(y ~ log(v), data = data, prune = "none"), "Not supported")
})

test_that("the order on the leaves of pruned and ICT trees follows from their bounds", {
  set.seed(12)
  X <- data.frame(a = runif(300), b = runif(300))
  y <- cut(X$a + X$b + rnorm(300, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))
  grown <- classificationTree(X, y, c(TRUE, TRUE), 6)
  sequence <- pruneSequence(grown)
  expect_gt(nrow(sequence$steps), 3)

  mergedSomewhere <- FALSE
  for (alpha in sequence$steps$alpha) {
    pruned <- pruneTree(sequence, alpha)
    expect_identical(sortPairs(leafOrder(pruned)), orderFromBounds(pruned))
    expect_equal(anyDuplicated(pruned$leafOrder), 0)

    monotone <- ict(pruned)
    expect_identical(sortPairs(leafOrder(monotone)), orderFromBounds(monotone))
    expect_equal(nrow(monotoneViolations(monotone)), 0)
    mergedSomewhere <- mergedSomewhere || monotone$control$ict$merged > 1
  }
  # Some tree of the sequence needs several merges, so the renaming is exercised
  expect_true(mergedSomewhere)
})

test_that("responses whose squared differences are rounded to zero are refused", {
  X <- data.frame(a = 1:40)
  expect_error(regressionTree(X, 1:40 * 1e-170, TRUE, 5), "too close together")
  expect_equal(sum(regressionTree(X, 1:40 * 1e-140, TRUE, 5)$nodes$leaf), sum(regressionTree(X, 1:40, TRUE, 5)$nodes$leaf))
  expect_equal(nrow(regressionTree(X, rep(1e-170, 40), TRUE, 5)$nodes), 1)
})
