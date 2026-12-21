test_that("a grown tree is an isotonicTree object with its classes, features and settings", {
  expect_s3_class(iris.tree, "isotonicTree")
  expect_identical(names(iris.tree), c("type", "nodes", "leafOrder", "monotone", "classes", "features", "control"))
  expect_identical(iris.tree$type, "classification")
  expect_s3_class(iris.tree$nodes, "data.frame")
  expect_identical(iris.tree$classes, levels(iris.y))
  expect_identical(names(iris.tree$features), names(iris.X))
  expect_identical(iris.tree$features$Sepal.Length$type, "numeric")
  expect_equal(iris.tree$control$minLeafSize, 10)
})

test_that("factor features are described by their levels", {
  expect_identical(credit.tree$features$married$type, "factor")
  expect_identical(credit.tree$features$married$levels, levels(credit$married))
  expect_null(credit.tree$features$age$levels)
})

test_that("a bare node table is no tree", {
  expect_error(leafOrder(credit.tree$nodes))
})

test_that("the credit tree has the splits of rpart", {
  skipWithout("rpart")
  # With two classes the criterion of the paper is the ordinary Gini index
  reference <- rpart::rpart(
    class ~ age + married + house + income, data = credit, method = "class", parms = list(split = "gini"),
    control = rpart::rpart.control(minsplit = 4, minbucket = 2, cp = 0, maxcompete = 0, maxsurrogate = 0, xval = 0)
  )
  internal <- !credit.tree$nodes$leaf
  expect_identical(credit.tree$nodes$splitVar[internal], as.character(reference$frame$var[reference$frame$var != "<leaf>"]))
  expect_equal(credit.tree$nodes$splitValue[internal], unname(reference$splits[, "index"]))
  expect_identical(credit.tree$nodes$splitVar[internal], c("income", "age"))
  expect_equal(credit.tree$nodes$splitValue[internal], c(36000, 37))
})

test_that("an unordered factor is split by a set of levels", {
  # One split that sends level b to the left child
  expect_equal(sum(unordered.tree$nodes$leaf), 2)
  expect_identical(unordered.tree$nodes$splitLevels[1], "b")
})

test_that("a factor declared monotone is split along its levels", {
  # Treated as ordered (a < b < c), so two splits are needed
  expect_equal(sum(ordered.tree$nodes$leaf), 3)
})

test_that("print() summarises the tree", {
  skipWithout("MASS")
  expect_output(print(iris.tree), "Classification tree, monotone: 11 nodes, 6 leaves")
  expect_output(print(credit.tree), "^Classification tree: ")
  expect_output(print(rooms.tree), "Violating leaf pairs")
})

test_that("the split value separates every two values", {
  eps <- .Machine$double.eps
  largest <- .Machine$double.xmax
  cases <- list(
    ordinary = c(1, 2), neighbours = c(1, 1 + eps), nextNeighbours = c(1 + eps, 1 + 2 * eps), tiny = c(0, 5e-324),
    large = c(1e308, 1.7e308), negative = c(-1.7e308, -1e308), widest = c(-largest, largest),
    lowInfinite = c(-Inf, 1), highInfinite = c(1, Inf), bothInfinite = c(-Inf, Inf), top = c(largest, Inf), bottom = c(-Inf, -largest)
  )
  response <- rep(c(0, 1), each = 10)
  for (case in names(cases)) {
    X <- data.frame(x = rep(cases[[case]], each = 10))
    tree <- regressionTree(X, response, TRUE, 5)
    expect_identical(predict(tree, X), response, info = case)
    expect_false(is.nan(tree$nodes$splitValue[1]), info = case)
  }
  expect_identical(regressionTree(data.frame(x = rep(1:2, each = 10)), response, TRUE, 5)$nodes$splitValue[1], 1.5)
})

test_that("leaves that hold an infinite value keep their place in the order", {
  # Both features matter, and one of them is infinite in half of the rows
  X <- expand.grid(x = c(1, Inf), z = 1:2, copy = 1:10)[, 1:2]
  tree <- regressionTree(X, ifelse(is.infinite(X$x), 10, 0) - X$z, c(TRUE, TRUE), 5)
  expect_equal(sum(tree$nodes$leaf), 4)
  expect_equal(nrow(monotoneViolations(tree)), 2)
  expect_equal(nrow(monotoneViolations(ict(tree))), 0)
  expect_true(all(diff(predict(ict(tree), data.frame(x = Inf, z = 1:2))) >= 0))
})

# A tree grown on some of the rows of the data must be the tree grown on a
# data frame that holds only those rows. The features are rounded, so that
# many rows share a value.
rowsData <- function(seed, n = 400) {
  set.seed(seed)
  X <- data.frame(
    a = round(runif(n), 1),
    b = round(runif(n), 2),
    k = sample(1:6, n, replace = TRUE),
    f = factor(sample(c("p", "q", "r", "s"), n, replace = TRUE)),
    o = factor(sample(c("lo", "mid", "hi"), n, replace = TRUE), levels = c("lo", "mid", "hi"), ordered = TRUE)
  )
  score <- X$a + X$b + X$k / 6 + (X$f == "q") * 0.5 + as.integer(X$o) / 3 + rnorm(n, sd = 0.4)
  list(X = X, score = score, class = cut(score, 4, labels = c("c1", "c2", "c3", "c4")),
       two = cut(score, 2, labels = c("low", "high")))
}

test_that("a classification tree grown on some of the rows is the tree of a data frame with those rows", {
  for (seed in 1:3) {
    case <- rowsData(seed)
    rows <- sort(sample(nrow(case$X), 300))
    for (monotone in list(c(TRUE, TRUE, TRUE, FALSE, TRUE), rep(FALSE, 5))) {
      for (y in list(case$class, case$two)) {
        expected <- classificationTree(case$X[rows, ], y[rows], monotone, 5)
        expect_identical(growOnRows(case$X, y, rows, monotone, 5), expected)
      }
    }
  }
})

test_that("a regression tree grown on some of the rows is the tree of a data frame with those rows", {
  for (seed in 1:3) {
    case <- rowsData(seed)
    rows <- sort(sample(nrow(case$X), 300))
    for (monotone in list(c(TRUE, TRUE, TRUE, FALSE, TRUE), rep(FALSE, 5))) {
      expected <- regressionTree(case$X[rows, ], case$score[rows], monotone, 5)
      expect_identical(growOnRows(case$X, case$score, rows, monotone, 5), expected)
      # The response of the other rows takes no part
      shifted <- case$score
      shifted[-rows] <- shifted[-rows] * 1000
      expect_identical(growOnRows(case$X, shifted, rows, monotone, 5), expected)
    }
  }
})

test_that("all rows give the tree of classificationTree() and regressionTree()", {
  case <- rowsData(4)
  monotone <- c(TRUE, TRUE, TRUE, FALSE, TRUE)
  all <- seq_len(nrow(case$X))
  expect_identical(growOnRows(case$X, case$class, all, monotone, 5), classificationTree(case$X, case$class, monotone, 5))
  expect_identical(growOnRows(case$X, case$score, all, monotone, 5), regressionTree(case$X, case$score, monotone, 5))
})

test_that("wrong rows are refused", {
  case <- rowsData(5)
  monotone <- rep(TRUE, 5)
  expect_error(growOnRows(case$X, case$class, integer(0), monotone, 5), "at least one row")
  expect_error(growOnRows(case$X, case$class, c(2L, 1L), monotone, 5), "increasing order")
  expect_error(growOnRows(case$X, case$class, c(1L, 1L), monotone, 5), "increasing order")
  expect_error(growOnRows(case$X, case$class, 401L, monotone, 5), "increasing order")
  expect_error(growOnRows(case$X, case$class, NA_integer_, monotone, 5), "increasing order")
})
