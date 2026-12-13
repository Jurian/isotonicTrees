# cvFoldErrors() does the work of one fold of selectTree() in a single call.
# It must give the errors of pruneTree(), ict() and predict() for every step.

# The errors of the left-out rows for every complexity, with one tree object
# per step
foldErrorsInR <- function(grown, at, X, y, solver, method) {
  sequence <- pruneSequence(grown)
  regression <- identical(grown$type, "regression")
  errors <- matrix(NA_real_, nrow(X), length(at))
  for (k in seq_along(at)) {
    pruned <- pruneTree(sequence, if (is.finite(at[k])) at[k] else .Machine$double.xmax)
    pruned <- if (regression) ict(pruned, solver = solver) else ict(pruned, solver = solver, method = method)
    predicted <- predict(pruned, X)
    errors[, k] <- if (regression) (predicted - y)^2 else abs(as.integer(predicted) - as.integer(y))
  }
  errors
}

# The same errors from one call
foldErrorsInOneCall <- function(grown, at, X, y, solver, method) {
  sequence <- pruneSequence(grown)
  regression <- identical(grown$type, "regression")
  leafRow <- match(predict(grown, X, type = "node"), grown$nodes$node)
  cvFoldErrors(grown, sequence$pruneAlpha, sequence$steps$alpha, at, leafRow,
               if (regression) y else as.integer(y), if (is.function(solver)) solver else NULL, method == "direct")
}

# Complexities at, between and beyond the steps of a sequence
complexitiesAround <- function(grown) {
  alpha <- pruneSequence(grown)$steps$alpha
  between <- sqrt(alpha[-length(alpha)]) * sqrt(alpha[-1])
  c(alpha, between, max(alpha) * 2, Inf)
}

solverInR <- function(values, weights, pairs) isotonicRegression(values, weights, pairs)

test_that("one call per fold gives the errors of pruning, ICT and prediction per step for a classification tree", {
  skipWithout("MASS")
  for (name in c("boston", "cpus", "rooms")) {
    case <- benchmarks[[name]]
    set.seed(29)
    out <- sample(nrow(case$X)) <= nrow(case$X) %/% 4
    grown <- classificationTree(case$X[!out, ], case$y[!out], unname(case$tree$monotone), case$tree$control$minLeafSize)
    at <- complexitiesAround(grown)
    for (method in c("direct", "original")) {
      expected <- foldErrorsInR(grown, at, case$X[out, ], case$y[out], "maxflow", method)
      expect_identical(foldErrorsInOneCall(grown, at, case$X[out, ], case$y[out], "maxflow", method), expected)
    }
    expected <- foldErrorsInR(grown, at, case$X[out, ], case$y[out], solverInR, "direct")
    expect_identical(foldErrorsInOneCall(grown, at, case$X[out, ], case$y[out], solverInR, "direct"), expected)
  }
})

test_that("one call per fold gives the errors of pruning, ICT and prediction per step for a regression tree", {
  set.seed(31)
  n <- 500
  X <- data.frame(a = runif(n), b = runif(n), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
  y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.5)
  out <- seq_len(n) <= 100
  for (monotone in list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE), c(FALSE, FALSE, FALSE, FALSE))) {
    grown <- regressionTree(X[!out, ], y[!out], monotone, 6)
    at <- complexitiesAround(grown)
    for (solver in list("maxflow", solverInR)) {
      expected <- foldErrorsInR(grown, at, X[out, ], y[out], solver, "direct")
      expect_identical(foldErrorsInOneCall(grown, at, X[out, ], y[out], solver, "direct"), expected)
    }
  }
})

test_that("a tree that is a single leaf gives the error of its label at every complexity", {
  X <- data.frame(a = c(1, 2, 3, 4))
  y <- factor(c("lo", "lo", "hi", "lo"), levels = c("lo", "hi"))
  root <- classificationTree(X, y, TRUE, 4)
  expect_identical(nrow(root$nodes), 1L)
  errors <- foldErrorsInOneCall(root, c(0, 1, Inf), X, y, "maxflow", "direct")
  expect_identical(errors, matrix(c(0, 0, 1, 0), 4, 3))
})

test_that("wrong input to cvFoldErrors() is refused", {
  skipWithout("MASS")
  sequence <- pruneSequence(rooms.tree)
  leafRow <- match(predict(rooms.tree, rooms.X[1:5, ], type = "node"), rooms.tree$nodes$node)
  y <- as.integer(boston.y[1:5])
  alpha <- sequence$steps$alpha
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha[-1], alpha, 0, leafRow, y, NULL, TRUE), "one element per row")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, 0, leafRow, y[-1], NULL, TRUE), "left-out row")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, 0, c(0L, leafRow[-1]), y, NULL, TRUE),
               "rows of the node table")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, 0, c(1L, leafRow[-1]), y, NULL, TRUE),
               "leaves of the grown tree")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, -1, leafRow, y, NULL, TRUE), "below the first step")
})
