# The reduction of the order on the leaves that the solver receives.

# The transitive closure of pairs between n elements, as a logical matrix
closureOf <- function(n, pairs) {
  reaches <- matrix(FALSE, n, n)
  reaches[pairs] <- TRUE
  repeat {
    further <- reaches | (reaches %*% reaches > 0)
    if (identical(further, reaches)) return(reaches)
    reaches <- further
  }
}

# The order on the leaves of a tree as a matrix of leaf positions
leafPairs <- function(tree) {
  leafNodes <- tree$nodes$node[tree$nodes$leaf]
  cbind(match(tree$leafOrder$lower, leafNodes), match(tree$leafOrder$upper, leafNodes))
}

# Trees of every kind on simulated data: all features monotone, one feature
# outside the constraint, a plain factor, and a regression tree
set.seed(31)
reduction.X <- data.frame(a = runif(600), b = runif(600), c = runif(600),
                          f = factor(sample(c("p", "q", "r"), 600, replace = TRUE)))
reduction.signal <- reduction.X$a + reduction.X$b + reduction.X$c + rnorm(600, sd = 0.5)
reduction.y <- cut(reduction.signal, quantile(reduction.signal, 0:4 / 4), include.lowest = TRUE,
                   labels = c("c1", "c2", "c3", "c4"))
reduction.trees <- list(
  monotone = classificationTree(reduction.X[1:3], reduction.y, monotoneCols = c(TRUE, TRUE, TRUE), minLeafSize = 5),
  partial = classificationTree(reduction.X[1:3], reduction.y, monotoneCols = c(TRUE, FALSE, TRUE), minLeafSize = 5),
  factor = classificationTree(reduction.X, reduction.y, monotoneCols = c(TRUE, TRUE, TRUE, FALSE), minLeafSize = 5),
  regression = regressionTree(reduction.X[1:3], reduction.signal, monotoneCols = c(TRUE, TRUE, TRUE), minLeafSize = 5),
  regressionPartial = regressionTree(reduction.X, reduction.signal, monotoneCols = c(TRUE, FALSE, TRUE, FALSE),
                                     minLeafSize = 5)
)

test_that("a total order is reduced to its neighbouring pairs", {
  all <- t(combn(6, 2))
  expect_identical(reducedPairs(6L, all), cbind(1:5, 2:6))
  # A pair of an element with itself is left out
  expect_identical(reducedPairs(6L, rbind(all, c(3L, 3L))), cbind(1:5, 2:6))
})

test_that("pairs with a cycle and small sets of pairs are returned unchanged", {
  cyclic <- as.matrix(expand.grid(1:4, 1:4))
  cyclic <- unname(cyclic[cyclic[, 1] != cyclic[, 2], ])
  expect_identical(reducedPairs(4L, cyclic), cyclic)

  # Without the cycle check, both pairs towards element 3 would be removed
  withCycle <- rbind(c(1L, 2L), c(2L, 1L), c(1L, 3L), c(2L, 3L), c(1L, 3L), c(2L, 3L), c(1L, 3L))
  expect_identical(reducedPairs(3L, withCycle), withCycle)

  few <- cbind(c(1L, 2L, 1L), c(2L, 3L, 3L))
  expect_identical(reducedPairs(3L, few), few)
  expect_error(reducedPairs(3L, cbind(1L, 4L)), "does not exist")
})

test_that("the order on the leaves of a tree has no cycles and keeps its closure when it is reduced", {
  for (tree in reduction.trees) {
    n <- sum(tree$nodes$leaf)
    pairs <- leafPairs(tree)
    reduced <- reducedPairs(n, pairs)
    closure <- closureOf(n, pairs)

    expect_false(any(diag(closure)))
    expect_lt(nrow(reduced), nrow(pairs) / 2)
    expect_identical(closureOf(n, reduced), closure)
  }
})

test_that("the isotonic regression on the reduced pairs equals that on all pairs", {
  set.seed(32)
  for (tree in reduction.trees) {
    leaves <- tree$nodes[tree$nodes$leaf, ]
    pairs <- leafPairs(tree)
    reduced <- reducedPairs(nrow(leaves), pairs)
    for (run in 1:5) {
      values <- runif(nrow(leaves))
      expect_equal(isotonicRegression(values, leaves$n, reduced), isotonicRegression(values, leaves$n, pairs),
                   tolerance = 1e-12)
      expect_equal(isotonicRegression(values, leaves$n, reduced[, 2:1]), isotonicRegression(values, leaves$n, pairs[, 2:1]),
                   tolerance = 1e-12)
    }
  }
})

test_that("a solver receives the reduced pairs and gives the tree of all pairs", {
  for (tree in reduction.trees) {
    received <- integer(0)
    # Solves on all pairs of the order, whatever it receives
    allPairs <- leafPairs(tree)
    regression <- tree$type == "regression"
    onAllPairs <- function(values, weights, pairs) {
      received <<- c(received, nrow(pairs))
      isotonicRegression(values, weights, if (regression) allPairs else allPairs[, 2:1])
    }

    expect_equal(relabel(tree, solver = onAllPairs)$nodes, relabel(tree)$nodes, tolerance = 1e-12)
    expect_true(all(received < nrow(allPairs) / 2))
  }
})
