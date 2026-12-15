test_that("the quadratic programming solver gives the labels of the built-in solver", {
  skipWithout("MASS")
  skip_if_not_installed("quadprog")
  for (grown in list(paper.tree, boston.tree, cpus.tree, rooms.tree)) {
    exact <- relabel(grown)
    quadratic <- relabel(grown, solver = isotonicRegressionQP)
    expect_identical(quadratic$nodes$label, exact$nodes$label)
    expect_identical(quadratic$control$solver, "custom")
    expect_identical(exact$control$solver, "maxflow")
  }
  expect_identical(isotonicTree(boston.X, boston.y, minLeafSize = 20, prune = "none", ict = ictOptions(solver = isotonicRegressionQP))$nodes,
                   isotonicTree(boston.X, boston.y, minLeafSize = 20, prune = "none")$nodes)
})

test_that("a solver receives the shares, the leaf sizes and the reversed pairs counted from 1", {
  seen <- list()
  recordingSolver <- function(values, weights, pairs) {
    seen[[length(seen) + 1]] <<- list(values = values, weights = weights, pairs = pairs)
    isotonicRegression(values, weights, pairs)
  }
  relabel(paper.tree, solver = recordingSolver)
  expect_length(seen, 2)
  expect_equal(seen[[1]]$values, c(35 / 55, 5 / 25, 10 / 35, 0))
  expect_equal(seen[[2]]$values, c(50 / 55, 10 / 25, 30 / 35, 10 / 35))
  expect_identical(seen[[1]]$weights, c(55, 25, 35, 35))
  expect_identical(seen[[1]]$pairs, cbind(2:4, 1:3))
})

test_that("a solver that returns the wrong thing is refused, and an unknown name too", {
  skipWithout("MASS")
  expect_error(relabel(paper.tree, solver = function(values, weights, pairs) values[-1]), "one value per leaf")
  expect_error(relabel(paper.tree, solver = function(values, weights, pairs) rep(NA_real_, length(values))),
               "not finite")
  expect_error(relabel(paper.tree, solver = "pava"), "solver must be")
  expect_error(isotonicTree(boston.X, boston.y, ict = ictOptions(solver = 42)), "solver must be")
})

test_that("a solver within 1 / (4n) of the exact answer gives the exact labels", {
  skipWithout("MASS")
  # Also at a tie: the two leaves of tie.tree pool to a share of exactly 1/2
  expect_identical(as.character(relabel(tie.tree)$nodes$label), c("1", "1", "1"))

  slightlyLow <- function(n) function(values, weights, pairs) isotonicRegression(values, weights, pairs) - 0.8 / (4 * n)
  slightlyNoisy <- function(n) function(values, weights, pairs) {
    isotonicRegression(values, weights, pairs) + runif(length(values), -0.8, 0.8) / (4 * n)
  }
  set.seed(14)
  for (grown in list(tie.tree, paper.tree, boston.tree, cpus.tree, rooms.tree)) {
    n <- sum(grown$nodes$n[grown$nodes$leaf])
    exact <- relabel(grown)$nodes$label
    expect_identical(relabel(grown, solver = slightlyLow(n))$nodes$label, exact)
    expect_identical(relabel(grown, solver = slightlyNoisy(n))$nodes$label, exact)
  }
})

test_that("a solver that misses by far more can change the labels", {
  skipWithout("MASS")
  # This one ignores the constraints, so the leaves keep the labels from growing
  ignoresOrder <- function(values, weights, pairs) values
  expect_identical(relabel(boston.tree, solver = ignoresOrder)$nodes$label, boston.tree$nodes$label)
  expect_false(identical(relabel(boston.tree, solver = ignoresOrder)$nodes$label, relabel(boston.tree)$nodes$label))
})
