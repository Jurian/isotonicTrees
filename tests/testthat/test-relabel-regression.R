# Relabelling of regression trees: the isotonic regression of the leaf values

set.seed(31)
iso.n <- 500
iso.X <- data.frame(a = runif(iso.n), b = runif(iso.n), c = runif(iso.n),
                    f = factor(sample(letters[1:4], iso.n, replace = TRUE)))
iso.y <- iso.X$a + iso.X$b + (iso.X$f %in% c("a", "b")) * 0.5 + rnorm(iso.n, sd = 0.6)
# Small leaves on a noisy response give many violating pairs
iso.grown <- regressionTree(iso.X, iso.y, c(TRUE, TRUE, FALSE, FALSE), 8)
iso.relabelled <- relabel(iso.grown)

# The values, sizes and order of the leaves, with the order as leaf positions
leafProblem <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  values <- if (is.null(leaves$grownValue)) leaves$value else leaves$grownValue
  pairs <- cbind(match(tree$leafOrder$lower, leaves$node), match(tree$leafOrder$upper, leaves$node))
  list(leaves = leaves, values = values, sizes = leaves$n, pairs = pairs)
}

# The squared error of a tree on its training data
squaredError <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  grown <- if (is.null(leaves$grownValue)) leaves$value else leaves$grownValue
  sum(leaves$sse + leaves$n * (leaves$value - grown)^2)
}

test_that("the grown regression tree violates monotonicity and the relabelled tree does not", {
  expect_gt(nrow(monotoneViolations(iso.grown)), 10)
  expect_equal(nrow(monotoneViolations(iso.relabelled)), 0)
  expect_true(iso.relabelled$control$relabelled)
  expect_identical(iso.relabelled$control$solver, "maxflow")
  expect_identical(iso.relabelled$type, "regression")
})

test_that("relabelling keeps the grown values and changes leaves only", {
  before <- iso.grown$nodes
  after <- iso.relabelled$nodes
  expect_identical(after$grownValue, before$value)
  expect_identical(names(after)[match("value", names(after)) + 1], "grownValue")
  expect_identical(after[setdiff(names(after), c("value", "grownValue"))], before[setdiff(names(before), "value")])
  expect_identical(after$value[!after$leaf], before$value[!before$leaf])
  expect_gt(sum(after$value[after$leaf] != before$value[before$leaf]), 0)
  expect_identical(iso.relabelled$leafOrder, iso.grown$leafOrder)
})

test_that("the new values are the weighted isotonic regression of the leaf values", {
  problem <- leafProblem(iso.grown)
  expected <- isotonicRegression(problem$values, problem$sizes, problem$pairs)
  expect_identical(iso.relabelled$nodes$value[iso.relabelled$nodes$leaf], expected)

  # The regression keeps the weighted mean of the values
  leaves <- iso.relabelled$nodes[iso.relabelled$nodes$leaf, ]
  expect_equal(sum(leaves$n * leaves$value), sum(leaves$n * leaves$grownValue))
  expect_equal(sum(leaves$n * leaves$value) / sum(leaves$n), mean(iso.y))
})

test_that("no monotone set of leaf values has a lower squared error", {
  skipWithout("quadprog")
  problem <- leafProblem(iso.grown)
  reference <- isotonicRegressionQP(problem$values, problem$sizes, problem$pairs)
  values <- iso.relabelled$nodes$value[iso.relabelled$nodes$leaf]
  expect_equal(values, reference, tolerance = 1e-6)

  cost <- function(v) sum(problem$sizes * (v - problem$values)^2)
  expect_lte(cost(values), cost(reference) * (1 + 1e-8))
  expect_equal(squaredError(iso.relabelled), sum(problem$leaves$sse) + cost(values))
  expect_gt(squaredError(iso.relabelled), squaredError(iso.grown))
})

test_that("a solver written in R gives a tree that is exactly monotone", {
  skipWithout("quadprog")
  calls <- 0
  solver <- function(values, weights, pairs) {
    calls <<- calls + 1
    isotonicRegressionQP(values, weights, pairs)
  }
  custom <- relabel(iso.grown, solver = solver)
  expect_equal(calls, 1)
  expect_identical(custom$control$solver, "custom")
  expect_equal(nrow(monotoneViolations(custom)), 0)
  expect_equal(custom$nodes$value, iso.relabelled$nodes$value, tolerance = 1e-6)
})

test_that("a solver that breaks the order or returns the wrong shape is refused", {
  expect_error(relabel(iso.grown, solver = function(values, weights, pairs) values), "break the order")
  expect_error(relabel(iso.grown, solver = function(values, weights, pairs) values[-1]), "one value per leaf")
  expect_error(relabel(iso.grown, solver = function(values, weights, pairs) rep(NA_real_, length(values))),
               "missing or not finite")
  expect_error(relabel(iso.grown, solver = "other"), "solver must be")
})

test_that("a monotone regression tree keeps its values", {
  # On a single feature the leaves form a chain, and their means increase along it
  increasing <- regressionTree(iso.X["a"], iso.X$a, TRUE, 20)
  expect_equal(nrow(monotoneViolations(increasing)), 0)
  kept <- relabel(increasing)
  expect_identical(kept$nodes$value, increasing$nodes$value)
  expect_identical(kept$nodes$grownValue, increasing$nodes$value)

  # Without monotone features there is nothing to repair either
  free <- regressionTree(iso.X, iso.y, rep(FALSE, 4), 8)
  expect_identical(relabel(free)$nodes$value, free$nodes$value)
})

test_that("relabelling a relabelled tree changes nothing", {
  again <- relabel(iso.relabelled)
  expect_identical(again$nodes, iso.relabelled$nodes)
})

test_that("a relabelled regression tree predicts its new values and prints them", {
  at <- predict(iso.relabelled, iso.X, type = "node")
  expect_identical(at, predict(iso.grown, iso.X, type = "node"))
  nodes <- iso.relabelled$nodes
  expect_identical(predict(iso.relabelled, iso.X), nodes$value[match(at, nodes$node)])

  output <- capture.output(print(iso.relabelled))
  expect_match(output[1], "^Relabelled regression tree: ")
  expect_true(any(grepl("^Violating leaf pairs: 0 of ", output)))
  changed <- sum(nodes$leaf & nodes$value != nodes$grownValue)
  expect_true(any(output == paste("Relabelled leaves:", changed, "of", sum(nodes$leaf), "")))
  expect_true(any(grepl("grownValue", output)))
})
