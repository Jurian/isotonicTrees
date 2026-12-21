# The best monotone fit of every type of tree, compared with referenceFit() of
# helper-solvers.R, which uses quadprog and lpSolve in the place of the solvers
# of the package. relabel() must give the leaves the values of the reference,
# and ict() must predict those same values with fewer leaves.

referenceData <- function(seed, n) {
  set.seed(seed)
  X <- data.frame(a = round(runif(n), 1), b = runif(n), k = sample(5L, n, replace = TRUE),
                  f = factor(sample(c("p", "q", "r"), n, replace = TRUE)))
  # Rounded, so that ties occur, with noise that makes the grown trees violate the order
  y <- round(X$a + X$b + X$k / 10 + (X$f == "q") * 0.4 + rnorm(n, sd = 0.6), 1)
  list(X = X, y = y, class = cut(y, quantile(y, 0:3 / 3), include.lowest = TRUE, labels = c("c1", "c2", "c3")))
}

# With and without the factor among the features, and with a feature outside the constraint
referenceCases <- list(
  numeric = list(features = c("a", "b", "k"), monotone = c(TRUE, TRUE, TRUE)),
  partial = list(features = c("a", "b", "k"), monotone = c(TRUE, FALSE, TRUE)),
  factor = list(features = c("a", "b", "k", "f"), monotone = c(TRUE, TRUE, TRUE, FALSE))
)

# Compares relabel() and ict() of a grown tree with the reference. Returns
# whether the reference differs from the grown tree.
checkAgainstReference <- function(checks, grown, X, y) {
  expected <- referenceFit(grown, X, y)
  relabelled <- relabel(grown)
  made <- ict(grown)
  leaves <- grown$nodes$node[grown$nodes$leaf]
  at <- match(predict(grown, X, type = "node"), leaves)
  madeAt <- match(predict(made, X, type = "node"), made$nodes$node)

  checks$true(sum(made$nodes$leaf) <= length(leaves))
  checks$same(nrow(monotoneViolations(made)), 0L)
  changed <- FALSE
  for (column in names(expected)) {
    fitted <- relabelled$nodes[[column]][relabelled$nodes$leaf]
    if (column == "label") {
      checks$same(fitted, expected$label)
      checks$same(made$nodes$label[madeAt], expected$label[at])
      changed <- changed || !identical(grown$nodes$label[grown$nodes$leaf], expected$label)
    } else {
      checks$equal(fitted, expected[[column]], tolerance = 1e-6)
      checks$equal(made$nodes[[column]][madeAt], expected[[column]][at], tolerance = 1e-6)
      changed <- changed || !isTRUE(all.equal(grown$nodes[[column]][grown$nodes$leaf], expected[[column]], tolerance = 1e-6))
    }
  }
  changed
}

test_that("the order of the reference is that of the package", {
  checks <- newChecks()
  for (name in names(referenceCases)) for (seed in 1:5) {
    checks$case(name, " ", seed)
    case <- referenceCases[[name]]
    data <- referenceData(seed, 200)
    tree <- regressionTree(data$X[case$features], data$y, case$monotone, 6)
    pairs <- referencePairs(tree)
    leaves <- tree$nodes$node[tree$nodes$leaf]
    checks$same(sortPairs(data.frame(lower = leaves[pairs[, 1]], upper = leaves[pairs[, 2]])), sortPairs(leafOrder(tree)))
  }
  expectChecks(checks)
})

test_that("a classification tree gets the labels of the reference", {
  skip_if_not_installed("quadprog")
  checks <- newChecks()
  changed <- 0
  for (name in names(referenceCases)) for (seed in 1:15) {
    checks$case(name, " ", seed)
    case <- referenceCases[[name]]
    data <- referenceData(seed, 200)
    y <- if (seed %% 3 == 0) factor(data$y > 1) else data$class
    grown <- classificationTree(data$X[case$features], y, case$monotone, 6)
    changed <- changed + checkAgainstReference(checks, grown, data$X[case$features], y)
  }
  expectChecks(checks)
  expect_gt(changed, 30)
})

test_that("a regression tree gets the means of the reference", {
  skip_if_not_installed("quadprog")
  checks <- newChecks()
  changed <- 0
  for (name in names(referenceCases)) for (seed in 1:15) {
    checks$case(name, " ", seed)
    case <- referenceCases[[name]]
    data <- referenceData(seed, 200)
    grown <- regressionTree(data$X[case$features], data$y, case$monotone, 6)
    changed <- changed + checkAgainstReference(checks, grown, data$X[case$features], data$y)
  }
  expectChecks(checks)
  expect_gt(changed, 30)
})

test_that("a regression tree for quantiles gets the quantiles of the reference", {
  skip_if_not_installed("lpSolve")
  checks <- newChecks()
  changed <- 0
  for (name in names(referenceCases)) for (seed in 1:6) {
    checks$case(name, " ", seed)
    case <- referenceCases[[name]]
    data <- referenceData(seed, 150)
    levels <- list(0.5, c(0.1, 0.5, 0.9), 0.25)[[seed %% 3 + 1]]
    criterion <- if (seed > 3) "pinball" else "squaredError"
    grown <- regressionTree(data$X[case$features], data$y, case$monotone, 6, quantiles = levels, criterion = criterion)
    changed <- changed + checkAgainstReference(checks, grown, data$X[case$features], data$y)
  }
  expectChecks(checks)
  expect_gt(changed, 12)
})

test_that("a tree with oblique splits gets the labels, the means and the quantiles of the reference", {
  skip_on_cran()
  skip_if_not_installed("quadprog")
  checks <- newChecks()
  changed <- 0
  for (seed in 1:8) {
    case <- obliqueData(seed, 250)
    noisy <- case$score + rnorm(250, sd = 0.4)
    for (y in list(noisy, cut(noisy, 4, labels = c("c1", "c2", "c3", "c4")))) {
      checks$case("seed ", seed, if (is.factor(y)) ", classes" else ", numbers")
      grown <- obliqueTree(case$X, y, case$monotone, 8)
      checks$true(length(obliqueNodes(grown)) > 0)
      changed <- changed + checkAgainstReference(checks, grown, case$X, y)
    }
    skip_if_not_installed("lpSolve")
    for (criterion in c("squaredError", "pinball")) {
      checks$case("seed ", seed, ", quantiles, ", criterion)
      grown <- obliqueTree(case$X, round(noisy, 1), case$monotone, 8, quantiles = c(0.2, 0.5, 0.9), criterion = criterion)
      checks$true(length(obliqueNodes(grown)) > 0)
      changed <- changed + checkAgainstReference(checks, grown, case$X, round(noisy, 1))
    }
  }
  expectChecks(checks)
  expect_gt(changed, 24)
})

test_that("the benchmark trees and the trees built by hand get the labels of the reference", {
  skip_if_not_installed("quadprog")
  for (grown in list(paper.tree, tie.tree)) {
    expect_identical(relabel(grown)$nodes$label[grown$nodes$leaf], referenceLabels(grown, referencePairs(grown)))
  }
  skipWithout("MASS")
  checks <- newChecks()
  for (name in names(benchmarks)) {
    checks$case(name)
    checkAgainstReference(checks, benchmarks[[name]]$tree, benchmarks[[name]]$X, benchmarks[[name]]$y)
  }
  expectChecks(checks)
})

test_that("one maximum flow per class threshold gives the labels of the full regression", {
  skip_on_cran()
  # relabel() finds the leaves whose adjusted share reaches one half with one
  # maximum flow. Here the adjusted shares themselves are computed. Small
  # leaves and few classes give many shares of exactly one half.
  set.seed(71)
  violating <- 0
  checks <- newChecks()
  for (run in 1:300) {
    checks$case("run ", run)
    n <- sample(c(30, 80, 200), 1)
    d <- sample(1:3, 1)
    X <- as.data.frame(matrix(round(runif(n * d), 1), n, d))
    classes <- sample(2:5, 1)
    y <- factor(sample(seq_len(classes), n, replace = TRUE), levels = seq_len(classes))
    tree <- classificationTree(X, y, rep(TRUE, d), sample(1:4, 1))
    violating <- violating + !isMonotone(tree)
    leaves <- tree$nodes$node[tree$nodes$leaf]
    # All pairs of the order, where the solver receives the reduced ones
    pairs <- cbind(match(leafOrder(tree)$lower, leaves), match(leafOrder(tree)$upper, leaves))
    labels <- referenceLabels(tree, pairs, isotonicRegression)
    checks$same(relabel(tree)$nodes$label[tree$nodes$leaf], labels)
    checks$same(predict(ict(tree), X), labels[match(predict(tree, X, type = "node"), leaves)])
  }
  expectChecks(checks)
  expect_gt(violating, 200)
})
