# The reference for the order on the leaves of a tree with oblique splits:
# referenceLeafOrder() and precedesMargin() of helper-oblique.R, which solve a
# linear programme per pair of leaves. The reference is tested here, so that
# the code of the package can be tested against it.

test_that("the reference gives the order of leafOrder() on trees without oblique splits", {
  skip_if_not_installed("lpSolve")
  checks <- newChecks()
  for (seed in 1:3) {
    case <- obliqueData(seed, 200)
    # The last case has features without a constraint that are numeric, so that points must be equal in them
    free <- c(TRUE, FALSE, FALSE, TRUE, FALSE, TRUE)
    trees <- list(
      regressionTree(case$X, case$score, case$monotone, 12),
      classificationTree(case$X, case$class, case$monotone, 12),
      regressionTree(case$X, case$score, free, 12)
    )
    for (k in seq_along(trees)) {
      checks$case("seed ", seed, ", tree ", k)
      tree <- trees[[k]]
      order <- leafOrder(tree)
      checks$true(nrow(order) > 0 && nrow(order) < sum(tree$nodes$leaf) * (sum(tree$nodes$leaf) - 1))
      checks$same(referenceLeafOrder(tree, case$X), order)
    }
  }
  expectChecks(checks)
})

test_that("the reference agrees with a search over a grid of points in trees with two features", {
  skip_if_not_installed("lpSolve")
  checks <- newChecks()
  size <- 400
  must <- cannot <- 0
  for (seed in 1:2) {
    checks$case("seed ", seed)
    set.seed(seed)
    X <- data.frame(a = runif(300), b = runif(300))
    y <- X$a + 0.6 * X$b + (X$a > 0.5) * 0.5 + (X$b > 0.7) * 0.4 + rnorm(300, sd = 0.15)
    tree <- growOblique(X, y, c(TRUE, TRUE), 10)
    checks$true(length(obliqueNodes(tree)) > 0 && any(!is.na(tree$nodes$splitVar)))

    # A grid three times as wide as the data, and the leaf of every point of it
    at <- seq(-1, 2, length.out = size)
    step <- at[2] - at[1]
    leaf <- matrix(predict(tree, expand.grid(a = at, b = at), type = "node"), size, size)

    # Per leaf and per column of the grid: the lowest row among the columns up to it, and the highest row in it
    leaves <- tree$nodes$node[tree$nodes$leaf]
    lowest <- sapply(leaves, function(node) cummin(apply(leaf == node, 1, function(own) if (any(own)) which.max(own) else Inf)))
    highest <- sapply(leaves, function(node) apply(leaf == node, 1, function(own) if (any(own)) max(which(own)) else -Inf))

    regions <- leafRegions(tree)
    monotone <- c(a = TRUE, b = TRUE)
    extent <- list(lower = c(a = -1, b = -1), upper = c(a = 2, b = 2))
    # Pairs with points on the grid that the reference denies, and pairs with room for a step that the grid lacks
    missed <- invented <- character(0)
    for (i in seq_along(leaves)) {
      for (j in seq_along(leaves)) {
        if (i == j) next
        # Two points of the grid, the first in leaf i and nowhere above the second in leaf j
        onGrid <- any(lowest[, i] <= highest[, j])
        margin <- precedesMargin(regions[[i]], regions[[j]], monotone, c(a = 1, b = 1))
        # The pair fits with room for a step of the grid on every side, so the grid must hold such points
        roomy <- precedesMargin(regions[[i]], regions[[j]], monotone, c(a = step, b = step), allSides = TRUE, extent = extent) >= 1 - 1e-9

        if (onGrid && !(margin > 1e-9)) missed <- c(missed, paste(leaves[i], leaves[j]))
        if (roomy && !onGrid) invented <- c(invented, paste(leaves[i], leaves[j]))
        must <- must + roomy
        cannot <- cannot + !(margin > 1e-9)
      }
    }
    checks$same(missed, character(0))
    checks$same(invented, character(0))
  }
  # Both answers occur often
  checks$true(must > 100 && cannot > 100)
  expectChecks(checks)
})

test_that("the high side of an oblique split never precedes its low side", {
  skip_if_not_installed("lpSolve")
  case <- obliqueData(1)
  tree <- growOblique(case$X, case$score, case$monotone, 20)
  expect_false(is.null(tree$nodes$splitWeights[[1]]))
  order <- referenceLeafOrder(tree, case$X)

  # The leaves below each child of the root
  below <- function(node) {
    row <- match(node, tree$nodes$node)
    if (tree$nodes$leaf[row]) node else c(below(tree$nodes$left[row]), below(tree$nodes$right[row]))
  }
  low <- below(tree$nodes$left[1])
  high <- below(tree$nodes$right[1])
  expect_false(any(order$lower %in% high & order$upper %in% low))
  expect_true(any(order$lower %in% low & order$upper %in% high))
})
