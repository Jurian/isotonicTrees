# The reference for the order on the leaves of a tree with oblique splits:
# referenceLeafOrder() and precedesMargin() of helper-oblique.R, which solve a
# linear programme per pair of leaves. The reference is tested here, so that
# the code of the package can be tested against it.

test_that("the reference gives the order of leafOrder() on trees without oblique splits", {
  skip_on_cran()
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
  skip_on_cran()
  skip_if_not_installed("lpSolve")
  checks <- newChecks()
  size <- 400
  must <- cannot <- 0
  for (seed in 1:2) {
    checks$case("seed ", seed)
    set.seed(seed)
    X <- data.frame(a = runif(300), b = runif(300))
    y <- X$a + 0.6 * X$b + (X$a > 0.5) * 0.5 + (X$b > 0.7) * 0.4 + rnorm(300, sd = 0.15)
    tree <- obliqueTree(X, y, c(TRUE, TRUE), 10)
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

# Whether every pair of `needed` follows from the pairs of `given` through chains
followsFrom <- function(needed, given, nodes) {
  reach <- matrix(FALSE, length(nodes), length(nodes))
  reach[cbind(match(given$lower, nodes), match(given$upper, nodes))] <- TRUE
  repeat {
    further <- reach | (reach %*% reach > 0)
    if (identical(further, reach)) break
    reach <- further
  }
  all(reach[cbind(match(needed$lower, nodes), match(needed$upper, nodes))])
}

pairKeys <- function(order) paste(order$lower, order$upper)

test_that("the order of a tree with oblique splits holds every pair of the reference and has no cycles", {
  skip_on_cran()
  skip_if_not_installed("lpSolve")
  checks <- newChecks()
  surplus <- total <- 0
  for (seed in 1:3) {
    case <- obliqueData(seed, 250)
    free <- c(TRUE, TRUE, FALSE, TRUE, FALSE, TRUE)
    trees <- list(
      obliqueTree(case$X, case$score, case$monotone, 12),
      obliqueTree(case$X, case$class, case$monotone, 12),
      obliqueTree(case$X, case$score, free, 12)
    )
    for (k in seq_along(trees)) {
      checks$case("seed ", seed, ", tree ", k)
      grown <- trees[[k]]
      checks$true(length(obliqueNodes(grown)) > 0)
      sequence <- pruneSequence(grown)
      # The grown tree and two trees of its pruning sequence
      alphas <- sequence$steps$alpha[unique(c(1, 2, ceiling(nrow(sequence$steps) / 2)))]
      for (alpha in alphas) {
        tree <- pruneTree(sequence, alpha)
        leaves <- tree$nodes$node[tree$nodes$leaf]
        exact <- referenceLeafOrder(tree, case$X)
        all <- leafOrder(tree)
        checks$true(all(pairKeys(exact) %in% pairKeys(all)))
        # No pair in both directions, and the pairs that the tree keeps give all others
        checks$true(!any(pairKeys(all) %in% paste(all$upper, all$lower)))
        checks$true(followsFrom(exact, tree$leafOrder, leaves))
        checks$true(all(pairKeys(tree$leafOrder) %in% pairKeys(all)))
        surplus <- surplus + nrow(all) - nrow(exact)
        total <- total + nrow(all)
      }
    }
  }
  # The order is close to the reference on these trees
  checks$true(total > 1000 && surplus < 0.1 * total)
  expectChecks(checks)
})

test_that("ict() and relabel() make a tree with oblique splits monotone under the reference", {
  skip_on_cran()
  skip_if_not_installed("lpSolve")
  checks <- newChecks()
  changed <- 0
  for (seed in 1:4) {
    case <- obliqueData(seed, 250)
    # Noise on top of the response, so that the grown trees violate the order
    set.seed(100 + seed)
    noisy <- case$score + rnorm(250, sd = 0.4)
    classes <- cut(noisy, 4, labels = c("c1", "c2", "c3", "c4"))
    for (y in list(noisy, classes)) {
      grown <- obliqueTree(case$X, y, case$monotone, 8)
      checks$case("seed ", seed, if (is.factor(y)) ", classes" else ", numbers")
      checks$true(length(obliqueNodes(grown)) > 0)
      changed <- changed + (nrow(monotoneViolations(grown)) > 0)

      for (tree in list(relabel(grown), ict(grown))) {
        rank <- if (is.factor(y)) as.integer(tree$nodes$label) else tree$nodes$value
        exact <- referenceLeafOrder(tree, case$X)
        checks$true(nrow(exact) > 0)
        checks$true(all(rank[match(exact$lower, tree$nodes$node)] <= rank[match(exact$upper, tree$nodes$node)]))
        checks$same(nrow(monotoneViolations(tree)), 0L)

        # The tree still sends every training row to a leaf, and predicts the value of that leaf
        at <- match(predict(tree, case$X, type = "node"), tree$nodes$node)
        checks$true(all(tree$nodes$leaf[at]))
        checks$same(tabulate(at, nrow(tree$nodes))[tree$nodes$leaf], tree$nodes$n[tree$nodes$leaf])
      }
    }
  }
  # Most grown trees were not monotone, so the functions had work to do
  checks$true(changed >= 6)
  expectChecks(checks)
})

test_that("selectTree() chooses among monotone trees with oblique splits as a loop over the parts does", {
  skip_on_cran()
  checks <- newChecks()
  for (seed in 1:2) {
    case <- obliqueData(seed, 250)
    set.seed(200 + seed)
    noisy <- case$score + rnorm(250, sd = 0.4)
    classes <- cut(noisy, 4, labels = c("c1", "c2", "c3", "c4"))
    levels <- c(0.2, 0.7)
    for (kind in c("mean", "class", "squaredError", "pinball")) {
      checks$case("seed ", seed, ", ", kind)
      y <- if (kind == "class") classes else noisy
      quantiles <- kind %in% c("squaredError", "pinball")
      grow <- function(X, y) {
        if (quantiles) obliqueTree(X, y, case$monotone, 10, quantiles = levels, criterion = kind) else obliqueTree(X, y, case$monotone, 10)
      }
      n <- nrow(case$X)
      errorOf <- function(tree, rows) {
        if (quantiles) {
          off <- y[rows] - predict(tree, case$X[rows, ], type = "quantile")
          return(mean(vapply(1:2, function(j) sum(pmax(levels[j] * off[, j], (levels[j] - 1) * off[, j])), numeric(1))))
        }
        fitted <- predict(tree, case$X[rows, ])
        if (is.factor(y)) sum(abs(as.integer(fitted) - as.integer(y[rows]))) else sum((fitted - y[rows])^2)
      }
      grown <- grow(case$X, y)
      sequence <- pruneSequence(grown)
      selected <- selectTree(sequence, case$X, y, prune = pruneOptions(folds = 4), calibrate = "none")
      table <- selected$control$prune$table
      fold <- selected$control$prune$fold
      steps <- nrow(table)
      following <- c(table$alpha[-1], Inf)
      at <- if (is.factor(y)) sqrt(table$alpha * following) else sqrt(table$alpha) * sqrt(following)
      at[steps] <- Inf

      # The trees of the parts have oblique splits too, and every one of their steps is made monotone
      total <- numeric(steps)
      oblique <- 0
      for (v in 1:4) {
        tree <- grow(case$X[fold != v, ], y[fold != v])
        oblique <- oblique + length(obliqueNodes(tree))
        partSequence <- pruneSequence(tree)
        for (s in seq_len(steps)) {
          total[s] <- total[s] + errorOf(ict(pruneTree(partSequence, at[s])), which(fold == v))
        }
      }
      checks$true(oblique > 0)
      checks$equal(table$cvError, total / n, 1e-9)

      # The monotone tree of every step on all rows
      whole <- lapply(table$alpha, function(alpha) ict(pruneTree(sequence, alpha)))
      checks$same(table$ictLeaves, vapply(whole, function(tree) sum(tree$nodes$leaf), integer(1)))
      checks$equal(table$error, vapply(whole, errorOf, numeric(1), rows = seq_len(n)) / n, 1e-9)
      checks$same(selected$nodes, whole[[which(table$selected)]]$nodes)
    }
  }
  expectChecks(checks)
})

test_that("the high side of an oblique split never precedes its low side", {
  skip_if_not_installed("lpSolve")
  case <- obliqueData(1)
  tree <- obliqueTree(case$X, case$score, case$monotone, 20)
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
