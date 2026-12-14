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

# The order on the leaves of a tree as a matrix of leaf positions: all pairs,
# or the pairs that the tree object keeps
leafPairs <- function(tree, reduced = FALSE) {
  leafNodes <- tree$nodes$node[tree$nodes$leaf]
  order <- leafOrder(tree, reduced = reduced)
  cbind(match(order$lower, leafNodes), match(order$upper, leafNodes))
}

# A matrix of pairs with its rows sorted
sortRows <- function(pairs) {
  pairs[order(pairs[, 1], pairs[, 2]), , drop = FALSE]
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

test_that("the reduction keeps exactly the pairs without an element in between", {
  set.seed(33)
  for (tree in reduction.trees) {
    n <- sum(tree$nodes$leaf)
    pairs <- leafPairs(tree)

    # Computed in R: a pair follows when a product of the relation with itself
    # connects its two elements
    relation <- matrix(0, n, n)
    relation[pairs] <- 1
    expected <- which(relation == 1 & relation %*% relation == 0, arr.ind = TRUE)
    expected <- unname(sortRows(expected))
    storage.mode(expected) <- "integer"

    # The pairs of a tree run from a leaf to a later one
    expect_true(all(pairs[, 1] < pairs[, 2]))
    expect_identical(sortRows(reducedPairs(n, pairs)), expected)
    expect_identical(sortRows(leafPairs(tree, reduced = TRUE)), expected)

    # With the leaves numbered at random the pairs run in both directions,
    # and the same pairs are kept
    shuffle <- sample(n)
    shuffled <- cbind(shuffle[pairs[, 1]], shuffle[pairs[, 2]])
    expect_true(any(shuffled[, 1] > shuffled[, 2]))
    back <- reducedPairs(n, shuffled)
    back <- cbind(match(back[, 1], shuffle), match(back[, 2], shuffle))
    expect_identical(sortRows(back), expected)
  }
})

test_that("a grown tree keeps the reduction of the order that leafOrder() computes from its bounds", {
  for (tree in reduction.trees) {
    n <- sum(tree$nodes$leaf)
    pairs <- leafPairs(tree)
    kept <- leafPairs(tree, reduced = TRUE)

    expect_identical(leafOrder(tree, reduced = TRUE), tree$leafOrder)
    expect_gt(nrow(pairs), 2 * n)
    expect_identical(sortRows(kept), sortRows(reducedPairs(n, pairs)))
  }
})

test_that("the pairs that a tree keeps after pruning and after ICT give the order of its leaves", {
  for (tree in reduction.trees) {
    sequence <- pruneSequence(tree)
    middle <- sequence$steps$alpha[ceiling(nrow(sequence$steps) / 2)]
    for (changed in list(ict(tree), pruneTree(sequence, middle), ict(pruneTree(sequence, middle)))) {
      n <- sum(changed$nodes$leaf)
      pairs <- leafPairs(changed)
      kept <- leafPairs(changed, reduced = TRUE)

      expect_false(anyNA(kept))
      expect_true(all(paste(kept[, 1], kept[, 2]) %in% paste(pairs[, 1], pairs[, 2])))
      expect_identical(closureOf(n, kept), closureOf(n, pairs))
      expect_identical(isMonotone(changed), nrow(monotoneViolations(changed)) == 0)
    }
  }
})

test_that("printing and the violations of a tree count all pairs of the order", {
  tree <- reduction.trees$monotone
  all <- leafOrder(tree)
  rank <- as.integer(tree$nodes$label)
  violating <- rank[match(all$lower, tree$nodes$node)] > rank[match(all$upper, tree$nodes$node)]

  expect_gt(sum(violating), 0)
  expect_identical(sortPairs(monotoneViolations(tree)[c("lower", "upper")]), sortPairs(all[violating, ]))
  expect_output(print(tree), paste("Violating leaf pairs:", sum(violating), "of", nrow(all)))
  expect_false(isMonotone(tree))
  expect_true(isMonotone(relabel(tree)))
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

test_that("a tree with many leaves keeps the reduction of all pairs of its order", {
  # More than 512 leaves, so that the tables of the reduction have several
  # blocks of columns
  set.seed(9)
  n <- 5000
  X <- data.frame(a = runif(n), b = runif(n), c = runif(n), f = factor(sample(letters[1:5], n, replace = TRUE)))
  y <- X$a + X$b + (X$f == "a") + rnorm(n)
  for (monotone in list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE))) {
    tree <- regressionTree(X, y, monotone, 4)
    leaves <- tree$nodes$node[tree$nodes$leaf]
    expect_gt(length(leaves), 512)
    all <- leafOrder(tree)
    # The reduction of all pairs, which fills its tables pair by pair
    expected <- reducedPairs(length(leaves), cbind(match(all$lower, leaves), match(all$upper, leaves)))
    kept <- tree$leafOrder
    expect_identical(sort(paste(kept$lower, kept$upper)), sort(paste(leaves[expected[, 1]], leaves[expected[, 2]])))
  }
})
