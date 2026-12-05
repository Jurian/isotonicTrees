# Weakest-link pruning written out in R, with the ratios as floating-point
# numbers. Returns the steps and, per step, the node numbers of the tree.
referenceSequence <- function(tree) {
  nodes <- tree$nodes
  counts <- as.matrix(nodes[paste0("n_", tree$classes)])
  classCodes <- seq_along(tree$classes)
  nodeError <- apply(counts, 1, function(n) sum(n * abs(classCodes - which(2 * cumsum(n) >= sum(n))[1])))
  observations <- sum(counts[is.na(nodes$parent), ])
  leftRow <- match(nodes$left, nodes$node)
  rightRow <- match(nodes$right, nodes$node)
  root <- which(is.na(nodes$parent))
  internal <- !nodes$leaf

  branch <- function(k) {
    if (!internal[k]) return(c(leaves = 1, error = nodeError[k]))
    branch(leftRow[k]) + branch(rightRow[k])
  }
  reachable <- function(k) {
    if (!internal[k]) return(k)
    c(k, reachable(leftRow[k]), reachable(rightRow[k]))
  }
  ratios <- function() {
    current <- reachable(root)
    candidates <- current[internal[current]]
    ratio <- vapply(candidates, function(k) { b <- branch(k); (nodeError[k] - b[["error"]]) / (b[["leaves"]] - 1) },
                    numeric(1))
    setNames(ratio, candidates)
  }
  record <- function(alpha) {
    b <- branch(root)
    list(alpha = alpha, leaves = b[["leaves"]], error = b[["error"]] / observations,
         nodes = sort(nodes$node[reachable(root)]))
  }
  pruneAt <- function(level) {
    repeat {
      g <- ratios()
      hit <- as.integer(names(g)[abs(g - level) < 1e-9])
      if (length(hit) == 0) return(invisible())
      internal[hit[1]] <<- FALSE
    }
  }

  steps <- list()
  pruneAt(0)
  steps[[1]] <- record(0)
  while (internal[root]) {
    level <- min(ratios())
    pruneAt(level)
    steps[[length(steps) + 1]] <- record(level / observations)
  }
  steps
}

# Grown trees with their data: the benchmarks and random trees
pruningCases <- function() {
  set.seed(16)
  cases <- benchmarks
  for (repetition in 1:20) {
    n <- 150
    X <- data.frame(a = runif(n), b = runif(n))
    y <- cut(X$a + X$b + rnorm(n, sd = 0.6), 4, labels = c("c1", "c2", "c3", "c4"))
    cases[[paste0("random", repetition)]] <- list(tree = classificationTree(X, y, c(TRUE, repetition %% 2 == 0), 5),
                                                  X = X, y = y)
  }
  cases
}

test_that("the pruning sequence agrees with weakest-link pruning written out in R", {
  for (case in pruningCases()) {
    sequence <- pruneSequence(case$tree)
    reference <- referenceSequence(case$tree)
    expect_equal(sequence$steps$alpha, sapply(reference, `[[`, "alpha"), tolerance = 1e-12)
    expect_identical(sequence$steps$leaves, as.integer(sapply(reference, `[[`, "leaves")))
    expect_equal(sequence$steps$error, sapply(reference, `[[`, "error"), tolerance = 1e-12)
    for (step in seq_along(reference)) {
      expect_identical(sort(pruneTree(sequence, sequence$steps$alpha[step])$nodes$node), reference[[step]]$nodes)
    }
  }
})

test_that("the sequence is nested and ends with the root", {
  for (case in pruningCases()) {
    steps <- pruneSequence(case$tree)$steps
    expect_identical(steps$alpha[1], 0)
    expect_true(all(diff(steps$alpha) > 0))
    expect_true(all(diff(steps$leaves) < 0))
    expect_true(all(diff(steps$error) >= -1e-12))
    expect_identical(steps$leaves[length(steps$leaves)], 1L)
    expect_lte(steps$leaves[1], sum(case$tree$nodes$leaf))
  }
})

test_that("a pruned tree is a consistent tree that ICT can make monotone", {
  for (case in pruningCases()) {
    sequence <- pruneSequence(case$tree)
    for (alpha in sequence$steps$alpha) {
      pruned <- pruneTree(sequence, alpha)
      expect_s3_class(pruned, "isotonicTree")
      expect_identical(pruned$control$alpha, alpha)
      expect_identical(sortPairs(pruned$leafOrder), orderFromBounds(pruned))
      expectConsistentPredictions(pruned, case$X, case$y)
      expect_equal(nrow(monotoneViolations(ict(pruned))), 0)
    }
  }
})

test_that("pruneTree() takes the last step at or below alpha", {
  sequence <- pruneSequence(boston.tree)
  steps <- sequence$steps
  between <- (steps$alpha[2] + steps$alpha[3]) / 2
  expect_identical(pruneTree(sequence, between)$nodes, pruneTree(sequence, steps$alpha[2])$nodes)
  expect_identical(nrow(pruneTree(sequence, 1e6)$nodes), 1L)
  expect_identical(pruneTree(sequence, 0)$nodes$node, pruneTree(sequence, steps$alpha[1])$nodes$node)
})

test_that("wrong input is refused", {
  expect_error(pruneSequence(ict(rooms.tree)), "grown tree")
  expect_error(pruneSequence(rooms.tree$nodes), "isotonicTree")
  expect_error(pruneTree(rooms.tree, 0), "pruning sequence")
  expect_error(pruneTree(pruneSequence(rooms.tree), -1), "at least 0")
  expect_output(print(pruneSequence(rooms.tree)), "Pruning sequence of a tree with")
})