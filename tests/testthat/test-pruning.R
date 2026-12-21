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
  cases <- if (hasSuggested("MASS")) benchmarks else list()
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
  skip_on_cran()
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
  skip_on_cran()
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
  skip_on_cran()
  checks <- newChecks()
  cases <- pruningCases()
  for (name in names(cases)) {
    case <- cases[[name]]
    sequence <- pruneSequence(case$tree)
    for (alpha in sequence$steps$alpha) {
      checks$case(name, ", alpha ", alpha)
      pruned <- pruneTree(sequence, alpha)
      checks$true(inherits(pruned, "isotonicTree"))
      checks$same(pruned$control$alpha, alpha)
      checks$same(sortPairs(leafOrder(pruned)), orderFromBounds(pruned))
      checkConsistentPredictions(checks, pruned, case$X, case$y)
      checks$equal(nrow(monotoneViolations(ict(pruned))), 0)
    }
  }
  expectChecks(checks)
})

test_that("pruneTree() takes the last step at or below alpha", {
  skipWithout("MASS")
  sequence <- pruneSequence(boston.tree)
  steps <- sequence$steps
  between <- (steps$alpha[2] + steps$alpha[3]) / 2
  expect_identical(pruneTree(sequence, between)$nodes, pruneTree(sequence, steps$alpha[2])$nodes)
  expect_identical(nrow(pruneTree(sequence, 1e6)$nodes), 1L)
  expect_identical(pruneTree(sequence, 0)$nodes$node, pruneTree(sequence, steps$alpha[1])$nodes$node)
})

test_that("wrong input is refused", {
  skipWithout("MASS")
  expect_error(pruneSequence(ict(rooms.tree)), "grown tree")
  expect_error(pruneSequence(rooms.tree$nodes), "isotonicTree")
  expect_error(pruneTree(rooms.tree, 0), "pruning sequence")
  expect_error(pruneTree(pruneSequence(rooms.tree), -1), "at least 0")
  expect_output(print(pruneSequence(rooms.tree)), "Pruning sequence of a tree with")
})
# The cross-validated errors for given folds, written out as a plain loop
referenceCV <- function(sequence, X, y, fold) {
  steps <- sequence$steps
  at <- c(sqrt(steps$alpha[-nrow(steps)] * steps$alpha[-1]), 1e300)
  errors <- matrix(NA_real_, nrow(X), nrow(steps))
  for (v in unique(fold)) {
    out <- fold == v
    grown <- classificationTree(X[!out, ], y[!out], unname(sequence$tree$monotone), sequence$tree$control$minLeafSize)
    for (k in seq_len(nrow(steps))) {
      pruned <- ict(pruneTree(pruneSequence(grown), at[k]))
      errors[out, k] <- abs(as.integer(predict(pruned, X[out, ])) - as.integer(y[out]))
    }
  }
  list(error = colMeans(errors), se = apply(errors, 2, sd) / sqrt(nrow(X)))
}

test_that("cross-validation agrees with a plain loop over the folds", {
  skip_on_cran()
  skipWithout("MASS")
  for (name in c("boston", "cpus", "rooms")) {
    case <- benchmarks[[name]]
    sequence <- pruneSequence(case$tree)
    set.seed(17)
    selected <- selectTree(sequence, case$X, case$y, prune = pruneOptions(folds = 5))
    prune <- selected$control$prune
    reference <- referenceCV(sequence, case$X, case$y, prune$fold)

    expect_equal(prune$table$cvError, reference$error, tolerance = 1e-12)
    expect_equal(prune$table$cvSE, reference$se, tolerance = 1e-12)
    expect_identical(sort(unique(prune$fold)), 1:5)
    expect_equal(as.vector(table(prune$fold)), rep(nrow(case$X) %/% 5, 5) + (seq_len(5) <= nrow(case$X) %% 5))

    # The lowest error is selected, the smallest tree on a tie
    best <- which(prune$table$cvError == min(prune$table$cvError))
    expect_identical(which(prune$table$selected), max(best))
    expect_identical(prune$alpha, sequence$steps$alpha[max(best)])

    # The result is the ICT version of the tree of the selected step
    expected <- ict(pruneTree(sequence, prune$alpha))
    expect_identical(selected$nodes, expected$nodes)
    expect_equal(nrow(monotoneViolations(selected)), 0)
    expectConsistentPredictions(selected, case$X, case$y)
  }
})

test_that("the one-standard-error rule never selects a larger tree", {
  skipWithout("MASS")
  for (case in benchmarks) {
    sequence <- pruneSequence(case$tree)
    set.seed(18)
    lowest <- selectTree(sequence, case$X, case$y)
    set.seed(18)
    oneSE <- selectTree(sequence, case$X, case$y, prune = pruneOptions(se = 1))
    expect_identical(lowest$control$prune$fold, oneSE$control$prune$fold)
    expect_gte(oneSE$control$prune$alpha, lowest$control$prune$alpha)
    table <- oneSE$control$prune$table
    lowestRow <- which(lowest$control$prune$table$selected)
    expect_lte(table$cvError[table$selected], table$cvError[lowestRow] + table$cvSE[lowestRow] + 1e-12)
  }
})

test_that("a seed makes the selection reproducible", {
  skipWithout("MASS")
  sequence <- pruneSequence(rooms.tree)
  set.seed(19)
  first <- selectTree(sequence, rooms.X, boston.y)
  set.seed(19)
  expect_identical(selectTree(sequence, rooms.X, boston.y), first)
})

test_that("wrong input to selectTree() is refused", {
  skipWithout("MASS")
  sequence <- pruneSequence(rooms.tree)
  expect_error(selectTree(rooms.tree, rooms.X, boston.y), "pruning sequence")
  expect_error(selectTree(sequence, rooms.X["rm"], boston.y), "features of the tree")
  expect_error(selectTree(sequence, rooms.X, boston.y[-1]), "one label per row")
  expect_error(selectTree(sequence, rooms.X, factor(boston.y, levels = rev(levels(boston.y)))), "classes of the tree")
  expect_error(selectTree(sequence, rooms.X, boston.y, prune = pruneOptions(folds = nrow(rooms.X) + 1)), "number of rows")
})
