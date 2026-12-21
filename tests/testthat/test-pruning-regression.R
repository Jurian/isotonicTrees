# The cost-complexity pruning sequence of regression trees

set.seed(51)
prr.n <- 400
prr.X <- data.frame(a = runif(prr.n), b = runif(prr.n), c = runif(prr.n),
                    f = factor(sample(letters[1:5], prr.n, replace = TRUE)))
prr.y <- prr.X$a + prr.X$b + (prr.X$f %in% c("a", "b")) * 0.5 + rnorm(prr.n, sd = 0.5)
prr.monotone <- c(TRUE, TRUE, FALSE, FALSE)
prr.grown <- regressionTree(prr.X, prr.y, prr.monotone, 8)
prr.sequence <- pruneSequence(prr.grown)

# Weakest-link pruning on the squared error, written out in R. Returns the
# steps and, per step, the node numbers of the tree.
referenceRegressionSequence <- function(tree) {
  nodes <- tree$nodes
  nodeError <- nodes$sse
  observations <- nodes$n[is.na(nodes$parent)]
  margin <- 1e-10 * nodeError[is.na(nodes$parent)]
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
      hit <- as.integer(names(g)[g <= level + margin])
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

# Grown regression trees with their data
regressionPruningCases <- function() {
  set.seed(52)
  cases <- list(mixed = list(tree = prr.grown, X = prr.X, y = prr.y))
  for (repetition in 1:10) {
    n <- 150
    X <- data.frame(a = runif(n), b = runif(n))
    # Every second response is rounded, which gives ties between branches
    y <- X$a + X$b + rnorm(n, sd = 0.6)
    if (repetition %% 2 == 0) y <- round(y)
    cases[[paste0("random", repetition)]] <- list(tree = regressionTree(X, y, c(TRUE, repetition %% 3 == 0), 5),
                                                  X = X, y = y)
  }
  cases
}

test_that("the pruning sequence of a regression tree agrees with weakest-link pruning written out in R", {
  skip_on_cran()
  for (case in regressionPruningCases()) {
    sequence <- pruneSequence(case$tree)
    reference <- referenceRegressionSequence(case$tree)
    expect_equal(sequence$steps$alpha, sapply(reference, `[[`, "alpha"), tolerance = 1e-9)
    expect_identical(sequence$steps$leaves, as.integer(sapply(reference, `[[`, "leaves")))
    expect_equal(sequence$steps$error, sapply(reference, `[[`, "error"), tolerance = 1e-9)
    for (step in seq_along(reference)) {
      expect_identical(sort(pruneTree(sequence, sequence$steps$alpha[step])$nodes$node), reference[[step]]$nodes)
    }
  }
})

test_that("the sequence of a regression tree is nested and ends with the root", {
  skip_on_cran()
  for (case in regressionPruningCases()) {
    sequence <- pruneSequence(case$tree)
    steps <- sequence$steps
    expect_s3_class(sequence, "isotonicTreeSequence")
    expect_identical(steps$alpha[1], 0)
    expect_true(all(diff(steps$alpha) > 0))
    expect_true(all(diff(steps$leaves) < 0))
    expect_true(all(diff(steps$error) > 0))
    expect_identical(steps$leaves[nrow(steps)], 1L)
    expect_lte(steps$leaves[1], sum(case$tree$nodes$leaf))

    # The first tree has the error of the grown tree, the last that of the root
    nodes <- case$tree$nodes
    expect_equal(steps$error[1], sum(nodes$sse[nodes$leaf]) / nrow(case$X), tolerance = 1e-9)
    expect_equal(steps$error[nrow(steps)], mean((case$y - mean(case$y))^2))
  }
})

test_that("every tree of the sequence minimizes its error plus alpha times its leaves", {
  steps <- prr.sequence$steps
  # Between two steps the cost of the earlier tree is the lower one, and at a
  # step the two trees cost the same
  for (k in seq_len(nrow(steps) - 1)) {
    costAt <- function(alpha, row) steps$error[row] + alpha * steps$leaves[row]
    expect_equal(costAt(steps$alpha[k + 1], k), costAt(steps$alpha[k + 1], k + 1))
    between <- (steps$alpha[k] + steps$alpha[k + 1]) / 2
    expect_lt(costAt(between, k), costAt(between, k + 1))
  }
})

test_that("the sequence agrees with the complexity table of rpart", {
  skipWithout("rpart")
  compare <- function(X, y, minLeafSize) {
    tree <- regressionTree(X, y, rep(FALSE, ncol(X)), minLeafSize)
    steps <- pruneSequence(tree)$steps
    control <- rpart::rpart.control(minsplit = 2 * minLeafSize, minbucket = minLeafSize, cp = 0, xval = 0,
                                    maxcompete = 0, maxsurrogate = 0)
    table <- rpart::rpart(y ~ ., data = cbind(X, y = y), method = "anova", control = control)$cptable

    # rpart lists the trees from the root up, with the error relative to the root
    rootError <- mean((y - mean(y))^2)
    ours <- data.frame(splits = steps$leaves - 1, error = steps$error / rootError)
    ours <- ours[order(ours$splits), ]
    expect_identical(as.integer(ours$splits), as.integer(table[, "nsplit"]))
    expect_equal(ours$error, as.numeric(table[, "rel error"]), tolerance = 1e-8)
    # The complexity of rpart is alpha relative to the error of the root
    expect_equal(rev(steps$alpha)[-nrow(steps)] / rootError, as.numeric(table[-nrow(table), "CP"]), tolerance = 1e-8)
  }
  compare(prr.X, prr.y, 8)
  compare(datasets::trees[c("Girth", "Height")], datasets::trees$Volume, 3)

  skipWithout("MASS")
  boston <- MASS::Boston
  compare(boston[names(boston) != "medv"], boston$medv, 10)
  compare(MASS::cpus[c("syct", "mmin", "mmax", "cach", "chmin", "chmax")], MASS::cpus$perf, 10)
})

test_that("a pruned regression tree is a consistent tree that ICT can make monotone", {
  checks <- newChecks()
  cases <- regressionPruningCases()[1:4]
  for (name in names(cases)) {
    case <- cases[[name]]
    sequence <- pruneSequence(case$tree)
    grown <- case$tree$nodes
    for (alpha in sequence$steps$alpha) {
      checks$case(name, ", alpha ", alpha)
      pruned <- pruneTree(sequence, alpha)
      checks$true(inherits(pruned, "isotonicTree"))
      checks$same(pruned$type, "regression")
      checks$same(pruned$control$alpha, alpha)
      checks$same(sum(pruned$nodes$leaf), sequence$steps$leaves[sequence$steps$alpha == alpha])

      # The remaining nodes keep their values, and the new leaves lose their split
      nodes <- pruned$nodes
      checks$same(nodes$value, grown$value[match(nodes$node, grown$node)])
      checks$same(nodes$sse, grown$sse[match(nodes$node, grown$node)])
      checks$true(all(is.na(nodes$splitVar[nodes$leaf])))

      # The rows of every leaf have its mean
      at <- predict(pruned, case$X, type = "node")
      leaves <- nodes[nodes$leaf, ]
      checks$equal(as.numeric(tapply(case$y, at, mean)[as.character(leaves$node)]), leaves$value)

      if (all(vapply(case$X, is.numeric, logical(1)))) {
        checks$same(sortPairs(leafOrder(pruned)), orderFromBounds(pruned))
      }
      checks$equal(nrow(monotoneViolations(ict(pruned))), 0)
    }
  }
  expectChecks(checks)
})

test_that("pruneTree() finds the steps of a response in a very small unit", {
  y <- prr.y * 1e-100
  sequence <- pruneSequence(regressionTree(prr.X, y, prr.monotone, 8))
  expect_identical(sequence$steps$leaves, prr.sequence$steps$leaves)
  for (step in c(1, 5, nrow(sequence$steps))) {
    expect_identical(sum(pruneTree(sequence, sequence$steps$alpha[step])$nodes$leaf), sequence$steps$leaves[step])
  }
  expect_identical(sum(pruneTree(sequence, 0)$nodes$leaf), sequence$steps$leaves[1])
})

test_that("pruneTree() takes the last step at or below alpha for a regression tree", {
  steps <- prr.sequence$steps
  between <- (steps$alpha[2] + steps$alpha[3]) / 2
  expect_identical(pruneTree(prr.sequence, between)$nodes, pruneTree(prr.sequence, steps$alpha[2])$nodes)
  expect_identical(nrow(pruneTree(prr.sequence, 1e6 * max(steps$alpha))$nodes), 1L)
})

test_that("the sequence does not depend on the scale of the response", {
  scaled <- pruneSequence(regressionTree(prr.X, prr.y * 1e6, prr.monotone, 8))
  expect_identical(scaled$steps$leaves, prr.sequence$steps$leaves)
  expect_equal(scaled$steps$alpha, prr.sequence$steps$alpha * 1e12)
  expect_identical(is.na(scaled$pruneAlpha), is.na(prr.sequence$pruneAlpha))
})

test_that("wrong input is refused and the sequence prints", {
  expect_error(pruneSequence(ict(prr.grown)), "grown tree")
  expect_error(pruneSequence(relabel(prr.grown)), "grown tree")
  expect_output(print(prr.sequence), "Pruning sequence of a tree with")

  single <- regressionTree(prr.X, rep(1, prr.n), prr.monotone, 8)
  steps <- pruneSequence(single)$steps
  expect_identical(steps$leaves, 1L)
  expect_identical(steps$alpha, 0)
})

# Selection of a regression tree by cross-validation

# The cross-validated squared errors for given folds, written out as a plain loop
referenceRegressionCV <- function(sequence, X, y, fold) {
  steps <- sequence$steps
  at <- c(sqrt(steps$alpha[-nrow(steps)] * steps$alpha[-1]), .Machine$double.xmax)
  errors <- matrix(NA_real_, nrow(X), nrow(steps))
  for (v in unique(fold)) {
    out <- fold == v
    grown <- regressionTree(X[!out, ], y[!out], unname(sequence$tree$monotone), sequence$tree$control$minLeafSize)
    for (k in seq_len(nrow(steps))) {
      pruned <- ict(pruneTree(pruneSequence(grown), at[k]))
      errors[out, k] <- (predict(pruned, X[out, ]) - y[out])^2
    }
  }
  list(error = colMeans(errors), se = apply(errors, 2, sd) / sqrt(nrow(X)))
}

test_that("cross-validation of a regression tree agrees with a plain loop over the folds", {
  skip_on_cran()
  set.seed(53)
  selected <- selectTree(prr.sequence, prr.X, prr.y, prune = pruneOptions(folds = 5))
  prune <- selected$control$prune
  reference <- referenceRegressionCV(prr.sequence, prr.X, prr.y, prune$fold)

  expect_equal(prune$table$cvError, reference$error, tolerance = 1e-12)
  expect_equal(prune$table$cvSE, reference$se, tolerance = 1e-12)
  expect_identical(sort(unique(prune$fold)), 1:5)
  expect_equal(as.vector(table(prune$fold)), rep(prr.n %/% 5, 5))

  # The lowest error is selected
  expect_identical(which(prune$table$selected), max(which(prune$table$cvError == min(prune$table$cvError))))
  expect_identical(prune$alpha, prr.sequence$steps$alpha[prune$table$selected])

  # The result is the ICT version of the tree of the selected step
  expected <- ict(pruneTree(prr.sequence, prune$alpha))
  expect_identical(selected$nodes, expected$nodes)
  expect_identical(selected$type, "regression")
  expect_equal(nrow(monotoneViolations(selected)), 0)

  # The table holds the training error of every ICT tree
  expect_equal(prune$table$error[prune$table$selected], mean((predict(selected, prr.X) - prr.y)^2))
  expect_identical(prune$table$leaves, prr.sequence$steps$leaves)
  expect_identical(prune$table$ictLeaves[prune$table$selected], sum(selected$nodes$leaf))
  expect_true(all(prune$table$ictLeaves <= prune$table$leaves))

  # The selected tree is neither the largest nor the root on this noisy response
  expect_gt(sum(selected$nodes$leaf), 1)
  expect_lt(which(prune$table$selected), nrow(prune$table))
  expect_gt(which(prune$table$selected), 1)
})

test_that("the one-standard-error rule never selects a larger regression tree", {
  set.seed(54)
  lowest <- selectTree(prr.sequence, prr.X, prr.y)
  set.seed(54)
  oneSE <- selectTree(prr.sequence, prr.X, prr.y, prune = pruneOptions(se = 1))
  expect_identical(lowest$control$prune$fold, oneSE$control$prune$fold)
  expect_gte(oneSE$control$prune$alpha, lowest$control$prune$alpha)
  table <- oneSE$control$prune$table
  lowestRow <- which(lowest$control$prune$table$selected)
  expect_lte(table$cvError[table$selected], table$cvError[lowestRow] + table$cvSE[lowestRow] + 1e-12)
})

test_that("a seed makes the selection of a regression tree reproducible, on any scale of the response", {
  set.seed(55)
  first <- selectTree(prr.sequence, prr.X, prr.y, prune = pruneOptions(folds = 5))
  set.seed(55)
  expect_identical(selectTree(prr.sequence, prr.X, prr.y, prune = pruneOptions(folds = 5)), first)

  set.seed(55)
  scaled <- selectTree(pruneSequence(regressionTree(prr.X, prr.y * 1e6, prr.monotone, 8)), prr.X, prr.y * 1e6, prune = pruneOptions(folds = 5))
  expect_identical(scaled$nodes$node, first$nodes$node)
  expect_equal(scaled$nodes$value, first$nodes$value * 1e6)
})

test_that("a constant response selects the root", {
  set.seed(56)
  single <- selectTree(pruneSequence(regressionTree(prr.X, rep(1, prr.n), prr.monotone, 8)), prr.X, rep(1, prr.n))
  expect_identical(nrow(single$nodes), 1L)
  expect_identical(single$control$prune$table$cvError, 0)
})

test_that("wrong input to selectTree() is refused for a regression tree", {
  expect_error(selectTree(prr.sequence, prr.X["a"], prr.y), "features of the tree")
  expect_error(selectTree(prr.sequence, prr.X, prr.y[-1]), "one finite value per row")
  expect_error(selectTree(prr.sequence, prr.X, c(NA, prr.y[-1])), "one finite value per row")
  expect_error(selectTree(prr.sequence, prr.X, factor(round(prr.y))), "one finite value per row")
})

test_that("the selection does not depend on the unit of the response", {
  skip_on_cran()
  set.seed(57)
  reference <- selectTree(prr.sequence, prr.X, prr.y, prune = pruneOptions(folds = 5, se = 1))
  table <- reference$control$prune$table
  expect_gt(sum(reference$nodes$leaf), 1)

  for (unit in c(1e-8, 1e-3, 1e5, 1e-100, 1e100, 1e150)) {
    y <- prr.y * unit
    set.seed(57)
    expect_no_warning(selected <- selectTree(pruneSequence(regressionTree(prr.X, y, prr.monotone, 8)), prr.X, y,
                                             prune = pruneOptions(folds = 5, se = 1)))
    scaled <- selected$control$prune$table
    expect_identical(selected$nodes$node, reference$nodes$node)
    expect_identical(scaled$selected, table$selected)
    expect_equal(scaled$cvError, table$cvError * unit^2)
    expect_equal(scaled$cvSE, table$cvSE * unit^2)
    expect_true(all(is.finite(scaled$cvError)) && all(is.finite(scaled$cvSE)))
  }
})

test_that("a constant response of very large values is handled", {
  constant <- regressionTree(prr.X, rep(1e300, prr.n), prr.monotone, 8)
  expect_identical(nrow(constant$nodes), 1L)
  expect_identical(constant$nodes$value, 1e300)
  expect_identical(constant$nodes$sse, 0)
  set.seed(59)
  expect_identical(nrow(isotonicTree(prr.X[c("a", "b")], rep(-1e300, prr.n), type = "regression")$nodes), 1L)

  # Values that lie too far apart for a squared error are still refused
  expect_error(regressionTree(prr.X, prr.y * 1e200, prr.monotone, 8), "too far apart")
})

test_that("the printed cross-validated error keeps its digits for a small response", {
  y <- prr.y * 1e-4
  set.seed(58)
  selected <- selectTree(pruneSequence(regressionTree(prr.X, y, prr.monotone, 8)), prr.X, y, prune = pruneOptions(folds = 5))
  line <- grep("^Selected by 5-fold cross-validation", capture.output(print(selected)), value = TRUE)
  expect_length(line, 1)
  expect_false(grepl("CV error 0 ", line, fixed = TRUE))
  expect_match(line, "CV error [0-9.]+e-0[89] \\(SE [0-9.]+e-[01][0-9]\\)")
})

test_that("one extreme response does not hide the steps of the pruning sequence", {
  set.seed(1)
  X <- data.frame(a = runif(200), b = runif(200))
  y <- X$a + X$b + rnorm(200, sd = 0.1)
  sequenceWith <- function(extreme, quantiles) {
    y[1] <- extreme
    pruneSequence(regressionTree(X, y, c(TRUE, TRUE), 7, quantiles = quantiles))$steps
  }
  for (quantiles in list(NULL, 0.5)) {
    expected <- sequenceWith(1e3, quantiles)
    expect_gt(nrow(expected), 15)
    for (extreme in c(1e6, 1e8, 1e10)) {
      steps <- sequenceWith(extreme, quantiles)
      expect_gte(nrow(steps), nrow(expected) - 2)
      expect_false(is.unsorted(steps$alpha, strictly = TRUE))
      expect_equal(steps$leaves[nrow(steps)], 1)
    }
  }
})
