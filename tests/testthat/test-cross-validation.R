# cvFoldErrors() does the work of one fold of selectTree() in a single call.
# It must give the errors of pruneTree(), ict() and predict() for every step.

# The errors of the left-out rows for every complexity, with one tree object
# per step
foldErrorsInR <- function(grown, at, X, y, solver, method) {
  sequence <- pruneSequence(grown)
  regression <- identical(grown$type, "regression")
  errors <- matrix(NA_real_, nrow(X), length(at))
  for (k in seq_along(at)) {
    pruned <- pruneTree(sequence, if (is.finite(at[k])) at[k] else .Machine$double.xmax)
    pruned <- if (regression) ict(pruned, solver = solver) else ict(pruned, solver = solver, method = method)
    predicted <- predict(pruned, X)
    errors[, k] <- if (regression) (predicted - y)^2 else abs(as.integer(predicted) - as.integer(y))
  }
  errors
}

# The same errors from one call
foldErrorsInOneCall <- function(grown, at, X, y, solver, method) {
  sequence <- pruneSequence(grown)
  regression <- identical(grown$type, "regression")
  leafRow <- match(predict(grown, X, type = "node"), grown$nodes$node)
  cvFoldErrors(grown, sequence$pruneAlpha, sequence$steps$alpha, at, leafRow,
               if (regression) y else as.integer(y), if (is.function(solver)) solver else NULL, method == "direct")
}

# Complexities at, between and beyond the steps of a sequence
complexitiesAround <- function(grown) {
  alpha <- pruneSequence(grown)$steps$alpha
  between <- sqrt(alpha[-length(alpha)]) * sqrt(alpha[-1])
  c(alpha, between, max(alpha) * 2, Inf)
}

solverInR <- function(values, weights, pairs) isotonicRegression(values, weights, pairs)

test_that("one call per fold gives the errors of pruning, ICT and prediction per step for a classification tree", {
  skipWithout("MASS")
  for (name in c("boston", "cpus", "rooms")) {
    case <- benchmarks[[name]]
    set.seed(29)
    out <- sample(nrow(case$X)) <= nrow(case$X) %/% 4
    grown <- classificationTree(case$X[!out, ], case$y[!out], unname(case$tree$monotone), case$tree$control$minLeafSize)
    at <- complexitiesAround(grown)
    for (method in c("direct", "original")) {
      expected <- foldErrorsInR(grown, at, case$X[out, ], case$y[out], "maxflow", method)
      expect_identical(foldErrorsInOneCall(grown, at, case$X[out, ], case$y[out], "maxflow", method), expected)
    }
    expected <- foldErrorsInR(grown, at, case$X[out, ], case$y[out], solverInR, "direct")
    expect_identical(foldErrorsInOneCall(grown, at, case$X[out, ], case$y[out], solverInR, "direct"), expected)
  }
})

test_that("one call per fold gives the errors of pruning, ICT and prediction per step for a regression tree", {
  set.seed(31)
  n <- 500
  X <- data.frame(a = runif(n), b = runif(n), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
  y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.5)
  out <- seq_len(n) <= 100
  for (monotone in list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE), c(FALSE, FALSE, FALSE, FALSE))) {
    grown <- regressionTree(X[!out, ], y[!out], monotone, 6)
    at <- complexitiesAround(grown)
    # A solver written in R solves every step on its own, as the loop in R
    # does. The built-in solver carries its solution from step to step and
    # sums the means of pooled leaves in another sequence, so the errors agree
    # up to rounding.
    expected <- foldErrorsInR(grown, at, X[out, ], y[out], solverInR, "direct")
    expect_identical(foldErrorsInOneCall(grown, at, X[out, ], y[out], solverInR, "direct"), expected)
    expected <- foldErrorsInR(grown, at, X[out, ], y[out], "maxflow", "direct")
    expect_equal(foldErrorsInOneCall(grown, at, X[out, ], y[out], "maxflow", "direct"), expected, tolerance = 1e-12)
  }
})

test_that("a tree that is a single leaf gives the error of its label at every complexity", {
  X <- data.frame(a = c(1, 2, 3, 4))
  y <- factor(c("lo", "lo", "hi", "lo"), levels = c("lo", "hi"))
  root <- classificationTree(X, y, TRUE, 4)
  expect_identical(nrow(root$nodes), 1L)
  errors <- foldErrorsInOneCall(root, c(0, 1, Inf), X, y, "maxflow", "direct")
  expect_identical(errors, matrix(c(0, 0, 1, 0), 4, 3))
})

test_that("wrong input to cvFoldErrors() is refused", {
  skipWithout("MASS")
  sequence <- pruneSequence(rooms.tree)
  leafRow <- match(predict(rooms.tree, rooms.X[1:5, ], type = "node"), rooms.tree$nodes$node)
  y <- as.integer(boston.y[1:5])
  alpha <- sequence$steps$alpha
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha[-1], alpha, 0, leafRow, y, NULL, TRUE), "one element per row")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, 0, leafRow, y[-1], NULL, TRUE), "left-out row")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, 0, c(0L, leafRow[-1]), y, NULL, TRUE),
               "rows of the node table")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, 0, c(1L, leafRow[-1]), y, NULL, TRUE),
               "leaves of the grown tree")
  expect_error(cvFoldErrors(rooms.tree, sequence$pruneAlpha, alpha, -1, leafRow, y, NULL, TRUE), "below the first step")
})

# cvErrors() runs all folds in one call and keeps sums in place of the errors
# of the single rows. It must give the sums and the selection of the loop
# over the folds that selectTree() made before: per fold a tree grown on a
# copy of the rows of the fold, and one matrix with the error of every row
# for every step.

# The complexities at which selectTree() cuts the trees of the folds back
cutPoints <- function(sequence, regression) {
  alpha <- sequence$steps$alpha
  following <- c(alpha[-1], Inf)
  at <- if (regression) sqrt(alpha) * sqrt(following) else sqrt(alpha * following)
  at[length(at)] <- Inf
  at
}

# The errors of all rows for every step, from one tree per fold
errorsPerFold <- function(X, y, fold, monotone, minLeafSize, at, solver, method) {
  regression <- is.numeric(y)
  errors <- matrix(0, nrow(X), length(at))
  for (v in sort(unique(fold))) {
    out <- fold == v
    grow <- if (regression) regressionTree else classificationTree
    grown <- grow(X[!out, , drop = FALSE], y[!out], monotone, minLeafSize)
    errors[out, ] <- foldErrorsInOneCall(grown, at, X[out, , drop = FALSE], y[out], solver, method)
  }
  errors
}

# The step that selectTree() selected before, from the errors of all rows
selectedInR <- function(errors, regression, se) {
  n <- nrow(errors)
  scale <- if (regression && max(errors) > 0) max(errors) else 1
  shares <- errors / scale
  totals <- colSums(shares)
  meanShare <- totals / n
  seShare <- apply(shares, 2, sd) / sqrt(n)
  margin <- if (regression) 1e-10 * max(totals) else 0
  best <- which(totals <= min(totals) + margin)
  threshold <- meanShare[max(best)] + se * seShare[max(best)]
  max(which(meanShare <= threshold + if (regression) margin / n else 1e-12))
}

test_that("all folds in one call give the error sums of one tree per fold for a classification tree", {
  skipWithout("MASS")
  for (name in c("boston", "cpus", "rooms")) {
    case <- benchmarks[[name]]
    monotone <- unname(case$tree$monotone)
    minLeafSize <- case$tree$control$minLeafSize
    at <- cutPoints(pruneSequence(case$tree), FALSE)
    n <- nrow(case$X)
    set.seed(41)
    fold <- sample(rep_len(1:5, n))
    for (method in c("direct", "original")) {
      errors <- errorsPerFold(case$X, case$y, fold, monotone, minLeafSize, at, "maxflow", method)
      cv <- cvErrors(case$X, case$y, fold, monotone, minLeafSize, at, NULL, method == "direct")
      # Sums of whole numbers are exact
      expect_identical(cv$total, colSums(errors))
      expect_equal(cv$se, apply(errors, 2, sd) / sqrt(n), tolerance = 1e-12)
      expect_identical(cv$scale, 1)
    }
    errors <- errorsPerFold(case$X, case$y, fold, monotone, minLeafSize, at, solverInR, "direct")
    expect_identical(cvErrors(case$X, case$y, fold, monotone, minLeafSize, at, solverInR, TRUE)$total, colSums(errors))
  }
})

test_that("all folds in one call give the error sums of one tree per fold for a regression tree", {
  set.seed(43)
  n <- 400
  X <- data.frame(a = runif(n), b = round(runif(n), 1), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
  y <- 50 + 10 * (X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.5))
  fold <- sample(rep_len(1:5, n))
  for (monotone in list(c(TRUE, TRUE, FALSE), c(FALSE, FALSE, FALSE))) {
    at <- cutPoints(pruneSequence(regressionTree(X, y, monotone, 6)), TRUE)
    errors <- errorsPerFold(X, y, fold, monotone, 6, at, "maxflow", "direct")
    cv <- cvErrors(X, y, fold, monotone, 6, at, NULL, TRUE)
    expect_identical(cv$scale, diff(range(y)))
    expect_equal(cv$total * cv$scale^2, colSums(errors), tolerance = 1e-12)
    expect_equal(cv$se * cv$scale^2, apply(errors, 2, sd) / sqrt(n), tolerance = 1e-10)
  }
})

test_that("selectTree() selects the step of the loop over the folds and reports its errors", {
  skipWithout("MASS")
  for (name in c("boston", "cpus")) {
    case <- benchmarks[[name]]
    sequence <- pruneSequence(case$tree)
    for (se in c(0, 1)) {
      set.seed(47)
      selected <- selectTree(sequence, case$X, case$y, prune = pruneOptions(folds = 5, se = se))
      prune <- selected$control$prune
      errors <- errorsPerFold(case$X, case$y, prune$fold, unname(case$tree$monotone), case$tree$control$minLeafSize,
                              cutPoints(sequence, FALSE), "maxflow", "direct")
      expect_identical(which(prune$table$selected), selectedInR(errors, FALSE, se))
      expect_equal(prune$table$cvError, colMeans(errors), tolerance = 1e-12)
      expect_equal(prune$table$cvSE, apply(errors, 2, sd) / sqrt(nrow(errors)), tolerance = 1e-12)
    }
  }

  set.seed(53)
  n <- 300
  X <- data.frame(a = runif(n), b = runif(n))
  for (unit in c(1, 1e-6, 1e150)) {
    y <- unit * (X$a + X$b + rnorm(n, sd = 0.4))
    sequence <- pruneSequence(regressionTree(X, y, c(TRUE, TRUE), 6))
    for (se in c(0, 1)) {
      set.seed(59)
      selected <- selectTree(sequence, X, y, prune = pruneOptions(folds = 5, se = se))
      prune <- selected$control$prune
      # The squared errors are computed on a response of ordinary size
      errors <- errorsPerFold(X, y / unit, prune$fold, c(TRUE, TRUE), 6, cutPoints(sequence, TRUE) / unit^2,
                              "maxflow", "direct")
      expect_identical(which(prune$table$selected), selectedInR(errors, TRUE, se))
      expect_equal(prune$table$cvError / unit^2, colMeans(errors), tolerance = 1e-9)
      expect_equal(prune$table$cvSE / unit^2, apply(errors, 2, sd) / sqrt(n), tolerance = 1e-9)
    }
  }
})

test_that("wrong input to cvErrors() is refused", {
  X <- data.frame(a = c(1, 2, 3, 4, 5, 6))
  y <- factor(c("lo", "lo", "hi", "lo", "hi", "hi"), levels = c("lo", "hi"))
  expect_error(cvErrors(X, y, c(1L, 2L), TRUE, 1, 0, NULL, TRUE), "one element per row")
  expect_error(cvErrors(X, y, c(1L, 2L, 1L, 2L, 0L, 1L), TRUE, 1, 0, NULL, TRUE), "at least 1")
  expect_error(cvErrors(X, y, c(1L, 2L, 1L, 2L, NA, 1L), TRUE, 1, 0, NULL, TRUE), "at least 1")
  expect_error(cvErrors(X, y, rep(1L, 6), TRUE, 1, 0, NULL, TRUE), "leave rows to grow")
  expect_error(cvErrors(X, as.character(y), rep(1:2, 3), TRUE, 1, 0, NULL, TRUE), "factor or a numeric")
  expect_error(cvErrors(X, c(1, 2, NA, 4, 5, 6), rep(1:2, 3), TRUE, 1, 0, NULL, TRUE), "missing or infinite")
})

# sequenceTable() describes the monotone tree of every step of a sequence in
# one call. It must give the leaves and the training error of the tree
# objects that pruneTree() and ict() make per step.

# The error of a tree on its training data. For a classification tree it is
# the mean absolute error, from the class counts and labels of its leaves. For
# a regression tree it is the mean squared error, from the squared error of
# every leaf around its mean and the distance of its value from that mean.
treeError <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  if (identical(tree$type, "regression")) {
    grown <- if (is.null(leaves$grownValue)) leaves$value else leaves$grownValue
    return(sum(leaves$sse + leaves$n * (leaves$value - grown)^2) / sum(leaves$n))
  }
  counts <- as.matrix(leaves[paste0("n_", tree$classes)])
  sum(counts * abs(outer(as.integer(leaves$label), seq_along(tree$classes), "-"))) / sum(counts)
}

# The leaves and the error of every step, with one tree object per step
tableInR <- function(sequence, solver, method) {
  regression <- identical(sequence$tree$type, "regression")
  trees <- lapply(sequence$steps$alpha, function(alpha) {
    pruned <- pruneTree(sequence, alpha)
    if (regression) ict(pruned, solver = solver) else ict(pruned, solver = solver, method = method)
  })
  list(leaves = vapply(trees, function(t) sum(t$nodes$leaf), integer(1)),
       error = vapply(trees, treeError, numeric(1)))
}

tableInOneCall <- function(sequence, solver, method) {
  sequenceTable(sequence$tree, sequence$pruneAlpha, sequence$steps$alpha, if (is.function(solver)) solver else NULL,
                method == "direct")
}

test_that("one call describes the monotone tree of every step of a classification tree", {
  skipWithout("MASS")
  for (name in c("boston", "cpus", "rooms")) {
    sequence <- pruneSequence(benchmarks[[name]]$tree)
    for (method in c("direct", "original")) {
      expect_identical(tableInOneCall(sequence, "maxflow", method), tableInR(sequence, "maxflow", method))
    }
    expect_identical(tableInOneCall(sequence, solverInR, "direct"), tableInR(sequence, solverInR, "direct"))
  }
})

test_that("one call describes the monotone tree of every step of a regression tree", {
  set.seed(61)
  n <- 500
  X <- data.frame(a = runif(n), b = runif(n), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
  y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.5)
  for (monotone in list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE), c(FALSE, FALSE, FALSE, FALSE))) {
    sequence <- pruneSequence(regressionTree(X, y, monotone, 6))
    # The errors of the built-in solver agree up to rounding, see above
    expect_identical(tableInOneCall(sequence, solverInR, "direct"), tableInR(sequence, solverInR, "direct"))
    described <- tableInOneCall(sequence, "maxflow", "direct")
    expected <- tableInR(sequence, "maxflow", "direct")
    expect_identical(described$leaves, expected$leaves)
    expect_equal(described$error, expected$error, tolerance = 1e-12)
  }
})

test_that("the table of selectTree() holds the leaves and the error of every step and the selected tree", {
  skipWithout("MASS")
  sequence <- pruneSequence(boston.tree)
  set.seed(67)
  selected <- selectTree(sequence, boston.X, boston.y, prune = pruneOptions(folds = 5))
  prune <- selected$control$prune
  expected <- tableInR(sequence, "maxflow", "direct")
  expect_identical(prune$table$ictLeaves, expected$leaves)
  expect_identical(prune$table$error, expected$error)
  built <- ict(pruneTree(sequence, prune$alpha))
  built$control$prune <- prune
  expect_identical(selected, built)
  expect_identical(sum(selected$nodes$leaf), prune$table$ictLeaves[prune$table$selected])
})

# A SequenceTree carries the isotonic regression of a regression tree from one
# step to the next when the complexities increase, and solves only the leaves
# again whose values lie in the range of the merged leaves. Complexities in
# decreasing order make it solve every step on its own.

test_that("carrying the isotonic regression from step to step gives the result of every step on its own", {
  set.seed(73)
  for (case in 1:6) {
    n <- c(300, 600, 1200)[(case - 1) %% 3 + 1]
    X <- data.frame(a = runif(n), b = round(runif(n), 1), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
    y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = c(0.1, 0.5, 1.5)[(case - 1) %/% 2 + 1])
    out <- seq_len(n) <= n %/% 5
    monotone <- list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE))[[case %% 2 + 1]]
    grown <- regressionTree(X[!out, ], y[!out], monotone, 4)
    sequence <- pruneSequence(grown)
    alpha <- sequence$steps$alpha
    leafRow <- match(predict(grown, X[out, ], type = "node"), grown$nodes$node)

    carried <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, alpha, leafRow, y[out], NULL, TRUE)
    alone <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, rev(alpha), leafRow, y[out], NULL, TRUE)
    expect_equal(carried, alone[, rev(seq_along(alpha))], tolerance = 1e-12)

    # Steps that are skipped merge many leaves at once
    some <- alpha[unique(round(seq(1, length(alpha), length.out = 7)))]
    carried <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, some, leafRow, y[out], NULL, TRUE)
    alone <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, rev(some), leafRow, y[out], NULL, TRUE)
    expect_equal(carried, alone[, rev(seq_along(some))], tolerance = 1e-12)

    expect_equal(sequenceTable(grown, sequence$pruneAlpha, alpha, NULL, TRUE),
                 tableInR(sequence, "maxflow", "direct"), tolerance = 1e-12)
  }
})

test_that("carrying the leaves that reach one half from step to step gives the labels of every step on its own", {
  set.seed(79)
  for (case in 1:12) {
    n <- c(300, 600, 1200)[(case - 1) %% 3 + 1]
    classes <- c(2, 3, 5, 10)[(case - 1) %% 4 + 1]
    X <- data.frame(a = runif(n), b = round(runif(n), 1), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
    signal <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = c(0.2, 0.6)[case %% 2 + 1])
    y <- cut(signal, quantile(signal, 0:classes / classes), include.lowest = TRUE, labels = seq_len(classes))
    out <- seq_len(n) <= n %/% 5
    monotone <- list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE))[[case %% 2 + 1]]
    grown <- classificationTree(X[!out, ], y[!out], monotone, sample(1:5, 1))
    sequence <- pruneSequence(grown)
    alpha <- sequence$steps$alpha
    leafRow <- match(predict(grown, X[out, ], type = "node"), grown$nodes$node)
    some <- alpha[unique(round(seq(1, length(alpha), length.out = 7)))]

    for (method in c("direct", "original")) {
      direct <- method == "direct"
      carried <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, alpha, leafRow, as.integer(y[out]), NULL, direct)
      alone <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, rev(alpha), leafRow, as.integer(y[out]), NULL, direct)
      expect_identical(carried, alone[, rev(seq_along(alpha)), drop = FALSE])

      # Steps that are skipped merge many leaves at once
      carried <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, some, leafRow, as.integer(y[out]), NULL, direct)
      alone <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, rev(some), leafRow, as.integer(y[out]), NULL, direct)
      expect_identical(carried, alone[, rev(seq_along(some)), drop = FALSE])

      expect_identical(tableInOneCall(sequence, "maxflow", method), tableInR(sequence, "maxflow", method))
    }
  }
})

# The same carrying for the monotone quantiles of a tree for quantiles, every
# level on its own. The solver gives the same numbers either way.

test_that("carrying the monotone quantiles from step to step gives the result of every step on its own", {
  set.seed(83)
  for (case in 1:12) {
    n <- c(300, 600, 1200)[(case - 1) %% 3 + 1]
    X <- data.frame(a = runif(n), b = round(runif(n), 1), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
    y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.1 + c(0.2, 0.6, 1.5)[(case - 1) %/% 4 + 1] * X$a)
    # Rounded responses give many leaves with the same quantile
    if (case %% 2 == 0) y <- round(y, 1)
    out <- seq_len(n) <= n %/% 5
    monotone <- list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE))[[case %% 2 + 1]]
    levels <- list(0.5, c(0.1, 0.5, 0.9), c(0.05, 0.3, 0.95), 0.9)[[(case - 1) %% 4 + 1]]
    grown <- regressionTree(X[!out, ], y[!out], monotone, 4, quantiles = levels)
    sequence <- pruneSequence(grown)
    alpha <- sequence$steps$alpha
    leafRow <- match(predict(grown, X[out, ], type = "node"), grown$nodes$node)

    carried <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, alpha, leafRow, y[out], NULL, TRUE)
    alone <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, rev(alpha), leafRow, y[out], NULL, TRUE)
    expect_identical(carried, alone[, rev(seq_along(alpha)), drop = FALSE])

    # Steps that are skipped merge many leaves at once
    some <- alpha[unique(round(seq(1, length(alpha), length.out = 7)))]
    carried <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, some, leafRow, y[out], NULL, TRUE)
    alone <- cvFoldErrors(grown, sequence$pruneAlpha, alpha, rev(some), leafRow, y[out], NULL, TRUE)
    expect_identical(carried, alone[, rev(seq_along(some)), drop = FALSE])

    # The table of the sequence against trees that are built one by one
    described <- sequenceTable(grown, sequence$pruneAlpha, alpha, NULL, TRUE)
    for (s in unique(round(seq(1, length(alpha), length.out = 6)))) {
      made <- ict(pruneTree(sequence, alpha[s]))
      expect_identical(described$leaves[s], sum(made$nodes$leaf))
      q <- predict(made, X[!out, ], type = "quantile")
      loss <- mean(vapply(seq_along(levels), function(j) {
        sum(ifelse(y[!out] >= q[, j], levels[j] * (y[!out] - q[, j]), (1 - levels[j]) * (q[, j] - y[!out])))
      }, numeric(1)))
      expect_equal(described$error[s], loss / sum(!out), tolerance = 1e-10)
    }
  }
})
