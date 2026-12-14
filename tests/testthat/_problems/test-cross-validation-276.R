# Extracted from test-cross-validation.R:276

# setup ------------------------------------------------------------------------
library(testthat)
test_env <- simulate_test_env(package = "isotonicTrees", path = "..")
attach(test_env, warn.conflicts = FALSE)

# prequel ----------------------------------------------------------------------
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
foldErrorsInOneCall <- function(grown, at, X, y, solver, method) {
  sequence <- pruneSequence(grown)
  regression <- identical(grown$type, "regression")
  leafRow <- match(predict(grown, X, type = "node"), grown$nodes$node)
  cvFoldErrors(grown, sequence$pruneAlpha, sequence$steps$alpha, at, leafRow,
               if (regression) y else as.integer(y), if (is.function(solver)) solver else NULL, method == "direct")
}
complexitiesAround <- function(grown) {
  alpha <- pruneSequence(grown)$steps$alpha
  between <- sqrt(alpha[-length(alpha)]) * sqrt(alpha[-1])
  c(alpha, between, max(alpha) * 2, Inf)
}
solverInR <- function(values, weights, pairs) isotonicRegression(values, weights, pairs)
cutPoints <- function(sequence, regression) {
  alpha <- sequence$steps$alpha
  following <- c(alpha[-1], Inf)
  at <- if (regression) sqrt(alpha) * sqrt(following) else sqrt(alpha * following)
  at[length(at)] <- Inf
  at
}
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
treeError <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  if (identical(tree$type, "regression")) {
    grown <- if (is.null(leaves$grownValue)) leaves$value else leaves$grownValue
    return(sum(leaves$sse + leaves$n * (leaves$value - grown)^2) / sum(leaves$n))
  }
  counts <- as.matrix(leaves[paste0("n_", tree$classes)])
  sum(counts * abs(outer(as.integer(leaves$label), seq_along(tree$classes), "-"))) / sum(counts)
}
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

# test -------------------------------------------------------------------------
set.seed(61)
n <- 500
X <- data.frame(a = runif(n), b = runif(n), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.5)
for (monotone in list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE), c(FALSE, FALSE, FALSE, FALSE))) {
    sequence <- pruneSequence(regressionTree(X, y, monotone, 6))
    for (solver in list("maxflow", solverInR)) {
      expect_identical(tableInOneCall(sequence, solver, "direct"), tableInR(sequence, solver, "direct"))
    }
  }
