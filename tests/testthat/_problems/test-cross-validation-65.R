# Extracted from test-cross-validation.R:65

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

# test -------------------------------------------------------------------------
set.seed(31)
n <- 500
X <- data.frame(a = runif(n), b = runif(n), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
y <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.5)
out <- seq_len(n) <= 100
for (monotone in list(c(TRUE, TRUE, FALSE, FALSE), c(TRUE, TRUE, TRUE, FALSE), c(FALSE, FALSE, FALSE, FALSE))) {
    grown <- regressionTree(X[!out, ], y[!out], monotone, 6)
    at <- complexitiesAround(grown)
    for (solver in list("maxflow", solverInR)) {
      expected <- foldErrorsInR(grown, at, X[out, ], y[out], solver, "direct")
      expect_identical(foldErrorsInOneCall(grown, at, X[out, ], y[out], solver, "direct"), expected)
    }
  }
