# A second isotonic regression solver, used as an independent reference for
# the exact solver and as a solver written in R that is given to relabel(),
# ict() and isotonicTree(). It has the arguments and the return value of
# isotonicRegression() and solves the regression as a quadratic program with
# the quadprog package. A test that uses it skips when quadprog is missing.
isotonicRegressionQP <- function(values, weights, pairs) {

  n <- length(values)
  if (is.null(weights)) weights <- rep(1, n)
  if (is.null(pairs)) return(values)

  # A pair of an element with itself carries no constraint
  pairs <- as.matrix(pairs)
  pairs <- pairs[pairs[, 1] != pairs[, 2], , drop = FALSE]
  if (nrow(pairs) == 0) return(values)

  # One column per pair: fitted[upper] - fitted[lower] >= 0
  constraints <- matrix(0, nrow = n, ncol = nrow(pairs))
  constraints[cbind(pairs[, 1], seq_len(nrow(pairs)))] <- -1
  constraints[cbind(pairs[, 2], seq_len(nrow(pairs)))] <- 1

  solution <- quadprog::solve.QP(
    Dmat = diag(weights, nrow = n), dvec = weights * values,
    Amat = constraints, bvec = rep(0, nrow(pairs))
  )

  fitted <- solution$solution
  names(fitted) <- names(values)
  fitted
}
