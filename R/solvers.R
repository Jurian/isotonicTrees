#' Isotonic regression solved as a quadratic program
#'
#' Computes the same fitted values as [isotonicRegression()], with the general
#' quadratic programming solver of the quadprog package. The result agrees with
#' [isotonicRegression()] up to the numerical precision of that solver.
#'
#' The function has the arguments and the return value of
#' [isotonicRegression()], and shows what a solver written in R looks like.
#'
#' @inheritParams isotonicRegression
#' @return A numeric vector with the fitted value of every element. It carries
#'   the names of `values`.
#' @examples
#' # Three elements in a chain: the first must not exceed the second, and so on
#' values <- c(3, 1, 2)
#' pairs <- cbind(c(1, 2), c(2, 3))
#' if (requireNamespace("quadprog", quietly = TRUE)) {
#'   isotonicRegressionQP(values, weights = c(1, 1, 1), pairs = pairs)
#' }
#' @export
isotonicRegressionQP <- function(values, weights, pairs) {

  if (!requireNamespace("quadprog", quietly = TRUE)) {
    stop("isotonicRegressionQP() needs the quadprog package.")
  }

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
