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

# --- the best monotone fit of a tree, without the solvers of the package ------
#
# referenceFit() computes for a grown tree of any type what relabel() must give
# its leaves. The means and the class shares are fitted with quadprog and the
# quantiles with lpSolve, so none of the solvers of the package takes part.

# The order on the leaves of a tree as all pairs of leaf positions. For a tree
# without oblique splits it is derived from the bounds and the factor levels of
# the leaves. The order of a tree with oblique splits is the one that it
# stores, which test-oblique-order.R compares with a reference of its own.
referencePairs <- function(tree) {
  leaves <- tree$nodes$node[tree$nodes$leaf]
  none <- matrix(0L, 0, 2)
  if (length(leaves) < 2 || !any(tree$monotone)) return(none)
  if (!is.null(tree$nodes$splitWeights) || is.null(tree$nodes$splitVar)) {
    order <- leafOrder(tree)
    return(cbind(match(order$lower, leaves), match(order$upper, leaves)))
  }

  regions <- leafRegions(tree)
  lower <- do.call(rbind, lapply(regions, `[[`, "lower"))
  upper <- do.call(rbind, lapply(regions, `[[`, "upper"))
  # Whether row leaf a can hold a value below one of column leaf b
  precedes <- matrix(TRUE, length(leaves), length(leaves))
  for (feature in names(tree$features)) {
    below <- outer(lower[, feature], upper[, feature], "<")
    precedes <- precedes & if (tree$monotone[[feature]]) below else below & t(below)
    # Leaves on different levels of an unordered factor are not compared
    own <- lapply(regions, function(region) {
      if (is.null(region$levels[[feature]])) seq_along(tree$features[[feature]]$levels) else region$levels[[feature]]
    })
    if (any(lengths(own) > 0)) {
      precedes <- precedes & outer(seq_along(own), seq_along(own), Vectorize(function(a, b) any(own[[a]] %in% own[[b]])))
    }
  }
  diag(precedes) <- FALSE
  unname(which(precedes, arr.ind = TRUE))
}

# The monotone labels: the first class at whose threshold the antitonic
# regression of the cumulative shares reaches one half (equation 7 of the ICT
# paper). Shares are ratios of counts, so none lies closer below one half than
# 1 / (2n), and the margin of 1 / (4n) absorbs the rounding of the regression.
referenceLabels <- function(tree, pairs, regression = isotonicRegressionQP) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  counts <- unname(as.matrix(leaves[paste0("n_", tree$classes)]))
  size <- rowSums(counts)
  labels <- rep(length(tree$classes), nrow(counts))
  for (class in rev(seq_len(length(tree$classes) - 1))) {
    share <- rowSums(counts[, seq_len(class), drop = FALSE]) / size
    fitted <- regression(share, size, pairs[, 2:1, drop = FALSE])
    labels[fitted >= 0.5 - 1 / (4 * sum(size))] <- class
  }
  factor(tree$classes[labels], levels = tree$classes)
}

# The monotone quantiles of groups of observations at one level: the lowest
# total pinball loss as a linear programme, and then the lowest values among
# the solutions with that loss as a second one. The variables are the quantile
# of every group and, for every distinct observation of a group, its distance
# above and below that quantile.
isotonicQuantilesLP <- function(observations, pairs, level) {
  shift <- min(unlist(observations))
  counted <- lapply(observations, function(y) rle(sort(y - shift)))
  group <- rep(seq_along(counted), vapply(counted, function(own) length(own$values), 1L))
  value <- unlist(lapply(counted, `[[`, "values"))
  times <- unlist(lapply(counted, `[[`, "lengths"))
  nGroups <- length(observations)
  m <- length(value)

  distances <- cbind(outer(group, seq_len(nGroups), "=="), diag(m), -diag(m))
  order <- matrix(0, nrow(pairs), ncol(distances))
  order[cbind(seq_len(nrow(pairs)), pairs[, 1])] <- -1
  order[cbind(seq_len(nrow(pairs)), pairs[, 2])] <- 1
  loss <- c(numeric(nGroups), level * times, (1 - level) * times)
  constraints <- rbind(distances, order)
  direction <- rep(c("=", ">="), c(m, nrow(pairs)))
  bound <- c(value, numeric(nrow(pairs)))

  best <- lpSolve::lp("min", loss, constraints, direction, bound)
  stopifnot(best$status == 0)
  lowest <- lpSolve::lp("min", rep(c(1, 0), c(nGroups, 2 * m)), rbind(constraints, loss), c(direction, "<="),
                        c(bound, best$objval + 1e-9))
  stopifnot(lowest$status == 0)
  lowest$solution[seq_len(nGroups)] + shift
}

# The best monotone fit of the leaves of a grown tree, in a list with one
# element per column of the node table that relabel() changes. X and y are the
# training data, which only a tree for quantiles needs.
referenceFit <- function(tree, X = NULL, y = NULL) {
  pairs <- referencePairs(tree)
  leaves <- tree$nodes[tree$nodes$leaf, ]
  if (tree$type == "classification") {
    return(list(label = referenceLabels(tree, pairs)))
  }
  if (is.null(tree$quantiles)) {
    return(list(value = isotonicRegressionQP(leaves$value, leaves$n, pairs)))
  }
  observations <- split(y, factor(predict(tree, X, type = "node"), levels = leaves$node))
  fitted <- lapply(tree$quantiles, function(level) isotonicQuantilesLP(observations, pairs, level))
  names(fitted) <- paste0("q", round(100 * tree$quantiles))
  fitted
}
