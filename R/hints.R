# Hints: messages for input that is valid and probably not what the user
# meant, such as a numeric response that looks like class labels. Every hint
# of the package goes through giveHints(), so that hints have one form, one
# class and one switch. The functions that end in Hint only write the text of
# a hint, as a character vector of length one, or of length zero when the hint
# does not apply.

# Signals the hints of one call as a single message of class
# isotonicTreesHint. Several hints become a list with one line per hint. The
# message ends with the way to switch hints off. Nothing is signalled when
# there are no hints or when the option isotonicTrees.hints is FALSE.
giveHints <- function(hints) {
  hints <- as.character(hints)
  if (length(hints) == 0 || isFALSE(getOption("isotonicTrees.hints", TRUE))) {
    return(invisible(hints))
  }
  text <- if (length(hints) == 1) {
    hints
  } else {
    paste0("isotonicTree() has ", length(hints), " hints:\n", paste0("- ", hints, collapse = "\n"))
  }
  text <- paste0(text, "\nSwitch hints off with options(isotonicTrees.hints = FALSE).\n")
  message(structure(class = c("isotonicTreesHint", "message", "condition"), list(message = text, call = NULL)))
  invisible(hints)
}

# The number of distinct values up to which a response of whole numbers is
# taken to be a set of classes that was stored as numbers
classLikeValues <- 10

# The hint for a numeric response that looks like class labels: only whole
# numbers, with at most classLikeValues distinct values. A regression tree is
# still grown, and the hint says how to get a classification tree and how to
# confirm the regression tree.
classLikeHint <- function(y) {
  values <- sort(unique(y[is.finite(y)]))
  classLike <- length(values) >= 1 && length(values) <= classLikeValues && all(values == round(values))
  if (!classLike) {
    return(character(0))
  }
  paste0("y is numeric, so a regression tree is grown, but it holds only ", length(values),
         " distinct whole number", if (length(values) > 1) "s", " (", paste(values, collapse = ", "),
         "), which look like classes. For a classification tree, convert y with factor() or ordered(). ",
         "For a regression tree without this hint, set type = \"regression\".")
}

# The share of the squared error of the response above which a single row
# decides how a tree for the mean is pruned. In our measurements on 200 rows
# the cross-validation began to return a tree of one leaf at about this share.
# One row of normally distributed responses held at most 30 percent of it.
dominantRowShare <- 0.9

# The hint for a response in which one row holds nearly all of the squared
# error, such as a code for an unknown value. A response that is not valid is
# refused later, by the grower.
dominantRowHint <- function(y) {
  if (length(y) < 3 || !all(is.finite(y)) || min(y) == max(y)) {
    return(character(0))
  }
  # Shares do not depend on the unit, and small numbers do not overflow
  scaled <- y / max(abs(y))
  squares <- (scaled - mean(scaled))^2
  row <- which.max(squares)
  share <- squares[row] / sum(squares)
  if (is.na(share) || share <= dominantRowShare) {
    return(character(0))
  }
  paste0("Row ", row, " holds ", floor(100 * share), " percent of the squared error of y, with the value ",
         format(unname(y[row]), digits = 10), ". This one response can keep the tree from finding the differences between ",
         "the other rows. Check the value, or set quantiles = quantileOptions(0.5, calibrate = \"shift\") for a tree ",
         "that predicts the median, which a single response hardly changes.")
}

# The hint for plain factors among the features when monotone is left at its
# default TRUE: they are left out of the constraint, since their levels carry
# no order.
plainFactorHint <- function(X, monotone) {
  plain <- vapply(X, function(x) is.factor(x) && !is.ordered(x), logical(1))
  if (!identical(monotone, TRUE) || !any(plain)) {
    return(character(0))
  }
  paste0("Plain factors are not constrained to be monotone: ", paste(names(X)[plain], collapse = ", "),
         ". Convert a factor with ordered() to constrain it.")
}

# The hint for oblique splits that were asked for on data without two monotone
# numeric features to add up. The tree then has ordinary splits only.
noObliqueHint <- function(X, monotoneCols, oblique) {
  wanted <- length(oblique) == 1 && !is.na(oblique) && (isTRUE(oblique) || (is.numeric(oblique) && oblique > 0))
  usable <- names(X)[monotoneCols & vapply(X, is.numeric, logical(1))]
  if (!wanted || length(usable) >= 2) {
    return(character(0))
  }
  paste0("The tree has no oblique splits. They need at least two monotone numeric features, and the data has ",
         if (length(usable) == 0) "none" else paste0("only one, ", usable), ".")
}

# The number of levels above which the search over the subsets of an
# unordered factor becomes slow. One split of a node then tries more than
# 2^20 subsets, which takes a noticeable time per node, and cross-validation
# repeats it for every fold.
slowFactorLevels <- 20

# The unordered factors that will make the split search slow: factors that
# are not constrained, with more levels in the data than slowFactorLevels,
# when there are more than two classes. With two classes the search takes a
# shortcut and stays fast.
slowFactors <- function(X, y, monotoneCols) {
  if (nlevels(y) <= 2) {
    return(integer(0))
  }
  present <- vapply(X, function(x) if (is.factor(x)) length(unique(x[!is.na(x)])) else 0L, integer(1))
  present[!monotoneCols & present > slowFactorLevels]
}

# The hint, given before growing, for the factors that slowFactors() finds.
slowFactorHint <- function(X, y, monotoneCols) {
  slow <- slowFactors(X, y, monotoneCols)
  if (length(slow) == 0) {
    return(character(0))
  }
  subsets <- format(2^(slow - 1) - 1, big.mark = ",", scientific = FALSE, trim = TRUE)
  paste0("The unordered factor", if (length(slow) > 1) "s", " ",
         paste0("'", names(slow), "' (", slow, " levels)", collapse = ", "),
         " will make growing the tree slow: a split on ", if (length(slow) > 1) "such a factor" else "it",
         " tries every subset of its levels, up to ", paste(subsets, collapse = " and "),
         " in a node. The result is exact, so please wait, or convert the factor with ordered() if its levels ",
         "have an order, or group its levels into fewer.")
}

# The hint for data with too few rows for the cross-validation that was asked
# for: a single row, or fewer rows than parts.
foldsHint <- function(rows, folds) {
  if (rows < 2) {
    return("The data has a single row, so the size of the tree is not selected by cross-validation.")
  }
  if (is.numeric(folds) && length(folds) == 1 && !is.na(folds) && folds > rows) {
    return(paste0("The data has ", rows, " rows, fewer than the ", folds, " parts of the cross-validation, so ", rows,
                  " parts are used, one per row. Set folds in pruneOptions() to silence this hint."))
  }
  character(0)
}

# The number of rows per observation of the minimum leaf size above which the
# grown tree can become very large. Noisy data gives about one leaf per 1.25
# times the minimum leaf size, so this is a tree of about 20,000 leaves, which
# took 3 seconds and 240 MB to grow in our measurements. Time and memory grow
# with the square of the number of leaves, and cross-validation grows a tree
# in every part.
largeTreeRows <- 25000

# The hint, given before growing, for data with so many rows that the grown
# tree can become very large, when no rule stops the growing early.
largeTreeHint <- function(rows, minLeafSize, maxDepth, minImprovement) {
  limited <- (is.numeric(maxDepth) && length(maxDepth) == 1 && is.finite(maxDepth)) ||
    (is.numeric(minImprovement) && length(minImprovement) == 1 && !is.na(minImprovement) && minImprovement > 0)
  valid <- is.numeric(minLeafSize) && length(minLeafSize) == 1 && !is.na(minLeafSize) && minLeafSize >= 1
  if (limited || !valid || rows / minLeafSize <= largeTreeRows) {
    return(character(0))
  }
  leaves <- format(signif(rows / (1.25 * minLeafSize), 2), big.mark = ",", scientific = FALSE, trim = TRUE)
  paste0("With ", format(rows, big.mark = ",", scientific = FALSE, trim = TRUE), " rows and minLeafSize = ", minLeafSize,
         " the grown tree can have about ", leaves, " leaves on noisy data. The time and the memory to grow it ",
         "increase with the square of the number of leaves. A larger minLeafSize, or a limit with maxDepth or ",
         "minImprovement, keeps the grown tree small.")
}

# The hint, given before growing, for quantile levels that a smallest leaf
# answers with its smallest or its largest response. The quantile of n
# responses at a level is the response with at least that share of them at or
# below it, so it is the smallest when the level times n is at most 1, and the
# largest when one minus the level times n is below 1. A new response lies
# beyond the extreme of n responses with a chance of 1 in n + 1, which is more
# than the level allows. isotonicTree() gives the hint only for a tree whose
# quantiles are not calibrated, since the calibration moves them outward.
extremeQuantileHint <- function(quantiles, minLeafSize) {
  valid <- is.numeric(quantiles) && length(quantiles) >= 1 && !anyNA(quantiles) &&
    is.numeric(minLeafSize) && length(minLeafSize) == 1 && !is.na(minLeafSize) && minLeafSize >= 1
  if (!valid) {
    return(character(0))
  }
  percent <- sort(unique(round(quantiles * 100)))
  percent <- percent[percent >= 1 & percent <= 99]
  size <- floor(minLeafSize)
  # The number of responses at or below the quantile, as the grower counts it
  rank <- (percent * size + 99) %/% 100
  smallest <- percent[percent < 50 & rank == 1]
  largest <- percent[percent > 50 & rank == size]
  if (length(smallest) + length(largest) == 0) {
    return(character(0))
  }
  outermost <- min(c(smallest, 100 - largest)) / 100
  parts <- c(
    if (length(smallest) > 0) paste0("smallest response as its quantile at level ", paste(smallest / 100, collapse = ", ")),
    if (length(largest) > 0) paste0("largest response as its quantile at level ", paste(largest / 100, collapse = ", "))
  )
  paste0("With minLeafSize = ", minLeafSize, " a leaf of that size has its ", paste(parts, collapse = " and its "),
         ". New responses then fall beyond these quantiles more often than the levels say. A minLeafSize of at least ",
         ceiling(2 / outermost), " keeps the quantiles away from the extremes of a leaf. With prune = \"cv\" the ",
         "quantiles are calibrated on the left-out rows, unless calibrate = \"none\" is stated in quantileOptions().")
}
