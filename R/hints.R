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

# The hint that names the order of the classes when the response is a plain
# factor whose order was probably not chosen: three or more levels in
# alphabetical order, which is what factor() gives for a character vector.
# With two levels a wrong order only swaps the direction, levels that are all
# numbers sort as intended in most cases, and levels in another order were
# set on purpose, as cut() or factor(levels = ) do. An ordered factor states
# its order and gets no hint.
classOrderHint <- function(y) {
  classes <- levels(y)
  numbers <- suppressWarnings(!anyNA(as.numeric(classes)))
  doubtful <- !is.ordered(y) && length(classes) >= 3 && !numbers && !is.unsorted(classes)
  if (!doubtful) {
    return(character(0))
  }
  paste0("y is a factor without a stated order, so its classes are ordered by its levels: ",
         paste(classes, collapse = " < "), ". The levels are in alphabetical order, which factor() gives by ",
         "default. If the classes have another order, state it with factor(y, levels = ...) or ",
         "ordered(y, levels = ...). To confirm this order and silence this hint, convert y with ordered().")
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
                  " parts are used, one per row. Set folds to silence this hint."))
  }
  character(0)
}
