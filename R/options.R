#' Options for the quantiles of a tree
#'
#' Collects the quantile levels of a regression tree together with the
#' choices that only a tree for quantiles has, for the argument `quantiles`
#' of [isotonicTree()]. Plain levels, as in `quantiles = c(0.1, 0.5, 0.9)`,
#' stand for `quantileOptions(c(0.1, 0.5, 0.9))`.
#'
#' @param levels One or more quantile levels, multiples of 0.01 from 0.01 to
#'   0.99.
#' @param criterion The split criterion. `"squaredError"` chooses every split
#'   on the squared error around the means of the two sides. `"pinball"`
#'   chooses it on the pinball loss around their quantiles, averaged over the
#'   levels. `"pinball"` is worth a try on any data set, and most of all when
#'   a feature may change the spread of the response more than its centre.
#'   Compare the loss of the two on rows that were left out of the fit, since
#'   neither is always better. The section on quantiles of [isotonicTree()]
#'   gives the background.
#' @param calibrate How the quantiles of a tree whose size is selected by
#'   cross-validation are moved so that they hold on the left-out rows, as
#'   described for [selectTree()]. An interval between two levels then holds
#'   about the share of new responses that the levels say, where it holds
#'   fewer without. `"spread"` moves every level by one number times the
#'   standard deviation of the responses in the leaf, so that a leaf with a
#'   wide spread moves further than one with a narrow spread. `"shift"` moves
#'   every level by one number for all leaves. `"none"` keeps the quantiles
#'   of the training data.
#' @return An object of class `quantileOptions`.
#' @seealso [pruneOptions()], [ictOptions()]
#' @examples
#' set.seed(1)
#' isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 5,
#'              quantiles = quantileOptions(c(0.1, 0.5, 0.9), criterion = "pinball"))
#' @export
quantileOptions <- function(levels, criterion = c("squaredError", "pinball"), calibrate = c("spread", "shift", "none")) {
  if (missing(levels) || !is.numeric(levels) || length(levels) == 0 || anyNA(levels)) {
    stop("levels must hold one or more quantile levels, such as c(0.1, 0.5, 0.9).", call. = FALSE)
  }
  criterion <- match.arg(criterion)
  structure(list(levels = levels, criterion = criterion, calibrate = asCalibrate(calibrate)), class = "quantileOptions")
}

# The way of calibrating that an argument calibrate names, where the vector of
# all three ways, the default of the argument, stands for the first.
asCalibrate <- function(calibrate) {
  ways <- c("spread", "shift", "none")
  if (identical(calibrate, ways)) {
    return("spread")
  }
  if (!is.character(calibrate) || length(calibrate) != 1 || !calibrate %in% ways) {
    stop("calibrate must be \"spread\", \"shift\" or \"none\".", call. = FALSE)
  }
  calibrate
}

#' Options for selecting the size of a tree
#'
#' Collects how the size of a tree is selected, for the argument `prune` of
#' [isotonicTree()]. The plain values `prune = "cv"` and `prune = "none"`
#' stand for `pruneOptions("cv")` and `pruneOptions("none")`.
#'
#' @param method `"cv"` to select the size of the tree by cross-validation, or
#'   `"none"` to keep the grown tree.
#' @param folds,se The number of parts for the cross-validation and the number
#'   of standard errors of the selection rule, as described for
#'   [selectTree()]. Used only with `method = "cv"`.
#' @return An object of class `pruneOptions`.
#' @seealso [quantileOptions()], [ictOptions()]
#' @examples
#' set.seed(1)
#' isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3,
#'              prune = pruneOptions(folds = 5, se = 1))
#' @export
pruneOptions <- function(method = c("cv", "none"), folds = 10, se = 0) {
  method <- match.arg(method)
  if (!is.numeric(folds) || length(folds) != 1 || is.na(folds) || folds != round(folds) || folds < 2) {
    stop("folds must be a whole number of at least 2.", call. = FALSE)
  }
  if (!is.numeric(se) || length(se) != 1 || is.na(se) || se < 0) {
    stop("se must be a single number of at least 0.", call. = FALSE)
  }
  structure(list(method = method, folds = folds, se = se), class = "pruneOptions")
}

#' Options for making a tree monotone
#'
#' Collects how [ict()] makes a tree monotone, for the argument `ict` of
#' [isotonicTree()]. The plain values `ict = "direct"` and `ict = "original"`
#' stand for `ictOptions(method = "direct")` and
#' `ictOptions(method = "original")`.
#'
#' @param solver The solver of the isotonic regression, as described for
#'   [relabel()].
#' @param method The `method` of [ict()] for a classification tree:
#'   `"direct"` for a single relabelling, which is the default, or
#'   `"original"` for the algorithm as published, which is slower. Not used
#'   for a regression tree.
#' @return An object of class `ictOptions`.
#' @seealso [quantileOptions()], [pruneOptions()]
#' @examples
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' isotonicTree(trees[c("Girth", "Height")], volume, minLeafSize = 3, prune = "none",
#'              ict = ictOptions(method = "original"))
#' @export
ictOptions <- function(solver = "maxflow", method = c("direct", "original")) {
  checkSolver(solver)
  method <- match.arg(method)
  structure(list(solver = solver, method = method), class = "ictOptions")
}

# The options for the quantiles behind the argument quantiles of
# isotonicTree(): NULL for a tree of means, the options for plain levels, or
# the options as they were given.
asQuantileOptions <- function(quantiles) {
  if (is.null(quantiles) || inherits(quantiles, "quantileOptions")) {
    return(quantiles)
  }
  if (!is.numeric(quantiles)) {
    stop("quantiles must be NULL, quantile levels such as c(0.1, 0.5, 0.9), or the result of quantileOptions().",
         call. = FALSE)
  }
  quantileOptions(quantiles)
}

# The options for selecting the size behind the argument prune of
# isotonicTree(): the options for a plain "cv" or "none", or the options as
# they were given.
asPruneOptions <- function(prune) {
  if (inherits(prune, "pruneOptions")) {
    return(prune)
  }
  if (!is.character(prune) || length(prune) != 1 || !(prune %in% c("cv", "none"))) {
    stop("prune must be \"cv\", \"none\" or the result of pruneOptions().", call. = FALSE)
  }
  pruneOptions(prune)
}

# The options for the monotone step behind the argument ict of
# isotonicTree(): the options for a plain "direct" or "original", or the
# options as they were given.
asIctOptions <- function(ict) {
  if (inherits(ict, "ictOptions")) {
    return(ict)
  }
  if (!is.character(ict) || length(ict) != 1 || !(ict %in% c("direct", "original"))) {
    stop("ict must be \"direct\", \"original\" or the result of ictOptions().", call. = FALSE)
  }
  ictOptions(method = ict)
}
