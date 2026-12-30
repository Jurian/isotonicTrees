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
#'   neither is always better. The help page [treeTypes] gives the
#'   background.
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
#' @seealso [treeTypes], [pruneOptions()]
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
#' @seealso [treeTypes], [quantileOptions()]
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

#' Options for oblique splits
#'
#' Collects how splits on a weighted sum of features are made, for the
#' argument `oblique` of [isotonicTree()], [classificationTree()] and
#' [regressionTree()]. The plain value `oblique = TRUE` stands for
#' `obliqueOptions()`. The section on oblique splits of [isotonicTree()]
#' describes these splits.
#'
#' @param method How the weights of the sum are computed from the rows of a
#'   node. `"leastSquares"` takes the slopes of a least squares fit, in which
#'   classes count as the numbers 1, 2, 3 and so on. `"logistic"` takes the
#'   slopes of a logistic regression, or of the proportional odds model when
#'   there are more than two classes, and needs a factor as the response.
#'   `"both"` tries the two in every node and keeps the better split, which
#'   takes about one and a half to three times as long as least squares alone.
#'   For a numeric response `"both"` is the same as `"leastSquares"`.
#' @param rowsPerFeature The number of rows that a node needs for an oblique
#'   split, for each of the monotone numeric features that vary in it.
#' @return An object of class `obliqueOptions`.
#' @seealso [treeTypes], [pruneOptions()], [quantileOptions()]
#' @examples
#' volume <- cut(trees$Volume, c(0, 25, 80), labels = c("small", "large"))
#' set.seed(1)
#' isotonicTree(trees[c("Girth", "Height")], volume, minLeafSize = 3,
#'              oblique = obliqueOptions(method = "logistic"))
#' @export
obliqueOptions <- function(method = c("both", "leastSquares", "logistic"), rowsPerFeature = 5) {
  method <- match.arg(method)
  if (!is.numeric(rowsPerFeature) || length(rowsPerFeature) != 1 || !is.finite(rowsPerFeature) || rowsPerFeature <= 0) {
    stop("rowsPerFeature must be a single number above 0.", call. = FALSE)
  }
  structure(list(method = method, rowsPerFeature = as.numeric(rowsPerFeature)), class = "obliqueOptions")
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

# Stops unless the argument ict of isotonicTree() or selectTree() names a
# method of ict().
checkIctMethod <- function(ict) {
  if (!is.character(ict) || length(ict) != 1 || !(ict %in% c("direct", "original"))) {
    stop("ict must be \"direct\" or \"original\".", call. = FALSE)
  }
  invisible(ict)
}
