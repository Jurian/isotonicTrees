#' Grow an isotonic classification or regression tree
#'
#' Grows a tree, selects its size and makes it monotone in the features marked
#' as monotone, in a single call. The tree is grown by [classificationTree()]
#' when the response is a factor and by [regressionTree()] when it is numeric.
#' With the default `prune = "cv"`, every tree of its cost-complexity pruning
#' sequence is made monotone by [ict()], and the size of the tree is selected
#' by cross-validation on the errors of these monotone trees, as
#' [selectTree()] describes.
#' This follows section 4.4 of van de Kamp, Feelders and Barile (2009). With
#' `prune = "none"`, [ict()] is applied to the grown tree itself. ICT relabels
#' the leaves and prunes sibling leaves that end up with the same label. By
#' default it does so with a single relabelling, and `ict = "original"`
#' gives the algorithm as published; [ict()] describes the two. A
#' grown tree that is already monotone is returned unchanged with
#' `prune = "none"`, so sibling leaves with the same label can remain in it.
#' The pruning sequence of the default removes such leaves, since a split
#' between them does not lower the error.
#'
#' The type of the tree follows the response. With the default
#' `type = "auto"`, a factor gives a classification tree and a numeric or
#' integer vector gives a regression tree. A classification tree is grown on
#' the Gini index and judged by the absolute error between class positions, as
#' in the paper. A regression tree is grown on the squared error, predicts the
#' mean of a leaf, and is pruned and selected on the squared error. A response
#' of whole numbers, such as a score from 1 to 5 or a 0/1 outcome, is numeric
#' and gives a regression tree. Convert it with [factor()] or [ordered()] to
#' treat its values as classes. The classification tree predicts one of
#' these values in every leaf and is judged by the absolute error between
#' class positions, which for consecutive whole numbers is the absolute error
#' of the prediction. A hint says so when the response holds at
#' most 10 distinct values that are all whole numbers. Stating `type = "classification"` or
#' `type = "regression"` makes the choice explicit, and the call fails when
#' the response does not fit the stated type.
#'
#' The classes of a factor are ordered by its levels, for a plain factor and
#' for an ordered one alike. [factor()] puts the levels of a character vector
#' in alphabetical order, so that `"high"` comes before `"low"`. The printed
#' tree shows the order that is used on its line `Classes`. State
#' the order with `factor(y, levels = ...)`, or convert the response with
#' [ordered()] to confirm it.
#'
#' Cross-validation splits the rows at random, so the tree depends on the
#' state of the random number generator. Call [set.seed()] first for a
#' reproducible result.
#'
#' A feature is monotone when the response is assumed to increase with it.
#' With the default `monotone = TRUE` every feature that has an order is
#' monotone: numeric, integer and logical features and factors of class
#' `ordered`. A plain factor has no order (its levels are sorted
#' alphabetically by default), so it is left out of the constraint, and a
#' hint names it. A plain factor that is marked monotone explicitly is
#' treated as ordered by its levels, with a warning. Convert such a factor
#' with [ordered()] to state its order and to silence the warning.
#'
#' A split on a plain factor sends a subset of its levels to the left child,
#' and the best subset is searched exactly. With two classes, and in a
#' regression tree, that takes one pass over the levels, sorted by their share
#' of the first class or their mean response. When the minimum leaf size rules
#' out the best split of that pass, the best split that is left may be missed.
#' With more classes every subset of the levels that
#' occur in a node is tried, \eqn{2^{m-1} - 1} for \eqn{m} levels, so the time
#' doubles with every level. A factor with more than 20 levels can make growing
#' the tree slow, and a hint says so before the tree is grown. Converting
#' the factor with [ordered()], when its levels have an order, or grouping its
#' levels into fewer, makes the search fast.
#'
#' The order on the leaves holds every pair of leaves of which one lies below
#' the other in the monotone features, so the number of pairs can grow with
#' the square of the number of leaves. The tree keeps the pairs that do not
#' follow from two other pairs, which are enough to make it monotone, and the
#' isotonic regression works on those. Their number is usually close to the
#' number of leaves. Finding them compares every pair of leaves when the tree
#' is grown, so the time depends on the number of leaves of the grown tree,
#' before any pruning. With `minLeafSize` as the only limit, noisy data can
#' give one leaf for every 9 or 10 rows. In our measurements on simulated data
#' a tree of 11,000 leaves was grown in about a second and a tree of 45,000
#' leaves in about 12 seconds with 600 MB of memory, and both the time and the
#' memory grow with the square of the number of leaves. Making the grown tree
#' monotone took less than 10 seconds in each case. [leafOrder()] and [monotoneViolations()] return all pairs, which
#' numbered 33 million at 11,000 leaves and 500 million at 45,000 leaves, where
#' they took several GB of memory. Printing counts the pairs without storing
#' them. The default `prune = "cv"` grows and prunes a tree in every fold. On
#' data with many rows a larger `minLeafSize` keeps the grown tree and the time
#' small, and leaves of a few observations add little there. A hint says so
#' before the tree is grown.
#'
#' `maxDepth` and `minImprovement` stop the growing early and are switched off
#' by default, since the size of the tree is selected by pruning afterwards.
#' The trees of the cross-validation are grown with the same rules. Of the
#' two, `maxDepth` is the safer one: `minImprovement` judges a split on its
#' own, and so it also stops at a split that gains little itself and makes a
#' good split possible below it, which pruning a fully grown tree would keep.
#'
#' The tree can be specified by a data frame of features and a response, or
#' by a formula and a data frame, as in
#' `isotonicTree(class ~ ., data = credit)`. The formula takes the response
#' on its left side and plain column names on its right side, with `.` for
#' all other columns and `-` to leave a column out. The response may be
#' computed from columns, as in `log(y) ~ .`, where `.` leaves `y` out of the
#' features. The tree then predicts on the scale of `log(y)`, and the
#' predictions are not turned back. Transformed features such as `log(x)` and
#' interactions are not supported, so that [predict()] can work on the
#' original columns of new data. The splits of a tree depend on the order of a
#' feature, so an increasing transformation of it would change little.
#'
#' @section Quantiles:
#' With `quantiles`, a regression tree predicts a quantile of the response in
#' the place of its mean: the value below which the stated share of the
#' responses of a leaf lies. The median, `quantiles = 0.5`, is hardly moved by
#' a few extreme responses, and a high or a low level describes how large or
#' how small the response can get. The level states what is asked of the tree
#' and is not tuned.
#'
#' The tree is grown on the squared error, as every regression tree. The
#' value of a leaf is the quantile of its responses, the smallest response
#' with at least the stated share of the responses at or below it. The error
#' of a prediction \eqn{q} for a response \eqn{y} is the pinball loss,
#' \eqn{\tau (y - q)} for \eqn{y \ge q} and \eqn{(1 - \tau)(q - y)} for
#' \eqn{y < q} at the level \eqn{\tau}, which is half the absolute error at
#' the level 0.5. Pruning and the cross-validation use this loss, and the tree
#' is made monotone with the quantiles that respect the order on the leaves
#' and have the lowest pinball loss on the training data. These are the
#' quantiles of the isotonic distributional regression of Henzi, Ziegel and
#' Gneiting (2021) on the leaves. When several sets of values share the lowest
#' loss, every leaf gets its lowest value among them.
#'
#' With several levels one tree holds all of them: every leaf has a value per
#' level, in the columns `q10`, `q50`, `q90` and so on of the node table, and
#' [predict()] with `type = "quantile"` returns them. The levels are made
#' monotone one by one, and the values of two levels never cross. A pair of
#' leaves violates the order when it does so at one of the levels, [ict()]
#' merges two sibling leaves when they agree at every level, and the size of
#' the tree is selected on the pinball loss averaged over the levels. The
#' fitted value of the tree, which the plot shows and [predict()] returns by
#' default, is the level 0.5 when it is among the levels and otherwise the
#' level closest to it.
#'
#' The splits of such a tree are chosen on the squared error unless
#' `criterion = "pinball"` of [quantileOptions()] asks for the pinball loss. The squared error finds
#' the features that move the mean of the response, and the quantiles usually
#' move along. It does not see a feature that changes the spread of the
#' response and leaves its mean alone: the leaves then mix observations with a
#' small and a large spread, and their intervals are too wide for the first
#' and too narrow for the second, which the calibration cannot repair. The pinball
#' loss finds such a feature. In our comparisons on twelve data sets the trees
#' grown on the pinball loss had a loss on new rows that was 1 to 4 percent
#' lower on five, about the same on six and clearly higher on one small data
#' set, so it is worth comparing the two on your own data. For an unordered factor its search tries the
#' splits along the levels sorted by their quantile, which may miss the best
#' subset. Candidate splits often have exactly the same pinball loss. Of
#' splits whose losses differ by less than one part in a thousand million the
#' first is taken: the lowest split value of the first feature.
#'
#' A quantile far from one half needs leaves of some size. A leaf of seven
#' observations has its smallest response as the quantile at level 0.1 and its
#' largest at level 0.9, and a new response falls below the smallest of seven
#' with a chance of one in eight. Small leaves therefore give intervals that
#' hold fewer new responses than the levels say. `isotonicTree()` gives a hint
#' when `minLeafSize` allows such leaves in a tree whose quantiles are not
#' calibrated, and after cross-validation the tree
#' reports in `control$prune$coverage`, and in its print, how often the
#' left-out responses lay at or below every quantile. The quantiles are
#' therefore calibrated by default: every level is moved by what those
#' left-out responses show, in proportion to the spread of the responses in
#' the leaf. `calibrate = "none"` in [quantileOptions()] keeps
#' the quantiles of the training data, which are also in the columns `fit_q*`
#' of a calibrated tree.
#'
#' The calibration makes the quantiles hold over all rows together. The print
#' of a calibrated tree, and `control$prune$coverageByThird`, show how the
#' left-out responses lay for the third of the rows with the low, the middle
#' and the high predictions. An interval that holds clearly more of the
#' responses in one third than in another points to a spread of the response
#' that changes over the data in a way that the leaves do not follow. Two
#' things can help then. The
#' pinball criterion of [quantileOptions()] lets the splits separate
#' observations with a small spread from those with a large one. A tree for a
#' transformed response such as `log(y)`, described below, suits a spread
#' that grows with the level.
#'
#' A quantile carries over under an increasing transformation of the
#' response: the quantile of `log(y)` in a leaf is the logarithm of the
#' quantile of `y`, so the quantiles of a tree for `log(y)` become quantiles
#' of `y` by `exp()`. The mean has no such property. The tree for `log(y)` is
#' another tree, since the splits and the selection of the size measure the
#' error on the transformed scale, and `calibrate = "shift"` then moves every
#' level by one factor on the scale of `y`. For a response whose spread grows
#' with its level this gave intervals that held large and small responses
#' more evenly on the `cpus` data of the examples, at a pinball loss on the
#' scale of `y` that was no lower.
#'
#' Such a tree keeps the responses of the training data, since a quantile
#' cannot be updated from sums, so the object grows with the number of rows.
#'
#' @section Oblique splits:
#' An ordinary split compares one feature with a value. With `oblique = TRUE`
#' a node may also be split on a weighted sum of features, such as
#' `Girth + 0.05 * Height < 17`. A single oblique split can follow a slanted
#' boundary that takes many ordinary splits. Classification trees, trees for
#' the mean and trees for quantiles can all have oblique splits, with every
#' choice of `quantiles`, `prune` and `ict`.
#'
#' The monotone numeric and integer features take part in the sum. All other
#' features, and also logical and ordered ones, get ordinary splits only. The
#' weights are the slopes of a least squares fit of the response on these
#' features over the rows of the node, held at zero or more, and divided by
#' the largest of them. For a classification tree the response in this fit is
#' the number of the class. Logistic regression is tried as a second way to
#' get the weights there, and the better of the two splits is used. With more
#' than two classes it is the proportional odds model, in which all classes
#' share the weights. It is less sensitive to outlying values of the features.
#' The argument `method` of [obliqueOptions()] chooses one of the two.
#'
#' The best split value of the sum is searched with the split criterion of the
#' tree, and the oblique split is made only when it is better than every
#' ordinary split. A node needs 5 rows for each feature that can take part,
#' or the number that [obliqueOptions()] states. The least squares weights
#' follow the monotone oblique trees of Al Sadawi and Feelders (2024), and
#' logistic regression is an addition of this package.
#'
#' The weights are never negative, so the sum cannot decrease when a monotone
#' feature increases, and the tree can be made monotone like any other. The
#' order on the leaves of such a tree is derived with quick checks, and it can
#' hold pairs of leaves that are not strictly comparable. The tree is monotone
#' all the same, and at most somewhat more constrained than needed.
#'
#' In our comparisons on ten data sets the error on new rows was about 12
#' percent lower on average with oblique splits for classes and means, and the
#' pinball loss about 8 percent lower for quantiles. There was no gain on the
#' two data sets with only two monotone numeric features. A split on a sum of
#' many features is harder to read than an ordinary one, so it is worth
#' comparing the two on your own data.
#'
#' @references
#' Al Sadawi, M. and Feelders, A. (2024). Monotone oblique decision trees.
#' *BNAIC 2024*, Utrecht.
#' \url{https://bnaic2024.sites.uu.nl/wp-content/uploads/sites/986/2024/10/Monotone-Oblique-Decision-Trees.pdf}
#'
#' Henzi, A., Ziegel, J. F. and Gneiting, T. (2021). Isotonic distributional
#' regression. *Journal of the Royal Statistical Society: Series B*, 83(5),
#' 963-993. \doi{10.1111/rssb.12450}
#'
#' @section Hints:
#' Some input is valid and probably not what was meant: a numeric response
#' that looks like class labels, a single response that lies so far from the
#' others that it decides the tree, plain factors among the features, a factor with many
#' levels that makes growing slow, so many rows that the grown tree becomes
#' very large, or fewer rows than parts for the cross-validation. `isotonicTree()` then gives a hint that says what it
#' does and how to state the choice. All hints of a call come as one message,
#' before the tree is grown. `options(isotonicTrees.hints = FALSE)` switches
#' hints off. A hint is a message of class `isotonicTreesHint`, so
#' `suppressMessages(expr, classes = "isotonicTreesHint")` silences the hints
#' of one call and lets other messages through.
#'
#' `options(isotonicTrees.verbose = TRUE)` prints the splits and the leaves
#' while a tree is grown, which helps to follow what the grower does.
#'
#' @param x A data frame with one column per feature, or a formula as
#'   described above. Missing values are not supported.
#' @param y The response, one element per row of `x`: a factor with the class
#'   labels, whose levels give the order of the classes, or a numeric or
#'   integer vector.
#' @param data A data frame that holds the columns of the formula. New data
#'   for [predict()] needs the features only.
#' @param monotone The monotone features: `TRUE` for every feature that has an
#'   order, a logical vector with one element per feature, or the names of the
#'   monotone features. A logical vector with names is matched to the features
#'   by name, and without names by position.
#' @param minLeafSize The minimum number of observations in a leaf.
#' @param maxDepth The largest depth of a node, with the root at depth 0. A
#'   node at this depth is not split, so `maxDepth = 3` gives at most 8
#'   leaves. The default `NULL` sets no limit, as does `Inf`.
#' @param minImprovement The smallest improvement of a split, as a share of
#'   the impurity or squared error of the root: a split is made only when it
#'   lowers the impurity or squared error of the tree, summed over its
#'   observations, by at least this share of that of the root. The default 0
#'   makes every split that lowers the impurity or squared error of its node.
#' @param type The type of the tree: `"auto"` to follow the response,
#'   `"classification"` or `"regression"`.
#' @param quantiles For a numeric response: `NULL` for a tree that predicts
#'   the mean, or one or more quantile levels, multiples of 0.01 from 0.01 to
#'   0.99, for a tree that predicts those quantiles of the response.
#'   `quantiles = 0.5` gives a tree of medians, which has the lowest absolute
#'   error, and `quantiles = c(0.1, 0.5, 0.9)` adds an interval per leaf.
#'   [quantileOptions()] takes the levels together with the split criterion
#'   and the calibration. See the section on quantiles.
#' @param prune `"cv"` to select the size of the tree by cross-validation, or
#'   `"none"` to keep the grown tree. [pruneOptions()] takes the number of
#'   parts and the selection rule of the cross-validation as well. When the
#'   data has fewer rows than parts, one part per row is used and a hint says
#'   so.
#' @param ict How the tree is made monotone: `"direct"` or `"original"`, the
#'   `method` of [ict()].
#' @param oblique Whether a node may also be split on a weighted sum of the
#'   monotone numeric features: `FALSE`, `TRUE`, or the result of
#'   [obliqueOptions()]. It works for every type of tree. See the section on
#'   oblique splits.
#' @param ... Not used.
#' @inheritParams relabel
#' @return An object of class `isotonicTree`, as described for
#'   [classificationTree()], [regressionTree()] and [ict()]. With `prune = "cv"`, the element
#'   `control$prune` holds the cross-validation results described for
#'   [selectTree()].
#' @seealso [predict.isotonicTree()], [plot.isotonicTree()], [selectTree()]
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' data <- data.frame(trees[c("Girth", "Height")], volume = volume)
#' set.seed(1)
#' tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)
#' tree
#' predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
#'
#' # The grown tree made monotone, without selecting its size
#' isotonicTree(data[c("Girth", "Height")], data$volume, minLeafSize = 3, prune = "none")
#'
#' # A numeric response gives a regression tree
#' set.seed(1)
#' isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3)
#'
#' # The same with splits on a weighted sum of the girth and the height
#' set.seed(1)
#' obliqueTree <- isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3, oblique = TRUE)
#' obliqueTree
#' plot(obliqueTree, type = "partition", X = trees, y = trees$Volume)
#'
#' # Quantiles of a skewed response: the performance of a computer increases
#' # with its memory, its cache and its channels. The tree is fitted to the
#' # logarithm of the performance, and exp() turns its quantiles into
#' # quantiles of the performance, with intervals that widen with the level.
#' if (requireNamespace("MASS", quietly = TRUE)) {
#'   cpus <- MASS::cpus[c("mmin", "mmax", "cach", "chmin", "chmax", "perf")]
#'   set.seed(1)
#'   logTree <- isotonicTree(log(perf) ~ ., data = cpus, minLeafSize = 20,
#'                           quantiles = c(0.1, 0.5, 0.9))
#'   plot(logTree)
#'   machines <- c(1, 10, 100)
#'   fitted <- predict(logTree, cpus[machines, ], type = "quantile")
#'   cbind(perf = cpus$perf[machines], round(exp(fitted)))
#' }
#' @export
isotonicTree <- function(x, ...) {
  UseMethod("isotonicTree")
}

#' @rdname isotonicTree
#' @export
isotonicTree.default <- function(x, y, monotone = TRUE, minLeafSize = 7, maxDepth = NULL, minImprovement = 0,
                                 type = c("auto", "classification", "regression"), quantiles = NULL,
                                 prune = "cv", ict = "direct", oblique = FALSE, ...) {
  chkDots(...)
  if (!is.data.frame(x)) {
    stop("x must be a data frame or a formula.", call. = FALSE)
  }
  stated <- match.arg(type)
  type <- responseType(y, stated)
  quantiles <- asQuantileOptions(quantiles)
  prune <- asPruneOptions(prune)
  checkIctMethod(ict)
  levels <- quantiles$levels
  monotoneCols <- monotoneColumns(x, monotone)
  rows <- nrow(x)
  if (!is.null(quantiles)) {
    if (type != "regression") {
      stop("quantiles needs a numeric response: a classification tree already predicts the median class.",
           call. = FALSE)
    }
  }

  # The hints of this call are given together, before the tree is grown
  giveHints(c(
    if (type == "regression" && stated == "auto") classLikeHint(y),
    if (type == "regression" && is.null(quantiles)) dominantRowHint(y),
    plainFactorHint(x, monotone),
    noObliqueHint(x, monotoneCols, oblique),
    if (type == "classification") slowFactorHint(x, y, monotoneCols),
    largeTreeHint(rows, minLeafSize, maxDepth, minImprovement),
    if (!is.null(quantiles) && !(quantiles$calibrate != "none" && prune$method == "cv" && rows >= 2)) extremeQuantileHint(levels, minLeafSize),
    if (prune$method == "cv") foldsHint(rows, prune$folds)
  ))

  # The splits and leaves are printed while growing with
  # options(isotonicTrees.verbose = TRUE)
  verbose <- isTRUE(getOption("isotonicTrees.verbose", FALSE))
  if (type == "regression") {
    criterion <- if (is.null(quantiles)) "squaredError" else quantiles$criterion
    grown <- regressionTree(x, y, monotoneCols, minLeafSize, verbose, maxDepth, minImprovement, levels, criterion,
                            oblique)
  } else {
    grown <- classificationTree(x, y, monotoneCols, minLeafSize, verbose, maxDepth, minImprovement, oblique)
  }

  # Cross-validation needs at least two rows and at most one part per row
  if (prune$method == "none" || rows < 2) {
    return(ictWith(grown, ict))
  }
  if (prune$folds > rows) prune$folds <- rows
  selectTree(pruneSequence(grown), x, y, prune = prune, ict = ict, calibrate = if (is.null(quantiles)) "none" else quantiles$calibrate)
}

#' @rdname isotonicTree
#' @importFrom stats terms
#' @export
isotonicTree.formula <- function(x, data, monotone = TRUE, minLeafSize = 7, maxDepth = NULL, minImprovement = 0,
                                 type = c("auto", "classification", "regression"), quantiles = NULL,
                                 prune = "cv", ict = "direct", oblique = FALSE, ...) {
  chkDots(...)
  if (missing(data) || !is.data.frame(data)) {
    stop("data must be a data frame that holds the columns of the formula.", call. = FALSE)
  }
  frame <- formulaColumns(x, data)
  isotonicTree.default(frame$X, frame$y, monotone = monotone, minLeafSize = minLeafSize, maxDepth = maxDepth,
                       minImprovement = minImprovement, type = type, quantiles = quantiles, prune = prune, ict = ict,
                       oblique = oblique)
}

# The type of tree for a response. A factor gives a classification tree and a
# numeric or integer vector without a class gives a regression tree. A stated
# type must fit the response.
responseType <- function(y, type) {
  found <- if (is.factor(y)) {
    "classification"
  } else if (is.numeric(y) && !is.object(y)) {
    "regression"
  } else {
    stop("y must be a factor for a classification tree, or a numeric or integer vector for a regression tree.",
         call. = FALSE)
  }
  if (type == "classification" && found == "regression") {
    stop("A classification tree needs a factor as y. Convert a numeric y with factor() or ordered().", call. = FALSE)
  }
  if (type == "regression" && found == "classification") {
    stop("A regression tree needs a numeric or integer vector as y.", call. = FALSE)
  }
  found
}

# Splits data into the features and the response of a formula. The features
# must be plain column names, so that those of a new data set are found by
# their names. The response may be an expression, which predict() never needs.
formulaColumns <- function(formula, data) {
  if (length(formula) != 3) {
    stop("The formula needs the response on its left side, as in class ~ .", call. = FALSE)
  }
  y <- formulaResponse(formula, data)

  # A column name that is not a syntactic name comes back between backticks
  labels <- attr(terms(formula, data = data), "term.labels")
  features <- labels
  quoted <- grepl("^`.*`$", labels)
  features[quoted] <- substring(labels[quoted], 2, nchar(labels[quoted]) - 1)
  unknown <- labels[!(features %in% names(data))]
  if (length(unknown) > 0) {
    stop("The right side of the formula may hold only column names of data, '.' and '-'. ",
         "Not supported: ", paste(unknown, collapse = ", "),
         ". Compute a transformed feature as a column of data.", call. = FALSE)
  }
  if (length(features) == 0) {
    stop("The formula names no features.", call. = FALSE)
  }

  list(X = data[features], y = y)
}

# The response of a formula: a column of data, or the value of an expression
# such as log(y) with the columns of data. Other names in the expression are
# looked up where the formula was written, as lm() does.
formulaResponse <- function(formula, data) {
  response <- formula[[2]]
  if (!any(all.vars(response) %in% names(data))) {
    stop("The left side of the formula must be a column of data or be computed from one, as in log(y) ~ .", call. = FALSE)
  }
  if (is.name(response)) {
    return(data[[as.character(response)]])
  }

  written <- paste(deparse(response), collapse = " ")
  y <- tryCatch(eval(response, data, environment(formula)), error = function(e) {
    stop("The left side of the formula, ", written, ", cannot be computed: ", conditionMessage(e), call. = FALSE)
  })
  # I() only marks the expression
  if (inherits(y, "AsIs")) class(y) <- setdiff(class(y), "AsIs")
  if (!is.null(dim(y)) || length(y) != nrow(data)) {
    stop("The left side of the formula, ", written, ", must give one value per row of data.", call. = FALSE)
  }
  if (is.numeric(y) && !all(is.finite(y))) {
    # na.omit() on the data helps only when no value is infinite
    advice <- if (any(is.infinite(y))) "Remove or correct those rows first." else "Remove those rows first, for example with na.omit() on data."
    stop("The left side of the formula, ", written, ", gives missing or infinite values in ", sum(!is.finite(y)), " of ", length(y),
         " rows. ", advice, call. = FALSE)
  }
  y
}

#' Make a tree monotone with the ICT algorithm
#'
#' Makes a grown tree monotone by the ICT algorithm of van de Kamp, Feelders
#' and Barile (2009), in one of two versions.
#'
#' With the default `method = "direct"` the leaves are relabelled once, as by
#' [relabel()], and every internal node whose two children are leaves with the
#' same label is pruned: the children are removed and the node becomes a leaf
#' with the label that they share. The pruned tree predicts exactly what the
#' relabelled tree predicts, so it is monotone, and it has the lowest absolute
#' error on the training data of all monotone relabellings of the tree.
#'
#' With `method = "original"` the algorithm runs as published (Algorithm 1 of
#' the paper). While the tree violates monotonicity, its leaves are
#' relabelled, and a pruned node becomes a leaf with the smallest median of
#' its own class distribution. Pruning can then create a new violation, so the
#' steps repeat until the tree is monotone. This takes one relabelling per
#' round, where the direct method takes one in total.
#'
#' A tree that is monotone when it is passed is returned unchanged, also when
#' it has sibling leaves with the same label. This follows the paper.
#'
#' The pruned tree keeps the node numbers of the grown tree, so the numbers
#' have gaps where nodes were removed.
#'
#' The two methods differ in the label that a pruned node gets, and they give
#' the same tree in most cases. They differ when the original algorithm gives
#' a pruned node a label that equals the label of its sibling, while the
#' relabelling gave the leaves of the two nodes different labels. The original
#' algorithm then merges the two nodes as well. Its tree is smaller in that
#' case, and its absolute error on the training data is the same or higher,
#' since the result of the direct method has the lowest error of all monotone
#' relabellings. In a comparison on simulated data with one to five
#' observations per leaf the two methods differed on about one in fifty trees
#' that violated monotonicity, and after selecting the size of the tree on
#' separate data their errors on test data were equal. The direct method is
#' the default: it is faster, and its error on the training data is never
#' higher.
#'
#' For a regression tree the fitted values of the leaves take the place of the
#' labels. Relabelling pools leaves that violate the order, and pooled leaves
#' get exactly the same value. Every internal node whose two children are
#' leaves with the same value is pruned and becomes a leaf with that value.
#' Sibling leaves that were not pooled keep
#' different values and are not pruned, so ICT removes the splits between
#' leaves that the relabelling gave the same value and keeps the others. A
#' regression tree is always handled by the direct method: for the squared
#' error the relabelling is unique, and the original algorithm ends with the
#' same tree, except when the mean of a pruned node happens to equal the value
#' of its sibling. The result predicts what the relabelled tree predicts and
#' has the lowest squared error on the training data of all monotone
#' relabellings of the tree. Two values count as
#' the same when they differ by at most one millionth of the range of the leaf
#' means.
#'
#' @inheritParams relabel
#' @param method How a pruned node of a classification tree is labelled:
#'   `"direct"` for a single relabelling, where the node keeps the label of its
#'   children, or `"original"` for the algorithm as published, where the node gets
#'   the label of its own observations and the steps repeat. A regression
#'   tree is always handled by the direct method.
#' @return The tree after ICT. The column `label` of `nodes` holds the new
#'   labels, the column `grownLabel` the labels from growing. For a regression
#'   tree the columns are `value` and `grownValue`. A node that
#'   became a leaf has no split any more. `leafOrder` holds the pairs that the
#'   tree keeps of the order on the remaining leaves (see [leafOrder()]). The element `control` records `relabelled = TRUE`
#'   and `ict`, a list with the number of relabelling `rounds`, the
#'   number of pruned nodes, `merged`, and the `method`.
#' @examples
#' # Noisy labels that increase with a and b on average
#' set.seed(1)
#' X <- data.frame(a = runif(200), b = runif(200))
#' y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))
#' grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
#' monotoneViolations(grown)
#'
#' pruned <- ict(grown)
#' pruned
#' monotoneViolations(pruned)
#' @export
ict <- function(tree, method = c("direct", "original")) {
  checkTree(tree)
  stated <- !missing(method)
  method <- match.arg(method)

  if (treeType(tree) == "regression") {
    if (stated && method == "original") {
      giveHints(paste0("A regression tree is always made monotone by the direct method, so method = \"original\" is not ",
                       "used. The method can be chosen for a classification tree."))
    }
    nodes <- withGrownLabel(tree$nodes, "value", "grownValue")
    result <- ictRoundsRegression(tree)
    nodes$value <- result$value
    # A tree for quantiles has a column per level, kept like the value
    for (column in quantileColumns(tree)) {
      nodes <- withGrownLabel(nodes, column, paste0("grown_", column))
      nodes[[column]] <- result$quantiles[[column]]
    }
  } else {
    nodes <- withGrownLabel(tree$nodes)
    result <- ictRoundsClassification(tree, method == "direct")
    nodes$label <- factor(tree$classes[result$label], levels = tree$classes)
  }

  nodes <- makeLeaves(nodes, result$leaf & !nodes$leaf)
  nodes <- keepNodes(nodes, result$kept)

  tree$nodes <- nodes
  tree$leafOrder <- data.frame(lower = result$lower, upper = result$upper)
  tree$control$relabelled <- TRUE
  tree$control$ict <- list(rounds = result$rounds, merged = result$merged,
                           method = if (treeType(tree) == "regression") "direct" else method)
  tree
}

# Runs ict() with the method that a caller chose for classification trees. A
# regression tree has a single method, so the choice is left out for it.
ictWith <- function(tree, ictMethod) {
  if (treeType(tree) == "regression") {
    return(ict(tree))
  }
  ict(tree, method = ictMethod)
}

# Turns the rows of a node table marked by becomesLeaf into leaves: they lose
# their children and their split.
makeLeaves <- function(nodes, becomesLeaf) {
  nodes$leaf[becomesLeaf] <- TRUE
  for (column in intersect(c("left", "right", "splitVar", "splitValue", "splitLevels"), names(nodes))) {
    nodes[[column]][becomesLeaf] <- NA
  }
  if (!is.null(nodes$splitWeights)) {
    nodes$splitWeights[becomesLeaf] <- list(NULL)
  }
  if (!is.null(nodes$splitCodes)) {
    nodes$splitCodes[becomesLeaf] <- list(NULL)
  }
  nodes
}

# Keeps the marked rows of a node table. The column splitWeights goes when no
# oblique split is left, since its presence says that the tree has one.
keepNodes <- function(nodes, kept) {
  nodes <- nodes[kept, ]
  row.names(nodes) <- NULL
  if (all(vapply(nodes$splitWeights, is.null, logical(1)))) {
    nodes$splitWeights <- NULL
  }
  nodes
}

# Adds the column grownLabel after label, holding the labels from growing.
# A table that has the column already is returned as it is. For a regression
# tree the columns are value and grownValue.
withGrownLabel <- function(nodes, column = "label", grown = "grownLabel") {
  if (!is.null(nodes[[grown]])) {
    return(nodes)
  }
  nodes[[grown]] <- nodes[[column]]
  at <- match(column, names(nodes))
  others <- setdiff(names(nodes), c(names(nodes)[seq_len(at)], grown))
  nodes[c(names(nodes)[seq_len(at)], grown, others)]
}

# Turns the argument monotone of isotonicTree() into one logical value per
# column of X, and warns when a plain factor is marked monotone. The hint for
# plain factors that the default leaves out is written by plainFactorHint().
monotoneColumns <- function(X, monotone) {
  features <- names(X)
  plain <- vapply(X, function(x) is.factor(x) && !is.ordered(x), logical(1))

  if (is.character(monotone)) {
    unknown <- setdiff(monotone, features)
    if (length(unknown) > 0) {
      stop("monotone names columns that X does not have: ", paste(unknown, collapse = ", "), ".", call. = FALSE)
    }
    columns <- features %in% monotone
  } else if (is.logical(monotone) && !anyNA(monotone) && length(monotone) %in% c(1, length(features))) {
    # The default leaves plain factors out, since their levels carry no order
    if (identical(monotone, TRUE)) {
      return(!plain)
    }
    # A named vector is matched to the columns by name
    if (!is.null(names(monotone))) {
      if (length(monotone) != length(features) || anyDuplicated(names(monotone)) > 0 ||
          !setequal(names(monotone), features)) {
        stop("A named monotone must name every column of X exactly once. Pass the names of the monotone ",
             "features to constrain only some of them.", call. = FALSE)
      }
      monotone <- monotone[features]
    }
    columns <- rep_len(unname(monotone), length(features))
  } else {
    stop("monotone must be TRUE, a logical vector with one element per column of X, or feature names.",
         call. = FALSE)
  }

  for (feature in features[plain & columns]) {
    warning("The plain factor '", feature, "' is treated as ordered by its levels: ",
            paste(levels(X[[feature]]), collapse = " < "),
            ". Convert it with ordered() to state the order and to silence this warning.", call. = FALSE)
  }
  columns
}

#' Make a tree monotone by relabelling its leaves
#'
#' Changes the labels of the leaves so that no pair of leaves violates
#' monotonicity, while keeping the absolute error on the training data as low
#' as possible. This is the relabelling step of the ICT algorithm (section 4.2
#' of van de Kamp, Feelders and Barile, 2009).
#'
#' For every class threshold, the share of each leaf with a class at or below
#' the threshold is adjusted by an antitonic regression over the order on the
#' leaves (see [leafOrder()]), with the leaf sizes as weights. Every leaf is
#' then allocated to the smallest median of its adjusted class distribution,
#' the smallest class whose adjusted share reaches one half (equation 7 of the
#' paper). The comparison is made in whole numbers, so it is exact. A
#' tree that is already monotone keeps its labels.
#'
#' The tree is not pruned. Two sibling leaves can therefore end up with the
#' same label. [ict()] relabels and prunes such leaves.
#'
#' For a regression tree the fitted values of the leaves take the place of the
#' labels. They are replaced by their isotonic regression over the order on
#' the leaves, with the leaf sizes as weights. Among all sets of leaf values
#' that respect the order, the result has the lowest squared error on the
#' training data. Leaves that the regression pools get exactly the same value.
#'
#' Both regressions are computed exactly, by the method of
#' [isotonicRegression()]. They leave out the pairs of the order that follow
#' from two other pairs, which does not change the solution. For a regression
#' tree for quantiles every level is fitted in the same way, with the lowest
#' pinball loss in the place of the lowest squared error.
#'
#' @param tree A tree returned by [classificationTree()] or [regressionTree()].
#' @return The tree with the new labels of the leaves in the column `label` of
#'   `nodes`. The column `grownLabel` holds the labels from growing. Internal
#'   nodes keep their labels. The element `control` records
#'   `relabelled = TRUE`.
#'
#'   For a regression tree the columns are `value` and `grownValue`. The
#'   column `sse` keeps the squared error of every node around its own mean,
#'   so the squared error of a relabelled leaf is
#'   `sse + n * (value - grownValue)^2`.
#' @examples
#' set.seed(1)
#' X <- data.frame(a = runif(200), b = runif(200))
#' y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))
#' grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
#' relabelled <- relabel(grown)
#' # The leaves whose label changed
#' leaves <- relabelled$nodes[relabelled$nodes$leaf, c("node", "grownLabel", "label")]
#' leaves[leaves$grownLabel != leaves$label, ]
#' @export
relabel <- function(tree) {
  checkTree(tree)
  regression <- treeType(tree) == "regression"
  # The labels from growing are kept once, also when a tree is relabelled again
  nodes <- if (regression) withGrownLabel(tree$nodes, "value", "grownValue") else withGrownLabel(tree$nodes)

  for (column in quantileColumns(tree)) {
    nodes <- withGrownLabel(nodes, column, paste0("grown_", column))
  }

  if (!isMonotone(tree)) {
    if (!is.null(tree$quantiles)) {
      fitted <- relabelQuantiles(tree)
      for (column in names(fitted)) {
        nodes[[column]] <- fitted[[column]]
      }
      nodes$value <- fitted[[mainQuantileColumn(tree)]]
    } else if (regression) {
      nodes$value <- relabelValues(tree)
    } else {
      codes <- relabelLabels(tree)
      nodes$label <- factor(tree$classes[codes], levels = tree$classes)
    }
  }

  tree$nodes <- nodes
  tree$control$relabelled <- TRUE
  tree
}
