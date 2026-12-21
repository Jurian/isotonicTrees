#' Compute the pruning sequence of a tree
#'
#' Computes the cost-complexity pruning sequence of a grown tree (Breiman et
#' al., 1984), with the absolute error as risk, as in section 4.4 of van de
#' Kamp, Feelders and Barile (2009). Every node is labelled with the smallest
#' median of its class distribution, and its risk is the absolute error of its
#' observations under that label, divided by the number of observations in
#' the tree. For a complexity \eqn{\alpha \ge 0}, the tree of the sequence is
#' the smallest subtree that minimises its risk plus \eqn{\alpha} times its
#' number of leaves. As \eqn{\alpha} increases, more branches are pruned, and
#' the sequence ends with the root alone.
#'
#' Each step of the sequence prunes the branches with the smallest increase in
#' risk per leaf removed, \eqn{(R(t) - R(T_t)) / (|\tilde{T}_t| - 1)}, which
#' becomes the complexity of the step. Branches with the same increase are
#' pruned in the same step. The first step has complexity 0 and prunes only
#' the branches that do not lower the risk.
#'
#' [pruneTree()] returns the tree of the sequence for a complexity, and
#' [ict()] makes that tree monotone, as the paper does for every tree of the
#' sequence.
#'
#' For a regression tree the risk is the squared error: the risk of a node is
#' the sum of squared deviations of its observations from their mean, divided
#' by the number of observations in the tree, and `error` is the mean squared
#' error on the training data. Squared errors carry rounding, so two branches
#' are pruned in the same step when their increases differ by at most
#' \eqn{10^{-10}} times the squared error of the root.
#'
#' @param tree A tree returned by [classificationTree()] or
#'   [regressionTree()], before it is relabelled.
#' @return An object of class `isotonicTreeSequence`, a list with the grown
#'   `tree`, `pruneAlpha`, the complexity at which every node of the grown tree
#'   becomes a leaf (`NA` for its leaves), named by node number, and `steps`, a
#'   data frame with one row per tree of the sequence: its complexity `alpha`,
#'   its number of `leaves` and its `error`, the mean absolute error on the
#'   training data.
#' @seealso [pruneTree()], [ict()]
#' @importFrom stats setNames
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' X <- trees[c("Girth", "Height")]
#' grown <- classificationTree(X, volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
#' sequence <- pruneSequence(grown)
#' sequence
#' @export
pruneSequence <- function(tree) {
  checkTree(tree)
  if (isTRUE(tree$control$relabelled)) {
    stop("pruneSequence() needs a grown tree, before relabel() or ict().", call. = FALSE)
  }
  result <- if (treeType(tree) == "regression") pruningSequenceRegression(tree) else pruningSequence(tree)
  structure(list(
    tree = tree,
    pruneAlpha = setNames(result$pruneAlpha, tree$nodes$node),
    steps = data.frame(alpha = result$alpha, leaves = result$leaves, error = result$error)
  ), class = "isotonicTreeSequence")
}

#' Cut a tree back to a tree of its pruning sequence
#'
#' Returns the tree of a pruning sequence for complexity `alpha`: the tree of
#' the last step whose complexity is at most `alpha`. The nodes that are left
#' keep their node numbers, labels and class counts, and a node that became a
#' leaf loses its split. The order on the leaves is that of the grown tree,
#' with every removed leaf replaced by the leaf it was merged into.
#'
#' @param sequence A pruning sequence returned by [pruneSequence()].
#' @param alpha The complexity, a number of at least 0. The values in
#'   `sequence$steps$alpha` select the trees of the sequence.
#' @return A tree like those of [classificationTree()], with the complexity of
#'   its step in `control$alpha`.
#' @seealso [pruneSequence()]
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' X <- trees[c("Girth", "Height")]
#' grown <- classificationTree(X, volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
#' sequence <- pruneSequence(grown)
#' # The tree of the second step of the sequence
#' pruneTree(sequence, sequence$steps$alpha[2])
#' @export
pruneTree <- function(sequence, alpha) {
  if (!inherits(sequence, "isotonicTreeSequence")) {
    stop("sequence must be a pruning sequence returned by pruneSequence().", call. = FALSE)
  }
  if (!is.numeric(alpha) || length(alpha) != 1 || is.na(alpha) || alpha < 0) {
    stop("alpha must be a single number of at least 0.", call. = FALSE)
  }

  # The complexities of the steps are compared with a small margin, so that a
  # value from the table selects its own step after rounding
  steps <- sequence$steps
  # The margin is relative to alpha, since the complexities of a regression
  # tree are in squared units of the response and can be very small
  step <- max(which(steps$alpha <= alpha * (1 + 1e-12)))
  chosen <- steps$alpha[step]

  tree <- sequence$tree
  nodes <- tree$nodes
  parentRow <- match(nodes$parent, nodes$node)

  # Rows come after their parent, so one pass from the top decides for every
  # node whether it is still part of the tree and which leaf it falls in
  internal <- !nodes$leaf & !(sequence$pruneAlpha <= chosen)
  internal[is.na(internal)] <- FALSE
  rows <- prunedRows(parentRow, internal)
  kept <- rows$kept
  leafRow <- rows$leafRow

  # The order on the remaining leaves: every leaf is replaced by its leaf in
  # the pruned tree, since the region of that leaf covers it
  lowerRow <- leafRow[match(tree$leafOrder$lower, nodes$node)]
  upperRow <- leafRow[match(tree$leafOrder$upper, nodes$node)]
  # Every pair is kept once. A pair is identified by one number, which is much
  # faster to compare than the rows of a data frame.
  distinct <- lowerRow != upperRow
  lowerRow <- lowerRow[distinct]
  upperRow <- upperRow[distinct]
  once <- !duplicated((lowerRow - 1) * as.numeric(nrow(nodes)) + upperRow)
  order <- data.frame(lower = nodes$node[lowerRow[once]], upper = nodes$node[upperRow[once]])

  nodes <- makeLeaves(nodes, kept & !internal & !nodes$leaf)
  nodes <- nodes[kept, ]
  row.names(nodes) <- NULL

  tree$nodes <- nodes
  tree$leafOrder <- order
  tree$control$alpha <- chosen
  tree
}

#' Print a pruning sequence
#'
#' Prints the number of leaves of the grown tree and the table of the steps of
#' the sequence.
#'
#' @param x A pruning sequence returned by [pruneSequence()].
#' @param ... Further arguments for [print.data.frame()].
#' @return The sequence, invisibly.
#' @export
print.isotonicTreeSequence <- function(x, ...) {
  cat("Pruning sequence of a tree with ", sum(x$tree$nodes$leaf), " leaves: ", nrow(x$steps), " trees\n\n",
      sep = "")
  print(x$steps, row.names = FALSE, ...)
  invisible(x)
}
#' Select a tree from a pruning sequence by cross-validation
#'
#' Selects the complexity of a tree by V-fold cross-validation, as Breiman et
#' al. (1984) describe it, and returns the selected tree of the sequence after
#' [ict()]. Following section 4.4 of van de Kamp, Feelders and Barile (2009),
#' the error of a complexity is that of the monotone tree that ICT makes from
#' the pruned tree.
#'
#' The rows of the data are split at random into the `folds` parts of `prune`. For each part,
#' a tree is grown on the other parts with the settings of the sequence, its
#' pruning sequence is computed, and for every step \eqn{k} of the full
#' sequence it is cut back at \eqn{\sqrt{\alpha_k \alpha_{k+1}}}, the
#' geometric mean of the complexities of the step and the next one (infinity
#' for the last step), and made monotone by [ict()]. The absolute errors of
#' its predictions on the left-out part are added up. The cross-validated
#' error of a step is the mean absolute error over all rows, and its standard
#' error is the standard deviation of the absolute errors of the rows divided
#' by the square root of the number of rows.
#'
#' For a regression tree the squared error takes the place of the absolute
#' error: the cross-validated error of a step is the mean squared error over
#' all rows, and the column `error` of the table is the mean squared error on
#' the training data. For a tree for quantiles both are the mean pinball loss,
#' averaged over the levels.
#'
#' The step with the lowest cross-validated error is selected, as in the
#' paper. With `se = 1` in `prune` the one-standard-error rule of Breiman et al. applies
#' instead: the smallest tree whose cross-validated error is at most the
#' lowest error plus one standard error. When several steps qualify, the
#' smallest tree is selected.
#'
#' The split into parts is random, so the result depends on the state of the
#' random number generator. Call [set.seed()] first for a reproducible result.
#'
#' @param sequence A pruning sequence returned by [pruneSequence()].
#' @param X,y The data the tree of the sequence was grown on: a data frame
#'   that holds its features, and the factor with the class labels or, for a
#'   regression tree, the numeric response.
#' @param prune The result of [pruneOptions()], which holds the number of
#'   parts `folds`, at least 2 and at most the number of rows, and `se`, the
#'   number of standard errors that the selected tree may lie above the
#'   lowest cross-validated error: 0 selects the lowest error, 1 applies the
#'   one-standard-error rule. Its `method` is not used, since this function
#'   always cross-validates.
#' @param ict How the trees are made monotone: `"direct"` or `"original"` for
#'   the `method` of [ict()], or the result of [ictOptions()], which takes the
#'   solver of the isotonic regression as well.
#' @param calibrate For a tree for quantiles: how the quantiles of the
#'   selected tree are moved so that they hold on the left-out rows of the
#'   cross-validation, `"spread"`, `"shift"` or `"none"`. Not used for any
#'   other tree. See the section on calibration.
#' @section Calibration:
#' The quantiles of a tree describe the data that it was grown on, and new
#' responses fall beyond them more often than their levels say, the more so
#' the smaller the leaves. Calibration moves every level by what the left-out
#' rows of the cross-validation show. For every row the response is compared
#' with the quantile that the tree of the other parts predicted at the
#' selected step, and the level is moved so that the share of the level of
#' the left-out responses lies at or below the moved quantile. An outer level
#' moves outward. The columns `q10`, `q50`, `q90` and so on of the node
#' table, and with them `value` and the predictions, then hold the moved
#' quantiles, and the columns `fit_q10` and so on hold the quantiles from
#' before, to which the column `loss` belongs. Two levels that would cross
#' are set to the one closer to the main level.
#'
#' The quantiles of a small leaf lie too close together by a share of the
#' spread of its responses, so a leaf with a wide spread needs a larger move
#' than one with a narrow spread. With `calibrate = "spread"`, the default,
#' every level is therefore moved by one number times the standard deviation
#' of the responses in the node. The number is the quantile, at the level, of
#' the left-out differences divided by the standard deviation in the leaf of
#' the tree that predicted them. A standard deviation of zero is set to the
#' smallest one above zero among the leaves. Leaves that move by different
#' amounts can end up against the order between them, so every level is made
#' monotone again by an isotonic regression of the moved quantiles of the
#' leaves, weighted by their numbers of rows.
#'
#' With `calibrate = "shift"` every level is moved by one number, the same
#' for all nodes: the quantile of the left-out differences at that level. One
#' number per level keeps the tree monotone without a further step. Where the
#' leaves differ in spread it widens those with a narrow spread too much and
#' those with a wide spread too little. A response that lies very far from the
#' others makes the standard deviation of its leaf very large, and `"spread"`
#' can then move the quantiles of that leaf and of others much too far, while
#' `"shift"` is hardly affected. `control$prune$coverageByThird` and
#' the print of the tree show how evenly the quantiles hold after either way
#' of calibrating.
#'
#' This follows the conformalized quantile regression of Romano, Patterson and
#' Cand\enc{è}{e}s (2019), with the parts of the cross-validation in the place of a
#' separate calibration set. Their guarantee needs such a set. With the parts
#' the result is an approximation: the differences come from trees grown on
#' a part of the data, and the selected tree is grown on all of it. The share
#' holds over all rows together and not for every leaf.
#' @references
#' Romano, Y., Patterson, E. and Cand\enc{è}{e}s, E. J. (2019). Conformalized quantile
#' regression. *Advances in Neural Information Processing Systems* 32.
#' @return The selected tree after [ict()]. Its element `control$prune` is a
#'   list with the `method` (`"cv"`), the number of `folds`, `se`, the
#'   selected complexity `alpha`, the `fold` of every row, and `table`, a data
#'   frame with one row per step of the sequence: its complexity `alpha`, the
#'   number of `leaves` of the pruned tree and of its ICT version
#'   (`ictLeaves`), the training error of the ICT version (`error`), the
#'   cross-validated error `cvError`, its standard error `cvSE`, and whether the
#'   step was `selected`. For a tree for quantiles it also holds `coverage`, a
#'   data frame with one row per `level`: the share of the rows whose
#'   response, when their part was left out, lay `below` the quantile that the
#'   tree of the other parts predicted at the selected step, and `atOrBelow`
#'   it. Quantiles that hold on new data have about the share of the level
#'   between the two. The share of left-out responses inside the interval of
#'   two levels is `atOrBelow` of the higher level minus `below` of the lower.
#'   A calibrated tree holds `calibrated`, which is `TRUE`, and `calibration`,
#'   the way of calibrating. Its `coverage` has the column `shift` with the
#'   move of every level, or the column `factor` with the number that the
#'   standard deviation of a node is multiplied by; the shares are those from
#'   before the move. A calibrated tree also holds `coverageByThird`, which shows how
#'   evenly the moved quantiles hold over the data. Its three rows are the
#'   thirds of the rows with the `low`, `middle` and `high` predictions, formed
#'   from whole leaves in the order of their main quantile. Per third it gives
#'   the number of `rows`, per level the share of the left-out responses at or
#'   below the moved quantile, and for several levels the share `inside` the
#'   interval from the lowest to the highest level. The move makes these shares
#'   right over all rows together. Thirds that differ much show a spread of the
#'   response that changes over the data in a way that one move per level
#'   cannot follow; see the section on quantiles of [isotonicTree()].
#' @seealso [pruneSequence()], [isotonicTree()]
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' X <- trees[c("Girth", "Height")]
#' grown <- classificationTree(X, volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
#' set.seed(1)
#' selectTree(pruneSequence(grown), X, volume, prune = pruneOptions(folds = 5))
#' @export
selectTree <- function(sequence, X, y, prune = pruneOptions(), ict = "direct", calibrate = c("spread", "shift", "none")) {
  if (!inherits(sequence, "isotonicTreeSequence")) {
    stop("sequence must be a pruning sequence returned by pruneSequence().", call. = FALSE)
  }
  prune <- asPruneOptions(prune)
  ict <- asIctOptions(ict)
  folds <- prune$folds
  se <- prune$se
  solver <- ict$solver
  ictMethod <- ict$method
  tree <- sequence$tree
  regression <- treeType(tree) == "regression"
  features <- names(tree$features)
  if (!is.data.frame(X) || !all(features %in% names(X))) {
    stop("X must be a data frame that holds the features of the tree: ", paste(features, collapse = ", "), ".",
         call. = FALSE)
  }
  if (regression) {
    if (!is.numeric(y) || is.object(y) || length(y) != nrow(X) || !all(is.finite(y))) {
      stop("y must be a numeric vector with one finite value per row of X.", call. = FALSE)
    }
  } else if (!is.factor(y) || length(y) != nrow(X) || !identical(levels(y), tree$classes)) {
    stop("y must be a factor with one label per row of X and the classes of the tree as levels.", call. = FALSE)
  }
  n <- nrow(X)
  if (folds > n) {
    stop("folds must be a whole number between 2 and the number of rows.", call. = FALSE)
  }
  calibrate <- asCalibrate(calibrate)
  # Only a tree for quantiles has quantiles to calibrate
  if (is.null(tree$quantiles)) calibrate <- "none"

  steps <- sequence$steps
  nSteps <- nrow(steps)
  # The complexity at which the trees of a fold are cut back for every step
  # The square roots are multiplied, since the product of two complexities of
  # a regression tree on a very large response can overflow.
  following <- c(steps$alpha[-1], Inf)
  at <- if (regression) sqrt(steps$alpha) * sqrt(following) else sqrt(steps$alpha * following)
  at[nSteps] <- Inf

  X <- X[features]
  fold <- sample(rep_len(seq_len(folds), n))

  # All parts are handled in one call: for every part a tree is grown on the
  # rows of the other parts, and the errors of the left-out rows are added up
  # for every step. The rows are named by their part, so the data is not
  # copied.
  # A tree from an earlier version of the package has no stopping rules
  minImprovement <- if (is.null(tree$control$minImprovement)) 0 else tree$control$minImprovement
  # The trees of the parts are grown with the split criterion of the tree
  criterion <- if (is.null(tree$control$criterion)) "squaredError" else tree$control$criterion
  # A tree with oblique splits says how many rows per feature a node needs for one
  oblique <- if (is.null(tree$control$obliqueRowsPerFeature)) 0 else tree$control$obliqueRowsPerFeature
  cv <- cvErrors(X, y, fold, unname(tree$monotone), tree$control$minLeafSize, at,
                 if (is.function(solver)) solver else NULL, ictMethod == "direct",
                 tree$control$maxDepth, minImprovement, tree$quantiles, criterion, calibrate != "none", oblique)

  # The sums of the absolute errors are whole numbers, so ties between steps
  # are exact. The squared errors of a regression tree depend on the unit of
  # the response and carry rounding. They are compared as shares of the
  # squared range of the response, which keeps the selection the same for any
  # unit and keeps the sums from overflowing, and two steps tie when their
  # sums differ by a small share of the largest sum.
  totals <- cv$total
  meanShare <- totals / n
  seShare <- cv$se
  margin <- if (regression) 1e-10 * max(totals) else 0
  best <- which(totals <= min(totals) + margin)
  threshold <- meanShare[max(best)] + se * seShare[max(best)]
  selected <- max(which(meanShare <= threshold + if (regression) margin / n else 1e-12))
  # The shares are multiplied by the range twice, since its square can
  # overflow while the errors are ordinary numbers
  cvError <- meanShare * cv$scale
  cvSE <- seShare * cv$scale
  # The pinball loss of a tree for a quantile is in the unit of the response,
  # so its shares are multiplied by the range once
  if (is.null(tree$quantiles)) {
    cvError <- cvError * cv$scale
    cvSE <- cvSE * cv$scale
  }
  # The monotone tree of every step is described in one call, and only the
  # selected one is built as a tree object
  described <- sequenceTable(tree, sequence$pruneAlpha, steps$alpha, if (is.function(solver)) solver else NULL,
                             ictMethod == "direct")
  result <- ictWith(pruneTree(sequence, steps$alpha[selected]), solver, ictMethod)
  result$control$prune <- list(
    method = "cv",
    folds = folds,
    se = se,
    alpha = steps$alpha[selected],
    fold = fold,
    table = data.frame(
      alpha = steps$alpha,
      leaves = steps$leaves,
      ictLeaves = described$leaves,
      error = described$error,
      cvError = cvError,
      cvSE = cvSE,
      selected = seq_len(nSteps) == selected
    )
  )
  # How the quantiles of the selected step did on the left-out rows
  if (!is.null(tree$quantiles)) {
    result$control$prune$coverage <- data.frame(
      level = tree$quantiles,
      below = cv$below[selected, ] / n,
      atOrBelow = cv$atOrBelow[selected, ] / n
    )
  }
  # The quantiles are moved by what the left-out rows of the selected step
  # show, for which the cross-validation kept the trees of the parts
  if (calibrate != "none") {
    left <- cvLeftOutQuantiles(X, fold, at[selected], cv$trees)
    node <- stats::predict(result, X, type = "node")
    if (calibrate == "shift") {
      result <- calibrateQuantiles(result, y - left)
      moved <- left + rep(result$control$prune$coverage$shift, each = n)
      result$control$prune$coverageByThird <- coverageByThird(result, y, moved, node)
    } else {
      result <- calibrateBySpread(result, y, left, cvLeftOutSpread(X, fold, at[selected], cv$trees), node)
    }
  }
  result
}

# How the calibrated quantiles did on the left-out rows in three parts of the
# data. The leaves are put in the order of their main quantile and cut into
# thirds of the rows, where a leaf goes to the third that holds the middle of
# its rows. quantiles holds per row and per level the calibrated quantile that
# the tree of the other parts predicted, node the leaf of every row. Returned
# per third: its number of rows, per level the share of its responses at or
# below the quantile and, for several levels, the share inside the interval
# from the lowest to the highest level. A third without rows has NA.
coverageByThird <- function(tree, y, quantiles, node) {
  columns <- quantileColumns(tree)
  leaves <- tree$nodes[tree$nodes$leaf, ]
  leaves <- leaves[order(leaves$value), ]
  middle <- (cumsum(leaves$n) - leaves$n / 2) / sum(leaves$n)
  third <- factor((pmin(floor(middle * 3), 2) + 1)[match(node, leaves$node)], levels = 1:3)
  share <- function(holds) {
    unname(vapply(split(holds, third), function(part) if (length(part) == 0) NA_real_ else mean(part), numeric(1)))
  }
  result <- data.frame(third = c("low", "middle", "high"), rows = as.integer(table(third)))
  for (j in seq_along(columns)) {
    result[[columns[j]]] <- share(y <= quantiles[, j])
  }
  last <- length(columns)
  if (last > 1) {
    result$inside <- share(y >= quantiles[, 1] & y <= quantiles[, last])
  }
  result
}

# Calibrates the quantiles of a selected tree. residuals holds, per row of the
# data and per level, the response minus the quantile that the tree of the
# other parts of the cross-validation predicted for the row. Every level is
# moved by one number for all nodes: the quantile of its residuals at that
# level, so that the share of the level of the left-out responses lies at or
# below the moved quantile. The rank of that residual is counted among n + 1
# for n rows, and rounded away from the middle, since a new response is one
# more. The quantiles from before are kept in the columns fit_q10 and so on.
# One number per level keeps the order between the leaves. Two levels that
# cross after the move are set to the one that lies closer to the main level.
calibrateQuantiles <- function(tree, residuals) {
  columns <- quantileColumns(tree)
  percent <- round(tree$quantiles * 100)
  n <- nrow(residuals)
  shift <- vapply(seq_along(columns), function(j) sort(residuals[, j])[calibrationRank(percent[j], n)], numeric(1))

  nodes <- tree$nodes
  for (j in seq_along(columns)) {
    nodes <- withGrownLabel(nodes, columns[j], paste0("fit_", columns[j]))
    nodes[[columns[j]]] <- nodes[[columns[j]]] + shift[j]
  }
  tree$nodes <- withoutCrossing(nodes, columns, match(mainQuantileColumn(tree), columns))
  tree$control$prune$calibrated <- TRUE
  tree$control$prune$calibration <- "shift"
  tree$control$prune$coverage$shift <- shift
  tree
}

# The rank, among n left-out differences in increasing order, of the one that
# a level in hundredths is moved by. The rank is counted among n + 1, since a
# new response is one more, and rounded away from the middle.
calibrationRank <- function(percent, n) {
  if (percent < 50) {
    max(1, (percent * (n + 1)) %/% 100)
  } else if (percent > 50) {
    min(n, (percent * (n + 1) + 99) %/% 100)
  } else {
    (50 * n + 99) %/% 100
  }
}

# Sets levels of a node table that cross to the one that lies closer to the
# main level, whose position among the columns is main, and gives the column
# value the main level.
withoutCrossing <- function(nodes, columns, main) {
  for (j in seq_len(length(columns) - main) + main) {
    nodes[[columns[j]]] <- pmax(nodes[[columns[j]]], nodes[[columns[j - 1]]])
  }
  for (j in rev(seq_len(main - 1))) {
    nodes[[columns[j]]] <- pmin(nodes[[columns[j]]], nodes[[columns[j + 1]]])
  }
  nodes$value <- nodes[[columns[main]]]
  nodes
}

# Calibrates the quantiles of a selected tree by the spread of its nodes.
# left holds per row and per level the quantile that the tree of the other
# parts of the cross-validation predicted for the row, leftSpread the standard
# deviation of the responses in the leaf of that tree, and node the leaf of
# every row in the selected tree. Every level is moved by one factor times the
# standard deviation of the responses of the node: the quantile, at the rank
# of calibrationRank(), of the left-out differences divided by leftSpread. A
# spread of zero is set to the smallest positive one of the leaves, and to 1
# when no leaf has one, which gives the move of calibrateQuantiles(). Levels
# that cross are handled as there. Leaves that move by different amounts can
# break the order between them, so every level is then made monotone by the
# isotonic regression of the leaves on their order, weighted by their rows.
# That keeps the levels from crossing, since it keeps the order of two sets
# of values. The tree also receives coverageByThird.
calibrateBySpread <- function(tree, y, left, leftSpread, node) {
  columns <- quantileColumns(tree)
  percent <- round(tree$quantiles * 100)
  n <- length(y)
  nodes <- tree$nodes

  spread <- nodeSpread(nodes, y, node)
  positive <- spread[nodes$leaf & spread > 0]
  if (length(positive) > 0) {
    spread <- pmax(spread, min(positive))
    leftSpread <- pmax(leftSpread, min(positive))
  } else {
    spread[] <- 1
    leftSpread[] <- 1
  }
  factor <- vapply(seq_along(columns), function(j) {
    sort((y - left[, j]) / leftSpread)[calibrationRank(percent[j], n)]
  }, numeric(1))

  for (j in seq_along(columns)) {
    nodes <- withGrownLabel(nodes, columns[j], paste0("fit_", columns[j]))
    nodes[[columns[j]]] <- nodes[[columns[j]]] + factor[j] * spread
  }
  main <- match(mainQuantileColumn(tree), columns)
  nodes <- withoutCrossing(nodes, columns, main)

  pairs <- leafOrder(tree)
  if (nrow(pairs) > 0) {
    leaves <- which(nodes$leaf)
    pairs <- cbind(match(pairs$lower, nodes$node[leaves]), match(pairs$upper, nodes$node[leaves]))
    for (column in columns) {
      nodes[[column]][leaves] <- isotonicRegression(nodes[[column]][leaves], as.numeric(nodes$n[leaves]), pairs)
    }
    nodes$value <- nodes[[columns[main]]]
  }

  tree$nodes <- nodes
  tree$control$prune$calibrated <- TRUE
  tree$control$prune$calibration <- "spread"
  tree$control$prune$coverage$factor <- factor
  tree$control$prune$coverageByThird <- coverageByThird(tree, y, left + outer(leftSpread, factor), node)
  tree
}

# The standard deviation of the responses of the rows in every node of a node
# table, where node holds the leaf of every row. The divisor is the number of
# rows minus one, and a node with a single row has 0.
nodeSpread <- function(nodes, y, node) {
  # The mean and the sum of squared deviations of every leaf, each around its
  # own mean, so that an extreme response elsewhere costs no precision
  at <- match(node, nodes$node)
  rows <- tabulate(at, nrow(nodes))
  means <- squares <- numeric(nrow(nodes))
  leaves <- split(y, at)
  rowOf <- as.integer(names(leaves))
  means[rowOf] <- vapply(leaves, mean, numeric(1))
  squares[rowOf] <- vapply(leaves, function(own) sum((own - mean(own))^2), numeric(1))

  # A node holds the rows of its children. The table lists every node after
  # its parent, so a pass from the end adds complete nodes to their parents.
  parentRow <- match(nodes$parent, nodes$node)
  for (k in rev(which(!is.na(parentRow)))) {
    above <- parentRow[k]
    if (rows[k] == 0) next
    total <- rows[above] + rows[k]
    difference <- means[k] - means[above]
    squares[above] <- squares[above] + squares[k] + difference^2 * (rows[above] / total) * rows[k]
    means[above] <- means[above] + difference * (rows[k] / total)
    rows[above] <- total
  }
  sqrt(ifelse(rows > 1, squares / pmax(rows - 1, 1), 0))
}
