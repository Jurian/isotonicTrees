#' Grow an isotonic classification tree
#'
#' Grows a classification tree and makes it monotone in the features marked
#' as monotone, in a single call. The tree is grown by
#' [classificationTree()] and then relabelled by [relabel()], which gives the
#' monotone labelling of the leaves with the lowest absolute error on the
#' training data.
#'
#' A feature is monotone when the class label is assumed to increase with it.
#' With the default `monotone = TRUE` every feature that has an order is
#' monotone: numeric, integer and logical features and factors of class
#' `ordered`. A plain factor has no order (its levels are sorted
#' alphabetically by default), so it is left out of the constraint, and a
#' message names it. A plain factor that is marked monotone explicitly is
#' treated as ordered by its levels, with a warning. Convert such a factor
#' with [ordered()] to state its order and to silence the warning.
#'
#' @param X A data frame with one column per feature. Missing values are not
#'   supported.
#' @param y A factor with the class labels, one per row of `X`. The order of
#'   its levels is the order of the classes.
#' @param monotone The monotone features: `TRUE` for every feature that has an
#'   order, a logical vector with one element per column of `X`, or the names
#'   of the monotone features.
#' @param minLeafSize The minimum number of observations in a leaf.
#' @param verbose Whether the splits and leaves are printed while the tree is
#'   grown.
#' @return An object of class `isotonicTree`, as described for
#'   [classificationTree()]. The column `grownLabel` of `nodes` holds the
#'   labels the leaves had before relabelling.
#' @seealso [predict.isotonicTree()], [plot.isotonicTree()]
#' @export
isotonicTree <- function(X, y, monotone = TRUE, minLeafSize = 7, verbose = FALSE) {
  if (!is.data.frame(X)) {
    stop("X must be a data frame.")
  }
  monotoneCols <- monotoneColumns(X, monotone)
  relabel(classificationTree(X, y, monotoneCols, minLeafSize, verbose))
}

# Turns the argument monotone of isotonicTree() into one logical value per
# column of X, and tells the user how plain factors are treated.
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
      if (any(plain)) {
        message("Plain factors are not constrained to be monotone: ", paste(features[plain], collapse = ", "),
                ". Convert a factor with ordered() to constrain it.")
      }
      return(!plain)
    }
    columns <- rep_len(monotone, length(features))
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
#' then allocated to the smallest median of its adjusted class distribution. A
#' tree that is already monotone keeps its labels.
#'
#' The tree is not pruned. Two sibling leaves can therefore end up with the
#' same label.
#'
#' @param tree A tree returned by [classificationTree()].
#' @return The tree with the new labels of the leaves in the column `label` of
#'   `nodes`. The column `grownLabel` holds the labels from growing. Internal
#'   nodes keep their labels. The element `control` records
#'   `relabelled = TRUE`.
#' @export
relabel <- function(tree) {
  checkTree(tree)
  nodes <- tree$nodes

  # The labels from growing are kept once, also when a tree is relabelled again
  if (is.null(nodes$grownLabel)) {
    nodes$grownLabel <- nodes$label
    at <- match("label", names(nodes))
    others <- setdiff(names(nodes), c(names(nodes)[seq_len(at)], "grownLabel"))
    nodes <- nodes[c(names(nodes)[seq_len(at)], "grownLabel", others)]
  }

  if (nrow(monotoneViolations(tree)) > 0) {
    codes <- relabelLeaves(tree)
    nodes$label <- factor(tree$classes[codes], levels = tree$classes)
  }

  tree$nodes <- nodes
  tree$control$relabelled <- TRUE
  tree
}
