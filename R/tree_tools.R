#' The order on the leaves of a tree
#'
#' A leaf precedes another leaf when it contains points that are smaller than
#' some points in the other leaf. For the monotone features this is the case
#' when the minimal element (lower corner) of the first leaf lies strictly below
#' the maximal element (upper corner) of the second leaf in every feature. The
#' two leaves must also overlap in every feature that is not monotone.
#'
#' A monotone tree gives the first leaf of every pair a label that is at most
#' the label of the second leaf. For a regression tree the same holds for the
#' fitted values of the leaves.
#'
#' The tree object itself keeps a part of these pairs, in its element
#' `leafOrder`: the pairs that do not follow from two other pairs. When leaf
#' `a` precedes `b` and `b` precedes `c`, a monotone tree labels `a` at most as
#' high as `c` whether or not that pair is listed, so the pair of `a` and `c`
#' is left out. The kept pairs are enough to make a tree monotone and to test
#' whether it is, and there are far fewer of them. `leafOrder()` computes all
#' pairs from the bounds of the leaves in the node table. The number of pairs
#' can grow with the square of the number of leaves.
#'
#' In a tree with oblique splits (see [isotonicTree()]) the leaves have slanted
#' sides, which the bounds do not describe. The order of such a tree holds
#' every pair in which the first leaf precedes the second, and it can hold some
#' pairs of leaves that are not comparable. They only add constraints, so a
#' tree without violations is monotone.
#'
#' @param tree A tree returned by [classificationTree()] or [regressionTree()].
#' @param reduced Whether to return the pairs that the tree object keeps
#'   in place of all pairs.
#' @return A data frame with the columns `lower` and `upper`. Each row holds the
#'   node numbers of a pair of leaves in which `lower` precedes `upper`.
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' X <- trees[c("Girth", "Height")]
#' grown <- classificationTree(X, volume, monotoneCols = c(TRUE, TRUE), minLeafSize = 3)
#' # Every pair of leaves in which the first lies below the second
#' leafOrder(grown)
#' # The pairs that the others follow from
#' leafOrder(grown, reduced = TRUE)
#' @export
leafOrder <- function(tree, reduced = FALSE) {
  checkTree(tree)
  if (reduced || !hasBounds(tree)) {
    return(tree$leafOrder)
  }
  pairs <- nodeLeafOrder(tree)
  data.frame(lower = pairs$lower, upper = pairs$upper)
}

# Whether the node table holds the bounds of every feature, from which the
# order on the leaves can be computed. A tree object built by hand can lack
# them. Its element leafOrder then counts as the whole order.
hasBounds <- function(tree) {
  features <- names(tree$features)
  length(features) > 0 && all(c(paste0(features, "_min"), paste0(features, "_max")) %in% names(tree$nodes))
}

# For every row of the node table the number that must not decrease along the
# order on the leaves: the class code of the label, or the fitted value of a
# regression tree.
nodeRank <- function(tree) {
  if (treeType(tree) == "regression") tree$nodes$value else as.numeric(as.integer(tree$nodes$label))
}

# The columns of the node table that hold the quantiles of a regression tree
# for quantiles, one per level and named by the level in hundredths, as in
# q10, q50 and q90. NULL for every other tree.
quantileColumns <- function(tree) {
  if (is.null(tree$quantiles)) NULL else paste0("q", round(tree$quantiles * 100))
}

# The column of the main level of a tree for quantiles, which the column
# value repeats: one half when it is among the levels, and otherwise the level
# closest to it, the lower one of two that are equally close.
mainQuantileColumn <- function(tree) {
  quantileColumns(tree)[which.min(abs(round(tree$quantiles * 100) - 50))]
}

# The numbers per row of the node table that must not decrease along the
# order on the leaves, as a list: one vector for most trees, and one per level
# for a tree for quantiles.
nodeRanks <- function(tree) {
  columns <- quantileColumns(tree)
  if (is.null(columns)) list(nodeRank(tree)) else unname(as.list(tree$nodes[columns]))
}

# Whether no pair of leaves violates monotonicity. The pairs that the tree
# object keeps decide this, since all other pairs follow from them. A tree
# for quantiles is monotone when it is so at every level.
isMonotone <- function(tree) {
  at <- match(c(tree$leafOrder$lower, tree$leafOrder$upper), tree$nodes$node)
  pairs <- nrow(tree$leafOrder)
  for (rank in nodeRanks(tree)) {
    if (any(rank[at[seq_len(pairs)]] > rank[at[pairs + seq_len(pairs)]])) {
      return(FALSE)
    }
  }
  TRUE
}

# The pairs of leaves that violate monotonicity, as a list with the node
# numbers `lower` and `upper` and with `pairs`, the number of pairs in the
# whole order. A pair of a tree for quantiles is listed once when it violates
# the order at one or more levels.
violatingPairs <- function(tree) {
  found <- lapply(nodeRanks(tree), function(rank) {
    if (hasBounds(tree)) {
      return(nodeViolations(tree, rank))
    }
    order <- tree$leafOrder
    violating <- rank[match(order$lower, tree$nodes$node)] > rank[match(order$upper, tree$nodes$node)]
    list(lower = order$lower[violating], upper = order$upper[violating], pairs = nrow(order))
  })
  if (length(found) == 1) {
    return(found[[1]])
  }
  lower <- unlist(lapply(found, `[[`, "lower"))
  upper <- unlist(lapply(found, `[[`, "upper"))
  once <- !duplicated(data.frame(lower, upper))
  inOrder <- order(lower[once], upper[once])
  list(lower = lower[once][inOrder], upper = upper[once][inOrder], pairs = found[[1]]$pairs)
}

# Stops with a clear message when the argument is no tree object.
checkTree <- function(tree) {
  if (!inherits(tree, "isotonicTree")) {
    stop("tree must be an object of class 'isotonicTree', as returned by classificationTree() or regressionTree().",
         call. = FALSE)
  }
  invisible(tree)
}


# Whether a tree has a split on a weighted sum of features. Only such a tree
# has the column splitWeights in its node table.
hasObliqueSplits <- function(tree) {
  !is.null(tree$nodes$splitWeights)
}

# The weighted sum of an oblique split as text, such as "Girth + 0.31*Height"
weightedSum <- function(weights) {
  paste(ifelse(weights == 1, names(weights), paste0(signif(weights, 3), "*", names(weights))), collapse = " + ")
}


# The type of a tree: "classification" or "regression". A tree object without
# the element `type` is a classification tree.
treeType <- function(tree) {
  if (identical(tree$type, "regression")) "regression" else "classification"
}

# A title that says what kind of tree this is: its type, isotonic after
# ict(), relabelled after relabel(), and otherwise whether the grown tree is
# monotone. A tree without monotone features is a plain tree of its type.
treeTitle <- function(tree) {
  kind <- paste(treeType(tree), "tree")
  if (!is.null(tree$control$ict)) {
    return(paste("Isotonic", kind))
  }
  if (isTRUE(tree$control$relabelled)) {
    return(paste("Relabelled", kind))
  }
  kind <- paste0(toupper(substring(kind, 1, 1)), substring(kind, 2))
  if (hasObliqueSplits(tree)) {
    return(paste(kind, "with oblique splits"))
  }
  if (!any(tree$monotone)) {
    return(kind)
  }
  paste0(kind, if (isMonotone(tree)) ", monotone" else ", not monotone")
}

# The title of a partition plot, built from the title of the tree
partitionTitle <- function(tree) {
  title <- treeTitle(tree)
  paste("Leaves of the", paste0(tolower(substring(title, 1, 1)), substring(title, 2)))
}

#' Print a tree
#'
#' Prints a summary of the tree, followed by the main columns of its node
#' table: the structure, the size, the split, the label and the class counts of
#' every node. For a regression tree the table shows the fitted value and the
#' sum of squared errors of every node in place of the label and the class
#' counts, each with four significant digits. A split on a weighted sum of
#' features (see the argument `oblique` of [isotonicTree()]) is shown as that
#' sum, and rows with a sum below `splitValue` go to the left child. For a relabelled tree (see [relabel()]) it also reports how many
#' leaves changed their label and shows the labels from growing. The complete
#' node table, which also holds the bounds of every node, is the element
#' `nodes` of the tree.
#'
#' @param x A tree returned by [classificationTree()] or [regressionTree()].
#' @param ... Further arguments, passed on to the print method for data frames.
#' @return The tree, invisibly.
#' @export
print.isotonicTree <- function(x, ...) {
  nodes <- x$nodes
  monotone <- names(x$monotone)[x$monotone]
  regression <- treeType(x) == "regression"

  cat(treeTitle(x), ": ", nrow(nodes), if (nrow(nodes) == 1) " node, " else " nodes, ",
      sum(nodes$leaf), if (sum(nodes$leaf) == 1) " leaf\n" else " leaves\n", sep = "")
  if (!regression) {
    cat("Classes:", paste(x$classes, collapse = " < "), "\n")
  }
  cat("Monotone features:", if (length(monotone) > 0) paste(monotone, collapse = ", ") else "none", "\n")
  if (!is.null(x$quantiles)) {
    cat("Fitted values: the", if (length(x$quantiles) == 1) "quantile at level" else "quantiles at levels",
        paste(x$quantiles, collapse = ", "), "\n")
  }
  if (hasObliqueSplits(x)) {
    oblique <- !vapply(nodes$splitWeights, is.null, logical(1))
    nodes$splitVar[oblique] <- vapply(nodes$splitWeights[oblique], weightedSum, character(1))
  }
  violations <- violatingPairs(x)
  cat("Violating leaf pairs:", length(violations$lower), "of", format(violations$pairs, scientific = FALSE),
      if (hasObliqueSplits(x)) "(with oblique splits the order can hold more pairs than needed)", "\n")
  relabelled <- !is.null(if (regression) nodes$grownValue else nodes$grownLabel)
  if (relabelled) {
    changed <- if (!is.null(x$quantiles)) {
      FALSE
    } else {
      nodes$leaf & (if (regression) nodes$value != nodes$grownValue else nodes$label != nodes$grownLabel)
    }
    # A leaf of a tree for quantiles counts when one of its levels changed,
    # before any calibration
    for (column in quantileColumns(x)) {
      fitted <- if (is.null(nodes[[paste0("fit_", column)]])) nodes[[column]] else nodes[[paste0("fit_", column)]]
      changed <- changed | (nodes$leaf & fitted != nodes[[paste0("grown_", column)]])
    }
    cat("Relabelled leaves:", sum(changed), "of", sum(nodes$leaf), "\n")
  }
  if (!is.null(x$control$ict)) {
    steps <- x$control$ict
    cat("ICT: ", steps$rounds, if (steps$rounds == 1) " round, " else " rounds, ",
        steps$merged, if (steps$merged == 1) " sibling pair merged" else " sibling pairs merged",
        ", leaves ", sum(nodes$leaf) + steps$merged, " -> ", sum(nodes$leaf), "\n", sep = "")
  }
  if (!is.null(x$control$prune)) {
    selection <- x$control$prune
    chosen <- selection$table[selection$table$selected, ]
    cat("Selected by ", selection$folds, "-fold cross-validation", if (selection$se > 0) paste0(" (", selection$se, " SE rule)"),
        ": alpha ", format(signif(selection$alpha, 3)), ", CV error ", format(signif(chosen$cvError, 3)),
        " (SE ", format(signif(chosen$cvSE, 3)), ")\n", sep = "")
    # How often the left-out responses lay at or below the quantiles
    if (!is.null(selection$coverage)) {
      coverage <- selection$coverage
      calibrated <- isTRUE(selection$calibrated)
      cat("Left-out responses at or below ", paste(quantileColumns(x), collapse = ", "),
          if (calibrated) " before calibration", ": ",
          paste(format(round(coverage$atOrBelow, 2), nsmall = 2), collapse = ", "), "\n", sep = "")
      last <- nrow(coverage)
      if (last > 1) {
        cat("Left-out responses from ", quantileColumns(x)[1], " to ", quantileColumns(x)[last],
            if (calibrated) " before calibration", ": ",
            format(round(coverage$atOrBelow[last] - coverage$below[1], 2), nsmall = 2), ", where the levels say ",
            format(coverage$level[last] - coverage$level[1]), "\n", sep = "")
      }
      if (calibrated && identical(selection$calibration, "spread")) {
        cat("Calibrated: ", paste(quantileColumns(x), collapse = ", "), " moved by ",
            paste(format(signif(coverage$factor, 3)), collapse = ", "), " times the standard deviation of the leaf\n", sep = "")
      } else if (calibrated) {
        cat("Calibrated: ", paste(quantileColumns(x), collapse = ", "), " moved by ",
            paste(format(signif(coverage$shift, 3)), collapse = ", "), "\n", sep = "")
      }
      # How evenly the moved quantiles hold over the data
      if (!is.null(selection$coverageByThird)) {
        thirds <- selection$coverageByThird
        shares <- if (last > 1) thirds$inside else thirds[[quantileColumns(x)]]
        cat("After calibration ",
            if (last > 1) paste0("from ", quantileColumns(x)[1], " to ", quantileColumns(x)[last]) else paste0("at or below ", quantileColumns(x)),
            ", low to high third of the predictions: ", paste(format(round(shares, 2), nsmall = 2), collapse = ", "), "\n", sep = "")
      }
    }
  }
  cat("\n")

  # A split column is shown only when some node uses it
  columns <- c("node", "parent", "leaf", "n", "splitVar")
  if (!all(is.na(nodes$splitValue))) columns <- c(columns, "splitValue")
  if (!all(is.na(nodes$splitLevels))) columns <- c(columns, "splitLevels")
  if (regression) {
    # A tree for quantiles shows its levels, of which value repeats one
    columns <- c(columns, if (is.null(x$quantiles)) c("value", if (relabelled) "grownValue") else quantileColumns(x),
                 "sse", "loss")
  } else {
    columns <- c(columns, "label", if (relabelled) "grownLabel", paste0("n_", x$classes))
  }
  columns <- intersect(columns, names(nodes))
  shown <- nodes[, columns]

  # The values and squared errors of a regression tree are shown with four
  # significant digits each, so that the table stays readable when they span
  # many orders of magnitude
  for (column in intersect(c("value", "grownValue", "sse", "loss", quantileColumns(x)), columns)) {
    shown[[column]] <- formatValues(shown[[column]])
  }

  print(shown, row.names = FALSE, ...)
  invisible(x)
}

#' Predict with a tree
#'
#' Sends every row of new data down the tree and returns the prediction or the
#' node number of the leaf it falls in. The prediction of a classification tree
#' is the label of the leaf, that of a regression tree its fitted value. At a
#' split on an ordered feature, a value
#' below the split value goes to the left child and a value equal to the split
#' value goes to the right child. At a split on an unordered factor, the levels
#' listed in `splitLevels` go to the left child and all other levels, including
#' levels that did not occur in the node when the tree was grown, go to the
#' right child.
#'
#' @param object A tree returned by [classificationTree()] or [regressionTree()].
#' @param newdata A data frame that holds every feature the tree was grown on.
#'   Other columns are ignored. A factor feature may be given as a factor or as
#'   a character vector, and all its values must be levels the tree was grown
#'   with. Missing values are not supported.
#' @param type `"response"` returns the prediction of the leaf of every row:
#'   its label for a classification tree and its fitted value for a regression
#'   tree, which is the quantile of the main level for a tree for quantiles.
#'   `"node"` returns the node number of the leaf. `"quantile"` returns the
#'   quantiles of the leaf at every level of a tree for quantiles.
#' @param ... Not used.
#' @return For `type = "response"` a factor with the classes of the tree as
#'   its levels, or a numeric vector for a regression tree. For
#'   `type = "node"` an integer vector. All have one element per row of
#'   `newdata`. For `type = "quantile"` a numeric matrix with one row per row
#'   of `newdata` and one column per level, named as in the node table.
#' @examples
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' data <- data.frame(trees[c("Girth", "Height")], volume = volume)
#' set.seed(1)
#' tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)
#' newdata <- data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80))
#' predict(tree, newdata)
#' predict(tree, newdata, type = "node")
#' @export
predict.isotonicTree <- function(object, newdata, type = c("response", "node", "quantile"), ...) {
  type <- match.arg(type)
  regression <- treeType(object) == "regression"
  if (type == "quantile" && is.null(object$quantiles)) {
    stop("type = \"quantile\" needs a tree for quantiles, grown with the argument quantiles.", call. = FALSE)
  }

  if (!is.data.frame(newdata)) {
    stop("newdata must be a data frame.")
  }
  features <- names(object$features)
  absent <- setdiff(features, names(newdata))
  if (length(absent) > 0) {
    stop("newdata lacks the features: ", paste(absent, collapse = ", "), ".")
  }

  prepared <- lapply(features, function(feature) {
    prepareFeature(newdata[[feature]], object$features[[feature]], feature)
  })
  leaves <- predictLeaves(object, prepared, nrow(newdata))

  if (type == "node") {
    return(leaves)
  }
  nodes <- object$nodes
  if (type == "quantile") {
    quantiles <- as.matrix(nodes[match(leaves, nodes$node), quantileColumns(object), drop = FALSE])
    rownames(quantiles) <- NULL
    return(quantiles)
  }
  if (regression) {
    return(nodes$value[match(leaves, nodes$node)])
  }
  nodes$label[match(leaves, nodes$node)]
}

# Checks one column of new data against the description of its feature and
# returns it in the form the tree was grown on. A factor gets the levels of
# the tree, so that its level codes mean the same as during growing.
prepareFeature <- function(values, info, feature) {
  if (anyNA(values)) {
    stop("Feature '", feature, "' has missing values in newdata, in ", sum(is.na(values)), " of ", length(values),
         " rows. Remove those rows first, for example with na.omit().", call. = FALSE)
  }

  if (info$type %in% c("factor", "ordered")) {
    if (!is.factor(values) && !is.character(values)) {
      stop("Feature '", feature, "' must be a factor or a character vector.", call. = FALSE)
    }
    values <- as.character(values)
    unseen <- setdiff(values, info$levels)
    if (length(unseen) > 0) {
      stop("Feature '", feature, "' has levels the tree was not grown with: ",
           paste(unseen, collapse = ", "), ".", call. = FALSE)
    }
    return(factor(values, levels = info$levels, ordered = info$type == "ordered"))
  }

  if (info$type == "logical") {
    if (!is.logical(values)) {
      stop("Feature '", feature, "' must be logical.", call. = FALSE)
    }
    return(values)
  }

  # Numeric and integer features: either kind of number is accepted
  if (!is.numeric(values)) {
    stop("Feature '", feature, "' must be numeric.", call. = FALSE)
  }
  values
}

#' The leaf pairs that violate monotonicity
#'
#' Selects the pairs from [leafOrder()] in which the first leaf has a higher
#' label than the second leaf. A tree is monotone when there are no such pairs.
#' For a regression tree the fitted values of the leaves take the place of the
#' labels.
#'
#' @param tree A tree returned by [classificationTree()] or [regressionTree()].
#' @return A data frame with one row per violating pair. `lower` and `upper`
#'   are the node numbers, `lowerLabel` and `upperLabel` are the labels of the
#'   two leaves. For a regression tree the last two columns are `lowerValue`
#'   and `upperValue`, the fitted values of the two leaves.
#' @examples
#' set.seed(1)
#' X <- data.frame(a = runif(200), b = runif(200))
#' y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))
#' grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
#' monotoneViolations(grown)

#' # After relabelling no pair is left
#' monotoneViolations(relabel(grown))
#' @export
monotoneViolations <- function(tree) {
  checkTree(tree)
  pairs <- violatingPairs(tree)
  nodes <- tree$nodes

  if (treeType(tree) == "regression") {
    return(data.frame(
      lower = pairs$lower,
      upper = pairs$upper,
      lowerValue = nodes$value[match(pairs$lower, nodes$node)],
      upperValue = nodes$value[match(pairs$upper, nodes$node)]
    ))
  }

  data.frame(
    lower = pairs$lower,
    upper = pairs$upper,
    lowerLabel = nodes$label[match(pairs$lower, nodes$node)],
    upperLabel = nodes$label[match(pairs$upper, nodes$node)]
  )
}

# The number of violating pairs that every node of the tree takes part in, in
# the order of the node table. Only leaves can have a number above zero.
violationCounts <- function(tree) {
  pairs <- monotoneViolations(tree)
  tabulate(match(c(pairs$lower, pairs$upper), tree$nodes$node), nbins = nrow(tree$nodes))
}

#' Draw a tree on two features as a partition of the scatterplot
#'
#' Every leaf of a tree on two features is a rectangle, and a split on a
#' weighted sum of the two features cuts off a part of it along a slanted line.
#' This function draws the observations and the areas of the leaves. Every area
#' is tinted with the colour of the label of its leaf and carries the node
#' number of the leaf. The same plot is drawn by `plot(tree, type = "partition", X = X, y = y)`,
#' see [plot.isotonicTree()].
#'
#' For a regression tree the observations and the leaves share one scale, from
#' light for the lowest value to dark for the highest. An observation is a
#' circle filled with the colour of its response, and a leaf is tinted with
#' the colour of its fitted value. A leaf of a tree for several quantile
#' levels is tinted with its main level and shows its lowest and its highest
#' level below its node number.
#'
#' @param tree A tree on exactly two numeric features, returned by
#'   [isotonicTree()], [classificationTree()], [regressionTree()] or one of
#'   the functions that work on those trees.
#' @param X A data frame that holds the two features the tree was grown on.
#'   Other columns are ignored.
#' @param y The factor with the class labels or, for a regression tree, the
#'   numeric response, one element per row of `X`.
#' @param corners Whether to mark the corner elements of every leaf: a filled
#'   circle for the minimal element and an open circle for the maximal element.
#'   Corners that lie at infinity are drawn on the edge of the plot. A leaf
#'   that a slanted line cuts can lack one of the two, and then it is not
#'   marked.
#' @param violations Whether to mark the leaves that take part in a pair that
#'   violates monotonicity. Such a leaf is hatched in red, and the number of
#'   violating pairs it takes part in follows its node number in brackets. See
#'   [monotoneViolations()] for the pairs themselves.
#' @param main The title of the plot. By default it says what kind of tree
#'   this is, for example "Leaves of the isotonic classification tree".
#' @return The tree, invisibly.
#' @importFrom graphics legend par plot points polygon strheight strwidth text
#' @importFrom grDevices recordGraphics
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' X <- trees[c("Girth", "Height")]
#' tree <- isotonicTree(X, volume, minLeafSize = 3, prune = "none")
#' plotPartition(tree, X, volume, violations = TRUE)
#' @export
plotPartition <- function(tree, X, y, corners = FALSE, violations = FALSE, main = NULL) {

  checkTree(tree)
  regression <- treeType(tree) == "regression"
  features <- names(tree$features)
  isNumber <- vapply(tree$features, function(info) info$type %in% c("numeric", "integer"), logical(1))
  if (length(features) != 2 || !all(isNumber)) {
    stop("The partition can be drawn only for a tree on exactly two numeric features.")
  }
  if (!is.data.frame(X) || !all(features %in% names(X))) {
    stop("X must be a data frame that holds the features of the tree: ", paste(features, collapse = ", "), ".")
  }
  if (regression) {
    if (!is.numeric(y) || is.object(y) || length(y) != nrow(X) || !all(is.finite(y))) {
      stop("y must be a numeric vector with one finite value per row of X.")
    }
  } else if (!is.factor(y) || length(y) != nrow(X)) {
    stop("y must be a factor with one element per row of X.")
  }

  X <- X[features]
  if (is.null(main)) main <- partitionTitle(tree)
  leaves <- tree$nodes[tree$nodes$leaf, ]

  # The colours of the leaves and of the observations, and the legend that
  # explains them. A classification tree has one colour and one symbol per
  # class. A regression tree has one scale over the response and the leaf
  # values, on which an observation is a filled circle with a dark outline, so
  # that it stays visible on a leaf of nearly its own colour.
  if (regression) {
    valueLimits <- range(y, leaves$value)
    key <- valueKey(valueLimits)
    leafFill <- tint(valueColours(leaves$value, valueLimits), 0.45)
    pointPch <- 21
    pointCol <- "#191919"
    pointBg <- valueColours(y, valueLimits)
    entries <- formatValues(key)
    entryPch <- rep(21, length(key))
    entryCol <- rep("#191919", length(key))
    entryBg <- valueColours(key, valueLimits)
  } else {
    classes <- levels(y)
    colours <- classColours(length(classes))
    symbols <- rep_len(c(15, 16, 17, 18, 4, 3, 8, 1), length(classes))
    leafFill <- tint(colours, 0.2)[as.integer(leaves$label)]
    pointPch <- symbols[as.integer(y)]
    pointCol <- colours[as.integer(y)]
    pointBg <- NA
    entries <- classes
    entryPch <- symbols
    entryCol <- colours
    entryBg <- rep(NA, length(classes))
  }

  # Plot limits: the range of the data plus a small margin
  limits <- lapply(X, function(x) range(x) + c(-1, 1) * 0.04 * diff(range(x)))

  old <- par(mar = c(4.2, 4.2, 3, 9), xpd = FALSE)
  on.exit(par(old))

  plot(NA, xlim = limits[[1]], ylim = limits[[2]], xaxs = "i", yaxs = "i",
       xlab = features[1], ylab = features[2], main = main, las = 1, bty = "n",
       col.axis = "#666666", col.lab = "#666666")

  # The areas of the leaves within the plot limits, and the corners of some of
  # them in one table, as polygon() takes them
  areas <- leafAreas(tree, limits)
  outlines <- function(chosen) do.call(rbind, lapply(areas[chosen], rbind, NA))

  # The number of violating pairs that every leaf takes part in
  pairCount <- integer(nrow(leaves))
  if (violations) {
    pairCount <- violationCounts(tree)[tree$nodes$leaf]
  }
  marked <- pairCount > 0
  anyViolation <- any(marked)

  # Every leaf is tinted with the colour of its label, and a leaf in a
  # violating pair is hatched on top of its tint. The observations are drawn
  # over both and the borders of the leaves over everything.
  drawn <- vapply(areas, nrow, integer(1)) > 0
  polygon(outlines(drawn), col = leafFill[drawn], border = NA)
  if (any(marked & drawn)) {
    polygon(outlines(marked & drawn), density = 14, angle = 45, col = "#dc3c3d", border = NA)
  }
  points(X[[1]], X[[2]], pch = pointPch, col = pointCol, bg = pointBg, cex = 0.9, lwd = if (regression) 0.6 else 1)

  par(xpd = NA)
  polygon(outlines(drawn), border = "#191919", lwd = 1.5)

  if (corners) {
    points(extremeCorners(areas, min), pch = 21, bg = "#191919", col = "#ffffff", cex = 1.5)
    points(extremeCorners(areas, max), pch = 21, bg = "#ffffff", col = "#191919", cex = 1.5, lwd = 1.5)
  }

  # The node number in the centre of every leaf, on a thin white halo. The
  # tint of the leaf shows its label. A leaf in a violating pair adds its
  # number of violating pairs in brackets. The halo is the text itself drawn
  # in white at small offsets around it. The offsets are measured in axis
  # units, which fit only the size the plot has at that moment, so the code is
  # recorded and runs again on every redraw. Otherwise the white copies drift
  # apart from the text when the plot is enlarged.
  labels <- ifelse(marked, paste0(leaves$node, " (", pairCount, ")"), leaves$node)

  # A leaf of a tree for several quantile levels adds its lowest and its
  # highest level on a second line. Its tint shows its main level.
  levelColumns <- quantileColumns(tree)
  if (length(levelColumns) > 1) {
    labels <- paste0(labels, "\n", formatValues(leaves[[levelColumns[1]]]), " to ",
                     formatValues(leaves[[levelColumns[length(levelColumns)]]]))
  }
  centres <- t(vapply(areas, areaCentre, numeric(2)))
  cx <- centres[, 1]
  cy <- centres[, 2]
  recordGraphics(
    {
      dx <- strwidth("o", cex = 0.85) * 0.18
      dy <- strheight("o", cex = 0.85) * 0.18
      for (angle in seq(0, 2 * pi, length.out = 9)[-9]) {
        text(cx + cos(angle) * dx, cy + sin(angle) * dy, labels, cex = 0.85, col = "#ffffff", font = 2)
      }
      text(cx, cy, labels, cex = 0.85, col = "#191919", font = 2)
    },
    list(cx = cx, cy = cy, labels = labels),
    getNamespace("graphics")
  )

  if (corners) {
    entries <- c(entries, "min of leaf", "max of leaf")
    entryPch <- c(entryPch, 21, 21)
    entryCol <- c(entryCol, "#191919", "#191919")
    entryBg <- c(entryBg, "#191919", "#ffffff")
  }
  # The legend sits in the right margin. legend() lays out its entries in axis
  # units, which fit only the size the plot has at that moment. The code is
  # therefore recorded and runs again on every redraw, so that the legend
  # stays in the margin when the plot is resized.
  recordGraphics(
    {
      left <- limits[[1]][2] + 1.5 * strwidth("M")
      classLegend <- legend(left, limits[[2]][2], legend = entries, pch = entryPch, col = entryCol, pt.bg = entryBg,
                            bty = "n", cex = 0.85, text.col = "#666666", xpd = NA)
      # The hatching entry follows the last entry of the first legend as its
      # next line, with its text aligned to the text above. legend() places
      # a fill box differently from a symbol, so the entry is laid out once
      # without drawing to measure where its text would go.
      if (anyViolation) {
        texts <- classLegend$text
        lineStep <- if (length(texts$y) > 1) texts$y[1] - texts$y[2] else strheight("M", cex = 0.85) * 1.5
        topToText <- classLegend$rect$top - texts$y[1]
        top <- texts$y[length(texts$y)] - lineStep + topToText
        hatch <- list(legend = "violations (count)", fill = "#dc3c3d", density = 35, angle = 45,
                      border = "#191919", bty = "n", cex = 0.85, text.col = "#666666", xpd = NA)
        trial <- do.call(legend, c(list(left, top, plot = FALSE), hatch))
        do.call(legend, c(list(left - (trial$text$x - texts$x[1]), top), hatch))
      }
    },
    list(limits = limits, entries = entries, entryPch = entryPch, entryCol = entryCol, entryBg = entryBg,
         anyViolation = anyViolation),
    getNamespace("graphics")
  )

  invisible(tree)
}

# The areas of the leaves of a tree on two numeric features, in the order of
# the node table: per leaf a matrix with one row per corner, going round. An
# area is the box of the leaf within the limits, a list with the range of each
# feature, cut along every weighted sum that is split on above the leaf. A
# leaf that lies outside the limits has a flat area on their edge, or an area
# without corners.
leafAreas <- function(tree, limits) {
  nodes <- tree$nodes
  features <- names(tree$features)
  bound <- function(row, i, side) min(max(nodes[[paste0(features[i], side)]][row], limits[[i]][1]), limits[[i]][2])

  lapply(which(nodes$leaf), function(row) {
    x <- c(bound(row, 1, "_min"), bound(row, 1, "_max"))
    y <- c(bound(row, 2, "_min"), bound(row, 2, "_max"))
    area <- cbind(x[c(1, 2, 2, 1)], y[c(1, 1, 2, 2)])
    child <- row
    while (!is.na(nodes$parent[child])) {
      parent <- match(nodes$parent[child], nodes$node)
      weights <- nodes$splitWeights[[parent]]
      if (!is.null(weights)) {
        beyond <- drop(area %*% weights[features]) - nodes$splitValue[parent]
        # Rows below the split value go to the left
        area <- cutArea(area, if (nodes$left[parent] == nodes$node[child]) beyond else -beyond)
      }
      child <- parent
    }
    area
  })
}

# The part of a convex area where a linear function is at most zero. `value`
# holds the function at every corner. A side of the area that crosses zero
# gets a new corner there.
cutArea <- function(area, value) {
  n <- nrow(area)
  kept <- matrix(numeric(0), 0, 2)
  for (i in seq_len(n)) {
    j <- if (i == n) 1 else i + 1
    if (value[i] <= 0) kept <- rbind(kept, area[i, ])
    if (value[i] * value[j] < 0) {
      share <- value[i] / (value[i] - value[j])
      kept <- rbind(kept, area[i, ] + share * (area[j, ] - area[i, ]))
    }
  }
  kept
}

# The centre of gravity of a convex area, or the mean of its corners when it
# is flat
areaCentre <- function(area) {
  if (nrow(area) == 0) {
    return(c(NA_real_, NA_real_))
  }
  # Relative to the first corner, which keeps large coordinates accurate
  x <- area[, 1] - area[1, 1]
  y <- area[, 2] - area[1, 2]
  following <- c(seq_len(nrow(area))[-1], 1)
  cross <- x * y[following] - x[following] * y
  if (abs(sum(cross)) <= 1e-12 * diff(range(x)) * diff(range(y))) {
    return(colMeans(area))
  }
  area[1, ] + c(sum((x + x[following]) * cross), sum((y + y[following]) * cross)) / (3 * sum(cross))
}

# The minimal or the maximal corners of areas, with `extreme` the function min
# or max: the corner that has the extreme value in both features. An area
# without such a corner is left out.
extremeCorners <- function(areas, extreme) {
  found <- lapply(areas, function(area) {
    if (nrow(area) == 0) return(NULL)
    corner <- c(extreme(area[, 1]), extreme(area[, 2]))
    if (any(area[, 1] == corner[1] & area[, 2] == corner[2])) corner
  })
  found <- do.call(rbind, found)
  if (is.null(found)) matrix(numeric(0), 0, 2) else found
}
