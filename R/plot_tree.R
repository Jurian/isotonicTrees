#' Draw a tree
#'
#' Draws the tree as a diagram with the root at the top. Every leaf is a box
#' with its node number, its label and its number of observations, tinted with
#' the colour of its label. A leaf whose label was changed by [relabel()] or
#' [ict()] also shows the label it had after growing. An internal node is a
#' grey box with its node number, its number of observations and its split.
#' It shows no label, since only the leaves predict. The observations for
#' which the split condition holds go to the left child. A split on a weighted
#' sum of two features shows the sum. A sum of more features is too long for
#' its box, which then gives their number, and
#' [print()][print.isotonicTree] shows the sum itself next to the number of
#' the node.
#'
#' The size of the text follows the size of the plot, so a large tree becomes
#' readable when the plot is enlarged.
#'
#' A leaf of a regression tree shows its fitted value in the place of a label
#' and is tinted on a scale from light for the lowest leaf value to dark for
#' the highest. The legend gives a few values along that scale.
#'
#' A leaf of a tree for quantiles shows the quantile of its main level. With
#' several levels it also shows the lowest and the highest level, and a panel
#' below the diagram draws the quantiles of every leaf on one scale: a line
#' from its lowest to its highest level, a dash at every level between and a
#' point at the main level, under the leaf that they belong to. The quantiles
#' are the calibrated ones for a tree that was calibrated.
#'
#' A tree on exactly two numeric features can also be drawn as a partition of
#' the scatterplot of its data, with `type = "partition"`. The tree does not
#' store the data it was grown on, so `X` and `y` have to be passed. That plot
#' is made by [plotPartition()].
#'
#' A tree whose size was selected by cross-validation ([isotonicTree()] with
#' `prune = "cv"`, or [selectTree()]) can be drawn as its selection, with
#' `type = "pruning"`: the cross-validated error of every step of the pruning
#' sequence with bars of one standard error, the training error of the ICT
#' version of every step, and the selected step. The lower axis gives the
#' number of leaves of the pruned tree of each step, the upper axis the number
#' of leaves after ICT.
#'
#' @param x A tree returned by [isotonicTree()], [classificationTree()],
#'   [regressionTree()] or one of the functions that work on those trees.
#' @param type `"tree"` draws the diagram, `"partition"` draws the leaves as
#'   rectangles over the data, `"pruning"` draws the cross-validated error
#'   along the pruning sequence.
#' @param X,y The data for `type = "partition"`: a data frame that holds the
#'   two features of the tree, and the factor with the class labels or, for a
#'   regression tree, the numeric response.
#' @param violations Whether to mark the leaves that take part in a pair that
#'   violates monotonicity, together with the number of violating pairs each
#'   of them takes part in. The diagram gives such a leaf a red border and
#'   shows the number on its corner. The partition hatches the leaf in red and
#'   shows the number in brackets. See [monotoneViolations()] for the pairs
#'   themselves.
#' @param main The title of the plot. By default it says what kind of tree
#'   this is: an isotonic classification tree after [ict()], a relabelled one
#'   after [relabel()], and otherwise whether the tree is monotone.
#' @param ... Further arguments for [plotPartition()] when
#'   `type = "partition"`, such as `corners`. Not used for the diagram.
#' @return The tree, invisibly.
#' @importFrom graphics abline axis lines mtext points rect segments text title
#' @importFrom grDevices col2rgb colorRamp rgb
#' @examples
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' data <- data.frame(trees[c("Girth", "Height")], volume = volume)
#' set.seed(1)
#' tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)
#' plot(tree)
#' plot(tree, type = "partition", X = data, y = data$volume)
#'
#' # A regression tree shows the fitted value of every leaf
#' volumeTree <- isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3, prune = "none")
#' plot(volumeTree)
#' plot(volumeTree, type = "partition", X = trees, y = trees$Volume)
#' @export
plot.isotonicTree <- function(x, type = c("tree", "partition", "pruning"), X = NULL, y = NULL, violations = TRUE,
                              main = NULL, ...) {

  type <- match.arg(type)
  checkTree(x)
  regression <- treeType(x) == "regression"

  if (type == "partition") {
    if (is.null(X) || is.null(y)) {
      stop("The partition is drawn over the data: plot(tree, type = \"partition\", X = X, y = y).")
    }
    plotPartition(x, X, y, violations = violations, main = main, ...)
    return(invisible(x))
  }
  if (type == "pruning") {
    if (is.null(x$control$prune)) {
      stop("The tree was not selected by cross-validation, so it has no pruning results to draw.", call. = FALSE)
    }
    plotPruning(x, if (is.null(main)) "Pruning sequence" else main)
    return(invisible(x))
  }
  if (is.null(main)) main <- treeTitle(x)

  nodes <- x$nodes
  layout <- treeLayout(nodes)
  px <- layout$x
  py <- -layout$depth
  internal <- !nodes$leaf
  nLeaves <- sum(nodes$leaf)

  # Leaves whose label differs from the label they had after growing. In a
  # regression tree the fitted value is the label. The quantile of a tree for
  # quantiles is compared as it was before any calibration.
  current <- if (regression) nodes$value else nodes$label
  grown <- if (regression) nodes$grownValue else nodes$grownLabel
  levelColumns <- quantileColumns(x)
  if (!is.null(levelColumns)) {
    mainColumn <- mainQuantileColumn(x)
    fitted <- nodes[[paste0("fit_", mainColumn)]]
    if (!is.null(fitted)) current <- fitted
    grown <- nodes[[paste0("grown_", mainColumn)]]
  }
  relabelled <- nodes$leaf & !is.null(grown)
  if (any(relabelled)) {
    relabelled <- relabelled & current != grown
  }

  # A tree for several levels shows the range of the levels of a leaf in the
  # place of its value after growing, and all levels in a panel below
  severalLevels <- length(levelColumns) > 1
  ranged <- nodes$leaf & severalLevels
  if (severalLevels) relabelled <- rep(FALSE, nrow(nodes))

  # A leaf is one unit wide. The centres of an internal node and any other
  # node on its level lie at least 1.5 units apart, so its box can be wider.
  # Internal nodes and leaves with a third line of text are higher.
  threeLines <- internal | relabelled | ranged
  halfWidth <- ifelse(internal, 0.9, 0.45)
  halfHeight <- ifelse(threeLines, 0.36, 0.26)
  lineStep <- 0.2

  # A leaf is tinted with the colour of its class, or with the colour of its
  # value on a scale over the values of the leaves
  neutral <- "#eeeeee"
  if (regression) {
    limits <- range(nodes$value[nodes$leaf])
    fill <- ifelse(internal, neutral, tint(valueColours(nodes$value, limits), 0.45))
  } else {
    colours <- classColours(length(x$classes))
    fill <- ifelse(internal, neutral, tint(colours)[as.integer(nodes$label)])
  }

  # The number of violating pairs that every node takes part in
  pairCount <- integer(nrow(nodes))
  if (violations) {
    pairCount <- violationCounts(x)
  }
  marked <- pairCount > 0

  # The panel with the quantiles of the leaves lies below the diagram, in the
  # same coordinates
  panelTop <- min(py) - 1.15
  panelBottom <- panelTop - 2.4
  lowest <- if (severalLevels) panelBottom - 0.45 else min(py) - 0.6

  old <- par(mar = c(1, if (severalLevels) 4.5 else 1, 3, 9), xpd = NA)
  on.exit(par(old))

  plot(NA, xlim = c(0.5, nLeaves + 0.5), ylim = c(lowest, 0.6), xaxs = "i", yaxs = "i",
       axes = FALSE, xlab = "", ylab = "", main = main)

  if (severalLevels) {
    drawQuantilePanel(x, px, py - halfHeight, panelTop, panelBottom, valueColours(nodes$value, limits))
  }

  # Branches: down from the parent, across to the child and down to it
  child <- which(!is.na(nodes$parent))
  parent <- match(nodes$parent[child], nodes$node)
  bend <- py[parent] - 0.5
  if (length(child) > 0) {
    segments(px[parent], py[parent], px[parent], bend, col = "#666666")
    segments(px[parent], bend, px[child], bend, col = "#666666")
    segments(px[child], bend, px[child], py[child], col = "#666666")
  }

  rect(px - halfWidth, py - halfHeight, px + halfWidth, py + halfHeight, col = fill,
       border = ifelse(marked, "#dc3c3d", "#191919"), lwd = ifelse(marked, 3, 1))

  # The lines of text of every node. The first line holds the node number and,
  # for a leaf, its label. An internal node has a third line with its split, a
  # relabelled leaf one with the label it had after growing.
  shown <- if (regression) formatValues(nodes$value) else as.character(nodes$label)
  labelText <- ifelse(internal, paste("node", nodes$node), paste0(nodes$node, ": ", shown))
  sizeText <- paste("n =", nodes$n)
  ruleText <- splitText(x)
  if (any(relabelled)) {
    before <- if (regression) formatValues(grown[relabelled]) else as.character(grown[relabelled])
    ruleText[relabelled] <- paste("was", before)
  }
  if (severalLevels) {
    ruleText[ranged] <- paste(formatValues(nodes[[levelColumns[1]]][ranged]), "to",
                              formatValues(nodes[[levelColumns[length(levelColumns)]]][ranged]))
  }
  labelY <- py + ifelse(threeLines, lineStep, lineStep / 2)
  sizeY <- py - ifelse(threeLines, 0, lineStep / 2)
  ruleY <- py - lineStep

  root <- which(is.na(nodes$parent))
  rootChildren <- match(c(nodes$left[root], nodes$right[root]), nodes$node)

  # The legend names the classes, or a few values along the scale of the
  # leaf values, from high to low
  if (regression) {
    key <- valueKey(limits)
    entries <- formatValues(key)
    entryBg <- tint(valueColours(key, limits), 0.45)
  } else {
    entries <- x$classes
    entryBg <- tint(colours)
  }
  entryCol <- rep("#191919", length(entries))
  entryLwd <- rep(1, length(entries))
  if (any(internal)) {
    entries <- c(entries, "split")
    entryBg <- c(entryBg, neutral)
    entryCol <- c(entryCol, "#191919")
    entryLwd <- c(entryLwd, 1)
  }
  # A marked leaf carries its number of violating pairs on its upper right corner
  badgeX <- (px + halfWidth)[marked]
  badgeY <- (py + halfHeight)[marked]
  badgeText <- as.character(pairCount[marked])

  if (any(marked)) {
    entries <- c(entries, "violations (count)")
    entryBg <- c(entryBg, "#ffffff")
    entryCol <- c(entryCol, "#dc3c3d")
    entryLwd <- c(entryLwd, 3)
  }

  # The text has to fit its box, and the size of a box on the device changes
  # with the size of the plot. The code is therefore recorded and runs again
  # on every redraw, as for the legend, which is laid out in axis units.
  recordGraphics(
    {
      texts <- c(labelText, sizeText, ruleText[threeLines])
      room <- 1.84 * c(halfWidth, halfWidth, halfWidth[threeLines])
      fitWidth <- min(room / strwidth(texts, cex = 1, font = 2))
      fitHeight <- 0.8 * lineStep / abs(strheight("Mg", cex = 1))
      cex <- min(1, fitWidth, fitHeight)

      text(px, labelY, labelText, cex = cex, font = 2, col = "#191919")
      text(px, sizeY, sizeText, cex = cex, col = "#191919")
      if (length(badgeText) > 0) {
        points(badgeX, badgeY, pch = 21, bg = "#dc3c3d", col = "#ffffff", cex = 3 * max(cex, 0.6))
        text(badgeX, badgeY, badgeText, cex = 0.85 * max(cex, 0.6), font = 2, col = "#ffffff")
      }

      # The label after growing of every relabelled leaf
      if (any(relabelled)) {
        text(px[relabelled], ruleY[relabelled], ruleText[relabelled], cex = cex, font = 3, col = "#191919")
      }

      # The lowest and the highest level of every leaf of a tree for several levels
      if (any(ranged)) {
        text(px[ranged], ruleY[ranged], ruleText[ranged], cex = cex, col = "#191919")
      }

      # The split of every internal node. Its condition holds on the left branch.
      if (any(internal)) {
        text(px[internal], ruleY[internal], ruleText[internal], cex = cex, col = "#191919")
        text(px[rootChildren], py[root] - 0.5, c("yes", "no"), pos = c(2, 4), offset = 0.3, cex = max(cex, 0.6),
             col = "#666666")
      }

      legend(nLeaves + 0.5 + 1.5 * strwidth("M"), 0.6, legend = entries, pch = 22, pt.bg = entryBg,
             col = entryCol, pt.lwd = entryLwd, pt.cex = 1.6, bty = "n", cex = 0.85, text.col = "#666666", xpd = NA)
    },
    list(px = px, py = py, internal = internal, relabelled = relabelled, ranged = ranged, threeLines = threeLines,
         halfWidth = halfWidth, lineStep = lineStep, labelText = labelText,
         sizeText = sizeText, ruleText = ruleText, labelY = labelY, sizeY = sizeY, ruleY = ruleY, root = root,
         rootChildren = rootChildren, nLeaves = nLeaves, badgeX = badgeX, badgeY = badgeY, badgeText = badgeText,
         entries = entries, entryBg = entryBg, entryCol = entryCol,
         entryLwd = entryLwd),
    getNamespace("graphics")
  )

  invisible(x)
}

# Draws the quantiles of the leaves of a tree for several levels below its
# diagram, on one scale: per leaf a line from its lowest to its highest level,
# a dash at every level between and a point at the main level. `x` holds the
# horizontal position of every node and `boxBottom` the lower edge of its box,
# from which a guide runs down to the panel. `top` and `bottom` bound the
# panel, and `colours` holds the colour of the main level of every node.
drawQuantilePanel <- function(tree, x, boxBottom, top, bottom, colours) {
  nodes <- tree$nodes
  columns <- quantileColumns(tree)
  main <- match(mainQuantileColumn(tree), columns)
  leaf <- which(nodes$leaf)
  values <- as.matrix(nodes[leaf, columns, drop = FALSE])
  ink <- "#191919"
  quiet <- "#666666"

  # The scale of the panel, with round values inside it
  limits <- range(values)
  if (limits[1] == limits[2]) limits <- limits + c(-0.5, 0.5)
  ticks <- pretty(limits, 4)
  ticks <- ticks[ticks >= limits[1] & ticks <= limits[2]]
  height <- function(value) bottom + (value - limits[1]) / (limits[2] - limits[1]) * (top - bottom)
  left <- 0.5
  right <- length(leaf) + 0.5

  segments(left, height(ticks), right, height(ticks), col = "#eeeeee")
  segments(x[leaf], boxBottom[leaf], x[leaf], top + 0.5, col = "#dddddd", lty = 3)
  segments(left, bottom, left, top, col = quiet)
  segments(left, height(ticks), left - 0.08, height(ticks), col = quiet)
  text(left - 0.12, height(ticks), formatValues(ticks), adj = c(1, 0.5), cex = 0.8, col = quiet)

  # The marks stay narrow, also when the tree has few leaves
  half <- 0.16
  last <- length(columns)
  segments(x[leaf], height(values[, 1]), x[leaf], height(values[, last]), col = quiet, lwd = 2, lend = 1)
  for (j in setdiff(seq_len(last), main)) {
    segments(x[leaf] - half, height(values[, j]), x[leaf] + half, height(values[, j]), col = quiet, lwd = 2, lend = 1)
  }
  points(x[leaf], height(values[, main]), pch = 21, bg = colours[leaf], col = "#ffffff", cex = 1.5, lwd = 1.5)

  text(x[leaf], bottom - 0.22, nodes$node[leaf], cex = 0.7, col = quiet)
  described <- paste0("Quantiles of the leaves", if (isTRUE(tree$control$prune$calibrated)) ", calibrated" else "", ": ",
                      columns[1], " to ", columns[last], ", point at ", columns[main])
  text(left, top + 0.3, described, adj = c(0, 0.5), cex = 0.85, col = quiet)
  invisible(NULL)
}

# The position of every node in the diagram: the leaves from left to right at
# 1, 2, 3 and so on, every internal node halfway between its two children,
# and the depth of every node, with the root at depth 0.
treeLayout <- function(nodes) {
  leftRow <- match(nodes$left, nodes$node)
  rightRow <- match(nodes$right, nodes$node)
  position <- numeric(nrow(nodes))
  depth <- integer(nrow(nodes))
  placed <- 0

  place <- function(row, level) {
    depth[row] <<- level
    if (nodes$leaf[row]) {
      placed <<- placed + 1
      position[row] <<- placed
    } else {
      place(leftRow[row], level + 1L)
      place(rightRow[row], level + 1L)
      position[row] <<- (position[leftRow[row]] + position[rightRow[row]]) / 2
    }
  }
  place(which(is.na(nodes$parent)), 0L)

  list(x = position, depth = depth)
}

# The split of every internal node as text, in the form of the condition that
# sends an observation to the left child. Leaves get NA.
splitText <- function(tree) {
  nodes <- tree$nodes
  rule <- rep(NA_character_, nrow(nodes))

  for (row in which(!nodes$leaf)) {
    weights <- nodes$splitWeights[[row]]
    if (!is.null(weights)) {
      # A sum of many features does not fit in the box of a node
      sum <- if (length(weights) <= 2) weightedSum(weights) else paste("sum of", length(weights), "features")
      rule[row] <- paste(sum, "<", format(nodes$splitValue[row], digits = 4))
      next
    }
    feature <- nodes$splitVar[row]
    info <- tree$features[[feature]]
    value <- nodes$splitValue[row]

    rule[row] <- if (!is.na(nodes$splitLevels[row])) {
      paste0(feature, " in {", nodes$splitLevels[row], "}")
    } else if (info$type %in% c("factor", "ordered")) {
      # An ordered factor is split between two neighbouring levels
      paste0(feature, " <= ", info$levels[floor(value)])
    } else if (info$type == "logical") {
      paste0(feature, " is FALSE")
    } else {
      paste0(feature, " < ", format(value, digits = 4))
    }
  }

  rule
}

# The colours of the classes, in the order of the classes. The palette is
# repeated when there are more classes than colours.
classColours <- function(nClasses) {
  palette <- c("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
  rep_len(palette, nClasses)
}

# The colours of numeric values on a scale of one hue from light to dark,
# with the lower limit lightest. The hue is the first colour of the classes.
# When the limits coincide, every value gets the middle of the scale.
valueColours <- function(values, limits) {
  steps <- c("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
             "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
  width <- limits[2] - limits[1]
  share <- if (width > 0) (values - limits[1]) / width else rep(0.5, length(values))
  rgb(colorRamp(steps)(pmin(pmax(share, 0), 1)), maxColorValue = 255)
}

# A few round values between two limits for the legend of a value scale, from
# high to low. When no two round values fit, the limits themselves are used.
valueKey <- function(limits) {
  key <- pretty(limits, 4)
  key <- key[key >= limits[1] & key <= limits[2]]
  if (length(key) < 2) key <- unique(limits)
  rev(key)
}

# Numeric values as text with four significant digits, each formatted on its
# own and without scientific notation. A value of five or more digits before
# the decimal point is shown as a whole number.
formatValues <- function(values) {
  trimws(formatC(values, digits = 4, format = "fg"))
}

# Lighter versions of colours, for filling an area that carries text. `share`
# is the share of the colour that is kept, the rest is white.
tint <- function(colours, share = 0.3) {
  channels <- col2rgb(colours)
  rgb(t(255 - share * (255 - channels)), maxColorValue = 255)
}

# Draws the cross-validated error and the training error of every step of the
# pruning sequence of a tree selected by cross-validation, with the selected
# step marked.
plotPruning <- function(tree, main) {
  selection <- tree$control$prune
  table <- selection$table
  cvColour <- "#257de0"
  trainColour <- "#f47230"
  textColour <- "#191919"
  quietColour <- "#666666"

  lower <- table$cvError - table$cvSE
  upper <- table$cvError + table$cvSE
  limits <- range(0, upper, table$error)

  old <- par(mar = c(4.5, 4.5, 5, 9), xpd = FALSE)
  on.exit(par(old))
  plot(NA, xlim = range(table$leaves) + c(-0.5, 0.5), ylim = limits, xlab = "Leaves before ICT",
       ylab = if (!is.null(tree$quantiles)) "Mean pinball loss" else if (treeType(tree) == "regression") "Mean squared error" else "Mean absolute error", main = "", axes = FALSE, col.lab = quietColour)
  title(main, line = 3.2)
  axis(1, at = table$leaves, col = quietColour, col.axis = quietColour, las = 1)
  axis(2, col = quietColour, col.axis = quietColour, las = 1)
  axis(3, at = table$leaves, labels = table$ictLeaves, col = quietColour, col.axis = quietColour, las = 1)
  # mtext() does not scale its text with the size of the plot by itself
  mtext("Leaves after ICT", side = 3, line = 2, col = quietColour, cex = 0.9 * par("cex"))
  abline(h = pretty(limits), col = "#eeeeee")

  # With the one-standard-error rule, the threshold that the selected step meets
  if (selection$se > 0) {
    best <- min(table$cvError)
    bestRow <- max(which(table$cvError == best))
    abline(h = best + selection$se * table$cvSE[bestRow], col = quietColour, lty = 3)
  }

  segments(table$leaves, lower, table$leaves, upper, col = cvColour, lwd = 1.5)
  lines(table$leaves, table$error, col = trainColour, lwd = 2, lty = 2)
  points(table$leaves, table$error, pch = 22, bg = "#ffffff", col = trainColour, cex = 1.3, lwd = 2)
  lines(table$leaves, table$cvError, col = cvColour, lwd = 2)
  points(table$leaves, table$cvError, pch = 21, bg = cvColour, col = "#ffffff", cex = 1.5, lwd = 1.5)

  chosen <- which(table$selected)
  points(table$leaves[chosen], table$cvError[chosen], pch = 21, col = textColour, cex = 2.8, lwd = 2)
  text(table$leaves[chosen], upper[chosen], "selected", pos = 3, offset = 0.6, col = textColour, cex = 0.85)

  entries <- c("cross-validated", "training (after ICT)")
  pch <- c(21, 22)
  ltys <- c(1, 2)
  colours <- c(cvColour, trainColour)
  backgrounds <- c(cvColour, "#ffffff")
  if (selection$se > 0) {
    entries <- c(entries, paste(selection$se, "SE threshold"))
    pch <- c(pch, NA)
    ltys <- c(ltys, 3)
    colours <- c(colours, quietColour)
    backgrounds <- c(backgrounds, NA)
  }
  recordGraphics(
    legend(par("usr")[2] + 0.5 * strwidth("M"), par("usr")[4], legend = entries, pch = pch, lty = ltys,
           col = colours, pt.bg = backgrounds, lwd = 2, bty = "n", cex = 0.85, text.col = quietColour, xpd = NA),
    list(entries = entries, pch = pch, ltys = ltys, colours = colours, backgrounds = backgrounds,
         quietColour = quietColour),
    getNamespace("graphics")
  )
  invisible(tree)
}
