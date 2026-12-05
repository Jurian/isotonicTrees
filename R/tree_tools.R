#' The order on the leaves of a tree
#'
#' A leaf precedes another leaf when it contains points that are smaller than
#' some points in the other leaf. For the monotone features this is the case
#' when the minimal element (lower corner) of the first leaf lies strictly below
#' the maximal element (upper corner) of the second leaf in every feature. The
#' two leaves must also overlap in every feature that is not monotone.
#'
#' A monotone tree gives the first leaf of every pair a label that is at most
#' the label of the second leaf.
#'
#' @param tree A tree returned by [classificationTree()].
#' @return A data frame with the columns `lower` and `upper`. Each row holds the
#'   node numbers of a pair of leaves in which `lower` precedes `upper`.
#' @export
leafOrder <- function(tree) {
  order <- attr(tree, "leafOrder")
  if (is.null(order)) {
    stop("The tree carries no leaf order. Pass the complete result of classificationTree().")
  }
  order
}

#' The leaf pairs that violate monotonicity
#'
#' Selects the pairs from [leafOrder()] in which the first leaf has a higher
#' label than the second leaf. A tree is monotone when there are no such pairs.
#'
#' @param tree A tree returned by [classificationTree()].
#' @return A data frame with one row per violating pair. `lower` and `upper`
#'   are the node numbers, `lowerLabel` and `upperLabel` are the labels of the
#'   two leaves.
#' @export
monotoneViolations <- function(tree) {
  order <- leafOrder(tree)
  lowerLabel <- tree$label[match(order$lower, tree$node)]
  upperLabel <- tree$label[match(order$upper, tree$node)]
  violating <- as.integer(lowerLabel) > as.integer(upperLabel)

  data.frame(
    lower = order$lower[violating],
    upper = order$upper[violating],
    lowerLabel = lowerLabel[violating],
    upperLabel = upperLabel[violating]
  )
}

#' Draw a tree on two features as a partition of the scatterplot
#'
#' Every leaf of a tree on two features is a rectangle. This function draws the
#' observations, the rectangles of the leaves and the label of every leaf.
#'
#' @param tree A tree returned by [classificationTree()] that was grown on
#'   exactly two numeric features.
#' @param X The data frame with the two features the tree was grown on.
#' @param y The factor with the class labels the tree was grown on.
#' @param corners Whether to mark the corner elements of every leaf: a filled
#'   circle for the minimal element and an open circle for the maximal element.
#'   Corners that lie at infinity are drawn on the edge of the plot.
#' @param violations Whether to draw an arrow for every pair of leaves that
#'   violates monotonicity. The arrow runs from the minimal element of the leaf
#'   with the higher label to the maximal element of the leaf with the lower
#'   label.
#' @param main The title of the plot.
#' @return The tree, invisibly.
#' @importFrom graphics arrows legend par plot points rect strheight strwidth text
#' @importFrom grDevices recordGraphics
#' @export
plotPartition <- function(tree, X, y, corners = FALSE, violations = FALSE, main = "Leaves of the tree") {

  if (ncol(X) != 2 || !all(vapply(X, is.numeric, logical(1)))) {
    stop("plotPartition() needs a tree on exactly two numeric features.")
  }

  features <- names(X)
  classes <- levels(y)
  palette <- c("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
  colours <- rep_len(palette, length(classes))
  symbols <- rep_len(c(15, 16, 17, 18, 4, 3, 8, 1), length(classes))

  # Plot limits: the range of the data plus a small margin
  limits <- lapply(X, function(x) range(x) + c(-1, 1) * 0.04 * diff(range(x)))

  old <- par(mar = c(4.2, 4.2, 3, 9), xpd = FALSE)
  on.exit(par(old))

  plot(NA, xlim = limits[[1]], ylim = limits[[2]], xaxs = "i", yaxs = "i",
       xlab = features[1], ylab = features[2], main = main, las = 1, bty = "n",
       col.axis = "#666666", col.lab = "#666666")
  points(X[[1]], X[[2]], pch = symbols[as.integer(y)], col = colours[as.integer(y)], cex = 0.9)

  # The leaves, with bounds at infinity clipped to the plot limits
  leaves <- tree[tree$leaf, ]
  clip <- function(values, limit) pmin(pmax(values, limit[1]), limit[2])
  x0 <- clip(leaves[[paste0(features[1], "_min")]], limits[[1]])
  x1 <- clip(leaves[[paste0(features[1], "_max")]], limits[[1]])
  y0 <- clip(leaves[[paste0(features[2], "_min")]], limits[[2]])
  y1 <- clip(leaves[[paste0(features[2], "_max")]], limits[[2]])

  par(xpd = NA)
  rect(x0, y0, x1, y1, border = "#191919", lwd = 1.5)

  anyViolation <- FALSE
  if (violations) {
    pairs <- monotoneViolations(tree)
    from <- match(pairs$lower, leaves$node)
    to <- match(pairs$upper, leaves$node)
    anyViolation <- nrow(pairs) > 0
    if (anyViolation) {
      arrows(x0[from], y0[from], x1[to], y1[to], col = "#dc3c3d", lwd = 2, length = 0.12)
    }
  }

  if (corners) {
    points(x0, y0, pch = 21, bg = "#191919", col = "#ffffff", cex = 1.5)
    points(x1, y1, pch = 21, bg = "#ffffff", col = "#191919", cex = 1.5, lwd = 1.5)
  }

  # Leaf labels in the centre of every leaf, on a thin white halo. The halo is
  # the label itself drawn in white at small offsets, so it stays as tight
  # around the text when the plot is resized.
  labels <- paste0(leaves$node, ": ", leaves$label)
  cx <- (x0 + x1) / 2
  cy <- (y0 + y1) / 2
  dx <- strwidth("o", cex = 0.85) * 0.18
  dy <- strheight("o", cex = 0.85) * 0.18
  for (angle in seq(0, 2 * pi, length.out = 9)[-9]) {
    text(cx + cos(angle) * dx, cy + sin(angle) * dy, labels, cex = 0.85, col = "#ffffff", font = 2)
  }
  text(cx, cy, labels, cex = 0.85, col = "#191919", font = 2)

  entries <- classes
  entryPch <- symbols
  entryCol <- colours
  entryBg <- rep(NA, length(classes))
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
      legend(left, limits[[2]][2], legend = entries, pch = entryPch, col = entryCol, pt.bg = entryBg,
             bty = "n", cex = 0.85, text.col = "#666666", xpd = NA)
      if (anyViolation) {
        legend(left, limits[[2]][1] + 0.25 * diff(limits[[2]]), legend = "violating pair", lty = 1, lwd = 2,
               col = "#dc3c3d", bty = "n", cex = 0.85, text.col = "#666666", xpd = NA)
      }
    },
    list(limits = limits, entries = entries, entryPch = entryPch, entryCol = entryCol, entryBg = entryBg,
         anyViolation = anyViolation),
    getNamespace("graphics")
  )

  invisible(tree)
}
