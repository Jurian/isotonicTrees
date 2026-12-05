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
#' @param tree A tree returned by [classificationTree()], before it is
#'   relabelled.
#' @return An object of class `isotonicTreeSequence`, a list with the grown
#'   `tree`, `pruneAlpha`, the complexity at which every node of the grown tree
#'   becomes a leaf (`NA` for its leaves), named by node number, and `steps`, a
#'   data frame with one row per tree of the sequence: its complexity `alpha`,
#'   its number of `leaves` and its `error`, the mean absolute error on the
#'   training data.
#' @seealso [pruneTree()], [ict()]
#' @export
pruneSequence <- function(tree) {
  checkTree(tree)
  if (isTRUE(tree$control$relabelled)) {
    stop("pruneSequence() needs a grown tree, before relabel() or ict().", call. = FALSE)
  }
  result <- pruningSequence(tree)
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
  step <- max(which(steps$alpha <= alpha + 1e-12 * max(1, alpha)))
  chosen <- steps$alpha[step]

  tree <- sequence$tree
  nodes <- tree$nodes
  parentRow <- match(nodes$parent, nodes$node)

  # Rows come after their parent, so one pass from the top decides for every
  # node whether it is still part of the tree and which leaf it falls in
  internal <- !nodes$leaf & !(sequence$pruneAlpha <= chosen)
  internal[is.na(internal)] <- FALSE
  kept <- logical(nrow(nodes))
  leafRow <- integer(nrow(nodes))
  for (k in seq_len(nrow(nodes))) {
    p <- parentRow[k]
    if (is.na(p)) {
      kept[k] <- TRUE
    } else {
      kept[k] <- kept[p] && internal[p]
    }
    leafRow[k] <- if (kept[k] && !internal[k]) k else if (is.na(p)) NA_integer_ else leafRow[p]
  }

  # The order on the remaining leaves: every leaf is replaced by its leaf in
  # the pruned tree, since the region of that leaf covers it
  lower <- nodes$node[leafRow[match(tree$leafOrder$lower, nodes$node)]]
  upper <- nodes$node[leafRow[match(tree$leafOrder$upper, nodes$node)]]
  order <- unique(data.frame(lower = lower, upper = upper)[lower != upper, , drop = FALSE])
  row.names(order) <- NULL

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