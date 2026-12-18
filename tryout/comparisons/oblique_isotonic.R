# Compares trees with oblique splits with ordinary trees on rows that were not
# used to grow them, before and after both are made monotone. It repeats the
# comparison of oblique_splits.R with the isotonic step added, on the same
# folds, for 5 rows per feature.
#
# Per fold of a repeated 10-fold cross-validation and per kind of tree:
#
# 1. the tree is grown on the training rows and cut back to the size that
#    5-fold cross-validation on the training rows chooses, as in
#    oblique_splits.R. The isotonic step plays no part in this choice;
# 2. the chosen tree is made monotone with relabel(), which for an oblique
#    tree uses the order of the package: the bounds of the leaves and the rule
#    that the high side of an oblique split never precedes its low side, with
#    every other pair counted as ordered;
# 3. the same grown tree goes through selectTree(), the way of the package:
#    every tree of the pruning sequence is made monotone, in the trees of the
#    10 parts as well, and the size is chosen among those monotone trees;
# 4. in the first repeat the oblique tree of step 2 is also made monotone under the
#    exact order, in which every pair is settled by a linear programme
#    (precedesMargin() of tests/testthat/helper-oblique.R, with lpSolve).
#
# The error is the squared error for a numeric response. With type "classes"
# the response is cut into four classes at its quartiles and the error is the
# absolute difference between the class numbers.
#
# Run on 2026-12-18, 10 repeats. Change in error in percent of the oblique
# against the ordinary tree, before / after both are made monotone; negative
# when the oblique tree is better:
#
#              numbers, size 7    numbers, size 20   classes, size 7    classes, size 20
#   Boston     -12.9 / -17.9      -20.9 / -20.7       -2.2 /  -5.4       -2.8 /  -3.8
#   cpus        -9.5 /  -8.8      -13.1 / -13.1      -20.0 / -19.9      -23.5 / -23.7
#   diamonds    -3.4 /  -0.4      -25.6 / -28.7       -6.0 /  -6.0      -10.4 / -10.2
#   Salaries    -0.1 /  +0.2       -0.1 /  -0.1        0.0 /   0.0        0.0 /   0.0
#   mpg         -0.1 /  +0.1       +1.7 /  +1.7       -0.8 /  -0.4       -1.9 /  -1.9
#   Ames       -26.0 / -32.7      -25.4 / -33.5      -19.6 / -26.6      -20.9 / -26.8
#   Concrete   -12.2 / -11.1      -20.4 / -20.3       -4.9 / -13.2      -10.6 / -15.7
#   Windsor    -21.4 / -18.4      -22.2 / -22.2      -18.2 / -15.7      -18.5 / -17.2
#   Auto        -7.8 /  -7.6      -21.1 / -21.3       +0.7 /  +0.7      -18.3 / -18.2
#   Hitters    -24.0 / -23.2       -7.5 /  -7.2       -3.7 /  -3.3       -2.9 /  -2.9
#   mean       -11.7 / -12.0      -15.5 / -16.5       -7.5 /  -9.0      -11.0 / -12.0
#
# Over the 40 cases the mean is -11.4 before and -12.4 after, and the oblique
# tree is the better one after the isotonic step in 34 of them. The standard
# errors of the changes are 0.5 to 3.6 points; the repeats use the same rows.
#
# Through selectTree(), where the size is chosen among monotone trees, the
# means of the change are -12.3 (numbers, size 7), -16.6 (numbers, size 20),
# -8.3 (classes, size 7) and -11.6 (classes, size 20), -12.2 over the 40
# cases, and the oblique tree is again the better one in 34 of them. Largest
# gains: Ames -26 to -35, cpus with classes -19 to -25, Hitters with numbers at
# size 7 -25, Concrete and Boston with numbers at size 20 -20 and -21. Against
# the isotonic step on the tree that was already chosen, selectTree() lowers
# the error by 0.6 percent for ordinary and 0.4 percent for oblique trees on
# average.
#
# The isotonic step itself, applied to the tree that was already chosen,
# changes the error by +2.8 percent for ordinary and +1.4 percent for oblique
# trees on average. It raises the error clearly on Concrete (+13 to +31
# percent for ordinary, +8 to +23 for oblique trees) and for the ordinary
# trees on Ames (+9 to +11), and is within about 4 percent elsewhere.
#
# The order of the package against the exact order, first repeat, 383 trees
# (the trees of diamonds with more than 8000 pairs are left out, which leaves
# 3 of 10 for numbers at size 7 and none at size 20): the order of the package
# holds more pairs only on diamonds (0.6 to 2.8 percent) and Concrete (0.3 to
# 0.4 percent), 4 trees get other fitted values, and the error changes by at
# most 0.35 percent.
#
# Usage, from the folder of the package, with the package installed from the
# branch `oblique`:
#   Rscript tryout/comparisons/oblique_isotonic.R <data set> [numbers|classes] [minLeafSize] [file for the results]

library(isotonicTrees)
options(isotonicTrees.hints = FALSE, width = 180)
internal <- asNamespace("isotonicTrees")
source("tests/testthat/helper-oblique.R")
source("tryout/comparisons/oblique_sets.R")

arguments <- commandArgs(TRUE)
name <- match.arg(arguments[1], names(sets))
type <- if (length(arguments) >= 2) match.arg(arguments[2], c("numbers", "classes")) else "numbers"
leafSize <- if (length(arguments) >= 3) as.numeric(arguments[3]) else 7
file <- if (length(arguments) >= 4) arguments[4] else NULL
reps <- 10
exactReps <- 1
mostPairs <- 8000

set <- sets[[name]]()
X <- set$X
monotone <- set$monotone
n <- nrow(X)
y <- set$y
if (type == "classes") {
  y <- cut(y, unique(quantile(y, 0:4 / 4)), include.lowest = TRUE)
  levels(y) <- paste0("c", seq_len(nlevels(y)))
}
scale <- featureScales(X)
named <- stats::setNames(monotone, names(X))

grow <- function(X, y, oblique) {
  if (oblique) {
    internal$growOblique(X, y, monotone, leafSize, 5)
  } else if (is.factor(y)) {
    classificationTree(X, y, monotone, leafSize)
  } else {
    regressionTree(X, y, monotone, leafSize)
  }
}

# The error of a tree on the rows of X, summed
errorOf <- function(tree, X, y) {
  at <- match(predict(tree, X, type = "node"), tree$nodes$node)
  if (is.factor(y)) sum(abs(as.integer(tree$nodes$label)[at] - as.integer(y))) else sum((tree$nodes$value[at] - y)^2)
}

# The errors on the rows of X of the trees of a pruning sequence, one per complexity in alpha
errors <- function(tree, pruneAlpha, X, y, alpha) {
  nodes <- tree$nodes
  at <- match(predict(tree, X, type = "node"), nodes$node)
  parentRow <- match(nodes$parent, nodes$node)
  rank <- if (is.factor(y)) as.integer(nodes$label) else nodes$value
  vapply(alpha, function(a) {
    split <- !nodes$leaf & !(pruneAlpha <= a)
    split[is.na(split)] <- FALSE
    end <- rank[internal$prunedRows(parentRow, split)$leafRow[at]]
    if (is.factor(y)) sum(abs(end - as.integer(y))) else sum((end - y)^2)
  }, numeric(1))
}

# The step of the pruning sequence with the lowest 5-fold cross-validated error, the smallest tree in case of ties
selectStep <- function(alpha, X, y, oblique, part) {
  steps <- length(alpha)
  at <- sqrt(alpha) * sqrt(c(alpha[-1], Inf))
  at[steps] <- Inf
  total <- numeric(steps)
  for (v in unique(part)) {
    tree <- grow(X[part != v, , drop = FALSE], y[part != v], oblique)
    total <- total + errors(tree, pruneSequence(tree)$pruneAlpha, X[part == v, , drop = FALSE], y[part == v], at)
  }
  max(which(total <= min(total) * (1 + 1e-12)))
}

# The pairs of the order of the package that a linear programme confirms
exactOrder <- function(tree) {
  quick <- leafOrder(tree)
  regions <- leafRegions(tree)
  confirmed <- vapply(seq_len(nrow(quick)), function(k) {
    a <- regions[[as.character(quick$lower[k])]]
    b <- regions[[as.character(quick$upper[k])]]
    (length(a$sums) == 0 && length(b$sums) == 0) || precedesMargin(a, b, named, scale) > 1e-9
  }, logical(1))
  quick[confirmed, , drop = FALSE]
}

kinds <- c(ordinary = FALSE, oblique = TRUE)
columns <- c("ordinary", "ordinaryIsotonic", "oblique", "obliqueIsotonic", "ordinaryPackage", "obliquePackage")
perRep <- matrix(0, reps, length(columns), dimnames = list(NULL, columns))
shape <- NULL
exact <- NULL
for (rep in seq_len(reps)) {
  set.seed(2000 + rep)
  fold <- sample(rep_len(1:10, n))
  for (v in 1:10) {
    out <- fold == v
    trainX <- X[!out, , drop = FALSE]
    trainY <- y[!out]
    set.seed(3000 + 10 * rep + v)
    part <- sample(rep_len(1:5, sum(!out)))
    for (kind in names(kinds)) {
      tree <- grow(trainX, trainY, kinds[[kind]])
      sequence <- pruneSequence(tree)
      chosen <- pruneTree(sequence, sequence$steps$alpha[selectStep(sequence$steps$alpha, trainX, trainY, kinds[[kind]], part)])
      isotonic <- relabel(chosen)
      before <- errorOf(chosen, X[out, , drop = FALSE], y[out])
      after <- errorOf(isotonic, X[out, , drop = FALSE], y[out])
      perRep[rep, kind] <- perRep[rep, kind] + before / n
      perRep[rep, paste0(kind, "Isotonic")] <- perRep[rep, paste0(kind, "Isotonic")] + after / n

      # The way of the package: every tree of the sequence is made monotone before the size is chosen
      set.seed(5000 + 10 * rep + v)
      selected <- selectTree(sequence, trainX, trainY)
      perRep[rep, paste0(kind, "Package")] <- perRep[rep, paste0(kind, "Package")] + errorOf(selected, X[out, , drop = FALSE], y[out]) / n

      rank <- function(tree) if (is.factor(y)) as.integer(tree$nodes$label) else tree$nodes$value
      violations <- monotoneViolations(chosen)
      shape <- rbind(shape, data.frame(
        kind = kind, leaves = sum(chosen$nodes$leaf), packageLeaves = sum(selected$nodes$leaf), pairs = nrow(leafOrder(chosen)), violating = nrow(violations),
        leavesChanged = sum(chosen$nodes$leaf & rank(chosen) != rank(isotonic))))

      # The exact order is left out for a tree with very many pairs, which would take minutes
      if (kind == "oblique" && rep <= exactReps && nrow(leafOrder(chosen)) <= mostPairs) {
        started <- proc.time()[["elapsed"]]
        order <- exactOrder(chosen)
        withExact <- chosen
        # relabel() works from the pairs that the tree object keeps
        withExact$leafOrder <- order
        isotonicExact <- relabel(withExact)
        exact <- rbind(exact, data.frame(
          quickPairs = nrow(leafOrder(chosen)), exactPairs = nrow(order), quickError = after,
          exactError = errorOf(isotonicExact, X[out, , drop = FALSE], y[out]), rows = sum(out),
          leavesThatDiffer = sum(chosen$nodes$leaf & rank(isotonic) != rank(isotonicExact)),
          seconds = proc.time()[["elapsed"]] - started))
      }
    }
  }
}

result <- list(name = name, type = type, leafSize = leafSize, n = n, perRep = perRep, shape = shape, exact = exact)
if (!is.null(file)) saveRDS(result, file)

cat(sprintf("%s, %s, n %d, minLeafSize %d, %d x 10-fold\n\n", name, type, n, leafSize, reps))
cat("Mean error on left-out rows, and the change in percent against the ordinary tree in the same state (mean over the repeats, with its standard error)\n")
change <- 100 * (perRep / perRep[, c("ordinary", "ordinaryIsotonic", "ordinary", "ordinaryIsotonic", "ordinaryPackage", "ordinaryPackage")] - 1)
print(round(rbind(error = colMeans(perRep), change = colMeans(change), se = apply(change, 2, sd) / sqrt(reps)), 4))
cat("\nChange in percent that the isotonic step brings to each kind\n")
step <- 100 * (perRep[, c("ordinaryIsotonic", "obliqueIsotonic")] / perRep[, c("ordinary", "oblique")] - 1)
print(round(rbind(change = colMeans(step), se = apply(step, 2, sd) / sqrt(reps)), 2))
cat("\nThe chosen trees: leaves, leaves of the tree that the package selects, pairs in the order, violating pairs, leaves that the isotonic step changes (means per tree)\n")
print(round(apply(shape[-1], 2, function(column) tapply(column, shape$kind, mean)), 2))
cat("\nFirst repeat, oblique trees: the order of the package against the exact order\n")
if (is.null(exact)) cat("left out: every tree has more than", mostPairs, "pairs\n") else print(round(c(quickPairs = sum(exact$quickPairs), exactPairs = sum(exact$exactPairs), surplusPercent = 100 * (sum(exact$quickPairs) / sum(exact$exactPairs) - 1),
  quickError = sum(exact$quickError) / sum(exact$rows), exactError = sum(exact$exactError) / sum(exact$rows),
  changePercent = 100 * (sum(exact$quickError) / sum(exact$exactError) - 1), treesThatDiffer = sum(exact$leavesThatDiffer > 0), trees = nrow(exact),
  seconds = sum(exact$seconds)), 4))
