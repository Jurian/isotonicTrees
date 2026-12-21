# Compares trees for quantiles with and without oblique splits on rows that were
# not used to grow them, on the ten data sets of oblique_sets.R. The levels are
# 0.1, 0.5 and 0.9. Both kinds of tree are made by isotonicTree() with its
# defaults: every tree of the pruning sequence is made monotone, the size is
# chosen by 10-fold cross-validation and the quantiles are calibrated by
# spread. They see the same folds of a repeated 10-fold cross-validation, and
# the same parts of the inner one.
#
# Reported per split criterion and minLeafSize: the pinball loss on the
# left-out rows averaged over the levels, the change of it in percent for the
# oblique tree, and the share of the left-out responses in the interval from
# the level 0.1 to the level 0.9, which should be about 0.8.
#
# Run on 2026-12-21, 5 repeats, and 1 repeat for Ames and diamonds. Change in
# pinball loss in percent, negative when the oblique tree is better:
#
#              squared error splits     pinball splits
#              size 7    size 20        size 7    size 20
#   Boston       -7.9       -9.9          -9.7      -10.8
#   cpus         -3.7      -10.6         -16.0      -11.2
#   diamonds     -4.2      -13.6          -5.7      -14.7
#   Salaries      0.0       +0.1           0.0        0.0
#   mpg          +1.0       +0.5          +0.3       -0.5
#   Ames        -23.5      -23.6         -20.1      -18.8
#   Concrete     -4.5      -11.0          -4.4      -10.5
#   Windsor      -9.2      -11.6          -9.3      -12.5
#   Auto         -1.8       -9.6          -0.9       -6.8
#   Hitters     -10.7       -4.2          -8.7       -3.3
#   mean         -6.5       -9.4          -7.4       -8.9
#
# Over the 40 cases the mean is -8.0. On Salaries and mpg only two features can
# take part in a weighted sum, and nothing changes there. The interval from
# the level 0.1 to the level 0.9 held 80 to 82 percent of the left-out
# responses for the oblique trees on nine data sets and 84 percent on mpg,
# about as for the ordinary trees. The repeats use the same rows, so their
# spread says nothing about other samples.
#
# Usage, from the folder of the package, with the package installed:
#   Rscript tryout/comparisons/oblique_quantiles.R <data set> [repeats] [file for the results]

library(isotonicTrees)
options(isotonicTrees.hints = FALSE, width = 150)
source("tryout/comparisons/oblique_sets.R")

arguments <- commandArgs(TRUE)
name <- match.arg(arguments[1], names(sets))
reps <- if (length(arguments) >= 2) as.numeric(arguments[2]) else 5
file <- if (length(arguments) >= 3) arguments[3] else NULL
levels <- c(0.1, 0.5, 0.9)

set <- sets[[name]]()
X <- set$X
y <- set$y
n <- nrow(X)

# Per left-out row the pinball loss, averaged over the levels
lossOf <- function(y, q) {
  rowMeans(vapply(seq_along(levels), function(j) pmax(levels[j] * (y - q[, j]), (levels[j] - 1) * (y - q[, j])), numeric(length(y))))
}

results <- NULL
for (leafSize in c(7, 20)) for (criterion in c("squaredError", "pinball")) for (rep in seq_len(reps)) {
  set.seed(2000 + rep)
  fold <- sample(rep_len(1:10, n))
  row <- data.frame(name = name, leafSize = leafSize, criterion = criterion, rep = rep)
  for (oblique in c(FALSE, TRUE)) {
    loss <- inside <- numeric(n)
    leaves <- 0
    for (v in 1:10) {
      out <- fold == v
      set.seed(5000 + 10 * rep + v)
      tree <- isotonicTree(X[!out, , drop = FALSE], y[!out], monotone = set$monotone, minLeafSize = leafSize,
                           quantiles = quantileOptions(levels, criterion = criterion), oblique = oblique)
      q <- predict(tree, X[out, , drop = FALSE], type = "quantile")
      loss[out] <- lossOf(y[out], q)
      inside[out] <- y[out] >= q[, 1] & y[out] <= q[, 3]
      leaves <- leaves + sum(tree$nodes$leaf) / 10
    }
    kind <- if (oblique) "oblique" else "ordinary"
    row[[paste0(kind, "Loss")]] <- mean(loss)
    row[[paste0(kind, "Inside")]] <- mean(inside)
    row[[paste0(kind, "Leaves")]] <- leaves
  }
  row$change <- 100 * (row$obliqueLoss / row$ordinaryLoss - 1)
  results <- rbind(results, row)
}
if (!is.null(file)) saveRDS(results, file)

cat(sprintf("%s, n %d, %d x 10-fold\n", name, n, reps))
table <- aggregate(cbind(ordinaryLoss, obliqueLoss, change, ordinaryInside, obliqueInside, ordinaryLeaves, obliqueLeaves) ~ leafSize + criterion,
                   results, mean)
table$lowest <- aggregate(change ~ leafSize + criterion, results, min)$change
table$highest <- aggregate(change ~ leafSize + criterion, results, max)$change
print(table, digits = 3)
