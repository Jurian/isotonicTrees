# Compares two ways to choose the direction of an oblique split in a
# classification tree, on the ten data sets of oblique_sets.R:
#
# 1. least squares on the number of the class, obliqueOptions("leastSquares");
# 2. least squares and the proportional odds model in every node, of which the
#    split with the lower cost is taken, obliqueOptions("both").
#
# The response is cut into two or four classes at its quantiles. The script
# is run once per method, with the results in two folders, and then once more
# to compare the folders. "logistic" can be compared in the same way.
# Both methods see the same folds of a repeated 10-fold cross-validation and
# the same parts of the inner one, in which selectTree() chooses the size among
# monotone trees. The error is the absolute difference between the numbers of
# the predicted and the true class on the left-out rows.
#
# Run on 2026-12-21, 10 repeats, 5 for Ames and 3 for diamonds. Change in error
# in percent of way 2 against way 1, negative when way 2 is better:
#
#                 two classes          four classes
#              size 7    size 20     size 7    size 20
#   Boston       -6.2       -6.8       -2.8       -7.4
#   cpus         +1.9       -1.5       +2.4       +3.1
#   diamonds    -21.0      -17.6       +0.8       +1.1
#   Salaries      0.0        0.0        0.0        0.0
#   mpg           0.0        0.0        0.0        0.0
#   Ames        -11.5      -12.1       -3.5       -3.2
#   Concrete    -13.5      -11.6       +0.2       +0.1
#   Windsor      +1.5       -0.1       +0.6       +0.8
#   Auto         -0.6       +3.0       -1.9       -2.3
#   Hitters      +0.9       -0.5       +0.8       -0.8
#   mean         -4.8       -4.7       -0.3       -0.9
#
# Over the 40 cases the mean is -2.7, with a standard error of 1.3 between the
# data sets. Way 2 was thought of after a first trial on the same data sets, in
# which the proportional odds model alone was much better than least squares on
# some of them and much worse on others (Auto with two classes +11 and +18), so
# the gain on other data may be smaller.#
# Usage, from the folder of the package:
#   Rscript tryout/comparisons/oblique_directions.R <data set> <classes> <minLeafSize> <repeats> <folder> <method>
#   Rscript tryout/comparisons/oblique_directions.R compare <folder of way 1> <folder of way 2>
# The repeats are given as an R expression, such as 1:10.

arguments <- commandArgs(TRUE)

if (arguments[1] == "compare") {
  readAll <- function(folder) do.call(rbind, lapply(list.files(folder, "rds$", full.names = TRUE), readRDS))
  both <- merge(readAll(arguments[2]), readAll(arguments[3]), by = c("name", "classes", "leafSize", "rep"), suffixes = c("1", "2"))
  parts <- split(both, paste(both$name, both$classes, both$leafSize))
  cases <- do.call(rbind, lapply(parts, function(part) {
    change <- 100 * (part$error2 / part$error1 - 1)
    data.frame(part[1, c("name", "classes", "leafSize")], change = 100 * (mean(part$error2) / mean(part$error1) - 1),
               se = sd(change) / sqrt(nrow(part)), leaves1 = mean(part$leaves1), leaves2 = mean(part$leaves2), repeats = nrow(part))
  }))
  print(cases, row.names = FALSE, digits = 3)
  cat("\nMean change in percent per number of classes and leaf size\n")
  print(tapply(cases$change, cases[c("classes", "leafSize")], mean), digits = 3)
  perSet <- tapply(cases$change, cases$name, mean)
  cat("\nPer data set\n")
  print(round(perSet, 1))
  cat("\nOverall", round(mean(cases$change), 2), "with a standard error over the data sets of", round(sd(perSet) / sqrt(length(perSet)), 2),
      "| better in", sum(cases$change < 0), "and worse in", sum(cases$change > 0), "of", nrow(cases), "cases\n")
  quit("no")
}

library(isotonicTrees)
options(isotonicTrees.hints = FALSE)
source("tryout/comparisons/oblique_sets.R")

name <- match.arg(arguments[1], names(sets))
classes <- as.integer(arguments[2])
leafSize <- as.integer(arguments[3])
reps <- eval(parse(text = arguments[4]))
folder <- arguments[5]
method <- arguments[6]

set <- sets[[name]]()
X <- set$X
n <- nrow(X)
y <- cut(set$y, unique(quantile(set$y, 0:classes / classes)), include.lowest = TRUE)
levels(y) <- paste0("c", seq_len(nlevels(y)))

results <- do.call(rbind, lapply(reps, function(rep) {
  set.seed(2000 + rep)
  fold <- sample(rep_len(1:10, n))
  error <- numeric(n)
  leaves <- 0
  for (v in 1:10) {
    out <- fold == v
    grown <- classificationTree(X[!out, ], y[!out], set$monotone, leafSize, oblique = obliqueOptions(method))
    set.seed(5000 + 10 * rep + v)
    tree <- selectTree(pruneSequence(grown), X[!out, ], y[!out])
    error[out] <- abs(as.integer(predict(tree, X[out, ])) - as.integer(y[out]))
    leaves <- leaves + sum(tree$nodes$leaf) / 10
  }
  data.frame(name = name, classes = classes, leafSize = leafSize, rep = rep, error = mean(error), leaves = leaves)
}))
saveRDS(results, file.path(folder, paste0(paste(name, classes, leafSize, min(reps), sep = "_"), ".rds")))
