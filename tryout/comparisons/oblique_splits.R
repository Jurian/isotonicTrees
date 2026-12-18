# Compares trees with oblique splits with ordinary trees on rows that were not
# used to grow them, on the ten data sets with at least two monotone numeric
# features. An oblique split is one on a weighted sum of these features. The
# oblique trees are grown by the internal function growOblique(), with 5, 10 or
# 20 rows per feature as the least that a node needs for an oblique split.
#
# No tree is made monotone here, since that does not work yet for oblique
# trees. Both kinds are cut back by the same cost-complexity pruning, with the
# internal functions that need only the node table. All trees see the same
# folds of a repeated 10-fold cross-validation. Reported per data set:
#
# 1. the error of the tree whose size is chosen by 5-fold cross-validation on
#    the training rows, and the change of it against the ordinary tree;
# 2. the change at equal size: the largest tree of the pruning sequence with at
#    most the given number of leaves;
# 3. the number of oblique splits per tree and on the path to a leaf;
# 4. for a numeric response, what an oblique split does at its own node against
#    the best split on one feature there, by depth and by rows per feature. The
#    gain is the squared error on the left-out rows of the node that the
#    oblique split takes off beyond the ordinary one, in percent of their
#    squared error around the mean of the node.
#
# With type "classes" the response is cut into four classes at its quartiles,
# and the error is the absolute difference between the class numbers.
#
# Run on 2026-12-17 with the package code of commit 3b51110, 10 repeats. Change
# in error in percent against the ordinary tree, each with the size chosen by
# cross-validation, for 5 / 10 / 20 rows per feature; negative when the oblique
# tree is better:
#
#              squared error, minLeafSize 7   squared error, minLeafSize 20
#   Boston           -12.9 / -13.4 / -12.6           -20.9 / -17.3 / -12.8
#   cpus              -9.5 /  -8.1 /  -7.8           -13.1 / -12.8 / -12.5
#   diamonds          -3.4 /  -0.9 /  +1.1           -25.6 / -25.6 / -23.4
#   Salaries          -0.1 /  -0.1 /  -0.1            -0.1 /  -0.1 /  -0.1
#   mpg               -0.1 /  -0.2 /  -0.2            +1.7 /  +1.7 /  +1.7
#   Ames             -26.0 / -25.0 / -21.1           -25.4 / -24.8 / -23.4
#   Concrete         -12.2 / -11.7 /  -9.4           -20.4 / -19.4 / -16.2
#   Windsor          -21.4 / -20.7 /  -4.3           -22.2 / -20.6 /  -4.1
#   Auto              -7.8 /  -6.4 /  -6.4           -21.1 / -21.1 / -15.3
#   Hitters          -24.0 /  +4.5 /  +6.6            -7.5 /  +6.1 /  +5.7
#   mean             -11.7 /  -8.2 /  -5.4           -15.5 / -13.4 / -10.0
#
# With four classes the means are -7.5 / -6.9 / -4.1 at minLeafSize 7 and
# -11.0 / -10.3 / -8.9 at 20. The repeats use the same rows, so their standard
# errors say nothing about other samples.
#
# After this run the default of growOblique() went from 10 to 5 rows per
# feature. Two follow-up tests were run on the same day in copies of the
# package, with the same folds, and are not part of this script. Their numbers
# are means over 40 cases: the ten data sets, numbers and four classes,
# minLeafSize 7 and 20.
#
# 1. Counting only the features with a weight above zero in the rule for the
#    rows per feature. Change against the ordinary tree with this count and
#    with the count of all features that vary in the node: -11.6 and -11.4 at
#    5 rows per feature, -11.1 and -9.7 at 10. The package counts all of them.
#
# 2. A penalty on the weights (non-negative lasso), as a share of the penalty
#    at which every weight is zero, with and without a second fit on the
#    features that keep a weight. Weights per oblique split, and the change in
#    error in percentage points against the oblique tree without a penalty,
#    positive when the penalty is worse:
#
#      no penalty        5.5
#      10%               5.0   -0.1        10%, second fit   5.0   -0.2
#      20%               4.5   +0.5        20%, second fit   4.4   +0.2
#      40%               3.6   +2.3        40%, second fit   3.5   +1.0
#      60%               2.9   +4.2
#      80%               2.3   +8.8
#
#    A penalty that grows as the node gets smaller, sqrt(2 log(p) / n) times
#    the spread of the residuals, with a second fit: +1.1 at half and +2.9 at
#    full strength. The penalty was dropped on 2026-12-18: it removes few
#    weights where it is free and costs error where it removes many. A ridge
#    penalty was not tried.
#
# Usage: Rscript oblique_splits.R <data set> [numbers|classes] [minLeafSize]
# The package must be installed from the branch `oblique`.

library(isotonicTrees)
options(isotonicTrees.hints = FALSE, width = 150)
internal <- asNamespace("isotonicTrees")

load1 <- function(name, package) {
  e <- new.env()
  utils::data(list = name, package = package, envir = e)
  as.data.frame(e[[name]])
}
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
make <- function(d, y, up, down = character(0), free = character(0), reps = 10) {
  X <- d[c(up, down, free)]
  stopifnot(!anyNA(X), !anyNA(d[[y]]), all(vapply(X[c(up, down)], is.numeric, TRUE)))
  list(X = mirror(X, down), y = as.numeric(d[[y]]), monotone = names(X) %in% c(up, down), reps = reps)
}

# The directions are stated by hand, as effects given the other features. They
# are those of split_criteria.R and split_criteria_more_sets.R, which give the
# reasons.
sets <- list(
  Boston = function() {
    make(MASS::Boston, "medv", up = c("zn", "chas", "rm", "rad"), down = c("crim", "nox", "dis", "tax", "ptratio", "lstat"),
         free = c("indus", "age", "black"))
  },
  cpus = function() make(MASS::cpus, "perf", up = c("mmin", "mmax", "cach", "chmin", "chmax"), down = "syct"),
  diamonds = function() {
    set.seed(11)
    d <- as.data.frame(ggplot2::diamonds)[sample(nrow(ggplot2::diamonds), 6000), ]
    d[c("cut", "color", "clarity")] <- lapply(d[c("cut", "color", "clarity")], as.numeric)
    make(d, "price", up = c("carat", "cut", "clarity"), down = "color", free = c("depth", "table"))
  },
  Salaries = function() {
    d <- carData::Salaries
    d$rank <- match(d$rank, c("AsstProf", "AssocProf", "Prof"))
    make(d, "salary", up = c("rank", "yrs.since.phd"), free = c("yrs.service", "discipline", "sex"))
  },
  mpg = function() {
    d <- as.data.frame(ggplot2::mpg)
    d[c("class", "drv")] <- lapply(d[c("class", "drv")], factor)
    make(d, "hwy", up = character(0), down = c("displ", "cyl"), free = c("year", "class", "drv"))
  },
  Ames = function() {
    d <- load1("ames", "modeldata")
    d$Overall_Cond <- as.numeric(d$Overall_Cond)
    d$Central_Air <- as.numeric(d$Central_Air == "Y")
    make(d, "Sale_Price", free = c("Bedroom_AbvGr", "Bldg_Type"),
         up = c("Lot_Area", "Gr_Liv_Area", "Total_Bsmt_SF", "Garage_Area", "Full_Bath", "Half_Bath", "Bsmt_Full_Bath",
                "Fireplaces", "Year_Built", "Year_Remod_Add", "Overall_Cond", "Central_Air"))
  },
  Concrete = function() {
    make(unique(load1("concrete", "modeldata")), "compressive_strength",
         up = c("cement", "blast_furnace_slag", "superplasticizer", "age"), down = "water",
         free = c("fly_ash", "coarse_aggregate", "fine_aggregate"))
  },
  Windsor = function() {
    d <- load1("HousePrices", "AER")
    yesNo <- names(d)[vapply(d, is.factor, TRUE)]
    d[yesNo] <- lapply(d[yesNo], function(x) as.numeric(x == "yes"))
    make(d, "price", up = setdiff(names(d), "price"))
  },
  Auto = function() {
    d <- load1("Auto", "ISLR2")
    d$origin <- factor(d$origin)
    make(d, "mpg", up = "year", down = c("weight", "horsepower", "displacement"), free = c("cylinders", "acceleration", "origin"))
  },
  Hitters = function() {
    d <- load1("Hitters", "ISLR2")
    make(d[!is.na(d$Salary), ], "Salary",
         up = c("Hits", "HmRun", "Runs", "RBI", "Walks", "CHits", "CHmRun", "CRuns", "CRBI", "CWalks"),
         free = c("AtBat", "CAtBat", "Years", "PutOuts", "Assists", "Errors", "League", "Division", "NewLeague"))
  }
)

arguments <- commandArgs(TRUE)
name <- match.arg(arguments[1], names(sets))
type <- if (length(arguments) >= 2) match.arg(arguments[2], c("numbers", "classes")) else "numbers"
leafSize <- if (length(arguments) >= 3) as.numeric(arguments[3]) else 7
stopifnot(leafSize >= 1)

set <- sets[[name]]()
X <- set$X
monotone <- set$monotone
n <- nrow(X)
y <- set$y
if (type == "classes") {
  y <- cut(y, unique(quantile(y, 0:4 / 4)), include.lowest = TRUE)
  levels(y) <- paste0("c", seq_len(nlevels(y)))
}
nFeatures <- sum(monotone & vapply(X, is.numeric, TRUE))

# The kinds of trees by their rows per feature. NA stands for the ordinary tree.
kinds <- c(ordinary = NA, oblique5 = 5, oblique10 = 10, oblique20 = 20)
sizes <- c(2, 3, 4, 6, 8, 12, 16, 24, 32)

grow <- function(X, y, rowsPerFeature, maxDepth = NULL) {
  if (!is.na(rowsPerFeature)) {
    internal$growOblique(X, y, monotone, leafSize, rowsPerFeature, maxDepth)
  } else if (is.factor(y)) {
    classificationTree(X, y, monotone, leafSize, maxDepth = maxDepth)
  } else {
    regressionTree(X, y, monotone, leafSize, maxDepth = maxDepth)
  }
}

pruning <- function(tree) if (is.factor(y)) internal$pruningSequence(tree) else internal$pruningSequenceRegression(tree)

# The row of the node table in which every row of X ends, one column per complexity in alpha
leafRows <- function(tree, sequence, X, alpha) {
  nodes <- tree$nodes
  at <- match(predict(tree, X, type = "node"), nodes$node)
  parentRow <- match(nodes$parent, nodes$node)
  vapply(alpha, function(a) {
    split <- !nodes$leaf & !(sequence$pruneAlpha <= a)
    split[is.na(split)] <- FALSE
    internal$prunedRows(parentRow, split)$leafRow[at]
  }, integer(nrow(X)))
}

# The errors on the rows of X, one column per complexity in alpha
errors <- function(tree, sequence, X, y, alpha) {
  rows <- matrix(leafRows(tree, sequence, X, alpha), nrow(X))
  if (is.factor(y)) {
    labels <- match(as.character(tree$nodes$label), levels(y))
    matrix(abs(labels[rows] - as.integer(y)), nrow(X))
  } else {
    matrix((tree$nodes$value[rows] - y)^2, nrow(X))
  }
}

# The step of the pruning sequence with the lowest 5-fold cross-validated error, the smallest tree in case of ties
selectStep <- function(sequence, X, y, rowsPerFeature, part) {
  steps <- length(sequence$alpha)
  at <- c(sqrt(sequence$alpha) * sqrt(c(sequence$alpha[-1], Inf)))
  at[steps] <- Inf
  total <- numeric(steps)
  for (v in unique(part)) {
    tree <- grow(X[part != v, , drop = FALSE], y[part != v], rowsPerFeature)
    total <- total + colSums(errors(tree, pruning(tree), X[part == v, , drop = FALSE], y[part == v], at))
  }
  max(which(total <= min(total) * (1 + 1e-12)))
}

# The leaves and oblique splits of the tree for a complexity: in the tree, and on the path to a leaf
describe <- function(tree, sequence, alpha) {
  nodes <- tree$nodes
  oblique <- if (is.null(nodes$splitWeights)) logical(nrow(nodes)) else !vapply(nodes$splitWeights, is.null, TRUE)
  parentRow <- match(nodes$parent, nodes$node)
  split <- !nodes$leaf & !(sequence$pruneAlpha <= alpha)
  split[is.na(split)] <- FALSE
  kept <- internal$prunedRows(parentRow, split)$kept
  onPath <- numeric(nrow(nodes))
  for (k in seq_len(nrow(nodes))[-1]) onPath[k] <- onPath[parentRow[k]] + oblique[parentRow[k]]
  leaf <- kept & !split
  c(leaves = sum(leaf), splits = sum(split), oblique = sum(kept & split & oblique), meanPath = mean(onPath[leaf]), maxPath = max(onPath[leaf]))
}

# What every oblique split of a tree does to the left-out rows of its node, against the best split on one feature
splitGains <- function(tree, X, y, newX, newY) {
  nodes <- tree$nodes
  if (is.null(nodes$splitWeights)) return(NULL)
  parentRow <- match(nodes$parent, nodes$node)
  depth <- integer(nrow(nodes))
  for (k in seq_len(nrow(nodes))[-1]) depth[k] <- depth[parentRow[k]] + 1L
  # Whether a row passes a node, for the rows that end in the leaves `at`
  passes <- function(at) {
    inside <- matrix(FALSE, length(at), nrow(nodes))
    current <- at
    while (any(!is.na(current))) {
      here <- which(!is.na(current))
      inside[cbind(here, current[here])] <- TRUE
      current <- parentRow[current]
    }
    inside
  }
  own <- passes(match(predict(tree, X, type = "node"), nodes$node))
  new <- passes(match(predict(tree, newX, type = "node"), nodes$node))
  result <- NULL
  for (k in which(!vapply(nodes$splitWeights, is.null, TRUE))) {
    test <- new[, k]
    if (!any(test)) next
    left <- match(nodes$left[k], nodes$node)
    right <- match(nodes$right[k], nodes$node)
    oblique <- ifelse(new[test, left], nodes$value[left], nodes$value[right])
    single <- grow(X[own[, k], , drop = FALSE], y[own[, k]], NA, maxDepth = 1)
    stopifnot(nrow(single$nodes) <= 3)
    ordinary <- predict(single, newX[test, , drop = FALSE])
    result <- rbind(result, data.frame(
      depth = depth[k], rowsPerFeature = sum(own[, k]) / nFeatures, around = sum((newY[test] - nodes$value[k])^2),
      ordinary = sum((newY[test] - ordinary)^2), oblique = sum((newY[test] - oblique)^2)))
  }
  result
}

selected <- lapply(kinds, function(kind) numeric(0))
shape <- grown <- lapply(kinds, function(kind) NULL)
bySize <- array(0, c(set$reps, length(sizes), length(kinds)), list(NULL, sizes, names(kinds)))
gains <- NULL
for (rep in seq_len(set$reps)) {
  set.seed(2000 + rep)
  fold <- sample(rep_len(1:10, n))
  total <- setNames(numeric(length(kinds)), names(kinds))
  for (v in 1:10) {
    out <- fold == v
    trainX <- X[!out, , drop = FALSE]
    trainY <- y[!out]
    set.seed(3000 + 10 * rep + v)
    part <- sample(rep_len(1:5, sum(!out)))
    for (kind in names(kinds)) {
      tree <- grow(trainX, trainY, kinds[[kind]])
      sequence <- pruning(tree)
      error <- colSums(errors(tree, sequence, X[out, , drop = FALSE], y[out], sequence$alpha))
      step <- selectStep(sequence, trainX, trainY, kinds[[kind]], part)
      total[kind] <- total[kind] + error[step]
      shape[[kind]] <- rbind(shape[[kind]], describe(tree, sequence, sequence$alpha[step]))
      grown[[kind]] <- rbind(grown[[kind]], describe(tree, sequence, 0))
      at <- vapply(sizes, function(size) min(which(sequence$leaves <= size)), integer(1))
      bySize[rep, , kind] <- bySize[rep, , kind] + error[at] / n
      if (kind == "oblique5" && type == "numbers") {
        gains <- rbind(gains, splitGains(tree, trainX, trainY, X[out, , drop = FALSE], y[out]))
      }
    }
  }
  for (kind in names(kinds)) selected[[kind]] <- c(selected[[kind]], total[[kind]] / n)
}

cat(sprintf("%s, %s, n %d, %d features of which %d can take part, minLeafSize %d, %d x 10-fold\n\n", name, type, n, ncol(X), nFeatures, leafSize, set$reps))
change <- vapply(selected, function(error) 100 * (error / selected$ordinary - 1), numeric(set$reps))
change <- matrix(change, set$reps, dimnames = list(NULL, names(kinds)))
cat("Size chosen by cross-validation; change in percent against the ordinary tree, negative when better\n")
print(data.frame(
  error = signif(vapply(selected, mean, 1), 4), change = round(colMeans(change), 2), se = round(apply(change, 2, sd) / sqrt(set$reps), 2),
  better = paste(colSums(change < 0), "of", set$reps), round(t(vapply(shape, colMeans, numeric(5))), 2)))
cat("\nThe trees before the choice of the size (complexity 0)\n")
print(round(t(vapply(grown, colMeans, numeric(5))), 2))
cat("\nChange in percent at the same number of leaves\n")
means <- apply(bySize, 2:3, mean)
print(round(t(100 * (means[, -1] / means[, "ordinary"] - 1)), 1))
if (!is.null(gains)) {
  table <- function(group) {
    sums <- rowsum(as.matrix(gains[c("around", "ordinary", "oblique")]), group)
    count <- rowsum(rep(1, nrow(gains)), group)
    data.frame(splitsPerTree = round(count[, 1] / (10 * set$reps), 2), ordinaryTakesOff = round(100 * (1 - sums[, "ordinary"] / sums[, "around"]), 1),
               obliqueTakesOff = round(100 * (1 - sums[, "oblique"] / sums[, "around"]), 1), row.names = rownames(sums))
  }
  cat("\nOblique splits of the grown trees (5 rows per feature), squared error on left-out rows taken off in percent, by depth\n")
  print(table(cut(gains$depth, c(-1, 0, 1, 2, 3, 5, Inf), labels = c("0", "1", "2", "3", "4-5", "6+"))))
  cat("\nThe same by rows per feature in the node\n")
  print(table(cut(gains$rowsPerFeature, c(0, 10, 20, 40, 80, Inf), right = FALSE, labels = c("<10", "10-20", "20-40", "40-80", "80+"))))
}
