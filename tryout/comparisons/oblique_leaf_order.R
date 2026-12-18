# Counts, for trees with oblique splits, how the pairs of leaves of the order
# on the leaves can be settled: by quick checks or by a linear programme. The
# count decides how the pair test of the package should be built.
#
# Per data set a tree is grown on all rows with growOblique() (5 rows per
# feature), for a numeric response. Two trees are looked at: the grown tree,
# and the tree whose size is chosen by 5-fold cross-validation. Every pair
# (a, b) of different leaves goes through these checks in turn, and is counted
# at the first one that settles whether a precedes b:
#
#   levels  not ordered: the leaves share no level of an unordered factor
#   box     not ordered: the bounds of the leaves fail the test of leafOrder()
#   plain   ordered: the bounds pass and neither leaf lies below an oblique split
#   sides   not ordered: a is on the high side and b on the low side of the
#           same oblique split
#   rows    ordered: a training row of a lies nowhere above a training row of b
#           (and equals it in the features without a constraint)
#   lp      the rest, settled by a linear programme (precedesMargin() of
#           tests/testthat/helper-oblique.R, with lpSolve)
#
# For the pairs of `lp` the script reports how many are ordered, how many
# features and oblique splits the programme holds, and the time per programme
# in R. At most 3000 programmes are solved per tree; with more pairs a random
# 3000 of them are solved and the shares are those of the sample.
#
# Run on 2026-12-18 with the package code of commit 8fbee08. Leaves, oblique
# splits, pairs, and the pairs per check; `yes` is the share of the solved
# programmes that say ordered. Salaries and mpg get no oblique split.
#
#   minLeafSize 7      leaves oblique  pairs levels   box plain  sides  rows     lp   yes
#   Boston   grown         59      16   3422      0   308     0   1490     2   1622 1.000
#   Boston   chosen        16      10    240      0    10     0    111     2    117 1.000
#   cpus     grown         23       9    506      0    46     0    207   243     10 1.000
#   cpus     chosen         3       2      6      0     0     0      3     3      0
#   diamonds grown        666     263 442890      0 75780     0 173991  9598 183521 0.903
#   diamonds chosen       185     112  34040      0  2258     0  15475  2919  13388 0.953
#   Salaries grown         43       0   1806    912   592   302      0     0      0
#   mpg      grown         24       0    552    340   119    93      0     0      0
#   Ames     grown        326      72 105950   1282 12454     0  42108 19533  30573 1.000
#   Ames     chosen        18      14    306      0     6     0    147   145      8 1.000
#   Concrete grown        113      31  12656      0  3098     0   4184   707   4667 0.988
#   Concrete chosen       103      31  10506      0  2446     0   3612   646   3802 0.992
#   Windsor  grown         63      19   3906      0   435     0   1642  1521    308 1.000
#   Windsor  chosen        16      13    240      0     3     0    117   117      3 1.000
#   Auto     grown         45      20   1980     20   201     0    846    99    814 0.995
#   Hitters  grown         30       6    870     32   284     0    261     0    293 1.000
#   Hitters  chosen         5       2     20      0     4     0      8     0      8 1.000
#
#   minLeafSize 20
#   Boston   grown         21      14    420      0    17     0    200     2    201 1.000
#   diamonds grown        227     141  51302      0  2849     0  23668  6667  18118 0.968
#   Ames     grown        116      67  13340    190   338     0   6305  4798   1709 1.000
#   Concrete grown         40      21   1560      0   256     0    584   315    405 1.000
#   Auto     grown         15      12    210      2     2     0    102    46     58 1.000
#   Hitters  grown          9       3     72      4    21     0     21     0     26 1.000
#
# The check on training rows settles little in the sets that have numeric
# features without a constraint (Boston, Concrete, Auto, Hitters, diamonds),
# since two rows are seldom equal there. No programme ended with a margin
# between 0 and 1e-6. A programme holds the 4 to 12 features of the oblique
# splits, 6 to 16 oblique splits on average and 25 at most, and takes 2 to 5
# milliseconds with lpSolve called from R.
#
# Usage, from the folder of the package: Rscript tryout/comparisons/oblique_leaf_order.R [data set] [minLeafSize]
# Without a data set all ten are run.

suppressMessages(pkgload::load_all(".", quiet = TRUE))
source("tests/testthat/helper-oblique.R")
options(isotonicTrees.hints = FALSE, width = 200)

load1 <- function(name, package) {
  e <- new.env()
  utils::data(list = name, package = package, envir = e)
  as.data.frame(e[[name]])
}
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
make <- function(d, y, up, down = character(0), free = character(0)) {
  X <- d[c(up, down, free)]
  stopifnot(!anyNA(X), !anyNA(d[[y]]), all(vapply(X[c(up, down)], is.numeric, TRUE)))
  list(X = mirror(X, down), y = as.numeric(d[[y]]), monotone = names(X) %in% c(up, down))
}

# The data sets and directions of oblique_splits.R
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
chosen <- if (length(arguments) >= 1 && arguments[1] != "all") match.arg(arguments[1], names(sets)) else names(sets)
leafSize <- if (length(arguments) >= 2) as.numeric(arguments[2]) else 7
mostProgrammes <- 3000

# For every row of the node table the row of the leaf it ends in, when the nodes with a pruning complexity up to alpha are cut back
endRows <- function(tree, sequence, alpha) {
  nodes <- tree$nodes
  split <- !nodes$leaf & !(sequence$pruneAlpha <= alpha)
  split[is.na(split)] <- FALSE
  prunedRows(match(nodes$parent, nodes$node), split)$leafRow
}

# The complexity with the lowest 5-fold cross-validated squared error, the largest in case of ties
chooseAlpha <- function(X, y, monotone, sequence) {
  steps <- length(sequence$alpha)
  at <- sqrt(sequence$alpha) * sqrt(c(sequence$alpha[-1], Inf))
  at[steps] <- Inf
  part <- sample(rep_len(1:5, nrow(X)))
  total <- numeric(steps)
  for (v in 1:5) {
    tree <- growOblique(X[part != v, , drop = FALSE], y[part != v], monotone, leafSize, 5)
    foldSequence <- pruningSequenceRegression(tree)
    row <- match(predict(tree, X[part == v, , drop = FALSE], type = "node"), tree$nodes$node)
    for (k in seq_len(steps)) {
      total[k] <- total[k] + sum((tree$nodes$value[endRows(tree, foldSequence, at[k])[row]] - y[part == v])^2)
    }
  }
  sequence$alpha[max(which(total <= min(total) * (1 + 1e-12)))]
}

# The tree with the node table cut back to the given leaves
cutBack <- function(tree, end) {
  nodes <- tree$nodes
  leaves <- unique(end)
  keep <- logical(nrow(nodes))
  for (row in leaves) {
    while (!is.na(row) && !keep[row]) {
      keep[row] <- TRUE
      row <- match(nodes$parent[row], nodes$node)
    }
  }
  nodes$leaf <- seq_len(nrow(nodes)) %in% leaves
  tree$nodes <- nodes[keep, , drop = FALSE]
  tree
}

# For every pair of rows of X, whether the first lies nowhere above the second in the monotone features and equals it in the others
rowsBelow <- function(X, monotone) {
  below <- matrix(TRUE, nrow(X), nrow(X))
  for (j in seq_along(X)) {
    x <- as.numeric(X[[j]])
    below <- below & if (monotone[j]) outer(x, x, "<=") else outer(x, x, "==")
  }
  below
}

count <- function(tree, X, monotone, below, leafOfRow) {
  regions <- leafRegions(tree)
  nLeaves <- length(regions)
  names(monotone) <- names(X)
  scale <- featureScales(X)
  nodes <- tree$nodes
  nOblique <- if (is.null(nodes$splitWeights)) 0 else sum(!nodes$leaf & !vapply(nodes$splitWeights, is.null, TRUE))

  # Leaf pairs with a training row of the first nowhere above one of the second
  leafIndex <- match(leafOfRow, vapply(regions, function(region) region$node, 1L))
  perLeaf <- rowsum(below + 0, leafIndex, reorder = TRUE)
  witness <- matrix(FALSE, nLeaves, nLeaves)
  present <- sort(unique(leafIndex))
  witness[present, present] <- t(rowsum(t(perLeaf), leafIndex, reorder = TRUE)) > 0

  # The oblique splits above a leaf, by the row of the split, with the side
  sidesOf <- lapply(which(nodes$leaf), function(row) {
    sides <- logical(0)
    child <- row
    while (!is.na(nodes$parent[child])) {
      parent <- match(nodes$parent[child], nodes$node)
      if (!is.null(nodes$splitWeights) && !is.null(nodes$splitWeights[[parent]])) {
        sides[as.character(parent)] <- nodes$left[parent] == nodes$node[child]
      }
      child <- parent
    }
    sides
  })

  kinds <- c(levels = 0, box = 0, plain = 0, sides = 0, rows = 0, lp = 0)
  open <- list()
  for (i in seq_len(nLeaves)) {
    a <- regions[[i]]
    for (j in seq_len(nLeaves)) {
      if (i == j) next
      b <- regions[[j]]
      shared <- intersect(names(a$levels), names(b$levels))
      if (any(vapply(shared, function(feature) length(intersect(a$levels[[feature]], b$levels[[feature]])) == 0, TRUE))) {
        kinds["levels"] <- kinds["levels"] + 1
        next
      }
      ordered <- setdiff(names(X), shared)
      fits <- a$lower[ordered] < b$upper[ordered] & (monotone[ordered] | b$lower[ordered] < a$upper[ordered])
      if (!all(fits)) { kinds["box"] <- kinds["box"] + 1; next }
      if (length(a$sums) == 0 && length(b$sums) == 0) { kinds["plain"] <- kinds["plain"] + 1; next }
      common <- intersect(names(sidesOf[[i]]), names(sidesOf[[j]]))
      if (any(!sidesOf[[i]][common] & sidesOf[[j]][common])) { kinds["sides"] <- kinds["sides"] + 1; next }
      if (witness[i, j]) { kinds["rows"] <- kinds["rows"] + 1; next }
      kinds["lp"] <- kinds["lp"] + 1
      open[[length(open) + 1]] <- c(i, j)
    }
  }

  solved <- c(ordered = NA, doubtful = NA, features = NA, mostFeatures = NA, sums = NA, mostSums = NA, ms = NA)
  if (length(open) > 0) {
    open <- do.call(rbind, open)
    if (nrow(open) > mostProgrammes) open <- open[sample(nrow(open), mostProgrammes), , drop = FALSE]
    started <- proc.time()[["elapsed"]]
    result <- t(apply(open, 1, function(pair) {
      a <- regions[[pair[1]]]
      b <- regions[[pair[2]]]
      inSums <- unique(unlist(lapply(c(a$sums, b$sums), function(oblique) names(oblique$weights))))
      c(margin = precedesMargin(a, b, monotone, scale), features = length(inSums), sums = length(a$sums) + length(b$sums))
    }))
    solved <- c(
      ordered = mean(result[, "margin"] > 1e-9), doubtful = mean(result[, "margin"] > 0 & result[, "margin"] <= 1e-6),
      features = mean(result[, "features"]), mostFeatures = max(result[, "features"]),
      sums = mean(result[, "sums"]), mostSums = max(result[, "sums"]),
      ms = 1000 * (proc.time()[["elapsed"]] - started) / nrow(open)
    )
  }
  c(leaves = nLeaves, oblique = nOblique, pairs = nLeaves * (nLeaves - 1), kinds, solved)
}

table <- NULL
for (name in chosen) {
  set.seed(1)
  set <- sets[[name]]()
  X <- set$X
  tree <- growOblique(X, set$y, set$monotone, leafSize, 5)
  sequence <- pruningSequenceRegression(tree)
  below <- rowsBelow(X, set$monotone)
  row <- match(predict(tree, X, type = "node"), tree$nodes$node)

  alphas <- c(grown = 0, chosen = chooseAlpha(X, set$y, set$monotone, sequence))
  for (kind in names(alphas)) {
    end <- endRows(tree, sequence, alphas[[kind]])
    counted <- count(cutBack(tree, end), X, set$monotone, below, tree$nodes$node[end[row]])
    table <- rbind(table, data.frame(set = name, tree = kind, t(counted)))
    cat(format(Sys.time(), "%H:%M:%S"), name, kind, "\n")
  }
}

cat(sprintf("\nminLeafSize %d. Pairs of leaves by the check that settles them; for the pairs of lp: share ordered, share with a margin up to 1e-6,\n", leafSize))
cat("features in the oblique splits of the two leaves (mean, most), oblique splits above the two leaves (mean, most), milliseconds per programme\n\n")
shown <- table
shown[c("ordered", "doubtful")] <- round(shown[c("ordered", "doubtful")], 3)
shown[c("features", "sums", "ms")] <- round(shown[c("features", "sums", "ms")], 1)
print(shown, row.names = FALSE)
