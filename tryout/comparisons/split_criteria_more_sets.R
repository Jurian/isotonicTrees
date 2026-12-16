# Compares the two split criteria of a tree for quantiles, squared error and
# pinball loss, on five data sets that split_criteria.R does not have: Ames
# housing and concrete strength (modeldata), Windsor housing (AER), and Auto
# and Hitters (ISLR2). Both trees have the levels 0.1, 0.5 and 0.9, use the
# default calibration by spread and see the same folds of a repeated 10-fold
# cross-validation.
#
# Run on 2026-12-16 with the package code of commit ad57d9d. Change in pinball
# loss on the left-out rows with pinball splits, negative when they are better:
#
#              minLeafSize 7   minLeafSize 20
#   Ames               -4.3%            -4.2%
#   Concrete           -1.3%            -1.0%
#   Windsor            +0.2%            +1.0%
#   Auto               -1.1%            -2.5%
#   Hitters            +1.0%            -2.8%
#
# About 80% of the left-out responses lay in the interval from the level 0.1
# to the level 0.9 for both criteria, on all five data sets. Scratch code that
# is kept so that the numbers can be reproduced.
#
# Usage: Rscript split_criteria_more_sets.R [Ames|Concrete|Windsor|Auto|Hitters]
# Without a name all data sets run one after the other.

library(isotonicTrees)
options(isotonicTrees.hints = FALSE, width = 150)
levels <- c(0.1, 0.5, 0.9)
criteria <- c("squaredError", "pinball")

load1 <- function(name, package) {
  e <- new.env()
  utils::data(list = name, package = package, envir = e)
  as.data.frame(e[[name]])
}
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
make <- function(d, y, up, down = character(0), free = character(0), reps) {
  X <- d[c(up, down, free)]
  stopifnot(!anyNA(X), !anyNA(d[[y]]), all(vapply(X[c(up, down)], is.numeric, TRUE)))
  list(X = mirror(X, down), y = as.numeric(d[[y]]), monotone = names(X) %in% c(up, down), reps = reps)
}

# The directions are stated by hand, as effects given the other features
sets <- list(
  # More bedrooms in the same living area means smaller rooms, so their number is free.
  # BsmtFin_SF_1 is left out: in this version it holds codes from 0 to 7 and no areas.
  Ames = function() {
    d <- load1("ames", "modeldata")
    d$Overall_Cond <- as.numeric(d$Overall_Cond)
    d$Central_Air <- as.numeric(d$Central_Air == "Y")
    make(d, "Sale_Price", free = c("Bedroom_AbvGr", "Bldg_Type"), reps = 4,
         up = c("Lot_Area", "Gr_Liv_Area", "Total_Bsmt_SF", "Garage_Area", "Full_Bath", "Half_Bath", "Bsmt_Full_Bath",
                "Fireplaces", "Year_Built", "Year_Remod_Add", "Overall_Cond", "Central_Air"))
  },
  # 25 exact duplicates are dropped
  Concrete = function() {
    make(unique(load1("concrete", "modeldata")), "compressive_strength", reps = 10,
         up = c("cement", "blast_furnace_slag", "superplasticizer", "age"), down = "water",
         free = c("fly_ash", "coarse_aggregate", "fine_aggregate"))
  },
  # The living area is not in these data, and the number of bedrooms stands in for it
  Windsor = function() {
    d <- load1("HousePrices", "AER")
    yesNo <- names(d)[vapply(d, is.factor, TRUE)]
    d[yesNo] <- lapply(d[yesNo], function(x) as.numeric(x == "yes"))
    make(d, "price", up = setdiff(names(d), "price"), reps = 10)
  },
  # The few cars with 3 cylinders have rotary engines that use much fuel, so the number of cylinders is free
  Auto = function() {
    d <- load1("Auto", "ISLR2")
    d$origin <- factor(d$origin)
    make(d, "mpg", up = "year", down = c("weight", "horsepower", "displacement"),
         free = c("cylinders", "acceleration", "origin"), reps = 10)
  },
  # 59 players without a salary are dropped
  Hitters = function() {
    d <- load1("Hitters", "ISLR2")
    make(d[!is.na(d$Salary), ], "Salary", reps = 10,
         up = c("Hits", "HmRun", "Runs", "RBI", "Walks", "CHits", "CHmRun", "CRuns", "CRBI", "CWalks"),
         free = c("AtBat", "CAtBat", "Years", "PutOuts", "Assists", "Errors", "League", "Division", "NewLeague"))
  }
)

pinball <- function(y, Q) {
  vapply(seq_along(levels), function(j) mean(ifelse(y >= Q[, j], levels[j] * (y - Q[, j]), (1 - levels[j]) * (Q[, j] - y))), numeric(1))
}

chosen <- commandArgs(TRUE)
if (length(chosen) == 0) chosen <- names(sets)
for (name in chosen) for (size in c(7, 20)) {
  set <- sets[[name]]()
  X <- set$X; y <- set$y; n <- length(y)
  rows <- list()
  for (rep in seq_len(set$reps)) {
    set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
    for (criterion in criteria) {
      P <- matrix(NA_real_, n, 3); leaves <- 0
      for (v in 1:10) {
        out <- part == v
        set.seed(3000 + 10 * rep + v)
        tree <- isotonicTree(X[!out, , drop = FALSE], y[!out], monotone = set$monotone, minLeafSize = size,
                             quantiles = quantileOptions(levels, criterion = criterion))
        P[out, ] <- predict(tree, X[out, , drop = FALSE], type = "quantile")
        leaves <- leaves + sum(tree$nodes$leaf) / 10
      }
      each <- pinball(y, P)
      rows[[criterion]] <- rbind(rows[[criterion]], c(
        loss = mean(each), l10 = each[1], l50 = each[2], l90 = each[3],
        inside = mean(y >= P[, 1] & y <= P[, 3]), width = mean(P[, 3] - P[, 1]), leaves = leaves))
    }
  }
  ratio <- 100 * (rows$pinball[, "loss"] / rows$squaredError[, "loss"] - 1)
  cat(sprintf("%s, n %d, %d features, minLeafSize %d, %d x 10-fold\n", name, n, ncol(X), size, set$reps))
  print(signif(t(vapply(rows, colMeans, numeric(7))), 4))
  cat(sprintf("pinball against squared-error splits, loss: %+.2f%% (se over repeats %.2f), lower in %d of %d\n\n",
              mean(ratio), sd(ratio) / sqrt(length(ratio)), sum(ratio < 0), length(ratio)))
}
