# Compares the two split criteria of a tree for quantiles, squared error and
# pinball loss, on seven data sets from installed packages. Both trees have
# the levels 0.1, 0.5 and 0.9, are calibrated and see the same folds of a
# repeated 10-fold cross-validation. Reported per criterion: the pinball loss
# on the left-out rows, the share of left-out responses inside the interval
# before and after calibration, the lowest and highest such share over the
# halves of the rows by the median of every numeric feature, the width of the
# interval and the number of leaves.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.
#
# Corrected on 2026-12-15: the directions of cut, colour and clarity of the
# diamonds came from their correlation with the price, which has the opposite
# sign of their effect at a given carat. With the directions stated by hand
# the pinball loss on the diamonds is 130.2 for squared-error splits and 129.7
# for pinball splits (package at commit 232c0bb).
#
# Corrected on 2026-12-16: all directions are stated by hand. For Boston dis and
# rad changed sign and indus, age and black are no longer constrained;
# for Salaries yrs.service is no longer constrained. The pinball loss for
# squared-error and pinball splits is now 1.000 and 1.011 on Boston (was 0.978
# and 0.980) and 5424 and 5445 on Salaries (was 5397 and 5388), with the package
# at commit d0cb143. The directions of the other data sets did not change.

library(isotonicTrees)
options(isotonicTrees.hints = FALSE)
levels <- c(0.1, 0.5, 0.9)
pin <- function(y, q, l) mean(ifelse(y >= q, l * (y - q), (1 - l) * (q - y)))
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
sets <- list()
local({
  # The directions of Boston are stated by hand, as effects given the other features: the value rises with
  # zn, chas, rm and rad and falls with crim, nox, dis, tax, ptratio and lstat. The directions of indus,
  # age and black are unclear, so these three are not constrained.
  X <- MASS::Boston[, names(MASS::Boston) != "medv"]; y <- MASS::Boston$medv
  sets$Boston <<- list(X = mirror(X, c("crim", "nox", "dis", "tax", "ptratio", "lstat")), y = y, monotone = !names(X) %in% c("indus", "age", "black"), reps = 3, sizes = 7)
  X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf)
  sets$cpus <<- list(X = mirror(X, "syct"), y = y, monotone = rep(TRUE, ncol(X)), reps = 4, sizes = c(7, 20))
  # The price rises with carat, cut and clarity and falls from colour D to J, given the other features.
  # The directions are stated by hand: the correlation of cut, colour and clarity with the price has the
  # opposite sign, because the better stones are smaller.
  set.seed(11); d <- as.data.frame(ggplot2::diamonds)[sample(nrow(ggplot2::diamonds), 6000), ]
  X <- d[c("carat", "cut", "color", "clarity", "depth", "table")]; y <- as.numeric(d$price)
  sets$diamonds <<- list(X = within(X, { cut <- as.numeric(cut); color <- 8 - as.numeric(color); clarity <- as.numeric(clarity) }), y = y, monotone = c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE), reps = 2, sizes = 7)
  d <- carData::SLID[stats::complete.cases(carData::SLID), ]
  X <- d[c("education", "age", "sex", "language")]; y <- d$wages
  sets$SLID <<- list(X = X, y = y, monotone = c(TRUE, FALSE, FALSE, FALSE), reps = 2, sizes = 7)
  d <- carData::Salaries
  X <- data.frame(rank = match(d$rank, c("AsstProf", "AssocProf", "Prof")), d[c("yrs.since.phd", "yrs.service", "discipline", "sex")]); y <- as.numeric(d$salary)
  # The years of service are not constrained: given rank and years since the PhD the salary falls with them
  sets$Salaries <<- list(X = X, y = y, monotone = c(TRUE, TRUE, FALSE, FALSE, FALSE), reps = 4, sizes = 7)
  d <- as.data.frame(datasets::ChickWeight)
  X <- data.frame(Time = d$Time, Diet = factor(d$Diet, ordered = FALSE)); y <- as.numeric(d$weight)
  sets$ChickWeight <<- list(X = X, y = y, monotone = c(TRUE, FALSE), reps = 4, sizes = 7)
  d <- as.data.frame(ggplot2::mpg)
  X <- data.frame(displ = d$displ, cyl = as.numeric(d$cyl), year = as.numeric(d$year), class = factor(d$class), drv = factor(d$drv)); y <- as.numeric(d$hwy)
  sets$mpg <<- list(X = mirror(X, c("displ", "cyl")), y = y, monotone = c(TRUE, TRUE, FALSE, FALSE, FALSE), reps = 4, sizes = 7)
})

for (name in names(sets)) for (size in sets[[name]]$sizes) {
  set <- sets[[name]]; X <- set$X; y <- set$y; n <- length(y)
  numeric <- names(X)[vapply(X, is.numeric, logical(1))]
  # The halves of the rows by the median of every numeric feature
  halves <- list()
  for (column in numeric) {
    low <- X[[column]] <= stats::median(X[[column]])
    if (sum(low) >= 30 && sum(!low) >= 30) { halves[[paste(column, "low")]] <- low; halves[[paste(column, "high")]] <- !low }
  }
  result <- list()
  for (criterion in c("squaredError", "pinball")) {
    rows <- NULL
    for (rep in seq_len(set$reps)) {
      set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
      before <- after <- matrix(NA_real_, n, 3); leaves <- numeric(10)
      for (v in 1:10) {
        out <- part == v
        set.seed(3000 + 10 * rep + v)
        tree <- isotonicTree(X[!out, , drop = FALSE], y[!out], monotone = set$monotone, minLeafSize = size, quantiles = quantileOptions(levels, criterion = criterion, calibrate = "shift"))
        at <- match(predict(tree, X[out, , drop = FALSE], type = "node"), tree$nodes$node)
        before[out, ] <- as.matrix(tree$nodes[at, c("fit_q10", "fit_q50", "fit_q90")])
        after[out, ] <- as.matrix(tree$nodes[at, c("q10", "q50", "q90")])
        leaves[v] <- sum(tree$nodes$leaf)
      }
      inside <- y >= after[, 1] & y <= after[, 3]
      perHalf <- vapply(halves, function(h) mean(inside[h]), numeric(1))
      rows <- rbind(rows, data.frame(
        loss = mean(c(pin(y, after[, 1], 0.1), pin(y, after[, 2], 0.5), pin(y, after[, 3], 0.9))),
        l10 = pin(y, after[, 1], 0.1), l50 = pin(y, after[, 2], 0.5), l90 = pin(y, after[, 3], 0.9),
        insideRaw = mean(y >= before[, 1] & y <= before[, 3]), inside = mean(inside),
        worstHalf = if (length(perHalf) > 0) min(perHalf) else NA, bestHalf = if (length(perHalf) > 0) max(perHalf) else NA,
        width = mean(after[, 3] - after[, 1]), leaves = mean(leaves)))
    }
    result[[criterion]] <- rows
  }
  a <- result$squaredError; b <- result$pinball
  cat(sprintf("%s, n %d, %d features, minLeafSize %d, %d x 10-fold | pinball splits have the lower loss in %d of %d repeats\n",
              name, n, ncol(X), size, set$reps, sum(b$loss < a$loss), set$reps))
  print(signif(rbind(squaredError = colMeans(a), pinball = colMeans(b)), 4))
  cat("\n")
}
