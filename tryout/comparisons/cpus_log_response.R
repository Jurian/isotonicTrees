# Compares trees for quantiles of the cpus data that are fitted to the
# performance with trees that are fitted to its logarithm and turned back
# with exp(). All scores are on the scale of the performance: the pinball
# loss, the share of left-out responses inside the interval from q10 to q90,
# also for the lower and the higher half of the responses, and the width of
# the interval.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.

library(isotonicTrees)
options(isotonicTrees.hints = FALSE)
levels <- c(0.1, 0.5, 0.9)
pin <- function(y, q, l) mean(ifelse(y >= q, l * (y - q), (1 - l) * (q - y)))
X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf)
X$syct <- max(X$syct) - X$syct + min(X$syct)
n <- length(y); reps <- 6
for (size in c(7, 20)) for (criterion in c("squaredError", "pinball")) for (scale in c("original", "log")) {
  rows <- NULL
  for (rep in seq_len(reps)) {
    set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
    after <- matrix(NA_real_, n, 3); leaves <- numeric(10)
    for (v in 1:10) {
      out <- part == v
      set.seed(3000 + 10 * rep + v)
      response <- if (scale == "log") log(y[!out]) else y[!out]
      tree <- isotonicTree(X[!out, ], response, monotone = rep(TRUE, 6), minLeafSize = size, quantiles = quantileOptions(levels, criterion = criterion, calibrate = "shift"))
      at <- match(predict(tree, X[out, ], type = "node"), tree$nodes$node)
      q <- as.matrix(tree$nodes[at, c("q10", "q50", "q90")])
      after[out, ] <- if (scale == "log") exp(q) else q
      leaves[v] <- sum(tree$nodes$leaf)
    }
    inside <- y >= after[, 1] & y <= after[, 3]
    big <- y > median(y)
    rows <- rbind(rows, data.frame(loss = mean(c(pin(y, after[, 1], 0.1), pin(y, after[, 2], 0.5), pin(y, after[, 3], 0.9))),
      l10 = pin(y, after[, 1], 0.1), l50 = pin(y, after[, 2], 0.5), l90 = pin(y, after[, 3], 0.9),
      inside = mean(inside), insideLowY = mean(inside[!big]), insideHighY = mean(inside[big]),
      width = mean(after[, 3] - after[, 1]), medianWidth = median(after[, 3] - after[, 1]), leaves = mean(leaves)))
  }
  cat(sprintf("minLeafSize %2d  %-12s %-8s ", size, criterion, scale), paste(names(rows), signif(colMeans(rows), 3), collapse = "  "), "| loss per repeat:", signif(rows$loss, 3), "\n")
}
