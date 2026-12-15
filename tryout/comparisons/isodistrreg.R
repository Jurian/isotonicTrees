# Compares calibrated trees for quantiles with isotonic distributional
# regression (package isodistrreg) on seven data sets, on the same folds. IDR
# gets the monotone features only, since it needs an order on every feature.
# Reported: the pinball loss at the levels 0.1, 0.5 and 0.9, the share of
# left-out responses inside that interval, the pinball loss and the CRPS of a
# grid of 19 levels, the CRPS of the full distribution of IDR, and seconds.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.
#
# Corrected on 2026-12-15: the directions of cut, colour and clarity of the
# diamonds came from their correlation with the price, which has the opposite
# sign of their effect at a given carat. With the directions stated by hand
# the CRPS of the grid on the diamonds is 352.7 for the tree with minLeafSize 7
# and 341.5 for IDR, where the wrong directions gave 639 and 683 (package at
# commit 232c0bb).

library(isotonicTrees)
suppressMessages(library(isodistrreg))
options(isotonicTrees.hints = FALSE)
three <- c(0.1, 0.5, 0.9); dense <- round(seq(0.05, 0.95, 0.05), 2)
pinAll <- function(y, Q, levels) mean(vapply(seq_along(levels), function(j) mean(ifelse(y >= Q[, j], levels[j] * (y - Q[, j]), (1 - levels[j]) * (Q[, j] - y))), numeric(1)))
crpsPoints <- function(y, Q) mean(vapply(seq_along(y), function(i) { q <- Q[i, ]; mean(abs(q - y[i])) - 0.5 * mean(abs(outer(q, q, "-"))) }, numeric(1)))
flip <- function(X, y, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- if (cor(x, y) < 0) max(x) - x + min(x) else x }; X }
sets <- list()
local({
  X <- MASS::Boston[, names(MASS::Boston) != "medv"]; y <- MASS::Boston$medv
  sets$Boston <<- list(X = flip(X, y, names(X)), y = y, monotone = rep(TRUE, ncol(X)), reps = 2)
  X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf)
  sets$cpus <<- list(X = flip(X, y, names(X)), y = y, monotone = rep(TRUE, ncol(X)), reps = 2)
  # The price rises with carat, cut and clarity and falls from colour D to J, given the other features.
  # The directions are stated by hand: the correlation of cut, colour and clarity with the price has the
  # opposite sign, because the better stones are smaller.
  set.seed(11); d <- as.data.frame(ggplot2::diamonds)[sample(nrow(ggplot2::diamonds), 2000), ]
  X <- d[c("carat", "cut", "color", "clarity", "depth", "table")]; y <- as.numeric(d$price)
  sets$diamonds <<- list(X = within(X, { cut <- as.numeric(cut); color <- 8 - as.numeric(color); clarity <- as.numeric(clarity) }), y = y, monotone = c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE), reps = 1)
  d <- carData::SLID[stats::complete.cases(carData::SLID), ]
  X <- d[c("education", "age", "sex", "language")]; y <- d$wages
  sets$SLID <<- list(X = flip(X, y, "education"), y = y, monotone = c(TRUE, FALSE, FALSE, FALSE), reps = 1)
  d <- carData::Salaries
  X <- data.frame(rank = match(d$rank, c("AsstProf", "AssocProf", "Prof")), d[c("yrs.since.phd", "yrs.service", "discipline", "sex")]); y <- as.numeric(d$salary)
  sets$Salaries <<- list(X = flip(X, y, c("rank", "yrs.since.phd", "yrs.service")), y = y, monotone = c(TRUE, TRUE, TRUE, FALSE, FALSE), reps = 2)
  d <- as.data.frame(datasets::ChickWeight)
  sets$ChickWeight <<- list(X = data.frame(Time = d$Time, Diet = factor(d$Diet, ordered = FALSE)), y = as.numeric(d$weight), monotone = c(TRUE, FALSE), reps = 2)
  d <- as.data.frame(ggplot2::mpg)
  X <- data.frame(displ = d$displ, cyl = as.numeric(d$cyl), year = as.numeric(d$year), class = factor(d$class), drv = factor(d$drv)); y <- as.numeric(d$hwy)
  sets$mpg <<- list(X = flip(X, y, c("displ", "cyl")), y = y, monotone = c(TRUE, TRUE, FALSE, FALSE, FALSE), reps = 2)
})
for (name in names(sets)) {
  set <- sets[[name]]; y <- set$y; n <- length(y)
  Xm <- set$X[, set$monotone, drop = FALSE]
  variants <- list("tree 7" = list(X = set$X, mono = set$monotone, size = 7), "tree 20" = list(X = set$X, mono = set$monotone, size = 20))
  if (!all(set$monotone)) variants[["tree 20, monotone features only"]] <- list(X = Xm, mono = rep(TRUE, ncol(Xm)), size = 20)
  methods <- c(names(variants), "IDR")
  acc <- lapply(methods, function(m) NULL); names(acc) <- methods; seconds <- setNames(numeric(length(methods)), methods)
  for (rep in seq_len(set$reps)) {
    set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
    Q3 <- lapply(methods, function(m) matrix(NA_real_, n, 3)); QD <- lapply(methods, function(m) matrix(NA_real_, n, length(dense))); names(Q3) <- names(QD) <- methods
    idrCrps <- numeric(n)
    for (v in 1:10) {
      out <- part == v
      for (m in names(variants)) {
        k <- variants[[m]]
        seconds[m] <- seconds[m] + system.time({
          set.seed(3000 + 10 * rep + v); t3 <- isotonicTree(k$X[!out, , drop = FALSE], y[!out], monotone = k$mono, minLeafSize = k$size, quantiles = quantileOptions(three, calibrate = "shift"))
          set.seed(3000 + 10 * rep + v); tD <- isotonicTree(k$X[!out, , drop = FALSE], y[!out], monotone = k$mono, minLeafSize = k$size, quantiles = quantileOptions(dense, calibrate = "shift"))
        })[["elapsed"]]
        Q3[[m]][out, ] <- predict(t3, k$X[out, , drop = FALSE], type = "quantile")
        QD[[m]][out, ] <- predict(tD, k$X[out, , drop = FALSE], type = "quantile")
      }
      seconds["IDR"] <- seconds["IDR"] + system.time({ fit <- idr(y = y[!out], X = Xm[!out, , drop = FALSE]); pred <- predict(fit, data = Xm[out, , drop = FALSE]) })[["elapsed"]]
      Q3$IDR[out, ] <- qpred(pred, quantiles = three); QD$IDR[out, ] <- qpred(pred, quantiles = dense)
      idrCrps[out] <- crps(pred, y[out])
    }
    for (m in methods) acc[[m]] <- rbind(acc[[m]], data.frame(pin3 = pinAll(y, Q3[[m]], three), inside = mean(y >= Q3[[m]][, 1] & y <= Q3[[m]][, 3]),
      width = mean(Q3[[m]][, 3] - Q3[[m]][, 1]), pinDense = pinAll(y, QD[[m]], dense), crpsGrid = crpsPoints(y, QD[[m]]), crpsFull = if (m == "IDR") mean(idrCrps) else NA))
  }
  cat(sprintf("%s, n %d, %d features of which %d monotone, %d x 10-fold\n", name, n, ncol(set$X), sum(set$monotone), set$reps))
  table <- do.call(rbind, lapply(acc, colMeans)); table <- cbind(table, seconds = seconds / set$reps)
  print(signif(table, 4)); cat("\n")
}
