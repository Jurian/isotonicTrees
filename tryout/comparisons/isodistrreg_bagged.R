# As isodistrreg.R, for Boston, cpus and a sample of diamonds, with the
# subsample aggregation of IDR (idrbag) at half and at a quarter of the rows.
# idrbag() of isodistrreg 0.6.0 stops now and then with an index that is out
# of bounds, so a failing fold is tried again with another seed and reported.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.
#
# Corrected on 2026-12-15: the directions of cut, colour and clarity of the
# diamonds came from their correlation with the price, which has the opposite
# sign of their effect at a given carat. With the directions stated by hand
# the CRPS of the grid on the diamonds is 352.7 for the tree, 341.5 for IDR and
# 347.6 for IDR aggregated over halves of the rows (package at commit 232c0bb).
#
# Corrected on 2026-12-16: all directions are stated by hand. For Boston dis and
# rad changed sign and indus, age and black are no longer constrained;
# the directions of cpus did not change. The CRPS of the grid on Boston is now
# 2.154 for the tree, 5.867 for IDR, and 5.411 and 5.302 for IDR aggregated over
# halves and quarters of the rows (was 2.136, 4.099, 3.953 and 4.412), with the
# package at commit d0cb143.

library(isotonicTrees)
suppressMessages(library(isodistrreg))
options(isotonicTrees.hints = FALSE)
three <- c(0.1, 0.5, 0.9); dense <- round(seq(0.05, 0.95, 0.05), 2)
pinAll <- function(y, Q, levels) mean(vapply(seq_along(levels), function(j) mean(ifelse(y >= Q[, j], levels[j] * (y - Q[, j]), (1 - levels[j]) * (Q[, j] - y))), numeric(1)))
crpsPoints <- function(y, Q) mean(vapply(seq_along(y), function(i) { q <- Q[i, ]; mean(abs(q - y[i])) - 0.5 * mean(abs(outer(q, q, "-"))) }, numeric(1)))
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
sets <- list()
local({
  # The directions of Boston are stated by hand, as effects given the other features: the value rises with
  # zn, chas, rm and rad and falls with crim, nox, dis, tax, ptratio and lstat. The directions of indus,
  # age and black are unclear, so these three are not constrained.
  X <- MASS::Boston[, names(MASS::Boston) != "medv"]; y <- MASS::Boston$medv
  sets$Boston <<- list(X = mirror(X, c("crim", "nox", "dis", "tax", "ptratio", "lstat")), y = y, monotone = !names(X) %in% c("indus", "age", "black"), reps = 2, b = 100)
  X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf)
  sets$cpus <<- list(X = mirror(X, "syct"), y = y, monotone = rep(TRUE, ncol(X)), reps = 2, b = 100)
  # The price rises with carat, cut and clarity and falls from colour D to J, given the other features.
  # The directions are stated by hand: the correlation of cut, colour and clarity with the price has the
  # opposite sign, because the better stones are smaller.
  set.seed(11); d <- as.data.frame(ggplot2::diamonds)[sample(nrow(ggplot2::diamonds), 2000), ]
  X <- d[c("carat", "cut", "color", "clarity", "depth", "table")]; y <- as.numeric(d$price)
  sets$diamonds <<- list(X = within(X, { cut <- as.numeric(cut); color <- 8 - as.numeric(color); clarity <- as.numeric(clarity) }), y = y, monotone = c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE), reps = 1, b = 25)
})
for (name in names(sets)) {
  set <- sets[[name]]; y <- set$y; n <- length(y); Xm <- set$X[, set$monotone, drop = FALSE]
  methods <- c("tree 7", "IDR", "IDR bag p 0.5", "IDR bag p 0.25")
  acc <- lapply(methods, function(m) NULL); names(acc) <- methods; seconds <- setNames(numeric(length(methods)), methods)
  for (rep in seq_len(set$reps)) {
    set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
    Q3 <- lapply(methods, function(m) matrix(NA_real_, n, 3)); QD <- lapply(methods, function(m) matrix(NA_real_, n, length(dense))); names(Q3) <- names(QD) <- methods
    for (v in 1:10) {
      out <- part == v
      seconds["tree 7"] <- seconds["tree 7"] + system.time({
        set.seed(3000 + 10 * rep + v); t3 <- isotonicTree(set$X[!out, , drop = FALSE], y[!out], monotone = set$monotone, minLeafSize = 7, quantiles = quantileOptions(three, calibrate = "shift"))
        set.seed(3000 + 10 * rep + v); tD <- isotonicTree(set$X[!out, , drop = FALSE], y[!out], monotone = set$monotone, minLeafSize = 7, quantiles = quantileOptions(dense, calibrate = "shift"))
      })[["elapsed"]]
      Q3[["tree 7"]][out, ] <- predict(t3, set$X[out, , drop = FALSE], type = "quantile"); QD[["tree 7"]][out, ] <- predict(tD, set$X[out, , drop = FALSE], type = "quantile")
      preds <- list()
      seconds["IDR"] <- seconds["IDR"] + system.time(preds[["IDR"]] <- predict(idr(y = y[!out], X = Xm[!out, , drop = FALSE], progress = FALSE), data = Xm[out, , drop = FALSE]))[["elapsed"]]
      for (p in c(0.5, 0.25)) {
        m <- paste("IDR bag p", p)
        set.seed(4000 + 10 * rep + v)
        seconds[m] <- seconds[m] + system.time({
          got <- NULL; try <- 0
          while (is.null(got) && try < 8) {
            try <- try + 1
            got <- tryCatch(idrbag(y = y[!out], X = Xm[!out, , drop = FALSE], newdata = Xm[out, , drop = FALSE], b = set$b, p = p, progress = FALSE, seed = as.integer(4000 + 100 * rep + 10 * v + try)),
                            error = function(e) { cat("RESULT failed:", name, m, "fold", v, "try", try, substr(conditionMessage(e), 1, 60), "\n"); NULL })
          }
          preds[[m]] <- got
        })[["elapsed"]]
      }
      for (m in names(preds)) { Q3[[m]][out, ] <- qpred(preds[[m]], quantiles = three); QD[[m]][out, ] <- qpred(preds[[m]], quantiles = dense) }
    }
    for (m in methods) acc[[m]] <- rbind(acc[[m]], data.frame(pin3 = pinAll(y, Q3[[m]], three), inside = mean(y >= Q3[[m]][, 1] & y <= Q3[[m]][, 3]),
      width = mean(Q3[[m]][, 3] - Q3[[m]][, 1]), crpsGrid = crpsPoints(y, QD[[m]])))
  }
  cat(sprintf("RESULT %s, n %d, %d subsamples, %d x 10-fold\n", name, n, set$b, set$reps))
  table <- cbind(do.call(rbind, lapply(acc, colMeans)), seconds = seconds / set$reps)
  cat(paste("RESULT", capture.output(print(signif(table, 4)))), sep = "\n")
}
