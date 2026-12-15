# Compares calibrated trees for quantiles with XGBoost under monotone
# constraints and the quantile loss, one model per level, on Boston and cpus.
# Reported: the pinball loss, the share of left-out responses inside the
# interval, the share of rows whose levels cross, and the number of pairs of
# rows that violate monotonicity among the pairs that are comparable.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.

library(isotonicTrees)
suppressMessages(library(xgboost))
options(isotonicTrees.hints = FALSE)
cat("xgboost", as.character(packageVersion("xgboost")), "\n")
three <- c(0.1, 0.5, 0.9)
pinAll <- function(y, Q, levels) mean(vapply(seq_along(levels), function(j) mean(ifelse(y >= Q[, j], levels[j] * (y - Q[, j]), (1 - levels[j]) * (Q[, j] - y))), numeric(1)))
flip <- function(X, y, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- if (cor(x, y) < 0) max(x) - x + min(x) else x }; X }
# Pairs of rows where the one lies at or below the other on every feature and has the higher prediction
violations <- function(M, q) {
  count <- 0; comparable <- 0
  for (i in seq_len(nrow(M))) {
    above <- rowSums(M >= matrix(M[i, ], nrow(M), ncol(M), byrow = TRUE)) == ncol(M)
    above[i] <- FALSE
    comparable <- comparable + sum(above)
    count <- count + sum(q[above] < q[i] - 1e-9)
  }
  c(count, comparable)
}
fitXgb <- function(M, y, alpha, rounds, eta, depth) {
  xgb.train(params = list(objective = "reg:quantileerror", quantile_alpha = alpha, monotone_constraints = rep(1, ncol(M)), tree_method = "hist",
                          max_depth = depth, eta = eta, min_child_weight = 7, nthread = 1), data = xgb.DMatrix(M, label = y), nrounds = rounds, verbose = 0)
}
sets <- list()
local({
  X <- MASS::Boston[, names(MASS::Boston) != "medv"]; y <- MASS::Boston$medv
  sets$Boston <<- list(X = flip(X, y, names(X)), y = y)
  X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf)
  sets$cpus <<- list(X = flip(X, y, names(X)), y = y)
})
settings <- list("xgb one tree, depth 4" = c(1, 1, 4), "xgb one tree, depth 6" = c(1, 1, 6), "xgb 200 trees, depth 3" = c(200, 0.1, 3))
for (name in names(sets)) {
  X <- sets[[name]]$X; y <- sets[[name]]$y; n <- length(y); M <- as.matrix(X)
  methods <- c("our tree", names(settings)); rows <- list()
  for (rep in 1:2) {
    set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
    Q <- lapply(methods, function(m) matrix(NA_real_, n, 3)); names(Q) <- methods
    viol <- lapply(methods, function(m) c(0, 0)); names(viol) <- methods
    for (v in 1:10) {
      out <- part == v
      set.seed(3000 + 10 * rep + v); tree <- isotonicTree(X[!out, ], y[!out], minLeafSize = 7, quantiles = quantileOptions(three, calibrate = "shift"))
      Q[["our tree"]][out, ] <- predict(tree, X[out, ], type = "quantile")
      for (j in 1:3) viol[["our tree"]] <- viol[["our tree"]] + violations(M, predict(tree, X, type = "quantile")[, j])
      for (m in names(settings)) {
        s <- settings[[m]]
        for (j in 1:3) {
          fit <- fitXgb(M[!out, ], y[!out], three[j], s[1], s[2], s[3])
          Q[[m]][out, j] <- predict(fit, xgb.DMatrix(M[out, , drop = FALSE]))
          viol[[m]] <- viol[[m]] + violations(M, predict(fit, xgb.DMatrix(M)))
        }
      }
    }
    for (m in methods) rows[[m]] <- rbind(rows[[m]], c(pin3 = pinAll(y, Q[[m]], three), inside = mean(y >= Q[[m]][, 1] & y <= Q[[m]][, 3]),
      crossing = mean(Q[[m]][, 1] > Q[[m]][, 2] + 1e-9 | Q[[m]][, 2] > Q[[m]][, 3] + 1e-9), violatingPairs = viol[[m]][1], comparablePairs = viol[[m]][2]))
  }
  cat(name, ", n ", n, ", 2 x 10-fold; pairs summed over folds and levels\n", sep = "")
  print(signif(do.call(rbind, lapply(rows, colMeans)), 4)); cat("\n")
}
