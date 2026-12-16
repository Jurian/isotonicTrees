# Compares calibrated trees for quantiles with XGBoost under monotone
# constraints and the quantile loss, one model per level, on Boston and cpus.
# Reported: the pinball loss, the share of left-out responses inside the
# interval, the share of rows whose levels cross, and the number of pairs of
# rows that violate monotonicity among the pairs that are comparable.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.
#
# Corrected on 2026-12-16: all directions are stated by hand. For Boston dis and
# rad changed sign and indus, age and black are no longer constrained;
# the directions of cpus did not change. The pinball loss on Boston is now 0.986
# for the tree and 0.767 for XGBoost with 200 trees (was 0.967 and 0.836), with
# the package at commit d0cb143. Rows are comparable only when they agree on the
# features without a constraint, which leaves 60 pairs summed over folds and
# levels on Boston, so the count of violations there says little.

library(isotonicTrees)
suppressMessages(library(xgboost))
options(isotonicTrees.hints = FALSE)
cat("xgboost", as.character(packageVersion("xgboost")), "\n")
three <- c(0.1, 0.5, 0.9)
pinAll <- function(y, Q, levels) mean(vapply(seq_along(levels), function(j) mean(ifelse(y >= Q[, j], levels[j] * (y - Q[, j]), (1 - levels[j]) * (Q[, j] - y))), numeric(1)))
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
# Pairs of rows where the one lies at or below the other on every monotone feature, equals it on the other
# features and has the higher prediction
violations <- function(M, q, monotone) {
  count <- 0; comparable <- 0
  for (i in seq_len(nrow(M))) {
    row <- matrix(M[i, ], nrow(M), ncol(M), byrow = TRUE)
    above <- rowSums(M >= row) == ncol(M) & rowSums(M[, !monotone, drop = FALSE] != row[, !monotone, drop = FALSE]) == 0
    above[i] <- FALSE
    comparable <- comparable + sum(above)
    count <- count + sum(q[above] < q[i] - 1e-9)
  }
  c(count, comparable)
}
fitXgb <- function(M, y, monotone, alpha, rounds, eta, depth) {
  xgb.train(params = list(objective = "reg:quantileerror", quantile_alpha = alpha, monotone_constraints = as.numeric(monotone), tree_method = "hist",
                          max_depth = depth, eta = eta, min_child_weight = 7, nthread = 1), data = xgb.DMatrix(M, label = y), nrounds = rounds, verbose = 0)
}
sets <- list()
local({
  # The directions of Boston are stated by hand, as effects given the other features: the value rises with
  # zn, chas, rm and rad and falls with crim, nox, dis, tax, ptratio and lstat. The directions of indus,
  # age and black are unclear, so these three are not constrained.
  X <- MASS::Boston[, names(MASS::Boston) != "medv"]; y <- MASS::Boston$medv
  sets$Boston <<- list(X = mirror(X, c("crim", "nox", "dis", "tax", "ptratio", "lstat")), y = y, monotone = !names(X) %in% c("indus", "age", "black"))
  X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf)
  sets$cpus <<- list(X = mirror(X, "syct"), y = y, monotone = rep(TRUE, ncol(X)))
})
settings <- list("xgb one tree, depth 4" = c(1, 1, 4), "xgb one tree, depth 6" = c(1, 1, 6), "xgb 200 trees, depth 3" = c(200, 0.1, 3))
for (name in names(sets)) {
  X <- sets[[name]]$X; y <- sets[[name]]$y; n <- length(y); M <- as.matrix(X); monotone <- sets[[name]]$monotone
  methods <- c("our tree", names(settings)); rows <- list()
  for (rep in 1:2) {
    set.seed(2000 + rep); part <- sample(rep_len(1:10, n))
    Q <- lapply(methods, function(m) matrix(NA_real_, n, 3)); names(Q) <- methods
    viol <- lapply(methods, function(m) c(0, 0)); names(viol) <- methods
    for (v in 1:10) {
      out <- part == v
      set.seed(3000 + 10 * rep + v); tree <- isotonicTree(X[!out, ], y[!out], monotone = monotone, minLeafSize = 7, quantiles = quantileOptions(three, calibrate = "shift"))
      Q[["our tree"]][out, ] <- predict(tree, X[out, ], type = "quantile")
      for (j in 1:3) viol[["our tree"]] <- viol[["our tree"]] + violations(M, predict(tree, X, type = "quantile")[, j], monotone)
      for (m in names(settings)) {
        s <- settings[[m]]
        for (j in 1:3) {
          fit <- fitXgb(M[!out, ], y[!out], monotone, three[j], s[1], s[2], s[3])
          Q[[m]][out, j] <- predict(fit, xgb.DMatrix(M[out, , drop = FALSE]))
          viol[[m]] <- viol[[m]] + violations(M, predict(fit, xgb.DMatrix(M)), monotone)
        }
      }
    }
    for (m in methods) rows[[m]] <- rbind(rows[[m]], c(pin3 = pinAll(y, Q[[m]], three), inside = mean(y >= Q[[m]][, 1] & y <= Q[[m]][, 3]),
      crossing = mean(Q[[m]][, 1] > Q[[m]][, 2] + 1e-9 | Q[[m]][, 2] > Q[[m]][, 3] + 1e-9), violatingPairs = viol[[m]][1], comparablePairs = viol[[m]][2]))
  }
  cat(name, ", n ", n, ", 2 x 10-fold; pairs summed over folds and levels\n", sep = "")
  print(signif(do.call(rbind, lapply(rows, colMeans)), 4)); cat("\n")
}
