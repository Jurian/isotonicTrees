# Counts the pairs that violate monotonicity and their largest size for
# XGBoost under monotone constraints on the whole cpus data, with the squared
# error as a control and with the quantile loss at level 0.9.
#
# Run on 2026-12-15 with the package at commit 314aa7f. Scratch code that is
# kept so that the numbers can be reproduced.

suppressMessages(library(xgboost))
X <- MASS::cpus[, c("syct", "mmin", "mmax", "cach", "chmin", "chmax")]; y <- as.numeric(MASS::cpus$perf); X$syct <- max(X$syct) - X$syct + min(X$syct); M <- as.matrix(X)
size <- function(q) { worst <- 0; count <- 0; for (i in seq_len(nrow(M))) { above <- rowSums(M >= matrix(M[i, ], nrow(M), ncol(M), byrow = TRUE)) == ncol(M); d <- q[i] - q[above]; count <- count + sum(d > 1e-9); worst <- max(worst, d) }; c(pairs = count, largest = worst) }
for (objective in c("reg:squarederror", "reg:quantileerror")) for (s in list(c(1, 1, 4), c(200, 0.1, 3))) {
  params <- list(objective = objective, monotone_constraints = rep(1, 6), tree_method = "hist", max_depth = s[3], eta = s[2], min_child_weight = 7, nthread = 1)
  if (objective == "reg:quantileerror") params$quantile_alpha <- 0.9
  fit <- xgb.train(params = params, data = xgb.DMatrix(M, label = y), nrounds = s[1], verbose = 0)
  cat(sprintf("%-18s %3d trees: ", objective, s[1]), paste(names(size(1)), signif(size(predict(fit, xgb.DMatrix(M))), 4), collapse = "  "), " | range of predictions", signif(range(predict(fit, xgb.DMatrix(M))), 4), "\n")
}