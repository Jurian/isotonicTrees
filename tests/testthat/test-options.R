test_that("the option objects hold what they were given and refuse what cannot be meant", {
  q <- quantileOptions(c(0.1, 0.9), criterion = "pinball", calibrate = "none")
  expect_s3_class(q, "quantileOptions")
  expect_identical(unclass(q), list(levels = c(0.1, 0.9), criterion = "pinball", calibrate = "none"))
  expect_identical(unclass(quantileOptions(0.5)), list(levels = 0.5, criterion = "squaredError", calibrate = "spread"))
  expect_error(quantileOptions(), "levels must hold")
  expect_error(quantileOptions("high"), "levels must hold")
  expect_error(quantileOptions(numeric(0)), "levels must hold")
  expect_error(quantileOptions(0.5, criterion = "absolute"), "should be one of")
  expect_error(quantileOptions(0.5, calibrate = "yes"), "\"spread\", \"shift\" or \"none\"")
  expect_error(quantileOptions(0.5, calibrate = TRUE), "\"spread\", \"shift\" or \"none\"")
  expect_identical(quantileOptions(0.5, calibrate = "spread")$calibrate, "spread")
  expect_error(quantileOptions(0.5, calibrated = FALSE), "unused argument")

  expect_identical(unclass(pruneOptions()), list(method = "cv", folds = 10, se = 0))
  expect_identical(unclass(pruneOptions("none", folds = 5, se = 1)), list(method = "none", folds = 5, se = 1))
  expect_error(pruneOptions("other"), "should be one of")
  expect_error(pruneOptions(folds = 1), "folds must be")
  expect_error(pruneOptions(folds = 2.5), "folds must be")
  expect_error(pruneOptions(se = -1), "se must be")

  expect_identical(unclass(obliqueOptions()), list(method = "both", rowsPerFeature = 5))
  expect_identical(unclass(obliqueOptions("logistic", 10L)), list(method = "logistic", rowsPerFeature = 10))
  expect_error(obliqueOptions("ridge"), "should be one of")
  for (wrong in list(0, -1, NA, NaN, Inf, "5", c(5, 6), numeric(0))) {
    expect_error(obliqueOptions(rowsPerFeature = wrong), "rowsPerFeature must be")
  }
})

test_that("isotonicTree() takes a plain value or the option object in the same argument", {
  set.seed(61)
  n <- 240
  X <- data.frame(a = runif(n), b = runif(n))
  y <- X$a + X$b + rnorm(n, sd = 0.3)
  classes <- cut(y, quantile(y, 0:3 / 3), include.lowest = TRUE, labels = c("low", "mid", "high"))
  levels <- c(0.1, 0.5, 0.9)

  set.seed(1); plain <- isotonicTree(X, y, quantiles = levels)
  set.seed(1); expect_identical(isotonicTree(X, y, quantiles = quantileOptions(levels)), plain)
  set.seed(1); expect_identical(isotonicTree(X, y, quantiles = levels, prune = "cv"), plain)
  set.seed(1); expect_identical(isotonicTree(X, y, quantiles = levels, prune = pruneOptions()), plain)
  set.seed(1); expect_identical(isotonicTree(X, y, quantiles = levels, ict = "direct"), plain)
  expect_true(plain$control$prune$calibrated)

  expect_identical(isotonicTree(X, y, prune = pruneOptions("none")), isotonicTree(X, y, prune = "none"))
  expect_identical(isotonicTree(X, classes, prune = "none", ict = "original"),
                   ict(classificationTree(X, classes, c(TRUE, TRUE), 7), method = "original"))
  set.seed(2); few <- isotonicTree(X, y, prune = pruneOptions(folds = 4, se = 1))
  expect_identical(few$control$prune$folds, 4)
  expect_identical(few$control$prune$se, 1)

  expect_error(isotonicTree(X, y, quantiles = "high"), "quantiles must be NULL")
  expect_error(isotonicTree(X, y, prune = "sometimes"), "prune must be")
  expect_error(isotonicTree(X, y, prune = TRUE), "prune must be")
  expect_error(isotonicTree(X, y, ict = "other"), "ict must be")
  expect_error(isotonicTree(X, y, ict = pruneOptions()), "ict must be")
})

test_that("the splits are printed while growing only with the option for it", {
  X <- data.frame(a = c(1, 2, 3, 4, 5, 6, 7, 8))
  y <- c(1, 1, 2, 2, 5, 5, 6, 6)
  expect_silent(isotonicTree(X, y, minLeafSize = 2, prune = "none"))
  old <- options(isotonicTrees.verbose = TRUE)
  on.exit(options(old))
  expect_output(isotonicTree(X, y, minLeafSize = 2, prune = "none"))
})