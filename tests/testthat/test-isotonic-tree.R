boston.data <- data.frame(boston.X, quartile = boston.y)

test_that("isotonicTree() grows a tree and runs ICT on it", {
  expect_identical(isotonicTree(boston.X, boston.y, minLeafSize = 20),
                   ict(classificationTree(boston.X, boston.y, rep(TRUE, ncol(boston.X)), 20)))
  expect_identical(isotonicTree(boston.X, boston.y, monotone = c("rm", "lstat"), minLeafSize = 20),
                   isotonicTree(boston.X, boston.y, monotone = names(boston.X) %in% c("rm", "lstat"), minLeafSize = 20))
  expect_identical(isotonicTree(boston.X, boston.y, monotone = "rm", minLeafSize = 20)$monotone,
                   setNames(names(boston.X) == "rm", names(boston.X)))
})

test_that("plain factors are left out of the default constraint with a message", {
  expect_identical(conditionsOf(isotonicTree(credit.X, credit.y, minLeafSize = 2)), "message")
  # A plain factor marked monotone explicitly gives a warning
  expect_identical(conditionsOf(isotonicTree(credit.X, credit.y, monotone = c("age", "married"), minLeafSize = 2)),
                   "warning")
  # Ordered factors are monotone without a word
  expect_identical(conditionsOf(isotonicTree(credit.ordered, credit.y, minLeafSize = 2)), character(0))
  expect_error(isotonicTree(credit.X, credit.y, monotone = "salary"), "monotone names columns")

  quiet <- suppressMessages(isotonicTree(credit.X, credit.y, minLeafSize = 2))
  ordered <- isotonicTree(credit.ordered, credit.y, minLeafSize = 2)
  expect_identical(unname(quiet$monotone), c(TRUE, FALSE, FALSE, TRUE))
  expect_identical(unname(ordered$monotone), rep(TRUE, 4))
  expect_identical(ordered$features$married$type, "ordered")
  expect_identical(quiet$features$married$type, "factor")
  expectConsistentPredictions(ordered, credit.ordered, credit.y)
})

test_that("a formula gives the same tree as the data frame and the factor", {
  formulaTree <- isotonicTree(quartile ~ ., data = boston.data, minLeafSize = 20)
  expect_identical(formulaTree, isotonicTree(boston.X, boston.y, minLeafSize = 20))
  expect_identical(isotonicTree(quartile ~ rm + lstat, data = boston.data, minLeafSize = 20),
                   isotonicTree(boston.X[c("rm", "lstat")], boston.y, minLeafSize = 20))
  expect_identical(isotonicTree(quartile ~ . - crim - zn, data = boston.data, minLeafSize = 20),
                   isotonicTree(boston.X[setdiff(names(boston.X), c("crim", "zn"))], boston.y, minLeafSize = 20))
  expect_identical(isotonicTree(quartile ~ rm + lstat + chas, data = boston.data, monotone = c("rm", "lstat"),
                                minLeafSize = 20)$monotone,
                   c(rm = TRUE, lstat = TRUE, chas = FALSE))
  expect_identical(predict(formulaTree, boston.data), predict(formulaTree, boston.X))
})

test_that("formulas that are not supported, and other wrong calls, are refused", {
  expect_error(isotonicTree(quartile ~ log(crim) + rm, data = boston.data), "Not supported: log(crim)", fixed = TRUE)
  expect_error(isotonicTree(quartile ~ rm * lstat, data = boston.data), "Not supported: rm:lstat", fixed = TRUE)
  expect_error(isotonicTree(~ rm, data = boston.data), "left side")
  expect_error(isotonicTree(log(quartile) ~ rm, data = boston.data), "left side")
  expect_error(isotonicTree(quartile ~ nothere, data = boston.data), "Not supported: nothere")
  expect_error(isotonicTree(quartile ~ rm), "data must be a data frame")
  expect_error(isotonicTree(quartile ~ rm, data = boston.data, monotone = "lstat"), "monotone names columns")
  expect_error(isotonicTree(as.matrix(boston.X), boston.y), "x must be a data frame or a formula")
  expect_warning(isotonicTree(quartile ~ rm, data = boston.data, minleafsize = 3), "minleafsize")
})