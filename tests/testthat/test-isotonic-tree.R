if (hasSuggested("MASS")) boston.data <- data.frame(boston.X, quartile = boston.y)

test_that("isotonicTree() grows a tree and runs ICT on it", {
  skipWithout("MASS")
  expect_identical(isotonicTree(boston.X, boston.y, minLeafSize = 20, prune = "none"),
                   ict(classificationTree(boston.X, boston.y, rep(TRUE, ncol(boston.X)), 20)))
  expect_identical(isotonicTree(boston.X, boston.y, monotone = c("rm", "lstat"), minLeafSize = 20, prune = "none"),
                   isotonicTree(boston.X, boston.y, monotone = names(boston.X) %in% c("rm", "lstat"), minLeafSize = 20, prune = "none"))
  expect_identical(isotonicTree(boston.X, boston.y, monotone = "rm", minLeafSize = 20, prune = "none")$monotone,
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
  skipWithout("MASS")
  formulaTree <- isotonicTree(quartile ~ ., data = boston.data, minLeafSize = 20, prune = "none")
  expect_identical(formulaTree, isotonicTree(boston.X, boston.y, minLeafSize = 20, prune = "none"))
  expect_identical(isotonicTree(quartile ~ rm + lstat, data = boston.data, minLeafSize = 20, prune = "none"),
                   isotonicTree(boston.X[c("rm", "lstat")], boston.y, minLeafSize = 20, prune = "none"))
  expect_identical(isotonicTree(quartile ~ . - crim - zn, data = boston.data, minLeafSize = 20, prune = "none"),
                   isotonicTree(boston.X[setdiff(names(boston.X), c("crim", "zn"))], boston.y, minLeafSize = 20, prune = "none"))
  expect_identical(isotonicTree(quartile ~ rm + lstat + chas, data = boston.data, monotone = c("rm", "lstat"),
                                minLeafSize = 20, prune = "none")$monotone,
                   c(rm = TRUE, lstat = TRUE, chas = FALSE))
  expect_identical(predict(formulaTree, boston.data), predict(formulaTree, boston.X))
})

test_that("formulas that are not supported, and other wrong calls, are refused", {
  skipWithout("MASS")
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

test_that("by default the size of the tree is selected by cross-validation", {
  skipWithout("MASS")
  set.seed(20)
  selected <- isotonicTree(boston.X, boston.y, minLeafSize = 20)
  set.seed(20)
  expected <- selectTree(pruneSequence(classificationTree(boston.X, boston.y, rep(TRUE, ncol(boston.X)), 20)),
                         boston.X, boston.y)
  expect_identical(selected, expected)
  expect_lte(sum(selected$nodes$leaf), sum(isotonicTree(boston.X, boston.y, minLeafSize = 20, prune = "none")$nodes$leaf))
  expect_output(print(selected), "Selected by 10-fold cross-validation: alpha")

  set.seed(21)
  viaFormula <- isotonicTree(quartile ~ ., data = boston.data, minLeafSize = 20, folds = 5, se = 1)
  set.seed(21)
  expect_identical(viaFormula, isotonicTree(boston.X, boston.y, minLeafSize = 20, folds = 5, se = 1))
  expect_identical(viaFormula$control$prune$folds, 5)
  expect_output(print(viaFormula), "1 SE rule")
  expect_error(isotonicTree(boston.X, boston.y, prune = "holdout"), "should be one of")
})
