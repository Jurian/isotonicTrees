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
  showHints()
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

test_that("the response of a formula may be computed from the columns of the data", {
  set.seed(9)
  data <- data.frame(a = runif(60), b = runif(60))
  data$y <- exp(data$a + data$b + rnorm(60, sd = 0.2))
  X <- data[c("a", "b")]
  grow <- function(...) isotonicTree(..., minLeafSize = 8, prune = "none")

  # The dot leaves y out of the features, and new data does not need y
  logged <- grow(log(y) ~ ., data = data)
  expect_identical(logged, grow(X, log(data$y)))
  expect_identical(predict(logged, X), predict(logged, data))

  # A name that is not a column is found where the formula was written
  unit <- 10
  expect_identical(grow(I(y / unit) ~ a + b, data = data), grow(X, data$y / 10))
  expect_identical(grow(cut(y, c(0, 2, 4, Inf)) ~ ., data = data), grow(X, cut(data$y, c(0, 2, 4, Inf))))

  expect_error(grow(log(z) ~ a, data = data), "must be a column of data or be computed from one")
  expect_error(grow(log(y + z) ~ a, data = data), "log(y + z), cannot be computed", fixed = TRUE)
  expect_error(grow(mean(y) ~ a, data = data), "one value per row")
  expect_error(grow(log(y * 0) ~ a, data = data), "missing or infinite")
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
  viaFormula <- isotonicTree(quartile ~ ., data = boston.data, minLeafSize = 20, prune = pruneOptions(folds = 5, se = 1))
  set.seed(21)
  expect_identical(viaFormula, isotonicTree(boston.X, boston.y, minLeafSize = 20, prune = pruneOptions(folds = 5, se = 1)))
  expect_identical(viaFormula$control$prune$folds, 5)
  expect_output(print(viaFormula), "1 SE rule")
  expect_error(isotonicTree(boston.X, boston.y, prune = "holdout"), "prune must be")
})

test_that("isotonicTree() passes the ICT method on to ict()", {
  set.seed(8)
  n <- 300
  X <- data.frame(a = runif(n), b = runif(n))
  y <- cut(X$a + X$b + rnorm(n, sd = 0.8), 4, labels = c("c1", "c2", "c3", "c4"))

  original <- isotonicTree(X, y, minLeafSize = 8, prune = "none", ict = "original")
  direct <- isotonicTree(X, y, minLeafSize = 8, prune = "none", ict = "direct")
  # The direct method is the default
  expect_identical(isotonicTree(X, y, minLeafSize = 8, prune = "none")$control$ict$method, "direct")
  expect_identical(original$control$ict$method, "original")
  expect_identical(direct$control$ict$method, "direct")
  expect_identical(predict(direct, X), predict(relabel(classificationTree(X, y, c(TRUE, TRUE), 8)), X))

  set.seed(3)
  selected <- isotonicTree(y ~ a + b, data = data.frame(X, y = y), minLeafSize = 8, prune = pruneOptions(folds = 5), ict = "direct")
  expect_identical(selected$control$ict$method, "direct")
  expect_equal(nrow(monotoneViolations(selected)), 0)
})

test_that("a regression tree is always made monotone directly, with a message when the original algorithm is asked for", {
  showHints()
  set.seed(8)
  n <- 300
  X <- data.frame(a = runif(n), b = runif(n))
  y <- X$a + X$b + rnorm(n, sd = 0.8)
  grown <- regressionTree(X, y, c(TRUE, TRUE), 8)

  expect_message(asked <- ict(grown, method = "original"), "always made monotone by the direct method")
  expect_identical(conditionsOf(ict(grown)), character(0))
  expect_identical(conditionsOf(ict(grown, method = "direct")), character(0))
  expect_identical(asked$nodes, ict(grown)$nodes)
  expect_identical(asked$control$ict$method, "direct")

  # isotonicTree() leaves the method out for a regression tree
  expect_identical(conditionsOf(isotonicTree(X, y, minLeafSize = 8, prune = "none", ict = "original")), character(0))
})

test_that("the hints of a call come as one message that can be switched off", {
  set.seed(4)
  n <- 120
  X <- data.frame(a = runif(n), f = factor(sample(c("u", "v"), n, replace = TRUE)))
  y <- as.numeric(cut(X$a + rnorm(n, sd = 0.3), 3))
  grow <- function() isotonicTree(X, y, minLeafSize = 8, prune = "none")

  # Hints are off during the tests
  expect_identical(conditionsOf(grow()), character(0))

  # Two hints, the response that looks like classes and the plain factor, in one message
  showHints()
  expect_identical(conditionsOf(grow()), "message")
  text <- capture_messages(grow())
  expect_length(text, 1)
  expect_match(text, "isotonicTree\\(\\) has 2 hints:")
  expect_match(text, "- y is numeric, so a regression tree is grown")
  expect_match(text, "- Plain factors are not constrained to be monotone: f")
  expect_match(text, "options\\(isotonicTrees.hints = FALSE\\)")

  # A hint has its own class, so it can be silenced apart from other messages
  caught <- tryCatch(grow(), isotonicTreesHint = function(hint) hint)
  expect_s3_class(caught, "isotonicTreesHint")
  expect_s3_class(caught, "message")
  expect_identical(conditionsOf(suppressMessages(grow(), classes = "isotonicTreesHint")), character(0))
  expect_identical(conditionsOf(suppressMessages(grow())), character(0))

  # A single hint comes without the list
  single <- capture_messages(isotonicTree(X["a"], y, minLeafSize = 8, prune = "none"))
  expect_false(grepl("has [0-9]+ hints", single))
  expect_match(single, "^y is numeric, so a regression tree is grown")

  # The order of the classes of a factor response gives no hint. print() shows it.
  words <- factor(c("low", "medium", "high")[y])
  expect_identical(conditionsOf(tree <- isotonicTree(X["a"], words, minLeafSize = 8, prune = "none")), character(0))
  expect_true(any(capture.output(print(tree)) == "Classes: high < low < medium "))

  # The hints do not change the tree
  shown <- suppressMessages(grow())
  options(isotonicTrees.hints = FALSE)
  expect_identical(grow()$nodes, shown$nodes)
})
