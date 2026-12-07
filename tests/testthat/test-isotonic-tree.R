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

test_that("isotonicTree() passes the ICT method on to ict()", {
  set.seed(8)
  n <- 300
  X <- data.frame(a = runif(n), b = runif(n))
  y <- cut(X$a + X$b + rnorm(n, sd = 0.8), 4, labels = c("c1", "c2", "c3", "c4"))

  loop <- isotonicTree(X, y, minLeafSize = 8, prune = "none")
  direct <- isotonicTree(X, y, minLeafSize = 8, prune = "none", ictMethod = "direct")
  expect_identical(loop$control$ict$method, "loop")
  expect_identical(direct$control$ict$method, "direct")
  expect_identical(predict(direct, X), predict(relabel(classificationTree(X, y, c(TRUE, TRUE), 8)), X))

  set.seed(3)
  selected <- isotonicTree(y ~ a + b, data = data.frame(X, y = y), minLeafSize = 8, folds = 5, ictMethod = "direct")
  expect_identical(selected$control$ict$method, "direct")
  expect_equal(nrow(monotoneViolations(selected)), 0)
  expect_error(isotonicTree(X, y, ictMethod = "other"))
})

test_that("a regression tree is always made monotone directly, with a message when the loop is asked for", {
  showHints()
  set.seed(8)
  n <- 300
  X <- data.frame(a = runif(n), b = runif(n))
  y <- X$a + X$b + rnorm(n, sd = 0.8)
  grown <- regressionTree(X, y, c(TRUE, TRUE), 8)

  expect_message(asked <- ict(grown, method = "loop"), "always made monotone by the direct method")
  expect_identical(conditionsOf(ict(grown)), character(0))
  expect_identical(conditionsOf(ict(grown, method = "direct")), character(0))
  expect_identical(asked$nodes, ict(grown)$nodes)
  expect_identical(asked$control$ict$method, "direct")

  # isotonicTree() leaves the method out for a regression tree
  expect_identical(conditionsOf(isotonicTree(X, y, minLeafSize = 8, prune = "none", ictMethod = "loop")), character(0))
})

test_that("a plain factor response with levels in alphabetical order gets a message that names the order", {
  showHints()
  set.seed(4)
  n <- 120
  X <- data.frame(a = runif(n), b = runif(n))
  score <- X$a + X$b + rnorm(n, sd = 0.3)
  words <- as.character(cut(score, 3, labels = c("low", "medium", "high")))
  grow <- function(y) isotonicTree(X, y, minLeafSize = 8, prune = "none")

  # factor() sorts the levels: high < low < medium
  expect_message(grow(factor(words)), "ordered by its levels: high < low < medium")
  expect_message(grow(factor(words)), "factor\\(y, levels = ...\\)")

  # A stated order, an ordered factor, two classes and levels that are numbers
  expect_identical(conditionsOf(grow(factor(words, levels = c("low", "medium", "high")))), character(0))
  expect_identical(conditionsOf(grow(ordered(words))), character(0))
  expect_identical(conditionsOf(grow(factor(ifelse(score > 1, "yes", "no")))), character(0))
  expect_identical(conditionsOf(grow(factor(as.integer(cut(score, 4))))), character(0))

  # The message does not change the tree
  expect_identical(suppressMessages(grow(factor(words)))$nodes, grow(ordered(words))$nodes)
  expect_identical(classOrderHint(ordered(words)), character(0))
})

test_that("the hints of a call come as one message that can be switched off", {
  set.seed(4)
  n <- 120
  X <- data.frame(a = runif(n), f = factor(sample(c("u", "v"), n, replace = TRUE)))
  y <- factor(as.character(cut(X$a + rnorm(n, sd = 0.3), 3, labels = c("low", "medium", "high"))))
  grow <- function() isotonicTree(X, y, minLeafSize = 8, prune = "none")

  # Hints are off during the tests
  expect_identical(conditionsOf(grow()), character(0))

  # Two hints, the order of the classes and the plain factor, in one message
  showHints()
  expect_identical(conditionsOf(grow()), "message")
  text <- capture_messages(grow())
  expect_length(text, 1)
  expect_match(text, "isotonicTree\\(\\) has 2 hints:")
  expect_match(text, "- y is a factor without a stated order")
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
  expect_match(single, "^y is a factor without a stated order")

  # The hints do not change the tree
  options(isotonicTrees.hints = FALSE)
  expect_identical(grow()$nodes, suppressMessages({ options(isotonicTrees.hints = TRUE); grow() })$nodes)
})
