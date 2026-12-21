# isotonicTree() on a numeric response, and the choice of the type of tree

set.seed(61)
itr.n <- 400
itr.X <- data.frame(a = runif(itr.n), b = runif(itr.n), c = runif(itr.n),
                    f = factor(sample(letters[1:4], itr.n, replace = TRUE)))
itr.y <- itr.X$a + itr.X$b + (itr.X$f %in% c("a", "b")) * 0.5 + rnorm(itr.n, sd = 0.5)
itr.data <- cbind(itr.X, y = itr.y)

test_that("a numeric response gives a regression tree and a factor a classification tree", {
  showHints()
  set.seed(62)
  expect_message(tree <- isotonicTree(itr.X, itr.y), "Plain factors are not constrained")
  expect_s3_class(tree, "isotonicTree")
  expect_identical(tree$type, "regression")
  expect_identical(unname(tree$monotone), c(TRUE, TRUE, TRUE, FALSE))
  expect_equal(nrow(monotoneViolations(tree)), 0)
  expect_identical(tree$control$prune$method, "cv")

  classes <- cut(itr.y, 3, labels = c("low", "middle", "high"))
  set.seed(62)
  classified <- suppressMessages(isotonicTree(itr.X, classes))
  expect_identical(classified$type, "classification")

  # An integer response is numeric
  whole <- suppressMessages(isotonicTree(itr.X, as.integer(round(itr.y * 3)), prune = "none"))
  expect_identical(whole$type, "regression")
})

test_that("isotonicTree() on a numeric response is the pipeline of its parts", {
  monotone <- c(TRUE, TRUE, FALSE, FALSE)
  grown <- regressionTree(itr.X, itr.y, monotone, 10)

  unpruned <- isotonicTree(itr.X, itr.y, monotone = monotone, minLeafSize = 10, prune = "none")
  expect_identical(unpruned$nodes, ict(grown)$nodes)
  expect_null(unpruned$control$prune)

  set.seed(63)
  selected <- isotonicTree(itr.X, itr.y, monotone = monotone, minLeafSize = 10, prune = pruneOptions(folds = 5, se = 1))
  set.seed(63)
  expected <- selectTree(pruneSequence(grown), itr.X, itr.y, prune = pruneOptions(folds = 5, se = 1))
  expect_identical(selected, expected)
  expect_identical(predict(selected, itr.X), predict(expected, itr.X))
})

test_that("the formula interface grows the same regression tree", {
  set.seed(64)
  fromFormula <- isotonicTree(y ~ a + b + c, data = itr.data, minLeafSize = 10, prune = pruneOptions(folds = 5))
  set.seed(64)
  fromFrame <- isotonicTree(itr.X[c("a", "b", "c")], itr.y, minLeafSize = 10, prune = pruneOptions(folds = 5))
  expect_identical(fromFormula, fromFrame)

  set.seed(64)
  named <- suppressMessages(isotonicTree(y ~ ., data = itr.data, monotone = c("a", "b"), prune = "none",
                                         type = "regression"))
  expect_identical(named$type, "regression")
  expect_identical(names(named$features), c("a", "b", "c", "f"))
  expect_identical(unname(named$monotone), c(TRUE, TRUE, FALSE, FALSE))

  output <- capture.output(print(fromFormula))
  expect_match(output[1], "^Isotonic regression tree: ")
})

test_that("a stated type must fit the response", {
  classes <- cut(itr.y, 3, labels = c("low", "middle", "high"))
  expect_error(isotonicTree(itr.X, itr.y, type = "classification"), "needs a factor as y")
  expect_error(isotonicTree(y ~ a + b, data = itr.data, type = "classification"), "needs a factor as y")
  expect_error(isotonicTree(itr.X, classes, type = "regression"), "needs a numeric or integer vector")
  expect_error(isotonicTree(itr.X, itr.y, type = "other"), "should be one of")

  # A stated type that fits changes nothing
  stated <- isotonicTree(itr.X[c("a", "b")], classes, type = "classification", prune = "none")
  expect_identical(stated, isotonicTree(itr.X[c("a", "b")], classes, prune = "none"))
})

test_that("a response that is neither a factor nor numeric is refused", {
  expect_error(isotonicTree(itr.X, as.character(round(itr.y))), "y must be a factor for a classification tree")
  expect_error(isotonicTree(itr.X, itr.y > 1), "y must be a factor for a classification tree")
  expect_error(isotonicTree(itr.X, as.Date("2020-01-01") + seq_len(itr.n)), "y must be a factor for a classification tree")
  expect_error(isotonicTree(itr.X[c("a", "b")], c(NA, itr.y[-1])), "missing or infinite")
  expect_error(isotonicTree(itr.X[c("a", "b")], itr.y[-1]), "one element per row")
})

test_that("a numeric response that looks like classes gives a helpful message", {
  showHints()
  X <- itr.X[c("a", "b")]
  outcome <- as.numeric(itr.y > 1)
  expect_message(tree <- isotonicTree(X, outcome, prune = "none"),
                 "only 2 distinct whole numbers \\(0, 1\\), which look like classes")
  expect_identical(tree$type, "regression")
  expect_message(isotonicTree(X, outcome, prune = "none"), "factor\\(\\) or ordered\\(\\)")
  expect_message(isotonicTree(X, outcome, prune = "none"), "type = \"regression\"")

  score <- as.integer(cut(itr.y, 5))
  expect_message(isotonicTree(y ~ a + b, data = cbind(X, y = score), prune = "none"),
                 "only 5 distinct whole numbers \\(1, 2, 3, 4, 5\\)")
  expect_message(isotonicTree(X, rep(3, itr.n), prune = "none"), "only 1 distinct whole number \\(3\\)")

  # A stated type, a real-valued response and many distinct whole numbers give no message
  expect_no_message(isotonicTree(X, outcome, type = "regression", prune = "none"))
  expect_no_message(isotonicTree(X, itr.y, prune = "none"))
  expect_no_message(isotonicTree(X, outcome + 0.5, prune = "none"))
  expect_no_message(isotonicTree(X, round(itr.y * 20), prune = "none"))
  expect_gt(length(unique(round(itr.y * 20))), 10)
  expect_no_message(isotonicTree(X, factor(outcome), prune = "none"))
  expect_no_message(regressionTree(X, outcome, c(TRUE, TRUE), 7))
})

test_that("data with fewer rows than folds uses one part per row and says so", {
  showHints()
  X <- itr.X[1:8, c("a", "b")]
  set.seed(65)
  expect_message(tree <- isotonicTree(X, itr.y[1:8], minLeafSize = 2), "8 rows, fewer than the 10 parts")
  expect_identical(tree$control$prune$folds, 8L)
  expect_identical(sort(tree$control$prune$fold), 1:8)

  # The same holds for a classification tree
  classes <- factor(rep(c("low", "high"), 4), levels = c("low", "high"))
  set.seed(65)
  expect_message(classified <- isotonicTree(X, classes, minLeafSize = 2), "8 rows, fewer than the 10 parts")
  expect_identical(classified$control$prune$folds, 8L)

  # Enough rows or a stated number of folds that fits give no message
  set.seed(65)
  expect_no_message(isotonicTree(X, itr.y[1:8], minLeafSize = 2, prune = pruneOptions(folds = 4)))
  expect_no_message(isotonicTree(itr.X[1:10, c("a", "b")], itr.y[1:10], minLeafSize = 2))

  # A single row has nothing to cross-validate
  expect_message(single <- isotonicTree(X[1, ], itr.y[1]), "single row")
  expect_identical(nrow(single$nodes), 1L)
  expect_null(single$control$prune)

  # Other invalid folds are still refused
  expect_error(isotonicTree(X, itr.y[1:8], prune = pruneOptions(folds = 1)), "folds must be")
  expect_error(isotonicTree(X, itr.y[1:8], prune = pruneOptions(folds = 2.5)), "folds must be")
})

test_that("a hint names the one response that decides a tree for the mean", {
  showHints()
  X <- itr.X[c("a", "b")]
  y <- itr.y
  y[17] <- 1e6
  expect_message(isotonicTree(X, y, prune = "none"), "Row 17 holds 99 percent .* value 1e\\+06.*quantileOptions\\(0.5, calibrate = \"shift\"\\)")
  expect_no_message(isotonicTree(X, y, quantiles = 0.5, minLeafSize = 10))
  expect_no_message(isotonicTree(X, itr.y, prune = "none"))

  # The unit does not matter, and an ordinary, constant or invalid response gives no hint
  expect_match(dominantRowHint(replace(itr.y, 17, 99999999)), "value 99999999\\.")
  expect_match(dominantRowHint(y * 1e150), "Row 17 ")
  expect_match(dominantRowHint(-y * 1e-150), "Row 17 ")
  expect_identical(dominantRowHint(itr.y), character(0))
  expect_identical(dominantRowHint(rep(3, 10)), character(0))
  expect_identical(dominantRowHint(c(1, NA, 1e9, 2)), character(0))
  expect_identical(dominantRowHint(c(1, 2)), character(0))
})
