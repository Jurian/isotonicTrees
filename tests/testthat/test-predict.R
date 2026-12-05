test_that("predicting the training data reproduces the grown trees", {
  skipWithout("MASS")
  expectConsistentPredictions(iris.tree, iris.X, iris.y)
  expectConsistentPredictions(credit.tree, credit.X, credit.y)
  expectConsistentPredictions(unordered.tree, levels.X, levels.y)
  expectConsistentPredictions(ordered.tree, levels.X, levels.y)
  for (benchmark in benchmarks) {
    expectConsistentPredictions(benchmark$tree, benchmark$X, benchmark$y)
  }
})

test_that("a value equal to a split value goes to the right child", {
  # The root of the iris tree splits Petal.Length at 2.45 and its left child,
  # node 2, is a leaf
  onSplit <- iris.X[c(1, 1), ]
  onSplit$Petal.Length <- c(2.45, 2.45 - 1e-9)
  expect_identical(predict(iris.tree, onSplit, type = "node") == 2L, c(FALSE, TRUE))
})

test_that("new data may have other columns, integers and text for factors", {
  shuffled <- cbind(extra = 1, credit.X[, 4:1])
  shuffled$age <- as.integer(shuffled$age)
  shuffled$married <- as.character(shuffled$married)
  expect_identical(predict(credit.tree, shuffled), predict(credit.tree, credit.X))
})

test_that("a factor with its levels in another order is matched by level name", {
  reversed <- levels.X
  reversed$f <- factor(reversed$f, levels = c("c", "b", "a"))
  expect_identical(predict(unordered.tree, reversed), predict(unordered.tree, levels.X))
  expect_identical(predict(ordered.tree, reversed), predict(ordered.tree, levels.X))
})

test_that("no rows give an empty result", {
  expect_length(predict(iris.tree, iris.X[0, ]), 0)
  expect_length(predict(iris.tree, iris.X[0, ], type = "node"), 0)
})

test_that("new data the tree cannot handle is refused", {
  expect_error(predict(credit.tree, transform(credit.X[1, ], married = "widowed")))
  expect_error(predict(credit.tree, transform(credit.X[1, ], income = NA_real_)))
  expect_error(predict(credit.tree, credit.X[, c("age", "income")]))
  expect_error(predict(credit.tree, transform(credit.X, age = as.character(age))))
  expect_error(predict(credit.tree, as.matrix(credit.X)))
})
