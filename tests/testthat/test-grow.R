test_that("a grown tree is an isotonicTree object with its classes, features and settings", {
  expect_s3_class(iris.tree, "isotonicTree")
  expect_identical(names(iris.tree), c("type", "nodes", "leafOrder", "monotone", "classes", "features", "control"))
  expect_identical(iris.tree$type, "classification")
  expect_s3_class(iris.tree$nodes, "data.frame")
  expect_identical(iris.tree$classes, levels(iris.y))
  expect_identical(names(iris.tree$features), names(iris.X))
  expect_identical(iris.tree$features$Sepal.Length$type, "numeric")
  expect_equal(iris.tree$control$minLeafSize, 10)
})

test_that("factor features are described by their levels", {
  expect_identical(credit.tree$features$married$type, "factor")
  expect_identical(credit.tree$features$married$levels, levels(credit$married))
  expect_null(credit.tree$features$age$levels)
})

test_that("a bare node table is no tree", {
  expect_error(leafOrder(credit.tree$nodes))
})

test_that("the credit tree has the splits of rpart", {
  skipWithout("rpart")
  # With two classes the criterion of the paper is the ordinary Gini index
  reference <- rpart::rpart(
    class ~ age + married + house + income, data = credit, method = "class", parms = list(split = "gini"),
    control = rpart::rpart.control(minsplit = 4, minbucket = 2, cp = 0, maxcompete = 0, maxsurrogate = 0, xval = 0)
  )
  internal <- !credit.tree$nodes$leaf
  expect_identical(credit.tree$nodes$splitVar[internal], as.character(reference$frame$var[reference$frame$var != "<leaf>"]))
  expect_equal(credit.tree$nodes$splitValue[internal], unname(reference$splits[, "index"]))
  expect_identical(credit.tree$nodes$splitVar[internal], c("income", "age"))
  expect_equal(credit.tree$nodes$splitValue[internal], c(36000, 37))
})

test_that("an unordered factor is split by a set of levels", {
  # One split that sends level b to the left child
  expect_equal(sum(unordered.tree$nodes$leaf), 2)
  expect_identical(unordered.tree$nodes$splitLevels[1], "b")
})

test_that("a factor declared monotone is split along its levels", {
  # Treated as ordered (a < b < c), so two splits are needed
  expect_equal(sum(ordered.tree$nodes$leaf), 3)
})

test_that("print() summarises the tree", {
  skipWithout("MASS")
  expect_output(print(iris.tree), "Classification tree, monotone: 11 nodes, 6 leaves")
  expect_output(print(credit.tree), "^Classification tree: ")
  expect_output(print(rooms.tree), "Violating leaf pairs")
})
