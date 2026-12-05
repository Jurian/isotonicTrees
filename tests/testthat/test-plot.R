test_that("tree diagrams are drawn", {
  skipWithout("MASS")
  drawQuietly({
    for (tree in list(iris.tree, credit.tree, unordered.tree, ordered.tree, rooms.tree, boston.tree,
                      ict(rooms.tree), relabel(rooms.tree))) {
      expect_identical(plot(tree), tree)
    }
    expect_no_error(plot(boston.tree, main = "Boston: all features"))
  })
})

test_that("a tree on two numeric features is drawn as a partition", {
  skipWithout("MASS")
  drawQuietly({
    expect_no_error(plotPartition(rooms.tree, rooms.X, boston.y, corners = TRUE, violations = TRUE))
    # The data may hold more columns than the two features of the tree
    expect_no_error(plot(rooms.tree, type = "partition", X = boston.X, y = boston.y, corners = TRUE))
    expect_no_error(plot(ict(rooms.tree), type = "partition", X = rooms.X, y = boston.y))
  })
})

test_that("there is no partition without the data or for other trees", {
  skipWithout("MASS")
  drawQuietly({
    expect_error(plot(rooms.tree, type = "partition"))
    expect_error(plot(iris.tree, type = "partition", X = iris.X, y = iris.y))
    expect_error(plot(unordered.tree, type = "partition", X = levels.X, y = levels.y))
    expect_error(plotPartition(rooms.tree, boston.X[, "rm", drop = FALSE], boston.y))
  })
})

test_that("the title says what kind of tree it is", {
  skipWithout("MASS")
  expect_identical(treeTitle(credit.tree), "Classification tree")
  expect_identical(treeTitle(iris.tree), "Classification tree, monotone")
  expect_identical(treeTitle(rooms.tree), "Classification tree, not monotone")
  expect_identical(treeTitle(relabel(rooms.tree)), "Relabelled classification tree")
  expect_identical(treeTitle(ict(rooms.tree)), "Isotonic classification tree")
  expect_identical(treeTitle(isotonicTree(rooms.X, boston.y, minLeafSize = 20)), "Isotonic classification tree")
  expect_identical(partitionTitle(ict(rooms.tree)), "Leaves of the isotonic classification tree")

  pruned <- ict(rooms.tree)
  expect_identical(capture.output(print(pruned))[1],
                   paste0("Isotonic classification tree: ", nrow(pruned$nodes), " nodes, ", sum(pruned$nodes$leaf),
                          " leaves"))
})

test_that("a tree selected by cross-validation is drawn with its pruning sequence", {
  skipWithout("MASS")
  set.seed(22)
  selected <- isotonicTree(boston.X, boston.y, minLeafSize = 20)
  set.seed(22)
  oneSE <- isotonicTree(cpus.X, cpus.y, minLeafSize = 10, se = 1)
  drawQuietly({
    expect_identical(plot(selected, type = "pruning"), selected)
    expect_no_error(plot(oneSE, type = "pruning", main = "cpus"))
    expect_error(plot(ict(rooms.tree), type = "pruning"), "not selected by cross-validation")
  })
})
