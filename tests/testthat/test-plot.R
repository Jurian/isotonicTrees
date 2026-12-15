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
  oneSE <- isotonicTree(cpus.X, cpus.y, minLeafSize = 10, prune = pruneOptions(se = 1))
  drawQuietly({
    expect_identical(plot(selected, type = "pruning"), selected)
    expect_no_error(plot(oneSE, type = "pruning", main = "cpus"))
    expect_error(plot(ict(rooms.tree), type = "pruning"), "not selected by cross-validation")
  })
})

# Regression trees

set.seed(71)
plotr.n <- 300
plotr.X <- data.frame(a = runif(plotr.n), b = runif(plotr.n))
plotr.y <- plotr.X$a + plotr.X$b + rnorm(plotr.n, sd = 0.5)
plotr.grown <- regressionTree(plotr.X, plotr.y, c(TRUE, TRUE), 10)

test_that("regression trees are drawn as diagrams", {
  mixed <- data.frame(plotr.X, f = factor(sample(letters[1:4], plotr.n, replace = TRUE)),
                      l = sample(c(TRUE, FALSE), plotr.n, replace = TRUE))
  drawQuietly({
    for (tree in list(plotr.grown, relabel(plotr.grown), ict(plotr.grown),
                      regressionTree(mixed, plotr.y, c(TRUE, TRUE, FALSE, TRUE), 10),
                      regressionTree(plotr.X, rep(2, plotr.n), c(TRUE, TRUE), 10),
                      regressionTree(plotr.X, plotr.y * 1e6, c(TRUE, TRUE), 100))) {
      expect_identical(plot(tree), tree)
    }
    expect_no_error(plot(plotr.grown, violations = FALSE, main = "A regression tree"))
  })
})

test_that("a regression tree on two numeric features is drawn as a partition", {
  drawQuietly({
    expect_identical(plotPartition(plotr.grown, plotr.X, plotr.y, corners = TRUE, violations = TRUE), plotr.grown)
    expect_no_error(plot(ict(plotr.grown), type = "partition", X = cbind(plotr.X, other = 1), y = plotr.y))
    expect_no_error(plotPartition(regressionTree(plotr.X, rep(2, plotr.n), c(TRUE, TRUE), 10), plotr.X,
                                  rep(2, plotr.n)))
    expect_error(plotPartition(plotr.grown, plotr.X, factor(round(plotr.y))), "one finite value per row")
    expect_error(plotPartition(plotr.grown, plotr.X, plotr.y[-1]), "one finite value per row")
    expect_error(plot(plotr.grown, type = "partition"), "drawn over the data")
  })
})

test_that("a regression tree selected by cross-validation is drawn with its pruning sequence", {
  set.seed(72)
  selected <- isotonicTree(plotr.X, plotr.y, minLeafSize = 10, prune = pruneOptions(folds = 5, se = 1))
  drawQuietly({
    expect_identical(plot(selected, type = "pruning"), selected)
    expect_error(plot(ict(plotr.grown), type = "pruning"), "not selected by cross-validation")
  })
})

test_that("the value scale runs from light to dark and the titles name the type", {
  colours <- valueColours(c(0, 5, 10, -3, 20), c(0, 10))
  brightness <- colSums(grDevices::col2rgb(colours))
  expect_true(brightness[1] > brightness[2] && brightness[2] > brightness[3])
  expect_identical(colours[4], colours[1])
  expect_identical(colours[5], colours[3])
  expect_identical(colours[c(1, 3)], c("#CCE3FD", "#0E3D7E"))
  expect_length(unique(valueColours(c(1, 1, 1), c(1, 1))), 1)

  key <- valueKey(c(0.3, 9.7))
  expect_true(all(diff(key) < 0) && all(key >= 0.3 & key <= 9.7))
  expect_identical(valueKey(c(2, 2)), 2)
  expect_identical(formatValues(c(1234.5678, 0.000123456, 2)), c("1235", "0.0001235", "2"))

  expect_identical(treeTitle(ict(plotr.grown)), "Isotonic regression tree")
  expect_identical(partitionTitle(relabel(plotr.grown)), "Leaves of the relabelled regression tree")
})
