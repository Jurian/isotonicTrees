# The lowest absolute error of any monotone labelling of the leaves, found by
# trying every labelling. Only for small trees.
bestMonotoneError <- function(tree) {
  nodes <- tree$nodes
  leaves <- nodes$node[nodes$leaf]
  counts <- as.matrix(nodes[nodes$leaf, paste0("n_", tree$classes)])
  k <- length(tree$classes)
  labellings <- as.matrix(expand.grid(rep(list(seq_len(k)), length(leaves))))
  lower <- match(tree$leafOrder$lower, leaves)
  upper <- match(tree$leafOrder$upper, leaves)
  monotone <- rowSums(labellings[, lower, drop = FALSE] > labellings[, upper, drop = FALSE]) == 0
  costs <- abs(outer(seq_len(k), seq_len(k), "-"))
  errors <- apply(labellings[monotone, , drop = FALSE], 1, function(labels) sum(counts * costs[labels, ]))
  min(errors)
}

test_that("the example of the paper is relabelled as in the paper", {
  relabelled <- relabel(paper.tree)
  expect_equal(nrow(monotoneViolations(paper.tree)), 1)
  expect_equal(nrow(monotoneViolations(relabelled)), 0)
  expect_identical(as.character(relabelled$nodes$label[4:7]), c("1", "2", "2", "3"))
  expect_identical(relabelled$nodes$grownLabel, paper.tree$nodes$label)
  expect_equal(absoluteError(paper.tree), 65)
  expect_equal(absoluteError(relabelled), 70)
  expect_true(relabelled$control$relabelled)
  expect_output(print(relabelled), "Relabelled leaves: 1 of 4")
})

test_that("relabelling twice changes nothing, and a monotone tree keeps its labels", {
  relabelled <- relabel(paper.tree)
  expect_identical(relabel(relabelled), relabelled)
  expect_identical(relabel(iris.tree)$nodes$label, iris.tree$nodes$label)
})

test_that("the benchmark trees become monotone and keep their internal labels", {
  skipWithout("MASS")
  for (benchmark in benchmarks) {
    grown <- benchmark$tree
    relabelled <- relabel(grown)
    expect_equal(nrow(monotoneViolations(relabelled)), 0)
    expect_gte(absoluteError(relabelled), absoluteError(grown))
    expect_identical(relabelled$nodes$label[!relabelled$nodes$leaf], grown$nodes$label[!grown$nodes$leaf])
  }
})

test_that("predictions follow the new labels", {
  skipWithout("MASS")
  relabelled <- relabel(rooms.tree)
  expectConsistentPredictions(relabelled, rooms.X, boston.y)
  expect_true(any(predict(relabelled, rooms.X) != predict(rooms.tree, rooms.X)))
})

test_that("no monotone labelling of a small tree has a lower absolute error", {
  set.seed(13)
  withViolations <- 0
  for (repetition in 1:40) {
    # Noisy labels in four classes, so that most trees violate monotonicity.
    # Every second tree is monotone in one feature only.
    n <- 100
    X <- data.frame(a = runif(n), b = runif(n))
    y <- cut(X$a + X$b + rnorm(n, sd = 1.5), 4, labels = c("c1", "c2", "c3", "c4"))
    monotone <- if (repetition %% 2 == 0) c(TRUE, TRUE) else c(TRUE, FALSE)
    tree <- classificationTree(X, y, monotone, minLeafSize = 12)
    if (sum(tree$nodes$leaf) > 8) next
    withViolations <- withViolations + (nrow(monotoneViolations(tree)) > 0)
    expect_lt(abs(absoluteError(relabel(tree)) - bestMonotoneError(tree)), 1e-9)
  }
  expect_gte(withViolations, 20)
})
