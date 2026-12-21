
# Algorithm 1 of the paper, written out in R. The order is recomputed from the
# bounds after every prune, and one node is pruned at a time.
smallestMedianOf <- function(counts) which(2 * cumsum(counts) >= sum(counts))[1]
referenceICT <- function(tree) {
  tree$nodes <- withGrownLabel(tree$nodes)
  repeat {
    if (nrow(monotoneViolations(tree)) == 0) return(tree)
    tree <- relabel(tree)
    repeat {
      nodes <- tree$nodes
      leftRow <- match(nodes$left, nodes$node)
      rightRow <- match(nodes$right, nodes$node)
      candidates <- which(!nodes$leaf & nodes$leaf[leftRow] & nodes$leaf[rightRow] &
                            nodes$label[leftRow] == nodes$label[rightRow])
      if (length(candidates) == 0) break
      k <- candidates[1]
      children <- c(leftRow[k], rightRow[k])
      counts <- unlist(nodes[k, paste0("n_", tree$classes)])
      nodes$leaf[k] <- TRUE
      nodes$label[k] <- tree$classes[smallestMedianOf(counts)]
      nodes[k, c("left", "right", "splitVar", "splitValue", "splitLevels")] <- NA
      nodes$splitCodes[k] <- list(NULL)
      nodes <- nodes[-children, ]
      row.names(nodes) <- NULL
      tree$nodes <- nodes
      tree$leafOrder <- orderFromBounds(tree)
    }
  }
}

# The number of sibling leaves with the same label
equalSiblings <- function(tree) {
  nodes <- tree$nodes
  leftRow <- match(nodes$left, nodes$node)
  rightRow <- match(nodes$right, nodes$node)
  sum(!nodes$leaf & nodes$leaf[leftRow] & nodes$leaf[rightRow] & nodes$label[leftRow] == nodes$label[rightRow],
      na.rm = TRUE)
}

# Checks the original algorithm on a grown tree against the reference and the
# invariants
checkICT <- function(checks, grown, X, y) {
  result <- ict(grown, method = "original")
  reference <- referenceICT(grown)
  checks$same(result$nodes, reference$nodes)
  checks$same(sortPairs(leafOrder(result)), sortPairs(leafOrder(reference)))
  checks$same(sortPairs(leafOrder(result)), orderFromBounds(result))
  checks$equal(nrow(monotoneViolations(result)), 0)
  if (nrow(monotoneViolations(grown)) > 0) checks$equal(equalSiblings(result), 0)
  checks$equal(sum(result$nodes$leaf), sum(grown$nodes$leaf) - result$control$ict$merged)
  checkConsistentPredictions(checks, result, X, y)
  result
}

test_that("the order computed from the bounds agrees with the order of the grower", {
  skipWithout("MASS")
  for (grown in list(iris.tree, boston.tree, cpus.tree, rooms.tree)) {
    expect_identical(orderFromBounds(grown), sortPairs(leafOrder(grown)))
  }
})

test_that("ICT on the example of the paper gives the relabelled tree", {
  # No sibling leaves share a label after relabelling
  result <- ict(paper.tree, method = "original")
  expect_identical(result$nodes, relabel(paper.tree)$nodes)
  expect_equal(result$control$ict$rounds, 1)
  expect_equal(result$control$ict$merged, 0)
})

test_that("a tree that is monotone when grown is returned as it is", {
  # Also when sibling leaves share a label, as in the paper
  result <- ict(iris.tree)
  expect_identical(result$nodes$label, iris.tree$nodes$label)
  expect_identical(result$nodes$node, iris.tree$nodes$node)
  expect_gt(equalSiblings(result), 0)
  expect_equal(result$control$ict$rounds, 0)
})

test_that("ICT on the benchmark trees agrees with Algorithm 1 written out in R", {
  skipWithout("MASS")
  checks <- newChecks()
  for (name in names(benchmarks)) {
    checks$case(name)
    benchmark <- benchmarks[[name]]
    checkICT(checks, benchmark$tree, benchmark$X, benchmark$y)
  }
  expectChecks(checks)
  expect_output(print(ict(rooms.tree)), "ICT: ")
})

test_that("ICT on random trees agrees with Algorithm 1 written out in R", {
  skip_on_cran()
  # Noisy labels, monotone in both features or in one
  set.seed(15)
  withMerges <- 0
  withRounds <- 0
  checks <- newChecks()
  for (repetition in 1:40) {
    checks$case("repetition ", repetition)
    n <- 200
    X <- data.frame(a = runif(n), b = runif(n))
    y <- cut(X$a + X$b + rnorm(n, sd = 1), 4, labels = c("c1", "c2", "c3", "c4"))
    monotone <- if (repetition %% 2 == 0) c(TRUE, TRUE) else c(TRUE, FALSE)
    result <- checkICT(checks, classificationTree(X, y, monotone, minLeafSize = 8), X, y)
    withMerges <- withMerges + (result$control$ict$merged > 0)
    withRounds <- withRounds + (result$control$ict$rounds > 1)
  }
  expectChecks(checks)
  expect_gte(withMerges, 10)
  expect_gte(withRounds, 1)
})

# Checks the direct method on a grown tree: one relabelling, after which the
# pruned tree predicts what the relabelled tree predicts
checkDirect <- function(checks, grown, X, y) {
  result <- ict(grown, method = "direct")
  relabelled <- relabel(grown)
  violating <- nrow(monotoneViolations(grown)) > 0
  checks$same(result$control$ict$method, "direct")
  checks$equal(result$control$ict$rounds, if (violating) 1 else 0)
  checks$same(predict(result, X), predict(relabelled, X))
  checks$equal(absoluteError(result), absoluteError(relabelled))
  checks$equal(nrow(monotoneViolations(result)), 0)
  checks$same(sortPairs(leafOrder(result)), orderFromBounds(result))
  if (violating) checks$equal(equalSiblings(result), 0)
  checks$equal(sum(result$nodes$leaf), sum(grown$nodes$leaf) - result$control$ict$merged)
  checkConsistentPredictions(checks, result, X, y)
  result
}

test_that("the direct method predicts what the relabelled tree predicts", {
  skipWithout("MASS")
  checks <- newChecks()
  for (name in names(benchmarks)) {
    checks$case(name)
    benchmark <- benchmarks[[name]]
    checkDirect(checks, benchmark$tree, benchmark$X, benchmark$y)
  }
  expectChecks(checks)
  expect_identical(ict(paper.tree, method = "direct")$nodes, relabel(paper.tree)$nodes)
  expect_identical(ict(iris.tree, method = "direct")$nodes$label, iris.tree$nodes$label)
  expect_error(ict(iris.tree, method = "other"))
  # The direct method is the default
  expect_identical(ict(paper.tree)$control$ict$method, "direct")
  expect_identical(ict(paper.tree)$nodes, ict(paper.tree, method = "direct")$nodes)
})

test_that("the direct method and the original algorithm give the same tree on these trees", {
  skip_on_cran()
  # The two methods agree on most trees, among them the trees of this test.
  # The next test shows a tree on which they differ.
  skipWithout("MASS")
  checks <- newChecks()
  sameTree <- function(grown) {
    direct <- ict(grown, method = "direct")
    original <- ict(grown, method = "original")
    checks$same(original$control$ict$method, "original")
    checks$same(direct$nodes, original$nodes)
    checks$same(sortPairs(leafOrder(direct)), sortPairs(leafOrder(original)))
    original$control$ict$rounds
  }
  for (name in names(benchmarks)) {
    checks$case(name)
    sameTree(benchmarks[[name]]$tree)
  }

  set.seed(15)
  withRounds <- 0
  for (repetition in 1:40) {
    checks$case("repetition ", repetition)
    n <- 200
    X <- data.frame(a = runif(n), b = runif(n))
    y <- cut(X$a + X$b + rnorm(n, sd = 1), 4, labels = c("c1", "c2", "c3", "c4"))
    monotone <- if (repetition %% 2 == 0) c(TRUE, TRUE) else c(TRUE, FALSE)
    grown <- classificationTree(X, y, monotone, minLeafSize = 8)
    checkDirect(checks, grown, X, y)
    withRounds <- withRounds + (sameTree(grown) > 1)
  }
  expectChecks(checks)
  expect_gte(withRounds, 1)
})

test_that("the original algorithm can merge nodes that the relabelling keeps apart", {
  # The root splits on x2 into B (below, node 2) and A (above, node 3). B
  # splits on x1 into z (4) and u (5), A splits on x1 into s (6) and p (7),
  # and p splits on x1 into tl (8) and tr (9). u precedes tl and tr and is
  # unrelated to s. u holds class 3 and every other leaf holds class 1.
  classes <- c("1", "2", "3")
  counts <- rbind(c(30, 0, 21), c(10, 0, 21), c(20, 0, 0), c(10, 0, 0), c(0, 0, 21),
                  c(10, 0, 0), c(10, 0, 0), c(5, 0, 0), c(5, 0, 0))
  tree <- structure(list(
    nodes = data.frame(
      node = 1:9, parent = c(NA, 1L, 1L, 2L, 2L, 3L, 3L, 7L, 7L),
      left = c(2L, 4L, 6L, NA, NA, NA, 8L, NA, NA), right = c(3L, 5L, 7L, NA, NA, NA, 9L, NA, NA),
      leaf = c(FALSE, FALSE, FALSE, TRUE, TRUE, TRUE, FALSE, TRUE, TRUE),
      n = as.integer(rowSums(counts)),
      label = factor(classes[apply(counts, 1, smallestMedianOf)], levels = classes),
      n_1 = counts[, 1], n_2 = counts[, 2], n_3 = counts[, 3]
    ),
    leafOrder = data.frame(lower = c(4L, 4L, 4L, 4L, 5L, 5L, 6L, 6L, 8L),
                           upper = c(5L, 6L, 8L, 9L, 8L, 9L, 8L, 9L, 9L)),
    monotone = c(x1 = TRUE, x2 = TRUE), classes = classes,
    features = list(x1 = list(type = "numeric", levels = NULL), x2 = list(type = "numeric", levels = NULL)),
    control = list(minLeafSize = 1L)
  ), class = "isotonicTree")
  labelsOf <- function(tree) setNames(as.character(tree$nodes$label[tree$nodes$leaf]), tree$nodes$node[tree$nodes$leaf])

  # Relabelling raises tl and tr to the class of u, at the cost of 10 observations two classes off
  relabelled <- relabel(tree)
  expect_identical(labelsOf(relabelled), c("4" = "1", "5" = "3", "6" = "1", "8" = "3", "9" = "3"))
  expect_equal(absoluteError(relabelled), 20)

  # The direct method merges tl and tr into p with their label
  direct <- ict(tree, method = "direct")
  expect_identical(labelsOf(direct), c("4" = "1", "5" = "3", "6" = "1", "7" = "3"))
  expect_equal(absoluteError(direct), 20)
  expect_equal(direct$control$ict$rounds, 1)

  # The original algorithm gives p its own label 1, which is the label of its
  # sibling s, so it merges p and s into A. The next round raises all of A to
  # class 3.
  original <- ict(tree, method = "original")
  expect_identical(labelsOf(original), c("3" = "3", "4" = "1", "5" = "3"))
  expect_equal(absoluteError(original), 40)
  expect_equal(original$control$ict$rounds, 2)
  expect_equal(nrow(monotoneViolations(original)), 0)
  expect_equal(nrow(monotoneViolations(direct)), 0)
})
