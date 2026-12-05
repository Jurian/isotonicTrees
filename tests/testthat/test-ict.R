sortPairs <- function(pairs) {
  pairs <- pairs[order(pairs$lower, pairs$upper), , drop = FALSE]
  data.frame(lower = as.integer(pairs$lower), upper = as.integer(pairs$upper))
}

# The order on the leaves, computed from scratch from the bounds of the leaves.
# Only for trees on numeric features.
orderFromBounds <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  both <- expand.grid(a = seq_len(nrow(leaves)), b = seq_len(nrow(leaves)))
  both <- both[both$a != both$b, ]
  ordered <- rep(any(tree$monotone), nrow(both))
  for (feature in names(tree$features)) {
    lower <- leaves[[paste0(feature, "_min")]]
    upper <- leaves[[paste0(feature, "_max")]]
    startsBelow <- lower[both$a] < upper[both$b]
    if (tree$monotone[[feature]]) {
      ordered <- ordered & startsBelow
    } else {
      ordered <- ordered & startsBelow & lower[both$b] < upper[both$a]
    }
  }
  sortPairs(data.frame(lower = leaves$node[both$a[ordered]], upper = leaves$node[both$b[ordered]]))
}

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

# Checks ict() on a grown tree against the reference and the invariants
expectICT <- function(grown, X, y) {
  result <- ict(grown)
  reference <- referenceICT(grown)
  expect_identical(result$nodes, reference$nodes)
  expect_identical(sortPairs(result$leafOrder), sortPairs(reference$leafOrder))
  expect_identical(sortPairs(result$leafOrder), orderFromBounds(result))
  expect_equal(nrow(monotoneViolations(result)), 0)
  if (nrow(monotoneViolations(grown)) > 0) expect_equal(equalSiblings(result), 0)
  expect_equal(sum(result$nodes$leaf), sum(grown$nodes$leaf) - result$control$ict$merged)
  expectConsistentPredictions(result, X, y)
  result
}

test_that("the order computed from the bounds agrees with the order of the grower", {
  for (grown in list(iris.tree, boston.tree, cpus.tree, rooms.tree)) {
    expect_identical(orderFromBounds(grown), sortPairs(grown$leafOrder))
  }
})

test_that("ICT on the example of the paper gives the relabelled tree", {
  # No sibling leaves share a label after relabelling
  result <- ict(paper.tree)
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
  for (benchmark in benchmarks) {
    expectICT(benchmark$tree, benchmark$X, benchmark$y)
  }
  expect_output(print(ict(rooms.tree)), "ICT: ")
})

test_that("ICT on random trees agrees with Algorithm 1 written out in R", {
  # Noisy labels, monotone in both features or in one
  set.seed(15)
  withMerges <- 0
  withRounds <- 0
  for (repetition in 1:40) {
    n <- 200
    X <- data.frame(a = runif(n), b = runif(n))
    y <- cut(X$a + X$b + rnorm(n, sd = 1), 4, labels = c("c1", "c2", "c3", "c4"))
    monotone <- if (repetition %% 2 == 0) c(TRUE, TRUE) else c(TRUE, FALSE)
    result <- expectICT(classificationTree(X, y, monotone, minLeafSize = 8), X, y)
    withMerges <- withMerges + (result$control$ict$merged > 0)
    withRounds <- withRounds + (result$control$ict$rounds > 1)
  }
  expect_gte(withMerges, 10)
  expect_gte(withRounds, 1)
})