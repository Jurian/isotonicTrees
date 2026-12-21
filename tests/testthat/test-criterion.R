# The impurity of the paper, written out as its double sum
paperImpurity <- function(counts) {
  share <- counts / sum(counts)
  distance <- abs(outer(seq_along(share), seq_along(share), "-"))
  sum(distance * outer(share, share))
}

# The rows of every node, found by sending the data down the tree. Only for
# trees on numeric features.
rowsOfNodes <- function(tree, X) {
  nodes <- tree$nodes
  rows <- vector("list", nrow(nodes))
  rows[[which(is.na(nodes$parent))]] <- seq_len(nrow(X))
  for (k in seq_len(nrow(nodes))) {
    if (nodes$leaf[k]) next
    goLeft <- X[rows[[k]], nodes$splitVar[k]] < nodes$splitValue[k]
    rows[[match(nodes$left[k], nodes$node)]] <- rows[[k]][goLeft]
    rows[[match(nodes$right[k], nodes$node)]] <- rows[[k]][!goLeft]
  }
  rows
}

# The lowest cost of any admissible split of a set of rows, by brute force
bestSplitCost <- function(X, y, rows, minLeafSize) {
  best <- Inf
  for (feature in names(X)) {
    x <- X[rows, feature]
    for (value in sort(unique(x))[-1]) {
      left <- x < value
      if (sum(left) < minLeafSize || sum(!left) < minLeafSize) next
      cost <- mean(left) * paperImpurity(table(y[rows][left])) + mean(!left) * paperImpurity(table(y[rows][!left]))
      best <- min(best, cost)
    }
  }
  best
}

test_that("the impurity of every node is the Gini index combined with absolute error", {
  skipWithout("MASS")
  for (tree in list(iris.tree, credit.tree, boston.tree, cpus.tree, rooms.tree)) {
    counts <- as.matrix(tree$nodes[paste0("n_", tree$classes)])
    expect_equal(tree$nodes$gini, unname(apply(counts, 1, paperImpurity)), tolerance = 1e-12)
  }
})

test_that("every split has the lowest cost of all admissible splits of its node", {
  skip_on_cran()
  skipWithout("MASS")
  # And every leaf that could be split has no split that lowers its impurity
  for (benchmark in benchmarks) {
    tree <- benchmark$tree
    nodes <- tree$nodes
    minLeafSize <- tree$control$minLeafSize
    rows <- rowsOfNodes(tree, benchmark$X)
    expect_identical(lengths(rows), as.integer(nodes$n))

    for (k in seq_len(nrow(nodes))) {
      if (length(rows[[k]]) < 2 * minLeafSize) next
      best <- bestSplitCost(benchmark$X, benchmark$y, rows[[k]], minLeafSize)
      if (nodes$leaf[k]) {
        expect_false(best < nodes$gini[k] - 1e-12)
      } else {
        children <- match(c(nodes$left[k], nodes$right[k]), nodes$node)
        chosen <- sum(nodes$n[children] * nodes$gini[children]) / nodes$n[k]
        expect_lt(abs(chosen - best), 1e-12)
      }
    }
  }
})
