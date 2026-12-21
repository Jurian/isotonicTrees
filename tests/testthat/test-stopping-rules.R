# maxDepth and minImprovement stop the growing of a tree early. Both are
# switched off by default. A tree is grown from the top and a node is split
# without regard to the nodes below it, so a tree with a stopping rule is the
# top of the tree without one.

stoppingData <- function(n, seed) {
  set.seed(seed)
  X <- data.frame(a = runif(n), b = round(runif(n), 1), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
  signal <- X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.4)
  list(X = X, value = signal,
       class = cut(signal, quantile(signal, 0:4 / 4), include.lowest = TRUE, labels = c("c1", "c2", "c3", "c4")),
       monotone = c(TRUE, TRUE, FALSE, FALSE))
}

growTree <- function(data, regression, ...) {
  if (regression) regressionTree(data$X, data$value, data$monotone, 5, ...) else
    classificationTree(data$X, data$class, data$monotone, 5, ...)
}

# The depth of every node, with the root at depth 0
nodeDepth <- function(tree) {
  nodes <- tree$nodes
  depth <- integer(nrow(nodes))
  for (k in seq_len(nrow(nodes))) {
    parent <- match(nodes$parent[k], nodes$node)
    depth[k] <- if (is.na(parent)) 0L else depth[parent] + 1L
  }
  depth
}

# What a split takes off the cost of the tree, as a share of the cost of the
# root, for every internal node. The cost of a node over its rows is the sum
# of squares of a regression tree and the impurity times the size of a
# classification tree.
gainShare <- function(tree) {
  nodes <- tree$nodes
  cost <- if (identical(tree$type, "regression")) nodes$sse else nodes$gini * nodes$n
  internal <- which(!nodes$leaf)
  left <- match(nodes$left[internal], nodes$node)
  right <- match(nodes$right[internal], nodes$node)
  (cost[internal] - cost[left] - cost[right]) / cost[1]
}

# The columns of the node table that describe a node apart from its number
# and its place in the tree
described <- function(tree, rows) {
  columns <- setdiff(names(tree$nodes), c("node", "parent", "left", "right", "leaf", "splitVar", "splitValue",
                                            "splitLevels", "splitCodes"))
  out <- tree$nodes[rows, columns]
  rownames(out) <- NULL
  out
}

test_that("the default grows the tree without a stopping rule", {
  for (regression in c(TRUE, FALSE)) {
    data <- stoppingData(400, 5)
    full <- growTree(data, regression)
    expect_identical(growTree(data, regression, FALSE, NULL, 0), full)
    expect_identical(growTree(data, regression, FALSE, Inf, 0), full)
    expect_identical(growTree(data, regression, FALSE, 1000, 0)$nodes, full$nodes)
    expect_identical(full$control, list(minLeafSize = 5L, maxDepth = Inf, minImprovement = 0))
  }
})

test_that("maxDepth gives the top of the fully grown tree", {
  skip_on_cran()
  for (regression in c(TRUE, FALSE)) {
    data <- stoppingData(600, 7)
    full <- growTree(data, regression)
    fullDepth <- nodeDepth(full)
    expect_gt(max(fullDepth), 4)
    for (limit in 0:4) {
      limited <- growTree(data, regression, FALSE, limit)
      depth <- nodeDepth(limited)
      expect_identical(max(depth), as.integer(limit))
      expect_identical(limited$control$maxDepth, as.numeric(limit))
      # The nodes are created in the same sequence, so the nodes of the full
      # tree down to the limit are the nodes of the limited tree
      top <- which(fullDepth <= limit)
      expect_identical(depth, fullDepth[top])
      expect_identical(described(limited, seq_along(depth)), described(full, top))
      expect_identical(limited$nodes$leaf, full$nodes$leaf[top] | fullDepth[top] == limit)
      expect_identical(limited$nodes$splitVar[!limited$nodes$leaf], full$nodes$splitVar[top][!limited$nodes$leaf])
    }
    expect_identical(nrow(growTree(data, regression, FALSE, 0)$nodes), 1L)
  }
})

test_that("minImprovement keeps the splits that take the stated share off the cost of the root", {
  checks <- newChecks()
  for (regression in c(TRUE, FALSE)) {
    data <- stoppingData(600, 11)
    full <- growTree(data, regression)
    shares <- gainShare(full)
    leaves <- sum(full$nodes$leaf)
    for (share in c(0.001, 0.01, 0.05, 0.3)) {
      checks$case(if (regression) "regression" else "classification", ", share ", share)
      limited <- growTree(data, regression, FALSE, NULL, share)
      checks$true(all(gainShare(limited) >= share * (1 - 1e-9)))
      checks$true(sum(limited$nodes$leaf) <= leaves)
      leaves <- sum(limited$nodes$leaf)
      checks$same(limited$control$minImprovement, share)

      # Walk both trees from the root: a node of the limited tree is split
      # exactly when the split of the full tree reaches the share
      fullInternal <- which(!full$nodes$leaf)
      walk <- function(k, j) {
        gain <- shares[match(j, fullInternal)]
        checks$same(limited$nodes$n[k], full$nodes$n[j])
        if (limited$nodes$leaf[k]) {
          checks$true(full$nodes$leaf[j] || gain < share * (1 + 1e-9))
        } else {
          checks$true(!full$nodes$leaf[j])
          checks$true(gain >= share * (1 - 1e-9))
          walk(match(limited$nodes$left[k], limited$nodes$node), match(full$nodes$left[j], full$nodes$node))
          walk(match(limited$nodes$right[k], limited$nodes$node), match(full$nodes$right[j], full$nodes$node))
        }
      }
      walk(1L, 1L)
    }
    expect_identical(nrow(growTree(data, regression, FALSE, NULL, 1)$nodes), 1L)
    expect_gt(sum(growTree(data, regression, FALSE, NULL, 0.01)$nodes$leaf), 1)
  }
  expectChecks(checks)
})

test_that("wrong stopping rules are refused", {
  data <- stoppingData(100, 3)
  for (regression in c(TRUE, FALSE)) {
    for (depth in list(-1, 2.5, NA_real_, "3", c(1, 2), TRUE)) {
      expect_error(growTree(data, regression, FALSE, depth), "maxDepth must be NULL, a whole number")
    }
    for (share in list(-0.1, 1.5, NA_real_, Inf)) {
      expect_error(growTree(data, regression, FALSE, NULL, share), "minImprovement must be a number from 0 to 1")
    }
  }
  expect_error(isotonicTree(data$X, data$value, maxDepth = -1), "maxDepth must be NULL")
  expect_error(isotonicTree(data$X, data$class, minImprovement = 2), "minImprovement must be a number")
})

test_that("isotonicTree() grows the tree and the trees of the cross-validation with the stopping rules", {
  data <- stoppingData(500, 13)
  for (regression in c(TRUE, FALSE)) {
    y <- if (regression) data$value else data$class
    set.seed(3)
    tree <- isotonicTree(data$X, y, monotone = data$monotone, minLeafSize = 5, maxDepth = 3)
    expect_lte(max(nodeDepth(tree)), 3)
    expect_lte(max(tree$control$prune$table$leaves), 8)
    expect_identical(tree$control$maxDepth, 3)
    expect_true(isMonotone(tree))

    grown <- growTree(data, regression, FALSE, 3, 0.002)
    sequence <- pruneSequence(grown)
    set.seed(3)
    selected <- selectTree(sequence, data$X, y)
    set.seed(3)
    expect_identical(isotonicTree(data$X, y, monotone = data$monotone, minLeafSize = 5, maxDepth = 3,
                                  minImprovement = 0.002), selected)

    # The errors of the cross-validation are those of trees grown with the
    # same rules on the rows of every part
    set.seed(3)
    fold <- sample(rep_len(1:5, 500))
    at <- sequence$steps$alpha
    cv <- cvErrors(data$X, y, fold, data$monotone, 5, at, TRUE, 3, 0.002)
    total <- numeric(length(at))
    for (v in 1:5) {
      out <- fold == v
      part <- list(X = data$X[!out, ], value = data$value[!out], class = data$class[!out], monotone = data$monotone)
      partTree <- growTree(part, regression, FALSE, 3, 0.002)
      partSequence <- pruneSequence(partTree)
      for (s in seq_along(at)) {
        predicted <- predict(ict(pruneTree(partSequence, at[s])), data$X[out, ])
        errors <- if (regression) ((predicted - y[out]) / cv$scale)^2 else abs(as.integer(predicted) - as.integer(y[out]))
        total[s] <- total[s] + sum(errors)
      }
    }
    expect_equal(cv$total, total, tolerance = 1e-10)
    plain <- cvErrors(data$X, y, fold, data$monotone, 5, at, TRUE)
    expect_false(isTRUE(all.equal(plain$total, cv$total)))
  }

  # The formula interface passes the rules on
  frame <- data.frame(data$X, value = data$value)
  set.seed(3)
  byFormula <- isotonicTree(value ~ ., data = frame, monotone = data$monotone, minLeafSize = 5, maxDepth = 2,
                            prune = "none")
  expect_lte(max(nodeDepth(byFormula)), 2)
})

test_that("a hint is given for data whose grown tree can become very large", {
  expect_length(largeTreeHint(1000, 7, NULL, 0), 0)
  expect_length(largeTreeHint(175000, 7, NULL, 0), 0)
  expect_match(largeTreeHint(200000, 7, NULL, 0), "200,000 rows and minLeafSize = 7 the grown tree can have about 23,000 leaves")
  expect_match(largeTreeHint(200000, 7, Inf, 0), "maxDepth")
  expect_length(largeTreeHint(200000, 7, 10, 0), 0)
  expect_length(largeTreeHint(200000, 7, NULL, 0.001), 0)
  expect_length(largeTreeHint(200000, 50, NULL, 0), 0)
  # Arguments that the grower will refuse give no hint and no error
  expect_length(largeTreeHint(200000, "7", NULL, 0), 0)
  expect_length(largeTreeHint(200000, NA_real_, NULL, 0), 0)
})
