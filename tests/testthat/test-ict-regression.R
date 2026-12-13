# The ICT algorithm on regression trees

set.seed(41)
ictr.n <- 500
ictr.X <- data.frame(a = runif(ictr.n), b = runif(ictr.n), c = runif(ictr.n),
                     f = factor(sample(letters[1:4], ictr.n, replace = TRUE)))
ictr.y <- ictr.X$a + ictr.X$b + (ictr.X$f %in% c("a", "b")) * 0.5 + rnorm(ictr.n, sd = 0.6)
ictr.monotone <- c(TRUE, TRUE, FALSE, FALSE)
ictr.grown <- regressionTree(ictr.X, ictr.y, ictr.monotone, 8)
ictr.tree <- ict(ictr.grown)

# A literal version of the rounds of ICT in R, on the node table of a grown
# regression tree: relabel the current leaves by the isotonic regression of
# their means, merge sibling leaves with equal values into their parent, and
# repeat while the tree violates the order. With direct = FALSE the parent
# gets its own mean, as in the algorithm of the ICT paper. With direct = TRUE
# it keeps the value of its children, which is what ict() does.
referenceIct <- function(tree, direct = TRUE) {
  nodes <- tree$nodes
  mean <- nodes$value
  value <- nodes$value
  leaf <- nodes$leaf
  kept <- rep(TRUE, nrow(nodes))
  order <- tree$leafOrder
  leftRow <- match(nodes$left, nodes$node)
  rightRow <- match(nodes$right, nodes$node)
  rounds <- 0
  merged <- 0

  violating <- function() {
    any(value[match(order$lower, nodes$node)] > value[match(order$upper, nodes$node)])
  }

  while (violating()) {
    rounds <- rounds + 1
    rows <- which(kept & leaf)
    pairs <- cbind(match(order$lower, nodes$node[rows]), match(order$upper, nodes$node[rows]))
    value[rows] <- isotonicRegression(mean[rows], nodes$n[rows], pairs)

    repeat {
      candidates <- which(kept & !leaf)
      candidates <- candidates[leaf[leftRow[candidates]] & leaf[rightRow[candidates]]]
      candidates <- candidates[value[leftRow[candidates]] == value[rightRow[candidates]]]
      if (length(candidates) == 0) break
      k <- candidates[1]
      children <- nodes$node[c(leftRow[k], rightRow[k])]
      kept[c(leftRow[k], rightRow[k])] <- FALSE
      leaf[k] <- TRUE
      value[k] <- if (direct) value[leftRow[k]] else mean[k]
      order$lower[order$lower %in% children] <- nodes$node[k]
      order$upper[order$upper %in% children] <- nodes$node[k]
      order <- unique(order[order$lower != order$upper, ])
      merged <- merged + 1
    }
  }

  list(node = nodes$node[kept], leaf = leaf[kept], value = value[kept], order = sortPairs(order),
       rounds = rounds, merged = merged)
}

# The squared error of a tree on its training data
ictSquaredError <- function(tree) {
  leaves <- tree$nodes[tree$nodes$leaf, ]
  grown <- if (is.null(leaves$grownValue)) leaves$value else leaves$grownValue
  sum(leaves$sse + leaves$n * (leaves$value - grown)^2)
}

# A tree is well formed: every internal node has two children in the table,
# every other node is a leaf without a split, and the sizes add up
expectWellFormed <- function(tree) {
  nodes <- tree$nodes
  inner <- nodes[!nodes$leaf, ]
  expect_true(all(inner$left %in% nodes$node) && all(inner$right %in% nodes$node))
  expect_equal(nodes$n[match(inner$left, nodes$node)] + nodes$n[match(inner$right, nodes$node)], inner$n)
  leaves <- nodes[nodes$leaf, ]
  expect_true(all(is.na(leaves$left)) && all(is.na(leaves$right)) && all(is.na(leaves$splitVar)))
  expect_true(all(vapply(leaves$splitCodes, is.null, logical(1))))
  expect_equal(sum(leaves$n), nodes$n[1])
  expect_true(all(c(tree$leafOrder$lower, tree$leafOrder$upper) %in% leaves$node))
}

test_that("ICT makes a regression tree monotone and prunes it", {
  expect_gt(nrow(monotoneViolations(ictr.grown)), 10)
  expect_equal(nrow(monotoneViolations(ictr.tree)), 0)
  expect_identical(ictr.tree$type, "regression")
  expect_true(ictr.tree$control$relabelled)
  expect_identical(ictr.tree$control$solver, "maxflow")

  steps <- ictr.tree$control$ict
  expect_gt(steps$merged, 0)
  expect_gte(steps$rounds, 1)
  expect_equal(sum(ictr.tree$nodes$leaf), sum(ictr.grown$nodes$leaf) - steps$merged)
  expect_equal(nrow(ictr.tree$nodes), nrow(ictr.grown$nodes) - 2 * steps$merged)
  expectWellFormed(ictr.tree)
})

test_that("ICT on a regression tree follows the algorithm step by step", {
  for (minLeafSize in c(5, 8, 20)) {
    grown <- regressionTree(ictr.X, ictr.y, ictr.monotone, minLeafSize)
    result <- ict(grown)
    reference <- referenceIct(grown)

    expect_identical(result$nodes$node, reference$node)
    expect_identical(result$nodes$leaf, reference$leaf)
    expect_identical(result$nodes$value, reference$value)
    expect_identical(sortPairs(result$leafOrder), reference$order)
    expect_equal(result$control$ict, list(rounds = reference$rounds, merged = reference$merged, method = "direct"))
    expect_equal(reference$rounds, 1)

    # The original algorithm, where a merged node gets its own mean, needs
    # more rounds and ends with the same tree
    published <- referenceIct(grown, direct = FALSE)
    expect_gte(published$rounds, reference$rounds)
    expect_identical(published$node, reference$node)
    expect_identical(published$leaf, reference$leaf)
    expect_equal(published$value, reference$value)
    expect_identical(published$order, reference$order)
  }
})

test_that("no sibling leaves with the same value are left, and merged nodes keep the value of their children", {
  nodes <- ictr.tree$nodes
  inner <- nodes[!nodes$leaf, ]
  left <- match(inner$left, nodes$node)
  right <- match(inner$right, nodes$node)
  bothLeaves <- nodes$leaf[left] & nodes$leaf[right]
  expect_true(all(nodes$value[left][bothLeaves] != nodes$value[right][bothLeaves]))

  # The values from growing are kept for every remaining node
  grown <- ictr.grown$nodes
  expect_identical(nodes$grownValue, grown$value[match(nodes$node, grown$node)])
  expect_identical(nodes$sse, grown$sse[match(nodes$node, grown$node)])

  # A node that became a leaf carries the value that the relabelling gave to
  # the leaves below it
  became <- nodes$leaf & !grown$leaf[match(nodes$node, grown$node)]
  expect_gt(sum(became), 0)
  relabelledValue <- predict(relabel(ictr.grown), ictr.X)
  endsIn <- predict(ictr.tree, ictr.X, type = "node")
  for (k in which(became)) {
    expect_true(all(relabelledValue[endsIn == nodes$node[k]] == nodes$value[k]))
  }
})

test_that("the values of the result are the isotonic regression of the means of its leaves", {
  leaves <- ictr.tree$nodes[ictr.tree$nodes$leaf, ]
  pairs <- cbind(match(ictr.tree$leafOrder$lower, leaves$node), match(ictr.tree$leafOrder$upper, leaves$node))
  fitted <- isotonicRegression(leaves$grownValue, leaves$n, pairs)
  expect_equal(leaves$value, fitted)

  # Pruning only removes splits, so the error lies between the grown and the relabelled tree or above
  expect_gte(ictSquaredError(ictr.tree), ictSquaredError(ictr.grown))
  expect_equal(sum(leaves$n * leaves$value) / sum(leaves$n), mean(ictr.y))
})

test_that("predictions follow the pruned tree", {
  at <- predict(ictr.tree, ictr.X, type = "node")
  leaves <- ictr.tree$nodes[ictr.tree$nodes$leaf, ]
  expect_true(all(at %in% leaves$node))
  expect_equal(as.integer(table(at)[as.character(leaves$node)]), leaves$n)
  expect_equal(as.numeric(tapply(ictr.y, at, mean)[as.character(leaves$node)]), leaves$grownValue)
  expect_identical(predict(ictr.tree, ictr.X), leaves$value[match(at, leaves$node)])

  # The predictions are monotone in the monotone features
  grid <- expand.grid(a = seq(0, 1, 0.1), b = seq(0, 1, 0.1), c = c(0.2, 0.8), f = factor(letters[1:4]))
  fitted <- predict(ictr.tree, grid)
  for (feature in c("a", "b")) {
    other <- setdiff(names(grid), feature)
    groups <- split(seq_len(nrow(grid)), grid[other], drop = TRUE)
    for (rows in groups) {
      rows <- rows[order(grid[[feature]][rows])]
      expect_true(all(diff(fitted[rows]) >= 0))
    }
  }
})

test_that("a monotone regression tree is returned unchanged", {
  # On a single feature the leaves form a chain, and their means increase along it
  increasing <- regressionTree(ictr.X["a"], ictr.X$a, TRUE, 20)
  expect_equal(nrow(monotoneViolations(increasing)), 0)
  result <- ict(increasing)
  expect_identical(result$nodes[names(increasing$nodes)], increasing$nodes)
  expect_identical(result$leafOrder, increasing$leafOrder)
  expect_identical(result$control$ict, list(rounds = 0L, merged = 0L, method = "direct"))
})

test_that("ICT on its own result and on a relabelled tree gives the same tree", {
  again <- ict(ictr.tree)
  expect_identical(again$nodes, ictr.tree$nodes)
  expect_identical(again$leafOrder, ictr.tree$leafOrder)

  # A relabelled tree is monotone already, so it is returned as it is
  relabelled <- relabel(ictr.grown)
  kept <- ict(relabelled)
  expect_identical(kept$nodes, relabelled$nodes)
  expect_identical(kept$control$ict, list(rounds = 0L, merged = 0L, method = "direct"))
})

test_that("ICT predicts the same values as the first relabelling of its input tree", {
  # ICT prunes in nodes whose leaves were pooled by the isotonic regression,
  # and a pruned node keeps the value of its leaves, so the result is the
  # relabelled tree in a smaller form.
  grid <- expand.grid(a = seq(0, 1, 0.1), b = seq(0, 1, 0.1), c = c(0.2, 0.8), f = factor(letters[1:4]))
  pruned <- 0
  for (minLeafSize in c(4, 8, 20)) {
    sequence <- pruneSequence(regressionTree(ictr.X, ictr.y, ictr.monotone, minLeafSize))
    for (alpha in sequence$steps$alpha) {
      tree <- pruneTree(sequence, alpha)
      relabelled <- relabel(tree)
      result <- ict(tree)
      expect_equal(predict(result, ictr.X), predict(relabelled, ictr.X))
      expect_equal(predict(result, grid), predict(relabelled, grid))
      pruned <- pruned + (sum(result$nodes$leaf) < sum(tree$nodes$leaf))
    }
  }
  expect_gt(pruned, 0)
})

test_that("ICT predicts the same values as the first relabelling on the benchmark data", {
  skipWithout("MASS")
  cases <- list(list(X = boston.X, y = boston.response, monotone = rep(TRUE, ncol(boston.X))),
                list(X = boston.X, y = boston.response, monotone = rep(c(TRUE, FALSE), length.out = ncol(boston.X))),
                list(X = cpus.X, y = cpus.response, monotone = rep(TRUE, ncol(cpus.X))))
  for (case in cases) {
    sequence <- pruneSequence(regressionTree(case$X, case$y, case$monotone, 7))
    for (alpha in sequence$steps$alpha) {
      tree <- pruneTree(sequence, alpha)
      expect_equal(predict(ict(tree), case$X), predict(relabel(tree), case$X))
    }
  }
})

test_that("a solver written in R gives the same tree as the exact solver", {
  skipWithout("quadprog")
  custom <- ict(ictr.grown, solver = isotonicRegressionQP)
  expect_identical(custom$control$solver, "custom")
  expect_identical(custom$nodes$node, ictr.tree$nodes$node)
  expect_identical(custom$nodes$leaf, ictr.tree$nodes$leaf)
  expect_equal(custom$nodes$value, ictr.tree$nodes$value, tolerance = 1e-6)
  expect_identical(custom$control$ict, ictr.tree$control$ict)
  expect_equal(nrow(monotoneViolations(custom)), 0)
})

test_that("an ICT regression tree prints its title and its steps", {
  output <- capture.output(print(ictr.tree))
  expect_match(output[1], "^Isotonic regression tree: ")
  expect_true(any(grepl("^Violating leaf pairs: 0 of ", output)))
  expect_true(any(grepl("^ICT: [0-9]+ rounds?, [0-9]+ sibling pairs? merged, leaves [0-9]+ -> [0-9]+$", output)))
})
