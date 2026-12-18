# Trees with splits on a weighted sum of the monotone numeric features. They
# are grown by the internal function growOblique().

# Data whose response follows a weighted sum of a and b, with an integer, a
# logical and two factor features beside them
obliqueData <- function(seed, n = 300) {
  set.seed(seed)
  X <- data.frame(
    a = runif(n), b = 100 * runif(n), k = sample(1:6, n, replace = TRUE), flag = runif(n) < 0.5,
    f = factor(sample(c("p", "q", "r"), n, replace = TRUE)),
    o = factor(sample(c("lo", "mid", "hi"), n, replace = TRUE), levels = c("lo", "mid", "hi"), ordered = TRUE)
  )
  score <- X$a + X$b / 100 + X$k / 12 + (X$f == "q") * 0.3 + rnorm(n, sd = 0.2)
  list(X = X, score = score, class = cut(score, 4, labels = c("c1", "c2", "c3", "c4")), two = cut(score, 2, labels = c("low", "high")),
       monotone = c(TRUE, TRUE, TRUE, TRUE, FALSE, TRUE))
}

obliqueNodes <- function(tree) which(!vapply(tree$nodes$splitWeights, is.null, logical(1)))

# The rows of every node, found in R from the splits in the node table
rowsOfNodes <- function(tree, X) {
  nodes <- tree$nodes
  rows <- vector("list", nrow(nodes))
  rows[[1]] <- seq_len(nrow(X))
  for (k in which(!nodes$leaf)) {
    own <- X[rows[[k]], ]
    weights <- nodes$splitWeights[[k]]
    left <- if (!is.null(weights)) {
      drop(as.matrix(own[names(weights)]) %*% weights) < nodes$splitValue[k]
    } else if (!is.null(nodes$splitCodes[[k]])) {
      as.integer(own[[nodes$splitVar[k]]]) %in% nodes$splitCodes[[k]]
    } else {
      as.numeric(own[[nodes$splitVar[k]]]) < nodes$splitValue[k]
    }
    rows[[match(nodes$left[k], nodes$node)]] <- rows[[k]][left]
    rows[[match(nodes$right[k], nodes$node)]] <- rows[[k]][!left]
  }
  rows
}

test_that("a tree for which no oblique split is allowed is the ordinary tree", {
  for (seed in 1:3) {
    case <- obliqueData(seed)
    for (y in list(case$class, case$two)) {
      expect_identical(growOblique(case$X, y, case$monotone, 5, 1000), classificationTree(case$X, y, case$monotone, 5))
    }
    expect_identical(growOblique(case$X, case$score, case$monotone, 5, 1000), regressionTree(case$X, case$score, case$monotone, 5))
  }
  # One monotone numeric feature gives no weighted sum
  case <- obliqueData(4)
  one <- c(TRUE, FALSE, FALSE, TRUE, FALSE, TRUE)
  expect_identical(growOblique(case$X, case$score, one, 5), regressionTree(case$X, case$score, one, 5))
})

test_that("classes that a tilted line separates need one oblique split", {
  set.seed(1)
  X <- data.frame(a = runif(200), b = runif(200))
  y <- factor(ifelse(X$a + X$b < 1, "low", "high"), levels = c("low", "high"))
  # Without noise the line of the least squares fit is close to the true one
  tree <- growOblique(X, y, c(TRUE, TRUE), 5)
  expect_length(tree$nodes$splitWeights[[1]], 2)
  expect_true(all(abs(tree$nodes$splitWeights[[1]] - 1) < 0.2))
  expect_lt(sum(tree$nodes$leaf), sum(classificationTree(X, y, c(TRUE, TRUE), 5)$nodes$leaf))

  # A regression tree on a response with one step across the line
  step <- growOblique(X, as.numeric(y), c(TRUE, TRUE), 5)
  expect_length(step$nodes$splitWeights[[1]], 2)
})

test_that("the weights are the slopes of the rows of the node, and the split is the best one on their sum", {
  checks <- newChecks()
  found <- 0
  for (seed in 1:5) {
    case <- obliqueData(seed)
    for (y in list(case$score, case$two, case$class)) {
      tree <- growOblique(case$X, y, case$monotone, 5)
      rows <- rowsOfNodes(tree, case$X)
      numbers <- as.numeric(y)
      # The sum of the costs of two sides, squared error or the impurity of ordered classes
      costOf <- function(values) {
        if (is.factor(y)) {
          shares <- cumsum(tabulate(values, nlevels(y))) / length(values)
          length(values) * 2 * sum(shares * (1 - shares))
        } else {
          sum((values - mean(values))^2)
        }
      }
      for (k in obliqueNodes(tree)) {
        checks$case("seed ", seed, ", node ", tree$nodes$node[k])
        found <- found + 1
        weights <- tree$nodes$splitWeights[[k]]
        own <- case$X[rows[[k]], ]
        values <- numbers[rows[[k]]]
        checks$same(length(values), tree$nodes$n[k])

        # Only monotone numeric features take part, the largest weight is one
        checks$true(all(names(weights) %in% c("a", "b", "k")) && length(weights) >= 2)
        checks$true(all(weights > 0) && max(weights) == 1)
        slopes <- nonNegativeFit(as.matrix(own[c("a", "b", "k")]), values)
        names(slopes) <- c("a", "b", "k")
        checks$equal(weights, (slopes / max(slopes))[slopes > 0])

        # The node has five rows for every feature that varies in it, and no other cut of the sum is better
        varies <- vapply(own[c("a", "b", "k")], function(x) min(x) < max(x), logical(1))
        checks$true(length(values) >= 5 * sum(varies))
        sums <- drop(as.matrix(own[names(weights)]) %*% weights)
        left <- sums < tree$nodes$splitValue[k]
        cuts <- sort(unique(sums))[-1]
        costs <- vapply(cuts, function(cut) {
          if (min(sum(sums < cut), sum(sums >= cut)) < 5) Inf else costOf(values[sums < cut]) + costOf(values[sums >= cut])
        }, numeric(1))
        checks$equal(costOf(values[left]) + costOf(values[!left]), min(costs))
      }
    }
  }
  checks$true(found > 20)
  expectChecks(checks)
})

test_that("predict() sends the training rows to the leaves they were grown in", {
  checks <- newChecks()
  for (seed in 1:10) {
    checks$case("seed ", seed)
    case <- obliqueData(seed)
    for (y in list(case$class, case$two)) {
      tree <- growOblique(case$X, y, case$monotone, 3, 5)
      checks$true(length(obliqueNodes(tree)) > 0)
      checkConsistentPredictions(checks, tree, case$X, y)
    }

    tree <- growOblique(case$X, case$score, case$monotone, 3, 5)
    leaves <- predict(tree, case$X, type = "node")
    at <- match(leaves, tree$nodes$node)
    checks$same(tabulate(at, nrow(tree$nodes))[tree$nodes$leaf], tree$nodes$n[tree$nodes$leaf])
    checks$equal(ave(case$score, at), predict(tree, case$X))
  }
  expectChecks(checks)
})

test_that("infinite values and repeated features do not disturb an oblique split", {
  case <- obliqueData(2)
  X <- case$X
  X$a[1:3] <- c(Inf, -Inf, Inf)
  X$twin <- X$b
  monotone <- c(case$monotone, TRUE)
  tree <- growOblique(X, case$score, monotone, 5)
  expect_gt(length(obliqueNodes(tree)), 0)
  leaves <- predict(tree, X, type = "node")
  expect_identical(tabulate(match(leaves, tree$nodes$node), nrow(tree$nodes))[tree$nodes$leaf], tree$nodes$n[tree$nodes$leaf])
})

test_that("print() shows the weighted sums", {
  tree <- growOblique(trees[c("Girth", "Height")], trees$Volume, c(TRUE, TRUE), 5)
  expect_output(print(tree), "^Regression tree with oblique splits: ")
  expect_output(print(tree), "Girth + 0.", fixed = TRUE)
  expect_output(print(tree), "Violating leaf pairs: not known", fixed = TRUE)
})

test_that("functions that need the order on the leaves refuse a tree with oblique splits", {
  case <- obliqueData(1)
  tree <- growOblique(case$X, case$two, case$monotone, 5)
  expect_null(tree$leafOrder)
  for (refuses in list(leafOrder, monotoneViolations, relabel, ict, pruneSequence, plot)) {
    expect_error(refuses(tree), "does not support a tree with oblique splits yet")
  }
})

test_that("wrong arguments are refused", {
  case <- obliqueData(1)
  expect_error(growOblique(case$X, case$two, case$monotone, 5, 0), "rowsPerFeature")
  expect_error(growOblique(case$X, as.character(case$two), case$monotone, 5), "y must be a factor")
  case$two[3] <- NA
  expect_error(growOblique(case$X, case$two, case$monotone, 5), "1 of 300 rows")
})
