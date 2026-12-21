# Trees with splits on a weighted sum of the monotone numeric features. They
# are grown with the argument oblique. The helpers obliqueTree(), obliqueData()
# and obliqueNodes() are in helper-oblique.R.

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
  # The tree apart from the rows per feature that it keeps for the cross-validation
  plain <- function(tree, rowsPerFeature) {
    expect_identical(tree$control$obliqueRowsPerFeature, rowsPerFeature)
    tree$control$obliqueRowsPerFeature <- NULL
    tree
  }
  for (seed in 1:3) {
    case <- obliqueData(seed)
    for (y in list(case$class, case$two)) {
      expect_identical(plain(obliqueTree(case$X, y, case$monotone, 5, 1000), 1000), classificationTree(case$X, y, case$monotone, 5))
    }
    expect_identical(plain(obliqueTree(case$X, case$score, case$monotone, 5, 1000), 1000), regressionTree(case$X, case$score, case$monotone, 5))
    for (criterion in c("squaredError", "pinball")) {
      expect_identical(plain(obliqueTree(case$X, case$score, case$monotone, 5, 1000, quantiles = c(0.1, 0.5), criterion = criterion), 1000),
                       regressionTree(case$X, case$score, case$monotone, 5, quantiles = c(0.1, 0.5), criterion = criterion))
    }
  }
  # FALSE and 0 ask for ordinary splits, and TRUE stands for 5 rows per feature
  case <- obliqueData(3)
  expect_identical(obliqueTree(case$X, case$two, case$monotone, 5, FALSE), classificationTree(case$X, case$two, case$monotone, 5))
  expect_identical(obliqueTree(case$X, case$score, case$monotone, 5, 0), regressionTree(case$X, case$score, case$monotone, 5))
  expect_identical(obliqueTree(case$X, case$score, case$monotone, 5, TRUE), obliqueTree(case$X, case$score, case$monotone, 5, 5))
  # One monotone numeric feature gives no weighted sum
  case <- obliqueData(4)
  one <- c(TRUE, FALSE, FALSE, TRUE, FALSE, TRUE)
  expect_identical(plain(obliqueTree(case$X, case$score, one, 5), 5), regressionTree(case$X, case$score, one, 5))
})

test_that("classes that a tilted line separates need one oblique split", {
  set.seed(1)
  X <- data.frame(a = runif(200), b = runif(200))
  y <- factor(ifelse(X$a + X$b < 1, "low", "high"), levels = c("low", "high"))
  # Without noise the line of the least squares fit is close to the true one
  tree <- obliqueTree(X, y, c(TRUE, TRUE), 5)
  expect_length(tree$nodes$splitWeights[[1]], 2)
  expect_true(all(abs(tree$nodes$splitWeights[[1]] - 1) < 0.2))
  expect_lt(sum(tree$nodes$leaf), sum(classificationTree(X, y, c(TRUE, TRUE), 5)$nodes$leaf))

  # A regression tree on a response with one step across the line
  step <- obliqueTree(X, as.numeric(y), c(TRUE, TRUE), 5)
  expect_length(step$nodes$splitWeights[[1]], 2)
})

test_that("the weights are the slopes of the rows of the node, and the split is the best one on their sum", {
  checks <- newChecks()
  found <- 0
  for (seed in 1:5) {
    case <- obliqueData(seed)
    levels <- c(0.1, 0.5, 0.9)
    for (kind in c("mean", "two", "class", "pinball")) {
      y <- if (kind %in% c("mean", "pinball")) case$score else case[[kind]]
      tree <- if (kind == "pinball") {
        obliqueTree(case$X, y, case$monotone, 5, quantiles = levels, criterion = "pinball")
      } else {
        obliqueTree(case$X, y, case$monotone, 5)
      }
      rows <- rowsOfNodes(tree, case$X)
      numbers <- as.numeric(y)
      # The cost of a side: its squared error, its pinball loss or the impurity of ordered classes
      costOf <- function(values) {
        if (kind == "pinball") {
          q <- quantile(values, levels, type = 1)
          sum(vapply(1:3, function(j) sum(pmax(levels[j] * (values - q[j]), (levels[j] - 1) * (values - q[j]))), numeric(1)))
        } else if (is.factor(y)) {
          shares <- cumsum(tabulate(values, nlevels(y))) / length(values)
          length(values) * 2 * sum(shares * (1 - shares))
        } else {
          sum((values - mean(values))^2)
        }
      }
      for (k in obliqueNodes(tree)) {
        checks$case("seed ", seed, ", ", kind, ", node ", tree$nodes$node[k])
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
      tree <- obliqueTree(case$X, y, case$monotone, 3, 5)
      checks$true(length(obliqueNodes(tree)) > 0)
      checkConsistentPredictions(checks, tree, case$X, y)
    }

    tree <- obliqueTree(case$X, case$score, case$monotone, 3, 5)
    leaves <- predict(tree, case$X, type = "node")
    at <- match(leaves, tree$nodes$node)
    checks$same(tabulate(at, nrow(tree$nodes))[tree$nodes$leaf], tree$nodes$n[tree$nodes$leaf])
    checks$equal(ave(case$score, at), predict(tree, case$X))

    tree <- obliqueTree(case$X, case$score, case$monotone, 3, quantiles = c(0.2, 0.7))
    checks$true(length(obliqueNodes(tree)) > 0)
    at <- predict(tree, case$X, type = "node")
    checks$same(at, tree$training$leaf)
    fitted <- predict(tree, case$X, type = "quantile")
    checks$equal(unname(fitted[, 1]), ave(case$score, at, FUN = function(v) quantile(v, 0.2, type = 1)))
    checks$equal(unname(fitted[, 2]), ave(case$score, at, FUN = function(v) quantile(v, 0.7, type = 1)))
  }
  expectChecks(checks)
})

test_that("infinite values and repeated features do not disturb an oblique split", {
  case <- obliqueData(2)
  X <- case$X
  X$a[1:3] <- c(Inf, -Inf, Inf)
  X$twin <- X$b
  monotone <- c(case$monotone, TRUE)
  tree <- obliqueTree(X, case$score, monotone, 5)
  expect_gt(length(obliqueNodes(tree)), 0)
  leaves <- predict(tree, X, type = "node")
  expect_identical(tabulate(match(leaves, tree$nodes$node), nrow(tree$nodes))[tree$nodes$leaf], tree$nodes$n[tree$nodes$leaf])
})

test_that("print() shows the weighted sums", {
  tree <- obliqueTree(trees[c("Girth", "Height")], trees$Volume, c(TRUE, TRUE), 5)
  expect_output(print(tree), "^Regression tree with oblique splits: ")
  expect_output(print(tree), "Girth + 0.", fixed = TRUE)
  expect_output(print(tree), "Violating leaf pairs: [0-9]+ of [0-9]+ \\(with oblique splits the order can hold more pairs than needed\\)")
})

test_that("the plots refuse a tree with oblique splits", {
  case <- obliqueData(1)
  tree <- obliqueTree(case$X, case$two, case$monotone, 5)
  expect_error(plot(tree), "does not support a tree with oblique splits yet")
  X <- case$X[c("a", "b")]
  two <- obliqueTree(X, case$score, c(TRUE, TRUE), 5)
  expect_error(plotPartition(two, X, case$score), "does not support a tree with oblique splits yet")
})

test_that("wrong arguments are refused", {
  case <- obliqueData(1)
  for (wrong in list(-1, NA, NaN, Inf, "yes", c(TRUE, TRUE), numeric(0))) {
    expect_error(obliqueTree(case$X, case$two, case$monotone, 5, wrong), "oblique must be")
    expect_error(obliqueTree(case$X, case$score, case$monotone, 5, wrong), "oblique must be")
    expect_error(isotonicTree(case$X, case$score, prune = "none", oblique = wrong), "oblique must be")
  }
  case$two[3] <- NA
  expect_error(obliqueTree(case$X, case$two, case$monotone, 5), "1 of 300 rows")
})

test_that("isotonicTree() grows monotone trees of every type with oblique splits", {
  checks <- newChecks()
  for (seed in 1:3) {
    case <- obliqueData(seed, 250)
    data <- cbind(case$X, y = case$score, class = case$class)
    set.seed(300 + seed)
    # Points that lie above the first ones in every monotone feature and are equal in the other
    low <- case$X[sample(250, 2000, replace = TRUE), ]
    low$a <- runif(2000)
    low$b <- 100 * runif(2000)
    high <- low
    high$a <- low$a + runif(2000, 0, 0.3)
    high$b <- low$b + runif(2000, 0, 30)
    high$k <- low$k + sample(0:2, 2000, replace = TRUE)

    kinds <- list(
      class = list(y = case$class), mean = list(y = case$score),
      median = list(y = case$score, quantiles = 0.5),
      interval = list(y = case$score, quantiles = c(0.1, 0.5, 0.9)),
      pinball = list(y = case$score, quantiles = quantileOptions(c(0.1, 0.9), criterion = "pinball", calibrate = "shift"))
    )
    for (name in names(kinds)) for (prune in c("cv", "none")) {
      checks$case("seed ", seed, ", ", name, ", ", prune)
      set.seed(seed)
      tree <- do.call(isotonicTree, c(list(case$X, prune = if (prune == "cv") pruneOptions(folds = 4) else "none", oblique = TRUE), kinds[[name]]))
      checks$true(length(obliqueNodes(tree)) > 0)
      checks$same(tree$control$obliqueRowsPerFeature, 5)
      checks$same(nrow(monotoneViolations(tree)), 0L)
      if (is.null(kinds[[name]]$quantiles)) {
        checks$true(all(as.numeric(predict(tree, low)) <= as.numeric(predict(tree, high))))
      } else {
        below <- predict(tree, low, type = "quantile")
        checks$true(all(below <= predict(tree, high, type = "quantile")))
        # The levels do not cross
        checks$true(all(below[, 1] <= below[, ncol(below)]))
      }
    }
    set.seed(seed); first <- isotonicTree(case$X, case$score, oblique = 8)
    set.seed(seed); second <- isotonicTree(y ~ a + b + k + flag + f + o, data = data, oblique = 8)
    checks$same(first$nodes, second$nodes)
    checks$same(second$control$obliqueRowsPerFeature, 8)
  }
  expectChecks(checks)
})

test_that("a hint says why oblique splits are not possible", {
  old <- options(isotonicTrees.hints = TRUE)
  on.exit(options(old))
  case <- obliqueData(1, 100)
  y <- case$score
  expect_message(isotonicTree(case$X[c("a", "f")], y, monotone = "a", prune = "none", oblique = TRUE), "has only one, a.",
                 fixed = TRUE, class = "isotonicTreesHint")
  expect_message(isotonicTree(case$X[c("a", "b")], y, monotone = "a", prune = "none", oblique = 10), "only one, a.", fixed = TRUE)
  expect_message(isotonicTree(case$X[c("flag", "o")], y, prune = "none", oblique = TRUE), "the data has none.", fixed = TRUE)
  expect_silent(isotonicTree(case$X[c("a", "k")], y, prune = "none", oblique = TRUE))
  expect_silent(isotonicTree(case$X["a"], y, prune = "none"))
})
