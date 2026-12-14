# A regression tree for a quantile: grown on the squared error, with the
# quantile of the response as the value of a node and the pinball loss as its
# error. The tests compare every stage with a calculation in R.

quantileData <- function(n, seed) {
  set.seed(seed)
  X <- data.frame(a = runif(n), b = round(runif(n), 1), c = runif(n), f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
  # Rounded responses give ties between leaves, and the noise grows with a
  y <- round(X$a + X$b + (X$f == "a") * 0.5 + rnorm(n, sd = 0.2 + 0.6 * X$a), 1)
  list(X = X, y = y, monotone = c(TRUE, TRUE, FALSE, FALSE))
}

pinball <- function(y, q, level) sum(ifelse(y >= q, level * (y - q), (1 - level) * (q - y)))
lowerQuantile <- function(y, level) as.numeric(quantile(y, level, type = 1))

# The responses of every leaf of a tree, from the data
responsesOf <- function(tree, X, y) split(y, factor(predict(tree, X, type = "node"), levels = tree$nodes$node[tree$nodes$leaf]))

test_that("a tree for a quantile has the splits of the tree of means and the quantiles of its nodes", {
  data <- quantileData(500, 3)
  means <- regressionTree(data$X, data$y, data$monotone, 5)
  for (level in c(0.5, 0.1, 0.9)) {
    tree <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = level)
    structure <- c("node", "parent", "left", "right", "leaf", "n", "splitVar", "splitValue", "splitLevels")
    expect_identical(tree$nodes[structure], means$nodes[structure])
    expect_identical(tree$leafOrder, means$leafOrder)
    expect_identical(tree$type, "regression")
    expect_identical(tree$quantiles, level)
    expect_null(tree$nodes$sse)
    expect_identical(tree$training$y, data$y)

    # The value and the loss of every node, also of the internal ones, from
    # the rows that pass through it
    leafOf <- predict(tree, data$X, type = "node")
    expect_identical(tree$training$leaf, leafOf)
    parentOf <- tree$nodes$parent
    for (k in sample(nrow(tree$nodes), 40)) {
      below <- leafOf
      inNode <- rep(FALSE, length(below))
      while (any(!is.na(below))) {
        inNode <- inNode | (!is.na(below) & below == tree$nodes$node[k])
        below <- parentOf[match(below, tree$nodes$node)]
      }
      expect_identical(sum(inNode), tree$nodes$n[k])
      expect_identical(tree$nodes$value[k], lowerQuantile(data$y[inNode], level))
      expect_equal(tree$nodes$loss[k], pinball(data$y[inNode], tree$nodes$value[k], level), tolerance = 1e-12)
    }
  }
  expect_identical(regressionTree(data$X, data$y, data$monotone, 5, quantiles = NULL), means)
})

test_that("relabel() gives the monotone quantiles of the responses of the leaves", {
  for (seed in 1:4) {
    data <- quantileData(400, 10 + seed)
    for (level in c(0.5, 0.2, 0.75)) {
      tree <- regressionTree(data$X, data$y, data$monotone, 4, quantiles = level)
      expect_false(isMonotone(tree))
      relabelled <- relabel(tree)
      expect_true(isMonotone(relabelled))

      leaves <- tree$nodes$node[tree$nodes$leaf]
      order <- tree$leafOrder
      pairs <- cbind(match(order$lower, leaves), match(order$upper, leaves))
      storage.mode(pairs) <- "integer"
      expected <- isotonicQuantiles(unname(responsesOf(tree, data$X, data$y)), pairs, level)
      expect_identical(relabelled$nodes$value[relabelled$nodes$leaf], expected)
      expect_identical(relabelled$nodes$grownValue, tree$nodes$value)

      # All pairs of the order give the same values as the stored pairs
      all <- leafOrder(tree)
      allPairs <- cbind(match(all$lower, leaves), match(all$upper, leaves))
      storage.mode(allPairs) <- "integer"
      expect_identical(isotonicQuantiles(unname(responsesOf(tree, data$X, data$y)), allPairs, level), expected)

      # No higher training loss than the monotone tree of means, whose values
      # are monotone as well
      loss <- function(fitted) sum(mapply(function(y, q) pinball(y, q, level), responsesOf(tree, data$X, data$y),
                                          fitted$nodes$value[fitted$nodes$leaf]))
      expect_lte(loss(relabelled), loss(relabel(regressionTree(data$X, data$y, data$monotone, 4))) + 1e-9)
    }
  }
})

test_that("ict() merges sibling leaves with the same quantile and keeps the predictions of relabel()", {
  for (seed in 1:4) {
    data <- quantileData(400, 20 + seed)
    for (level in c(0.5, 0.3)) {
      tree <- regressionTree(data$X, data$y, data$monotone, 4, quantiles = level)
      relabelled <- relabel(tree)
      made <- ict(tree)
      expect_true(isMonotone(made))
      expect_lt(sum(made$nodes$leaf), sum(tree$nodes$leaf))
      expect_identical(predict(made, data$X), predict(relabelled, data$X))
      expect_identical(made$control$ict$rounds, 1L)
      # No two sibling leaves share a value
      leaves <- made$nodes[made$nodes$leaf, ]
      siblings <- split(leaves$value, leaves$parent)
      expect_false(any(vapply(siblings, function(v) length(v) == 2 && v[1] == v[2], logical(1))))

      # The tree stays usable: relabelling it again changes nothing, and the
      # responses of its leaves are found from the stored rows
      again <- ict(made)
      expect_identical(again$nodes$value, made$nodes$value)
      expect_identical(relabel(made)$nodes$value, made$nodes$value)
    }
  }
})

test_that("the pruning sequence of a tree for a quantile works on the pinball loss", {
  data <- quantileData(500, 31)
  level <- 0.5
  tree <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = level)
  sequence <- pruneSequence(tree)
  steps <- sequence$steps
  # The tree is grown on the squared error, so a split can leave the pinball
  # loss as it is. Such splits are removed at the complexity 0 of the first
  # step.
  expect_lte(steps$leaves[1], sum(tree$nodes$leaf))
  expect_identical(steps$alpha[1], 0)
  expect_identical(steps$leaves[nrow(steps)], 1L)
  for (s in unique(round(seq(1, nrow(steps), length.out = 12)))) {
    pruned <- pruneTree(sequence, steps$alpha[s])
    expect_identical(sum(pruned$nodes$leaf), steps$leaves[s])
    responses <- responsesOf(pruned, data$X, data$y)
    values <- pruned$nodes$value[pruned$nodes$leaf]
    # A leaf of the pruned tree has the quantile of all its responses
    expect_identical(values, unname(vapply(responses, lowerQuantile, numeric(1), level = level)))
    expect_equal(steps$error[s], sum(mapply(function(y, q) pinball(y, q, level), responses, values)) / length(data$y),
                 tolerance = 1e-10)

    # A pruned tree is made monotone from the stored rows
    made <- ict(pruned)
    expect_true(isMonotone(made))
    leaves <- pruned$nodes$node[pruned$nodes$leaf]
    pairs <- cbind(match(pruned$leafOrder$lower, leaves), match(pruned$leafOrder$upper, leaves))
    storage.mode(pairs) <- "integer"
    expected <- isotonicQuantiles(unname(responses), pairs, level)
    expect_identical(relabel(pruned)$nodes$value[pruned$nodes$leaf], expected)
    expect_identical(predict(made, data$X), expected[match(predict(pruned, data$X, type = "node"), leaves)])
  }
})

test_that("the cross-validation of a tree for a quantile gives the pinball loss of the monotone trees per step", {
  data <- quantileData(400, 41)
  for (level in c(0.5, 0.8)) {
    grown <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = level)
    sequence <- pruneSequence(grown)
    at <- sequence$steps$alpha[unique(round(seq(1, nrow(sequence$steps), length.out = 15)))]
    set.seed(7)
    fold <- sample(rep_len(1:5, length(data$y)))
    cv <- cvErrors(data$X, data$y, fold, data$monotone, 5, at, NULL, TRUE, NULL, 0, level)
    expect_identical(cv$scale, diff(range(data$y)))

    total <- numeric(length(at))
    for (v in 1:5) {
      out <- fold == v
      partTree <- regressionTree(data$X[!out, ], data$y[!out], data$monotone, 5, quantiles = level)
      partSequence <- pruneSequence(partTree)
      for (s in seq_along(at)) {
        predicted <- predict(ict(pruneTree(partSequence, at[s])), data$X[out, ])
        total[s] <- total[s] + pinball(data$y[out], predicted, level)
      }
    }
    expect_equal(cv$total * cv$scale, total, tolerance = 1e-10)

    # The table of the steps: leaves and training loss of the monotone trees
    described <- sequenceTable(grown, sequence$pruneAlpha, sequence$steps$alpha, NULL, TRUE)
    for (s in unique(round(seq(1, nrow(sequence$steps), length.out = 10)))) {
      made <- ict(pruneTree(sequence, sequence$steps$alpha[s]))
      expect_identical(described$leaves[s], sum(made$nodes$leaf))
      expect_equal(described$error[s], pinball(data$y, predict(made, data$X), level) / length(data$y), tolerance = 1e-10)
    }
  }
})

test_that("isotonicTree() with quantiles selects a monotone tree for the quantile", {
  data <- quantileData(500, 51)
  set.seed(5)
  tree <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = 0.5)
  expect_true(isMonotone(tree))
  expect_identical(tree$quantiles, 0.5)
  table <- tree$control$prune$table
  expect_identical(sum(tree$nodes$leaf), table$ictLeaves[table$selected])
  expect_equal(table$error[table$selected], pinball(data$y, predict(tree, data$X), 0.5) / length(data$y), tolerance = 1e-10)
  expect_true(all(table$cvError > 0 & table$cvError < diff(range(data$y))))
  expect_true(all(predict(tree, data$X) %in% data$y))

  # The same tree from the stages
  set.seed(5)
  staged <- selectTree(pruneSequence(regressionTree(data$X, data$y, data$monotone, 5, quantiles = 0.5)), data$X, data$y)
  expect_identical(tree, staged)

  # The formula interface and prune = "none"
  frame <- data.frame(data$X, y = data$y)
  grown <- isotonicTree(y ~ ., data = frame, monotone = data$monotone, minLeafSize = 5, quantiles = 0.9, prune = "none")
  expect_identical(grown, ict(regressionTree(data$X, data$y, data$monotone, 5, quantiles = 0.9)))
  low <- isotonicTree(y ~ ., data = frame, monotone = data$monotone, minLeafSize = 5, quantiles = 0.1, prune = "none")
  expect_gt(mean(predict(grown, data$X)), mean(predict(low, data$X)))
  expect_output(print(tree), "quantile at level 0.5")
  expect_output(print(tree), "loss")
})

test_that("wrong use of quantiles is refused", {
  data <- quantileData(100, 61)
  classes <- cut(data$y, 3)
  expect_error(regressionTree(data$X, data$y, data$monotone, 5, quantiles = 0.505), "multiple of 0.01")
  expect_error(regressionTree(data$X, data$y, data$monotone, 5, quantiles = c(0.1, 0.9)), "not supported yet")
  expect_error(regressionTree(data$X, data$y, data$monotone, 5, quantiles = "0.5"), "quantiles must be NULL or a quantile level")
  expect_error(isotonicTree(data$X, classes, quantiles = 0.5), "needs a numeric response")
  solver <- function(values, weights, pairs) isotonicRegression(values, weights, pairs)
  expect_error(isotonicTree(data$X, data$y, quantiles = 0.5, solver = solver), "built-in solver")
  tree <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = 0.5)
  expect_error(relabel(tree, solver = solver), "built-in solver")
  expect_error(ict(tree, solver = solver), "built-in solver")
  broken <- tree
  broken$training <- NULL
  expect_error(ict(broken), "does not hold its training responses")
  # A row that is moved to another leaf no longer fits the sizes of the leaves
  broken <- tree
  leaves <- broken$nodes$node[broken$nodes$leaf]
  broken$training$leaf[1] <- setdiff(leaves, tree$training$leaf[1])[1]
  expect_error(ict(broken), "do not match its node table")
  broken$training$leaf <- rev(tree$training$leaf)[-1]
  expect_error(ict(broken), "one leaf and one response")
})