# The split criterion "pinball" of a regression tree for quantiles: every
# split is compared with a search over all candidate splits in R.

pinballData <- function(n, seed) {
  set.seed(seed)
  X <- data.frame(a = runif(n), b = round(runif(n), 1), c = sample(1:6, n, replace = TRUE))
  # The noise grows with a, which the mean does not show
  y <- round(X$b + rnorm(n, sd = 0.1 + X$a), 1)
  list(X = X, y = y, monotone = c(TRUE, TRUE, FALSE))
}

# The pinball loss of responses around their own quantiles, averaged over the levels
ownLoss <- function(y, levels) {
  mean(vapply(levels, function(level) {
    q <- as.numeric(quantile(y, level, type = 1))
    sum(ifelse(y >= q, level * (y - q), (1 - level) * (q - y)))
  }, numeric(1)))
}

# The lowest loss of a split of the rows on an ordered feature, Inf without one
bestSplitLoss <- function(X, y, levels, minLeafSize) {
  best <- Inf
  for (feature in names(X)) {
    x <- X[[feature]]
    for (cut in head(sort(unique(x)), -1)) {
      left <- x <= cut
      if (sum(left) >= minLeafSize && sum(!left) >= minLeafSize) {
        best <- min(best, ownLoss(y[left], levels) + ownLoss(y[!left], levels))
      }
    }
  }
  best
}

# The rows of the data in every node of a tree
rowsOfNodes <- function(tree, X) {
  nodes <- tree$nodes
  at <- predict(tree, X, type = "node")
  rows <- lapply(nodes$node, function(k) which(at == k))
  for (k in rev(seq_len(nrow(nodes)))) {
    if (!nodes$leaf[k]) rows[[k]] <- sort(c(rows[[match(nodes$left[k], nodes$node)]], rows[[match(nodes$right[k], nodes$node)]]))
  }
  rows
}

test_that("every split on the pinball loss is the best one of a full search", {
  for (case in list(list(seed = 1, levels = 0.5), list(seed = 2, levels = c(0.1, 0.5, 0.9)), list(seed = 3, levels = 0.9),
                    list(seed = 4, levels = c(0.25, 0.75)))) {
    data <- pinballData(250, case$seed)
    minLeafSize <- 6
    tree <- regressionTree(data$X, data$y, data$monotone, minLeafSize, quantiles = case$levels, criterion = "pinball")
    expect_identical(tree$control$criterion, "pinball")
    nodes <- tree$nodes
    rows <- rowsOfNodes(tree, data$X)
    expect_gt(sum(!nodes$leaf), 5)
    for (k in seq_len(nrow(nodes))) {
      here <- rows[[k]]
      expect_equal(nodes$loss[k], ownLoss(data$y[here], case$levels), tolerance = 1e-10)
      best <- bestSplitLoss(data$X[here, , drop = FALSE], data$y[here], case$levels, minLeafSize)
      if (nodes$leaf[k]) {
        # No split lowers the loss of a leaf
        expect_gte(best, nodes$loss[k] - 1e-9)
      } else {
        children <- match(c(nodes$left[k], nodes$right[k]), nodes$node)
        expect_equal(sum(nodes$loss[children]), best, tolerance = 1e-9)
        expect_lt(sum(nodes$loss[children]), nodes$loss[k])
      }
    }
  }
})

test_that("of splits with the same pinball loss the first one is taken", {
  ties <- 0
  for (case in list(list(seed = 5, levels = 0.5), list(seed = 6, levels = c(0.1, 0.5, 0.9)), list(seed = 7, levels = c(0.25, 0.75)))) {
    data <- pinballData(250, case$seed)
    minLeafSize <- 6
    tree <- regressionTree(data$X, data$y, data$monotone, minLeafSize, quantiles = case$levels, criterion = "pinball")
    nodes <- tree$nodes
    rows <- rowsOfNodes(tree, data$X)
    for (k in which(!nodes$leaf)) {
      here <- rows[[k]]
      y <- data$y[here]

      # All candidate splits in the order of the search, with their loss
      found <- list()
      for (feature in names(data$X)) {
        x <- data$X[[feature]][here]
        for (cut in head(sort(unique(x)), -1)) {
          left <- x <= cut
          if (sum(left) >= minLeafSize && sum(!left) >= minLeafSize) {
            found[[length(found) + 1]] <- list(left = here[left], loss = ownLoss(y[left], case$levels) + ownLoss(y[!left], case$levels))
          }
        }
      }
      loss <- vapply(found, function(candidate) candidate$loss, numeric(1))
      equal <- which(loss <= min(loss) * (1 + 1e-7))
      ties <- ties + (length(equal) > 1)
      expect_identical(rows[[match(nodes$left[k], nodes$node)]], found[[equal[1]]]$left)
    }
  }
  # The data is rounded so that such splits occur
  expect_gt(ties, 5)
})

test_that("a tree grown on the pinball loss differs from the tree grown on the squared error and passes through the package", {
  data <- pinballData(400, 11)
  levels <- c(0.1, 0.5, 0.9)
  squared <- regressionTree(data$X, data$y, data$monotone, 6, quantiles = levels)
  tree <- regressionTree(data$X, data$y, data$monotone, 6, quantiles = levels, criterion = "pinball")
  expect_null(squared$control$criterion)
  expect_identical(regressionTree(data$X, data$y, data$monotone, 6, quantiles = levels, criterion = "squaredError"), squared)
  expect_false(identical(tree$nodes$splitVar, squared$nodes$splitVar))
  # The spread grows with a, which only the outer levels show
  expect_gt(sum(tree$nodes$splitVar == "a", na.rm = TRUE), 0)

  made <- ict(tree)
  expect_true(isMonotone(made))
  expect_true(isMonotone(relabel(tree)))

  # The cross-validation grows the trees of the parts on the same criterion
  sequence <- pruneSequence(tree)
  at <- sequence$steps$alpha[unique(round(seq(1, nrow(sequence$steps), length.out = 6)))]
  set.seed(3)
  fold <- sample(rep_len(1:4, length(data$y)))
  cv <- cvErrors(data$X, data$y, fold, data$monotone, 6, at, NULL, TRUE, NULL, 0, levels, "pinball")
  total <- numeric(length(at))
  for (v in 1:4) {
    out <- fold == v
    part <- pruneSequence(regressionTree(data$X[!out, ], data$y[!out], data$monotone, 6, quantiles = levels, criterion = "pinball"))
    for (s in seq_along(at)) {
      q <- predict(ict(pruneTree(part, at[s])), data$X[out, ], type = "quantile")
      total[s] <- total[s] + mean(vapply(1:3, function(j) {
        sum(ifelse(data$y[out] >= q[, j], levels[j] * (data$y[out] - q[, j]), (1 - levels[j]) * (q[, j] - data$y[out])))
      }, numeric(1)))
    }
  }
  expect_equal(cv$total * cv$scale, total, tolerance = 1e-10)
  set.seed(8)
  selected <- selectTree(sequence, data$X, data$y)
  expect_true(isMonotone(selected))
  expect_identical(selected$control$criterion, "pinball")

  # A factor that is not monotone is searched along its sorted levels
  data$X$f <- factor(sample(c("p", "q", "r", "s"), 400, replace = TRUE))
  withFactor <- regressionTree(data$X, data$y + (data$X$f %in% c("p", "s")), c(data$monotone, FALSE), 6, quantiles = 0.5, criterion = "pinball")
  expect_true("f" %in% withFactor$nodes$splitVar)

  # minImprovement is a share of the loss of the root
  fewer <- regressionTree(data$X[1:3], data$y, data$monotone, 6, quantiles = levels, criterion = "pinball", minImprovement = 0.02)
  expect_lt(nrow(fewer$nodes), nrow(tree$nodes))
  gain <- vapply(which(!fewer$nodes$leaf), function(k) {
    fewer$nodes$loss[k] - sum(fewer$nodes$loss[match(c(fewer$nodes$left[k], fewer$nodes$right[k]), fewer$nodes$node)])
  }, numeric(1))
  expect_true(all(gain >= 0.02 * fewer$nodes$loss[1] - 1e-9))

  expect_error(regressionTree(data$X, data$y, c(data$monotone, FALSE), 6, criterion = "pinball"), "needs quantile levels")
  expect_error(regressionTree(data$X, data$y, c(data$monotone, FALSE), 6, quantiles = 0.5, criterion = "absolute"), "must be")
})

test_that("isotonicTree() grows on the pinball loss when asked", {
  data <- pinballData(300, 21)
  levels <- c(0.1, 0.5, 0.9)
  set.seed(9)
  tree <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 6, quantiles = quantileOptions(levels, criterion = "pinball"))
  set.seed(9)
  expect_identical(tree, selectTree(pruneSequence(regressionTree(data$X, data$y, data$monotone, 6, quantiles = levels, criterion = "pinball")),
                                    data$X, data$y))
  expect_identical(tree$control$criterion, "pinball")
  set.seed(9)
  byFormula <- isotonicTree(y ~ a + b + c, data = cbind(data$X, y = data$y), monotone = data$monotone, minLeafSize = 6,
                            quantiles = quantileOptions(levels, criterion = "pinball"))
  expect_identical(byFormula$nodes, tree$nodes)
  set.seed(9)
  calibrated <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 6, quantiles = quantileOptions(levels, criterion = "pinball", calibrate = TRUE))
  expect_identical(calibrated, tree)
  set.seed(9)
  squared <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 6, quantiles = levels)
  set.seed(9)
  expect_identical(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 6, quantiles = quantileOptions(levels, criterion = "squaredError")),
                   squared)
  expect_null(squared$control$criterion)

  expect_error(isotonicTree(data$X, factor(data$y > 0.5), monotone = data$monotone, quantiles = quantileOptions(0.5, criterion = "pinball")),
               "needs a numeric response")
  expect_error(isotonicTree(data$X, data$y, monotone = data$monotone, quantiles = quantileOptions(0.5, criterion = "absolute")), "should be one of")

  # Many distinct responses are searched as well
  set.seed(31)
  wide <- data.frame(a = runif(3000), b = runif(3000))
  response <- wide$b + (0.1 + wide$a) * rnorm(3000)
  many <- regressionTree(wide, response, c(TRUE, TRUE), 10, quantiles = levels, criterion = "pinball", maxDepth = 6)
  expect_equal(many$nodes$loss[1], ownLoss(response, levels), tolerance = 1e-10)
  first <- match(c(many$nodes$left[1], many$nodes$right[1]), many$nodes$node)
  expect_equal(sum(many$nodes$loss[first]), bestSplitLoss(wide, response, levels, 10), tolerance = 1e-9)
})
