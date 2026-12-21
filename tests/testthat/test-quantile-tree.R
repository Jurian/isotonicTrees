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
  checks <- newChecks()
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
      checks$case("level ", level, ", node ", tree$nodes$node[k])
      below <- leafOf
      inNode <- rep(FALSE, length(below))
      while (any(!is.na(below))) {
        inNode <- inNode | (!is.na(below) & below == tree$nodes$node[k])
        below <- parentOf[match(below, tree$nodes$node)]
      }
      checks$same(sum(inNode), tree$nodes$n[k])
      checks$same(tree$nodes$value[k], lowerQuantile(data$y[inNode], level))
      checks$equal(tree$nodes$loss[k], pinball(data$y[inNode], tree$nodes$value[k], level), tolerance = 1e-12)
    }
  }
  expectChecks(checks)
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
  expect_error(regressionTree(data$X, data$y, data$monotone, 5, quantiles = c(0.1, 0.9, 0.1)), "every level once")
  expect_error(regressionTree(data$X, data$y, data$monotone, 5, quantiles = "0.5"), "quantiles must be NULL or quantile levels")
  expect_error(isotonicTree(data$X, classes, quantiles = 0.5), "needs a numeric response")
  solver <- function(values, weights, pairs) isotonicRegression(values, weights, pairs)
  expect_error(isotonicTree(data$X, data$y, quantiles = 0.5, ict = ictOptions(solver = solver)), "built-in solver")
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

# --- several levels in one tree ----------------------------------------------

test_that("a tree for several levels holds the quantiles of the trees for one level", {
  data <- quantileData(500, 71)
  levels <- c(0.9, 0.1, 0.5)
  tree <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = levels)
  expect_identical(tree$quantiles, c(0.1, 0.5, 0.9))
  single <- lapply(tree$quantiles, function(level) regressionTree(data$X, data$y, data$monotone, 5, quantiles = level))
  expect_identical(tree$nodes$q10, single[[1]]$nodes$value)
  expect_identical(tree$nodes$q50, single[[2]]$nodes$value)
  expect_identical(tree$nodes$q90, single[[3]]$nodes$value)
  expect_identical(tree$nodes$value, tree$nodes$q50)
  expect_equal(tree$nodes$loss, (single[[1]]$nodes$loss + single[[2]]$nodes$loss + single[[3]]$nodes$loss) / 3,
               tolerance = 1e-12)
  expect_identical(tree$training, single[[1]]$training)
  expect_true(all(tree$nodes$q10 <= tree$nodes$q50 & tree$nodes$q50 <= tree$nodes$q90))

  # A single level keeps its column next to the value
  expect_identical(single[[1]]$nodes$q10, single[[1]]$nodes$value)

  # Without the level one half the value is the level closest to it, the
  # lower one of two that are equally close
  expect_identical(regressionTree(data$X, data$y, data$monotone, 5, quantiles = c(0.1, 0.9))$nodes$value, tree$nodes$q10)
  expect_identical(regressionTree(data$X, data$y, data$monotone, 5, quantiles = c(0.1, 0.7, 0.9))$nodes$value,
                   regressionTree(data$X, data$y, data$monotone, 5, quantiles = 0.7)$nodes$value)

  # A pair violates the order when it does so at one of the levels
  violating <- monotoneViolations(tree)[c("lower", "upper")]
  perLevel <- unique(do.call(rbind, lapply(single, function(one) monotoneViolations(one)[c("lower", "upper")])))
  perLevel <- perLevel[order(perLevel$lower, perLevel$upper), ]
  rownames(perLevel) <- NULL
  expect_identical(violating, perLevel)
  expect_gt(nrow(violating), max(vapply(single, function(one) nrow(monotoneViolations(one)), integer(1))))
  expect_false(isMonotone(tree))
})

test_that("relabel() and ict() make every level of a tree for several levels monotone", {
  for (seed in 1:3) {
    data <- quantileData(400, 80 + seed)
    levels <- c(0.1, 0.5, 0.9)
    tree <- regressionTree(data$X, data$y, data$monotone, 4, quantiles = levels)
    single <- lapply(levels, function(level) regressionTree(data$X, data$y, data$monotone, 4, quantiles = level))
    relabelled <- relabel(tree)
    expect_true(isMonotone(relabelled))
    columns <- c("q10", "q50", "q90")
    for (j in 1:3) {
      expect_identical(relabelled$nodes[[columns[j]]], relabel(single[[j]])$nodes$value)
      expect_identical(relabelled$nodes[[paste0("grown_", columns[j])]], tree$nodes[[columns[j]]])
    }
    expect_identical(relabelled$nodes$value, relabelled$nodes$q50)
    leaves <- relabelled$nodes[relabelled$nodes$leaf, ]
    expect_true(all(leaves$q10 <= leaves$q50 & leaves$q50 <= leaves$q90))

    made <- ict(tree)
    expect_true(isMonotone(made))
    expect_identical(predict(made, data$X, type = "quantile"), predict(relabelled, data$X, type = "quantile"))
    expect_identical(predict(made, data$X), predict(made, data$X, type = "quantile")[, "q50"])
    expect_identical(colnames(predict(made, data$X, type = "quantile")), columns)
    # Two sibling leaves are merged when they agree at every level, so the
    # tree keeps at least the leaves of the tree for any single level
    expect_lt(sum(made$nodes$leaf), sum(tree$nodes$leaf))
    expect_gte(sum(made$nodes$leaf), max(vapply(single, function(one) sum(ict(one)$nodes$leaf), integer(1))))
    kept <- made$nodes[made$nodes$leaf, ]
    siblings <- split(kept[columns], kept$parent)
    expect_false(any(vapply(siblings, function(v) nrow(v) == 2 && all(v[1, ] == v[2, ]), logical(1))))
    expect_identical(ict(made)$nodes[columns], made$nodes[columns])
    expect_output(print(made), "quantiles at levels 0.1, 0.5, 0.9")
    expect_output(print(made), "q90")
  }
})

test_that("pruning and cross-validation of a tree for several levels use the mean pinball loss", {
  data <- quantileData(400, 91)
  levels <- c(0.1, 0.5, 0.9)
  meanPinball <- function(y, quantiles) mean(vapply(seq_along(levels), function(j) pinball(y, quantiles[, j], levels[j]), numeric(1)))
  grown <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = levels)
  sequence <- pruneSequence(grown)
  steps <- sequence$steps
  for (s in unique(round(seq(1, nrow(steps), length.out = 8)))) {
    pruned <- pruneTree(sequence, steps$alpha[s])
    expect_equal(steps$error[s], meanPinball(data$y, predict(pruned, data$X, type = "quantile")) / length(data$y),
                 tolerance = 1e-10)
  }

  at <- steps$alpha[unique(round(seq(1, nrow(steps), length.out = 12)))]
  set.seed(7)
  fold <- sample(rep_len(1:5, length(data$y)))
  cv <- cvErrors(data$X, data$y, fold, data$monotone, 5, at, NULL, TRUE, NULL, 0, levels)
  total <- numeric(length(at))
  for (v in 1:5) {
    out <- fold == v
    partSequence <- pruneSequence(regressionTree(data$X[!out, ], data$y[!out], data$monotone, 5, quantiles = levels))
    for (s in seq_along(at)) {
      total[s] <- total[s] + meanPinball(data$y[out], predict(ict(pruneTree(partSequence, at[s])), data$X[out, ], type = "quantile"))
    }
  }
  expect_equal(cv$total * cv$scale, total, tolerance = 1e-10)

  described <- sequenceTable(grown, sequence$pruneAlpha, steps$alpha, NULL, TRUE)
  for (s in unique(round(seq(1, nrow(steps), length.out = 8)))) {
    made <- ict(pruneTree(sequence, steps$alpha[s]))
    expect_identical(described$leaves[s], sum(made$nodes$leaf))
    expect_equal(described$error[s], meanPinball(data$y, predict(made, data$X, type = "quantile")) / length(data$y),
                 tolerance = 1e-10)
  }

  set.seed(5)
  tree <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = levels)
  set.seed(5)
  expect_identical(tree, selectTree(sequence, data$X, data$y))
  expect_true(isMonotone(tree))
  interval <- predict(tree, data$X, type = "quantile")
  expect_true(all(interval[, 1] <= interval[, 2] & interval[, 2] <= interval[, 3]))
  expect_error(predict(regressionTree(data$X, data$y, data$monotone, 5), data$X, type = "quantile"),
               "needs a tree for quantiles")
})

# --- how the quantiles do on the left-out rows ---------------------------------

test_that("the selected tree reports the share of left-out responses at or below its quantiles", {
  data <- quantileData(400, 101)
  levels <- c(0.1, 0.5, 0.9)
  set.seed(4)
  tree <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "none"))
  prune <- tree$control$prune
  expect_identical(names(prune$coverage), c("level", "below", "atOrBelow"))
  expect_identical(prune$coverage$level, levels)

  # The same shares from trees grown in R on the parts
  grown <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = levels)
  left <- matrix(NA_real_, length(data$y), 3)
  at <- with(prune$table, sqrt(alpha * c(alpha[-1], Inf)))[prune$table$selected]
  if (which(prune$table$selected) == nrow(prune$table)) at <- Inf
  for (v in seq_len(prune$folds)) {
    out <- prune$fold == v
    part <- pruneSequence(regressionTree(data$X[!out, ], data$y[!out], data$monotone, 5, quantiles = levels))
    left[out, ] <- predict(ict(pruneTree(part, at)), data$X[out, ], type = "quantile")
  }
  expect_equal(prune$coverage$below, unname(colMeans(data$y < left)))
  expect_equal(prune$coverage$atOrBelow, unname(colMeans(data$y <= left)))
  expect_true(all(prune$coverage$below <= prune$coverage$atOrBelow))
  expect_true(all(diff(prune$coverage$atOrBelow) >= 0))
  inside <- mean(data$y >= left[, 1] & data$y <= left[, 3])
  expect_equal(prune$coverage$atOrBelow[3] - prune$coverage$below[1], inside)
  expect_output(print(tree), "Left-out responses at or below q10, q50, q90: ")
  expect_output(print(tree), paste0("Left-out responses from q10 to q90: ", format(round(inside, 2), nsmall = 2), ", where the levels say 0.8"),
                fixed = TRUE)

  set.seed(4)
  median <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(0.5, calibrate = "none"))
  expect_identical(nrow(median$control$prune$coverage), 1L)
  expect_output(print(median), "Left-out responses at or below q50: ")
  expect_false(any(grepl("Left-out responses from", capture.output(print(median)))))
  set.seed(4)
  expect_null(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5)$control$prune$coverage)
})

test_that("a hint names the levels that a smallest leaf answers with an extreme response", {
  expect_match(extremeQuantileHint(c(0.1, 0.5, 0.9), 7),
               "smallest response as its quantile at level 0.1 and its largest response as its quantile at level 0.9")
  expect_match(extremeQuantileHint(c(0.1, 0.5, 0.9), 7), "at least 20 ")
  # Ten responses have their smallest at level 0.1 and their ninth at level 0.9
  expect_match(extremeQuantileHint(c(0.1, 0.9), 10), "smallest response as its quantile at level 0.1\\.")
  expect_match(extremeQuantileHint(c(0.05, 0.25), 4), "level 0.05, 0.25")
  expect_match(extremeQuantileHint(0.99, 50), "at least 200 ")
  expect_length(extremeQuantileHint(c(0.1, 0.9), 11), 0)
  expect_length(extremeQuantileHint(0.5, 1), 0)
  expect_length(extremeQuantileHint(c(0.25, 0.5, 0.75), 7), 0)
  for (size in 1:30) for (level in c(0.05, 0.1, 0.2, 0.8, 0.9, 0.95)) {
    y <- seq_len(size)
    extreme <- as.numeric(quantile(y, level, type = 1)) == (if (level < 0.5) 1 else size)
    expect_identical(length(extremeQuantileHint(level, size)) == 1, extreme)
  }

  data <- quantileData(200, 5)
  withr::local_options(isotonicTrees.hints = TRUE)
  expect_message(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 7, quantiles = c(0.1, 0.9), prune = "none"),
                 "smallest response as its quantile at level 0.1", class = "isotonicTreesHint")
  expect_no_message(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 20, quantiles = c(0.1, 0.9), prune = "none"))
  expect_no_message(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 7, quantiles = 0.5, prune = "none"))

  # A tree whose quantiles are calibrated needs no hint
  expect_no_message(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 7, quantiles = c(0.1, 0.9)))
  expect_message(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 7,
                              quantiles = quantileOptions(c(0.1, 0.9), calibrate = "none")),
                 "largest response as its quantile at level 0.9", class = "isotonicTreesHint")
})

# --- calibration ---------------------------------------------------------------

test_that("calibrate moves every level by the quantile of the left-out differences", {
  data <- quantileData(500, 111)
  levels <- c(0.1, 0.5, 0.9)
  columns <- c("q10", "q50", "q90")
  set.seed(6)
  plain <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "none"))
  set.seed(6)
  tree <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "shift"))

  # A tree for quantiles that is selected by cross-validation is calibrated
  # by the spread without a statement, and other trees are left as they are
  set.seed(6)
  spread <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "spread"))
  set.seed(6)
  expect_identical(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = levels), spread)
  set.seed(6)
  expect_identical(selectTree(pruneSequence(regressionTree(data$X, data$y, data$monotone, 5, quantiles = levels)), data$X, data$y), spread)
  set.seed(6)
  expect_identical(selectTree(pruneSequence(regressionTree(data$X, data$y, data$monotone, 5, quantiles = levels)), data$X, data$y,
                              calibrate = "shift"), tree)
  set.seed(6)
  expect_identical(selectTree(pruneSequence(regressionTree(data$X, data$y, data$monotone, 5, quantiles = levels)), data$X, data$y,
                              calibrate = "none"), plain)
  expect_null(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = levels, prune = "none")$nodes$fit_q10)
  set.seed(6)
  expect_null(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5)$control$prune$calibrated)
  prune <- tree$control$prune
  expect_true(prune$calibrated)
  expect_null(plain$control$prune$calibrated)
  expect_null(plain$nodes$fit_q10)

  # The tree from before lives on in the fit columns
  expect_identical(unname(as.list(tree$nodes[paste0("fit_", columns)])), unname(as.list(plain$nodes[columns])))
  expect_identical(tree$nodes$loss, plain$nodes$loss)
  expect_identical(prune$table, plain$control$prune$table)
  expect_identical(prune$coverage[c("level", "below", "atOrBelow")], plain$control$prune$coverage)

  # The left-out quantiles from trees grown in R on the parts
  s <- which(prune$table$selected)
  at <- if (s == nrow(prune$table)) Inf else sqrt(prune$table$alpha[s] * prune$table$alpha[s + 1])
  left <- matrix(NA_real_, length(data$y), 3)
  for (v in seq_len(prune$folds)) {
    out <- prune$fold == v
    part <- pruneSequence(regressionTree(data$X[!out, ], data$y[!out], data$monotone, 5, quantiles = levels))
    left[out, ] <- predict(ict(pruneTree(part, at)), data$X[out, ], type = "quantile")
  }
  kept <- cvErrors(data$X, data$y, prune$fold, data$monotone, 5, at, NULL, TRUE, NULL, 0, levels, "squaredError", TRUE)
  expect_length(kept$trees, prune$folds)
  expect_identical(cvLeftOutQuantiles(data$X, prune$fold, at, kept$trees), left)
  expect_null(cvErrors(data$X, data$y, prune$fold, data$monotone, 5, at, NULL, TRUE, NULL, 0, levels)$trees)
  expect_error(cvLeftOutQuantiles(data$X, prune$fold, at, kept$trees[1:3]), "parts that the trees were kept for")
  expect_error(cvLeftOutQuantiles(data$X, prune$fold[-1], at, kept$trees), "one element per row")
  n <- length(data$y)
  residuals <- data$y - left
  shift <- c(sort(residuals[, 1])[floor(0.1 * (n + 1))], sort(residuals[, 2])[ceiling(0.5 * n)], sort(residuals[, 3])[ceiling(0.9 * (n + 1))])
  expect_equal(prune$coverage$shift, shift)
  expect_lte(shift[1], 0)
  expect_gt(shift[3], 0)
  for (j in 1:3) {
    expect_equal(tree$nodes[[columns[j]]], plain$nodes[[columns[j]]] + shift[j])
  }
  expect_identical(tree$nodes$value, tree$nodes$q50)

  # The moved quantiles hold on the left-out rows, and the tree stays monotone
  expect_gte(mean(data$y <= left[, 3] + shift[3]), 0.9)
  expect_lte(mean(data$y < left[, 1] + shift[1]), 0.1)
  expect_true(isMonotone(tree))
  q <- predict(tree, data$X, type = "quantile")
  expect_true(all(q[, 1] <= q[, 2] & q[, 2] <= q[, 3]))
  expect_equal(q, predict(plain, data$X, type = "quantile") + rep(shift, each = n))
  expect_identical(predict(tree, data$X), q[, "q50"])
  expect_identical(predict(tree, data$X, type = "node"), predict(plain, data$X, type = "node"))

  # How the moved quantiles hold per third of the rows, from low to high predictions
  thirds <- prune$coverageByThird
  expect_identical(names(thirds), c("third", "rows", columns, "inside"))
  expect_identical(thirds$third, c("low", "middle", "high"))
  expect_identical(sum(thirds$rows), n)
  expect_null(plain$control$prune$coverageByThird)
  leaves <- tree$nodes[tree$nodes$leaf, ]
  leaves <- leaves[order(leaves$value), ]
  third <- (pmin(floor((cumsum(leaves$n) - leaves$n / 2) / n * 3), 2) + 1)[match(predict(tree, data$X, type = "node"), leaves$node)]
  moved <- left + rep(shift, each = n)
  for (g in 1:3) {
    expect_identical(thirds$rows[g], sum(third == g))
    expect_equal(thirds$q90[g], mean(data$y[third == g] <= moved[third == g, 3]))
    expect_equal(thirds$inside[g], mean(data$y[third == g] >= moved[third == g, 1] & data$y[third == g] <= moved[third == g, 3]))
  }

  shown <- capture.output(print(tree))
  expect_true(any(grepl("After calibration from q10 to q90, low to high third of the predictions: ", shown, fixed = TRUE)))
  expect_true(any(grepl("Calibrated: q10, q50, q90 moved by ", shown, fixed = TRUE)))
  expect_true(any(grepl("at or below q10, q50, q90 before calibration: ", shown, fixed = TRUE)))
  expect_identical(grep("Relabelled leaves", shown, value = TRUE), grep("Relabelled leaves", capture.output(print(plain)), value = TRUE))

  # A single level works as well
  set.seed(2)
  high <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(0.9, calibrate = "shift"))
  expect_identical(high$nodes$q90, high$nodes$fit_q90 + high$control$prune$coverage$shift)
  expect_identical(high$nodes$value, high$nodes$q90)
  expect_identical(names(high$control$prune$coverageByThird), c("third", "rows", "q90"))
  expect_true(any(grepl("After calibration at or below q90, low to high third of the predictions: ", capture.output(print(high)), fixed = TRUE)))
})

test_that("calibrate = \"spread\" moves every level by a factor of the standard deviation of the leaf", {
  data <- quantileData(400, 141)
  levels <- c(0.1, 0.5, 0.9)
  columns <- c("q10", "q50", "q90")
  n <- length(data$y)
  set.seed(6)
  plain <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "none"))
  set.seed(6)
  tree <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "spread"))
  prune <- tree$control$prune
  expect_true(prune$calibrated)
  expect_identical(prune$calibration, "spread")
  expect_identical(names(prune$coverage), c("level", "below", "atOrBelow", "factor"))
  expect_identical(unname(as.list(tree$nodes[paste0("fit_", columns)])), unname(as.list(plain$nodes[columns])))
  expect_identical(predict(tree, data$X, type = "node"), predict(plain, data$X, type = "node"))
  set.seed(6)
  expect_identical(isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = levels), tree)
  set.seed(6)
  shifted <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(levels, calibrate = "shift"))
  expect_identical(shifted$control$prune$calibration, "shift")

  # The left-out quantiles and standard deviations from trees grown in R on the parts
  s <- which(prune$table$selected)
  at <- if (s == nrow(prune$table)) Inf else sqrt(prune$table$alpha[s] * prune$table$alpha[s + 1])
  left <- matrix(NA_real_, n, 3)
  leftSpread <- numeric(n)
  for (v in seq_len(prune$folds)) {
    out <- prune$fold == v
    part <- ict(pruneTree(pruneSequence(regressionTree(data$X[!out, ], data$y[!out], data$monotone, 5, quantiles = levels)), at))
    left[out, ] <- predict(part, data$X[out, ], type = "quantile")
    spreads <- tapply(data$y[!out], predict(part, data$X[!out, ], type = "node"), stats::sd)
    leftSpread[out] <- spreads[as.character(predict(part, data$X[out, ], type = "node"))]
  }
  kept <- cvErrors(data$X, data$y, prune$fold, data$monotone, 5, at, NULL, TRUE, NULL, 0, levels, "squaredError", TRUE)
  expect_equal(cvLeftOutSpread(data$X, prune$fold, at, kept$trees), leftSpread)

  # One factor per level, from the left-out differences in units of the spread
  leaves <- tree$nodes[tree$nodes$leaf, ]
  spread <- unname(tapply(data$y, predict(tree, data$X, type = "node"), stats::sd)[as.character(leaves$node)])
  expect_true(all(spread > 0))
  scaled <- (data$y - left) / leftSpread
  factor <- c(sort(scaled[, 1])[floor(0.1 * (n + 1))], sort(scaled[, 2])[ceiling(0.5 * n)], sort(scaled[, 3])[ceiling(0.9 * (n + 1))])
  expect_equal(prune$coverage$factor, factor)
  expect_lt(factor[1], 0)
  expect_gt(factor[3], 0)

  # The leaves are moved, kept from crossing and made monotone again
  moved <- as.matrix(plain$nodes[plain$nodes$leaf, columns]) + outer(spread, factor)
  moved[, 1] <- pmin(moved[, 1], moved[, 2])
  moved[, 3] <- pmax(moved[, 3], moved[, 2])
  pairs <- leafOrder(tree)
  pairs <- cbind(match(pairs$lower, leaves$node), match(pairs$upper, leaves$node))
  for (j in 1:3) {
    moved[, j] <- isotonicRegression(moved[, j], as.numeric(leaves$n), pairs)
  }
  expect_equal(unname(as.matrix(leaves[columns])), unname(moved))
  expect_true(isMonotone(tree))
  expect_true(all(leaves$q10 <= leaves$q50 & leaves$q50 <= leaves$q90))
  expect_identical(tree$nodes$value, tree$nodes$q50)
  expect_identical(predict(tree, data$X), predict(tree, data$X, type = "quantile")[, "q50"])

  # The moved quantiles hold on the left-out rows, also per third
  expect_gte(mean(data$y <= left[, 3] + factor[3] * leftSpread), 0.9)
  expect_lte(mean(data$y < left[, 1] + factor[1] * leftSpread), 0.1)
  expect_identical(names(prune$coverageByThird), c("third", "rows", columns, "inside"))
  expect_identical(sum(prune$coverageByThird$rows), n)
  shown <- capture.output(print(tree))
  expect_true(any(grepl("times the standard deviation of the leaf", shown, fixed = TRUE)))
  expect_true(any(grepl("After calibration from q10 to q90, low to high third of the predictions: ", shown, fixed = TRUE)))

  # A single level and levels without the median work as well
  set.seed(2)
  high <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(0.9, calibrate = "spread"))
  expect_true(isMonotone(high))
  expect_gt(high$control$prune$coverage$factor, 0)
  set.seed(2)
  outer <- isotonicTree(data$X, data$y, monotone = data$monotone, minLeafSize = 5, quantiles = quantileOptions(c(0.1, 0.9), calibrate = "spread"))
  expect_true(isMonotone(outer))
  expect_true(all(outer$nodes$q10 <= outer$nodes$q90))
})

test_that("a spread of zero is set to the smallest one above zero, and to one when there is none", {
  nodes <- data.frame(node = 1:3, parent = c(NA, 1, 1), leaf = c(FALSE, TRUE, TRUE), n = c(6, 3, 3))
  y <- c(1, 1, 1, 2, 4, 6)
  expect_equal(nodeSpread(nodes, y, rep(2:3, each = 3)), c(stats::sd(y), 0, 2))
  expect_equal(nodeSpread(nodes, rep(5, 6), rep(2:3, each = 3)), c(0, 0, 0))
})
test_that("levels that cross after calibration are set to the one closer to the main level", {
  data <- quantileData(300, 121)
  grown <- regressionTree(data$X, data$y, data$monotone, 5, quantiles = c(0.4, 0.5, 0.6))
  tree <- ict(grown)
  n <- length(data$y)
  # Differences that move the lowest level far up and the highest far down
  residuals <- cbind(rep(5, n), rep(0, n), rep(-5, n))
  moved <- calibrateQuantiles(tree, residuals)
  expect_identical(moved$control$prune$coverage$shift, c(5, 0, -5))
  expect_identical(moved$nodes$q50, tree$nodes$q50)
  expect_identical(moved$nodes$q40, tree$nodes$q50)
  expect_identical(moved$nodes$q60, tree$nodes$q50)
  expect_identical(moved$nodes$fit_q40, tree$nodes$q40)
  expect_true(isMonotone(moved))
})

test_that("calibrate is not used where there is nothing to calibrate", {
  data <- quantileData(200, 131)
  set.seed(8)
  expect_null(isotonicTree(data$X, data$y, monotone = data$monotone)$control$prune$calibrated)
  grown <- isotonicTree(data$X, data$y, monotone = data$monotone, quantiles = quantileOptions(0.5, calibrate = "shift"), prune = "none")
  expect_identical(grown, isotonicTree(data$X, data$y, monotone = data$monotone, quantiles = quantileOptions(0.5, calibrate = "none"), prune = "none"))
  expect_null(grown$nodes$fit_q50)
  sequence <- pruneSequence(regressionTree(data$X, data$y, data$monotone, 5))
  set.seed(8)
  selected <- selectTree(sequence, data$X, data$y, calibrate = "shift")
  set.seed(8)
  expect_identical(selectTree(sequence, data$X, data$y, calibrate = "none"), selected)

  expect_error(selectTree(sequence, data$X, data$y, calibrate = "yes"), "\"spread\", \"shift\" or \"none\"")
})
test_that("the plot of a tree for quantiles draws for one level, several levels and a calibrated tree", {
  set.seed(31)
  n <- 300
  X <- data.frame(a = runif(n), b = runif(n))
  y <- X$a + X$b + rnorm(n, sd = 0.3)

  one <- regressionTree(X, y, c(TRUE, TRUE), 20, quantiles = 0.5)
  several <- regressionTree(X, y, c(TRUE, TRUE), 20, quantiles = c(0.1, 0.5, 0.9))
  outer <- regressionTree(X, y, c(TRUE, TRUE), 20, quantiles = c(0.1, 0.9))
  calibrated <- isotonicTree(X, y, minLeafSize = 20, quantiles = quantileOptions(c(0.1, 0.5, 0.9), calibrate = "shift"))
  stump <- regressionTree(X, y, c(TRUE, TRUE), 20, maxDepth = 0, quantiles = c(0.1, 0.5, 0.9))

  for (tree in list(one, several, outer, calibrated, stump, ict(several))) {
    expect_identical(conditionsOf(drawQuietly(plot(tree))), character(0))
    expect_identical(drawQuietly(plot(tree)), tree)
  }
})
test_that("the quantiles of a tree for the logarithm of the response are the logarithms of the quantiles", {
  # Every combination of the two features becomes a leaf on both scales, so
  # the two trees have the same leaves, and the noise makes ICT pool some
  set.seed(41)
  X <- expand.grid(a = 1:4, b = 1:3)[rep(1:12, each = 15), ]
  y <- exp(0.1 * X$a + 0.1 * X$b + rnorm(nrow(X), sd = 0.6))
  levels <- c(0.1, 0.5, 0.9)

  plain <- isotonicTree(X, y, minLeafSize = 15, quantiles = levels, prune = "none")
  logged <- isotonicTree(X, log(y), minLeafSize = 15, quantiles = levels, prune = "none")
  expect_identical(sum(plain$nodes$leaf), 12L)
  expect_identical(sum(logged$nodes$leaf), 12L)
  expect_gt(sum(plain$nodes$leaf & plain$nodes$q50 != plain$nodes$grown_q50), 0)

  expect_equal(exp(predict(logged, X, type = "quantile")), predict(plain, X, type = "quantile"))
})
test_that("the partition of a tree for quantiles draws with the range of the levels", {
  set.seed(51)
  X <- data.frame(a = runif(200), b = runif(200))
  y <- X$a + X$b + rnorm(200, sd = 0.3)
  for (levels in list(0.5, c(0.1, 0.5, 0.9))) {
    tree <- regressionTree(X, y, c(TRUE, TRUE), 20, quantiles = levels)
    expect_identical(conditionsOf(drawQuietly(plot(tree, type = "partition", X = X, y = y))), character(0))
  }
})

test_that("the spread of a node is not affected by an extreme response in another node", {
  set.seed(3)
  y <- c(rnorm(20), 1e10, 1e10 + 1)
  nodes <- data.frame(node = 1:3, parent = c(NA, 1L, 1L), leaf = c(FALSE, TRUE, TRUE))
  expect_equal(nodeSpread(nodes, y, rep(2:3, c(20, 2))), c(stats::sd(y), stats::sd(y[1:20]), stats::sd(y[21:22])))
})
