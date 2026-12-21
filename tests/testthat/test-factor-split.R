# The impurity of the paper from class counts
impurityOf <- function(counts) {
  share <- cumsum(counts)[-length(counts)] / sum(counts)
  2 * sum(share * (1 - share))
}

# The lowest cost of any split of a set of rows on a factor, by trying every
# subset of the levels that occur in the rows
bestSubsetCost <- function(f, y, minLeafSize) {
  present <- unique(as.character(f))
  best <- Inf
  if (length(present) < 2) return(best)
  for (code in seq_len(2^(length(present) - 1) - 1)) {
    left <- f %in% present[bitwAnd(code, 2^(seq_along(present) - 1)) > 0]
    if (sum(left) < minLeafSize || sum(!left) < minLeafSize) next
    cost <- mean(left) * impurityOf(table(y[left])) + mean(!left) * impurityOf(table(y[!left]))
    best <- min(best, cost)
  }
  best
}

# The rows of every node of a tree on one unordered factor
rowsOfFactorNodes <- function(tree, f) {
  nodes <- tree$nodes
  rows <- vector("list", nrow(nodes))
  rows[[which(is.na(nodes$parent))]] <- seq_along(f)
  for (k in seq_len(nrow(nodes))) {
    if (nodes$leaf[k]) next
    goLeft <- as.integer(f[rows[[k]]]) %in% nodes$splitCodes[[k]]
    rows[[match(nodes$left[k], nodes$node)]] <- rows[[k]][goLeft]
    rows[[match(nodes$right[k], nodes$node)]] <- rows[[k]][!goLeft]
  }
  rows
}

# Random data on one factor, with two unused levels at the end
randomFactorData <- function(n, nLevels, nClasses) {
  used <- paste0("l", seq_len(nLevels))
  f <- factor(sample(used, n, replace = TRUE), levels = c(used, "unused1", "unused2"))
  effect <- rnorm(nLevels)[as.integer(f)]
  y <- cut(effect + rnorm(n, sd = 0.7), nClasses, labels = paste0("c", seq_len(nClasses)))
  list(X = data.frame(f = f), y = y)
}

test_that("every split on an unordered factor is the best subset of the levels in its node", {
  set.seed(23)
  checks <- newChecks()
  for (repetition in 1:24) {
    checks$case("repetition ", repetition)
    nClasses <- c(2, 3, 4)[repetition %% 3 + 1]
    data <- randomFactorData(n = 120, nLevels = sample(3:8, 1), nClasses = nClasses)
    minLeafSize <- 5
    tree <- classificationTree(data$X, data$y, FALSE, minLeafSize)
    nodes <- tree$nodes
    rows <- rowsOfFactorNodes(tree, data$X$f)
    checks$same(lengths(rows), as.integer(nodes$n))

    for (k in seq_len(nrow(nodes))) {
      if (length(rows[[k]]) < 2 * minLeafSize) next
      best <- bestSubsetCost(data$X$f[rows[[k]]], data$y[rows[[k]]], minLeafSize)
      if (nodes$leaf[k]) {
        checks$true(best >= nodes$gini[k] - 1e-12)
      } else {
        children <- match(c(nodes$left[k], nodes$right[k]), nodes$node)
        chosen <- sum(nodes$n[children] * nodes$gini[children]) / nodes$n[k]
        checks$true(abs(chosen - best) < 1e-12)
        # The left side holds at most half of the levels in the node, and no
        # level that is absent from it
        present <- unique(as.integer(data$X$f[rows[[k]]]))
        checks$true(all(nodes$splitCodes[[k]] %in% present))
        checks$true(2 * length(nodes$splitCodes[[k]]) <= length(present))
      }
    }
    checkConsistentPredictions(checks, tree, data$X, data$y)
  }
  expectChecks(checks)
})

test_that("a level that did not occur in a node goes to the right child", {
  set.seed(24)
  data <- randomFactorData(n = 200, nLevels = 6, nClasses = 3)
  tree <- classificationTree(data$X, data$y, FALSE, 5)
  expect_false(any(unlist(tree$nodes$splitCodes) %in% match(c("unused1", "unused2"), levels(data$X$f))))

  # A row with an unused level goes right at every split
  nodes <- tree$nodes
  k <- which(is.na(nodes$parent))
  while (!nodes$leaf[k]) k <- match(nodes$right[k], nodes$node)
  newRow <- data.frame(f = factor("unused1", levels = levels(data$X$f)))
  expect_identical(predict(tree, newRow, type = "node"), nodes$node[k])
})

test_that("a hint warns about an unordered factor with many levels", {
  showHints()
  many <- data.frame(f = factor(paste0("l", rep(1:30, 2))), z = 1:60)
  four <- factor(rep(c("a", "b", "c", "d"), 15))
  two <- factor(rep(c("a", "b"), 30))
  expect_match(slowFactorHint(many, four, c(FALSE, TRUE)), "'f' \\(30 levels\\)")
  expect_match(slowFactorHint(many, four, c(FALSE, TRUE)), "536,870,911")
  expect_identical(slowFactorHint(many, two, c(FALSE, TRUE)), character(0))
  expect_identical(slowFactorHint(many, four, c(TRUE, TRUE)), character(0))
  expect_identical(slowFactorHint(transform(many, f = factor(paste0("l", rep(1:20, 3)))), four, c(FALSE, TRUE)),
                   character(0))
  # Only the levels that occur in the data count
  expect_identical(slowFactorHint(transform(many, f = factor(rep(c("l1", "l2"), 30), levels = paste0("l", 1:30))),
                                  four, c(FALSE, TRUE)), character(0))
  # An ordered factor is constrained by default, so it is searched along its order
  ordered <- transform(many, f = factor(f, ordered = TRUE))
  expect_identical(slowFactorHint(ordered, four, c(TRUE, TRUE)), character(0))

  set.seed(25)
  data <- randomFactorData(n = 150, nLevels = 21, nClasses = 3)
  messages <- capture_messages(isotonicTree(data$X, data$y, minLeafSize = 40, prune = "none"))
  expect_true(any(grepl("'f' \\(21 levels\\)", messages)))
})

test_that("a factor with 64 or more levels is refused before growing with more than two classes", {
  wide <- data.frame(f = factor(paste0("l", rep(1:70, 3))))
  three <- factor(rep(c("a", "b", "c"), 70))
  two <- factor(rep(c("a", "b"), 105))
  timing <- system.time(expect_error(classificationTree(wide, three, FALSE, 5), "'f' has 70 levels"))
  expect_lt(timing[["elapsed"]], 1)
  expect_error(suppressMessages(isotonicTree(wide, three, prune = "none")), "cannot be done for 64 or more levels")
  # Two classes take the shortcut, and a monotone factor is split along its order
  expect_s3_class(classificationTree(wide, two, FALSE, 5), "isotonicTree")
  expect_s3_class(classificationTree(wide, three, TRUE, 5), "isotonicTree")
  # Only the levels that occur in the data count
  narrow <- data.frame(f = factor(paste0("l", rep(1:10, 21)), levels = paste0("l", 1:70)))
  expect_s3_class(classificationTree(narrow, three, FALSE, 5), "isotonicTree")
})

test_that("rounding does not decide the split when factor levels have equal means", {
  # The levels a and f have the same mean of 9
  y <- c(14, 7, 9, 9, 4, 11, 11, 12, 14, 9, 8)
  X <- data.frame(f = factor(c("d", "a", "f", "c", "c", "d", "c", "a", "d", "f", "a")))
  for (scale in c(1, 0.1, 3, 1 / 7)) {
    for (shift in c(0, 0.1, 1 / 3, 1000)) {
      expect_identical(regressionTree(X, y * scale + shift, FALSE, 4)$nodes$splitLevels[1], "a,c")
    }
  }
})
