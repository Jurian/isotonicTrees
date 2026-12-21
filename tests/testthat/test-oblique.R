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
  many <- obliqueOptions(rowsPerFeature = 1000)
  # The tree apart from the options that it keeps for the cross-validation
  plain <- function(tree, rowsPerFeature) {
    expect_identical(tree$control$oblique$rowsPerFeature, rowsPerFeature)
    tree$control$oblique <- NULL
    tree
  }
  for (seed in 1:3) {
    case <- obliqueData(seed)
    for (y in list(case$class, case$two)) {
      expect_identical(plain(obliqueTree(case$X, y, case$monotone, 5, many), 1000), classificationTree(case$X, y, case$monotone, 5))
    }
    expect_identical(plain(obliqueTree(case$X, case$score, case$monotone, 5, many), 1000), regressionTree(case$X, case$score, case$monotone, 5))
    for (criterion in c("squaredError", "pinball")) {
      expect_identical(plain(obliqueTree(case$X, case$score, case$monotone, 5, many, quantiles = c(0.1, 0.5), criterion = criterion), 1000),
                       regressionTree(case$X, case$score, case$monotone, 5, quantiles = c(0.1, 0.5), criterion = criterion))
    }
  }
  # FALSE asks for ordinary splits, and TRUE stands for the default options
  case <- obliqueData(3)
  expect_identical(obliqueTree(case$X, case$two, case$monotone, 5, FALSE), classificationTree(case$X, case$two, case$monotone, 5))
  expect_identical(obliqueTree(case$X, case$two, case$monotone, 5, TRUE), obliqueTree(case$X, case$two, case$monotone, 5, obliqueOptions()))
  expect_identical(obliqueTree(case$X, case$score, case$monotone, 5, TRUE), obliqueTree(case$X, case$score, case$monotone, 5, obliqueOptions(rowsPerFeature = 5)))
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

test_that("the weights are fitted slopes of the rows of the node, and the split is the best one on their sums", {
  skip_on_cran()
  checks <- newChecks()
  found <- 0
  ordinal <- 0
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
        # Least squares gives one direction, and for classes the proportional odds model a second one
        features <- as.matrix(own[c("a", "b", "k")])
        fits <- list(nonNegativeFit(features, values))
        if (is.factor(y)) fits[[2]] <- ordinalFit(features, values, 1e-4)
        directions <- lapply(fits, function(slopes) stats::setNames(slopes / max(slopes), colnames(features))[slopes > 0])
        directions <- directions[lengths(directions) >= 2]
        chosen <- which(vapply(directions, function(direction) isTRUE(all.equal(unname(weights), unname(direction))), logical(1)))
        checks$true(length(chosen) >= 1)
        if (identical(chosen, 2L)) ordinal <- ordinal + 1

        # The node has five rows for every feature that varies in it, and no other cut of a sum is better
        varies <- vapply(own[c("a", "b", "k")], function(x) min(x) < max(x), logical(1))
        checks$true(length(values) >= 5 * sum(varies))
        sums <- drop(as.matrix(own[names(weights)]) %*% weights)
        left <- sums < tree$nodes$splitValue[k]
        lowest <- vapply(directions, function(direction) {
          sums <- drop(as.matrix(own[names(direction)]) %*% direction)
          cuts <- sort(unique(sums))[-1]
          min(vapply(cuts, function(cut) {
            if (min(sum(sums < cut), sum(sums >= cut)) < 5) Inf else costOf(values[sums < cut]) + costOf(values[sums >= cut])
          }, numeric(1)))
        }, numeric(1))
        checks$equal(costOf(values[left]) + costOf(values[!left]), min(lowest))
      }
    }
  }
  checks$true(found > 20)
  checks$true(ordinal > 5)
  expectChecks(checks)
})

test_that("predict() sends the training rows to the leaves they were grown in", {
  checks <- newChecks()
  for (seed in 1:10) {
    checks$case("seed ", seed)
    case <- obliqueData(seed)
    for (y in list(case$class, case$two)) {
      tree <- obliqueTree(case$X, y, case$monotone, 3)
      checks$true(length(obliqueNodes(tree)) > 0)
      checkConsistentPredictions(checks, tree, case$X, y)
    }

    tree <- obliqueTree(case$X, case$score, case$monotone, 3)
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

test_that("the plots draw trees with oblique splits of every type", {
  pdf(NULL)
  on.exit(dev.off())
  case <- obliqueData(1)
  X <- case$X[c("a", "b")]
  for (tree in list(
    obliqueTree(X, case$class, c(TRUE, TRUE), 10),
    ict(obliqueTree(X, case$score, c(TRUE, TRUE), 10)),
    ict(obliqueTree(X, case$score, c(TRUE, TRUE), 10, quantiles = c(0.1, 0.5, 0.9)))
  )) {
    expect_gt(length(obliqueNodes(tree)), 0)
    y <- if (tree$type == "classification") case$class else case$score
    expect_identical(plot(tree), tree)
    expect_identical(plotPartition(tree, X, y, corners = TRUE, violations = TRUE), tree)
    # Data that covers a small part of the tree leaves some leaves out of the picture
    few <- X$a < 0.3 & X$b < 40
    expect_no_error(plotPartition(tree, X[few, ], y[few], corners = TRUE, violations = TRUE))
  }
  set.seed(1)
  selected <- isotonicTree(case$X, case$score, oblique = TRUE)
  expect_identical(plot(selected), selected)
  expect_identical(plot(selected, type = "pruning"), selected)
})

test_that("the text of an oblique split fits its box", {
  tree <- obliqueTree(trees[c("Girth", "Height")], trees$Volume, c(TRUE, TRUE), 5)
  at <- obliqueNodes(tree)
  expect_match(splitText(tree)[at], "^Girth \\+ [0-9.e-]+\\*Height < [0-9.]+$")
  case <- obliqueData(1)
  tree <- obliqueTree(case$X, case$score, case$monotone, 5)
  at <- obliqueNodes(tree)
  many <- lengths(tree$nodes$splitWeights[at]) == 3
  expect_true(any(many))
  expect_match(splitText(tree)[at][many], "^sum of 3 features < ")
})

test_that("the areas of the leaves cover the plot, and every point lies in the area of its leaf", {
  checks <- newChecks()
  # Whether points lie in a convex area whose corners go round counterclockwise
  within <- function(area, x, y) {
    inside <- rep(nrow(area) > 0, length(x))
    for (i in seq_len(nrow(area))) {
      from <- area[i, ]
      to <- area[if (i == nrow(area)) 1 else i + 1, ]
      inside <- inside & (to[1] - from[1]) * (y - from[2]) - (to[2] - from[2]) * (x - from[1]) >= 0
    }
    inside
  }
  sizeOf <- function(area) {
    following <- c(seq_len(nrow(area))[-1], 1)
    sum(area[, 1] * area[following, 2] - area[following, 1] * area[, 2]) / 2
  }
  for (seed in 1:5) for (oblique in c(TRUE, FALSE)) {
    checks$case("seed ", seed, ", oblique ", oblique)
    case <- obliqueData(seed)
    X <- case$X[c("a", "b")]
    tree <- obliqueTree(X, case$score, c(TRUE, TRUE), 8, oblique)
    checks$same(length(obliqueNodes(tree)) > 0, oblique)
    limits <- list(c(-0.1, 1.1), c(-5, 105))
    areas <- leafAreas(tree, limits)
    checks$equal(sum(vapply(areas, sizeOf, numeric(1))), 1.2 * 110, 1e-9)

    points <- data.frame(a = runif(2000, -0.1, 1.1), b = runif(2000, -5, 105))
    leaf <- match(predict(tree, points, type = "node"), tree$nodes$node[tree$nodes$leaf])
    inside <- vapply(areas, within, logical(2000), x = points$a, y = points$b)
    checks$same(rowSums(inside), rep(1, 2000))
    checks$same(max.col(inside), leaf)
    # The number of a leaf is written inside its area
    centres <- t(vapply(areas, areaCentre, numeric(2)))
    checks$true(all(vapply(seq_along(areas), function(l) within(areas[[l]], centres[l, 1], centres[l, 2]), logical(1))))
  }
  expectChecks(checks)
  box <- cbind(c(0, 2, 2, 0), c(0, 0, 4, 4))
  expect_equal(areaCentre(box), c(1, 2))
  expect_equal(extremeCorners(list(box, cutArea(box, box[, 1] + box[, 2] - 3)), max), rbind(c(2, 4)))
  expect_equal(extremeCorners(list(box, cutArea(box, 3 - box[, 1] - box[, 2])), min), rbind(c(0, 0)))
})

test_that("wrong arguments are refused", {
  case <- obliqueData(1)
  for (wrong in list(5, NA, "yes", c(TRUE, TRUE), logical(0), list(method = "both"))) {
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
      checks$same(tree$control$oblique$rowsPerFeature, 5)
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
    set.seed(seed); first <- isotonicTree(case$X, case$score, oblique = obliqueOptions(rowsPerFeature = 8))
    set.seed(seed); second <- isotonicTree(y ~ a + b + k + flag + f + o, data = data, oblique = obliqueOptions(rowsPerFeature = 8))
    checks$same(first$nodes, second$nodes)
    checks$same(second$control$oblique$rowsPerFeature, 8)
  }
  expectChecks(checks)
})

test_that("a method alone gives its own weights, and both take the better split", {
  skip_on_cran()
  checks <- newChecks()
  differ <- 0
  impurity <- function(tree) {
    root <- tree$nodes[1, ]
    sides <- tree$nodes[match(c(root$left, root$right), tree$nodes$node), ]
    sum(sides$n * sides$gini) / root$n
  }
  for (seed in 1:6) for (kind in c("two", "class")) {
    case <- obliqueData(seed)
    checks$case("seed ", seed, ", ", kind)
    y <- case[[kind]]
    features <- as.matrix(case$X[c("a", "b", "k")])
    grown <- lapply(c(both = "both", leastSquares = "leastSquares", logistic = "logistic"), function(method) {
      obliqueTree(case$X, y, case$monotone, 5, obliqueOptions(method))
    })
    slopes <- list(leastSquares = nonNegativeFit(features, as.integer(y)), logistic = ordinalFit(features, as.integer(y), 1e-4))
    for (method in names(slopes)) {
      checks$same(grown[[method]]$control$oblique, obliqueOptions(method))
      expected <- stats::setNames(slopes[[method]] / max(slopes[[method]]), colnames(features))
      weights <- grown[[method]]$nodes$splitWeights[[1]]
      if (!is.null(weights)) checks$equal(weights, expected[expected > 0])
    }
    checks$equal(impurity(grown$both), min(impurity(grown$leastSquares), impurity(grown$logistic)))
    differ <- differ + !identical(grown$leastSquares$nodes, grown$logistic$nodes)

    # The trees of the parts are grown with the method of the tree
    for (method in names(slopes)) {
      set.seed(seed)
      tree <- selectTree(pruneSequence(grown[[method]]), case$X, y, prune = pruneOptions(folds = 3))
      set.seed(seed)
      fold <- sample(rep_len(1:3, nrow(case$X)))
      at <- tree$control$prune$table$alpha
      at <- c(sqrt(at[-length(at)] * at[-1]), Inf)
      error <- 0
      for (v in 1:3) {
        part <- pruneSequence(obliqueTree(case$X[fold != v, ], y[fold != v], case$monotone, 5, obliqueOptions(method)))
        error <- error + vapply(at, function(a) {
          sum(abs(as.integer(predict(ict(pruneTree(part, a)), case$X[fold == v, ])) - as.integer(y[fold == v])))
        }, numeric(1))
      }
      checks$equal(tree$control$prune$table$cvError, error / nrow(case$X))
    }
  }
  checks$true(differ >= 6)
  expectChecks(checks)

  # A numeric response has least squares only
  case <- obliqueData(1)
  numeric <- obliqueTree(case$X, case$score, case$monotone, 5)
  expect_identical(numeric$control$oblique$method, "leastSquares")
  expect_identical(obliqueTree(case$X, case$score, case$monotone, 5, obliqueOptions("leastSquares")), numeric)
  expect_error(obliqueTree(case$X, case$score, case$monotone, 5, obliqueOptions("logistic")), "needs a factor")
  expect_error(isotonicTree(case$X, case$score, quantiles = 0.5, oblique = obliqueOptions("logistic")), "needs a factor")
})
test_that("a hint says why oblique splits are not possible", {
  old <- options(isotonicTrees.hints = TRUE)
  on.exit(options(old))
  case <- obliqueData(1, 100)
  y <- case$score
  expect_message(isotonicTree(case$X[c("a", "f")], y, monotone = "a", prune = "none", oblique = TRUE), "has only one, a.",
                 fixed = TRUE, class = "isotonicTreesHint")
  expect_message(isotonicTree(case$X[c("a", "b")], y, monotone = "a", prune = "none", oblique = obliqueOptions(rowsPerFeature = 10)), "only one, a.", fixed = TRUE)
  expect_message(isotonicTree(case$X[c("flag", "o")], y, prune = "none", oblique = TRUE), "the data has none.", fixed = TRUE)
  expect_silent(isotonicTree(case$X[c("a", "k")], y, prune = "none", oblique = TRUE))
  expect_silent(isotonicTree(case$X["a"], y, prune = "none"))
})
