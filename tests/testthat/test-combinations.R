# Printing, plotting and predicting for every type of tree with ordinary and
# with oblique splits, in every state a tree can be in.

test_that("every type of tree with every type of split is printed, drawn and used for predictions", {
  skip_on_cran()
  pdf(NULL)
  on.exit(dev.off())
  case <- obliqueData(5, 250)
  kinds <- list(
    two = list(y = case$two), four = list(y = case$class), mean = list(y = case$score),
    median = list(y = case$score, quantiles = 0.5),
    interval = list(y = case$score, quantiles = c(0.1, 0.5, 0.9)),
    pinball = list(y = case$score, quantiles = c(0.1, 0.5, 0.9), criterion = "pinball")
  )
  checks <- newChecks()
  for (features in list(c("a", "b"), names(case$X))) for (name in names(kinds)) for (oblique in c(FALSE, TRUE)) {
    X <- case$X[features]
    kind <- kinds[[name]]
    grown <- do.call(obliqueTree, c(list(X, monotone = case$monotone[seq_along(features)], minLeafSize = 12, oblique = oblique), kind))
    sequence <- pruneSequence(grown)
    set.seed(1)
    states <- list(
      grown = grown, relabelled = relabel(grown), ict = ict(grown), root = pruneTree(sequence, Inf),
      pruned = pruneTree(sequence, sequence$steps$alpha[ceiling(nrow(sequence$steps) / 2)]),
      selected = selectTree(sequence, X, kind$y, prune = pruneOptions(folds = 3))
    )
    checks$case(name, ", ", length(features), " features, oblique ", oblique)
    checks$same(hasObliqueSplits(grown), oblique)
    checks$true(length(capture.output(print(sequence))) > nrow(sequence$steps))

    for (state in names(states)) {
      tree <- states[[state]]
      checks$case(name, ", ", length(features), " features, oblique ", oblique, ", ", state)
      # The title, the note on the order and the sums appear with an oblique split only
      sloped <- length(obliqueNodes(tree)) > 0
      printed <- capture.output(print(tree))
      checks$same(hasObliqueSplits(tree), sloped)
      checks$same(any(grepl("with oblique splits the order", printed)), sloped)
      checks$same(any(grepl("a \\+ [0-9.e-]+\\*|\\*a \\+", printed)), sloped)

      checks$same(plot(tree), tree)
      if (length(features) == 2) checks$same(plot(tree, type = "partition", X = X, y = kind$y, corners = TRUE), tree)
      if (state == "selected") checks$same(plot(tree, type = "pruning"), tree)
      if (state %in% c("relabelled", "ict", "selected")) checks$same(nrow(monotoneViolations(tree)), 0L)

      checks$true(length(predict(tree, X)) == nrow(X) && !anyNA(predict(tree, X)))
      if (!is.null(kind$quantiles)) {
        checks$same(dim(predict(tree, X, type = "quantile")), c(nrow(X), length(kind$quantiles)))
      }
    }
  }
  expectChecks(checks)
})

test_that("a tree without an oblique split left is an ordinary tree", {
  case <- obliqueData(1)
  grown <- obliqueTree(case$X, case$score, case$monotone, 10)
  expect_match(capture.output(print(grown))[1], "^Regression tree with oblique splits: [0-9]+ nodes, [0-9]+ leaves$")
  root <- pruneTree(pruneSequence(grown), Inf)
  expect_null(root$nodes$splitWeights)
  expect_identical(capture.output(print(root))[1], "Regression tree, monotone: 1 node, 1 leaf")

  # The same when ict() merges the two leaves of the only oblique split. They
  # change places by hand, so that the lower leaf has the higher label.
  X <- case$X[c("a", "b")]
  stump <- obliqueTree(X, case$two, c(TRUE, TRUE), 10, maxDepth = 1)
  expect_length(obliqueNodes(stump), 1)
  content <- c("label", "n", "n_low", "n_high")
  stump$nodes[2:3, content] <- stump$nodes[3:2, content]
  expect_identical(nrow(monotoneViolations(stump)), 1L)
  merged <- ict(stump)
  expect_identical(nrow(merged$nodes), 1L)
  expect_null(merged$nodes$splitWeights)
})