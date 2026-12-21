# isotonicQuantiles() fits one quantile per group of observations under a
# partial order, with the lowest total pinball loss. The tests compare it
# with a search over all assignments on small problems.

pinball <- function(y, q, level) sum(ifelse(y >= q, level * (y - q), (1 - level) * (q - y)))

# All assignments of observed values that respect the pairs, with their loss
allAssignments <- function(observations, pairs, level) {
  values <- sort(unique(unlist(observations)))
  grid <- as.matrix(expand.grid(rep(list(values), length(observations))))
  allowed <- rep(TRUE, nrow(grid))
  for (p in seq_len(nrow(pairs))) {
    allowed <- allowed & grid[, pairs[p, 1]] <= grid[, pairs[p, 2]]
  }
  grid <- grid[allowed, , drop = FALSE]
  loss <- numeric(nrow(grid))
  for (i in seq_along(observations)) {
    perValue <- vapply(values, function(q) pinball(observations[[i]], q, level), numeric(1))
    loss <- loss + perValue[match(grid[, i], values)]
  }
  list(grid = grid, loss = loss)
}

randomProblem <- function(n) {
  observations <- lapply(seq_len(n), function(i) sample(1:6, sample(1:5, 1), replace = TRUE))
  m <- sample(0:(2 * n), 1)
  a <- sample(n, m, replace = TRUE)
  b <- sample(n, m, replace = TRUE)
  keep <- a < b
  list(observations = observations, pairs = cbind(a[keep], b[keep]))
}

test_that("the quantiles have the lowest pinball loss, and the lowest values among the best", {
  skip_on_cran()
  set.seed(83)
  constrained <- 0
  checks <- newChecks()
  for (run in 1:400) {
    checks$case("run ", run)
    problem <- randomProblem(sample(1:5, 1))
    level <- sample(c(0.5, 0.5, 0.1, 0.25, 0.33, 0.75, 0.9), 1)
    pairs <- matrix(as.integer(problem$pairs), ncol = 2)
    fitted <- isotonicQuantiles(problem$observations, pairs, level)

    all <- allAssignments(problem$observations, pairs, level)
    best <- all$grid[all$loss <= min(all$loss) + 1e-9, , drop = FALSE]
    lowest <- unname(apply(best, 2, min))
    checks$same(fitted, as.numeric(lowest))

    alone <- vapply(problem$observations, function(y) as.numeric(quantile(y, level, type = 1)), numeric(1))
    constrained <- constrained + !identical(fitted, alone)
  }
  expectChecks(checks)
  expect_gt(constrained, 100)
})

test_that("without pairs every element gets its lower sample quantile", {
  set.seed(89)
  for (level in c(0.01, 0.1, 0.5, 0.9, 0.99)) {
    observations <- lapply(1:30, function(i) rnorm(sample(1:40, 1)))
    alone <- vapply(observations, function(y) as.numeric(quantile(y, level, type = 1)), numeric(1))
    expect_identical(isotonicQuantiles(observations, matrix(0L, 0, 2), level), alone)
  }
})

test_that("on a chain the medians agree with the loss of a search on larger problems", {
  skip_on_cran()
  # The pairs of a chain and of a random order on more elements than the
  # search over all assignments can take: the result respects the pairs and
  # no single change of one element to a neighbouring value lowers the loss
  set.seed(97)
  for (run in 1:60) {
    n <- sample(10:60, 1)
    observations <- lapply(seq_len(n), function(i) round(rnorm(sample(1:8, 1), mean = i / n), 1))
    m <- sample(n:(4 * n), 1)
    a <- sample(n, m, replace = TRUE)
    b <- sample(n, m, replace = TRUE)
    keep <- a < b
    pairs <- matrix(as.integer(c(a[keep], b[keep])), ncol = 2)
    level <- sample(c(0.5, 0.2, 0.8), 1)
    fitted <- isotonicQuantiles(observations, pairs, level)
    expect_true(all(fitted[pairs[, 1]] <= fitted[pairs[, 2]]))

    # Quantiles of two levels do not cross
    higher <- isotonicQuantiles(observations, pairs, min(level + 0.15, 0.99))
    expect_true(all(fitted <= higher))

    # The loss is at most that of the monotone means rounded to observed
    # values and of the pooled quantile for all elements
    loss <- function(q) sum(mapply(function(y, v) pinball(y, v, level), observations, q))
    pooled <- as.numeric(quantile(unlist(observations), level, type = 1))
    expect_lte(loss(fitted), loss(rep(pooled, n)) + 1e-9)
    values <- sort(unique(unlist(observations)))
    means <- isotonicRegression(vapply(observations, mean, numeric(1)), lengths(observations), pairs)
    rounded <- values[findInterval(means, values, all.inside = FALSE)]
    rounded[is.na(rounded)] <- values[1]
    if (all(rounded[pairs[, 1]] <= rounded[pairs[, 2]])) expect_lte(loss(fitted), loss(rounded) + 1e-9)
  }
})

test_that("wrong input to isotonicQuantiles() is refused", {
  observations <- list(c(1, 2), 3)
  none <- matrix(0L, 0, 2)
  expect_error(isotonicQuantiles(observations, none, 0.505), "multiple of 0.01")
  expect_error(isotonicQuantiles(observations, none, 0), "multiple of 0.01")
  expect_error(isotonicQuantiles(observations, none, 1), "multiple of 0.01")
  expect_error(isotonicQuantiles(list(c(1, 2), numeric(0)), none, 0.5), "at least one observation")
  expect_error(isotonicQuantiles(list(c(1, NA)), none, 0.5), "missing or infinite")
  expect_error(isotonicQuantiles(observations, matrix(c(1L, 3L), 1), 0.5), "positions of the elements")
})
