# Random partial orders: points in the plane, where one point precedes another
# when it is smaller in both coordinates
randomOrder <- function(n) {
  x <- runif(n)
  y <- runif(n)
  unname(which(outer(x, x, "<") & outer(y, y, "<"), arr.ind = TRUE))
}

test_that("the example of section 4.2 of the paper pools t5 and t6", {
  counts <- rbind(t4 = c(35, 15, 5), t5 = c(5, 5, 15), t6 = c(10, 20, 5), t7 = c(0, 10, 25))
  n <- rowSums(counts)
  F1 <- counts[, 1] / n
  F2 <- (counts[, 1] + counts[, 2]) / n
  order <- cbind(lower = 1:3, upper = 2:4)

  # The cumulative shares must decrease along the order, so the pairs are reversed
  expect_equal(unname(isotonicRegression(F1, n, order[, 2:1])), c(35 / 55, 1 / 4, 1 / 4, 0))
  expect_equal(unname(isotonicRegression(F2, n, order[, 2:1])), c(50 / 55, 2 / 3, 2 / 3, 10 / 35))
})

test_that("a total order without weights gives the result of stats::isoreg()", {
  set.seed(11)
  values <- cumsum(rnorm(200))
  pairs <- cbind(1:199, 2:200)
  expect_equal(isotonicRegression(values, NULL, pairs), isoreg(values)$yf)
  # Values that respect the order already are returned unchanged
  expect_identical(isotonicRegression(sort(values), NULL, pairs), sort(values))
})

test_that("the exact solver agrees with quadratic programming on random partial orders", {
  skip_on_cran()
  skip_if_not_installed("quadprog")
  set.seed(12)
  largestDifference <- 0
  for (repetition in 1:200) {
    n <- sample(2:40, 1)
    pairs <- randomOrder(n)
    values <- round(rnorm(n), 1)  # Rounded, so that ties occur
    weights <- sample(1:20, n, replace = TRUE)

    exact <- isotonicRegression(values, weights, pairs)
    expect_true(all(exact[pairs[, 1]] <= exact[pairs[, 2]]))
    largestDifference <- max(largestDifference, abs(exact - isotonicRegressionQP(values, weights, pairs)))
  }
  expect_lt(largestDifference, 1e-8)
})

test_that("groups that no pair links do not influence each other", {
  expect_equal(isotonicRegression(c(1e12, -1e12, 5, -5), NULL, cbind(1, 2)), c(0, 0, 5, -5))
  expect_equal(isotonicRegression(c(3, 1, 2, 1), c(1e14, 1e14, 1, 1), cbind(c(1, 3), c(2, 4))), c(2, 2, 1.5, 1.5))

  # Several groups in one call give the result of every group on its own
  set.seed(13)
  equal <- vapply(1:50, function(repetition) {
    groups <- lapply(sample(2:15, 3), function(n) list(values = rnorm(n) * 10^sample(-9:9, 1), pairs = randomOrder(n)))
    start <- cumsum(c(0, lengths(lapply(groups, `[[`, "values"))))
    pairs <- do.call(rbind, lapply(1:3, function(g) groups[[g]]$pairs + start[g]))
    apart <- lapply(groups, function(group) isotonicRegression(group$values, NULL, group$pairs))
    together <- isotonicRegression(unlist(lapply(groups, `[[`, "values")), NULL, pairs)
    all(vapply(1:3, function(g) isTRUE(all.equal(together[(start[g] + 1):start[g + 1]], apart[[g]], tolerance = 1e-12)), TRUE))
  }, TRUE)
  expect_true(all(equal))
})

test_that("positions that are not whole numbers of an element are refused", {
  for (pair in list(c(1.9, 2.9), c(0, 1), c(1, 4), c(NA, 1), c(1, Inf), c(-1, 2))) {
    expect_error(isotonicRegression(3:1, NULL, matrix(pair, 1)), "whole numbers between 1")
    expect_error(isotonicRegression(3:1, NULL, data.frame(lower = pair[1], upper = pair[2])), "whole numbers between 1")
  }
  expect_equal(isotonicRegression(3:1, NULL, cbind(1, 2)), isotonicRegression(3:1, NULL, cbind(1L, 2L)))
})

test_that("values and weights near the largest number do not overflow", {
  expect_equal(isotonicRegression(c(1.7e308, 1e308), NULL, cbind(1, 2)), c(1.35e308, 1.35e308))
  expect_equal(isotonicRegression(c(3, 1, 7), c(1e308, 1e308, 1e308), cbind(1, 2)), c(2, 2, 7))
  largest <- .Machine$double.xmax
  expect_equal(isotonicRegression(c(largest, -largest), NULL, cbind(1, 2)), c(0, 0))

  # The same digits as for values of an ordinary size
  set.seed(14)
  values <- rnorm(30)
  pairs <- randomOrder(30)
  expect_identical(isotonicRegression(values * 2^1021, NULL, pairs), isotonicRegression(values, NULL, pairs) * 2^1021)
})
