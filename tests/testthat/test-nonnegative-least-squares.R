# The slopes of the direction of an oblique split: least squares with an
# intercept and slopes of zero or more.

# Random data in which some features decrease with the response, so that some
# slopes are held at zero. The features share a part, which correlates them.
slopeData <- function(seed) {
  set.seed(seed)
  n <- sample(c(15, 40, 200), 1)
  p <- sample(1:8, 1)
  shared <- rnorm(n)
  X <- matrix(rnorm(n * p), n) + runif(1, 0, 2) * shared
  X <- sweep(X, 2, 10^runif(p, -3, 3), "*")
  y <- drop(scale(X) %*% rnorm(p, mean = 0.3)) + rnorm(n, sd = runif(1, 0.1, 3))
  list(X = X, y = y)
}

test_that("the slopes are those of quadprog", {
  skipWithout("quadprog")
  checks <- newChecks()
  atZero <- 0
  for (seed in 1:200) {
    checks$case("seed ", seed)
    case <- slopeData(seed)
    slopes <- nonNegativeFit(case$X, case$y)

    # The same problem on standardized features, with the slopes turned back
    X <- scale(case$X)
    reference <- quadprog::solve.QP(crossprod(X), drop(crossprod(X, case$y - mean(case$y))), diag(ncol(X)))$solution
    atZero <- atZero + sum(slopes == 0)

    checks$true(all(slopes >= 0))
    checks$equal(slopes * attr(X, "scaled:scale"), reference, tolerance = 1e-7)
  }
  # Both kinds of slopes occur
  checks$true(atZero > 50)
  expectChecks(checks)
})

test_that("the slopes satisfy the conditions of the optimum", {
  checks <- newChecks()
  for (seed in 201:300) {
    checks$case("seed ", seed)
    case <- slopeData(seed)
    slopes <- nonNegativeFit(case$X, case$y)
    X <- scale(case$X)
    fitted <- drop(X %*% (slopes * attr(X, "scaled:scale")))
    # Per feature how fast the error falls when its slope grows, as a correlation
    descent <- drop(crossprod(X, case$y - mean(case$y) - fitted)) / (nrow(X) * sd(case$y))
    checks$true(all(slopes >= 0))
    checks$true(all(descent < 1e-8))
    checks$true(all(abs(descent[slopes > 0]) < 1e-8))
  }
  expectChecks(checks)
})

test_that("without a slope below zero the fit is that of lm()", {
  X <- as.matrix(trees[c("Girth", "Height")])
  expect_equal(nonNegativeFit(X, trees$Volume), unname(coef(lm(Volume ~ Girth + Height, data = trees))[-1]))
})

test_that("constant, repeated and dependent features are handled", {
  set.seed(1)
  a <- runif(50)
  b <- runif(50)
  y <- a + 2 * b + rnorm(50, sd = 0.1)

  expect_identical(nonNegativeFit(cbind(a, 7), y)[2], 0)
  expect_identical(nonNegativeFit(cbind(a, b), rep(3, 50)), c(0, 0))
  expect_identical(nonNegativeFit(cbind(-a, -b), a + b), c(0, 0))

  # The fitted values are unique, also when the slopes are not
  fittedOf <- function(X) drop(X %*% nonNegativeFit(X, y))
  expect_equal(fittedOf(cbind(a, b, a)), fittedOf(cbind(a, b)))
  expect_equal(fittedOf(cbind(a, b, a + b)) - mean(fittedOf(cbind(a, b, a + b))), fittedOf(cbind(a, b)) - mean(fittedOf(cbind(a, b))))
})

test_that("a change of units changes the slopes accordingly", {
  case <- slopeData(7)
  units <- 10^seq(-100, 100, length.out = ncol(case$X))
  expect_equal(nonNegativeFit(sweep(case$X, 2, units, "*"), case$y) * units, nonNegativeFit(case$X, case$y))
})
