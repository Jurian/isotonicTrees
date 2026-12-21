# The slopes of the proportional odds model, the second direction of an oblique
# split of a classification tree. They are compared with glm() for two classes,
# with MASS::polr() for more, and with a general optimiser when some slopes are
# held at zero.

# Features on very different scales, and classes from a logistic model
ordinalCase <- function(rows, classes, slopes) {
  X <- matrix(rnorm(rows * length(slopes)), rows)
  score <- drop(X %*% slopes) + rlogis(rows)
  X <- sweep(X, 2, 10^runif(length(slopes), -2, 2), "*")
  list(X = X, y = as.integer(cut(score, quantile(score, 0:classes / classes), include.lowest = TRUE)))
}

spreads <- function(X) apply(X, 2, sd)

test_that("two classes give logistic regression", {
  set.seed(41)
  checks <- newChecks()
  compared <- 0
  for (i in 1:60) {
    checks$case("case ", i)
    case <- ordinalCase(sample(c(80, 300), 1), 2, runif(sample(1:5, 1), 0.5, 1.5))
    fitted <- glm(I(case$y == 2) ~ case$X, family = binomial, control = list(epsilon = 1e-12))
    slopes <- unname(coef(fitted)[-1])
    if (any(slopes <= 0)) next
    compared <- compared + 1
    checks$equal(ordinalFit(case$X, case$y, 0, 1e-10) * spreads(case$X), slopes * spreads(case$X), tolerance = 1e-5)
  }
  checks$true(compared > 30)
  expectChecks(checks)
})

test_that("more classes give the proportional odds model of MASS", {
  skipWithout("MASS")
  set.seed(42)
  checks <- newChecks()
  compared <- 0
  for (i in 1:40) {
    checks$case("case ", i)
    case <- ordinalCase(300, sample(3:5, 1), runif(sample(1:5, 1), 0.5, 1.5))
    Z <- scale(case$X)
    slopes <- unname(coef(MASS::polr(factor(case$y) ~ Z, control = list(reltol = 1e-14, maxit = 1000))))
    if (any(slopes <= 0)) next
    compared <- compared + 1
    checks$equal(ordinalFit(case$X, case$y, 0, 1e-10) * spreads(case$X), slopes, tolerance = 1e-5)
  }
  checks$true(compared > 20)
  expectChecks(checks)
})

test_that("slopes that would be negative are held at zero, and the others are the best that remain", {
  skip_on_cran()
  set.seed(43)
  checks <- newChecks()
  held <- 0
  for (i in 1:40) {
    checks$case("case ", i)
    classes <- sample(2:4, 1)
    case <- ordinalCase(200, classes, runif(sample(2:5, 1), -1, 1.2))
    Z <- scale(case$X)
    p <- ncol(Z)
    # The thresholds are the first one and the logarithms of the distances
    loss <- function(par) {
      thresholds <- cumsum(c(par[1], exp(par[seq_len(classes - 2) + 1])))
      scores <- drop(Z %*% par[classes - 1 + seq_len(p)])
      -sum(log(plogis(c(thresholds, Inf)[case$y] - scores) - plogis(c(-Inf, thresholds)[case$y] - scores)))
    }
    best <- optim(c(-1, rep(0, classes - 2), rep(0.1, p)), loss, method = "L-BFGS-B",
                  lower = c(rep(-Inf, classes - 1), rep(0, p)), control = list(factr = 10, maxit = 5000))
    slopes <- ordinalFit(Z, case$y, 0, 1e-10)
    held <- held + any(slopes == 0)
    checks$true(all(slopes >= 0))
    checks$true(max(abs(slopes - best$par[classes - 1 + seq_len(p)])) < 2e-3)
  }
  checks$true(held > 20)
  expectChecks(checks)
})

test_that("the rule that ends the fit for a split leaves the slopes close to the exact ones", {
  set.seed(45)
  checks <- newChecks()
  for (i in 1:60) {
    checks$case("case ", i)
    case <- ordinalCase(sample(c(30, 100, 500), 1), sample(2:4, 1), runif(4, -0.5, 1.5))
    exact <- ordinalFit(case$X, case$y, 1e-4, 1e-12) * spreads(case$X)
    checks$true(max(abs(ordinalFit(case$X, case$y) * spreads(case$X) - exact)) <= 0.02 * max(exact))
  }
  expectChecks(checks)
})

test_that("only the order of the class numbers matters, and the units of the features do not", {
  set.seed(44)
  case <- ordinalCase(200, 4, c(1, 0.5, 0.2))
  slopes <- ordinalFit(case$X, case$y, 1e-4, 1e-10)
  # The start depends on the numbers, the fit does not
  expect_equal(ordinalFit(case$X, c(1, 2, 7, 100)[case$y], 1e-4, 1e-10), slopes, tolerance = 1e-6)
  units <- c(1e-6, 1, 1e6)
  expect_equal(ordinalFit(sweep(case$X, 2, units, "*"), case$y, 1e-4, 1e-10) * units, slopes, tolerance = 1e-6)
})

test_that("special input gives finite slopes", {
  a <- 1:40
  # Classes that can be separated, with a constant and a repeated feature
  slopes <- ordinalFit(cbind(a, 5, a), rep(1:2, each = 20), 1e-4)
  expect_true(all(is.finite(slopes)) && slopes[1] + slopes[3] > 0)
  expect_identical(slopes[2], 0)
  three <- ordinalFit(cbind(a, rev(a)), rep(1:3, c(10, 15, 15)), 1e-4)
  expect_true(is.finite(three[1]) && three[1] > 0)
  expect_identical(three[2], 0)
  # One class, a feature that only falls with the class, a very large outlier
  expect_identical(ordinalFit(cbind(a, a^2), rep(3, 40), 1e-4), c(0, 0))
  expect_identical(ordinalFit(cbind(-a), rep(1:2, 20:20), 1e-4) >= 0, TRUE)
  expect_identical(ordinalFit(cbind(-a), rep(1:2, each = 20), 1e-4), 0)
  expect_true(all(is.finite(ordinalFit(cbind(c(a[-40], 1e150), sqrt(a)), rep(1:2, 20), 1e-4))))
  expect_error(ordinalFit(cbind(a), 1:3, 1e-4), "one element per row")
})
