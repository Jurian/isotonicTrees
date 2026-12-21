# Helpers for the tests of trees with oblique splits: data, and a reference for
# the order on the leaves of such a tree. The reference solves one linear
# programme per pair of leaves with the package lpSolve. It is slow and plain
# on purpose, since the code of the package is tested against it.

# Data whose response follows a weighted sum of a and b, with an integer, a
# logical and two factor features beside them
obliqueData <- function(seed, n = 300) {
  set.seed(seed)
  X <- data.frame(
    a = runif(n), b = 100 * runif(n), k = sample(1:6, n, replace = TRUE), flag = runif(n) < 0.5,
    f = factor(sample(c("p", "q", "r"), n, replace = TRUE)),
    o = factor(sample(c("lo", "mid", "hi"), n, replace = TRUE), levels = c("lo", "mid", "hi"), ordered = TRUE)
  )
  score <- X$a + X$b / 100 + X$k / 12 + (X$f == "q") * 0.3 + rnorm(n, sd = 0.2)
  list(X = X, score = score, class = cut(score, 4, labels = c("c1", "c2", "c3", "c4")), two = cut(score, 2, labels = c("low", "high")),
       monotone = c(TRUE, TRUE, TRUE, TRUE, FALSE, TRUE))
}

# A tree with oblique splits for a response of any type
obliqueTree <- function(X, y, monotone, minLeafSize, oblique = TRUE, ...) {
  grow <- if (is.factor(y)) classificationTree else regressionTree
  grow(X, y, monotone, minLeafSize, oblique = oblique, ...)
}

obliqueNodes <- function(tree) which(!vapply(tree$nodes$splitWeights, is.null, logical(1)))

# The regions of the leaves of a tree, read from its node table. Every leaf
# gets: `lower` and `upper`, its bounds in every feature, where a value x of
# the leaf has lower <= x < upper; `levels`, for every unordered factor that is
# split on above the leaf, the codes of the levels that can occur in it; and
# `sums`, the oblique splits above the leaf, each with its weights, its split
# value and whether the leaf is on the low side (weighted sum below the value)
# or on the high side (weighted sum at least the value).
leafRegions <- function(tree) {
  nodes <- tree$nodes
  features <- names(tree$features)
  hasWeights <- !is.null(nodes$splitWeights)
  hasCodes <- !is.null(nodes$splitCodes)

  regions <- lapply(which(nodes$leaf), function(row) {
    region <- list(
      node = nodes$node[row],
      lower = vapply(features, function(feature) nodes[[paste0(feature, "_min")]][row], numeric(1)),
      upper = vapply(features, function(feature) nodes[[paste0(feature, "_max")]][row], numeric(1)),
      levels = list(), sums = list()
    )
    child <- row
    while (!is.na(nodes$parent[child])) {
      parent <- match(nodes$parent[child], nodes$node)
      isLeft <- nodes$left[parent] == nodes$node[child]
      if (hasWeights && !is.null(nodes$splitWeights[[parent]])) {
        region$sums[[length(region$sums) + 1]] <- list(weights = nodes$splitWeights[[parent]], value = nodes$splitValue[parent], low = isLeft)
      } else if (hasCodes && !is.null(nodes$splitCodes[[parent]])) {
        feature <- nodes$splitVar[parent]
        all <- seq_along(tree$features[[feature]]$levels)
        own <- if (isLeft) nodes$splitCodes[[parent]] else setdiff(all, nodes$splitCodes[[parent]])
        region$levels[[feature]] <- if (is.null(region$levels[[feature]])) own else intersect(region$levels[[feature]], own)
      }
      child <- parent
    }
    region
  })
  names(regions) <- vapply(regions, function(region) as.character(region$node), character(1))
  regions
}

# The margin by which leaf a precedes leaf b, or -1 when it does not.
#
# Leaf a precedes leaf b when there is a point x in a and a point z in b with
# x <= z in every monotone feature and x equal to z in every other feature.
# The linear programme looks for such a pair and maximises the room `margin`
# that the pair leaves in the strict inequalities: x < upper becomes
# x + margin * scale <= upper, and a weighted sum below its split value
# becomes sum + margin * (weights times scales) <= value. The margin is at
# most 1. A margin above zero means that a precedes b.
#
# With `allSides` the margin is asked of every inequality, also of x >= lower,
# of the high sides and of x <= z, and the points stay inside `extent` (a
# list with `lower` and `upper` per feature). A margin of 1 then says that the
# pair can be moved by `scale` per feature and still fits, which the test
# against a grid of points uses.
#
# @param a,b Two elements of leafRegions().
# @param monotone Named logical vector, whether each feature is monotone.
# @param scale Named numeric vector, the size of a step in each feature.
precedesMargin <- function(a, b, monotone, scale, allSides = FALSE, extent = NULL) {
  features <- names(monotone)
  if (!any(monotone)) return(-1)

  # Unordered factors: the two leaves must share a level. They stay out of the programme.
  levelled <- intersect(names(a$levels), names(b$levels))
  for (feature in levelled) {
    if (length(intersect(a$levels[[feature]], b$levels[[feature]])) == 0) return(-1)
  }

  sums <- c(lapply(a$sums, function(oblique) c(oblique, list(point = 1))), lapply(b$sums, function(oblique) c(oblique, list(point = 2))))
  inSums <- unique(unlist(lapply(sums, function(oblique) names(oblique$weights))))
  bounded <- features[is.finite(a$lower) | is.finite(a$upper) | is.finite(b$lower) | is.finite(b$upper)]
  used <- setdiff(union(bounded, inSums), levelled)
  if (!is.null(extent)) used <- setdiff(features, levelled)
  p <- length(used)
  if (p == 0) return(1)

  # Columns: for every used feature x = plus - minus for the point of a, the same for the point of b, and the margin
  nColumns <- 4 * p + 1
  at <- function(point, feature) (point - 1) * 2 * p + 2 * (match(feature, used) - 1) + 1
  rows <- list(); direction <- character(0); rhs <- numeric(0)
  add <- function(coefficients, dir, value) {
    rows[[length(rows) + 1]] <<- coefficients
    direction[length(direction) + 1] <<- dir
    rhs[length(rhs) + 1] <<- value
  }
  # A row with the given coefficients of the features of one point, and of the margin
  row <- function(point, weights, margin = 0, base = numeric(nColumns)) {
    for (feature in names(weights)) {
      base[at(point, feature)] <- base[at(point, feature)] + weights[[feature]]
      base[at(point, feature) + 1] <- base[at(point, feature) + 1] - weights[[feature]]
    }
    base[nColumns] <- base[nColumns] + margin
    base
  }
  one <- function(feature, value = 1) stats::setNames(value, feature)

  for (feature in used) {
    step <- scale[[feature]]
    regions <- list(a, b)
    for (point in 1:2) {
      lower <- regions[[point]]$lower[[feature]]
      upper <- regions[[point]]$upper[[feature]]
      if (!is.null(extent)) {
        add(row(point, one(feature)), ">=", extent$lower[[feature]])
        add(row(point, one(feature)), "<=", extent$upper[[feature]])
      }
      if (is.finite(lower)) add(row(point, one(feature), if (allSides) -step else 0), ">=", lower)
      if (is.finite(upper)) add(row(point, one(feature), step), "<=", upper)
    }
    if (monotone[[feature]]) {
      add(row(2, one(feature, -1), if (allSides) step else 0, row(1, one(feature))), "<=", 0)
    } else {
      add(row(2, one(feature, -1), 0, row(1, one(feature))), "=", 0)
    }
  }
  for (oblique in sums) {
    step <- sum(oblique$weights * scale[names(oblique$weights)])
    if (oblique$low) {
      add(row(oblique$point, oblique$weights, step), "<=", oblique$value)
    } else {
      add(row(oblique$point, oblique$weights, if (allSides) -step else 0), ">=", oblique$value)
    }
  }
  add(replace(numeric(nColumns), nColumns, 1), "<=", 1)

  solved <- lpSolve::lp("max", replace(numeric(nColumns), nColumns, 1), do.call(rbind, rows), direction, rhs)
  if (solved$status != 0) return(-1)
  solved$solution[nColumns]
}

# The size of a step in every feature: its range in the data, or 1 for a factor
# or a constant feature
featureScales <- function(X) {
  vapply(X, function(x) {
    if (is.factor(x) && !is.ordered(x)) return(1)
    width <- diff(range(as.numeric(x)))
    if (is.finite(width) && width > 0) width else 1
  }, numeric(1))
}

# All pairs of leaves in which the first precedes the second, as leafOrder()
# gives them, by one linear programme per pair. A pair counts when its margin
# is above `least`.
referenceLeafOrder <- function(tree, X, least = 1e-9) {
  regions <- leafRegions(tree)
  monotone <- stats::setNames(as.logical(tree$monotone), names(tree$features))
  scale <- featureScales(X[names(tree$features)])
  lower <- upper <- integer(0)
  for (a in regions) {
    for (b in regions) {
      if (a$node != b$node && precedesMargin(a, b, monotone, scale) > least) {
        lower <- c(lower, a$node)
        upper <- c(upper, b$node)
      }
    }
  }
  data.frame(lower = lower, upper = upper)
}
