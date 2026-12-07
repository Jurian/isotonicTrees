#' Grow an isotonic classification or regression tree
#'
#' Grows a tree, selects its size and makes it monotone in the features marked
#' as monotone, in a single call. The tree is grown by [classificationTree()]
#' when the response is a factor and by [regressionTree()] when it is numeric.
#' With the default `prune = "cv"`, its size is then
#' selected by cross-validation over its cost-complexity pruning sequence, as
#' [selectTree()] describes, and the selected tree is made monotone by [ict()].
#' This follows section 4.4 of van de Kamp, Feelders and Barile (2009). With
#' `prune = "none"`, [ict()] is applied to the grown tree itself. ICT relabels
#' the leaves and prunes sibling leaves that end up with the same label.
#'
#' The type of the tree follows the response. With the default
#' `type = "auto"`, a factor gives a classification tree and a numeric or
#' integer vector gives a regression tree. A classification tree is grown on
#' the Gini index and judged by the absolute error between class positions, as
#' in the paper. A regression tree is grown on the squared error, predicts the
#' mean of a leaf, and is pruned and selected on the squared error. A response
#' of whole numbers, such as a score from 1 to 5 or a 0/1 outcome, is numeric
#' and gives a regression tree. Convert it with [factor()] or [ordered()] to
#' treat its values as classes. A message says so when the response holds at
#' most 10 distinct values that are all whole numbers. Stating `type = "classification"` or
#' `type = "regression"` makes the choice explicit, and the call fails when
#' the response does not fit the stated type.
#'
#' The classes of a factor are ordered by its levels, for a plain factor and
#' for an ordered one alike. [factor()] puts the levels of a character vector
#' in alphabetical order, so that `"high"` comes before `"low"`. A message
#' names the order that is used when the response is a plain factor with
#' three or more levels in alphabetical order that are not all numbers. State
#' the order with `factor(y, levels = ...)`, or convert the response with
#' [ordered()] to confirm it.
#'
#' Cross-validation splits the rows at random, so the tree depends on the
#' state of the random number generator. Call [set.seed()] first for a
#' reproducible result.
#'
#' A feature is monotone when the response is assumed to increase with it.
#' With the default `monotone = TRUE` every feature that has an order is
#' monotone: numeric, integer and logical features and factors of class
#' `ordered`. A plain factor has no order (its levels are sorted
#' alphabetically by default), so it is left out of the constraint, and a
#' message names it. A plain factor that is marked monotone explicitly is
#' treated as ordered by its levels, with a warning. Convert such a factor
#' with [ordered()] to state its order and to silence the warning.
#'
#' A split on a plain factor sends a subset of its levels to the left child,
#' and the best subset is searched exactly. With two classes, and in a
#' regression tree, that takes one pass over the levels. With more classes
#' every subset of the levels that
#' occur in a node is tried, \eqn{2^{m-1} - 1} for \eqn{m} levels, so the time
#' doubles with every level. A factor with more than 20 levels can make growing
#' the tree slow, and a message says so before the tree is grown. Converting
#' the factor with [ordered()], when its levels have an order, or grouping its
#' levels into fewer, makes the search fast.
#'
#' The order on the leaves holds every pair of leaves of which one lies below
#' the other in the monotone features, so its size can grow with the square
#' of the number of leaves. A tree with a few hundred leaves is handled in
#' well under a second. A tree with more than ten thousand leaves, which a
#' small `minLeafSize` gives on several hundred thousand rows, has tens of
#' millions of pairs, needs several hundred megabytes for them, and takes
#' minutes in [ict()]. A larger `minLeafSize` keeps the tree and the time
#' small.
#'
#' The tree can be specified by a data frame of features and a response, or
#' by a formula and a data frame, as in
#' `isotonicTree(class ~ ., data = credit)`. The formula takes the response
#' on its left side and plain column names on its right side, with `.` for
#' all other columns and `-` to leave a column out. Transformations such as
#' `log(x)` and interactions are not supported, so that [predict()] can work
#' on the original columns of new data. Compute a transformed feature as a
#' column of `data` instead.
#'
#' @param x A data frame with one column per feature, or a formula as
#'   described above. Missing values are not supported.
#' @param y The response, one element per row of `x`: a factor with the class
#'   labels, whose levels give the order of the classes, or a numeric or
#'   integer vector.
#' @param data A data frame that holds the columns of the formula.
#' @param monotone The monotone features: `TRUE` for every feature that has an
#'   order, a logical vector with one element per feature, or the names of the
#'   monotone features. A logical vector with names is matched to the features
#'   by name, and without names by position.
#' @param minLeafSize The minimum number of observations in a leaf.
#' @param type The type of the tree: `"auto"` to follow the response,
#'   `"classification"` or `"regression"`.
#' @param prune `"cv"` to select the size of the tree by cross-validation, or
#'   `"none"` to keep the grown tree.
#' @param folds,se The number of parts for the cross-validation and the number
#'   of standard errors of the selection rule, as described for
#'   [selectTree()]. Used only with `prune = "cv"`. When the data has fewer
#'   rows than `folds`, one part per row is used and a message says so.
#' @param verbose Whether the splits and leaves are printed while the tree is
#'   grown.
#' @param ictMethod The `method` of [ict()] for a classification tree:
#'   `"loop"` for the algorithm of the paper or `"direct"` for a single
#'   relabelling, which is faster. Not used for a regression tree.
#' @param ... Not used.
#' @inheritParams relabel
#' @return An object of class `isotonicTree`, as described for
#'   [classificationTree()], [regressionTree()] and [ict()]. With `prune = "cv"`, the element
#'   `control$prune` holds the cross-validation results described for
#'   [selectTree()].
#' @seealso [predict.isotonicTree()], [plot.isotonicTree()], [selectTree()]
#' @examples
#' # The volume of a tree increases with its girth and its height
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' data <- data.frame(trees[c("Girth", "Height")], volume = volume)
#' set.seed(1)
#' tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)
#' tree
#' predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
#'
#' # The grown tree made monotone, without selecting its size
#' isotonicTree(data[c("Girth", "Height")], data$volume, minLeafSize = 3, prune = "none")
#'
#' # A numeric response gives a regression tree
#' set.seed(1)
#' isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3)
#' @export
isotonicTree <- function(x, ...) {
  UseMethod("isotonicTree")
}

#' @rdname isotonicTree
#' @export
isotonicTree.default <- function(x, y, monotone = TRUE, minLeafSize = 7,
                                 type = c("auto", "classification", "regression"), prune = c("cv", "none"),
                                 folds = 10, se = 0, solver = "maxflow", verbose = FALSE,
                                 ictMethod = c("loop", "direct"), ...) {
  chkDots(...)
  if (!is.data.frame(x)) {
    stop("x must be a data frame or a formula.", call. = FALSE)
  }
  type <- responseType(y, match.arg(type))
  prune <- match.arg(prune)
  ictMethod <- match.arg(ictMethod)
  checkSolver(solver)
  monotoneCols <- monotoneColumns(x, monotone)
  if (type == "regression") {
    grown <- regressionTree(x, y, monotoneCols, minLeafSize, verbose)
  } else {
    classOrderMessage(y)
    slowFactorMessage(x, y, monotoneCols)
    grown <- classificationTree(x, y, monotoneCols, minLeafSize, verbose)
  }
  if (prune == "none") {
    return(ictWith(grown, solver, ictMethod))
  }

  # Cross-validation needs at least two rows and at most one part per row
  rows <- nrow(x)
  if (rows < 2) {
    message("The data has a single row, so the size of the tree is not selected by cross-validation.")
    return(ictWith(grown, solver, ictMethod))
  }
  if (is.numeric(folds) && length(folds) == 1 && !is.na(folds) && folds > rows) {
    message("The data has ", rows, " rows, fewer than the ", folds, " parts of the cross-validation, so ", rows,
            " parts are used, one per row. Set folds to silence this message.")
    folds <- rows
  }
  selectTree(pruneSequence(grown), x, y, folds = folds, se = se, solver = solver, ictMethod = ictMethod)
}

#' @rdname isotonicTree
#' @importFrom stats terms
#' @export
isotonicTree.formula <- function(x, data, monotone = TRUE, minLeafSize = 7,
                                 type = c("auto", "classification", "regression"), prune = c("cv", "none"),
                                 folds = 10, se = 0, solver = "maxflow", verbose = FALSE,
                                 ictMethod = c("loop", "direct"), ...) {
  chkDots(...)
  if (missing(data) || !is.data.frame(data)) {
    stop("data must be a data frame that holds the columns of the formula.", call. = FALSE)
  }
  frame <- formulaColumns(x, data)
  isotonicTree.default(frame$X, frame$y, monotone = monotone, minLeafSize = minLeafSize, type = type,
                       prune = prune, folds = folds, se = se, solver = solver, verbose = verbose, ictMethod = ictMethod)
}

# The type of tree for a response. A factor gives a classification tree and a
# numeric or integer vector without a class gives a regression tree. A stated
# type must fit the response.
responseType <- function(y, type) {
  found <- if (is.factor(y)) {
    "classification"
  } else if (is.numeric(y) && !is.object(y)) {
    "regression"
  } else {
    stop("y must be a factor for a classification tree, or a numeric or integer vector for a regression tree.",
         call. = FALSE)
  }
  if (type == "classification" && found == "regression") {
    stop("A classification tree needs a factor as y. Convert a numeric y with factor() or ordered().", call. = FALSE)
  }
  if (type == "regression" && found == "classification") {
    stop("A regression tree needs a numeric or integer vector as y.", call. = FALSE)
  }
  if (type == "auto" && found == "regression") {
    classLikeMessage(y)
  }
  found
}

# The number of distinct values up to which a response of whole numbers is
# taken to be a set of classes that was stored as numbers
classLikeValues <- 10

# Tells the user when a numeric response looks like class labels: only whole
# numbers, with at most classLikeValues distinct values. A regression tree is
# still grown, and the message says how to get a classification tree and how
# to confirm the regression tree.
classLikeMessage <- function(y) {
  values <- sort(unique(y[is.finite(y)]))
  classLike <- length(values) >= 1 && length(values) <= classLikeValues && all(values == round(values))
  if (classLike) {
    message("y is numeric, so a regression tree is grown, but it holds only ", length(values),
            " distinct whole number", if (length(values) > 1) "s", " (", paste(values, collapse = ", "),
            "), which look like classes. For a classification tree, convert y with factor() or ordered(). ",
            "For a regression tree without this message, set type = \"regression\".")
  }
  invisible(classLike)
}

# Tells the user which order of the classes is used when the response is a
# plain factor whose order was probably not chosen: three or more levels in
# alphabetical order, which is what factor() gives for a character vector.
# With two levels a wrong order only swaps the direction, levels that are all
# numbers sort as intended in most cases, and levels in another order were
# set on purpose, as cut() or factor(levels = ) do. An ordered factor states
# its order and gets no message.
classOrderMessage <- function(y) {
  classes <- levels(y)
  numbers <- suppressWarnings(!anyNA(as.numeric(classes)))
  doubtful <- !is.ordered(y) && length(classes) >= 3 && !numbers && !is.unsorted(classes)
  if (doubtful) {
    message("y is a factor without a stated order, so its classes are ordered by its levels: ",
            paste(classes, collapse = " < "), ". The levels are in alphabetical order, which factor() gives by ",
            "default. If the classes have another order, state it with factor(y, levels = ...) or ",
            "ordered(y, levels = ...). To confirm this order and silence this message, convert y with ordered().")
  }
  invisible(doubtful)
}

# The number of levels above which the search over the subsets of an
# unordered factor becomes slow. One split of a node then tries more than
# 2^20 subsets, which takes a noticeable time per node, and cross-validation
# repeats it for every fold.
slowFactorLevels <- 20

# Tells the user before growing when an unordered factor will make the split
# search slow: a factor that is not constrained, with more levels in the data
# than slowFactorLevels, when there are more than two classes. With two
# classes the search takes a shortcut and stays fast.
slowFactorMessage <- function(X, y, monotoneCols) {
  if (nlevels(y) <= 2) {
    return(invisible(character(0)))
  }
  present <- vapply(X, function(x) if (is.factor(x)) length(unique(x[!is.na(x)])) else 0L, integer(1))
  slow <- names(X)[!monotoneCols & present > slowFactorLevels]
  if (length(slow) > 0) {
    subsets <- format(2^(present[slow] - 1) - 1, big.mark = ",", scientific = FALSE, trim = TRUE)
    message("The unordered factor", if (length(slow) > 1) "s", " ",
            paste0("'", slow, "' (", present[slow], " levels)", collapse = ", "),
            " will make growing the tree slow: a split on ", if (length(slow) > 1) "such a factor" else "it",
            " tries every subset of its levels, up to ", paste(subsets, collapse = " and "),
            " in a node. The result is exact, so please wait, or convert the factor with ordered() if its levels ",
            "have an order, or group its levels into fewer.")
  }
  invisible(slow)
}

# Splits data into the features and the response that a formula names.
# Only plain column names are allowed, so that the features of a new data
# set are found by their names.
formulaColumns <- function(formula, data) {
  if (length(formula) != 3) {
    stop("The formula needs the response on its left side, as in class ~ .", call. = FALSE)
  }
  response <- formula[[2]]
  if (!is.name(response) || !(as.character(response) %in% names(data))) {
    stop("The left side of the formula must be the name of a column of data.", call. = FALSE)
  }

  # A column name that is not a syntactic name comes back between backticks
  labels <- attr(terms(formula, data = data), "term.labels")
  features <- labels
  quoted <- grepl("^`.*`$", labels)
  features[quoted] <- substring(labels[quoted], 2, nchar(labels[quoted]) - 1)
  unknown <- labels[!(features %in% names(data))]
  if (length(unknown) > 0) {
    stop("The right side of the formula may hold only column names of data, '.' and '-'. ",
         "Not supported: ", paste(unknown, collapse = ", "),
         ". Compute a transformed feature as a column of data.", call. = FALSE)
  }
  if (length(features) == 0) {
    stop("The formula names no features.", call. = FALSE)
  }

  list(X = data[features], y = data[[as.character(response)]])
}

#' Make a tree monotone with the ICT algorithm
#'
#' Runs the ICT algorithm (Algorithm 1 of van de Kamp, Feelders and Barile,
#' 2009) on a grown tree. While the tree violates monotonicity, its leaves are
#' relabelled as by [relabel()], and every internal node whose two children
#' are leaves with the same label is pruned: the children are removed and the
#' node becomes a leaf with the smallest median of its own class distribution.
#' Pruning can create a new violation, so the steps repeat until the tree is
#' monotone.
#'
#' A tree that is monotone when it is passed is returned unchanged, also when
#' it has sibling leaves with the same label. This follows the paper.
#'
#' The pruned tree keeps the node numbers of the grown tree, so the numbers
#' have gaps where nodes were removed.
#'
#' With `method = "direct"` the leaves are relabelled once, and a pruned node
#' becomes a leaf with the label that its two children share. The pruned tree
#' then predicts exactly what the relabelled tree predicts, so it is monotone
#' without a further round and has the lowest absolute error on the training
#' data of all monotone relabellings of the tree. This takes one relabelling
#' where the loop of the paper takes one per round. In the comparisons made
#' so far, on the Boston housing and CPU performance data and on simulated
#' data, both methods gave the same tree. A proof that they always agree is
#' not known, so the loop of the paper is the default.
#'
#' For a regression tree the fitted values of the leaves take the place of the
#' labels. Relabelling pools leaves that violate the order, and pooled leaves
#' get exactly the same value. Every internal node whose two children are
#' leaves with the same value is pruned and becomes a leaf with that value.
#' Sibling leaves that were not pooled keep
#' different values and are not pruned, so ICT removes the splits between
#' leaves that the relabelling gave the same value and keeps the others. A
#' regression tree is always handled by the direct method: for the squared
#' error the relabelling is unique, and the loop of the paper ends with the
#' same tree, except when the mean of a pruned node happens to equal the value
#' of its sibling. The result predicts what the relabelled tree predicts and
#' has the lowest squared error on the training data of all monotone
#' relabellings of the tree. Two values count as
#' the same when they differ by at most one millionth of the range of the leaf
#' means, so that a solver with that accuracy gives the same tree as the exact
#' one.
#'
#' @inheritParams relabel
#' @param method How a pruned node of a classification tree is labelled:
#'   `"loop"` for the algorithm of the paper, where the node gets the label of
#'   its own observations and the steps repeat, or `"direct"` for a single
#'   relabelling, where the node keeps the label of its children. A regression
#'   tree is always handled by the direct method.
#' @return The tree after ICT. The column `label` of `nodes` holds the new
#'   labels, the column `grownLabel` the labels from growing. For a regression
#'   tree the columns are `value` and `grownValue`. A node that
#'   became a leaf has no split any more. `leafOrder` holds the order on the
#'   remaining leaves. The element `control` records `relabelled = TRUE`, the
#'   solver, and `ict`, a list with the number of relabelling `rounds`, the
#'   number of pruned nodes, `merged`, and the `method`.
#' @examples
#' # Noisy labels that increase with a and b on average
#' set.seed(1)
#' X <- data.frame(a = runif(200), b = runif(200))
#' y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))
#' grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
#' monotoneViolations(grown)
#'
#' pruned <- ict(grown)
#' pruned
#' monotoneViolations(pruned)
#' @export
ict <- function(tree, solver = "maxflow", method = c("loop", "direct")) {
  checkTree(tree)
  checkSolver(solver)
  stated <- !missing(method)
  method <- match.arg(method)

  if (treeType(tree) == "regression") {
    if (stated && method == "loop") {
      message("A regression tree is always made monotone by the direct method, so method = \"loop\" is not used. ",
              "The method can be chosen for a classification tree.")
    }
    nodes <- withGrownLabel(tree$nodes, "value", "grownValue")
    result <- ictLoopRegression(tree, if (is.function(solver)) solver else NULL)
    nodes$value <- result$value
  } else {
    nodes <- withGrownLabel(tree$nodes)
    result <- ictLoop(tree, if (is.function(solver)) solver else NULL, method == "direct")
    nodes$label <- factor(tree$classes[result$label], levels = tree$classes)
  }

  nodes <- makeLeaves(nodes, result$leaf & !nodes$leaf)
  nodes <- nodes[result$kept, ]
  row.names(nodes) <- NULL

  tree$nodes <- nodes
  tree$leafOrder <- data.frame(lower = result$lower, upper = result$upper)
  tree$control$relabelled <- TRUE
  tree$control$solver <- if (is.function(solver)) "custom" else solver
  tree$control$ict <- list(rounds = result$rounds, merged = result$merged,
                           method = if (treeType(tree) == "regression") "direct" else method)
  tree
}

# Runs ict() with the method that a caller chose for classification trees. A
# regression tree has a single method, so the choice is left out for it.
ictWith <- function(tree, solver, ictMethod) {
  if (treeType(tree) == "regression") {
    return(ict(tree, solver = solver))
  }
  ict(tree, solver = solver, method = ictMethod)
}

# Turns the rows of a node table marked by becomesLeaf into leaves: they lose
# their children and their split.
makeLeaves <- function(nodes, becomesLeaf) {
  nodes$leaf[becomesLeaf] <- TRUE
  for (column in intersect(c("left", "right", "splitVar", "splitValue", "splitLevels"), names(nodes))) {
    nodes[[column]][becomesLeaf] <- NA
  }
  if (!is.null(nodes$splitCodes)) {
    nodes$splitCodes[becomesLeaf] <- list(NULL)
  }
  nodes
}

# Adds the column grownLabel after label, holding the labels from growing.
# A table that has the column already is returned as it is. For a regression
# tree the columns are value and grownValue.
withGrownLabel <- function(nodes, column = "label", grown = "grownLabel") {
  if (!is.null(nodes[[grown]])) {
    return(nodes)
  }
  nodes[[grown]] <- nodes[[column]]
  at <- match(column, names(nodes))
  others <- setdiff(names(nodes), c(names(nodes)[seq_len(at)], grown))
  nodes[c(names(nodes)[seq_len(at)], grown, others)]
}

# Stops unless solver names a built-in solver or is a function.
checkSolver <- function(solver) {
  if (!is.function(solver) && !identical(solver, "maxflow")) {
    stop("solver must be \"maxflow\" or a function with the arguments (values, weights, pairs) of ",
         "isotonicRegression().", call. = FALSE)
  }
  invisible(solver)
}

# Turns the argument monotone of isotonicTree() into one logical value per
# column of X, and tells the user how plain factors are treated.
monotoneColumns <- function(X, monotone) {
  features <- names(X)
  plain <- vapply(X, function(x) is.factor(x) && !is.ordered(x), logical(1))

  if (is.character(monotone)) {
    unknown <- setdiff(monotone, features)
    if (length(unknown) > 0) {
      stop("monotone names columns that X does not have: ", paste(unknown, collapse = ", "), ".", call. = FALSE)
    }
    columns <- features %in% monotone
  } else if (is.logical(monotone) && !anyNA(monotone) && length(monotone) %in% c(1, length(features))) {
    # The default leaves plain factors out, since their levels carry no order
    if (identical(monotone, TRUE)) {
      if (any(plain)) {
        message("Plain factors are not constrained to be monotone: ", paste(features[plain], collapse = ", "),
                ". Convert a factor with ordered() to constrain it.")
      }
      return(!plain)
    }
    # A named vector is matched to the columns by name
    if (!is.null(names(monotone))) {
      if (length(monotone) != length(features) || anyDuplicated(names(monotone)) > 0 ||
          !setequal(names(monotone), features)) {
        stop("A named monotone must name every column of X exactly once. Pass the names of the monotone ",
             "features to constrain only some of them.", call. = FALSE)
      }
      monotone <- monotone[features]
    }
    columns <- rep_len(unname(monotone), length(features))
  } else {
    stop("monotone must be TRUE, a logical vector with one element per column of X, or feature names.",
         call. = FALSE)
  }

  for (feature in features[plain & columns]) {
    warning("The plain factor '", feature, "' is treated as ordered by its levels: ",
            paste(levels(X[[feature]]), collapse = " < "),
            ". Convert it with ordered() to state the order and to silence this warning.", call. = FALSE)
  }
  columns
}

#' Make a tree monotone by relabelling its leaves
#'
#' Changes the labels of the leaves so that no pair of leaves violates
#' monotonicity, while keeping the absolute error on the training data as low
#' as possible. This is the relabelling step of the ICT algorithm (section 4.2
#' of van de Kamp, Feelders and Barile, 2009).
#'
#' For every class threshold, the share of each leaf with a class at or below
#' the threshold is adjusted by an antitonic regression over the order on the
#' leaves (see [leafOrder()]), with the leaf sizes as weights. Every leaf is
#' then allocated to the smallest median of its adjusted class distribution,
#' the smallest class whose adjusted share reaches one half (equation 7 of the
#' paper). The comparison allows a margin of `1 / (4n)` for `n` observations.
#' No exact share lies within that margin below one half, so the labels are
#' those of the paper, while rounding errors cannot move a share across. A
#' tree that is already monotone keeps its labels.
#'
#' The tree is not pruned. Two sibling leaves can therefore end up with the
#' same label. [ict()] relabels and prunes such leaves.
#'
#' For a regression tree the fitted values of the leaves take the place of the
#' labels. They are replaced by their isotonic regression over the order on
#' the leaves, with the leaf sizes as weights. Among all sets of leaf values
#' that respect the order, the result has the lowest squared error on the
#' training data. Leaves that the regression pools get exactly the same value.
#' The solver is called once. A solver that breaks the order by a rounding
#' error is corrected by raising the later leaf of such a pair, and a larger
#' break is an error.
#'
#' The antitonic regression is computed by the exact solver of
#' [isotonicRegression()] unless another solver is given. A solver is a
#' function with the arguments `values`, `weights` and `pairs` of
#' [isotonicRegression()] that returns one fitted value per element, such as
#' [isotonicRegressionQP()]. It is called once per class threshold, with
#' `pairs` as a two-column matrix of element positions counted from 1. A
#' solver that is accurate to within `1 / (4n)` gives the same labels as the
#' exact one. A less accurate solver can give a different labelling.
#'
#' @param tree A tree returned by [classificationTree()] or [regressionTree()].
#' @param solver The isotonic regression solver: `"maxflow"` for the built-in
#'   exact solver, or a function as described above.
#' @return The tree with the new labels of the leaves in the column `label` of
#'   `nodes`. The column `grownLabel` holds the labels from growing. Internal
#'   nodes keep their labels. The element `control` records
#'   `relabelled = TRUE` and the solver: `"maxflow"` or `"custom"`.
#'
#'   For a regression tree the columns are `value` and `grownValue`. The
#'   column `sse` keeps the squared error of every node around its own mean,
#'   so the squared error of a relabelled leaf is
#'   `sse + n * (value - grownValue)^2`.
#' @examples
#' set.seed(1)
#' X <- data.frame(a = runif(200), b = runif(200))
#' y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))
#' grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
#' relabelled <- relabel(grown)
#' # The leaves whose label changed
#' leaves <- relabelled$nodes[relabelled$nodes$leaf, c("node", "grownLabel", "label")]
#' leaves[leaves$grownLabel != leaves$label, ]
#' @export
relabel <- function(tree, solver = "maxflow") {
  checkTree(tree)
  checkSolver(solver)
  regression <- treeType(tree) == "regression"
  # The labels from growing are kept once, also when a tree is relabelled again
  nodes <- if (regression) withGrownLabel(tree$nodes, "value", "grownValue") else withGrownLabel(tree$nodes)

  if (nrow(monotoneViolations(tree)) > 0) {
    if (regression) {
      nodes$value <- relabelValues(tree, if (is.function(solver)) solver else NULL)
    } else {
      codes <- relabelLeaves(tree, if (is.function(solver)) solver else NULL)
      nodes$label <- factor(tree$classes[codes], levels = tree$classes)
    }
  }

  tree$nodes <- nodes
  tree$control$relabelled <- TRUE
  tree$control$solver <- if (is.function(solver)) "custom" else solver
  tree
}
