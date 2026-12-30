# tree_types.R
#
# The help page ?treeTypes, which describes the types of trees of the package
# with their defaults, the reasons for these and the alternatives. It holds no
# code.

#' The types of trees and their settings
#'
#' The package grows three types of trees: classification trees for ordered
#' classes, regression trees that predict the mean, and regression trees that
#' predict quantiles. [isotonicTree()] makes all three. This page describes
#' for every type what the tree predicts and how it is made, which defaults it
#' has and why, and which other settings are supported.
#'
#' The three types go through the same steps. A tree is grown by splitting
#' nodes, its cost-complexity pruning sequence is computed, every tree of that
#' sequence is made monotone, and cross-validation selects one of these
#' monotone trees. The types differ in the value of a leaf and in the error
#' that each step works with.
#'
#' | Step | Classes | Mean | Quantiles |
#' |:-----|:--------|:-----|:----------|
#' | Response | factor | numeric | numeric |
#' | Value of a leaf | smallest median class | mean | one quantile per level |
#' | Splits | weighted Gini index | squared error | squared error or pinball loss |
#' | Pruning and selection | absolute error | squared error | pinball loss |
#' | Made monotone by | direct or original method | direct method | direct method |
#' | Calibration | none | none | spread, shift or none |
#'
#' @section Classification trees:
#' A factor as the response gives a classification tree. It suits a response
#' with ordered classes, such as low, medium and high, and it predicts one of
#' these classes in every leaf: the smallest median of the classes of its
#' observations, before the tree is made monotone. The method is the ICT
#' algorithm of van de Kamp, Feelders and Barile (2009), and the errors are
#' measured in class positions, so that predicting low for high counts twice as
#' much as predicting medium for high.
#'
#' These are the settings of this type:
#'
#' * The split criterion is the Gini index weighted by the distance between
#'   the classes. It is the criterion of the paper, and with two classes it is
#'   the ordinary Gini index. There is no alternative.
#' * `ict` is `"direct"` by default, since that is faster and its error on the
#'   training data is never higher. The alternative is `"original"`, the
#'   algorithm as published.
#' * `method` of [obliqueOptions()] is `"both"` by default, since its error was
#'   lower on average than that of least squares alone. The alternatives are
#'   `"leastSquares"` and `"logistic"`.
#'
#' The method for the weights matters only for oblique splits. In our
#' comparisons on ten data sets the error on new rows was 2.7 percent lower on
#' average with `"both"` than with least squares alone. [ict()] describes the
#' two ways to make a tree monotone, and [classificationTree()] gives the
#' formula of the split criterion.
#'
#' @section Regression trees for the mean:
#' A numeric response gives a regression tree that predicts the mean of the
#' response in every leaf. It uses the squared error in every step: for the
#' splits, for pruning, for the selection of the size and for making the tree
#' monotone. This is the natural error for a mean, since the mean is the value
#' with the lowest squared error. The type is an extension by the author of
#' this package and is not part of the paper.
#'
#' This type has no settings of its own. The direct method is always used to
#' make the tree monotone, because the monotone values with the lowest squared
#' error are unique and the original algorithm ends with the same tree, except
#' in a rare coincidence that [ict()] describes. The weights of an oblique split
#' always come from least squares. A single response that lies very far from the
#' others can decide such a tree, and a tree for the median is then an
#' alternative.
#'
#' @section Regression trees for quantiles:
#' With `quantiles`, a regression tree predicts a quantile of the response in
#' the place of its mean: the value below which the stated share of the
#' responses of a leaf lies. The median, `quantiles = 0.5`, is hardly moved by
#' a few extreme responses, and a high or a low level describes how large or
#' how small the response can get. The level states what is asked of the tree
#' and is not tuned.
#'
#' These are the settings of this type:
#'
#' * The levels have no default, since they state what is asked of the tree.
#'   They are one or more multiples of 0.01 from 0.01 to 0.99.
#' * `criterion` of [quantileOptions()] is `"squaredError"` by default, since
#'   the pinball loss gave no large gain overall and was clearly worse on one
#'   small data set. The alternative is `"pinball"`.
#' * `calibrate` of [quantileOptions()] is `"spread"` by default, since the
#'   quantiles then hold more evenly over the data than with `"shift"`. The
#'   alternatives are `"shift"` and `"none"`.
#'
#' The value of a leaf is the quantile of its responses, the smallest response
#' with at least the stated share of the responses at or below it. The error
#' of a prediction \eqn{q} for a response \eqn{y} is the pinball loss,
#' \eqn{\tau (y - q)} for \eqn{y \ge q} and \eqn{(1 - \tau)(q - y)} for
#' \eqn{y < q} at the level \eqn{\tau}, which is half the absolute error at
#' the level 0.5. Pruning and the cross-validation use this loss, and the tree
#' is made monotone with the quantiles that respect the order on the leaves
#' and have the lowest pinball loss on the training data. These are the
#' quantiles of the isotonic distributional regression of Henzi, Ziegel and
#' Gneiting (2021) on the leaves. When several sets of values share the lowest
#' loss, every leaf gets its lowest value among them.
#'
#' With several levels one tree holds all of them: every leaf has a value per
#' level, in the columns `q10`, `q50`, `q90` and so on of the node table, and
#' [predict()] with `type = "quantile"` returns them. The levels are made
#' monotone one by one, and the values of two levels never cross. A pair of
#' leaves violates the order when it does so at one of the levels, [ict()]
#' merges two sibling leaves when they agree at every level, and the size of
#' the tree is selected on the pinball loss averaged over the levels. The
#' fitted value of the tree, which the plot shows and [predict()] returns by
#' default, is the level 0.5 when it is among the levels and otherwise the
#' level closest to it.
#'
#' Such a tree keeps the responses of the training data, since a quantile
#' cannot be updated from sums, so the object grows with the number of rows.
#'
#' @section The split criterion of a tree for quantiles:
#' The splits of a tree for quantiles are chosen on the squared error unless
#' `criterion = "pinball"` of [quantileOptions()] asks for the pinball loss.
#' The squared error finds the features that move the mean of the response, and
#' the quantiles usually move along. In our comparisons on twelve data sets the
#' trees grown on the pinball loss had a loss on new rows that was 1 to 4
#' percent lower on five, about the same on six and clearly higher on one small
#' data set. The squared error is therefore the default, and the pinball loss
#' is fully supported. It is worth comparing the two on your own data.
#'
#' The squared error does not see a feature that changes the spread of the
#' response and leaves its mean alone. The leaves then mix observations with a
#' small and a large spread, and their intervals are too wide for the first
#' and too narrow for the second, which the calibration cannot repair. The
#' pinball loss finds such a feature.
#'
#' For an unordered factor the search on the pinball loss tries the splits
#' along the levels sorted by their quantile, which may miss the best subset.
#' Candidate splits often have exactly the same pinball loss. Of splits whose
#' losses differ by less than one part in a thousand million the first is
#' taken: the lowest split value of the first feature.
#'
#' @section Calibration of quantiles:
#' A quantile far from one half needs leaves of some size. A leaf of seven
#' observations has its smallest response as the quantile at level 0.1 and its
#' largest at level 0.9, and a new response falls below the smallest of seven
#' with a chance of one in eight. Small leaves therefore give intervals that
#' hold fewer new responses than the levels say. [isotonicTree()] gives a hint
#' when `minLeafSize` allows such leaves in a tree whose quantiles are not
#' calibrated, and after cross-validation the tree reports in
#' `control$prune$coverage`, and in its print, how often the left-out responses
#' lay at or below every quantile.
#'
#' The quantiles are therefore calibrated by default when the size of the tree
#' is selected by cross-validation: every level is moved by what the left-out
#' responses show, in proportion to the spread of the responses in the leaf.
#' With `calibrate = "shift"` every level moves by the same amount in all
#' leaves, which is less sensitive to a response that lies very far from the
#' others. In our comparisons on seven data sets `"spread"` held the low, the
#' middle and the high predictions more evenly than `"shift"` on three and
#' equally on four, at about the same pinball loss. `calibrate = "none"` keeps
#' the quantiles of the training data, which are also in the columns `fit_q*`
#' of a calibrated tree. The section on calibration of [selectTree()] describes
#' the calculation.
#'
#' The calibration makes the quantiles hold over all rows together. The print
#' of a calibrated tree, and `control$prune$coverageByThird`, show how the
#' left-out responses lay for the third of the rows with the low, the middle
#' and the high predictions. An interval that holds clearly more of the
#' responses in one third than in another points to a spread of the response
#' that changes over the data in a way that the leaves do not follow. Two
#' things can help then. The pinball criterion lets the splits separate
#' observations with a small spread from those with a large one. A tree for a
#' transformed response such as `log(y)` suits a spread that grows with the
#' level.
#'
#' @section Quantiles of a transformed response:
#' A quantile carries over under an increasing transformation of the
#' response: the quantile of `log(y)` in a leaf is the logarithm of the
#' quantile of `y`, so the quantiles of a tree for `log(y)` become quantiles
#' of `y` by `exp()`. The mean has no such property. The tree for `log(y)` is
#' another tree, since the splits and the selection of the size measure the
#' error on the transformed scale, and `calibrate = "shift"` then moves every
#' level by one factor on the scale of `y`. For a response whose spread grows
#' with its level this gave intervals that held large and small responses
#' more evenly on the `cpus` data of the examples, at a pinball loss on the
#' scale of `y` that was no lower.
#'
#' @section Settings that all types share:
#' The arguments below work the same way for every type of tree.
#'
#' * `monotone` is `TRUE` by default, which stands for every feature that has
#'   an order. A plain factor is left out, since its levels have no stated
#'   order. The alternatives are a logical vector or the names of the monotone
#'   features.
#' * `minLeafSize` is 7 by default, as in the package `rpart`. Any other size
#'   is possible.
#' * `maxDepth` and `minImprovement` set no limit by default, since the size of
#'   the tree is selected by pruning afterwards. The alternatives are the
#'   largest depth of a node and a share of the error of the root.
#' * `prune` is `"cv"` by default, since a grown tree is usually too large for
#'   new data. The alternative is `"none"`.
#' * `folds` of [pruneOptions()] is 10 by default, a common choice that `rpart`
#'   makes as well. It can be any number from 2 to the number of rows.
#' * `se` of [pruneOptions()] is 0 by default, which selects the lowest error,
#'   as the paper does. The value 1 gives the one-standard-error rule, which
#'   selects a smaller tree.
#' * `oblique` is `FALSE` by default, since splits on a sum of features are
#'   harder to understand. The alternatives are `TRUE` and the result of
#'   [obliqueOptions()].
#' * `rowsPerFeature` of [obliqueOptions()] is 5 by default, which had the
#'   lowest error on average in a comparison with 10 and 20. Any number above 0
#'   is possible.
#'
#' Oblique splits are an option of every type of tree. They had a clearly lower
#' error on new rows on average in our comparisons. They are off by default
#' because this package is about monotone trees in the first place, and a tree
#' with splits on single features is easier to read. The section on oblique
#' splits of [isotonicTree()] describes them.
#'
#' @references
#' Henzi, A., Ziegel, J. F. and Gneiting, T. (2021). Isotonic distributional
#' regression. *Journal of the Royal Statistical Society: Series B*, 83(5),
#' 963-993. \doi{10.1111/rssb.12450}
#'
#' van de Kamp, R., Feelders, A. and Barile, N. (2009). Isotonic
#' classification trees. *Advances in Intelligent Data Analysis VIII*,
#' 405-416. \doi{10.1007/978-3-642-03915-7_35}
#'
#' @seealso [isotonicTree()], [quantileOptions()], [pruneOptions()],
#'   [obliqueOptions()]
#' @examples
#' # A classification tree: the volume of a tree in three ordered classes
#' volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
#' set.seed(1)
#' isotonicTree(trees[c("Girth", "Height")], volume, minLeafSize = 3)
#'
#' # A regression tree for the mean volume
#' set.seed(1)
#' isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3)
#'
#' # A regression tree for the median and an interval around it
#' set.seed(1)
#' isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 5,
#'              quantiles = c(0.1, 0.5, 0.9))
#'
#' # Quantiles of a skewed response: the performance of a computer increases
#' # with its memory, its cache and its channels. The tree is fitted to the
#' # logarithm of the performance, and exp() turns its quantiles into
#' # quantiles of the performance, with intervals that widen with the level.
#' if (requireNamespace("MASS", quietly = TRUE)) {
#'   cpus <- MASS::cpus[c("mmin", "mmax", "cach", "chmin", "chmax", "perf")]
#'   set.seed(1)
#'   logTree <- isotonicTree(log(perf) ~ ., data = cpus, minLeafSize = 20,
#'                           quantiles = c(0.1, 0.5, 0.9))
#'   plot(logTree)
#'   machines <- c(1, 10, 100)
#'   fitted <- predict(logTree, cpus[machines, ], type = "quantile")
#'   cbind(perf = cpus$perf[machines], round(exp(fitted)))
#' }
#' @name treeTypes
NULL
