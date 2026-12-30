# isotonicTrees 0.1.0

This is the first release of the package. It grows classification and regression trees whose predictions never decrease when a monotone feature increases.

* `isotonicTree()` grows a tree, selects its size by cross-validation and makes it monotone in a single call. It accepts a data frame of features with a response, or a formula. By default every feature that has an order is treated as monotone.

* A factor as response gives a classification tree for ordered class labels, following the isotonic classification tree (ICT) algorithm of van de Kamp, Feelders and Barile (2009).

* A numeric response gives a regression tree, which predicts the mean of the response or, with the argument `quantiles`, one or more of its quantiles. The quantiles of one tree never cross, and by default they are calibrated on the rows that the cross-validation leaves out.

* With `oblique = TRUE` a node of any of these trees may also be split on a weighted sum of the monotone numeric features, following the monotone oblique decision trees of Al Sadawi and Feelders (2024). The weights come from a least squares fit, and for a classification tree also from a logistic regression or a proportional odds model.

* `quantileOptions()`, `pruneOptions()` and `obliqueOptions()` hold the further choices for the arguments `quantiles`, `prune` and `oblique`.

* The help page `?treeTypes` describes the three types of trees, their default settings with the reasons for them, and the alternatives.

* The steps are also available one by one. `classificationTree()` and `regressionTree()` grow a tree, `pruneSequence()`, `pruneTree()` and `selectTree()` prune it and select its size, and `relabel()` and `ict()` make it monotone.

* Every tree can be printed, plotted and used for prediction. `plotPartition()` draws a tree on two features as a partition of the plane.

* `leafOrder()` and `monotoneViolations()` show the order on the leaves and the pairs of leaves that violate it. `isotonicRegression()` makes the exact solver behind the relabelling of regression trees for the mean available for other values.
