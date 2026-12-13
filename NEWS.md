# isotonicTrees 0.0.0.9000

This is the first release of the package. It implements the Isotonic Classification Trees (ICT) algorithm of van de Kamp, Feelders and Barile (2009) for classification problems with ordered class labels in which the label is monotone in some or all of the features. It also carries the steps of the algorithm over to regression trees for a numeric response.

* `isotonicTree()` grows a classification tree with the impurity measure of the paper, makes its leaf labels monotone by isotonic regression, and merges sibling leaves that end up with the same label. By default the size of the tree is chosen by cost-complexity pruning with cross-validation. The function accepts a data frame of features with the response or a formula, and it treats numeric, integer, logical and ordered features as monotone unless told otherwise.

* A numeric response gives a regression tree. It is grown, pruned and selected on the squared error, and it is made monotone by an isotonic regression of its leaf means, weighted by the sizes of the leaves. Sibling leaves that receive the same value are merged. The argument `type` of `isotonicTree()` states the kind of tree explicitly.

* The steps are also available one by one. `classificationTree()` and `regressionTree()` grow a tree, `relabel()` and `ict()` make it monotone, and `pruneSequence()`, `pruneTree()` and `selectTree()` compute, cut and select the pruning sequence.

* `predict()`, `print()` and `plot()` methods work on every tree. The plot can show the tree, the partition of two numeric features, or the cross-validated pruning sequence.

* The isotonic regression behind the relabelling is solved exactly by a maximum-flow algorithm. Another solver can be supplied as a function, and the examples of `isotonicRegression()` show one written in R with the quadprog package.

* A tree keeps only the pairs of the order on its leaves that do not follow from two other pairs, and the isotonic regression works on those. The result is the same as with all pairs, with far less time and memory on a large tree. `leafOrder()` and `monotoneViolations()` still report all pairs, which they compute from the bounds of the leaves, and `leafOrder(tree, reduced = TRUE)` shows the pairs that the tree keeps.

* `ict()` has a `method` argument for classification trees. With the default `"direct"` the leaves are relabelled once and a pruned node keeps the label of its children, which takes one isotonic regression per class threshold. With `"original"` the algorithm runs as published, with one relabelling per round. The two give the same tree in most cases, and the direct method never has the higher error on the training data. `isotonicTree()` and `selectTree()` pass the choice on as `ictMethod`. Regression trees are always handled directly.

* `isotonicTree()` gives hints for input that is valid and probably not what was meant, such as a numeric response that looks like class labels or a plain factor among the features. All hints of a call come as one message of class `isotonicTreesHint`, and `options(isotonicTrees.hints = FALSE)` switches them off.
