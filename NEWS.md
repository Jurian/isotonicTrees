# isotonicTrees 0.0.0.9000

This is the first release of the package. It implements the Isotonic Classification Trees (ICT) algorithm of van de Kamp, Feelders and Barile (2009) for classification problems with ordered class labels in which the label is monotone in some or all of the features.

* `isotonicTree()` grows a classification tree with the impurity measure of the paper, makes its leaf labels monotone by isotonic regression, and merges sibling leaves that end up with the same label. By default the size of the tree is then chosen by cost-complexity pruning with cross-validation. The function accepts a data frame with a factor of labels or a formula, and it treats numeric, integer, logical and ordered features as monotone unless told otherwise.

* The steps are also available one by one. `classificationTree()` grows a tree, `relabel()` and `ict()` make it monotone, and `pruneSequence()`, `pruneTree()` and `selectTree()` compute, cut and select the pruning sequence.

* `predict()`, `print()` and `plot()` methods work on every tree. The plot can show the tree, the partition of two numeric features, or the cross-validated pruning sequence.

* The isotonic regression behind the relabelling is solved exactly by a maximum-flow algorithm. Another solver can be supplied as a function, and `isotonicRegressionQP()` shows one written in R with the quadprog package.

* `ict()` has a `method` argument for classification trees. The default `"loop"` is the algorithm of the paper. With `"direct"` the leaves are relabelled once and a pruned node keeps the label of its children, which takes one isotonic regression per class threshold where the loop takes one per round. `isotonicTree()` and `selectTree()` pass the choice on as `ictMethod`. Regression trees are always handled directly.

* `isotonicTree()` gives hints for input that is valid and probably not what was meant, such as a numeric response that looks like class labels or a factor response whose classes are in alphabetical order. All hints of a call come as one message of class `isotonicTreesHint`, and `options(isotonicTrees.hints = FALSE)` switches them off.
