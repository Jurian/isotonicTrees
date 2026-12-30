# isotonicTrees

  <!-- badges: start -->
  [![R-CMD-check](https://github.com/Jurian/isotonicTrees/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/Jurian/isotonicTrees/actions/workflows/R-CMD-check.yaml)
  <!-- badges: end -->

This package grows classification and regression trees whose predictions
never decrease when a monotone feature increases. For classification it
implements the isotonic classification tree (ICT) algorithm of
van de Kamp, Feelders and Barile (2009),
[doi:10.1007/978-3-642-03915-7_35](https://doi.org/10.1007/978-3-642-03915-7_35).
ICT is meant for classification problems with ordered class labels, such as
low, medium and high, in which the label is expected to increase with some or
all of the features. The algorithm grows a classification tree, selects its
size from the cost-complexity pruning sequence, and then relabels and prunes
its leaves until the predicted label never decreases when a monotone feature
increases. Among all monotone relabellings of the leaves,
the one ICT chooses has the lowest absolute error on the training data.

The package carries the same steps over to a numeric response. A regression
tree is grown on the squared error, and its leaves are relabelled by an
isotonic regression of their means, weighted by their sizes, which is the
monotone set of leaf values with the lowest squared error on the training
data. Sibling leaves that receive the same value are merged. The regression
variant is an extension by the author of this package and is not part of the
paper.

## Installation

The released version can be installed from CRAN:

```r
install.packages("isotonicTrees")
```

The development version can be installed from GitHub with a working C++
toolchain (Rtools on Windows):

```r
# install.packages("remotes")
remotes::install_github("Jurian/isotonicTrees")
```

## Example

The volume of a tree increases with its girth and its height, so both
features of the `trees` data set are monotone:

```r
library(isotonicTrees)

volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
data <- data.frame(trees[c("Girth", "Height")], volume = volume)
set.seed(1)
tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)

tree
plot(tree)
plot(tree, type = "partition", X = data, y = data$volume)
predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
```

A factor as response gives a classification tree, and a numeric response
gives a regression tree. The volume itself can therefore be modelled with the
same call:

```r
set.seed(1)
volumeTree <- isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 3)

volumeTree
plot(volumeTree)
plot(volumeTree, type = "partition", X = trees, y = trees$Volume)
predict(volumeTree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
```

A regression tree can also predict quantiles of the response in the place of
its mean. With `quantiles = c(0.1, 0.5, 0.9)` every leaf holds the median and
an interval that is meant to hold 80 percent of new responses:

```r
set.seed(1)
quantileTree <- isotonicTree(Volume ~ Girth + Height, data = trees, minLeafSize = 5,
                             quantiles = c(0.1, 0.5, 0.9))

quantileTree
plot(quantileTree)
predict(quantileTree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)), type = "quantile")
```

Every level is monotone in the monotone features and the levels never cross.
Given the leaves of the tree, the quantiles of each level have the lowest
pinball loss on the training data among all monotone choices. The quantiles
of small leaves lie too close together for new data, so a tree whose size is
selected by cross-validation moves every level by what the left-out rows
show. In our comparisons on seven data sets the interval from the lowest to
the highest level then held between 79 and 85 percent of the left-out
responses where the levels say 80. The help page `?treeTypes` describes the
calibration, the choice of the split criterion and the use of a transformed
response.

That page describes all three types of trees of the package, for classes, for
the mean and for quantiles: what each of them does, its default settings with
the reasons for them, and the other settings that are supported.

The argument `type` states the kind of tree explicitly. A numeric response
that holds only a few whole numbers, such as a 0/1 outcome, gives a
regression tree together with a message that explains how to obtain a
classification tree.

By default the size of the tree is selected by 10-fold cross-validation, which
splits the rows at random, so `set.seed()` makes the result reproducible.
With `prune = "none"` the grown tree is made monotone without selecting its
size. By default every feature that has an order is treated as monotone. Plain
factors are left out of the constraint, and a factor of class `ordered` is
monotone in the order of its levels. The argument `monotone` names the
monotone features explicitly. The steps of ICT are also available on their
own: `classificationTree()` and `regressionTree()` grow a tree,
`pruneSequence()` and `pruneTree()`
give its cost-complexity pruning sequence and the trees in it, `selectTree()`
selects one by cross-validation, `relabel()` relabels the leaves of a tree,
and `ict()` relabels and prunes them. The arguments `quantiles` and `prune`
of `isotonicTree()` take a plain value for the common case and the result of
`quantileOptions()` or `pruneOptions()` for the further choices, such as the
number of parts of the cross-validation in
`prune = pruneOptions(folds = 5)`. A tree can also be selected on a
separate validation set, as in the paper, by predicting that set with the
ICT version of every tree of the sequence.

With `oblique = TRUE` a node may also be split on a weighted sum of the
monotone numeric features, such as `Girth + 0.05 * Height < 17`. This works
for classification trees, for trees that predict the mean and for trees that
predict quantiles, and the result is monotone like any other tree of the
package. The method follows the monotone oblique decision trees of Al Sadawi
and Feelders (2024). A classification tree also tries the weights of a
proportional odds model, which is logistic regression for two classes, and
`obliqueOptions()` can choose one of the two methods. In our comparisons on
ten data sets these trees had a lower error on new rows on average, with no
gain on the two data sets that have only two monotone numeric features. The
help page of `isotonicTree()` describes the details.

A classification tree is made monotone by the direct method by default: a
single relabelling, in which a pruned node keeps the label that its two
children share. The resulting tree has the lowest absolute error on the
training data of all monotone relabellings of the tree. With
`ict = "original"` the algorithm runs as published, relabelling the leaves
once per round, which takes about twice as long in the default
cross-validation. The two methods give the same tree in most cases. When they
differ, the tree of the original algorithm is smaller and its error on the training data is
the same or higher. Regression trees are always handled by the direct method.

## Current state

The package grows classification trees with the split criterion of the paper,
the Gini index combined with absolute error, selects their size by
cross-validation over the cost-complexity pruning sequence, and runs the
complete ICT algorithm of the paper, including relabelling, pruning of
sibling leaves with the same label, and partial monotonicity. Regression
trees go through the same steps with the squared error throughout, or with
the pinball loss when they predict quantiles. Trees of
both kinds can have oblique splits, and they can be printed, plotted and used
for prediction.

I thank [Ad Feelders](https://orcid.org/0000-0003-4525-1949) for explaining
the algorithm to me.
