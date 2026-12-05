# isotonicTrees

  <!-- badges: start -->
  [![R-CMD-check](https://github.com/Jurian/isotonicTrees/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/Jurian/isotonicTrees/actions/workflows/R-CMD-check.yaml)
  <!-- badges: end -->

This package implements the isotonic classification tree (ICT) algorithm of
van de Kamp, Feelders and Barile (2009),
[doi:10.1007/978-3-642-03915-7_35](https://doi.org/10.1007/978-3-642-03915-7_35).
ICT is meant for classification problems with ordered class labels, such as
low, medium and high, in which the label is expected to increase with some or
all of the features. The algorithm grows a classification tree and then
relabels and prunes its leaves until the predicted label never decreases when
a monotone feature increases. Among all monotone relabellings of the leaves,
the one ICT chooses has the lowest absolute error on the training data.

## Installation

The package is not on CRAN. It can be installed from GitHub with a working
C++ toolchain (Rtools on Windows):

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
tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)

tree
plot(tree)
plot(tree, type = "partition", X = data, y = data$volume)
predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
```

By default every feature that has an order is treated as monotone. Plain
factors are left out of the constraint, and a factor of class `ordered` is
monotone in the order of its levels. The argument `monotone` names the
monotone features explicitly. The steps of ICT are also available on their
own: `classificationTree()` grows a tree, `relabel()` relabels its leaves, and
`ict()` relabels and prunes them.

## Current state

The package grows trees with the split criterion of the paper, the Gini index
combined with absolute error, and runs the complete ICT algorithm of the
paper, including relabelling, pruning of sibling leaves with the same label,
and partial monotonicity. Trees can be printed, plotted and used for
prediction. The cost-complexity pruning sequence that the paper uses to select
the size of a tree has not been implemented yet, so a tree is currently grown
until `minLeafSize` stops it. The package is work in progress and its
interface may still change.

I thank [Ad Feelders](https://orcid.org/0000-0003-4525-1949) for explaining
the algorithm to me.
