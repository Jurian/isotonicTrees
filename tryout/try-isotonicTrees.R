# Kennismaken met het R-pakket isotonicTrees
#
# Dit script installeert het pakket vanaf GitHub en laat de belangrijkste
# functies zien. Het is bedoeld om stap voor stap te draaien, bijvoorbeeld in
# RStudio met Ctrl+Enter, zodat je bij elke stap de output en de plots kunt
# bekijken. Het hele script in een keer draaien kan ook en duurt minder dan
# een minuut, de installatie niet meegerekend.
#
# Opmerkingen, bugs en wensen zijn zeer welkom, het liefst met de code
# waarmee je ze tegenkwam.


# ---------------------------------------------------------------------------
# 1. Installatie
# ---------------------------------------------------------------------------

# Het pakket bevat C++-code die bij de installatie wordt gecompileerd. Op
# Windows is daarvoor Rtools nodig (https://cran.r-project.org/bin/windows/Rtools/),
# op macOS de command line tools van Xcode (in een terminal:
# xcode-select --install). Op Linux volstaat een gewone C++-compiler.
#
# MASS, rpart en quadprog zijn alleen nodig voor dit script en voor de tests.

if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
remotes::install_github("Jurian/isotonicTrees")
for (package in c("MASS", "rpart", "quadprog")) {
  if (!requireNamespace(package, quietly = TRUE)) install.packages(package)
}

library(isotonicTrees)


# ---------------------------------------------------------------------------
# 2. Een eerste tree
# ---------------------------------------------------------------------------

# isotonicTree() doet alles in een aanroep: growing, ICT en de keuze van de
# tree size met cost-complexity pruning en cross-validation. Het accepteert
# een formule of een data frame met een factor. De volgorde van de levels van
# de response is de volgorde van de klassen. Numerieke, integer en logische
# features en ordered factors zijn standaard monotoon stijgend.

volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
data <- data.frame(trees[c("Girth", "Height")], volume = volume)

set.seed(1)
tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)

# De print toont de node table, het aantal violating leaf pairs, welke leaves
# gerelabeld zijn, wat ICT heeft gemerged en welke alpha cross-validation
# koos.
tree

predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
# Met type = "node" krijg je het nummer van de leaf waarin elke rij valt
predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)), type = "node")

# Drie plots: de tree, de partitie van de twee features met de data erin, en
# de cross-validated error langs de pruning sequence.
plot(tree)
plot(tree, type = "partition", X = data, y = data$volume)
plot(tree, type = "pruning")


# ---------------------------------------------------------------------------
# 3. De stappen van ICT een voor een
# ---------------------------------------------------------------------------

# Elke stap van isotonicTree() is ook een losse functie. Gesimuleerde data
# met ruis geven een grown tree met violations.

set.seed(1)
X <- data.frame(a = runif(200), b = runif(200))
y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))

grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
grown

monotoneViolations(grown)
plot(grown, type = "partition", X = X, y = y)

# Alleen relabelen
relabelled <- relabel(grown)
monotoneViolations(relabelled)

# Relabelen en siblings mergen: de volledige ICT-stap
monotone <- ict(grown)
monotone
plot(monotone)

# De pruning sequence van de grown tree, en een tree daaruit bij een alpha
sequence <- pruneSequence(grown)
sequence
pruneTree(sequence, sequence$steps$alpha[3])

# Selectie met cross-validation. Elke tree in de folds wordt eerst met ICT
# monotoon gemaakt voordat de error wordt bepaald. se = 1 geeft de
# one-standard-error rule.
set.seed(2)
selected <- selectTree(sequence, X, y, prune = pruneOptions(folds = 10))
selected
plot(selected, type = "pruning")
set.seed(2)
selectTree(sequence, X, y, prune = pruneOptions(folds = 10, se = 1))


# ---------------------------------------------------------------------------
# 4. Boston Housing, zoals in sectie 5.2 van het artikel
# ---------------------------------------------------------------------------

# medv in vier kwartielen, features met een negatieve correlatie gespiegeld.
# Daarna een random split in twee derde training en een derde test, met de
# test error van ICT naast die van rpart. Een enkele split geeft alleen een
# ruwe vergelijking: met een andere seed kan het verschil flink anders
# uitvallen, in beide richtingen.

boston <- MASS::Boston
quartile <- cut(boston$medv, quantile(boston$medv, 0:4 / 4), include.lowest = TRUE,
                labels = c("q1", "q2", "q3", "q4"))
features <- boston[names(boston) != "medv"]
for (feature in names(features)) {
  x <- features[[feature]]
  if (cor(x, boston$medv) < 0) features[[feature]] <- max(x) - x + min(x)
}

set.seed(3)
train <- sample(nrow(features), round(2 / 3 * nrow(features)))
bostonTree <- isotonicTree(features[train, ], quartile[train], minLeafSize = 10)
bostonTree

classError <- function(predicted, actual) mean(abs(as.integer(predicted) - as.integer(actual)))
classError(predict(bostonTree, features[-train, ]), quartile[-train])

# rpart, gepruned op de kleinste xerror
library(rpart)
rpartTree <- rpart(quartile ~ ., data = data.frame(features, quartile = quartile)[train, ],
                   control = rpart.control(minbucket = 10, cp = 0))
best <- rpartTree$cptable[which.min(rpartTree$cptable[, "xerror"]), "CP"]
rpartTree <- prune(rpartTree, cp = best)
classError(predict(rpartTree, features[-train, ], type = "class"), quartile[-train])

# ---------------------------------------------------------------------------
# 5. Overige mogelijkheden
# ---------------------------------------------------------------------------

# Alleen een deel van de features monotoon: geef hun namen of een logische
# vector.
isotonicTree(features[train, ], quartile[train], monotone = c("rm", "lstat"), minLeafSize = 10)

# Zonder pruning: de grown tree, monotoon gemaakt met ICT
isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3, prune = "none")

# Factoren. Een ordered factor is monotoon en wordt gesplitst langs de
# volgorde van zijn levels. Een gewone factor valt buiten de monotonicity
# constraint (een melding noemt hem) en wordt gesplitst op een subset van
# zijn levels.
set.seed(4)
n <- 300
size <- factor(sample(c("small", "medium", "large"), n, replace = TRUE),
               levels = c("small", "medium", "large"), ordered = TRUE)
region <- factor(sample(c("north", "east", "south", "west"), n, replace = TRUE))
score <- as.integer(size) + (region %in% c("east", "west")) + rnorm(n, sd = 0.6)
grade <- cut(score, 3, labels = c("low", "mid", "high"))
factorTree <- isotonicTree(data.frame(size, region), grade, minLeafSize = 10)
factorTree

# De split search op een gewone factor is exact. Bij twee klassen gaat dat
# snel via de sortering op de class proportions. Bij meer klassen worden alle
# 2^(m-1) - 1 subsets van de m levels in een node geprobeerd, in Gray-code
# volgorde. Boven 20 levels geeft het pakket vooraf een melding, vanaf 64
# levels een error.
many <- factor(sample(paste0("level", 1:22), n, replace = TRUE))
system.time(isotonicTree(data.frame(size, many), grade, minLeafSize = 10, prune = "none"))

# Een eigen solver voor de isotonic regression: een functie met de argumenten
# values, weights en pairs, die per element een fitted value teruggeeft. Deze
# solver gebruikt quadprog en geeft dezelfde labels als de ingebouwde max-flow
# solver. Elke kolom van de constraint matrix zegt voor een pair dat
# fitted[upper] - fitted[lower] minstens 0 is.
quadraticSolver <- function(values, weights, pairs) {
  n <- length(values)
  constraints <- matrix(0, nrow = n, ncol = nrow(pairs))
  constraints[cbind(pairs[, 1], seq_len(nrow(pairs)))] <- -1
  constraints[cbind(pairs[, 2], seq_len(nrow(pairs)))] <- 1
  quadprog::solve.QP(
    Dmat = diag(weights, nrow = n), dvec = weights * values,
    Amat = constraints, bvec = rep(0, nrow(pairs))
  )$solution
}
ict(grown, solver = quadraticSolver)


# ---------------------------------------------------------------------------
# 6. Verder lezen
# ---------------------------------------------------------------------------

# Elke functie heeft een helppagina met voorbeelden. Een goed begin:
#   ?isotonicTree
#   ?relabel        (relabelen en de eisen aan een eigen solver)
#   ?selectTree     (cross-validation)
#   ?plot.isotonicTree
#
# Keuzes die ik niet in het artikel kon vinden:
#
# Bij het relabelen krijgt elke leaf de kleinste mediaan van zijn gefitte
# class distribution (vergelijking 7): de kleinste klasse j waarvoor de
# gefitte cumulatieve proportie F_j minstens 1/2 is. In de code geldt
# F_j >= 1/2 - 1/(4n). Een exact gefitte F_j is een breuk met een noemer van
# hoogstens n, dus als hij onder 1/2 ligt, dan minstens 1/(2n) eronder. De
# marge verandert dus geen enkel label ten opzichte van het artikel. Hij
# vangt alleen afrondingsfouten van een solver op, zodat bijvoorbeeld
# 0.4999999 voor een exacte 1/2 hetzelfde label geeft.
#
# De tree size wordt gekozen met cost-complexity pruning en cross-validation
# (Breiman et al., 1984), met ICT toegepast op elke tree in de folds.
#
# Growing stopt bij minLeafSize (standaard 7) en wanneer geen split de
# impurity verlaagt.
