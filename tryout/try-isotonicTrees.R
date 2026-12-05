# Kennismaken met het R-pakket isotonicTrees
#
# Dit script installeert het pakket vanaf GitHub en laat de belangrijkste
# functies zien. Het is bedoeld om stap voor stap te draaien, bijvoorbeeld in
# RStudio met Ctrl+Enter, zodat je bij elke stap de uitvoer en de figuren kunt
# bekijken. Het hele script in een keer draaien kan ook en duurt minder dan
# een minuut, de installatie niet meegerekend.
#
# Het pakket implementeert het ICT-algoritme uit van de Kamp, Feelders en
# Barile (2009). Opmerkingen, fouten en wensen zijn zeer welkom, het liefst
# met de code waarmee je ze tegenkwam.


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
# 2. Een eerste boom
# ---------------------------------------------------------------------------

# isotonicTree() doet alles in een aanroep: het laat een classificatieboom
# groeien, maakt de labels van de bladeren monotoon en kiest de grootte van
# de boom met kruisvalidatie. Het werkt met een formule, zoals lm() en
# rpart(), of met een data frame en een factor.
#
# De klassen zijn de levels van de responsfactor, in die volgorde. Kenmerken
# die een ordening hebben (numeriek, integer, logisch en ordered factors)
# worden standaard als monotoon stijgend behandeld.

# Het volume van een boom neemt toe met de omtrek en de hoogte
volume <- cut(trees$Volume, c(0, 20, 30, 80), labels = c("small", "medium", "large"))
data <- data.frame(trees[c("Girth", "Height")], volume = volume)

set.seed(1)
tree <- isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3)

# De print laat de knopentabel zien, het aantal schendingen van de
# monotonie (na ICT altijd 0), welke bladeren een ander label kregen, wat
# de ICT-stap heeft samengevoegd en welke alpha de kruisvalidatie koos.
tree

predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)))
# Met type = "node" krijg je het nummer van het blad waarin elke rij valt
predict(tree, data.frame(Girth = c(9, 14, 18), Height = c(70, 80, 80)), type = "node")

# Drie figuren: de boom zelf, de partitie van de twee kenmerken met de data
# erin, en de kruisgevalideerde fout langs de snoeireeks.
plot(tree)
plot(tree, type = "partition", X = data, y = data$volume)
plot(tree, type = "pruning")


# ---------------------------------------------------------------------------
# 3. De stappen van ICT een voor een
# ---------------------------------------------------------------------------

# Elke stap van isotonicTree() is ook een losse functie. Daarmee kun je
# bekijken wat er onderweg gebeurt. Gesimuleerde data met ruis geven een
# gegroeide boom die de monotonie schendt.

set.seed(1)
X <- data.frame(a = runif(200), b = runif(200))
y <- cut(X$a + X$b + rnorm(200, sd = 0.5), 4, labels = c("c1", "c2", "c3", "c4"))

# Groeien, met het onzuiverheidsmaat uit het artikel. Er is geen
# monotonie-eis tijdens het groeien.
grown <- classificationTree(X, y, monotoneCols = c(TRUE, TRUE), minLeafSize = 8)
grown

# De paren bladeren waarvan de labels de monotonie schenden
monotoneViolations(grown)
plot(grown, type = "partition", X = X, y = y)

# Herlabelen met isotone regressie, zoals in sectie 4 van het artikel
relabelled <- relabel(grown)
monotoneViolations(relabelled)

# Herlabelen plus het samenvoegen van broers met hetzelfde label: de
# volledige ICT-stap
monotone <- ict(grown)
monotone
plot(monotone)

# Cost-complexity pruning (Breiman et al., 1984) op de gegroeide boom. Elke
# boom uit de reeks wordt bij het selecteren eerst met ICT monotoon gemaakt.
sequence <- pruneSequence(grown)
sequence
pruneTree(sequence, sequence$steps$alpha[3])

# Selectie met tienvoudige kruisvalidatie. Met se = 1 geldt de
# een-standaardfout-regel en krijg je meestal een kleinere boom.
set.seed(2)
selected <- selectTree(sequence, X, y, folds = 10)
selected
plot(selected, type = "pruning")
set.seed(2)
selectTree(sequence, X, y, folds = 10, se = 1)


# ---------------------------------------------------------------------------
# 4. Boston Housing, zoals in sectie 5.2 van het artikel
# ---------------------------------------------------------------------------

# De respons medv is in vier klassen van ongeveer gelijke grootte gedeeld. Een
# kenmerk met een negatieve correlatie met medv is gespiegeld, zodat alle
# kenmerken monotoon stijgend zijn. Daarna een willekeurige verdeling in twee
# derde training en een derde test, met de testfout van de ICT-boom naast die
# van rpart. Een enkele verdeling geeft alleen een ruwe vergelijking: met een
# andere seed kan het verschil flink anders uitvallen, in beide richtingen.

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

# De fout zoals in het artikel: de gemiddelde absolute afstand tussen het
# voorspelde en het werkelijke klassenummer
classError <- function(predicted, actual) mean(abs(as.integer(predicted) - as.integer(actual)))
classError(predict(bostonTree, features[-train, ]), quartile[-train])

# Ter vergelijking: rpart, gesnoeid op de kleinste kruisgevalideerde fout. Die
# boom is niet monotoon.
library(rpart)
rpartTree <- rpart(quartile ~ ., data = data.frame(features, quartile = quartile)[train, ],
                   control = rpart.control(minbucket = 10, cp = 0))
best <- rpartTree$cptable[which.min(rpartTree$cptable[, "xerror"]), "CP"]
rpartTree <- prune(rpartTree, cp = best)
classError(predict(rpartTree, features[-train, ], type = "class"), quartile[-train])


# ---------------------------------------------------------------------------
# 5. Overige mogelijkheden
# ---------------------------------------------------------------------------

# Alleen een deel van de kenmerken monotoon: geef hun namen (of een logische
# vector). De overige kenmerken mogen in elke richting werken.
isotonicTree(features[train, ], quartile[train], monotone = c("rm", "lstat"), minLeafSize = 10)

# Zonder snoeien: de gegroeide boom, monotoon gemaakt met ICT
isotonicTree(volume ~ Girth + Height, data = data, minLeafSize = 3, prune = "none")

# Factoren. Een ordered factor is monotoon en wordt gesplitst langs de
# ordening van zijn levels. Een gewone factor heeft geen ordening; hij doet
# niet mee in de monotonie-eis (een melding noemt hem) en wordt gesplitst op
# een deelverzameling van zijn levels. Die zoektocht is exact.
set.seed(4)
n <- 300
size <- factor(sample(c("small", "medium", "large"), n, replace = TRUE),
               levels = c("small", "medium", "large"), ordered = TRUE)
region <- factor(sample(c("north", "east", "south", "west"), n, replace = TRUE))
score <- as.integer(size) + (region %in% c("east", "west")) + rnorm(n, sd = 0.6)
grade <- cut(score, 3, labels = c("low", "mid", "high"))
factorTree <- isotonicTree(data.frame(size, region), grade, minLeafSize = 10)
factorTree

# Met meer dan twee klassen probeert de zoektocht alle 2^(m-1) - 1
# deelverzamelingen van de m levels, dus de rekentijd verdubbelt met elk
# level. Boven 20 levels waarschuwt een melding vooraf. Vanaf 64 levels is
# het niet uit te voeren en volgt een foutmelding.
many <- factor(sample(paste0("level", 1:22), n, replace = TRUE))
system.time(isotonicTree(data.frame(size, many), grade, minLeafSize = 10, prune = "none"))

# Een eigen solver voor de isotone regressie. Een functie met de argumenten
# values, weights en pairs kan de ingebouwde max-flow-solver vervangen.
# isotonicRegressionQP() doet hetzelfde met quadprog en geeft dezelfde labels.
ict(grown, solver = isotonicRegressionQP)


# ---------------------------------------------------------------------------
# 6. Verder lezen
# ---------------------------------------------------------------------------

# De helppagina's beschrijven elke functie, met voorbeelden. Een goed begin:
#   ?isotonicTree
#   ?relabel        (het herlabelen en de eisen aan een eigen solver)
#   ?selectTree     (de kruisvalidatie)
#   ?plot.isotonicTree
#
# Een paar punten waarop het pakket keuzes maakt die het artikel open laat
# of anders doet:
#
# Bij het herlabelen vergelijkt het pakket de gefitte kansen met een half
# met een marge van 1 / (4n). Exacte kansen liggen nooit binnen die marge,
# dus de labels zijn die van het artikel, terwijl afrondingsfouten van een
# solver het label niet kunnen laten omslaan.
#
# De grootte van de boom wordt gekozen met cost-complexity pruning en
# kruisvalidatie, zoals in Breiman et al. (1984), waarbij elke boom eerst
# met ICT monotoon wordt gemaakt. De fout is de gemiddelde absolute afstand
# tussen klassen, zoals in het artikel.
#
# Het groeien stopt bij een minimale bladgrootte (minLeafSize, standaard 7)
# en wanneer geen splitsing de onzuiverheid verlaagt.
