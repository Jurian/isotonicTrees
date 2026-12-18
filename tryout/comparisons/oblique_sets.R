# The ten data sets with at least two monotone numeric features, for the
# scripts on oblique trees. Every element of `sets` is a function that returns
# the features X, the response y and which features are monotone. The response
# rises with every monotone feature: a feature with which it falls is mirrored.
# The directions are stated by hand, as effects given the other features. They
# are those of split_criteria.R and split_criteria_more_sets.R, which give the
# reasons, and of oblique_splits.R, which holds its own copy.

load1 <- function(name, package) {
  e <- new.env()
  utils::data(list = name, package = package, envir = e)
  as.data.frame(e[[name]])
}
# Mirrors the features with which the response falls, so that it rises with every monotone feature
mirror <- function(X, columns) { for (column in columns) { x <- as.numeric(X[[column]]); X[[column]] <- max(x) - x + min(x) }; X }
make <- function(d, y, up, down = character(0), free = character(0)) {
  X <- d[c(up, down, free)]
  stopifnot(!anyNA(X), !anyNA(d[[y]]), all(vapply(X[c(up, down)], is.numeric, TRUE)))
  list(X = mirror(X, down), y = as.numeric(d[[y]]), monotone = names(X) %in% c(up, down))
}

sets <- list(
  Boston = function() {
    make(MASS::Boston, "medv", up = c("zn", "chas", "rm", "rad"), down = c("crim", "nox", "dis", "tax", "ptratio", "lstat"),
         free = c("indus", "age", "black"))
  },
  cpus = function() make(MASS::cpus, "perf", up = c("mmin", "mmax", "cach", "chmin", "chmax"), down = "syct"),
  diamonds = function() {
    set.seed(11)
    d <- as.data.frame(ggplot2::diamonds)[sample(nrow(ggplot2::diamonds), 6000), ]
    d[c("cut", "color", "clarity")] <- lapply(d[c("cut", "color", "clarity")], as.numeric)
    make(d, "price", up = c("carat", "cut", "clarity"), down = "color", free = c("depth", "table"))
  },
  Salaries = function() {
    d <- carData::Salaries
    d$rank <- match(d$rank, c("AsstProf", "AssocProf", "Prof"))
    make(d, "salary", up = c("rank", "yrs.since.phd"), free = c("yrs.service", "discipline", "sex"))
  },
  mpg = function() {
    d <- as.data.frame(ggplot2::mpg)
    d[c("class", "drv")] <- lapply(d[c("class", "drv")], factor)
    make(d, "hwy", up = character(0), down = c("displ", "cyl"), free = c("year", "class", "drv"))
  },
  Ames = function() {
    d <- load1("ames", "modeldata")
    d$Overall_Cond <- as.numeric(d$Overall_Cond)
    d$Central_Air <- as.numeric(d$Central_Air == "Y")
    make(d, "Sale_Price", free = c("Bedroom_AbvGr", "Bldg_Type"),
         up = c("Lot_Area", "Gr_Liv_Area", "Total_Bsmt_SF", "Garage_Area", "Full_Bath", "Half_Bath", "Bsmt_Full_Bath",
                "Fireplaces", "Year_Built", "Year_Remod_Add", "Overall_Cond", "Central_Air"))
  },
  Concrete = function() {
    make(unique(load1("concrete", "modeldata")), "compressive_strength",
         up = c("cement", "blast_furnace_slag", "superplasticizer", "age"), down = "water",
         free = c("fly_ash", "coarse_aggregate", "fine_aggregate"))
  },
  Windsor = function() {
    d <- load1("HousePrices", "AER")
    yesNo <- names(d)[vapply(d, is.factor, TRUE)]
    d[yesNo] <- lapply(d[yesNo], function(x) as.numeric(x == "yes"))
    make(d, "price", up = setdiff(names(d), "price"))
  },
  Auto = function() {
    d <- load1("Auto", "ISLR2")
    d$origin <- factor(d$origin)
    make(d, "mpg", up = "year", down = c("weight", "horsepower", "displacement"), free = c("cylinders", "acceleration", "origin"))
  },
  Hitters = function() {
    d <- load1("Hitters", "ISLR2")
    make(d[!is.na(d$Salary), ], "Salary",
         up = c("Hits", "HmRun", "Runs", "RBI", "Walks", "CHits", "CHmRun", "CRuns", "CRBI", "CWalks"),
         free = c("AtBat", "CAtBat", "Years", "PutOuts", "Assists", "Errors", "League", "Division", "NewLeague"))
  }
)
