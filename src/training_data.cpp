// training_data.cpp
//
// Reads and checks the data and the settings that a tree is grown from, as
// training_data.h describes, and computes the ascending row order of every
// ordered column, so that the split search can walk a column without sorting
// it again. Unordered factors and logical columns have no such order.

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "training_data.h"
#include "quantile_tree.h"

bool isPlainNumber(const SEXP x) {
  return (TYPEOF(x) == REALSXP || TYPEOF(x) == INTSXP) && !Rf_isObject(x);
}

// The names of the methods in R
static const std::vector<std::pair<std::string, ObliqueMethod>> OBLIQUE_METHODS = {
  {"both", ObliqueMethod::BOTH}, {"leastSquares", ObliqueMethod::LEAST_SQUARES}, {"logistic", ObliqueMethod::LOGISTIC}
};

/**
 * @brief Read the choice of oblique splits.
 *
 * @param oblique The argument `oblique` as it was passed from R.
 * @param settings Receives the number of rows per feature, 0 when no oblique split is to be tried, and the method.
 */
static void readOblique(const Rcpp::RObject &oblique, GrowSettings &settings) {
  // The number of rows per feature that TRUE stands for
  const double usualRows = 5.0;

  if (oblique.isNULL()) return;
  if (TYPEOF(oblique) == LGLSXP && Rf_xlength(oblique) == 1 && Rf_asLogical(oblique) != NA_LOGICAL) {
    if (Rf_asLogical(oblique)) settings.obliqueRowsPerFeature = usualRows;
    return;
  }
  if (!Rf_inherits(oblique, "obliqueOptions")) {
    Rcpp::stop("oblique must be TRUE, FALSE or the result of obliqueOptions().");
  }

  // obliqueOptions() has checked its contents
  const Rcpp::List options(oblique);
  settings.obliqueRowsPerFeature = Rcpp::as<double>(options["rowsPerFeature"]);
  const std::string chosen = Rcpp::as<std::string>(options["method"]);
  for (const auto &method : OBLIQUE_METHODS) {
    if (method.first == chosen) settings.obliqueMethod = method.second;
  }
}

void settleObliqueMethod(GrowSettings &settings) {
  if (settings.obliqueRowsPerFeature > 0.0 && settings.obliqueMethod == ObliqueMethod::LOGISTIC) {
    Rcpp::stop("The method \"logistic\" of obliqueOptions() needs a factor as the response. Use \"leastSquares\" for a numeric response.");
  }
  settings.obliqueMethod = ObliqueMethod::LEAST_SQUARES;
}

Rcpp::List obliqueOptionsOf(const GrowSettings &settings) {
  Rcpp::List options;
  for (const auto &method : OBLIQUE_METHODS) {
    if (method.second == settings.obliqueMethod) options["method"] = method.first;
  }
  options["rowsPerFeature"] = settings.obliqueRowsPerFeature;
  options.attr("class") = "obliqueOptions";
  return options;
}

GrowSettings readSettings(
    const double minLeafSize,
    const Rcpp::RObject &maxDepth,
    const double minImprovement,
    const Rcpp::RObject &quantiles,
    const std::string &criterion,
    const Rcpp::RObject &oblique) {

  GrowSettings settings;

  if (!R_FINITE(minLeafSize) || minLeafSize < 1 || minLeafSize > INT_MAX || minLeafSize != std::floor(minLeafSize)) {
    Rcpp::stop("minLeafSize must be a whole number of at least 1.");
  }
  settings.minLeafSize = static_cast<size_t>(minLeafSize);

  // NULL and infinity set no limit
  if (!maxDepth.isNULL()) {
    const double depth = isPlainNumber(maxDepth) && Rf_xlength(maxDepth) == 1 ? Rcpp::as<double>(maxDepth) : NA_REAL;
    const bool whole = R_FINITE(depth) && depth == std::floor(depth);
    if (ISNAN(depth) || depth < 0 || (!whole && depth != R_PosInf)) {
      Rcpp::stop("maxDepth must be NULL, a whole number of at least 0, or Inf.");
    }
    settings.maxDepth = depth;
  }

  if (!R_FINITE(minImprovement) || minImprovement < 0 || minImprovement > 1) {
    Rcpp::stop("minImprovement must be a number from 0 to 1.");
  }
  settings.minImprovement = minImprovement;

  settings.percents = quantilesPercents(quantiles);
  settings.pinballSplits = pinballCriterion(criterion, settings.percents);
  readOblique(oblique, settings);
  return settings;
}

// The row indices of a column in ascending order. The sort is stable, so rows
// with the same value keep the sequence of the data.
template <typename Column>
static std::vector<size_t> sortIndex(const Column &x) {
  std::vector<size_t> index(x.length());
  std::iota(index.begin(), index.end(), 0);
  std::stable_sort(index.begin(), index.end(), [&x](size_t i1, size_t i2) { return x[i1] < x[i2]; });
  return index;
}

SortedColumns::SortedColumns(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols)
  : columnOrderings(X.ncol()), columnRanks(X.ncol()) {

  for (size_t i = 0; i < this->columnOrderings.size(); i++) {
    const SEXP column = X[i];
    std::vector<size_t> &ordering = this->columnOrderings[i];

    if (TYPEOF(column) == REALSXP) {
      ordering = sortIndex(Rcpp::NumericVector(column));
    } else if (TYPEOF(column) == INTSXP && (!Rf_isFactor(column) || monotoneCols[i])) {
      // Integer columns and ordinal factors
      ordering = sortIndex(Rcpp::IntegerVector(column));
    }

    this->columnRanks[i].resize(ordering.size());
    for (size_t k = 0; k < ordering.size(); k++) {
      this->columnRanks[i][ordering[k]] = k;
    }
  }
}

// The end of a message about missing values: the number of rows and what to
// do. na.omit() keeps infinite values, so it is only advised when all values
// that cannot be used are missing.
static std::string affectedRows(const R_xlen_t affected, const R_xlen_t nRows, const bool allMissing) {
  const std::string rows = std::to_string(affected) + " of " + std::to_string(nRows) + " rows. ";
  if (!allMissing) return rows + "Remove or correct those rows first.";
  return rows + "Remove those rows first, for example with na.omit() on a data frame that holds both the features and the response.";
}

// Stops when a feature cannot be used to grow a tree
static void checkFeatures(const Rcpp::DataFrame &X) {

  const R_xlen_t nFeatures = X.ncol();
  if (nFeatures == 0) return;
  const Rcpp::CharacterVector colNames = X.names();

  // The node table and the prediction find a feature by its name
  std::set<std::string> seen;
  for (R_xlen_t i = 0; i < nFeatures; i++) {
    const std::string name = Rcpp::as<std::string>(colNames[i]);
    if (!seen.insert(name).second) {
      Rcpp::stop("Every feature needs a name of its own, but '" + name + "' occurs more than once.");
    }
  }

  for (R_xlen_t i = 0; i < nFeatures; i++) {
    const SEXP column = X[i];
    const std::string name = "Feature '" + Rcpp::as<std::string>(colNames[i]) + "'";
    const int type = TYPEOF(column);
    const bool isFactor = Rf_isFactor(column);

    if (type != REALSXP && type != INTSXP && type != LGLSXP) {
      Rcpp::stop(name + " must be numeric, integer, logical or a factor. Convert a character column with factor().");
    }
    if (!isFactor && Rf_isObject(column)) {
      Rcpp::stop(name + " has a class that is not supported, such as a date. Convert it with as.numeric().");
    }

    const R_xlen_t n = Rf_xlength(column);
    R_xlen_t missing = 0;

    if (type == REALSXP) {
      const double* values = REAL(column);
      for (R_xlen_t row = 0; row < n; row++) {
        if (ISNAN(values[row])) missing++;
      }
    } else if (type == INTSXP) {
      const int* values = INTEGER(column);
      const int nLevels = isFactor ? Rf_length(Rf_getAttrib(column, R_LevelsSymbol)) : 0;
      for (R_xlen_t row = 0; row < n; row++) {
        if (values[row] == NA_INTEGER) {
          missing++;
        } else if (isFactor && (values[row] < 1 || values[row] > nLevels)) {
          Rcpp::stop(name + " is a factor with a level code outside its levels.");
        }
      }
    } else {
      const int* values = LOGICAL(column);
      for (R_xlen_t row = 0; row < n; row++) {
        if (values[row] == NA_LOGICAL) missing++;
      }
    }

    if (missing > 0) {
      Rcpp::stop(name + " has missing values, which are not supported, in " + affectedRows(missing, n, true));
    }
  }
}

// Stops when an unordered factor has too many levels for the split search
static void checkFactorLevels(const Rcpp::DataFrame &X, const Rcpp::LogicalVector &monotoneCols, const size_t nClasses) {

  const size_t nFeatures = X.ncol();

  // With more than two classes, a split on an unordered factor tries every
  // subset of the levels in the node, counted with a 64-bit number. A node
  // never holds more levels than the data, so a factor with 64 or more levels
  // in the data is refused here, before any node is split. With one or two
  // classes the subsets are never enumerated: a node of one class has no
  // impurity and is not searched, and two classes take the sorted shortcut.
  if (nClasses > 2) {
    for (size_t j = 0; j < nFeatures; j++) {
      if (!Rf_isFactor(X[j]) || monotoneCols[j]) continue;
      const Rcpp::IntegerVector column = X[j];
      const Rcpp::CharacterVector levels = column.attr("levels");
      std::vector<bool> seen(levels.length(), false);
      size_t present = 0;
      for (const int code : column) {
        if (code != NA_INTEGER && !seen[code - 1]) {
          seen[code - 1] = true;
          present++;
        }
      }
      if (present >= 64) {
        const Rcpp::CharacterVector names = X.names();
        Rcpp::stop("The unordered factor '" + Rcpp::as<std::string>(names[j]) + "' has " + std::to_string(present) +
                   " levels. With more than two classes a split on it tries every subset of its levels, which " +
                   "cannot be done for 64 or more levels. Convert it with ordered() if its levels have an order, " +
                   "or group its levels into fewer.");
      }
    }
  }
}

TrainingData::TrainingData(const Rcpp::DataFrame &X, const Rcpp::RObject &y, const Rcpp::LogicalVector &monotoneCols)
  : X(X), monotoneCols(monotoneCols), regression(isPlainNumber(y)) {

  if (!Rf_isFactor(y) && !this->regression) {
    Rcpp::stop("y must be a factor or a numeric or integer vector.");
  }
  if (Rf_xlength(y) != X.nrow()) {
    Rcpp::stop("y must have one element per row of X.");
  }
  if (X.nrow() < 1) {
    Rcpp::stop("X must have at least one row.");
  }
  if (monotoneCols.length() != X.ncol()) {
    Rcpp::stop("monotoneCols must have one element per column of X.");
  }
  if (Rcpp::is_true(Rcpp::any(Rcpp::is_na(monotoneCols)))) {
    Rcpp::stop("monotoneCols must not contain missing values.");
  }
  checkFeatures(X);

  if (this->regression) {
    this->response = Rcpp::as<Rcpp::NumericVector>(y);
    R_xlen_t affected = 0;
    R_xlen_t missing = 0;
    for (const double value : this->response) {
      if (!R_FINITE(value)) affected++;
      if (ISNAN(value)) missing++;
    }
    if (affected > 0) {
      Rcpp::stop("y must not contain missing or infinite values. It has them in " + affectedRows(affected, X.nrow(), affected == missing));
    }

    // The square of a very small number is rounded to zero, and the tree would
    // take the responses for equal
    const auto range = std::minmax_element(this->response.begin(), this->response.end());
    const double widest = *range.second - *range.first;
    if (widest > 0.0 && widest * widest < std::numeric_limits<double>::min()) {
      Rcpp::stop("The values of y lie too close together to compute their squared error. Multiply y by a large number first.");
    }
  } else {
    this->labels = Rcpp::IntegerVector(y);
    const R_xlen_t missing = Rcpp::sum(Rcpp::is_na(this->labels));
    if (missing > 0) {
      Rcpp::stop("y must not contain missing values. It has them in " + affectedRows(missing, X.nrow(), true));
    }
    this->classes = this->labels.attr("levels");
    checkFactorLevels(X, monotoneCols, this->classes.length());
  }

  this->sortedColumns = SortedColumns(X, monotoneCols);
}

std::vector<size_t> TrainingData::allRows() const {
  std::vector<size_t> rows(this->X.nrow());
  std::iota(rows.begin(), rows.end(), 0);
  return rows;
}
