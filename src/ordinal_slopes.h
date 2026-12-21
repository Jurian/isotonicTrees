// ordinal_slopes.h
//
// The proportional odds model with slopes of zero or more, which gives a
// second direction for an oblique split of a classification tree
// (split_logic.h). The implementation is in ordinal_slopes.cpp.

#ifndef ORDINAL_SLOPES_H
#define ORDINAL_SLOPES_H

#include <vector>
#include <Rcpp.h>

/**
 * @brief The fit of a proportional odds model with slopes of zero or more.
 *
 * With F the logistic function, the model says that a row with features x
 * falls in class k or lower with probability F(threshold_k - x'slopes). All
 * classes share the slopes. With two classes it is logistic regression. Only
 * the classes that occur in the response take part.
 *
 * A small penalty on the squared slopes keeps them finite when the classes can
 * be separated without error.
 */
class ProportionalOdds {
public:
  /**
   * @brief Prepares the fit: scales the features and starts from slopes of zero.
   *
   * @param columns The features, one vector per feature with one finite value per row.
   * @param response The number of the class of every row. Only the order of the numbers matters.
   * @param ridge The penalty, half of which is multiplied with the sum of squares of the slopes of the features scaled to a sum of squares of one.
   */
  ProportionalOdds(const std::vector<std::vector<double>> &columns, const std::vector<double> &response, const double ridge);

  /**
   * @brief Fits the model by Newton steps, starting from the least squares fit.
   *
   * @param leastSquares The slopes of nonNegativeSlopes() for the same data, which are scaled to the model first (startFrom()).
   * @param smallDescent The fit ends after a step along which the loss falls by less than this per row.
   * @return One slope per feature, in the units of the data. All are zero when no feature increases with the class.
   */
  std::vector<double> fit(const std::vector<double> &leastSquares, const double smallDescent);

private:
  /**
   * @brief The slopes, the thresholds and what the loss needs of them.
   */
  struct State {
    std::vector<double> slopes;      // one per feature
    std::vector<double> thresholds;  // one per class but the last, ascending
    std::vector<double> scores;      // the weighted sum of every row
    std::vector<double> upper;       // curvature of the loss of every row in the threshold above its class
    std::vector<double> lower;       // the same for the threshold below its class
    std::vector<double> fromBelow;   // probability that a row falls below its class
    std::vector<double> gradient;    // derivative of the loss of every row in its score
    double loss = 0.0;
  };

  /**
   * @brief The change of the slopes and the thresholds that one Newton step asks for.
   */
  struct Step {
    std::vector<double> slopes;
    std::vector<double> thresholds;
    double descent = 0.0;  // the fall of the loss per unit of the step, at its start
  };

  /**
   * @brief The state that the Newton steps start from.
   *
   * The thresholds are those of a model without slopes. The least squares
   * slopes are multiplied by one number. With two classes the result is
   * exactly the first Newton step from slopes of zero, and with more classes it
   * is close to it.
   *
   * @param leastSquares The slopes of the least squares fit.
   * @return The state, evaluated.
   */
  State startFrom(const std::vector<double> &leastSquares) const;

  /**
   * @brief Computes the loss of a state and its derivatives per row.
   *
   * @param state The state, whose slopes, thresholds and scores are set. The loss is infinite when the thresholds do not ascend.
   */
  void evaluate(State &state) const;

  /**
   * @brief Computes a Newton step.
   *
   * @param state An evaluated state.
   * @param step Receives the step.
   * @return False when the curvature is too small to compute a step.
   */
  bool newtonStep(const State &state, Step &step) const;

  /**
   * @brief Moves along a step, by half of it at a time until the loss falls enough.
   *
   * @param state The state, which is replaced by the new one.
   * @param step The step.
   * @return Whether the loss fell.
   */
  bool advance(State &state, const Step &step) const;

  size_t nRows;
  size_t nFeatures;
  size_t nThresholds;
  double ridge;
  std::vector<std::vector<double>> x;  // the scaled features
  std::vector<double> scale;           // what every feature was divided by, zero for a constant one
  std::vector<size_t> rowClass;        // the class of every row, counted from 0
  std::vector<double> classNumber;     // the number of every class in the response
  std::vector<double> classSize;       // the number of rows per class
};

/**
 * @brief The penalty that the direction of an oblique split uses.
 */
const double ORDINAL_RIDGE = 1e-4;

/**
 * @brief The fall of the loss per row at which the fit for an oblique split ends.
 *
 * A split needs the direction only roughly. The last step is still taken, and
 * near the minimum a Newton step squares the error.
 */
const double ORDINAL_DESCENT = 1e-4;
/**
 * @brief Gives the R side access to ProportionalOdds, for the tests.
 *
 * @param X A matrix with one column per feature.
 * @param y The number of the class of every row of `X`.
 * @param ridge The penalty on the slopes.
 * @param smallDescent The fall of the loss per row at which the fit ends.
 * @return One slope per column of `X`.
 */
Rcpp::NumericVector ordinalFit(const Rcpp::NumericMatrix &X, const Rcpp::NumericVector &y, const double ridge, const double smallDescent);

#endif // ORDINAL_SLOPES_H
