// pinball_env.cpp
//
// The cost of the pinball loss for the split search, from a histogram of the
// response that is kept in two Fenwick trees, as pinball_env.h describes.

#include <algorithm>
#include <cmath>
#include "pinball_env.h"
#include "quantile_tree.h"

PinballEnv::PinballEnv(const TrainingData &data, const GrowSettings &settings, const double rootDeviation)
  : RegressionEnv(data, settings, rootDeviation) {}

void PinballEnv::prepareNode(const std::vector<size_t> &bucket) {

  // The pinball loss is in units of the response
  this->costUnit = this->standardizeNode(bucket);

  this->distinct.clear();
  this->distinct.reserve(bucket.size());
  for (const size_t row : bucket) {
    this->distinct.push_back(this->standardized[row]);
  }
  std::sort(this->distinct.begin(), this->distinct.end());
  this->distinct.erase(std::unique(this->distinct.begin(), this->distinct.end()), this->distinct.end());

  this->rankOf.resize(this->standardized.size());
  for (const size_t row : bucket) {
    this->rankOf[row] = std::lower_bound(this->distinct.begin(), this->distinct.end(), this->standardized[row]) - this->distinct.begin();
  }

  this->topStep = 1;
  while (this->topStep * 2 <= this->distinct.size()) this->topStep *= 2;
}

size_t PinballEnv::quantilePosition(const std::vector<double> &summary, const int percent, double &rowsBelow, double &sumBelow) const {
  const size_t nValues = this->distinct.size();

  // The number of rows at or below the quantile, as in lowerQuantile()
  const size_t total = static_cast<size_t>(std::llround(summary[2 * nValues]));
  double needed = static_cast<double>(std::max<size_t>((static_cast<size_t>(percent) * total + 99) / 100, 1));

  // The walk passes the largest stretch of distinct responses that holds
  // fewer rows than needed. The numbers of rows are whole, so the
  // comparisons are exact.
  size_t position = 0;
  rowsBelow = 0.0;
  sumBelow = 0.0;
  for (size_t step = this->topStep; step > 0; step /= 2) {
    const size_t next = position + step;
    if (next <= nValues && summary[next - 1] < needed) {
      position = next;
      needed -= summary[next - 1];
      rowsBelow += summary[next - 1];
      sumBelow += summary[nValues + next - 1];
    }
  }
  return std::min(position, nValues - 1);
}

std::vector<double> PinballEnv::emptySummary() const {
  return std::vector<double>(2 * this->distinct.size() + 2, 0.0);
}

void PinballEnv::addRow(std::vector<double> &summary, const size_t row) const {
  this->updateHistogram(summary, row, 1.0);
}

void PinballEnv::removeRow(std::vector<double> &summary, const size_t row) const {
  this->updateHistogram(summary, row, -1.0);
}

void PinballEnv::updateHistogram(std::vector<double> &summary, const size_t row, const double sign) const {
  const double value = this->standardized[row];
  const size_t nValues = this->distinct.size();

  for (size_t i = this->rankOf[row] + 1; i <= nValues; i += i & (~i + 1)) {
    summary[i - 1] += sign;
    summary[nValues + i - 1] += sign * value;
  }
  summary[2 * nValues] += sign;
  summary[2 * nValues + 1] += sign * value;
}

double PinballEnv::costOfSummary(const std::vector<double> &summary) const {

  const size_t nValues = this->distinct.size();
  const double rows = summary[2 * nValues];
  if (rows == 0.0) return 0.0;
  const double sum = summary[2 * nValues + 1];

  // The rows below the quantile lose their distance to it times one minus
  // the level, and the rows from the quantile up theirs times the level
  double loss = 0.0;
  for (const int percent : this->settings.percents) {
    const double level = percent / 100.0;
    double rowsBelow, sumBelow;
    const double quantile = this->distinct[this->quantilePosition(summary, percent, rowsBelow, sumBelow)];
    const double below = quantile * rowsBelow - sumBelow;
    const double above = (sum - sumBelow) - quantile * (rows - rowsBelow);
    // Rounding of the sums can leave a tiny negative number
    const double ofLevel = (1.0 - level) * below + level * above;
    if (ofLevel > 0.0) loss += ofLevel;
  }
  return loss / (rows * static_cast<double>(this->settings.percents.size()));
}

double PinballEnv::tieMargin() const {
  return 1e-9;
}

double PinballEnv::levelKey(const std::vector<double> &summary) const {
  double rowsBelow, sumBelow;
  return this->distinct[this->quantilePosition(summary, this->settings.percents[mainLevel(this->settings.percents)], rowsBelow, sumBelow)];
}
