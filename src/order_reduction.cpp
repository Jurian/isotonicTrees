// order_reduction.cpp
//
// Reduces the pairs of an order to the pairs that do not follow from two
// other pairs.
//
// BitTable holds a relation between n elements as n rows of n bits. It is
// private to this file. reducePairs() fills two tables: for every element the
// elements that come after it, and the elements that come before it. A pair
// (a, c) follows from two other pairs when some element comes after a and
// before c, which is a test on two rows, a word of 64 elements at a time. The
// test stops at the first such element. In the order on the leaves of a tree
// nearly every pair has one, so the reduction takes far less time than the
// isotonic regression on all pairs. The leaves of a tree are numbered from
// left to right and every pair runs from a leaf to a later one, so an element
// between the two of a pair has a position between theirs. When all pairs of
// a relation run forward, the test looks at that part of the two rows only.
//
// Removing pairs is safe only in an order without cycles, so hasCycle() checks
// the order first, by removing the elements one by one as soon as nothing
// comes before them any more.
//
// reducedOrder() does the same for an order that is given as a test on two
// elements. It fills the first table from the test, row by row, and the
// second table as the mirror image of the first. It never holds all pairs, so
// it needs the memory of the two tables only. The grower uses it for the
// order on the leaves that a tree object keeps.
//
// reducedPairs() gives the R side access to the reduction for the tests.

#include <cstdint>
#include <new>
#include <Rcpp.h>
#include "order_reduction.h"

namespace {

/**
 * A relation between n elements, stored as n rows of n bits.
 */
class BitTable {
public:
  explicit BitTable(size_t nElements)
    : words((nElements + 63) / 64), nElements(nElements), bits(((nElements + 63) / 64) * nElements, 0) {}

  bool get(size_t row, size_t column) const {
    return (this->bits[row * this->words + column / 64] >> (column % 64)) & 1;
  }

  void set(size_t row, size_t column) {
    this->bits[row * this->words + column / 64] |= static_cast<uint64_t>(1) << (column % 64);
  }

  // The words of a row, 64 elements per word
  const uint64_t* row(size_t row) const {
    return &this->bits[row * this->words];
  }

  // Makes this empty table the mirror image of another one: element a comes
  // before c here exactly when c comes after a there. The columns of the other
  // table are taken a block at a time. Within a block every row of this table
  // is written at one word, which moves on after 64 rows of the other table,
  // so the words that are written stay in the cache. Writing the two tables
  // pair by pair instead jumps through the whole of this table.
  void mirror(const BitTable &other) {
    const size_t blockWords = 8;

    for (size_t from = 0; from < this->words; from += blockWords) {
      Rcpp::checkUserInterrupt();
      const size_t to = from + blockWords < this->words ? from + blockWords : this->words;

      for (size_t a = 0; a < this->nElements; a++) {
        const uint64_t* row = other.row(a);

        for (size_t w = from; w < to; w++) {
          if (row[w] == 0) continue;

          for (size_t bit = 0; bit < 64; bit++) {
            if ((row[w] >> bit) & 1) this->set(w * 64 + bit, a);
          }
        }
      }
    }
  }

  // The number of words in a row
  const size_t words;

  // The number of elements
  const size_t nElements;

private:
  std::vector<uint64_t> bits;
};

/**
 * Tell whether a relation holds a cycle.
 *
 * @param after For every element the elements that come after it.
 * @param waiting For every element the number of elements that come before
 *   it. The vector is used up.
 * @return True when some elements precede each other in a circle.
 */
bool hasCycle(const BitTable &after, std::vector<size_t> &waiting) {

  const size_t nElements = waiting.size();

  // The elements that nothing comes before
  std::vector<size_t> ready;
  for (size_t element = 0; element < nElements; element++) {
    if (waiting[element] == 0) ready.push_back(element);
  }

  // Removing an element frees the elements that only waited for it. In an
  // order without cycles every element is removed in the end.
  size_t removed = 0;
  while (!ready.empty()) {
    const size_t element = ready.back();
    ready.pop_back();
    removed++;

    const uint64_t* row = after.row(element);
    for (size_t w = 0; w < after.words; w++) {
      if (row[w] == 0) continue;

      for (size_t bit = 0; bit < 64; bit++) {
        if ((row[w] >> bit) & 1) {
          const size_t later = w * 64 + bit;
          waiting[later]--;
          if (waiting[later] == 0) ready.push_back(later);
        }
      }
    }
  }

  return removed < nElements;
}

/**
 * Tell whether a pair follows from two other pairs.
 *
 * @param after For every element the elements that come after it.
 * @param before For every element the elements that come before it.
 * @param first The first element of the pair.
 * @param second The second element of the pair.
 * @param forward True when every pair of the relation runs from an element to
 *   a later one. An element between the two of the pair then has a position
 *   between theirs, and only that part of the rows is looked at.
 * @return True when some element comes after the first and before the second.
 */
bool follows(const BitTable &after, const BitTable &before, size_t first, size_t second, bool forward) {
  const uint64_t* afterFirst = after.row(first);
  const uint64_t* beforeSecond = before.row(second);

  const size_t from = forward ? first / 64 : 0;
  const size_t to = forward ? second / 64 + 1 : after.words;

  for (size_t w = from; w < to; w++) {
    if (afterFirst[w] & beforeSecond[w]) return true;
  }
  return false;
}

} // namespace

std::vector<std::pair<size_t, size_t>> reducedOrder(
    const size_t nElements,
    const std::function<bool(size_t, size_t)> &precedes) {

  std::vector<std::pair<size_t, size_t>> pairs;

  try {
    BitTable after(nElements), before(nElements);
    std::vector<size_t> waiting(nElements, 0);
    bool forward = true;

    for (size_t a = 0; a < nElements; a++) {
      // The comparison of all pairs is quadratic in the number of elements
      Rcpp::checkUserInterrupt();

      for (size_t c = 0; c < nElements; c++) {
        if (a != c && precedes(a, c)) {
          after.set(a, c);
          waiting[c]++;
          if (a > c) forward = false;
        }
      }
    }
    before.mirror(after);

    // With a cycle every pair is kept, since removing pairs could then lose a
    // constraint
    const bool cyclic = hasCycle(after, waiting);

    for (size_t a = 0; a < nElements; a++) {
      Rcpp::checkUserInterrupt();

      const uint64_t* row = after.row(a);
      for (size_t w = 0; w < after.words; w++) {
        if (row[w] == 0) continue;

        for (size_t bit = 0; bit < 64; bit++) {
          const size_t c = w * 64 + bit;
          if (((row[w] >> bit) & 1) && (cyclic || !follows(after, before, a, c, forward))) {
            pairs.emplace_back(a, c);
          }
        }
      }
    }

  } catch (const std::bad_alloc&) {
    // Without the memory for the tables every pair is kept
    pairs.clear();
    for (size_t a = 0; a < nElements; a++) {
      Rcpp::checkUserInterrupt();

      for (size_t c = 0; c < nElements; c++) {
        if (a != c && precedes(a, c)) pairs.emplace_back(a, c);
      }
    }
  }

  return pairs;
}

std::vector<std::pair<size_t, size_t>> reducePairs(
    const size_t nElements,
    const std::vector<std::pair<size_t, size_t>> &pairs) {

  if (pairs.size() <= 2 * nElements) return pairs;

  try {
    BitTable after(nElements), before(nElements);
    std::vector<size_t> waiting(nElements, 0);
    bool forward = true;

    for (const std::pair<size_t, size_t> &pair : pairs) {
      if (pair.first >= nElements || pair.second >= nElements) {
        Rcpp::stop("A pair of the order refers to an element that does not exist.");
      }
      if (pair.first != pair.second && !after.get(pair.first, pair.second)) {
        after.set(pair.first, pair.second);
        before.set(pair.second, pair.first);
        waiting[pair.second]++;
        if (pair.first > pair.second) forward = false;
      }
    }

    if (hasCycle(after, waiting)) return pairs;

    std::vector<std::pair<size_t, size_t>> reduced;
    for (size_t p = 0; p < pairs.size(); p++) {
      if ((p & 1048575) == 0) Rcpp::checkUserInterrupt();

      const std::pair<size_t, size_t> &pair = pairs[p];
      if (pair.first == pair.second) continue;

      if (!follows(after, before, pair.first, pair.second, forward)) reduced.push_back(pair);
    }

    return reduced;

  } catch (const std::bad_alloc&) {
    return pairs;
  }
}

// The reduction for the R side, with positions counted from 1. Used by the
// tests.
// [[Rcpp::export]]
Rcpp::IntegerMatrix reducedPairs(const int nElements, const Rcpp::IntegerMatrix &pairs) {

  if (nElements < 0 || pairs.ncol() != 2) {
    Rcpp::stop("pairs must be a matrix with two columns.");
  }

  std::vector<std::pair<size_t, size_t>> given;
  given.reserve(pairs.nrow());
  for (int p = 0; p < pairs.nrow(); p++) {
    if (pairs(p, 0) < 1 || pairs(p, 0) > nElements || pairs(p, 1) < 1 || pairs(p, 1) > nElements) {
      Rcpp::stop("A pair of the order refers to an element that does not exist.");
    }
    given.emplace_back(pairs(p, 0) - 1, pairs(p, 1) - 1);
  }

  const std::vector<std::pair<size_t, size_t>> reduced = reducePairs(static_cast<size_t>(nElements), given);

  Rcpp::IntegerMatrix result(reduced.size(), 2);
  for (size_t p = 0; p < reduced.size(); p++) {
    result(p, 0) = static_cast<int>(reduced[p].first + 1);
    result(p, 1) = static_cast<int>(reduced[p].second + 1);
  }
  return result;
}
