# Threads for the folds of the cross-validation: a trial that was parked

The file `threaded_folds.patch` holds a trial version of `cvErrors()` that runs the pruning steps of the folds in threads. It applies to commit `cd162d0` of 2026-12-16 and is kept so that the work can be picked up later. The package itself does not use threads.

The trees of the folds are still grown one after the other, because growing a tree builds R objects and R may only be called from its own thread. The pruning steps after that work on plain C++ data and run in threads, one fold per task. The errors of the left-out rows are stored per fold and added up in the sequence of the folds, so the result does not depend on the number of threads. A solver written in R always runs without threads.

The results were the same as those of the package: 80 of 80 trees were identical with 1, 2 and 4 threads. They covered classes, means and quantiles, both split criteria, both versions of ICT, and the Boston and cpus data.

The table gives the time of a whole call of `isotonicTree()` in seconds, for simulated data with 20,000 rows and six numeric features, as the average of two runs on one desktop computer.

| Tree | Package | 2 threads | 4 threads |
|---|---|---|---|
| Classes | 1.1 | 1.05 | 1.0 |
| Mean | 5.0 | 3.5 | 3.0 |
| Three quantiles | 11.5 | 8.3 | 6.9 |

The trial was parked because the gain with 2 threads, the largest number that CRAN allows by default, is a factor of 1.4 and calls on small data take less than half a second anyway.

Three things have to be solved before this could become part of the package. A call cannot be interrupted while the threads are running, since the threads skip the interrupt checks and the main thread only waits for them. The errors of all steps are kept in memory, which took about 260 MB in the example, so a real version should work through the steps in blocks. The full test suite has not been run on the trial, and data with more than 20,000 rows have not been timed.

To try it, run the commands below in a separate clone of the repository, install the package from there, and set the number of threads with `options(isotonicTrees.threads = 2)` after loading it. The option `isotonicTrees.phases = TRUE` prints the time per phase.

```
git checkout cd162d0
git apply --ignore-whitespace threaded_folds.patch
```
