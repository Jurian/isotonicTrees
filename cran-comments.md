## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release.

## Test environments

* Local: Windows 11, R 4.6.1, `R CMD check --as-cran` with the PDF manual.
* GitHub Actions: macOS (release), Windows (release), Ubuntu (devel, release and oldrel-1). To be filled in for this version.
* win-builder (devel): to be filled in.

## Tests

The slower tests are skipped on CRAN. They compare the package with reference implementations on many random data sets, and they run on GitHub Actions.
