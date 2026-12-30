## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release. The words that the note lists as possibly misspelled are the names of cited authors, the abbreviation ICT, which the description explains, and the word isotonic.

## Test environments

* Local: Windows 11, R 4.6.1, `R CMD check --as-cran` with the PDF manual.
* GitHub Actions: macOS (release), Windows (release), Ubuntu (devel, release and oldrel-1). All five checks passed.
* win-builder: Windows Server 2022, R devel (2026-12-27 r91164). 0 errors, 0 warnings, 1 note.

## Tests

The slower tests are skipped on CRAN. They compare the package with reference implementations on many random data sets, and they run on GitHub Actions.
