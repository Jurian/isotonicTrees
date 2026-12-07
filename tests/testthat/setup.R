# Hints are switched off for the whole test run, so that the test log shows
# only what a test asks for. A test of a hint switches them on with
# showHints(), which is defined in helper-data.R.
hintsBefore <- options(isotonicTrees.hints = FALSE)
withr::defer(options(hintsBefore), testthat::teardown_env())
