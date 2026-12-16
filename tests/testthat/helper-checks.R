# Many checks in one expectation. An expectation of testthat costs several
# milliseconds, also when it holds, so a test that checks every node of many
# trees spends most of its time there. Such a test collects its checks and
# ends with one expectation:
#
#   checks <- newChecks()
#   for (...) {
#     checks$case("tree 3")           # named when a check fails
#     checks$same(x, y)               # as expect_identical()
#     checks$equal(x, y, tolerance)   # as expect_equal()
#     checks$true(x)                  # as expect_true()
#   }
#   expectChecks(checks)
#
# A check that fails does not stop the test. The expectation lists the checks
# that failed with the case they belong to.
newChecks <- function() {
  current <- ""
  failed <- character(0)
  done <- 0

  record <- function(holds, what) {
    done <<- done + 1
    if (!holds) failed <<- c(failed, paste0(if (nzchar(current)) paste0("[", current, "] "), paste(deparse(what), collapse = " ")))
    invisible(holds)
  }
  list(
    case = function(...) current <<- paste0(...),
    same = function(x, y) record(identical(x, y), substitute(x == y, list(x = substitute(x), y = substitute(y)))),
    equal = function(x, y, tolerance = testthat::testthat_tolerance()) {
      record(isTRUE(all.equal(x, y, tolerance = tolerance)), substitute(x == y, list(x = substitute(x), y = substitute(y))))
    },
    true = function(x) record(isTRUE(x), substitute(x)),
    failed = function() failed,
    done = function() done
  )
}

# The one expectation of collected checks: there was at least one and all hold
expectChecks <- function(checks) {
  failed <- checks$failed()
  shown <- utils::head(failed, 10)
  testthat::expect(
    checks$done() > 0 && length(failed) == 0,
    paste0(length(failed), " of ", checks$done(), " checks failed", if (length(failed) > 0) ":\n", paste(shown, collapse = "\n"),
           if (length(failed) > length(shown)) "\n...")
  )
  invisible(checks)
}
