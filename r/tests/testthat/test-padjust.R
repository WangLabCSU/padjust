test_that("PADJUST_METHODS lists supported method names", {
  expect_identical(
    PADJUST_METHODS,
    c(
      "holm",
      "hochberg",
      "hommel",
      "bonferroni",
      "BH",
      "BY",
      "fdr",
      "sidak",
      "holm-sidak",
      "qvalue",
      "tsbh",
      "tsbky"
    )
  )
})

test_that("padjust matches exact BH values and preserves names without mutating input", {
  raw <- c(a = 0.2, b = 0.001, c = 0.045, d = 0.01)
  orig <- raw
  got <- padjust(raw, method = "BH")
  expect_identical(got, c(a = 0.2, b = 0.004, c = 0.06, d = 0.02))
  expect_identical(raw, orig)
})

test_that("method defaults to holm and accepts unique prefixes", {
  raw <- c(0.01, 0.04, 0.2)
  expect_identical(padjust(raw), padjust(raw, "holm"))
  expect_identical(padjust(raw, "bonf"), padjust(raw, "bonferroni"))
  expect_identical(padjust(raw, "fdr"), padjust(raw, "BH"))
})

test_that("padjust computes correctly rounded BH result", {
  got <- padjust(rep(0.75, 5), method = "BH", n = 6)
  expect_identical(got[5], 0.9)
})

test_that("padjust matches stats::p.adjust on shared methods", {
  p <- c(0.001, 0.01, 0.04, 0.2, 0.8)
  for (m in c("bonferroni", "holm", "hochberg", "hommel", "BH", "BY", "fdr")) {
    expect_equal(padjust(p, method = m), stats::p.adjust(p, method = m), tolerance = 1e-15)
  }
})

test_that("padjust preserves NA_real_ vs NaN distinction and excludes them from default n", {
  p <- c(a = 0.01, b = NA_real_, c = 0.05, d = NaN)
  got <- padjust(p, method = "bonferroni")
  expect_identical(names(got), names(p))
  expect_identical(got[[1]], 0.02)
  expect_true(is.na(got[[2]]) && !is.nan(got[[2]]))
  expect_identical(got[[3]], 0.1)
  expect_true(is.nan(got[[4]]))
})

test_that("padjust accepts explicit n, integer/logical inputs, and empty inputs", {
  expect_identical(padjust(c(0.01, NA, 0.05), "bonferroni", n = 10), c(0.1, NA, 0.5))
  expect_identical(padjust(c(NA, NA), "BH"), c(NA_real_, NA_real_))
  expect_identical(padjust(c(0L, 1L), "bonferroni"), c(0, 1))
  expect_identical(padjust(numeric(), "BH"), numeric())
  expect_identical(padjust(NULL, "BH"), numeric())
})

test_that("qvalue accepts a fixed pi0 or lambda", {
  raw <- c(0.001, 0.01, 0.03, 0.8)
  expected <- c(0.002, 0.01, 0.02, 0.4)
  expect_identical(padjust(raw, "qvalue", lambda = 0.5), expected)
  expect_identical(padjust(raw, "qvalue", pi0 = 0.5), expected)
})

test_that("qvalue defaults to bootstrap and accepts smoother", {
  raw <- c(seq_len(24) / 100, 0.97)
  bootstrap <- padjust(raw, "qvalue", pi0 = "bootstrap")
  smoother <- padjust(raw, "qvalue", pi0 = "smoother")
  expect_identical(padjust(raw, "qvalue"), bootstrap)
  expect_false(identical(bootstrap, smoother))
})

test_that("qvalue rejects abbreviations, case variants and unknown pi0 names", {
  for (mode in c("boot", "smooth", "BOOTSTRAP", "Smoother", "other")) {
    expect_error(padjust(0.01, "qvalue", pi0 = mode), "unknown `pi0` method")
  }
})

test_that("padjust preserves names from custom S3 names() methods", {
  registerS3method(
    "names",
    "padjust_test_s3",
    function(x) paste0("p", seq_along(x)),
    envir = environment()
  )
  x <- structure(c(0.01, 0.04), class = "padjust_test_s3")
  got <- padjust(x, method = "bonferroni")
  expect_identical(got, c(p1 = 0.02, p2 = 0.08))
})

test_that("direct .Call to c_padjust does not mutate input vector in place", {
  x <- c(0.01, 0.04)
  sym <- get("c_padjust", envir = asNamespace("padjust"))
  got <- .Call(sym, x, "bonferroni", NULL, NULL, NULL)
  expect_identical(got, c(0.02, 0.08))
  expect_identical(x, c(0.01, 0.04))
})

test_that("padjust rejects invalid arguments cleanly", {
  expect_error(padjust(c(0.01, 1.2, 0.04), "holm"), "index 1")
  expect_error(padjust(c(0.01, 0.05), "BH", n = 1), "at least the number of non-NaN")
  expect_error(padjust(c(0.01), "BH", n = -1), "non-negative whole number")
  expect_error(padjust(c(0.01), "BH", n = 1.5), "non-negative whole number")
  expect_error(padjust(c(0.01), "nope"), "should be one of")
  expect_error(padjust(c(0.01), "BH", pi0 = 0.5), "qvalue")
  expect_error(padjust(c(0.01), "qvalue", pi0 = 0.5, lambda = 0.5), "at most one")
  expect_error(padjust(c(0.01), "qvalue", pi0 = 0), "q-value pi0")
  expect_error(padjust(c(0.01), "qvalue", lambda = 1), "q-value lambda")
  expect_error(padjust("not numeric", "BH"), "numeric vector")
  expect_error(padjust(factor("0.5"), "BH"), "numeric vector")
  expect_error(padjust(c(0.01), "BH", n = factor("100")), "non-negative whole number")
  expect_error(padjust(c(0.01), "qvalue", pi0 = factor("0.5")), "bootstrap")
  expect_error(padjust(c(0.01), "qvalue", lambda = factor("0.5")), "numeric value")
})
