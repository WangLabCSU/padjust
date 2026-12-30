f64_from_hex <- function(hex) {
  bytes <- as.raw(strtoi(
    substring(hex, seq(1L, 15L, 2L), seq(2L, 16L, 2L)), 16L
  ))
  readBin(bytes, what = "double", n = 1L, size = 8L, endian = "big")
}

f64_to_hex <- function(x) {
  vapply(x, function(val) {
    bytes <- writeBin(as.double(val), raw(), size = 8L, endian = "big")
    paste(sprintf("%02x", as.integer(bytes)), collapse = "")
  }, character(1L))
}

test_that("BY resolves sub-105-bit f64 midpoints bit-for-bit", {
  cases <- list(
    list(n = 64L, p = "3f38e8bbbf4ed5e6", want = "3fbd8aa1c2ca8a6a"),
    list(n = 65L, p = "3f39ccfe39581d98", want = "3fbf2d89d0ebd6ef"),
    list(n = 100L, p = "3f21df0bb5dba7a6", want = "3fb21b4078bde88c"),
    list(n = 1000L, p = "3f193e8f7f5dbf4f", want = "3fe7113064afaf01")
  )
  for (tc in cases) {
    got <- padjust(f64_from_hex(tc$p), method = "BY", n = tc$n)
    expect_identical(f64_to_hex(got), tc$want)
  }
})

test_that("qvalue smoother resolves sub-105-bit f64 midpoint bit-for-bit", {
  p <- rep(0.01, 25L)
  p[1L] <- f64_from_hex("3eeda95cc4630d36")
  p[16L:25L] <- c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96)

  got <- padjust(p, method = "qvalue", pi0 = "smoother")
  expect_identical(f64_to_hex(got[1L]), "3f2ba8cd942e93d9")
})

test_that("qvalue bootstrap resolves non-degenerate f64 family bit-for-bit", {
  p <- c(rep(0.01, 15L), 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96)

  got <- padjust(p, method = "qvalue", pi0 = "bootstrap")
  expect_identical(f64_to_hex(got[c(1L, 16L, 25L)]), c(
    "3f7cbe6d9601cbe7",
    "3fb0d79435e50d7a",
    "3fd9de95d3ce6ab6"
  ))
})

test_that("sidak and holm-sidak preserve subnormals and tiny p-values bit-for-bit", {
  smallest <- f64_from_hex("0000000000000001")
  doubled <- f64_from_hex("0000000000000002")
  raw <- c(smallest, 1e-20)

  got_sidak <- padjust(raw, method = "sidak")
  expect_identical(f64_to_hex(got_sidak), f64_to_hex(c(doubled, 2e-20)))

  got_hs <- padjust(raw, method = "holm-sidak")
  expect_identical(f64_to_hex(got_hs), f64_to_hex(c(doubled, 1e-20)))
})

test_that("BH returns exact correctly rounded f64 value", {
  # 5 * 0.75 with n = 6 -> exact 0.9
  got_bh <- padjust(rep(0.75, 5L), method = "BH", n = 6L)
  expect_identical(f64_to_hex(got_bh[5L]), f64_to_hex(0.9))
})

test_that("two-stage BH and BKY return exact bit-level values on dyadic inputs", {
  # Exact dyadic inputs: 1/16 and 3/8.
  # BH = [1/8, 3/8], tsbh = [1/8, 3/16], tsbky = [1/7, 3/13].
  raw <- c(0.0625, 0.375)

  got_tsbh <- padjust(raw, method = "tsbh")
  expect_identical(f64_to_hex(got_tsbh), f64_to_hex(c(0.125, 0.1875)))

  got_tsbky <- padjust(raw, method = "tsbky")
  expect_identical(f64_to_hex(got_tsbky), f64_to_hex(c(1 / 7, 3 / 13)))
})

test_that("all 11 methods match exact bit-level values on an exact dyadic family", {
  # Exact dyadic inputs: 1/16, 1/8, 1/4, 1/2 (n = 4, H_4 = 25/12).
  raw <- c(0.0625, 0.125, 0.25, 0.5)

  expect_identical(f64_to_hex(padjust(raw, "bonferroni")), f64_to_hex(c(0.25, 0.5, 1.0, 1.0)))
  expect_identical(f64_to_hex(padjust(raw, "holm")),       f64_to_hex(c(0.25, 0.375, 0.5, 0.5)))
  expect_identical(f64_to_hex(padjust(raw, "hochberg")),   f64_to_hex(c(0.25, 0.375, 0.5, 0.5)))
  expect_identical(f64_to_hex(padjust(raw, "hommel")),     f64_to_hex(c(0.25, 0.375, 0.5, 0.5)))
  expect_identical(f64_to_hex(padjust(raw, "BH")),         f64_to_hex(c(0.25, 0.25, 1 / 3, 0.5)))
  expect_identical(
    f64_to_hex(padjust(raw, "BY")),
    f64_to_hex(c(25 / 48, 25 / 48, 25 / 36, 1.0))
  )
  expect_identical(
    f64_to_hex(padjust(raw, "sidak")),
    f64_to_hex(c(
      1 - (15 / 16)^4,
      1 - (7 / 8)^4,
      1 - (3 / 4)^4,
      1 - (1 / 2)^4
    ))
  )
  expect_identical(
    f64_to_hex(padjust(raw, "holm-sidak")),
    f64_to_hex(c(
      1 - (15 / 16)^4,
      1 - (7 / 8)^3,
      1 - (3 / 4)^2,
      0.5
    ))
  )
  # lambda = 0.5 -> 1 value >= 0.5 -> pi0 = (1/4) / 0.5 = 0.5
  expect_identical(
    f64_to_hex(padjust(raw, "qvalue", lambda = 0.5)),
    f64_to_hex(c(0.125, 0.125, 1 / 6, 0.25))
  )
  # fixed pi0 = 0.5 -> same as lambda = 0.5 above
  expect_identical(
    f64_to_hex(padjust(raw, "qvalue", pi0 = 0.5)),
    f64_to_hex(c(0.125, 0.125, 1 / 6, 0.25))
  )
  # bootstrap / smoother with max(p) < 0.95 fall back to BH
  expect_identical(
    f64_to_hex(padjust(raw, "qvalue", pi0 = "bootstrap")),
    f64_to_hex(c(0.25, 0.25, 1 / 3, 0.5))
  )
  expect_identical(
    f64_to_hex(padjust(raw, "qvalue", pi0 = "smoother")),
    f64_to_hex(c(0.25, 0.25, 1 / 3, 0.5))
  )
})

test_that("all 11 methods handle subnormal and near-one f64 boundaries without NaN or overflow", {
  raw <- c(
    f64_from_hex("0000000000000001"),
    .Machine$double.xmin,
    f64_from_hex("3fdfffffffffffff"), # 0.5 - 1 ULP
    0.5,
    f64_from_hex("3fe0000000000001"), # 0.5 + 1 ULP
    f64_from_hex("3fefffffffffffff"), # 1.0 - 1 ULP
    1.0
  )
  for (m in setdiff(PADJUST_METHODS, "fdr")) {
    got <- padjust(raw, method = m)
    expect_length(got, length(raw))
    expect_false(any(is.na(got)), info = m)
    expect_true(all(got >= 0.0 & got <= 1.0), info = m)
    expect_true(all(diff(got) >= 0.0), info = m)
  }
})

test_that("signed zero bits and NA_real_ vs NaN payloads are preserved bit-for-bit", {
  neg_zero <- f64_from_hex("8000000000000000")
  pos_zero <- f64_from_hex("0000000000000000")
  na_hex <- f64_to_hex(NA_real_)
  nan_hex <- f64_to_hex(NaN)
  raw <- c(neg_zero, pos_zero, NA_real_, 0.25, NaN)

  for (m in setdiff(PADJUST_METHODS, "fdr")) {
    got <- padjust(raw, method = m)
    hex <- f64_to_hex(got)
    expect_identical(hex[1L], "8000000000000000", info = m)
    expect_identical(hex[2L], "0000000000000000", info = m)
    expect_identical(hex[3L], na_hex, info = m)
    expect_identical(hex[5L], nan_hex, info = m)
  }
})
