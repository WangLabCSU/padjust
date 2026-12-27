set.seed(2026)
cases <- list(
  list(name = "uniform_50", p = runif(50), n = 50),
  list(name = "uniform_50_padded", p = runif(50), n = 120),
  list(name = "beta_200", p = rbeta(200, 0.2, 5), n = 200),
  list(name = "mixture_300", p = c(rbeta(120, 0.1, 5), runif(180)), n = 300),
  list(name = "nan_mix_250", p = ifelse(runif(250) < 0.15, NA, rbeta(250, 0.3, 3)), n = 300),
  list(name = "ties_100", p = sample(c(0, 0.001, 0.01, 0.05, 0.5, 1), 100, replace = TRUE), n = 100),
  list(name = "subnormals", p = c(5e-324, 5e-324, 1e-323, 1.5e-323, 2e-323, 3e-323), n = 10),
  list(name = "large_1000", p = rbeta(1000, 0.4, 4), n = 1000),
  list(name = "large_mixture_1000", p = c(rbeta(300, 0.2, 5), runif(700)), n = 1000),
  list(name = "hommel_equal", p = rep(0.8, 3), n = 3),
  list(name = "hommel_threshold", p = c(0.00101, rep(0.021, 20), rep(0.041, 20), rep(1, 9)), n = 50),
  list(name = "smoother_empty_tail", p = c(0.75, 0.75), n = 2)
)

alphas <- c(0.01, 0.05, 0.1)
for (case in cases) {
  ok <- !is.na(case$p)
  observed <- case$p[ok]
  padded <- c(observed, rep(1, case$n - length(observed)))
  refs <- list()

  for (method in c("bonferroni", "holm", "hochberg", "hommel", "BH", "BY", "none")) {
    refs[[method]] <- stats::p.adjust(observed, method, n = case$n)
  }

  mt <- multtest::mt.rawp2adjp(padded, proc = c("SidakSS", "SidakSD", "TSBH"), alpha = alphas)
  adj <- mt$adjp[order(mt$index), ]
  refs[["sidak"]] <- adj[, "SidakSS"]
  refs[["holm-sidak"]] <- adj[, "SidakSD"]

  # multtest estimates the null count at alpha/(1+alpha). Compare decisions
  # at that level for two-stage BH and at alpha for BKY.
  for (alpha in alphas) {
    level <- alpha / (1 + alpha)
    rejected <- multtest::mt.reject(adj[, paste0("TSBH_", alpha)], level)$which
    refs[[sprintf("tsbh@%.17g", level)]] <- rejected
    refs[[sprintf("tsbky@%.17g", alpha)]] <- rejected
  }

  refs[["qvalue-lambda05"]] <- qvalue::qvalue(padded, lambda = 0.5, lfdr.out = FALSE)$qvalues
  refs[["qvalue-fixed06"]] <- qvalue::qvalue(padded, pi0 = 0.6, lfdr.out = FALSE)$qvalues
  # qvalue requires observations in the last grid interval.
  if (max(padded) >= 0.95) {
    refs[["qvalue-bootstrap"]] <- qvalue::qvalue(padded, pi0.method = "bootstrap", lfdr.out = FALSE)$qvalues
    refs[["qvalue-smoother"]] <- qvalue::qvalue(padded, pi0.method = "smoother", lfdr.out = FALSE)$qvalues
  }

  input <- paste(sprintf("%.17g", case$p), collapse = ",")
  for (method in names(refs)) {
    expected <- case$p
    expected[ok] <- refs[[method]][seq_along(observed)]
    output <- paste(sprintf("%.17g", expected), collapse = ",")
    cat(sprintf("CASE|%s|%s|%d|%s|%s\n", case$name, method, case$n, input, output))
  }
}
