#' Multiple-testing adjustment methods
#'
#' Character vector of the method names accepted by [padjust()], mirroring
#' [stats::p.adjust.methods] and adding Šidák, Holm–Šidák, Storey's q-value,
#' and two-stage adaptive FDR procedures.
#'
#' @format A character vector of length 12.
#' @export
PADJUST_METHODS <- c(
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

#' Adjust p-values for multiple comparisons
#'
#' Computes correctly rounded IEEE 754 adjusted p-values powered by the Rust
#' `padjust` crate. Missing values (`NA` and `NaN`) are preserved in place
#' (including their distinction) and excluded from the default comparison count
#' `n`.
#'
#' @param p Numeric vector of p-values in `[0, 1]` (may include `NA` / `NaN`).
#' @param method Adjustment method, matched via [match.arg()] against
#'   [PADJUST_METHODS] (defaults to `"holm"`, matching [stats::p.adjust()]).
#' @param n Optional total number of comparisons (must be at least the number
#'   of non-missing values in `p`). Defaults to the number of non-missing
#'   values in `p`.
#' @param pi0 For `method = "qvalue"`, choose `"bootstrap"` (default) or
#'   `"smoother"` to estimate `pi0`, or supply a fixed value in `(0, 1]`.
#'   Cannot be combined with `lambda`.
#' @param lambda Optional fixed threshold in `[0, 1)` for estimating `pi0`
#'   when `method = "qvalue"`. Cannot be combined with `pi0` or used with
#'   methods other than `"qvalue"`.
#'
#' @return A numeric vector of adjusted p-values with the same length and
#'   names as `p`.
#' @export
#' @examples
#' p <- c(0.2, 0.001, 0.045, 0.01)
#' padjust(p)
#' padjust(p, method = "BH")
#'
#' # Storey's q-value with fixed lambda or smoother
#' padjust(c(0.001, 0.01, 0.03, 0.8), method = "qvalue", lambda = 0.5)
padjust <- function(p, method = NULL, n = NULL,
                    pi0 = NULL, lambda = NULL) {
  method <- match.arg(method, PADJUST_METHODS)
  nm <- names(p)
  if (!is.double(p)) {
    if (!is.factor(p) && (is.null(p) || is.integer(p) || is.logical(p))) {
      p <- as.double(p)
    } else {
      stop("`p` must be a numeric vector", call. = FALSE)
    }
  }

  out <- .Call(c_padjust, p, method, n, pi0, lambda)
  if (!is.null(nm)) {
    names(out) <- nm
  }
  out
}
