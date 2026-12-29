RUST_CALL <- .Call

#' @keywords internal
rust_call <- function(.NAME, ...) {
  # call the function
  out <- RUST_CALL(sprintf("wrap__%s", .NAME), ...)

  # propagate error from rust --------------------
  if (!inherits(out, "extendr_result")) return(out)
  if (!is.null(err <- .subset2(out, "err"))) {
    stop(err, call. = FALSE)
  }
  .subset2(out, "ok")
}
