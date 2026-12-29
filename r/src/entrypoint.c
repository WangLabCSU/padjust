#define R_NO_REMAP
#define STRICT_R_HEADERS

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define PI0_DEFAULT 0u
#define PI0_BOOTSTRAP 1u
#define PI0_SMOOTHER 2u
#define PI0_LAMBDA 3u
#define PI0_FIXED 4u

extern int padjust_r_adjust(
    double *ptr,
    size_t len,
    const char *method_ptr,
    uint8_t has_n,
    size_t n,
    uint8_t pi0_kind,
    double pi0_arg,
    char *err_buf,
    size_t err_buf_len
);

static int extract_scalar_numeric(SEXP x, double *out) {
    if (Rf_xlength(x) != 1 || Rf_isFactor(x)) {
        return 0;
    }
    if (TYPEOF(x) == REALSXP) {
        *out = REAL(x)[0];
        return 1;
    }
    if (TYPEOF(x) == INTSXP) {
        int iv = INTEGER(x)[0];
        *out = (iv == NA_INTEGER) ? R_NaN : (double) iv;
        return 1;
    }
    return 0;
}

static SEXP c_padjust(
    SEXP p_sexp,
    SEXP method_sexp,
    SEXP n_sexp,
    SEXP pi0_sexp,
    SEXP lambda_sexp
) {
    if (TYPEOF(method_sexp) != STRSXP || Rf_xlength(method_sexp) != 1 ||
        STRING_ELT(method_sexp, 0) == NA_STRING) {
        Rf_error("`method` must be a single non-missing character string");
    }

    if (pi0_sexp != R_NilValue && lambda_sexp != R_NilValue) {
        Rf_error("specify at most one of `pi0` and `lambda`");
    }

    uint8_t pi0_kind = PI0_DEFAULT;
    double pi0_arg = 0.0;

    if (lambda_sexp != R_NilValue) {
        if (!extract_scalar_numeric(lambda_sexp, &pi0_arg)) {
            Rf_error("`lambda` must be a single numeric value in [0, 1)");
        }
        pi0_kind = PI0_LAMBDA;
    } else if (pi0_sexp != R_NilValue) {
        if (TYPEOF(pi0_sexp) == STRSXP && Rf_xlength(pi0_sexp) == 1 &&
            STRING_ELT(pi0_sexp, 0) != NA_STRING) {
            const char *mode = Rf_translateCharUTF8(STRING_ELT(pi0_sexp, 0));
            if (strcmp(mode, "bootstrap") == 0) {
                pi0_kind = PI0_BOOTSTRAP;
            } else if (strcmp(mode, "smoother") == 0) {
                pi0_kind = PI0_SMOOTHER;
            } else {
                Rf_error(
                    "unknown `pi0` method: \"%s\" (expected \"bootstrap\", \"smoother\", or a number in (0, 1])",
                    mode
                );
            }
        } else if (extract_scalar_numeric(pi0_sexp, &pi0_arg)) {
            pi0_kind = PI0_FIXED;
        } else {
            Rf_error("`pi0` must be \"bootstrap\", \"smoother\", or a single numeric value in (0, 1]");
        }
    }

    uint8_t has_n = 0;
    size_t n_val = 0;
    if (n_sexp != R_NilValue) {
        if (Rf_xlength(n_sexp) != 1 || Rf_isFactor(n_sexp)) {
            Rf_error("`n` must be NULL or a single non-negative whole number");
        }
        if (TYPEOF(n_sexp) == INTSXP) {
            int iv = INTEGER(n_sexp)[0];
            if (iv == NA_INTEGER || iv < 0) {
                Rf_error("`n` must be NULL or a single non-negative whole number");
            }
            has_n = 1;
            n_val = (size_t) iv;
        } else if (TYPEOF(n_sexp) == REALSXP) {
            double dv = REAL(n_sexp)[0];
            double upper_bound = ldexp(1.0, 64);
            if (!R_FINITE(dv) || dv < 0.0 || floor(dv) != dv || dv >= upper_bound) {
                Rf_error("`n` must be NULL or a single non-negative whole number");
            }
            uint64_t u64 = (uint64_t) dv;
            if (u64 > (uint64_t) SIZE_MAX) {
                Rf_error("`n` must be NULL or a single non-negative whole number");
            }
            has_n = 1;
            n_val = (size_t) u64;
        } else {
            Rf_error("`n` must be NULL or a single non-negative whole number");
        }
    }

    if (TYPEOF(p_sexp) != REALSXP) {
        Rf_error("`p` must be a numeric vector");
    }

    R_xlen_t len = Rf_xlength(p_sexp);
    SEXP out = PROTECT(Rf_allocVector(REALSXP, len));
    if (len > 0) {
        memcpy(REAL(out), REAL_RO(p_sexp), (size_t) len * sizeof(double));
    }

    const char *method = Rf_translateCharUTF8(STRING_ELT(method_sexp, 0));
    double *ptr = len > 0 ? REAL(out) : NULL;
    char err_buf[512];
    err_buf[0] = '\0';

    int status = padjust_r_adjust(
        ptr,
        (size_t) len,
        method,
        has_n,
        n_val,
        pi0_kind,
        pi0_arg,
        err_buf,
        sizeof(err_buf)
    );

    UNPROTECT(1);
    if (status != 0) {
        Rf_error("%s", err_buf[0] != '\0' ? err_buf : "padjust failed");
    }
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"c_padjust", (DL_FUNC) &c_padjust, 5},
    {NULL, NULL, 0}
};

void R_init_padjust(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
