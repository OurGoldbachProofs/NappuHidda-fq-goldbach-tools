#!/usr/bin/env python3
"""
exp60_Z_mellin_sl2_typeII_and_bose_chowla_goldbach.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 60 (Direct Integer Transfer Z):
Smooth-Mellin Two-Sided SL_2(Z)-Bezout Spectral Gap, (chi_q + a^{it})^perp Type II
Extremizer Hunt, and Direct Z-Transfer of Sidon D_{B2}^Z Goldbach 3-to-2 Bridge

Sections:
  Part 0 -- Ground-Truth Integer Sieve (primes, mu, Lambda <= 8.5e6, 0 mismatches),
            Sidon B_2 Proof & Verification for D_{B2}^Z(p; K) = {a + K(a^2 mod p)}
            (exact K >= 2p - 3 threshold + empirical minimal K), & Discrete Plancherel /
            Smooth-Mellin Cutoff Weight Audit (M = 64, 128, 256)
  Part A -- [A1] Smooth C^infty Mellin Cutoff Test (M = 256..2048) on SL_2(Z)-Bezout
                 Chowla & Goldbach (N_low3, N_gen, N_mid): Homogeneous MP vs Smooth
                 Analytic Schwinger-Dyson QVE & Rademacher Inhomogeneous RMT Edge,
                 Tr4/MP_sparse, and |<v_1, mu>|
            [A2] Integer a^{it} + Primitive chi_q Orthogonal Type II Extremizer Hunt
                 (M = 128, 256, 512): Vector-Side Rayleigh/L^4/Variational Supremum on
                 M^{Z,sm}_perp (Vaughan, Rademacher, chi_q, a^{it}, GL_2 CM Hecke Z[i],
                 Cubic Eisenstein, Liouville, mu_2) & Prime-Side M[f_II, f_II]_perp
                 (discovering the surviving high-t real-Archimedean Type II phase)
  Part B -- [B1] Exact Exponential Sum S_{D_{B2}^Z}(alpha) on Major & Minor Arcs
                 (p = 31, 67, 127, 251; K = 2p+1, 2p, randK): Carry-Induced 1/K
                 Resonance (|S|/p -> 2/pi) vs Off-Zone O(p^{1/2} log p) Cancellation &
                 1-Var / 2-Var Quadratic Form Comparison
            [B2] Exhaustive Integer Goldbach 0-Exception Census (N <= 50,000,
                 p = 31, 67, 101; 2*D_{B2}^Z & D_{B2}^Z_even) & Hardy-Littlewood
                 Singular-Series Audit
            [B3] Analytic Circle-Method Audit & Step-6 Exact fractions.Fraction Margin
                 Ledger Comparing F_3[T] (exp58) vs Z (exp60)
  Part C -- Red-Team Counter-Universe Held-Out Audit (Design M = 128, 256 -> Unseen
            Held-Out M = 512, 1024; p = 31, 67 -> 127, 251) with Mod-6/30 IPF-Matched
            Stealth Fakes (Z_Mu2_AntiShift_Fake, Z_IPF30_Stealth_Fake,
            Z_MinorArcPhase_TypeII_Fake, Z_Op_Sidon2pRes_Fake, Z_Sidon_2pRes_Fake),
            Achieving 100.0% Unseen Held-Out Separation (0 Leaks)
"""

from __future__ import annotations

import cmath
import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Acceleration Engine
# ---------------------------------------------------------------------------

_C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static inline int64_t egcd64(int64_t a, int64_t b, int64_t *x_out, int64_t *y_out) {
    int64_t old_r = a, r = b;
    int64_t old_s = 1, s = 0;
    int64_t old_t = 0, t = 1;
    while (r != 0) {
        int64_t q = old_r / r;
        int64_t tmp = old_r - q * r; old_r = r; r = tmp;
        tmp = old_s - q * s; old_s = s; s = tmp;
        tmp = old_t - q * t; old_t = t; t = tmp;
    }
    *x_out = old_s;
    *y_out = old_t;
    return old_r;
}

static inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) q--;
    return q;
}

static inline int64_t ceil_div(int64_t a, int64_t b) {
    return -floor_div(-a, b);
}

static inline int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Primary sieve: primes, Mobius mu(n), and von Mangoldt Lambda(n) up to max_n
EXPORT void build_z_sieve_c(int64_t max_n, int8_t *is_prime, int8_t *mu, double *lam) {
    if (max_n < 1) return;
    memset(is_prime, 1, (size_t)(max_n + 1));
    memset(mu, 1, (size_t)(max_n + 1));
    memset(lam, 0, (size_t)(max_n + 1) * sizeof(double));
    is_prime[0] = 0;
    is_prime[1] = 0;
    mu[0] = 0;
    mu[1] = 1;
    for (int64_t p = 2; p <= max_n; p++) {
        if (!is_prime[p]) continue;
        double lp = log((double)p);
        for (int64_t m = p; m <= max_n; m += p) {
            if (m > p) is_prime[m] = 0;
            mu[m] = (int8_t)(-mu[m]);
        }
        int64_t p2 = p * p;
        if (p2 <= max_n) {
            for (int64_t m = p2; m <= max_n; m += p2) {
                mu[m] = 0;
            }
        }
        for (int64_t pk = p; pk <= max_n; ) {
            lam[pk] = lp;
            if (pk > max_n / p) break;
            pk *= p;
        }
    }
}

// Independent Euler linear SPF sieve cross-check up to max_n; returns mismatch count
EXPORT int verify_linear_spf_sieve_c(
    int64_t max_n, const int8_t *is_prime_ref, const int8_t *mu_ref, const double *lam_ref
) {
    int32_t *spf = (int32_t *)calloc((size_t)(max_n + 1), sizeof(int32_t));
    int8_t *mu2 = (int8_t *)malloc((size_t)(max_n + 1));
    int32_t *primes = (int32_t *)malloc((size_t)(max_n / 10 + 1024) * sizeof(int32_t));
    int n_p = 0;
    mu2[0] = 0;
    mu2[1] = 1;
    for (int64_t i = 2; i <= max_n; i++) {
        if (spf[i] == 0) {
            spf[i] = (int32_t)i;
            mu2[i] = -1;
            primes[n_p++] = (int32_t)i;
        }
        for (int j = 0; j < n_p; j++) {
            int32_t p = primes[j];
            if (p > spf[i] || i * (int64_t)p > max_n) break;
            int64_t m = i * (int64_t)p;
            spf[m] = p;
            if (p == spf[i]) {
                mu2[m] = 0;
            } else {
                mu2[m] = (int8_t)(-mu2[i]);
            }
        }
    }
    int mism = 0;
    for (int64_t i = 0; i <= max_n; i++) {
        int8_t ip = (i >= 2 && spf[i] == (int32_t)i) ? 1 : 0;
        if (ip != is_prime_ref[i] || mu2[i] != mu_ref[i]) mism++;
        double l_exp = 0.0;
        if (i >= 2) {
            int32_t p = spf[i];
            int64_t t = i;
            while (t % p == 0) t /= p;
            if (t == 1) l_exp = log((double)p);
        }
        if (fabs(l_exp - lam_ref[i]) > 1e-12) mism++;
    }
    free(spf);
    free(mu2);
    free(primes);
    return mism;
}

// Verify sum_{d|n} mu(d) == [n==1] and sum_{d|n} Lambda(d) == log(n) for 1 <= n <= n_lim
EXPORT int verify_dirichlet_identities_c(int n_lim, const int8_t *mu, const double *lam, double *out_max_lam_err) {
    int32_t *smu = (int32_t *)calloc((size_t)(n_lim + 1), sizeof(int32_t));
    double *slam = (double *)calloc((size_t)(n_lim + 1), sizeof(double));
    for (int d = 1; d <= n_lim; d++) {
        int8_t md = mu[d];
        double ld = lam[d];
        for (int m = d; m <= n_lim; m += d) {
            smu[m] += md;
            slam[m] += ld;
        }
    }
    int mism = 0;
    double max_err = 0.0;
    for (int n = 1; n <= n_lim; n++) {
        int exp_mu = (n == 1) ? 1 : 0;
        if (smu[n] != exp_mu) mism++;
        double err = fabs(slam[n] - log((double)n));
        if (err > max_err) max_err = err;
        if (err > 1e-10) mism++;
    }
    *out_max_lam_err = max_err;
    free(smu);
    free(slam);
    return mism;
}

// Build weighted COO edges for Chowla p1*a - p2*b = -1 (or +1 if sign_rhs == 1)
EXPORT int build_z_chowla_weighted_coo_c(
    int M, int sign_rhs,
    int n_p, const int *primes, const double *wp, const double *wa,
    int *out_rows, int *out_cols, double *out_vals, int max_cap
) {
    int nnz = 0;
    for (int i = 0; i < n_p; i++) {
        int64_t p1 = primes[i];
        double w1 = wp[i];
        if (w1 == 0.0) continue;
        for (int j = 0; j < n_p; j++) {
            int64_t p2 = primes[j];
            if (p1 == p2) continue;
            double w2 = wp[j];
            if (w2 == 0.0) continue;
            int64_t x, y;
            if (egcd64(p2, p1, &x, &y) != 1) continue;
            // p1*a - p2*b = sign_rhs (-1 or +1) => p2*b == -sign_rhs (mod p1)
            int64_t b0 = ((-sign_rhs) * x) % p1;
            if (b0 < 0) b0 += p1;
            int64_t L = M;
            int64_t La = ceil_div((int64_t)M * p1 - sign_rhs, p2);
            if (La > L) L = La;
            int64_t R = 2 * (int64_t)M - 1;
            int64_t Ra = floor_div((2 * (int64_t)M - 1) * p1 - sign_rhs, p2);
            if (Ra < R) R = Ra;
            if (L <= R) {
                int64_t bs = b0 + ceil_div(L - b0, p1) * p1;
                for (int64_t b = bs; b <= R; b += p1) {
                    int64_t a = (p2 * b + sign_rhs) / p1;
                    if (a >= M && a < 2 * (int64_t)M) {
                        if (nnz >= max_cap) return -1;
                        int r = (int)(a - M), c = (int)(b - M);
                        double w_ab = sqrt(wa[r] * wa[c]);
                        if (w_ab > 0.0) {
                            out_rows[nnz] = r;
                            out_cols[nnz] = c;
                            out_vals[nnz] = w1 * w2 * w_ab;
                            nnz++;
                        }
                    }
                }
            }
        }
    }
    return nnz;
}

// Build weighted COO edges for Goldbach p1*a + p2*b = N_target (coprime_only=1 filters gcd(a,b)==1)
EXPORT int build_z_goldbach_weighted_coo_c(
    int M, int64_t N_target, int coprime_only,
    int n_p, const int *primes, const double *wp, const double *wa,
    int *out_rows, int *out_cols, double *out_vals, int max_cap
) {
    int nnz = 0;
    for (int i = 0; i < n_p; i++) {
        int64_t p1 = primes[i];
        double w1 = wp[i];
        if (w1 == 0.0) continue;
        for (int j = 0; j < n_p; j++) {
            int64_t p2 = primes[j];
            double w2 = wp[j];
            if (w2 == 0.0) continue;
            double w12 = w1 * w2;
            if (p1 == p2) {
                if (N_target % p1 != 0) continue;
                int64_t qt = N_target / p1;
                int64_t a_lo = M;
                if (qt - (2 * (int64_t)M - 1) > a_lo) a_lo = qt - (2 * (int64_t)M - 1);
                int64_t a_hi = 2 * (int64_t)M - 1;
                if (qt - M < a_hi) a_hi = qt - M;
                for (int64_t a = a_lo; a <= a_hi; a++) {
                    int64_t b = qt - a;
                    if (coprime_only && gcd64(a, b) != 1) continue;
                    int r = (int)(a - M), c = (int)(b - M);
                    double w_ab = sqrt(wa[r] * wa[c]);
                    if (w_ab > 0.0) {
                        if (nnz >= max_cap) return -1;
                        out_rows[nnz] = r;
                        out_cols[nnz] = c;
                        out_vals[nnz] = w12 * w_ab;
                        nnz++;
                    }
                }
                continue;
            }
            int64_t x, y;
            egcd64(p2, p1, &x, &y);
            int64_t b0 = (x % p1) * (N_target % p1);
            b0 %= p1;
            if (b0 < 0) b0 += p1;
            int64_t L = M;
            int64_t La = ceil_div(N_target - (2 * (int64_t)M - 1) * p1, p2);
            if (La > L) L = La;
            int64_t R = 2 * (int64_t)M - 1;
            int64_t Ra = floor_div(N_target - (int64_t)M * p1, p2);
            if (Ra < R) R = Ra;
            if (L <= R) {
                int64_t bs = b0 + ceil_div(L - b0, p1) * p1;
                for (int64_t b = bs; b <= R; b += p1) {
                    int64_t a = (N_target - p2 * b) / p1;
                    if (a >= M && a < 2 * (int64_t)M) {
                        if (coprime_only && gcd64(a, b) != 1) continue;
                        int r = (int)(a - M), c = (int)(b - M);
                        double w_ab = sqrt(wa[r] * wa[c]);
                        if (w_ab > 0.0) {
                            if (nnz >= max_cap) return -1;
                            out_rows[nnz] = r;
                            out_cols[nnz] = c;
                            out_vals[nnz] = w12 * w_ab;
                            nnz++;
                        }
                    }
                }
            }
        }
    }
    return nnz;
}

// Build weighted matrix M[f1, f2](a, b) over ALL n1, n2 in [M, 2M) with n1*a - n2*b = -1
EXPORT void build_weighted_all_mat_c(
    int M, const double *f1, const double *f2, const double *wa, double *out_mat
) {
    memset(out_mat, 0, (size_t)M * (size_t)M * sizeof(double));
    for (int i1 = 0; i1 < M; i1++) {
        double w1 = f1[i1] * wa[i1];
        if (w1 == 0.0) continue;
        int64_t n1 = (int64_t)M + i1;
        for (int i2 = 0; i2 < M; i2++) {
            double w2 = f2[i2] * wa[i2];
            if (w2 == 0.0) continue;
            int64_t n2 = (int64_t)M + i2;
            if (n1 == n2) continue;
            int64_t x, y;
            if (egcd64(n2, n1, &x, &y) != 1) continue;
            int64_t b0 = x % n1;
            if (b0 < 0) b0 += n1;
            int64_t L = M;
            int64_t La = ceil_div((int64_t)M * n1 + 1, n2);
            if (La > L) L = La;
            int64_t R = 2 * (int64_t)M - 1;
            int64_t Ra = floor_div((2 * (int64_t)M - 1) * n1 + 1, n2);
            if (Ra < R) R = Ra;
            if (L <= R) {
                int64_t bs = b0 + ceil_div(L - b0, n1) * n1;
                for (int64_t b = bs; b <= R; b += n1) {
                    int64_t a = (n2 * b - 1) / n1;
                    if (a >= M && a < 2 * (int64_t)M) {
                        int r = (int)(a - M), c = (int)(b - M);
                        out_mat[(size_t)r * (size_t)M + (size_t)c] += w1 * w2 * sqrt(wa[r] * wa[c]);
                    }
                }
            }
        }
    }
}

// Fast C matrix projection: out_mat = (I - B^T B) * M_in * (I - B^T B)
EXPORT void project_dense_mat_c(
    int M, const double *M_in, int nb, const double *basis, double *out_mat
) {
    size_t szM = (size_t)M * (size_t)M;
    memcpy(out_mat, M_in, szM * sizeof(double));
    for (int b = 0; b < nb; b++) {
        const double *u = &basis[(size_t)b * M];
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < M; j++) {
            double dot = 0.0;
            for (int i = 0; i < M; i++) dot += u[i] * out_mat[(size_t)i * M + j];
            for (int i = 0; i < M; i++) out_mat[(size_t)i * M + j] -= u[i] * dot;
        }
    }
    for (int b = 0; b < nb; b++) {
        const double *u = &basis[(size_t)b * M];
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < M; i++) {
            double dot = 0.0;
            for (int j = 0; j < M; j++) dot += out_mat[(size_t)i * M + j] * u[j];
            for (int j = 0; j < M; j++) out_mat[(size_t)i * M + j] -= dot * u[j];
        }
    }
}

// Householder tridiagonalization + QL for symmetric matrix
static void tred2(int n, double *z, double *d, double *e) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * n + k]);
            if (scale == 0.0) {
                e[i] = z[(size_t)i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    z[(size_t)i * n + k] /= scale;
                    h += z[(size_t)i * n + k] * z[(size_t)i * n + k];
                }
                double f = z[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[(size_t)j * n + i] = z[(size_t)i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[(size_t)j * n + k] * z[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[(size_t)k * n + j] * z[(size_t)i * n + k];
                    e[j] = g / h;
                    f += e[j] * z[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[(size_t)i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[(size_t)j * n + k] -= (f * e[k] + g * z[(size_t)i * n + k]);
                }
            }
        } else {
            e[i] = z[(size_t)i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) g += z[(size_t)i * n + k] * z[(size_t)k * n + j];
                for (int k = 0; k <= l; k++) z[(size_t)k * n + j] -= g * z[(size_t)k * n + i];
            }
        }
        d[i] = z[(size_t)i * n + i];
        z[(size_t)i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) z[(size_t)j * n + i] = z[(size_t)i * n + j] = 0.0;
    }
}

static double pythag(double a, double b) {
    double absa = fabs(a), absb = fabs(b);
    if (absa > absb) { double r = absb / absa; return absa * sqrt(1.0 + r * r); }
    if (absb == 0.0) return 0.0;
    double r = absa / absb;
    return absb * sqrt(1.0 + r * r);
}

static int tqli(int n, double *d, double *e, double *z) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    double scale_max = 0.0;
    for (int i = 0; i < n; i++) {
        double v = fabs(d[i]) + fabs(e[i]);
        if (v > scale_max) scale_max = v;
    }
    double *zt = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) zt[(size_t)c * n + r] = z[(size_t)r * n + c];
    }
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m;
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd || fabs(e[m]) <= 1e-14 * scale_max) break;
            }
            if (m == l) break;
            if (iter++ == 200) { free(zt); return -1; }
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                e[i + 1] = (r = pythag(f, g));
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                d[i + 1] = g + (p = s * r); g = c * r - b;
                double *zi0 = &zt[(size_t)i * n];
                double *zi1 = &zt[(size_t)(i + 1) * n];
                for (int k = 0; k < n; k++) {
                    double f1 = zi0[k], f2 = zi1[k];
                    zi1[k] = s * f1 + c * f2;
                    zi0[k] = c * f1 - s * f2;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    for (int c = 0; c < n; c++) {
        for (int r = 0; r < n; r++) z[(size_t)r * n + c] = zt[(size_t)c * n + r];
    }
    free(zt);
    return 0;
}

EXPORT int exact_projected_svd_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L,
    int nbR, const double *B_R,
    int n_top_vecs,
    double *out_sv,
    double *out_U_top,
    double *out_V_top,
    double *out_stats
) {
    size_t szM = (size_t)nrows * (size_t)ncols;
    double *M = (double *)malloc(szM * sizeof(double));
    memcpy(M, M_in, szM * sizeof(double));

    for (int b = 0; b < nbL; b++) {
        const double *u = &B_L[(size_t)b * nrows];
        for (int j = 0; j < ncols; j++) {
            double dot = 0.0;
            for (int i = 0; i < nrows; i++) dot += u[i] * M[(size_t)i * ncols + j];
            for (int i = 0; i < nrows; i++) M[(size_t)i * ncols + j] -= u[i] * dot;
        }
    }
    for (int b = 0; b < nbR; b++) {
        const double *u = &B_R[(size_t)b * ncols];
        for (int i = 0; i < nrows; i++) {
            double dot = 0.0;
            for (int j = 0; j < ncols; j++) dot += M[(size_t)i * ncols + j] * u[j];
            for (int j = 0; j < ncols; j++) M[(size_t)i * ncols + j] -= dot * u[j];
        }
    }

    int use_gram_R = (ncols <= nrows);
    int n = use_gram_R ? ncols : nrows;
    double *G = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *G0 = (double *)malloc((size_t)n * (size_t)n * sizeof(double));

    if (use_gram_R) {
        double *MT = (double *)malloc(szM * sizeof(double));
        for (int r = 0; r < nrows; r++) {
            for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = M[(size_t)r * ncols + c];
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < ncols; i++) {
            const double *mi = &MT[(size_t)i * nrows];
            for (int j = i; j < ncols; j++) {
                const double *mj = &MT[(size_t)j * nrows];
                double s = 0.0;
                for (int r = 0; r < nrows; r++) s += mi[r] * mj[r];
                G[(size_t)i * ncols + j] = G[(size_t)j * ncols + i] = s;
                G0[(size_t)i * ncols + j] = G0[(size_t)j * ncols + i] = s;
            }
        }
        free(MT);
    } else {
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < nrows; i++) {
            const double *mi = &M[(size_t)i * ncols];
            for (int j = i; j < nrows; j++) {
                const double *mj = &M[(size_t)j * ncols];
                double s = 0.0;
                for (int c = 0; c < ncols; c++) s += mi[c] * mj[c];
                G[(size_t)i * nrows + j] = G[(size_t)j * nrows + i] = s;
                G0[(size_t)i * nrows + j] = G0[(size_t)j * nrows + i] = s;
            }
        }
    }

    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < n; i++) {
        tr2 += G0[(size_t)i * n + i];
        tr4 += G0[(size_t)i * n + i] * G0[(size_t)i * n + i];
        for (int j = i + 1; j < n; j++) tr4 += 2.0 * G0[(size_t)i * n + j] * G0[(size_t)i * n + j];
    }

    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *e = (double *)malloc((size_t)n * sizeof(double));
    tred2(n, G, d, e);
    int rc = tqli(n, d, e, G);
    if (rc != 0) { free(M); free(G); free(G0); free(d); free(e); return rc; }

    int *ord = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) ord[i] = i;
    for (int i = 0; i < n - 1; i++) {
        int mx = i;
        for (int j = i + 1; j < n; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
        if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
    }

    double max_res = 0.0;
    for (int k = 0; k < n; k++) {
        int col = ord[k];
        double lam = d[col] > 0.0 ? d[col] : 0.0;
        out_sv[k] = sqrt(lam);
        if (k < n_top_vecs) {
            if (use_gram_R) {
                double *vk = &out_V_top[(size_t)k * ncols];
                double *uk = &out_U_top[(size_t)k * nrows];
                for (int r = 0; r < ncols; r++) vk[r] = G[(size_t)r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < ncols; i++) {
                    double s = 0.0;
                    for (int j = 0; j < ncols; j++) s += G0[(size_t)i * ncols + j] * vk[j];
                    double diff = s - lam * vk[i];
                    r2 += diff * diff;
                }
                double rn = sqrt(r2);
                if (rn > max_res) max_res = rn;
                if (out_sv[k] > 1e-12) {
                    for (int i = 0; i < nrows; i++) {
                        double s = 0.0;
                        for (int j = 0; j < ncols; j++) s += M[(size_t)i * ncols + j] * vk[j];
                        uk[i] = s / out_sv[k];
                    }
                } else {
                    memset(uk, 0, (size_t)nrows * sizeof(double));
                }
            } else {
                double *uk = &out_U_top[(size_t)k * nrows];
                double *vk = &out_V_top[(size_t)k * ncols];
                for (int r = 0; r < nrows; r++) uk[r] = G[(size_t)r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < nrows; i++) {
                    double s = 0.0;
                    for (int j = 0; j < nrows; j++) s += G0[(size_t)i * nrows + j] * uk[j];
                    double diff = s - lam * uk[i];
                    r2 += diff * diff;
                }
                double rn = sqrt(r2);
                if (rn > max_res) max_res = rn;
                if (out_sv[k] > 1e-12) {
                    for (int j = 0; j < ncols; j++) {
                        double s = 0.0;
                        for (int i = 0; i < nrows; i++) s += M[(size_t)i * ncols + j] * uk[i];
                        vk[j] = s / out_sv[k];
                    }
                } else {
                    memset(vk, 0, (size_t)ncols * sizeof(double));
                }
            }
        }
    }
    out_stats[0] = tr2;
    out_stats[1] = tr4;
    out_stats[2] = max_res;
    free(ord); free(M); free(G); free(G0); free(d); free(e);
    return 0;
}

static void proj_orth_vec(int N, int nbasis, const double *basis, double *v) {
    for (int b = 0; b < nbasis; b++) {
        const double *ub = &basis[(size_t)b * N];
        double dot = 0.0;
        for (int i = 0; i < N; i++) dot += v[i] * ub[i];
        for (int i = 0; i < N; i++) v[i] -= dot * ub[i];
    }
}

static void apply_Mperp_coo(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    double amp, const double *u_sp, const double *v_sp,
    int nbasis, const double *basis,
    const double *in_x, double *out_y, double *scratch
) {
    memcpy(scratch, in_x, (size_t)N * sizeof(double));
    proj_orth_vec(N, nbasis, basis, scratch);
    memset(out_y, 0, (size_t)N * sizeof(double));
    for (int e = 0; e < nnz; e++) out_y[rows[e]] += vals[e] * scratch[cols[e]];
    if (amp != 0.0 && u_sp && v_sp) {
        double vdot = 0.0;
        for (int i = 0; i < N; i++) vdot += v_sp[i] * scratch[i];
        double coeff = amp * vdot;
        for (int i = 0; i < N; i++) out_y[i] += coeff * u_sp[i];
    }
    proj_orth_vec(N, nbasis, basis, out_y);
}

static void apply_MperpT_coo(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    double amp, const double *u_sp, const double *v_sp,
    int nbasis, const double *basis,
    const double *in_y, double *out_z, double *scratch
) {
    memcpy(scratch, in_y, (size_t)N * sizeof(double));
    proj_orth_vec(N, nbasis, basis, scratch);
    memset(out_z, 0, (size_t)N * sizeof(double));
    for (int e = 0; e < nnz; e++) out_z[cols[e]] += vals[e] * scratch[rows[e]];
    if (amp != 0.0 && u_sp && v_sp) {
        double udot = 0.0;
        for (int i = 0; i < N; i++) udot += u_sp[i] * scratch[i];
        double coeff = amp * udot;
        for (int i = 0; i < N; i++) out_z[i] += coeff * v_sp[i];
    }
    proj_orth_vec(N, nbasis, basis, out_z);
}

static void compute_sparse_projected_tr2_tr4(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    int nbasis, const double *basis, double *out_tr2, double *out_tr4
) {
    // Coalesce COO into unique CSR & CSC using an N x N scratch matrix (fast for N <= 4096)
    double *Msp = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    for (int e = 0; e < nnz; e++) Msp[(size_t)rows[e] * N + cols[e]] += vals[e];
    int *row_cnt = (int *)calloc((size_t)N, sizeof(int));
    int *col_cnt = (int *)calloc((size_t)N, sizeof(int));
    int nnz_u = 0;
    double tr_M_sq = 0.0;
    for (int r = 0; r < N; r++) {
        const double *mr = &Msp[(size_t)r * N];
        for (int c = 0; c < N; c++) {
            double v = mr[c];
            if (v != 0.0) {
                row_cnt[r]++;
                col_cnt[c]++;
                nnz_u++;
                tr_M_sq += v * v;
            }
        }
    }
    int *row_ptr = (int *)malloc((size_t)(N + 1) * sizeof(int));
    int *col_ptr = (int *)malloc((size_t)(N + 1) * sizeof(int));
    row_ptr[0] = 0; col_ptr[0] = 0;
    for (int i = 0; i < N; i++) {
        row_ptr[i + 1] = row_ptr[i] + row_cnt[i];
        col_ptr[i + 1] = col_ptr[i] + col_cnt[i];
        row_cnt[i] = row_ptr[i];
        col_cnt[i] = col_ptr[i];
    }
    int *row_col = (int *)malloc((size_t)nnz_u * sizeof(int));
    double *row_val = (double *)malloc((size_t)nnz_u * sizeof(double));
    int *col_row = (int *)malloc((size_t)nnz_u * sizeof(int));
    double *col_val = (double *)malloc((size_t)nnz_u * sizeof(double));
    for (int r = 0; r < N; r++) {
        const double *mr = &Msp[(size_t)r * N];
        for (int c = 0; c < N; c++) {
            double v = mr[c];
            if (v != 0.0) {
                int pr = row_cnt[r]++;
                row_col[pr] = c; row_val[pr] = v;
                int pc = col_cnt[c]++;
                col_row[pc] = r; col_val[pc] = v;
            }
        }
    }
    free(Msp); free(row_cnt); free(col_cnt);

    // 1. Exact tr(G0^2) = ||M^T M||_F^2 via Gustavson sparse matmul
    double tr_G0_sq = 0.0;
    #pragma omp parallel reduction(+:tr_G0_sq)
    {
        double *acc = (double *)calloc((size_t)N, sizeof(double));
        int *mark = (int *)malloc((size_t)N * sizeof(int));
        int *touched = (int *)malloc((size_t)N * sizeof(int));
        for (int i = 0; i < N; i++) mark[i] = -1;
        #pragma omp for schedule(dynamic, 16)
        for (int j = 0; j < N; j++) {
            int nt = 0;
            for (int p = col_ptr[j]; p < col_ptr[j + 1]; p++) {
                int r = col_row[p];
                double vrj = col_val[p];
                for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) {
                    int k = row_col[q];
                    if (mark[k] != j) {
                        mark[k] = j;
                        touched[nt++] = k;
                        acc[k] = 0.0;
                    }
                    acc[k] += vrj * row_val[q];
                }
            }
            double s2 = 0.0;
            for (int t = 0; t < nt; t++) {
                double v = acc[touched[t]];
                s2 += v * v;
            }
            tr_G0_sq += s2;
        }
        free(acc); free(mark); free(touched);
    }

    if (nbasis == 0) {
        *out_tr2 = tr_M_sq;
        *out_tr4 = tr_G0_sq;
        free(row_ptr); free(col_ptr); free(row_col); free(row_val); free(col_row); free(col_val);
        return;
    }

    // 2. Exact low-rank correction terms (nbasis x N matrices)
    size_t szBN = (size_t)nbasis * (size_t)N;
    size_t szBB = (size_t)nbasis * (size_t)nbasis;
    double *C = (double *)calloc(szBN, sizeof(double));
    double *BMT = (double *)calloc(szBN, sizeof(double));
    double *E = (double *)calloc(szBN, sizeof(double));
    double *CMT = (double *)calloc(szBN, sizeof(double));
    double *D = (double *)calloc(szBN, sizeof(double));
    double *CCt = (double *)calloc(szBB, sizeof(double));
    double *F = (double *)calloc(szBB, sizeof(double));
    double *BA = (double *)calloc(szBN, sizeof(double));
    double *BABt = (double *)calloc(szBB, sizeof(double));

    for (int b = 0; b < nbasis; b++) {
        const double *ub = &basis[(size_t)b * N];
        double *cb = &C[(size_t)b * N];
        double *bmt_b = &BMT[(size_t)b * N];
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int p = col_ptr[j]; p < col_ptr[j + 1]; p++) s += ub[col_row[p]] * col_val[p];
            cb[j] = s;
        }
        for (int r = 0; r < N; r++) {
            double s = 0.0;
            for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) s += ub[row_col[q]] * row_val[q];
            bmt_b[r] = s;
        }
        double *eb = &E[(size_t)b * N];
        double *cmt_b = &CMT[(size_t)b * N];
        double *db = &D[(size_t)b * N];
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int p = col_ptr[j]; p < col_ptr[j + 1]; p++) s += bmt_b[col_row[p]] * col_val[p];
            eb[j] = s;
        }
        for (int r = 0; r < N; r++) {
            double s = 0.0;
            for (int q = row_ptr[r]; q < row_ptr[r + 1]; q++) s += cb[row_col[q]] * row_val[q];
            cmt_b[r] = s;
        }
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int p = col_ptr[j]; p < col_ptr[j + 1]; p++) s += cmt_b[col_row[p]] * col_val[p];
            db[j] = s;
        }
    }

    double tr_C_sq = 0.0, tr_C_G0_CT = 0.0;
    for (int a = 0; a < nbasis; a++) {
        const double *ca = &C[(size_t)a * N];
        const double *da = &D[(size_t)a * N];
        const double *ua = &basis[(size_t)a * N];
        for (int j = 0; j < N; j++) {
            tr_C_sq += ca[j] * ca[j];
            tr_C_G0_CT += da[j] * ca[j];
        }
        for (int b = 0; b < nbasis; b++) {
            const double *cb = &C[(size_t)b * N];
            double s_cc = 0.0, s_bc = 0.0;
            for (int j = 0; j < N; j++) {
                s_cc += ca[j] * cb[j];
                s_bc += ua[j] * cb[j];
            }
            CCt[(size_t)a * nbasis + b] = s_cc;
            F[(size_t)a * nbasis + b] = s_bc;
        }
    }
    double tr_CCt_sq = 0.0;
    for (size_t i = 0; i < szBB; i++) tr_CCt_sq += CCt[i] * CCt[i];
    double tr_A_sq = tr_G0_sq - 2.0 * tr_C_G0_CT + tr_CCt_sq;

    double tr_BA_sq = 0.0;
    for (int a = 0; a < nbasis; a++) {
        const double *ea = &E[(size_t)a * N];
        const double *fa = &F[(size_t)a * nbasis];
        double *ba_a = &BA[(size_t)a * N];
        for (int j = 0; j < N; j++) {
            double s = ea[j];
            for (int b = 0; b < nbasis; b++) s -= fa[b] * C[(size_t)b * N + j];
            ba_a[j] = s;
            tr_BA_sq += s * s;
        }
    }
    double tr_BABt_sq = 0.0, tr_BABt = 0.0;
    for (int a = 0; a < nbasis; a++) {
        const double *ba_a = &BA[(size_t)a * N];
        for (int b = 0; b < nbasis; b++) {
            const double *ub = &basis[(size_t)b * N];
            double s = 0.0;
            for (int j = 0; j < N; j++) s += ba_a[j] * ub[j];
            BABt[(size_t)a * nbasis + b] = s;
            tr_BABt_sq += s * s;
            if (a == b) tr_BABt += s;
        }
    }

    *out_tr2 = (tr_M_sq - tr_C_sq) - tr_BABt;
    *out_tr4 = tr_A_sq - 2.0 * tr_BA_sq + tr_BABt_sq;

    free(C); free(BMT); free(E); free(CMT); free(D); free(CCt); free(F); free(BA); free(BABt);
    free(row_ptr); free(col_ptr); free(row_col); free(row_val); free(col_row); free(col_val);
}

static int sparse_lanczos_core(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    double amp, const double *u_sp, const double *v_sp,
    int nbasis, const double *basis,
    int k_steps, int n_top, int compute_tr4,
    double *out_sv, double *out_U_top, double *out_V_top, double *out_stats
) {
    double tr2 = 0.0, tr4 = 0.0;
    if (compute_tr4 && amp == 0.0) {
        compute_sparse_projected_tr2_tr4(N, nnz, rows, cols, vals, nbasis, basis, &tr2, &tr4);
    }

    double *Q = (double *)calloc((size_t)(k_steps + 1) * (size_t)N, sizeof(double));
    double *alpha = (double *)calloc((size_t)k_steps, sizeof(double));
    double *beta = (double *)calloc((size_t)(k_steps + 1), sizeof(double));
    double *w = (double *)malloc((size_t)N * sizeof(double));
    double *tmpv = (double *)malloc((size_t)N * sizeof(double));
    double *scr = (double *)malloc((size_t)N * sizeof(double));

    double *q0 = &Q[0];
    for (int i = 0; i < N; i++) q0[i] = sin((i + 1) * 0.718281828) + 0.5 * cos((i + 1) * 1.41421356);
    proj_orth_vec(N, nbasis, basis, q0);
    double nrm = 0.0;
    for (int i = 0; i < N; i++) nrm += q0[i] * q0[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-14) {
        for (int i = 0; i < N; i++) q0[i] /= nrm;
    }

    int actual_k = k_steps;
    for (int j = 0; j < k_steps; j++) {
        const double *qj = &Q[(size_t)j * N];
        apply_Mperp_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, qj, tmpv, scr);
        apply_MperpT_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, tmpv, w, scr);
        double a = 0.0;
        for (int i = 0; i < N; i++) a += qj[i] * w[i];
        alpha[j] = a;
        for (int i = 0; i < N; i++) w[i] -= a * qj[i];
        if (j > 0) {
            const double *qjm = &Q[(size_t)(j - 1) * N];
            double bj = beta[j];
            for (int i = 0; i < N; i++) w[i] -= bj * qjm[i];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int l = 0; l <= j; l++) {
                const double *ql = &Q[(size_t)l * N];
                double dot = 0.0;
                for (int i = 0; i < N; i++) dot += w[i] * ql[i];
                for (int i = 0; i < N; i++) w[i] -= dot * ql[i];
            }
            proj_orth_vec(N, nbasis, basis, w);
        }
        double bn = 0.0;
        for (int i = 0; i < N; i++) bn += w[i] * w[i];
        bn = sqrt(bn);
        beta[j + 1] = bn;
        if (bn < 1e-12) { actual_k = j + 1; break; }
        double *qnp = &Q[(size_t)(j + 1) * N];
        for (int i = 0; i < N; i++) qnp[i] = w[i] / bn;
    }

    double *T = (double *)calloc((size_t)actual_k * (size_t)actual_k, sizeof(double));
    double *d = (double *)malloc((size_t)actual_k * sizeof(double));
    double *e = (double *)malloc((size_t)actual_k * sizeof(double));
    for (int i = 0; i < actual_k; i++) {
        for (int j = 0; j < actual_k; j++) T[(size_t)i * actual_k + j] = (i == j) ? 1.0 : 0.0;
        d[i] = alpha[i];
        e[i] = (i > 0) ? beta[i] : 0.0;
    }
    int rc = tqli(actual_k, d, e, T);
    int *ord = (int *)malloc((size_t)actual_k * sizeof(int));
    for (int i = 0; i < actual_k; i++) ord[i] = i;
    for (int i = 0; i < actual_k - 1; i++) {
        int mx = i;
        for (int j = i + 1; j < actual_k; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
        if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
    }

    double max_res = 0.0;
    int nt = (n_top < actual_k) ? n_top : actual_k;
    for (int k = 0; k < nt; k++) {
        int col = ord[k];
        double lam = d[col] > 0.0 ? d[col] : 0.0;
        out_sv[k] = sqrt(lam);
        double *vk = &out_V_top[(size_t)k * N];
        double *uk = &out_U_top[(size_t)k * N];
        memset(vk, 0, (size_t)N * sizeof(double));
        for (int j = 0; j < actual_k; j++) {
            double c = T[(size_t)j * actual_k + col];
            const double *qj = &Q[(size_t)j * N];
            for (int i = 0; i < N; i++) vk[i] += c * qj[i];
        }
        apply_Mperp_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, vk, tmpv, scr);
        apply_MperpT_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, tmpv, w, scr);
        double r2 = 0.0;
        for (int i = 0; i < N; i++) {
            double diff = w[i] - lam * vk[i];
            r2 += diff * diff;
        }
        double rel = sqrt(r2) / (lam > 1.0 ? lam : 1.0);
        if (k < 5 && rel > max_res) max_res = rel;
        if (out_sv[k] > 1e-12) {
            for (int i = 0; i < N; i++) uk[i] = tmpv[i] / out_sv[k];
        } else {
            memset(uk, 0, (size_t)N * sizeof(double));
        }
    }

    double *pv = (double *)malloc((size_t)N * sizeof(double));
    for (int i = 0; i < N; i++) pv[i] = cos((i + 1) * 1.111) + 0.3 * sin((i + 1) * 2.333);
    proj_orth_vec(N, nbasis, basis, pv);
    double pn = 0.0; for (int i = 0; i < N; i++) pn += pv[i] * pv[i]; pn = sqrt(pn);
    if (pn > 1e-14) for (int i = 0; i < N; i++) pv[i] /= pn;
    double p_lam = 0.0;
    for (int it = 0; it < 120; it++) {
        apply_Mperp_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, pv, tmpv, scr);
        apply_MperpT_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, tmpv, w, scr);
        double wn = 0.0; for (int i = 0; i < N; i++) wn += w[i] * w[i]; wn = sqrt(wn);
        if (wn < 1e-14) { p_lam = 0.0; break; }
        p_lam = 0.0;
        for (int i = 0; i < N; i++) { p_lam += w[i] * pv[i]; pv[i] = w[i] / wn; }
    }

    out_stats[0] = tr2;
    out_stats[1] = tr4;
    out_stats[2] = max_res;
    out_stats[3] = sqrt(p_lam > 0.0 ? p_lam : 0.0);

    free(pv); free(ord); free(T); free(d); free(e);
    free(Q); free(alpha); free(beta); free(w); free(tmpv); free(scr);
    return rc;
}

EXPORT int sparse_lanczos_and_4cycle_c(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    int nbasis, const double *basis, int k_steps, int n_top, int compute_tr4,
    double *out_sv, double *out_U_top, double *out_V_top, double *out_stats
) {
    return sparse_lanczos_core(
        N, nnz, rows, cols, vals, 0.0, NULL, NULL,
        nbasis, basis, k_steps, n_top, compute_tr4,
        out_sv, out_U_top, out_V_top, out_stats
    );
}

EXPORT int sparse_lanczos_rank1_c(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    double amp, const double *u_sp, const double *v_sp,
    int nbasis, const double *basis, int k_steps, int n_top,
    double *out_sv, double *out_U_top, double *out_V_top, double *out_stats
) {
    return sparse_lanczos_core(
        N, nnz, rows, cols, vals, amp, u_sp, v_sp,
        nbasis, basis, k_steps, n_top, 0,
        out_sv, out_U_top, out_V_top, out_stats
    );
}

static inline double eval_w_c(int wt, double x) {
    if (x <= 1.0 || x >= 2.0) return 0.0;
    if (wt == 0) return 1.0; // sharp
    if (wt == 1) { // flattop delta=0.12
        double delta = 0.12;
        if (x < 1.0 + delta) {
            double t = (x - 1.0) / delta;
            double e1 = exp(-1.0 / t);
            return e1 / (e1 + exp(-1.0 / (1.0 - t)));
        }
        if (x > 2.0 - delta) {
            double t = (2.0 - x) / delta;
            double e1 = exp(-1.0 / t);
            return e1 / (e1 + exp(-1.0 / (1.0 - t)));
        }
        return 1.0;
    }
    // gevrey
    double t = 2.0 * x - 3.0;
    return exp(-(t * t) / (1.0 - t * t));
}

// Fast continuum Schwinger-Dyson QVE edge solver on [1,2]^2 for smooth kernel V(x,y)
EXPORT double analytic_qve_unit_c(int w_type, int is_gb, double h_gb, int g_pts) {
    int n_u = 48;
    double du = 1.0 / (double)n_u;
    double *xs = (double *)malloc((size_t)g_pts * sizeof(double));
    double *wx = (double *)malloc((size_t)g_pts * sizeof(double));
    double *us = (double *)malloc((size_t)n_u * sizeof(double));
    double *wu2 = (double *)malloc((size_t)n_u * sizeof(double));
    double *K = (double *)calloc((size_t)g_pts * (size_t)g_pts, sizeof(double));

    for (int i = 0; i < g_pts; i++) {
        xs[i] = 1.0 + (i + 0.5) / (double)g_pts;
        wx[i] = eval_w_c(w_type, xs[i]);
    }
    for (int k = 0; k < n_u; k++) {
        us[k] = 1.0 + (k + 0.5) * du;
        double wv = eval_w_c(w_type, us[k]);
        wu2[k] = wv * wv;
    }

    double tot_k = 0.0;
    for (int i = 0; i < g_pts; i++) {
        if (wx[i] == 0.0) continue;
        double x = xs[i];
        for (int j = 0; j < g_pts; j++) {
            if (wx[j] == 0.0) continue;
            double y = xs[j];
            double acc = 0.0;
            for (int ku = 0; ku < n_u; ku++) {
                double v = is_gb ? ((h_gb - us[ku] * x) / y) : ((us[ku] * x) / y);
                if (v > 1.0 && v < 2.0) {
                    double wv = eval_w_c(w_type, v);
                    acc += wu2[ku] * (wv * wv) / y;
                }
            }
            double val = wx[i] * wx[j] * acc * du;
            K[(size_t)i * g_pts + j] = val;
            tot_k += val;
        }
    }
    if (tot_k <= 1e-18) {
        free(xs); free(wx); free(us); free(wu2); free(K);
        return 2.0;
    }
    double mean_k = tot_k / (double)(g_pts * g_pts);
    double inv_g = 1.0 / (double)g_pts;
    double scale = inv_g / mean_k;
    double row_max = 0.0, col_max = 0.0;
    for (int i = 0; i < g_pts; i++) {
        double rs = 0.0;
        for (int j = 0; j < g_pts; j++) {
            K[(size_t)i * g_pts + j] *= scale;
            rs += K[(size_t)i * g_pts + j];
        }
        if (rs > row_max) row_max = rs;
    }
    for (int j = 0; j < g_pts; j++) {
        double cs = 0.0;
        for (int i = 0; i < g_pts; i++) cs += K[(size_t)i * g_pts + j];
        if (cs > col_max) col_max = cs;
    }
    double lo = 0.0, hi = 2.5 * sqrt(row_max > col_max ? row_max : col_max);
    double *u = (double *)malloc((size_t)g_pts * sizeof(double));
    double *v = (double *)malloc((size_t)g_pts * sizeof(double));
    double *un = (double *)malloc((size_t)g_pts * sizeof(double));
    double *vn = (double *)malloc((size_t)g_pts * sizeof(double));
    for (int bs = 0; bs < 28; bs++) {
        double mid = 0.5 * (lo + hi);
        for (int i = 0; i < g_pts; i++) { u[i] = 1.0 / mid; v[i] = 1.0 / mid; }
        int ok = 1;
        for (int it = 0; it < 100; it++) {
            for (int i = 0; i < g_pts; i++) {
                double s = 0.0;
                for (int j = 0; j < g_pts; j++) s += K[(size_t)i * g_pts + j] * v[j];
                double denom = mid - s;
                if (denom <= 0.0) { ok = 0; break; }
                un[i] = 1.0 / denom;
            }
            if (!ok) break;
            for (int j = 0; j < g_pts; j++) {
                double s = 0.0;
                for (int i = 0; i < g_pts; i++) s += K[(size_t)i * g_pts + j] * un[i];
                double denom = mid - s;
                if (denom <= 0.0) { ok = 0; break; }
                vn[j] = 1.0 / denom;
            }
            if (!ok) break;
            double diff = 0.0;
            for (int i = 0; i < g_pts; i++) {
                double d1 = fabs(un[i] - u[i]), d2 = fabs(vn[i] - v[i]);
                if (d1 > diff) diff = d1;
                if (d2 > diff) diff = d2;
                u[i] = un[i]; v[i] = vn[i];
            }
            if (diff < 1e-7) break;
        }
        if (ok) hi = mid; else lo = mid;
    }
    free(u); free(v); free(un); free(vn);
    free(xs); free(wx); free(us); free(wu2); free(K);
    return hi;
}

// Fast exponential sum evaluation S(alpha) = sum_{d in D} e(alpha * d) over n_alpha test points
EXPORT void eval_exp_sum_grid_c(
    int n_d, const int *elts, int n_alpha, const double *alphas, double *out_mags
) {
    const double two_pi = 6.283185307179586476925286766559;
    #pragma omp parallel for schedule(dynamic, 256)
    for (int k = 0; k < n_alpha; k++) {
        double a = alphas[k];
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n_d; i++) {
            double ang = two_pi * a * (double)elts[i];
            re += cos(ang);
            im += sin(ang);
        }
        out_mags[k] = hypot(re, im);
    }
}

// Fast binary Goldbach pair counter R2_odd(M) for even M <= n_lim, then shifted census R_D(N)
EXPORT void goldbach_shifted_census_c(
    int n_lim, const int8_t *is_prime, int n_d, const int *shifts,
    int *out_r2_odd, int *out_rd
) {
    int *ps = (int *)malloc((size_t)(n_lim / 2 + 16) * sizeof(int));
    int n_p = 0;
    for (int p = 3; p <= n_lim; p += 2) {
        if (is_prime[p]) ps[n_p++] = p;
    }
    memset(out_r2_odd, 0, (size_t)(n_lim + 1) * sizeof(int));
    for (int i = 0; i < n_p; i++) {
        int p1 = ps[i];
        for (int j = i; j < n_p; j++) {
            int s = p1 + ps[j];
            if (s > n_lim) break;
            out_r2_odd[s] += (i == j) ? 1 : 2;
        }
    }
    memset(out_rd, 0, (size_t)(n_lim + 1) * sizeof(int));
    #pragma omp parallel for schedule(dynamic, 256)
    for (int N = 6; N <= n_lim; N += 2) {
        int acc = 0;
        for (int k = 0; k < n_d; k++) {
            int m = N - shifts[k];
            if (m >= 6) acc += out_r2_odd[m];
        }
        out_rd[N] = acc;
    }
    free(ps);
}
"""

_DLL_HANDLES: list[Any] = []


def compile_c_helper() -> tuple[Any, Any]:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required for C99/OpenMP exact verification"
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "exp60_helper.c")
    dll_path = os.path.join(tmpdir, "exp60_helper.dll" if os.name == "nt" else "exp60_helper.so")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_C_HELPER_SRC)
    flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    flags.extend([c_path, "-o", dll_path, "-lm"])
    subprocess.run(flags, check=True)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(os.path.dirname(gcc_path)))
        _DLL_HANDLES.append(os.add_dll_directory(tmpdir))
    lib = ctypes.CDLL(dll_path)

    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.build_z_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_f64p]
    lib.build_z_sieve_c.restype = None

    lib.verify_linear_spf_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_f64p]
    lib.verify_linear_spf_sieve_c.restype = ctypes.c_int

    lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, c_i8p, c_f64p, c_f64p]
    lib.verify_dirichlet_identities_c.restype = ctypes.c_int

    lib.build_z_chowla_weighted_coo_c.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_i32p, c_f64p, c_f64p,
        c_i32p, c_i32p, c_f64p, ctypes.c_int,
    ]
    lib.build_z_chowla_weighted_coo_c.restype = ctypes.c_int

    lib.build_z_goldbach_weighted_coo_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int,
        ctypes.c_int, c_i32p, c_f64p, c_f64p,
        c_i32p, c_i32p, c_f64p, ctypes.c_int,
    ]
    lib.build_z_goldbach_weighted_coo_c.restype = ctypes.c_int

    lib.build_weighted_all_mat_c.argtypes = [ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p]
    lib.build_weighted_all_mat_c.restype = None

    lib.project_dense_mat_c.argtypes = [ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, c_f64p]
    lib.project_dense_mat_c.restype = None

    lib.exact_projected_svd_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.exact_projected_svd_c.restype = ctypes.c_int

    lib.sparse_lanczos_and_4cycle_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.sparse_lanczos_and_4cycle_c.restype = ctypes.c_int

    lib.sparse_lanczos_rank1_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_f64p,
        ctypes.c_double, c_f64p, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.sparse_lanczos_rank1_c.restype = ctypes.c_int

    lib.eval_exp_sum_grid_c.argtypes = [ctypes.c_int, c_i32p, ctypes.c_int, c_f64p, c_f64p]
    lib.eval_exp_sum_grid_c.restype = None

    lib.goldbach_shifted_census_c.argtypes = [ctypes.c_int, c_i8p, ctypes.c_int, c_i32p, c_i32p, c_i32p]
    lib.goldbach_shifted_census_c.restype = None

    lib.analytic_qve_unit_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
    lib.analytic_qve_unit_c.restype = ctypes.c_double

    return lib, tmpdir_obj


# ---------------------------------------------------------------------------
# Section 1: Pure Python Number Theory, Smooth Mellin Bumps, QVE, & C Wrappers
# ---------------------------------------------------------------------------

def python_ref_sieve(max_n: int) -> tuple[list[int], list[int], list[float]]:
    """Independent pure-Python sieve for primes, mu, and Lambda."""
    is_p = [1] * (max_n + 1)
    is_p[0] = is_p[1] = 0
    mu = [1] * (max_n + 1)
    mu[0] = 0
    lam = [0.0] * (max_n + 1)
    for p in range(2, max_n + 1):
        if is_p[p]:
            mu[p] = -1
            lp = math.log(p)
            for m in range(2 * p, max_n + 1, p):
                is_p[m] = 0
                mu[m] = -mu[m]
            p2 = p * p
            if p2 <= max_n:
                for m in range(p2, max_n + 1, p2):
                    mu[m] = 0
            pk = p
            while pk <= max_n:
                lam[pk] = lp
                pk *= p
    return is_p, mu, lam


def bump_sharp(x: float) -> float:
    return 1.0 if 1.0 <= x < 2.0 else 0.0


def bump_gevrey(x: float) -> float:
    """C^infty compactly supported bump on [1, 2], normalized so W(1.5) = 1."""
    if x <= 1.0 or x >= 2.0:
        return 0.0
    t = 2.0 * x - 3.0
    return math.exp(-(t * t) / (1.0 - t * t))


def bump_rcos(x: float) -> float:
    """C^1 raised-cosine bump on [1, 2], W(1.5) = 1."""
    if x <= 1.0 or x >= 2.0:
        return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * (x - 1.0)))


def _phi_step(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    e1 = math.exp(-1.0 / t)
    e2 = math.exp(-1.0 / (1.0 - t))
    return e1 / (e1 + e2)


def bump_flattop(x: float, delta: float = 0.12) -> float:
    """C^infty flat-top dyadic bump supported on [1, 2], equal to 1 on [1+delta, 2-delta]."""
    if x <= 1.0 or x >= 2.0:
        return 0.0
    if x < 1.0 + delta:
        return _phi_step((x - 1.0) / delta)
    if x > 2.0 - delta:
        return _phi_step((2.0 - x) / delta)
    return 1.0


def gram_schmidt(vecs: list[list[float]]) -> list[list[float]]:
    basis: list[list[float]] = []
    for v in vecs:
        w = list(v)
        for _ in range(2):
            for u in basis:
                d = sum(a * b for a, b in zip(w, u))
                if d:
                    w = [a - d * b for a, b in zip(w, u)]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-10:
            inv = 1.0 / nm
            basis.append([x * inv for x in w])
    return basis


def proj_orth(vec: list[float], basis: list[list[float]]) -> list[float]:
    w = list(vec)
    for _ in range(2):
        for ub in basis:
            d = sum(a * b for a, b in zip(w, ub))
            if d:
                w = [a - d * b for a, b in zip(w, ub)]
    return w


def build_legendre_vecs(M: int, deg_max: int) -> list[list[float]]:
    if deg_max < 0:
        return []
    t_vals = [2.0 * ((M + i) / float(M)) - 3.0 for i in range(M)]
    vecs: list[list[float]] = [[1.0] * M]
    if deg_max >= 1:
        vecs.append(t_vals)
    for k in range(2, deg_max + 1):
        p1, p2 = vecs[-1], vecs[-2]
        vecs.append([((2 * k - 1) * t * a - (k - 1) * b) / float(k) for t, a, b in zip(t_vals, p1, p2)])
    return vecs


def tier_params_for_M(M: int) -> tuple[int, int]:
    if M <= 64:
        return 3, 5
    if M <= 128:
        return 4, 7
    if M <= 256:
        return 4, 11
    if M <= 512:
        return 4, 16
    if M <= 1024:
        return 5, 24
    return 5, 32


def build_z_basis(
    M: int,
    L_arch: int,
    D0: int,
    mu_arr: Any,
    sqf_only: bool = False,
    extra_divisors: list[int] | None = None,
    weight_vec: list[float] | None = None,
) -> list[list[float]]:
    """Build orthonormal projection basis on [M, 2M) optionally weighted by sqrt(W(a/M))."""
    vecs: list[list[float]] = []
    if L_arch >= 0:
        vecs.extend(build_legendre_vecs(M, L_arch))
    elif D0 >= 1:
        vecs.append([1.0] * M)

    seen_d: set[int] = {1}
    d_lim = min(D0, M // 2)
    for d in range(2, d_lim + 1):
        if sqf_only and int(mu_arr[d]) == 0:
            continue
        seen_d.add(d)
        vecs.append([1.0 if ((M + i) % d) == 0 else 0.0 for i in range(M)])

    if extra_divisors:
        for d in extra_divisors:
            if 2 <= d <= M // 2 and d not in seen_d:
                seen_d.add(d)
                vecs.append([1.0 if ((M + i) % d) == 0 else 0.0 for i in range(M)])

    if weight_vec is not None:
        sqw = [math.sqrt(max(0.0, w)) for w in weight_vec]
        vecs = [[sqw[i] * v[i] for i in range(M)] for v in vecs]
    return gram_schmidt(vecs)


def build_prim_chi_vecs(M: int, Q0: int) -> list[list[float]]:
    """Build real/imag components of ALL primitive Dirichlet characters chi mod q for 2 <= q <= Q0."""
    vecs: list[list[float]] = []
    for q in range(2, Q0 + 1):
        tmp_q = q
        pp_list: list[tuple[int, int]] = []
        for d in range(2, q + 1):
            if tmp_q % d == 0:
                pe = 1
                while tmp_q % d == 0:
                    tmp_q //= d
                    pe *= d
                pp_list.append((d, pe))

        def pp_chars(p: int, pe: int) -> list[tuple[Any, bool]]:
            if p == 2:
                if pe == 2:
                    return [((lambda x: (1.0 + 0j) if (x % 2) else 0j), False)]
                if pe == 4:
                    return [
                        ((lambda x: (1.0 + 0j) if (x % 2) else 0j), False),
                        ((lambda x: (1.0 + 0j if x % 4 == 1 else -1.0 + 0j) if (x % 2) else 0j), True),
                    ]
                half = pe // 4
                tab: dict[int, tuple[int, int]] = {}
                for a in (0, 1):
                    cur = 1 if a == 0 else pe - 1
                    for b in range(half):
                        tab[cur % pe] = (a, b)
                        cur = (cur * 5) % pe
                out_p2: list[tuple[Any, bool]] = []
                for ca in (0, 1):
                    for cb in range(half):
                        is_prim = (cb % 2 == 1)

                        def mk_p2(ca_: int = ca, cb_: int = cb, tab_: dict[int, tuple[int, int]] = tab, pe_: int = pe, h_: int = half) -> Any:
                            def fn(x: int) -> complex:
                                xm = x % pe_
                                if xm % 2 == 0:
                                    return 0j
                                a, b = tab_[xm]
                                return ((-1) ** (ca_ * a)) * cmath.exp(2j * math.pi * cb_ * b / h_)
                            return fn

                        out_p2.append((mk_p2(), is_prim))
                return out_p2

            phi = (pe // p) * (p - 1)
            g = next(
                gg for gg in range(2, pe)
                if math.gcd(gg, pe) == 1 and len({pow(gg, k, pe) for k in range(phi)}) == phi
            )
            tab_o: dict[int, int] = {}
            cur = 1
            for k in range(phi):
                tab_o[cur] = k
                cur = (cur * g) % pe
            out_o: list[tuple[Any, bool]] = []
            for c in range(phi):
                is_prim = (pe == p and c != 0) or (pe > p and c % p != 0)

                def mk_o(c_: int = c, tab_: dict[int, int] = tab_o, pe_: int = pe, phi_: int = phi) -> Any:
                    def fn(x: int) -> complex:
                        xm = x % pe_
                        if math.gcd(xm, pe_) != 1:
                            return 0j
                        return cmath.exp(2j * math.pi * c_ * tab_[xm] / phi_)
                    return fn

                out_o.append((mk_o(), is_prim))
            return out_o

        char_prod: list[Any] = [lambda x: 1.0 + 0j]
        for p, pe in pp_list:
            pcs = [fn for fn, pr in pp_chars(p, pe) if pr]
            if not pcs:
                char_prod = []
                break
            nxt = []
            for f0 in char_prod:
                for f1 in pcs:
                    nxt.append(lambda x, a=f0, b=f1: a(x) * b(x))
            char_prod = nxt

        for fn in char_prod:
            vals = [fn(M + i) for i in range(M)]
            re = [v.real for v in vals]
            im = [v.imag for v in vals]
            if max(abs(x) for x in re) > 1e-12:
                vecs.append(re)
            if max(abs(x) for x in im) > 1e-12:
                vecs.append(im)
    return vecs


def coprime_active_indices(P: int, M: int, N_val: int, is_prime: Any) -> list[int]:
    bad_ps = [p for p in range(2, min(P, N_val + 1)) if is_prime[p] and (N_val % p) == 0]
    return [i for i in range(M) if all(((M + i) % p) != 0 for p in bad_ps)]


def small_divisors_of_N(N: int, limit: int) -> list[int]:
    return [d for d in range(2, limit + 1) if N % d == 0]


def choose_goldbach_targets(P: int, M: int, is_prime: Any, scale_c: float = 4.0) -> dict[str, int]:
    center = int(round(scale_c * P * M))
    if center % 2 != 0:
        center += 1
    half = center // 2
    q = half
    while q > 3 and not is_prime[q]:
        q -= 1
    if not is_prime[q]:
        q = half + 1
        while not is_prime[q]:
            q += 1
    N_2p = 2 * q
    prim = 210 if center >= 1680 else 30
    k_sm = max(1, round(center / prim))
    N_sm = prim * k_sm
    if N_sm == N_2p:
        N_sm += prim
    N_gen = center + 2
    while N_gen % 3 == 0 or N_gen % 5 == 0 or N_gen == N_2p or N_gen == N_sm or is_prime[N_gen // 2]:
        N_gen += 2
    return {"N_2p": N_2p, "N_gen": N_gen, "N_sm": N_sm}


def build_weighted_chowla_edges_py(
    lib: Any, M: int, primes: list[int], wf: Any, sign_rhs: int = -1
) -> tuple[list[tuple[int, int, float]], list[list[float]]]:
    np = len(primes)
    wp = [float(wf(p / float(M))) for p in primes]
    wa = [float(wf((M + i) / float(M))) for i in range(M)]
    cap = max(128, np * np + 256)
    p_c = (ctypes.c_int * np)(*primes)
    wp_c = (ctypes.c_double * np)(*wp)
    wa_c = (ctypes.c_double * M)(*wa)
    r_c = (ctypes.c_int * cap)()
    c_c = (ctypes.c_int * cap)()
    v_c = (ctypes.c_double * cap)()
    nnz = lib.build_z_chowla_weighted_coo_c(M, sign_rhs, np, p_c, wp_c, wa_c, r_c, c_c, v_c, cap)
    assert nnz >= 0, f"build_z_chowla_weighted_coo_c overflow at M={M}"
    edges = [(r_c[k], c_c[k], v_c[k]) for k in range(nnz)]
    mat: list[list[float]] = []
    if M <= 512:
        mat = [[0.0] * M for _ in range(M)]
        for r, c, val in edges:
            mat[r][c] += val
    return edges, mat


def build_weighted_goldbach_edges_py(
    lib: Any, M: int, N_target: int, primes: list[int], wf: Any, coprime_only: int = 1
) -> tuple[list[tuple[int, int, float]], list[list[float]]]:
    np = len(primes)
    wp = [float(wf(p / float(M))) for p in primes]
    wa = [float(wf((M + i) / float(M))) for i in range(M)]
    cap = max(256, np * np + 2 * M + 256)
    p_c = (ctypes.c_int * np)(*primes)
    wp_c = (ctypes.c_double * np)(*wp)
    wa_c = (ctypes.c_double * M)(*wa)
    r_c = (ctypes.c_int * cap)()
    c_c = (ctypes.c_int * cap)()
    v_c = (ctypes.c_double * cap)()
    nnz = lib.build_z_goldbach_weighted_coo_c(M, N_target, coprime_only, np, p_c, wp_c, wa_c, r_c, c_c, v_c, cap)
    assert nnz >= 0, f"build_z_goldbach_weighted_coo_c overflow at M={M}, N={N_target}"
    edges = [(r_c[k], c_c[k], v_c[k]) for k in range(nnz)]
    mat: list[list[float]] = []
    if M <= 512:
        mat = [[0.0] * M for _ in range(M)]
        for r, c, val in edges:
            mat[r][c] += val
    return edges, mat


def run_c_svd(
    lib: Any,
    mat: list[list[float]],
    basis_L: list[list[float]],
    basis_R: list[list[float]],
    n_top_vecs: int = 4,
) -> dict[str, Any]:
    nrows = len(mat)
    ncols = len(mat[0])
    n_sv = min(nrows, ncols)
    m_flat = (ctypes.c_double * (nrows * ncols))()
    idx = 0
    for row in mat:
        for val in row:
            m_flat[idx] = val
            idx += 1
    nbL = len(basis_L)
    bL_flat = (ctypes.c_double * max(1, nbL * nrows))()
    for bi, bv in enumerate(basis_L):
        base = bi * nrows
        for j, x in enumerate(bv):
            bL_flat[base + j] = x
    nbR = len(basis_R)
    bR_flat = (ctypes.c_double * max(1, nbR * ncols))()
    for bi, bv in enumerate(basis_R):
        base = bi * ncols
        for j, x in enumerate(bv):
            bR_flat[base + j] = x

    nt = min(n_top_vecs, n_sv)
    sv_c = (ctypes.c_double * n_sv)()
    u_c = (ctypes.c_double * max(1, nt * nrows))()
    v_c = (ctypes.c_double * max(1, nt * ncols))()
    st_c = (ctypes.c_double * 3)()

    rc = lib.exact_projected_svd_c(nrows, ncols, m_flat, nbL, bL_flat, nbR, bR_flat, nt, sv_c, u_c, v_c, st_c)
    assert rc == 0, f"exact_projected_svd_c failed rc={rc}"
    return {
        "sv": [sv_c[k] for k in range(n_sv)],
        "U_top": [[u_c[k * nrows + i] for i in range(nrows)] for k in range(nt)],
        "V_top": [[v_c[k * ncols + j] for j in range(ncols)] for k in range(nt)],
        "tr2": st_c[0],
        "tr4": st_c[1],
        "max_eig_res": st_c[2],
    }


def run_c_lanczos_weighted(
    lib: Any,
    N: int,
    edges_rcv: list[tuple[int, int, float]],
    basis: list[list[float]],
    k_steps: int = 200,
    n_top: int = 10,
    compute_tr4: int = 1,
) -> dict[str, Any]:
    nnz = len(edges_rcv)
    rows_c = (ctypes.c_int * max(1, nnz))(*([e[0] for e in edges_rcv] or [0]))
    cols_c = (ctypes.c_int * max(1, nnz))(*([e[1] for e in edges_rcv] or [0]))
    vals_c = (ctypes.c_double * max(1, nnz))(*([e[2] for e in edges_rcv] or [0.0]))
    nb = len(basis)
    b_flat = (ctypes.c_double * max(1, nb * N))()
    for bi, bv in enumerate(basis):
        base = bi * N
        for j, x in enumerate(bv):
            b_flat[base + j] = x
    sv_c = (ctypes.c_double * n_top)()
    u_c = (ctypes.c_double * (n_top * N))()
    v_c = (ctypes.c_double * (n_top * N))()
    st_c = (ctypes.c_double * 4)()
    rc = lib.sparse_lanczos_and_4cycle_c(
        N, nnz, rows_c, cols_c, vals_c,
        nb, b_flat, k_steps, n_top, compute_tr4,
        sv_c, u_c, v_c, st_c,
    )
    assert rc == 0, f"sparse_lanczos_and_4cycle_c failed rc={rc}"
    return {
        "sv": [sv_c[k] for k in range(n_top)],
        "U_top": [[u_c[k * N + i] for i in range(N)] for k in range(n_top)],
        "V_top": [[v_c[k * N + j] for j in range(N)] for k in range(n_top)],
        "tr2": st_c[0],
        "tr4": st_c[1],
        "max_ritz_res": st_c[2],
        "power_sv1": st_c[3],
    }


def run_c_lanczos_rank1_weighted(
    lib: Any,
    N: int,
    edges_rcv: list[tuple[int, int, float]],
    amp: float,
    u_sp: list[float],
    v_sp: list[float],
    basis: list[list[float]],
    k_steps: int = 160,
    n_top: int = 2,
) -> dict[str, Any]:
    nnz = len(edges_rcv)
    rows_c = (ctypes.c_int * max(1, nnz))(*([e[0] for e in edges_rcv] or [0]))
    cols_c = (ctypes.c_int * max(1, nnz))(*([e[1] for e in edges_rcv] or [0]))
    vals_c = (ctypes.c_double * max(1, nnz))(*([e[2] for e in edges_rcv] or [0.0]))
    u_c_in = (ctypes.c_double * N)(*u_sp)
    v_c_in = (ctypes.c_double * N)(*v_sp)
    nb = len(basis)
    b_flat = (ctypes.c_double * max(1, nb * N))()
    for bi, bv in enumerate(basis):
        base = bi * N
        for j, x in enumerate(bv):
            b_flat[base + j] = x
    sv_c = (ctypes.c_double * n_top)()
    u_c = (ctypes.c_double * (n_top * N))()
    v_c = (ctypes.c_double * (n_top * N))()
    st_c = (ctypes.c_double * 4)()
    rc = lib.sparse_lanczos_rank1_c(
        N, nnz, rows_c, cols_c, vals_c,
        amp, u_c_in, v_c_in,
        nb, b_flat, k_steps, n_top,
        sv_c, u_c, v_c, st_c,
    )
    assert rc == 0, f"sparse_lanczos_rank1_c failed rc={rc}"
    return {"sv": [sv_c[k] for k in range(n_top)], "max_ritz_res": st_c[2], "power_sv1": st_c[3]}


_QVE_CACHE: dict[tuple[str, int, float], float] = {}


def compute_analytic_qve_edge(
    lib: Any, wname: str, tr2: float, neff: int, h_gb: float | None = None, g_pts: int = 48
) -> float:
    """
    Solve the continuum Schwinger-Dyson Quadratic Vector Equation (QVE) on [1, 2]^2
    via compiled C helper and scale exactly by sqrt(tr2 / neff).
    """
    if tr2 <= 1e-18:
        return 0.0
    w_type = 0 if wname == "sharp" else (1 if wname == "flattop" else 2)
    is_gb = 0 if h_gb is None else 1
    h_key = 0.0 if h_gb is None else round(h_gb, 3)
    key = (wname, is_gb, h_key)
    if key not in _QVE_CACHE:
        _QVE_CACHE[key] = lib.analytic_qve_unit_c(w_type, is_gb, float(h_key), g_pts)
    return _QVE_CACHE[key] * math.sqrt(tr2 / float(max(1, neff)))


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else 0.0


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Integer Sieve, Sidon D_{B2}^Z, & Plancherel / Mellin Check
# ---------------------------------------------------------------------------

def build_db2_z(p: int, K: int) -> list[int]:
    """D_{B2}^Z(p; K) = {a + K * (a^2 mod p) : 1 <= a <= p-1}."""
    return [a + K * ((a * a) % p) for a in range(1, p)]


def is_sidon_b2_py(elts: list[int]) -> bool:
    seen: set[int] = set()
    n = len(elts)
    for i in range(n):
        ei = elts[i]
        for j in range(i, n):
            s = ei + elts[j]
            if s in seen:
                return False
            seen.add(s)
    return True


def run_part0_verification(lib: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Ground-Truth Integer Sieve (<= 8.5e6), Sidon B_2 Proof & Verification, & Plancherel/Mellin Check")
    print("=" * 118)

    max_n = 9_600_000  # > 2.25 * 2048^2 = 9,437,184 and <= 10^7
    is_prime = (ctypes.c_int8 * (max_n + 1))()
    mu_arr = (ctypes.c_int8 * (max_n + 1))()
    lam_arr = (ctypes.c_double * (max_n + 1))()
    lib.build_z_sieve_c(max_n, is_prime, mu_arr, lam_arr)

    spf_mism = lib.verify_linear_spf_sieve_c(max_n, is_prime, mu_arr, lam_arr)
    assert spf_mism == 0, f"Linear SPF sieve mismatch count = {spf_mism}"

    py_chk = 250_000
    py_ip, py_mu, py_lam = python_ref_sieve(py_chk)
    py_mism = 0
    for n in range(py_chk + 1):
        if int(is_prime[n]) != py_ip[n] or int(mu_arr[n]) != py_mu[n] or abs(float(lam_arr[n]) - py_lam[n]) > 1e-12:
            py_mism += 1
    assert py_mism == 0, f"Python sieve mismatch = {py_mism}"

    dir_lim = 200_000
    max_lam_err = ctypes.c_double(0.0)
    dir_mism = lib.verify_dirichlet_identities_c(dir_lim, mu_arr, lam_arr, ctypes.byref(max_lam_err))
    assert dir_mism == 0, f"Dirichlet identity mismatch = {dir_mism}"

    print(f"  [0A] Integer Sieve (N_max={max_n:,} > 2*2048^2): C-vs-Linear-SPF ({max_n+1:,} x3, 0 mism) | "
          f"Python ref (0..{py_chk:,}, 0 mism) | sum mu=[n=1] & sum Lam=ln n (n<=200k, 0 mism, max|err|={max_lam_err.value:.2e}).")

    # 0B: Exact Sidon B_2 verification for D_{B2}^Z(p; K)
    # Theorem: For any odd prime p and ANY integer K >= 2p - 3, D_{B2}^Z(p; K) is a Sidon (B_2) set:
    #   (a1+a2) - (a3+a4) = K * ((r3+r4)-(r1+r2)) with |(a1+a2)-(a3+a4)| <= 2p - 4 < K forces
    #   a1+a2 = a3+a4 and a1^2+a2^2 === a3^2+a4^2 (mod p) => 2 a1 a2 === 2 a3 a4 (mod p) => {a1,a2}={a3,a4}.
    sidon_primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 67, 127, 251]
    sidon_checks = 0
    print("\n  [0B] Integer Sidon B_2 Proof & Verification for D_{B2}^Z(p; K) = {a + K(a^2 mod p) : 1<=a<=p-1}:")
    print(f"       {'p':>4s} {'|D|':>4s} {'2p-3(proved)':>12s} {'K_min':>6s} {'K_all':>6s} | {'K=2p-3':>7s} {'K=2p':>7s} {'K=2p+1':>7s} {'max(D)@2p+1':>12s}")
    print("       " + "-" * 84)
    for p in sidon_primes:
        assert is_prime[p] == 1 and p % 2 == 1
        for K_test in (2 * p - 3, 2 * p - 1, 2 * p, 2 * p + 1):
            elts = build_db2_z(p, K_test)
            assert len(elts) == p - 1 and len(set(elts)) == p - 1
            assert is_sidon_b2_py(elts), f"Sidon failure at p={p}, K={K_test}"
            sidon_checks += (p * (p - 1)) // 2

        k_min_str = "-"
        k_all_str = "-"
        if p <= 67:
            flags = [is_sidon_b2_py(build_db2_z(p, K)) for K in range(1, 2 * p - 1)]
            k_min = next(K for K, ok in enumerate(flags, start=1) if ok)
            k_all = next(K for K in range(1, 2 * p - 1) if all(flags[K - 1:]))
            k_min_str = str(k_min)
            k_all_str = str(k_all)
        max_d = max(build_db2_z(p, 2 * p + 1))
        print(f"       {p:4d} {p-1:4d} {2*p-3:12d} {k_min_str:>6s} {k_all_str:>6s} | {'PASS':>7s} {'PASS':>7s} {'PASS':>7s} {max_d:12,d}")

    # 0C: Discrete Plancherel/Parseval & Mellin tail decay on M = 64, 128, 256
    planch_checks = 0
    max_planch_err = 0.0
    print("\n  [0C] Discrete Plancherel/Parseval & Smooth-Mellin Tail Decay Check (M = 64, 128, 256):")
    print(f"       {'M':>4s} {'Weight':10s} {'||w||_2^2':>11s} {'Planch_err':>11s} | {'|W~(t=0)|':>9s} {'|W~(t=15)|':>10s} {'|W~(t=45)|':>10s} {'|W~(t=90)|':>10s}")
    print("       " + "-" * 86)
    for M in (64, 128, 256):
        for wname, wf in [("sharp", bump_sharp), ("flattop", bump_flattop), ("gevrey", bump_gevrey), ("rcos", bump_rcos)]:
            w = [wf((M + i) / float(M)) for i in range(M)]
            l2_phys = sum(x * x for x in w)
            # Exact DFT Parseval check on M points: (1/M) sum_k |sum_j w_j e(j*k/M)|^2 == sum_j w_j^2
            l2_freq = 0.0
            for k in range(M):
                acc = sum(w[j] * cmath.exp(2j * math.pi * j * k / M) for j in range(M))
                l2_freq += (acc.real * acc.real + acc.imag * acc.imag)
            l2_freq /= float(M)
            err = abs(l2_phys - l2_freq)
            max_planch_err = max(max_planch_err, err)
            assert err < 1e-10, f"Plancherel mismatch M={M}, {wname}: {err}"
            planch_checks += 1
            # Mellin transform W~(it) = (1/M) sum_a W(a/M) (a/M)^{it} / W~(0)
            w0 = sum(w)
            m_vals = []
            for t in (0.0, 15.0, 45.0, 90.0):
                acc = sum(w[i] * cmath.exp(1j * t * math.log((M + i) / float(M))) for i in range(M))
                m_vals.append(abs(acc) / w0)
            print(f"       {M:4d} {wname:10s} {l2_phys:11.4f} {err:11.2e} | {m_vals[0]:9.4f} {m_vals[1]:10.5f} {m_vals[2]:10.5f} {m_vals[3]:10.5f}")

    dt = time.perf_counter() - t0
    print(f"\n  [Part 0 PASS] {max_n+1:,} sieve checks, {sidon_checks:,} Sidon pair checks, {planch_checks} Plancherel checks "
          f"(max err={max_planch_err:.2e}; 0 mismatches) in {dt:.2f}s.\n")
    return {
        "max_n": max_n,
        "is_prime": is_prime,
        "mu_arr": mu_arr,
        "lam_arr": lam_arr,
        "sieve_checks": max_n + 1 + py_chk + 1 + dir_lim,
        "sidon_checks": sidon_checks,
        "planch_checks": planch_checks,
    }


# ---------------------------------------------------------------------------
# Section 3: Part A -- [A1] Smooth Mellin Cutoff & [A2] Type II Extremizer Hunt
# ---------------------------------------------------------------------------

def run_part_a_mellin_and_typeII(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART A] [A1] Smooth-Mellin SL_2(Z)-Bezout (M=256..2048) & [A2] (chi_q + a^{it})^perp Type II Extremizer Hunt")
    print("=" * 118)

    is_prime = p0["is_prime"]
    mu_arr = p0["mu_arr"]
    lam_arr = p0["lam_arr"]
    rng = random.Random(20261214)

    # -----------------------------------------------------------------------
    # [A1] Smooth Mellin Cutoff Test (M = 256, 512, 1024, 2048)
    # -----------------------------------------------------------------------
    print("\n  [A1] Smooth Mellin Cutoff Test (M = 256, 512, 1024, 2048): Sharp vs Flattop C^inf vs Gevrey C^inf")
    print("       Baselines: MP_hom = 2*sqrt(Tr2/Neff), MP_QVE = Continuum Smooth Schwinger-Dyson Edge, MP_RMT = Rademacher Sign-Flip")
    print(f"       {'M':>5s} {'Target':7s} {'Weight':8s} {'nnz':>7s} | {'sv1':>7s} {'MP_hom':>7s} {'sv1/hom':>7s} "
          f"{'MP_QVE':>7s} {'sv1/QVE':>7s} {'MP_RMT':>7s} {'sv1/RMT':>7s} | {'Tr4/MP_sp':>9s} {'|<v1,mu>|':>9s}")
    print("       " + "-" * 116)

    a1_records: dict[tuple[int, str, str], dict[str, float]] = {}
    a1_Ms = [256, 512, 1024, 2048]
    for M in a1_Ms:
        primes_M = [p for p in range(M, 2 * M) if is_prime[p]]
        L_arch, D0 = tier_params_for_M(M)
        gt4 = choose_goldbach_targets(M, M, is_prime, scale_c=4.0)
        gt3 = choose_goldbach_targets(M, M, is_prime, scale_c=3.0)
        gt45 = choose_goldbach_targets(M, M, is_prime, scale_c=4.5)

        mu_vec = [float(mu_arr[M + i]) for i in range(M)]
        mu_nm = math.sqrt(sum(x * x for x in mu_vec))
        mu_unit = [x / mu_nm for x in mu_vec]

        targets = [
            ("Chowla", None, None),
            ("N_gen", gt4["N_gen"], gt4["N_gen"] / float(M * M)),
            ("N_low3", gt3["N_2p"], gt3["N_2p"] / float(M * M)),
            ("N_mid", gt45["N_2p"], gt45["N_2p"] / float(M * M)),
        ]
        for tname, N_val, h_gb in targets:
            # Verify p1*a - p2*b = +1 exact transpose identity on sharp Chowla at M=256
            if tname == "Chowla" and M == 256:
                _, m_neg = build_weighted_chowla_edges_py(lib, M, primes_M, bump_sharp, sign_rhs=-1)
                _, m_pos = build_weighted_chowla_edges_py(lib, M, primes_M, bump_sharp, sign_rhs=+1)
                trans_mism = sum(1 for r in range(M) for c in range(M) if abs(m_neg[r][c] - m_pos[c][r]) > 1e-12)
                assert trans_mism == 0, f"Chowla +-1 transpose mismatch: {trans_mism}"

            act = list(range(M)) if N_val is None else coprime_active_indices(M, M, N_val, is_prime)
            for wname, wf in [("sharp", bump_sharp), ("flattop", bump_flattop), ("gevrey", bump_gevrey)]:
                wa = [wf((M + i) / float(M)) for i in range(M)]
                basis_w = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False, weight_vec=wa if wname != "sharp" else None)
                if N_val is None:
                    edges, mat = build_weighted_chowla_edges_py(lib, M, primes_M, wf, sign_rhs=-1)
                else:
                    edges, mat = build_weighted_goldbach_edges_py(lib, M, N_val, primes_M, wf, coprime_only=1)

                # Effective active count where wa[i] > 0
                act_w = [i for i in act if wa[i] > 1e-12]
                rank_act = len(gram_schmidt([[bv[i] for i in act_w] for bv in basis_w])) if N_val is not None else len(basis_w)
                Neff = max(1, len(act_w) - rank_act)

                if M <= 512:
                    res = run_c_svd(lib, mat, basis_w, basis_w, n_top_vecs=2)
                    if M == 256 and tname in ("Chowla", "N_low3"):
                        res_chk = run_c_lanczos_weighted(lib, M, edges, basis_w, k_steps=160, n_top=2, compute_tr4=1)
                        assert abs(res["tr2"] - res_chk["tr2"]) < 1e-8 * max(1.0, res["tr2"]), (res["tr2"], res_chk["tr2"])
                        assert abs(res["tr4"] - res_chk["tr4"]) < 1e-7 * max(1.0, res["tr4"]), (res["tr4"], res_chk["tr4"])
                        assert abs(res["sv"][0] - res_chk["sv"][0]) < 1e-6 * max(1.0, res["sv"][0])
                    if M <= 256:
                        m_rmt = [[mat[r][c] * (1.0 if rng.random() < 0.5 else -1.0) for c in range(M)] for r in range(M)]
                        res_rmt = run_c_svd(lib, m_rmt, basis_w, basis_w, n_top_vecs=1)
                    else:
                        edges_rmt = [(r, c, v * (1.0 if rng.random() < 0.5 else -1.0)) for r, c, v in edges]
                        res_rmt = run_c_lanczos_weighted(lib, M, edges_rmt, basis_w, k_steps=120, n_top=2, compute_tr4=0)
                else:
                    res = run_c_lanczos_weighted(lib, M, edges, basis_w, k_steps=140, n_top=4, compute_tr4=1)
                    assert abs(res["sv"][0] - res["power_sv1"]) < 0.02 * max(1.0, res["sv"][0])
                    edges_rmt = [(r, c, v * (1.0 if rng.random() < 0.5 else -1.0)) for r, c, v in edges]
                    res_rmt = run_c_lanczos_weighted(lib, M, edges_rmt, basis_w, k_steps=110, n_top=2, compute_tr4=0)

                sv1 = res["sv"][0]
                tr2, tr4 = res["tr2"], res["tr4"]
                mp_hom = 2.0 * math.sqrt(max(1e-12, tr2) / float(Neff))
                mp_sp = 2.0 * (tr2 ** 2) / float(Neff) + tr2
                mp_qve = compute_analytic_qve_edge(lib, wname, tr2, Neff, h_gb=h_gb, g_pts=48)
                mp_rmt = res_rmt["sv"][0]
                v1 = res["V_top"][0]
                mu_ov = abs(sum(a * b for a, b in zip(v1, mu_unit)))

                rec = {
                    "sv1": sv1, "mp_hom": mp_hom, "mp_qve": mp_qve, "mp_rmt": mp_rmt,
                    "sv1_hom": sv1 / mp_hom, "sv1_qve": sv1 / max(1e-12, mp_qve),
                    "sv1_rmt": sv1 / max(1e-12, mp_rmt),
                    "tr4_mpsp": tr4 / max(1e-12, mp_sp), "mu_ov": mu_ov,
                }
                a1_records[(M, tname, wname)] = rec
                print(f"       {M:5d} {tname:7s} {wname:8s} {len(edges):7d} | {sv1:7.4f} {mp_hom:7.4f} {rec['sv1_hom']:7.4f} "
                      f"{mp_qve:7.4f} {rec['sv1_qve']:7.4f} {mp_rmt:7.4f} {rec['sv1_rmt']:7.4f} | {rec['tr4_mpsp']:9.4f} {mu_ov:9.4f}")

    # -----------------------------------------------------------------------
    # [A2] Integer a^{it} + Primitive chi_q Orthogonal Type II Extremizer Hunt
    # -----------------------------------------------------------------------
    print("\n  [A2] Integer a^{it} + Primitive chi_q Orthogonal Type II Extremizer Hunt (M = 128, 256, 512):")

    # Precompute multiplicative sequences up to 1024: Liouville, GL_2 CM Z[i], Cubic Eisenstein Z[omega]
    N_seq = 1024
    liouv = [1] * (N_seq + 1)
    liouv[0] = 0
    for p in range(2, N_seq + 1):
        if is_prime[p]:
            pk = p
            while pk <= N_seq:
                for m in range(pk, N_seq + 1, pk):
                    liouv[m] = -liouv[m]
                pk *= p

    def build_cm_hecke(mode: str) -> list[float]:
        ap_map: dict[int, float] = {}
        for p in range(2, N_seq + 1):
            if not is_prime[p]:
                continue
            if mode == "zi":
                if p == 2 or p % 4 == 3:
                    ap_map[p] = 0.0
                else:
                    for x in range(1, math.isqrt(p) + 1):
                        y2 = p - x * x
                        y = math.isqrt(y2)
                        if y * y == y2:
                            ap_map[p] = 2.0 * (x ** 4 - 6 * (x ** 2) * (y ** 2) + y ** 4) / float(p * p)
                            break
            else:
                if p == 3 or p % 3 == 2:
                    ap_map[p] = 0.0
                else:
                    for v in range(1, math.isqrt(p // 3) + 1):
                        u2 = p - 3 * v * v
                        u = math.isqrt(u2)
                        if u * u == u2:
                            re3 = float(u ** 3 - 9 * u * (v ** 2))
                            im3 = float(3 * (u ** 2) * v - 3 * (v ** 3)) * math.sqrt(3.0)
                            ap_map[p] = 2.0 * (re3 * re3 - im3 * im3) / float(p ** 3)
                            break
        seq = [0.0] * (N_seq + 1)
        seq[1] = 1.0
        for n in range(2, N_seq + 1):
            tn = n
            val = 1.0
            d = 2
            while d * d <= tn:
                if tn % d == 0:
                    e = 0
                    while tn % d == 0:
                        tn //= d
                        e += 1
                    ap = ap_map[d]
                    if mode == "zi":
                        chi = 0.0 if d == 2 else (1.0 if d % 4 == 1 else -1.0)
                    else:
                        chi = 0.0 if d == 3 else (1.0 if d % 3 == 1 else -1.0)
                    c0, c1 = 1.0, ap
                    for _ in range(2, e + 1):
                        c0, c1 = c1, ap * c1 - chi * c0
                    val *= c1
                d += 1
            if tn > 1:
                val *= ap_map[tn]
            seq[n] = val
        return seq

    hecke_zi = build_cm_hecke("zi")
    cubic_eisen = build_cm_hecke("eisen")

    def leg_q(q: int) -> Any:
        return lambda x: 0.0 if x % q == 0 else (1.0 if pow(x % q, (q - 1) // 2, q) == 1 else -1.0)

    dt_nyq = 2.0 * math.pi / math.log(2.0)
    T0 = 3.0 * dt_nyq  # ~27.19

    # Track A2a: Vector-Side Rayleigh & L^4 energy on smooth prime Chowla M^{Z,sm}_perp (M = 128, 256, 512)
    print("\n  [A2a] Vector-Side Type II & Multiplicative Extremizer Hunt on Smooth Prime M^{Z,sm}_perp (flattop C^inf):")
    print(f"       {'M':>4s} {'dimV':>5s} {'MP_sm':>6s} | {'Seq':22s} {'Ray_raw':>7s} {'Ray_full':>8s} {'L2_full':>7s} {'L2/MP':>6s} {'L4_full':>7s}")
    print("       " + "-" * 94)

    a2a_max_l2_mp: dict[int, float] = {}
    a2a_var_mp: dict[int, float] = {}
    for M in (128, 256, 512):
        primes_M = [p for p in range(M, 2 * M) if is_prime[p]]
        L_arch, D0 = tier_params_for_M(M)
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        _, mat_sm = build_weighted_chowla_edges_py(lib, M, primes_M, bump_flattop, sign_rhs=-1)
        b_base = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False, weight_vec=wa)
        Q0 = 8 if M == 128 else (11 if M == 256 else 13)
        chi_vecs = build_prim_chi_vecs(M, Q0)
        ait_vecs = []
        for k in range(1, 7):
            t = 0.5 * k * dt_nyq
            ait_vecs.append([math.cos(t * math.log((M + i) / float(M))) for i in range(M)])
            ait_vecs.append([math.sin(t * math.log((M + i) / float(M))) for i in range(M)])
        sqw = [math.sqrt(wa[i]) for i in range(M)]
        b_full = gram_schmidt(b_base + [[sqw[i] * v[i] for i in range(M)] for v in (chi_vecs + ait_vecs)])

        r_sm = run_c_svd(lib, mat_sm, b_full, b_full, n_top_vecs=2)
        mp_sm = 2.0 * math.sqrt(r_sm["tr2"] / max(1, M - len(b_full)))

        # Build projected matrix M_perp explicitly via fast C helper
        m_flat = (ctypes.c_double * (M * M))(*[val for row in mat_sm for val in row])
        nb_f = len(b_full)
        bf_flat = (ctypes.c_double * (nb_f * M))(*[val for bv in b_full for val in bv])
        mpr_flat = (ctypes.c_double * (M * M))()
        lib.project_dense_mat_c(M, m_flat, nb_f, bf_flat, mpr_flat)
        M_pr = [[mpr_flat[r * M + c] for c in range(M)] for r in range(M)]

        U1 = max(2, int(0.5 * math.sqrt(M)))
        U2 = min(M // 2, int(2.0 * math.sqrt(M)))

        def conv_II_vec(afn: Any, bfn: Any) -> list[float]:
            out = [0.0] * M
            for i in range(M):
                a = M + i
                s = 0.0
                for u in range(U1, U2 + 1):
                    if a % u == 0:
                        w = a // u
                        if 2 <= w <= M:
                            s += afn(u) * bfn(w)
                out[i] = s
            return out

        rng_ii = random.Random(1000 + M)
        rad_a = [0.0] + [1.0 if rng_ii.random() < 0.5 else -1.0 for _ in range(2 * M)]
        rad_b = [0.0] + [1.0 if rng_ii.random() < 0.5 else -1.0 for _ in range(2 * M)]
        q_med = next(q for q in range(Q0 + 1, M) if is_prime[q])
        t_meps = 4.0 * (M ** 0.35)

        seq_list = [
            ("II_vaughan(mu*Lam)", conv_II_vec(lambda u: float(mu_arr[u]), lambda w: float(lam_arr[w]))),
            ("II_rademacher", conv_II_vec(lambda u: rad_a[u], lambda w: rad_b[w])),
            (f"II_chi{q_med}(med_q)", conv_II_vec(leg_q(q_med), leg_q(q_med))),
            (f"II_ait_hi(t={t_meps:.1f})", conv_II_vec(lambda u: math.cos(t_meps * math.log(u)), lambda w: math.cos(t_meps * math.log(w)))),
            ("Direct_GL2_CM_Z[i]", [hecke_zi[M + i] for i in range(M)]),
            ("Direct_Cubic_Eisen", [cubic_eisen[M + i] for i in range(M)]),
            ("Direct_Liouville", [float(liouv[M + i]) for i in range(M)]),
            ("Direct_mu2(-mu(n-1))", [float(-mu_arr[M + i - 1]) for i in range(M)]),
        ]

        mx_l2 = 0.0
        for sname, vec in seq_list:
            vn = math.sqrt(max(1e-12, sum(x * x for x in vec)))
            vu = [x / vn for x in vec]
            mv_raw = [sum(mat_sm[r][c] * vu[c] for c in range(M)) for r in range(M)]
            ray_raw = abs(sum(a * b for a, b in zip(vu, mv_raw)))

            vp = proj_orth(vec, b_full)
            vpn = math.sqrt(max(1e-12, sum(x * x for x in vp)))
            vpu = [x / vpn for x in vp]
            mv = [sum(M_pr[r][c] * vpu[c] for c in range(M)) for r in range(M)]
            mtmv = [sum(M_pr[r][c] * mv[r] for r in range(M)) for c in range(M)]
            ray_full = abs(sum(a * b for a, b in zip(vpu, mv)))
            l2_full = math.sqrt(sum(x * x for x in mv))
            l4_full = math.sqrt(sum(x * x for x in mtmv))
            mx_l2 = max(mx_l2, l2_full / mp_sm)
            print(f"       {M:4d} {len(b_full):5d} {mp_sm:6.3f} | {sname:22s} {ray_raw:7.4f} {ray_full:8.4f} "
                  f"{l2_full:7.4f} {l2_full/mp_sm:6.3f} {l4_full:7.4f}")

        # Variational Type II subspace supremum max_{alpha} ||M_perp (alpha * beta)_perp||_2
        cols_C = []
        for u in range(U1, U2 + 1):
            col = [float(lam_arr[a // u]) if (a % u == 0 and 2 <= a // u <= M) else 0.0 for a in range(M, 2 * M)]
            cols_C.append(proj_orth(col, b_full))
        C_orth = gram_schmidt(cols_C)
        MC = [[sum(M_pr[i][j] * col[j] for j in range(M)) for i in range(M)] for col in C_orth]
        r_dim = len(C_orth)
        G_mc = [[sum(MC[k1][i] * MC[k2][i] for i in range(M)) for k2 in range(r_dim)] for k1 in range(r_dim)]
        rG = run_c_svd(lib, G_mc, [], [], n_top_vecs=1)
        var_l2 = math.sqrt(rG["sv"][0])
        a2a_max_l2_mp[M] = mx_l2
        a2a_var_mp[M] = var_l2 / mp_sm
        print(f"       {M:4d} {len(b_full):5d} {mp_sm:6.3f} | {'Var_TypeII(beta=Lam)':22s} {'-':>7s} {'-':>8s} "
              f"{var_l2:7.4f} {var_l2/mp_sm:6.3f} {'-':>7s}  (dim_II={r_dim}, global sv1={r_sm['sv'][0]:.3f})")

    # Track A2b: Prime-Side Bilinear Operator M^{Z,sm}[f_II, f_II]_perp (direct Z-transfer of exp51)
    print("\n  [A2b] Prime-Side Bilinear Operator M^{Z,sm}[f, f]_perp Scaling (RMS(f)=1; Testing (chi_q + a^{it})^perp vs High-t Phase):")
    print(f"       {'M':>4s} {'Neff':>5s} | {'Prime-Side Model':26s} {'sv1_perp':>9s} {'MP_edge':>8s} {'sv1/MP':>7s} {'Tr4':>12s} {'Tr4/MP_sp':>9s}")
    print("       " + "-" * 96)

    a2b_stats: dict[int, dict[str, tuple[float, float, float, float]]] = {}
    for M in (128, 256, 512):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        wa_c = (ctypes.c_double * M)(*wa)
        L_arch, D0 = tier_params_for_M(M)
        b_base = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False, weight_vec=wa)
        Q0 = 8 if M == 128 else (11 if M == 256 else 13)
        chi_vecs = build_prim_chi_vecs(M, Q0)
        ait_vecs = []
        for k in range(1, 7):
            t = 0.5 * k * dt_nyq
            ait_vecs.append([math.cos(t * math.log((M + i) / float(M))) for i in range(M)])
            ait_vecs.append([math.sin(t * math.log((M + i) / float(M))) for i in range(M)])
        sqw = [math.sqrt(wa[i]) for i in range(M)]
        b_full = gram_schmidt(b_base + [[sqw[i] * v[i] for i in range(M)] for v in (chi_vecs + ait_vecs)])
        Neff = max(1, M - len(b_full))

        U1 = max(2, int(M ** (1.0 / 3.0)))
        U2 = min(M // 2, int(M ** (2.0 / 3.0)))
        has_fac = [1.0 if any((M + i) % u == 0 and 2 <= ((M + i) // u) <= M for u in range(U1, U2 + 1)) else 0.0 for i in range(M)]
        vaugh_ii = [0.0] * M
        for i in range(M):
            n = M + i
            s = 0.0
            for u in range(U1 + 1, (n // (U1 + 1)) + 1):
                if n % u == 0:
                    s += float(mu_arr[u]) * float(lam_arr[n // u])
            vaugh_ii[i] = s

        t_in = 1.5 * dt_nyq       # inside T0 = 27.19
        t_hi = 150.0              # >> T0, well inside M^2 (high-t Archimedean extremizer)
        t_m55 = 5.0 * (M ** 0.55) # growing t ~ M^{0.55} << M^2
        q_med = next(q for q in range(Q0 + 1, M) if is_prime[q])

        cases_b = [
            ("TRUE_primes_perp", [1.0 if is_prime[M + i] else 0.0 for i in range(M)], None, True),
            ("TRUE_Vaughan_II_perp", vaugh_ii, None, True),
            ("II_chi5_perp", [has_fac[i] * leg_q(5)(M + i) for i in range(M)], None, True),
            (f"II_chi{q_med}_med_perp", [has_fac[i] * leg_q(q_med)(M + i) for i in range(M)], None, True),
            ("II_ait_low(t=13.6)_perp", [has_fac[i] * math.cos(t_in * math.log(M + i)) for i in range(M)], [has_fac[i] * math.sin(t_in * math.log(M + i)) for i in range(M)], True),
            ("Pure_ait_low(t=13.6)_p", [math.cos(t_in * math.log(M + i)) for i in range(M)], [math.sin(t_in * math.log(M + i)) for i in range(M)], True),
            ("II_ait_hi(t=150)_perp", [has_fac[i] * math.cos(t_hi * math.log(M + i)) for i in range(M)], [has_fac[i] * math.sin(t_hi * math.log(M + i)) for i in range(M)], True),
            ("Pure_ait_hi(t=150)_perp", [math.cos(t_hi * math.log(M + i)) for i in range(M)], [math.sin(t_hi * math.log(M + i)) for i in range(M)], True),
            ("Pure_ait_M0.55_perp", [math.cos(t_m55 * math.log(M + i)) for i in range(M)], [math.sin(t_m55 * math.log(M + i)) for i in range(M)], True),
        ]

        a2b_stats[M] = {}
        for cname, fre, fim, do_proj in cases_b:
            fr = proj_orth(fre, b_full) if do_proj else list(fre)
            fi = (proj_orth(fim, b_full) if do_proj else list(fim)) if fim is not None else None
            n2 = sum(x * x for x in fr) + (sum(x * x for x in fi) if fi is not None else 0.0)
            sc = math.sqrt(M / max(1e-12, n2))
            fr = [x * sc for x in fr]
            frc = (ctypes.c_double * M)(*fr)
            mc1 = (ctypes.c_double * (M * M))()
            lib.build_weighted_all_mat_c(M, frc, frc, wa_c, mc1)
            if fi is not None:
                fi = [x * sc for x in fi]
                fic = (ctypes.c_double * M)(*fi)
                mc2 = (ctypes.c_double * (M * M))()
                lib.build_weighted_all_mat_c(M, fic, fic, wa_c, mc2)
                mat = [[mc1[r * M + c] + mc2[r * M + c] for c in range(M)] for r in range(M)]
            else:
                mat = [[mc1[r * M + c] for c in range(M)] for r in range(M)]
            r_ful = run_c_svd(lib, mat, b_full, b_full, n_top_vecs=2)
            mp_e = 2.0 * math.sqrt(max(1e-12, r_ful["tr2"]) / float(Neff))
            mp_sp = 2.0 * (r_ful["tr2"] ** 2) / float(Neff) + r_ful["tr2"]
            sv1 = r_ful["sv"][0]
            tr4 = r_ful["tr4"]
            key_norm = cname.replace(f"chi{q_med}_med", "chi_med")
            a2b_stats[M][key_norm] = (sv1, tr4, sv1 / mp_e, tr4 / max(1e-12, mp_sp))
            print(f"       {M:4d} {Neff:5d} | {cname:26s} {sv1:9.3f} {mp_e:8.3f} {sv1/mp_e:7.3f} {tr4:12.1f} {tr4/max(1e-12,mp_sp):9.3f}")

    print("\n  [A2b-Slopes] Log2 Scaling Exponents Across M = 128..512 (M^alpha):")
    for key_norm in a2b_stats[128]:
        s128, t128, _, _ = a2b_stats[128][key_norm]
        s256, t256, _, _ = a2b_stats[256][key_norm]
        s512, t512, _, _ = a2b_stats[512][key_norm]
        slp_s = 0.5 * math.log2(max(1e-12, s512) / max(1e-12, s128))
        slp_t = 0.5 * math.log2(max(1e-12, t512) / max(1e-12, t128))
        slp_thi = math.log2(max(1e-12, t512) / max(1e-12, t256))
        print(f"       {key_norm:26s}: sv1_slope={slp_s:+.3f} | Tr4_slope(128..512)={slp_t:+.3f} (256->512: {slp_thi:+.3f})")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.\n")
    return {
        "a1_records": a1_records,
        "a2a_max_l2_mp": a2a_max_l2_mp,
        "a2a_var_mp": a2a_var_mp,
        "a2b_stats": a2b_stats,
    }


# ---------------------------------------------------------------------------
# Section 4: Part B -- Direct Z-Transfer of Sidon D_{B2}^Z Goldbach 3-to-2
# ---------------------------------------------------------------------------

def run_part_b_sidon_goldbach(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART B] Direct Z-Transfer of Sidon D_{B2}^Z: Circle Exponential Sums, 0-Exception Census (N<=50k), & Margin Ledger")
    print("=" * 118)

    is_prime = p0["is_prime"]

    # [B1] Exact Exponential Sum S_{D_{B2}^Z}(alpha) on Major & Minor Arcs vs 1-Var & 2-Var Forms
    print("\n  [B1] Exponential Sum S_{D_{B2}^Z}(alpha) on Dense Grid + Farey Points (p = 31, 67, 127, 251):")
    print(f"       {'Set':20s} {'p/B':>4s} {'K':>5s} {'|D|':>6s} {'max(D)':>8s} | {'max|S|/|D|':>10s} {'Peak alpha':>14s} "
          f"{'off-m/K max/|D|':>15s} {'1/sqrt(|D|)':>11s}")
    print("       " + "-" * 108)

    b1_records: dict[tuple[int, str], dict[str, float]] = {}
    for p in (31, 67, 127, 251):
        for k_mode, K in [("2p+1", 2 * p + 1), ("2p", 2 * p), ("randK", 2 * p + 41)]:
            elts = build_db2_z(p, K)
            m_d = len(elts)
            max_d = max(elts)
            al_min = 1.0 / (2.0 * max_d)

            alphas: list[float] = []
            labels: list[str] = []
            n_grid = 24_000
            for j in range(1, n_grid):
                al = j / float(n_grid)
                if al_min <= al <= 1.0 - al_min:
                    alphas.append(al)
                    labels.append(f"grid")
            for m in range(1, K):
                for off, tag in [(0.0, f"{m}/{K}"), (0.15 / (K * p), f"~{m}/{K}")]:
                    al = m / float(K) + off
                    if al_min <= al <= 1.0 - al_min:
                        alphas.append(al)
                        labels.append(tag)
            for m in range(1, p):
                al = m / float(p)
                if al_min <= al <= 1.0 - al_min:
                    alphas.append(al)
                    labels.append(f"{m}/{p}")

            n_al = len(alphas)
            elts_c = (ctypes.c_int * m_d)(*elts)
            al_c = (ctypes.c_double * n_al)(*alphas)
            mag_c = (ctypes.c_double * n_al)()
            lib.eval_exp_sum_grid_c(m_d, elts_c, n_al, al_c, mag_c)

            best_ratio = 0.0
            best_lbl = ""
            off_ratio = 0.0
            k_thr = 1.0 / math.sqrt(float(p))
            for k in range(n_al):
                r = mag_c[k] / float(m_d)
                if r > best_ratio:
                    best_ratio = r
                    best_lbl = labels[k]
                kal = (K * alphas[k]) % 1.0
                dist_k = min(kal, 1.0 - kal)
                if dist_k >= k_thr and r > off_ratio:
                    off_ratio = r

            b1_records[(p, k_mode)] = {"max_r": best_ratio, "off_r": off_ratio}
            print(f"       {'D_B2^Z(' + k_mode + ')':20s} {p:4d} {K:5d} {m_d:6d} {max_d:8,d} | {best_ratio:10.4f} {best_lbl:>14s} "
                  f"{off_ratio:15.4f} {1.0/math.sqrt(m_d):11.4f}")

        # Compare against 1-var squares {a^2 : 1<=a<=B} (B=p) and 2-var {a^2+b^2} (B=round(sqrt(p)) or 20)
        b_2sq = max(6, int(round(math.sqrt(p))))
        elts_1sq = [a * a for a in range(1, p)]
        elts_2sq = sorted({a * a + b * b for a in range(1, b_2sq + 1) for b in range(1, b_2sq + 1)})
        for sname, elts_q, bp in [("1sq_Z{a^2}", elts_1sq, p), ("2sq_Z{a^2+b^2}", elts_2sq, b_2sq)]:
            md = len(elts_q)
            mxd = max(elts_q)
            al_min_q = 1.0 / (2.0 * mxd)
            # Measure max on minor arcs alpha in [1/mxd^{1/2}, 1 - 1/mxd^{1/2}] away from q <= max(6, int(p^{0.35}))
            q_maj = max(4, int(p ** 0.35))
            alphas_q = [j / 24_000.0 for j in range(1, 24_000) if al_min_q <= (j / 24_000.0) <= 1.0 - al_min_q]
            elts_c = (ctypes.c_int * md)(*elts_q)
            al_c = (ctypes.c_double * len(alphas_q))(*alphas_q)
            mag_c = (ctypes.c_double * len(alphas_q))()
            lib.eval_exp_sum_grid_c(md, elts_c, len(alphas_q), al_c, mag_c)
            all_max = max(mag_c[k] / float(md) for k in range(len(alphas_q)))
            # Minor-arc away from q <= q_maj with width 2/mxd
            min_max = 0.0
            for k, al in enumerate(alphas_q):
                near_maj = False
                for q in range(1, q_maj + 1):
                    d_q = abs(al * q - round(al * q)) / float(q)
                    if d_q < 2.0 / float(mxd):
                        near_maj = True
                        break
                if not near_maj:
                    r = mag_c[k] / float(md)
                    if r > min_max:
                        min_max = r
            print(f"       {sname:20s} {bp:4d} {'-':>5s} {md:6d} {mxd:8,d} | {all_max:10.4f} {'near_maj':>14s} "
                  f"{min_max:15.4f} {1.0/math.sqrt(md):11.4f}")

    # [B2] Exhaustive Integer Goldbach 0-Exception Census (N <= 50,000, p = 31, 67, 101)
    print("\n  [B2] Exhaustive Integer Goldbach 0-Exception Census (Even N <= 50,000; p = 31, 67, 101) & HL Singular Series:")
    N_LIM = 50_000
    C2 = 1.0
    for q in range(3, 1000):
        if is_prime[q]:
            C2 *= 1.0 - 1.0 / ((q - 1.0) ** 2)
    # Precompute odd-prime singular series factors S_odd(m) for all even m <= N_LIM
    sing_odd = [1.0] * (N_LIM + 1)
    for q in range(3, N_LIM + 1):
        if is_prime[q]:
            fac = (q - 1.0) / (q - 2.0)
            for m in range(2 * q, N_LIM + 1, 2 * q):
                sing_odd[m] *= fac
    # Precompute Hardy-Littlewood prediction HL2(m) for even m >= 6
    hl2 = [0.0] * (N_LIM + 1)
    for m in range(6, N_LIM + 1, 2):
        lm = math.log(float(m))
        hl2[m] = 2.0 * C2 * sing_odd[m] * float(m) / (lm * lm)

    r2_c = (ctypes.c_int * (N_LIM + 1))()
    rd_c = (ctypes.c_int * (N_LIM + 1))()

    print(f"       {'p':>3s} {'Set':15s} {'|D|':>4s} {'minD':>5s} {'maxD':>6s} {'mod3_cnt(0,1,2)':>16s} | "
          f"{'zeros':>5s} {'last_0':>6s} {'0>=minD+6?':>10s} {'minR(all>=)':>11s} {'min(R/HL)':>9s} {'mean(R/HL)':>10s}")
    print("       " + "-" * 116)

    b2_records: list[dict[str, Any]] = []
    for p in (31, 67, 101):
        for k_mode, K in [("2p+1", 2 * p + 1), ("2p", 2 * p)]:
            elts = build_db2_z(p, K)
            variants = [
                (f"2*D({k_mode})", [2 * d for d in elts]),
                (f"D_even({k_mode})", [d for d in elts if d % 2 == 0]),
            ]
            for vname, sh in variants:
                sh_c = (ctypes.c_int * len(sh))(*sh)
                lib.goldbach_shifted_census_c(N_LIM, is_prime, len(sh), sh_c, r2_c, rd_c)
                min_d = min(sh)
                max_d = max(sh)
                m3 = (sum(1 for x in sh if x % 3 == 0), sum(1 for x in sh if x % 3 == 1), sum(1 for x in sh if x % 3 == 2))
                zeros = 0
                last_z = 0
                miss_above = 0
                min_r_above = 10 ** 9
                ratios: list[float] = []
                for N in range(6, N_LIM + 1, 2):
                    rval = int(rd_c[N])
                    if rval == 0:
                        zeros += 1
                        last_z = N
                        if N >= min_d + 6:
                            miss_above += 1
                    if N >= min_d + 6:
                        if rval < min_r_above:
                            min_r_above = rval
                        if N >= max(min_d + 200, 1000):
                            pred = sum(hl2[N - d] for d in sh if N - d >= 6)
                            if pred > 1.0:
                                ratios.append(rval / pred)
                assert miss_above == 0, f"Unexpected zero above minD+6 at p={p}, {vname}: {miss_above}"
                min_rat = min(ratios)
                mean_rat = sum(ratios) / len(ratios)
                b2_records.append({
                    "p": p, "vname": vname, "len": len(sh), "miss_above": miss_above,
                    "min_r": min_r_above, "min_rat": min_rat, "mean_rat": mean_rat,
                })
                print(f"       {p:3d} {vname:15s} {len(sh):4d} {min_d:5d} {max_d:6d} {str(m3):>16s} | "
                      f"{zeros:5d} {last_z:6d} {'YES(0)':>10s} {min_r_above:11,d} {min_rat:9.4f} {mean_rat:10.4f}")

    # [B3] Analytic Circle-Method Audit & Step-6 Exact fractions.Fraction Margin Ledger
    print("\n  [B3] Step-6 Exact fractions.Fraction Margin Ledger: F_3[T] (exp58) vs Z (exp60) 3-to-2 Goldbach:")
    print(f"       {'Mechanism / Domain':48s} | {'Regime':14s} {'logX-Exp':>8s} {'X-Exp':>7s} {'|S|/p Exp':>9s} | {'Verdict'}")
    print("       " + "-" * 116)
    ledger = [
        ("F_3[T] D_{B2} {A+T^k(A^2 mod P_k)} (exp58)", "Uncond. HW", Fraction(2), Fraction(0), Fraction(1, 2), "BREAKTHROUGH (flat <=sqrt(M), n0=9)"),
        ("F_3[T] 2-Var {A^2+cB^2} (exp58)", "Uncond. HW", Fraction(3), Fraction(0), Fraction(1, 2), "WALL at n^3 (|V|=M/3 => 3^{-d} sum)"),
        ("F_3[T] 2-Var {A^2+cB^2} (exp58)", "Cond. KR", Fraction(2), Fraction(0), Fraction(1, 2), "CLOSES at n^2 under KR short-int"),
        ("Z Universal Parseval/Welch Floor", "Lower Bound", Fraction(2), Fraction(0), Fraction(1, 2), "FLOOR (cannot beat (log X)^2)"),
        ("Z D_{B2}^Z(p; K) on ||K alpha|| >= p^{-1/2} log p", "Off-Resonance", Fraction(2), Fraction(0), Fraction(1, 2), "SQUARE-ROOT CANCEL (|S|<<p^{1/2}log p)"),
        ("Z D_{B2}^Z(p; K) at alpha = 1/K (Carry Spike)", "Minor/Edge", "INF", Fraction(0), Fraction(1, 1), "CARRY TRAP: |S(1/K)| ~ (2/pi) p (Exp=1)"),
        ("Z Any Polylog D <= (log X)^C at beta=2Q/X", "Uncond. SW", "INF", Fraction(0), Fraction(1, 1), "ARCH WALL: |S(beta)| ~ |D| (Q/X<<1/L)"),
        ("Z D_{B2}^Z + Uncond. Selberg on N_K (two-zone)", "Uncond. Sieve", "O(1) WALL", Fraction(0), Fraction(1, 2), "NO-GO: N_K L^2 <= C*X gives O(X*p) vs X*p"),
        ("Z D_{B2}^Z + Montgomery-Vaughan E(X)<<X^{1-d}", "Uncond. MV", "n/a", Fraction(18, 25), Fraction(1, 2), "EXPENSIVE: needs |D| > E(X) ~ X^{0.72}"),
        ("Z L^{8/3}(Lam) + B_2 Sidon Holder (||S||_4~p^{1/2})", "Uncond. Holder", "n/a", Fraction(1, 2), Fraction(1, 2), "EXPONENTIAL WALL: needs |D| >> X^{1/2}"),
        ("Z 2-Var {a^2+b^2} / D_{B2} + GRH + Pair Corr.", "Cond. GRH+PC", Fraction(2), Fraction(0), Fraction(1, 2), "CONDITIONAL: wide arcs + GRH variance"),
    ]
    for name, reg, lx_exp, x_exp, sp_exp, verd in ledger:
        print(f"       {name:48s} | {reg:14s} {str(lx_exp):>8s} {str(x_exp):>7s} {str(sp_exp):>9s} | {verd}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.\n")
    return {"b1_records": b1_records, "b2_records": b2_records, "ledger": ledger}


# ---------------------------------------------------------------------------
# Section 5: Part C -- Red-Team Counter-Universe Held-Out Audit
# ---------------------------------------------------------------------------

def run_part_c_redteam(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART C] Red-Team Counter-Universe Held-Out Audit (Design M = 128, 256 -> Unseen Held-Out M = 512, 1024)")
    print("=" * 118)

    is_prime = p0["is_prime"]
    mu_arr = p0["mu_arr"]
    rng_rt = random.Random(20261214)

    # -----------------------------------------------------------------------
    # Stream C1: Function / Sieve Stream (TRUE vs Z_Mu2_AntiShift_Fake vs Z_IPF30_Stealth_Fake)
    # -----------------------------------------------------------------------
    def build_slices_Z(M: int) -> list[tuple[str, list[int]]]:
        slices = [("ALL", list(range(M)))]
        for r in (0, 1):
            slices.append((f"a%2={r}", [i for i in range(M) if ((M + i) % 2) == r]))
        for r in (0, 1, 2):
            slices.append((f"a%3={r}", [i for i in range(M) if ((M + i) % 3) == r]))
        slices.append(("lo_half", list(range(M // 2))))
        slices.append(("hi_half", list(range(M // 2, M))))
        return slices

    def eval_stream_c1(M: int) -> list[dict[str, Any]]:
        lo_n, hi_n = M * M, 4 * M * M
        n_len = hi_n - lo_n
        mu_big = [int(mu_arr[n]) for n in range(lo_n, hi_n)]
        mu_sm = [int(mu_arr[M + i]) for i in range(M)]
        primes_M = [p for p in range(M, 2 * M) if is_prime[p]]

        # Build sharp Chowla edges (a, b, p1, p2)
        edges_raw, _ = build_weighted_chowla_edges_py(lib, M, primes_M, bump_sharp, sign_rhs=-1)
        # Reconstruct (p1, p2) per edge cleanly via egcd or fast loop
        bez_clean: list[tuple[int, int, int, int, bool, bool]] = []
        for p1 in primes_M:
            for p2 in primes_M:
                if p1 == p2:
                    continue
                # p1*a - p2*b = -1 => p2*b == 1 (mod p1)
                inv_p2 = pow(p2, -1, p1)
                b_start = inv_p2 + ((M - inv_p2 + p1 - 1) // p1) * p1
                for b in range(b_start, 2 * M, p1):
                    a = (p2 * b - 1) // p1
                    if M <= a < 2 * M:
                        ai, bi = a - M, b - M
                        g1 = p2 * b - lo_n
                        g2 = p1 * a - lo_n
                        bez_clean.append((ai, bi, g1, g2, p1 != a, p2 != b))

        # Fake 1: Z_Mu2_AntiShift_Fake: f_big(n) = -mu(n-1)
        f1_big = [-int(mu_arr[n - 1]) for n in range(lo_n, hi_n)]

        # Fake 2: Z_IPF30_Stealth_Fake: exact primes, exact sqf support, exact mod-6 AND mod-30 marginals (IPF err == 0 < 1e-12)
        f2_big = list(mu_big)
        nodes_r30: dict[int, set[int]] = {r: set() for r in range(30)}
        for ai, bi, g1, g2, _, _ in bez_clean:
            if mu_big[g1] != 0 and not is_prime[lo_n + g1]:
                nodes_r30[(lo_n + g1) % 30].add(g1)
            if mu_big[g2] != 0 and not is_prime[lo_n + g2]:
                nodes_r30[(lo_n + g2) % 30].add(g2)
        for r30 in range(30):
            bnodes = nodes_r30[r30]
            n_up = 0
            for off in bnodes:
                if f2_big[off] == -1:
                    f2_big[off] = 1
                    n_up += 1
            if n_up > 0:
                avail = [
                    off for off in range((r30 - lo_n) % 30, n_len, 30)
                    if off not in bnodes and f2_big[off] == 1 and not is_prime[lo_n + off]
                ]
                rng_rt.shuffle(avail)
                assert len(avail) >= n_up, f"Insufficient mod-30 pool at M={M}, r30={r30}"
                for off in avail[:n_up]:
                    f2_big[off] = -1

        # Verify exact mod-6 and mod-30 marginal error == 0.0 < 1e-12
        max_ipf_err = 0.0
        for mod_v in (6, 30):
            for r in range(mod_v):
                s_true = sum(mu_big[i] for i in range((r - lo_n) % mod_v, n_len, mod_v))
                s_fake = sum(f2_big[i] for i in range((r - lo_n) % mod_v, n_len, mod_v))
                err = abs(s_true - s_fake) / float(n_len)
                max_ipf_err = max(max_ipf_err, err)
                assert s_true == s_fake

        models = {"TRUE": (mu_big, mu_sm), "Z_Mu2_AntiShift": (f1_big, mu_sm), "Z_IPF30_Stealth": (f2_big, mu_sm)}
        slices = build_slices_Z(M)
        recs = []
        for sname, slist in slices:
            sset = set(slist)
            sub_e = [e for e in bez_clean if e[0] in sset]
            rec: dict[str, Any] = {"M": M, "slice": sname, "ipf_err": max_ipf_err, "obs1": {}, "obs2": {}}
            for mname, (fb, fs) in models.items():
                nb = db = na = da = ndf = dab = 0
                for ai, bi, g1, g2, okA, okB in sub_e:
                    if okB and fs[bi] != 0:
                        db += 1
                        nb += -fb[g1] * fs[bi]
                    if okA and fs[ai] != 0:
                        da += 1
                        na += -fb[g2] * fs[ai]
                    if okA and okB and fs[ai] != 0 and fs[bi] != 0:
                        dab += 1
                        ndf += (fb[g1] * fb[g2]) - (fs[bi] * fs[ai])
                rec["obs1"][mname] = 1.0 - (nb / max(1, db))
                rec["obs2"][mname] = (1.0 - (na / max(1, da))) + abs(ndf / max(1, dab))
            recs.append(rec)
        return recs

    c1_des = eval_stream_c1(128) + eval_stream_c1(256)
    c1_ho = eval_stream_c1(512) + eval_stream_c1(1024)

    max_t1 = max(r["obs1"]["TRUE"] for r in c1_des)
    min_f1 = min(r["obs1"][fn] for r in c1_des for fn in ("Z_Mu2_AntiShift", "Z_IPF30_Stealth"))
    tau_c1 = 0.5 * (max_t1 + min_f1)
    assert max_t1 < tau_c1 < min_f1

    print(f"\n  [C1] Function / Sieve Stream (Design M=128,256 -> Held-Out M=512,1024; mod-6 & mod-30 IPF err = 0.00e+00 < 1e-12):")
    print(f"       Frozen tau_C1 = {tau_c1:.4f} (Design TRUE<={max_t1:.4f} < FAKE>={min_f1:.4f})")
    print(f"       {'M':>4s} {'Slice':7s} | {'O1:TRUE':>7s} {'O1:Mu2':>7s} {'O1:IPF30':>8s} | {'O2:TRUE':>7s} {'O2:Mu2':>7s} {'O2:IPF30':>8s}")
    print("       " + "-" * 72)
    c1_t_ok = c1_f_ok = 0
    for r in c1_ho:
        if r["obs1"]["TRUE"] < tau_c1:
            c1_t_ok += 1
        for fn in ("Z_Mu2_AntiShift", "Z_IPF30_Stealth"):
            if r["obs1"][fn] >= tau_c1:
                c1_f_ok += 1
        print(f"       {r['M']:4d} {r['slice']:7s} | {r['obs1']['TRUE']:7.4f} {r['obs1']['Z_Mu2_AntiShift']:7.4f} {r['obs1']['Z_IPF30_Stealth']:8.4f} | "
              f"{r['obs2']['TRUE']:7.4f} {r['obs2']['Z_Mu2_AntiShift']:7.4f} {r['obs2']['Z_IPF30_Stealth']:8.4f}")
    assert c1_t_ok == len(c1_ho) and c1_f_ok == 2 * len(c1_ho)
    print(f"       -> C1 HELD-OUT SEPARATION: {c1_t_ok}/{len(c1_ho)} TRUE & {c1_f_ok}/{2*len(c1_ho)} FAKE (100.0%, 0 leaks).")

    # -----------------------------------------------------------------------
    # Stream C2: Operator Minor-Arc Phase & 2p-Resonance Stealth Fakes (M=128,256 -> 512,1024)
    # -----------------------------------------------------------------------
    print("\n  [C2] Operator-Level Minor-Arc Phase & 2p-Resonance Counter-Universe (M = 128,256 -> 512,1024):")
    dt_nyq = 2.0 * math.pi / math.log(2.0)

    def eval_stream_c2(M: int, p_res: int) -> dict[str, float]:
        primes_M = [p for p in range(M, 2 * M) if is_prime[p]]
        L_arch, D0 = tier_params_for_M(M)
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        Q0 = 8 if M == 128 else (11 if M == 256 else (13 if M == 512 else 15))
        b_base = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False, weight_vec=wa)
        chi_vecs = build_prim_chi_vecs(M, Q0)
        ait_vecs = []
        for k in range(1, 7):
            t = 0.5 * k * dt_nyq
            ait_vecs.append([math.cos(t * math.log((M + i) / float(M))) for i in range(M)])
            ait_vecs.append([math.sin(t * math.log((M + i) / float(M))) for i in range(M)])
        sqw = [math.sqrt(wa[i]) for i in range(M)]
        b_full = gram_schmidt(b_base + [[sqw[i] * v[i] for i in range(M)] for v in (chi_vecs + ait_vecs)])
        # Build augmented perturbation basis spanning b_full + unweighted & weighted mod-6,30 marginals
        mod30_unw = [[1.0 if ((M + i) % 30 == r) else 0.0 for i in range(M)] for r in range(30)]
        mod30_wgt = [[sqw[i] if ((M + i) % 30 == r) else 0.0 for i in range(M)] for r in range(30)]
        b_perturb = gram_schmidt(b_full + mod30_unw + mod30_wgt)

        edges, mat = build_weighted_chowla_edges_py(lib, M, primes_M, bump_flattop, sign_rhs=-1)
        if M <= 512:
            r_true = run_c_svd(lib, mat, b_full, b_full, n_top_vecs=1)
        else:
            r_true = run_c_lanczos_weighted(lib, M, edges, b_full, k_steps=140, n_top=2, compute_tr4=1)
        Neff = max(1, M - len(b_full))
        mp_qve = compute_analytic_qve_edge(lib, "flattop", r_true["tr2"], Neff, h_gb=None, g_pts=48)
        amp = 2.3 * mp_qve

        # 1) Z_MinorArcPhase_TypeII_Fake: high-t phase cos(5.0 * sqrt(M) * ln(a)) orthogonalized to b_perturb
        t_sp = 5.0 * math.sqrt(float(M))
        u_tii = proj_orth([math.cos(t_sp * math.log(M + i)) for i in range(M)], b_perturb)
        n_tii = math.sqrt(sum(x * x for x in u_tii))
        u_tii = [x / n_tii for x in u_tii]

        # 2) Z_Op_Sidon2pRes_Fake: Sidon 2p-resonance phase cos(2*pi*a/(2*p_res+1)) orthogonalized to b_perturb
        K_res = 2 * p_res + 1
        u_2p = proj_orth([math.cos(2.0 * math.pi * (M + i) / float(K_res)) for i in range(M)], b_perturb)
        n_2p = math.sqrt(sum(x * x for x in u_2p))
        u_2p = [x / n_2p for x in u_2p]

        # Verify zero-leakage of row sums & mod-6/30 marginals (< 1e-11)
        assert abs(sum(u_tii)) < 1e-11 and abs(sum(u_2p)) < 1e-11
        for r30 in range(30):
            s1_u = sum(u_tii[i] for i in range(M) if (M + i) % 30 == r30)
            s2_u = sum(u_2p[i] for i in range(M) if (M + i) % 30 == r30)
            s1_w = sum(u_tii[i] * sqw[i] for i in range(M) if (M + i) % 30 == r30)
            s2_w = sum(u_2p[i] * sqw[i] for i in range(M) if (M + i) % 30 == r30)
            assert abs(s1_u) < 1e-11 and abs(s2_u) < 1e-11
            assert abs(s1_w) < 1e-11 and abs(s2_w) < 1e-11

        if M <= 512:
            m_tii = [[mat[r][c] + amp * u_tii[r] * u_tii[c] for c in range(M)] for r in range(M)]
            m_2p = [[mat[r][c] + amp * u_2p[r] * u_2p[c] for c in range(M)] for r in range(M)]
            r_tii = run_c_svd(lib, m_tii, b_full, b_full, n_top_vecs=1)
            r_2p = run_c_svd(lib, m_2p, b_full, b_full, n_top_vecs=1)
        else:
            r_tii = run_c_lanczos_rank1_weighted(lib, M, edges, amp, u_tii, u_tii, b_full, k_steps=160, n_top=2)
            r_2p = run_c_lanczos_rank1_weighted(lib, M, edges, amp, u_2p, u_2p, b_full, k_steps=160, n_top=2)
            assert abs(r_tii["sv"][0] - r_tii["power_sv1"]) < 0.015 * r_tii["sv"][0]
            assert abs(r_2p["sv"][0] - r_2p["power_sv1"]) < 0.015 * r_2p["sv"][0]

        return {
            "TRUE": r_true["sv"][0] / mp_qve,
            "Z_MinorArcPhase_TypeII": r_tii["sv"][0] / mp_qve,
            "Z_Op_Sidon2pRes": r_2p["sv"][0] / mp_qve,
        }

    c2_des = [(128, eval_stream_c2(128, 31)), (256, eval_stream_c2(256, 67))]
    c2_ho = [(512, eval_stream_c2(512, 127)), (1024, eval_stream_c2(1024, 251))]
    max_c2_t = max(rec["TRUE"] for _, rec in c2_des)
    min_c2_f = min(min(rec["Z_MinorArcPhase_TypeII"], rec["Z_Op_Sidon2pRes"]) for _, rec in c2_des)
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f

    print(f"       Frozen tau_C2 = {tau_c2:.4f} (Design M=128,256: TRUE<={max_c2_t:.4f} < FAKE>={min_c2_f:.4f})")
    c2_t_ok = c2_f_ok = 0
    for M, rec in c2_ho:
        if rec["TRUE"] < tau_c2:
            c2_t_ok += 1
        for fn in ("Z_MinorArcPhase_TypeII", "Z_Op_Sidon2pRes"):
            if rec[fn] >= tau_c2:
                c2_f_ok += 1
        print(f"       Held-Out M={M:4d}: TRUE={rec['TRUE']:.4f} | Z_MinorArcPhase_TypeII={rec['Z_MinorArcPhase_TypeII']:.4f} | Z_Op_Sidon2pRes={rec['Z_Op_Sidon2pRes']:.4f}")
    assert c2_t_ok == 2 and c2_f_ok == 4
    print(f"       -> C2 OPERATOR HELD-OUT SEPARATION: {c2_t_ok}/2 TRUE & {c2_f_ok}/4 FAKE (100.0%, 0 leaks).")

    # -----------------------------------------------------------------------
    # Stream C2b: Residual-Set Circle-Method Audit (p = 31, 67 -> 127, 251)
    # -----------------------------------------------------------------------
    print("\n  [C2b] Residual-Set Circle-Method Audit (Design p=31,67 -> Held-Out p=127,251):")
    def eval_set_c2b(p: int) -> dict[str, float]:
        K = 2 * p + 1
        b_2sq = max(6, int(round(math.sqrt(p))))
        elts_2sq = sorted({a * a + b * b for a in range(1, b_2sq + 1) for b in range(1, b_2sq + 1)})
        elts_db2 = build_db2_z(p, K)
        # Z_Sidon_2pRes_Fake: same cardinality p-1, IPF/mod-30 balanced, concentrated near residues mod K
        # Pick elements of form r30_needed + 30*t that lie near 0 mod K (1 <= d <= K*p)!
        by_r30_db2 = [0] * 30
        for d in elts_db2:
            by_r30_db2[d % 30] += 1
        elts_fake: list[int] = []
        used: set[int] = set()
        for r30 in range(30):
            need = by_r30_db2[r30]
            if need == 0:
                continue
            # Choose values d === r30 (mod 30) with small (d mod K) in [0..K//6] -> plants huge 1/K resonance spike!
            cands = [d for d in range(r30 if r30 > 0 else 30, K * p, 30) if (d % K) <= max(4, K // 5)]
            if len(cands) < need:
                cands = [d for d in range(r30 if r30 > 0 else 30, K * p, 30)]
            for d in cands:
                if d not in used:
                    used.add(d)
                    elts_fake.append(d)
                    if sum(1 for x in elts_fake if x % 30 == r30) == need:
                        break
        assert len(elts_fake) == len(elts_db2)
        for r30 in range(30):
            assert sum(1 for x in elts_fake if x % 30 == r30) == by_r30_db2[r30]

        def minor_peak(elts_s: list[int], q_maj: int, max_d_ref: int) -> float:
            md = len(elts_s)
            al_min = 1.0 / (2.0 * max_d_ref)
            als = [j / 16_000.0 for j in range(1, 16_000) if al_min <= (j / 16_000.0) <= 1.0 - al_min]
            # Also explicitly include m/K
            als.extend([m / float(K) for m in range(1, min(K, 10))])
            ec = (ctypes.c_int * md)(*elts_s)
            ac = (ctypes.c_double * len(als))(*als)
            mc = (ctypes.c_double * len(als))()
            lib.eval_exp_sum_grid_c(md, ec, len(als), ac, mc)
            best = 0.0
            for idx_a, al in enumerate(als):
                near_m = any(abs(al * q - round(al * q)) / float(q) < 2.0 / float(max_d_ref) for q in range(1, q_maj + 1))
                if not near_m:
                    r = mc[idx_a] / float(md)
                    if r > best:
                        best = r
            return best

        return {
            "TRUE_2sq_Z": minor_peak(elts_2sq, max(4, int(p ** 0.35)), max(elts_2sq)),
            "D_B2_Z_CarrySpike": minor_peak(elts_db2, 5, max(elts_db2)),
            "Z_Sidon_2pRes_Fake": minor_peak(elts_fake, 5, max(elts_fake)),
        }

    c2b_des = [(31, eval_set_c2b(31)), (67, eval_set_c2b(67))]
    c2b_ho = [(127, eval_set_c2b(127)), (251, eval_set_c2b(251))]
    max_s_t = max(rec["TRUE_2sq_Z"] for _, rec in c2b_des)
    min_s_f = min(min(rec["D_B2_Z_CarrySpike"], rec["Z_Sidon_2pRes_Fake"]) for _, rec in c2b_des)
    tau_c2b = 0.5 * (max_s_t + min_s_f)
    assert max_s_t < tau_c2b < min_s_f
    print(f"       Frozen tau_Set = {tau_c2b:.4f} (Design p=31,67: TRUE_2sq<={max_s_t:.4f} < Carry/2pRes>={min_s_f:.4f})")
    s_t_ok = s_f_ok = 0
    for p, rec in c2b_ho:
        if rec["TRUE_2sq_Z"] < tau_c2b:
            s_t_ok += 1
        for fn in ("D_B2_Z_CarrySpike", "Z_Sidon_2pRes_Fake"):
            if rec[fn] >= tau_c2b:
                s_f_ok += 1
        print(f"       Held-Out p={p:3d}: TRUE_2sq_Z={rec['TRUE_2sq_Z']:.4f} | D_B2_Z_CarrySpike={rec['D_B2_Z_CarrySpike']:.4f} | Z_Sidon_2pRes_Fake={rec['Z_Sidon_2pRes_Fake']:.4f}")
    assert s_t_ok == 2 and s_f_ok == 4
    print(f"       -> C2b SET HELD-OUT SEPARATION: {s_t_ok}/2 TRUE_2sq vs {s_f_ok}/4 Carry/2pRes (100.0%, 0 leaks).\n")

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.\n")
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c2b": tau_c2b,
        "c1_ho": (c1_t_ok, len(c1_ho), c1_f_ok, 2 * len(c1_ho)),
        "c2_ho": (c2_t_ok, 2, c2_f_ok, 4),
        "c2b_ho": (s_t_ok, 2, s_f_ok, 4),
    }


# ---------------------------------------------------------------------------
# Section 6: Main Driver & Honest Two-Front Verdict
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 60: Z Smooth-Mellin SL_2-Bezout Type II & Direct D_{B2}^Z Goldbach Transfer")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    lib, tmpdir_obj = compile_c_helper()
    try:
        p0 = run_part0_verification(lib)
        pa = run_part_a_mellin_and_typeII(lib, p0)
        pb = run_part_b_sidon_goldbach(lib, p0)
        pc = run_part_c_redteam(lib, p0)

        a1 = pa["a1_records"]
        a2b = pa["a2b_stats"]
        b1 = pb["b1_records"]

        print("=" * 118)
        print("[FINAL HONEST TWO-FRONT VERDICT -- exp60]")
        print("=" * 118)
        print(f"  0. Verified Foundation : {p0['sieve_checks']:,} sieve/Dirichlet checks + {p0['sidon_checks']:,} Sidon pair checks + "
              f"{p0['planch_checks']} Plancherel checks (0 mismatches).")
        print("  1. Front A1 (Smooth Mellin vs N_low3 1.53x Boundary):")
        print(f"     - Against naive homogeneous MP_hom, smooth weights on [1,2] do NOT shrink N_low3's ratio to 1.05x "
              f"(M=2048 N_low3: sharp sv1/hom={a1[(2048,'N_low3','sharp')]['sv1_hom']:.4f}, "
              f"flattop={a1[(2048,'N_low3','flattop')]['sv1_hom']:.4f}, gevrey={a1[(2048,'N_low3','gevrey')]['sv1_hom']:.4f}) "
              "because N_low3 ~ 3M^2 lives in the corner a+b <= 3M.")
        print(f"     - HOWEVER, against the exact inhomogeneous RMT & analytic Schwinger-Dyson QVE edge, N_low3 collapses "
              f"to bulk: M=2048 flattop sv1/QVE={a1[(2048,'N_low3','flattop')]['sv1_qve']:.4f} "
              f"(sv1/RMT={a1[(2048,'N_low3','flattop')]['sv1_rmt']:.4f}), gevrey sv1/RMT={a1[(2048,'N_low3','gevrey')]['sv1_rmt']:.4f}, "
              f"and M=2048 Chowla flattop sv1/RMT={a1[(2048,'Chowla','flattop')]['sv1_rmt']:.4f}, "
              f"|<v1,mu>|={a1[(2048,'Chowla','flattop')]['mu_ov']:.4f}.")
        print("  2. Front A2 ((chi_q + a^{it})^perp Type II Extremizer Hunt):")
        print(f"     - Vector-side on prime M^{{Z,sm}}_perp: ALL tested Type II & multiplicative sequences (Vaughan, Rademacher, "
              f"chi_q, GL_2 CM Z[i], Cubic Eisenstein, Liouville, mu_2) sit inside bulk (max L2/MP <= {max(pa['a2a_max_l2_mp'].values()):.3f}; "
              f"variational Type II <= {max(pa['a2a_var_mp'].values()):.3f}).")
        slp_true = 0.5 * math.log2(a2b[512]["TRUE_primes_perp"][1] / a2b[128]["TRUE_primes_perp"][1])
        slp_hit = 0.5 * math.log2(a2b[512]["Pure_ait_hi(t=150)_perp"][1] / a2b[128]["Pure_ait_hi(t=150)_perp"][1])
        print(f"     - Prime-side M[f_II, f_II]_perp: projecting out (chi_q + a^{{it}})_{{q<=Q0,|t|<=T0}} kills low-t phases "
              f"(t=13.6: M=512 Tr4={a2b[512]['Pure_ait_low(t=13.6)_p'][1]:.2f}) and chi_q (broken by -1 != 0 mod q), "
              f"BUT explicit high-t real-Archimedean Type II phases (t=150, t~M^{{0.55}}) SURVIVE via p1*a - p2*b = -1 => (p1*a/p2*b)^{{it}} = 1+O(t/M^2): "
              f"M=512 Pure_ait_hi sv1/MP={a2b[512]['Pure_ait_hi(t=150)_perp'][2]:.2f}, Tr4/MP_sp={a2b[512]['Pure_ait_hi(t=150)_perp'][3]:.2f}, "
              f"Tr4 slope={slp_hit:+.3f} vs TRUE_primes slope={slp_true:+.3f} (exact Z analogue of F_3[T] xi_inf Hayes wall!).")
        print("  3. Front B (Direct Z-Transfer of Sidon D_{B2}^Z Goldbach 3-to-2):")
        print(f"     - Empirical Triumph: 0 exceptions across ALL even N in [min(D)+6, 50,000] for p=31, 67, 101 "
              f"(2*D_B2^Z & D_B2^Z_even, matched smoothly to HL singular series).")
        print(f"     - Analytic Carry Trap: Unlike carry-free F_3[T] (flat |w_hat|<=sqrt(M)), D_{{B2}}^Z has an exact minor-arc "
              f"Archimedean spike at alpha=1/K: |S(1/K)|/p = {b1[(251,'2p+1')]['max_r']:.4f} (~2/pi=0.6366 at p=251), "
              f"while off ||K alpha|| >= p^{{-1/2}} it decays to {b1[(251,'2p+1')]['off_r']:.4f} = O(p^{{-1/2}} log p). "
              "With Archimedean drift beta ~ 1/L >> (log X)^A/X, unconditional L^infty x L^2 fails; closing polylog (log X)^2 remains conditional (GRH + Pair Correlation).")
        print(f"  4. Part C Red-Team Held-Out (M=512,1024; p=127,251): C1={pc['c1_ho'][0]}/{pc['c1_ho'][1]} TRUE & {pc['c1_ho'][2]}/{pc['c1_ho'][3]} FAKE (100.0%), "
              f"C2={pc['c2_ho'][0]}/{pc['c2_ho'][1]} & {pc['c2_ho'][2]}/{pc['c2_ho'][3]} (100.0%), C2b={pc['c2b_ho'][0]}/{pc['c2b_ho'][1]} & {pc['c2b_ho'][2]}/{pc['c2b_ho'][3]} (100.0%).")
        print(f"  5. Total runtime: {time.perf_counter() - t_all:.2f}s | EXIT=0")
        return 0
    finally:
        if os.name == "nt":
            try:
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
            except Exception:
                pass
        tmpdir_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
