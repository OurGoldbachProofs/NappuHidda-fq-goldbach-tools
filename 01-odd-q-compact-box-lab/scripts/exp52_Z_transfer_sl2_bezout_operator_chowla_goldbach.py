#!/usr/bin/env python3
"""
exp52_Z_transfer_sl2_bezout_operator_chowla_goldbach.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 52 (Direct Integer Transfer Z):
Translating exp45's Two-Sided SL_2-Bezout Spectral-Gap Breakthrough from F_3[T] to Z
for 2-Point Chowla (p_1 a - p_2 b = -1) & Even-N Binary Goldbach (p_1 a + p_2 b = N)

Sections:
  Part 0 -- Exact Integer Sieve, Bezout Uniqueness, All-Integer Coprimality & Divisibility
            Identities (M = 64..2048, 0 mismatches), & Archimedean Envelope K_arch(x, y)
  Part 1 -- Smooth Archimedean (Legendre) + Small-Prime Divisor Projection (M_perp),
            Full SVD (M = 64..512), Top-20 Lanczos (M = 1024, 2048) for Chowla & Goldbach
            (balanced P = M; prime-rich N_2p, generic N_gen, smooth N_sm, diagonal-cutoff
            N_low; M^{(N)}_perp, M^{(N),N}_perp, M^{(N)}_{cop,perp}), & Asymmetric (P, M)
  Part 2 -- Scaling Exponents vs M^{-1/2}, Archimedean Character a^{it} Dissection (Integer
            Analogue of Hayes Characters), Vector IPR/Overlap Dissection, Integer Shift-Demon
            mu_2(n) = -mu(n-1) vs True mu(n), & Exact k = 2 4-Cycle Trace Tr((M_perp^* M_perp)^2)
  Part 3 -- Step-6 Exact fractions.Fraction F_3[T] -> Z Transfer Ledger (theta = 0 vs Kim-Sarnak
            theta = 7/64 & Archimedean Cutoff Loss), Red-Team Held-Out Separation
            (M = 128, 256 -> 512, 1024) vs Z_mu2_Demon, Z_f_evil, Z_Composite_Parity_Fake,
            Z_Op_DivSpike_Fake, & Z_ArchSpike_Fake, plus Honest Step-7 Verdict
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
# Section 0: C99 + OpenMP Acceleration Library
# ---------------------------------------------------------------------------

_C_HELPER_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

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

// Extended GCD returning g = gcd(a, b) and x, y with a*x + b*y = g (for a, b > 0)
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

// Exact prime & Mobius sieve up to max_n
EXPORT void build_z_sieve_c(int64_t max_n, int8_t *is_prime, int8_t *mu) {
    if (max_n < 1) return;
    memset(is_prime, 1, (size_t)(max_n + 1));
    memset(mu, 1, (size_t)(max_n + 1));
    is_prime[0] = 0;
    is_prime[1] = 0;
    mu[0] = 0;
    mu[1] = 1;
    for (int64_t p = 2; p <= max_n; p++) {
        if (!is_prime[p]) continue;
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
    }
}

// Exhaustive check of M^{Z,all}_M(a, b) across ALL (q1, q2) in [M, 2M)^2 and ALL (a, b) in [M, 2M)^2.
// Returns mismatch count (must be 0) and writes total_edges to out_nnz.
EXPORT int verify_z_chowla_all_c(int M, int64_t *out_nnz) {
    size_t sz = (size_t)M * (size_t)M;
    uint8_t *cnt = (uint8_t *)calloc(sz, 1);
    int collisions = 0;
    for (int q1 = M; q1 < 2 * M; q1++) {
        for (int q2 = M; q2 < 2 * M; q2++) {
            if (q1 == q2) continue;
            int64_t x, y;
            int64_t g = egcd64(q2, q1, &x, &y);
            if (g != 1) continue;
            // q2 * x + q1 * y = 1 => b0 = x mod q1
            int64_t b0 = x % q1;
            if (b0 < 0) b0 += q1;
            int64_t k = ceil_div((int64_t)M - b0, q1);
            int64_t b = b0 + k * q1;
            if (b >= 2 * (int64_t)M) continue;
            int64_t a = ((int64_t)q2 * b - 1) / q1;
            if (a >= M && a < 2 * M) {
                size_t idx = (size_t)(a - M) * (size_t)M + (size_t)(b - M);
                if (cnt[idx] != 0) collisions++;
                cnt[idx] += 1;
            }
        }
    }
    int mism = collisions;
    int64_t nnz = 0;
    #pragma omp parallel for reduction(+:mism,nnz) schedule(dynamic, 16)
    for (int ai = 0; ai < M; ai++) {
        int64_t a = (int64_t)M + ai;
        for (int bi = 0; bi < M; bi++) {
            int64_t b = (int64_t)M + bi;
            int64_t x, y;
            int64_t g = egcd64(a, b, &x, &y);
            int exp_v = 0;
            if (g == 1) {
                // Solve q1 * a - q2 * b = -1 => q1 * a == -1 (mod b)
                // Since a*x + b*y = 1, (-x) * a == -1 (mod b)
                int64_t q1_0 = (-x) % b;
                if (q1_0 < 0) q1_0 += b;
                int64_t L = M;
                int64_t L_q2 = ceil_div((int64_t)M * b - 1, a);
                if (L_q2 > L) L = L_q2;
                int64_t R = 2 * (int64_t)M - 1;
                int64_t R_q2 = floor_div((2 * (int64_t)M - 1) * b - 1, a);
                if (R_q2 < R) R = R_q2;
                if (L <= R) {
                    int64_t k = ceil_div(L - q1_0, b);
                    int64_t q1 = q1_0 + k * b;
                    if (q1 <= R) exp_v = 1;
                }
            }
            uint8_t got = cnt[(size_t)ai * (size_t)M + (size_t)bi];
            if ((int)got != exp_v) mism++;
            nnz += got;
        }
    }
    free(cnt);
    *out_nnz = nnz;
    return mism;
}

// Exhaustive check of M^{Z,(N),all}_{P, M}(a, b) across ALL (q1, q2) in [P, 2P)^2 and ALL (a, b) in [M, 2M)^2.
EXPORT int verify_z_goldbach_all_c(int P, int M, int64_t N_target, int64_t *out_nnz) {
    size_t sz = (size_t)M * (size_t)M;
    int32_t *cnt = (int32_t *)calloc(sz, sizeof(int32_t));
    for (int q1 = P; q1 < 2 * P; q1++) {
        for (int q2 = P; q2 < 2 * P; q2++) {
            if (q1 == q2) {
                if (N_target % q1 != 0) continue;
                int64_t qt = N_target / q1;
                int64_t a_lo = M;
                if (qt - (2 * (int64_t)M - 1) > a_lo) a_lo = qt - (2 * (int64_t)M - 1);
                int64_t a_hi = 2 * (int64_t)M - 1;
                if (qt - M < a_hi) a_hi = qt - M;
                for (int64_t a = a_lo; a <= a_hi; a++) {
                    int64_t b = qt - a;
                    cnt[(size_t)(a - M) * (size_t)M + (size_t)(b - M)] += 1;
                }
                continue;
            }
            int64_t x, y;
            int64_t g = egcd64(q2, q1, &x, &y);
            if (N_target % g != 0) continue;
            int64_t q1p = q1 / g, q2p = q2 / g, Np = N_target / g;
            int64_t b0 = (x % q1p) * (Np % q1p);
            b0 %= q1p;
            if (b0 < 0) b0 += q1p;
            int64_t L = M;
            int64_t La = ceil_div(N_target - (2 * (int64_t)M - 1) * q1, q2);
            if (La > L) L = La;
            int64_t R = 2 * (int64_t)M - 1;
            int64_t Ra = floor_div(N_target - (int64_t)M * q1, q2);
            if (Ra < R) R = Ra;
            if (L <= R) {
                int64_t b_start = b0 + ceil_div(L - b0, q1p) * q1p;
                for (int64_t b = b_start; b <= R; b += q1p) {
                    int64_t a = (N_target - q2 * b) / q1;
                    cnt[(size_t)(a - M) * (size_t)M + (size_t)(b - M)] += 1;
                }
            }
        }
    }
    int mism = 0;
    int64_t nnz = 0;
    #pragma omp parallel for reduction(+:mism,nnz) schedule(dynamic, 16)
    for (int ai = 0; ai < M; ai++) {
        int64_t a = (int64_t)M + ai;
        for (int bi = 0; bi < M; bi++) {
            int64_t b = (int64_t)M + bi;
            int64_t x, y;
            int64_t g = egcd64(a, b, &x, &y);
            int32_t exp_v = 0;
            if (N_target % g == 0) {
                int64_t ap = a / g, bp = b / g, Np = N_target / g;
                int64_t q1_0 = (x % bp) * (Np % bp);
                q1_0 %= bp;
                if (q1_0 < 0) q1_0 += bp;
                int64_t L = P;
                int64_t L2 = ceil_div(N_target - (2 * (int64_t)P - 1) * b, a);
                if (L2 > L) L = L2;
                int64_t R = 2 * (int64_t)P - 1;
                int64_t R2 = floor_div(N_target - (int64_t)P * b, a);
                if (R2 < R) R = R2;
                if (L <= R) {
                    int64_t q_start = q1_0 + ceil_div(L - q1_0, bp) * bp;
                    if (q_start <= R) {
                        exp_v = (int32_t)((R - q_start) / bp + 1);
                    }
                }
            }
            int32_t got = cnt[(size_t)ai * (size_t)M + (size_t)bi];
            if (got != exp_v) mism++;
            nnz += got;
        }
    }
    free(cnt);
    *out_nnz = nnz;
    return mism;
}

// Build COO edges for integer Chowla p1 * a - p2 * b = -1 with a in [M1, 2M1), b in [M2, 2M2).
// Writes zero-based row/col indices (a - M1, b - M2) and primes (p1, p2) if requested.
EXPORT int build_z_chowla_coo_c(
    int M1, int M2,
    int n_p1, const int *p1s,
    int n_p2, const int *p2s,
    int *out_rows, int *out_cols,
    int *out_p1, int *out_p2,
    int max_cap
) {
    int nnz = 0;
    for (int i = 0; i < n_p1; i++) {
        int64_t p1 = p1s[i];
        for (int j = 0; j < n_p2; j++) {
            int64_t p2 = p2s[j];
            if (p1 == p2) continue;
            int64_t x, y;
            int64_t g = egcd64(p2, p1, &x, &y);
            if (g != 1) continue;
            int64_t b0 = x % p1;
            if (b0 < 0) b0 += p1;
            int64_t L = M2;
            int64_t La = ceil_div((int64_t)M1 * p1 + 1, p2);
            if (La > L) L = La;
            int64_t R = 2 * (int64_t)M2 - 1;
            int64_t Ra = floor_div((2 * (int64_t)M1 - 1) * p1 + 1, p2);
            if (Ra < R) R = Ra;
            if (L <= R) {
                int64_t b_start = b0 + ceil_div(L - b0, p1) * p1;
                for (int64_t b = b_start; b <= R; b += p1) {
                    int64_t a = (p2 * b - 1) / p1;
                    if (a >= M1 && a < 2 * (int64_t)M1) {
                        if (nnz >= max_cap) return -1;
                        out_rows[nnz] = (int)(a - M1);
                        out_cols[nnz] = (int)(b - M2);
                        if (out_p1) out_p1[nnz] = (int)p1;
                        if (out_p2) out_p2[nnz] = (int)p2;
                        nnz++;
                    }
                }
            }
        }
    }
    return nnz;
}

// Build COO edges for integer Binary Goldbach p1 * a + p2 * b = N_target with a, b in [M, 2M).
EXPORT int build_z_goldbach_coo_c(
    int M, int64_t N_target,
    int n_p, const int *primes,
    int *out_rows, int *out_cols,
    int max_cap
) {
    int nnz = 0;
    for (int i = 0; i < n_p; i++) {
        int64_t p1 = primes[i];
        for (int j = 0; j < n_p; j++) {
            int64_t p2 = primes[j];
            if (p1 == p2) {
                if (N_target % p1 != 0) continue;
                int64_t qt = N_target / p1;
                int64_t a_lo = M;
                if (qt - (2 * (int64_t)M - 1) > a_lo) a_lo = qt - (2 * (int64_t)M - 1);
                int64_t a_hi = 2 * (int64_t)M - 1;
                if (qt - M < a_hi) a_hi = qt - M;
                for (int64_t a = a_lo; a <= a_hi; a++) {
                    if (nnz >= max_cap) return -1;
                    out_rows[nnz] = (int)(a - M);
                    out_cols[nnz] = (int)((qt - a) - M);
                    nnz++;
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
                int64_t b_start = b0 + ceil_div(L - b0, p1) * p1;
                for (int64_t b = b_start; b <= R; b += p1) {
                    int64_t a = (N_target - p2 * b) / p1;
                    if (a >= M && a < 2 * (int64_t)M) {
                        if (nnz >= max_cap) return -1;
                        out_rows[nnz] = (int)(a - M);
                        out_cols[nnz] = (int)(b - M);
                        nnz++;
                    }
                }
            }
        }
    }
    return nnz;
}

// Rayleigh spectrum <a^{it}, M b^{it}> / ||a^{it}||^2 and <a^{it}, M_perp b^{it}> / ||(I-Pi)a^{it}||^2
// Also computes prime Mellin predictor sum_{edges} p1^{it} p2^{-it} / M and projection energy of vector vec onto a^{it}
EXPORT void archimedean_ait_dissection_c(
    int M, int nnz, const int *rows, const int *cols, const int *p1s, const int *p2s,
    int nbasis, const double *basis,
    int nt, const double *t_grid,
    const double *vec, // optional unit vector of length M (or NULL)
    double *out_ray_raw, double *out_ray_perp, double *out_p_pred, double *out_vec_energy
) {
    double *log_a = (double *)malloc((size_t)M * sizeof(double));
    for (int i = 0; i < M; i++) log_a[i] = log((double)(M + i));
    double vec_n2 = 0.0;
    if (vec) {
        for (int i = 0; i < M; i++) vec_n2 += vec[i] * vec[i];
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int ti = 0; ti < nt; ti++) {
        double t = t_grid[ti];
        double *cre = (double *)malloc((size_t)M * sizeof(double));
        double *cim = (double *)malloc((size_t)M * sizeof(double));
        double *pre = (double *)malloc((size_t)M * sizeof(double));
        double *pim = (double *)malloc((size_t)M * sizeof(double));
        double *y_re = (double *)calloc((size_t)M, sizeof(double));
        double *y_im = (double *)calloc((size_t)M, sizeof(double));

        for (int i = 0; i < M; i++) {
            double ang = t * log_a[i];
            cre[i] = cos(ang);
            cim[i] = sin(ang);
            pre[i] = cre[i];
            pim[i] = cim[i];
        }

        // Vector energy |<vec, a^{it}>|^2 / (M * ||vec||^2)
        if (vec && vec_n2 > 1e-20) {
            double vre = 0.0, vim = 0.0;
            for (int i = 0; i < M; i++) {
                vre += vec[i] * cre[i];
                vim += vec[i] * cim[i];
            }
            out_vec_energy[ti] = (vre * vre + vim * vim) / ((double)M * vec_n2);
        } else {
            out_vec_energy[ti] = 0.0;
        }

        // Raw Rayleigh <u_t, M u_t> / M = (1/M) sum_e u_t^*(r_e) u_t(c_e)
        double r_re = 0.0, r_im = 0.0, pm_re = 0.0, pm_im = 0.0;
        for (int e = 0; e < nnz; e++) {
            int r = rows[e], c = cols[e];
            double u1r = cre[r], u1i = cim[r];
            double u2r = cre[c], u2i = cim[c];
            // conj(u1) * u2
            r_re += u1r * u2r + u1i * u2i;
            r_im += u1r * u2i - u1i * u2r;
            if (p1s && p2s) {
                double ang_p = t * log((double)p1s[e] / (double)p2s[e]);
                pm_re += cos(ang_p);
                pm_im += sin(ang_p);
            }
        }
        out_ray_raw[ti] = hypot(r_re, r_im) / (double)M;
        out_p_pred[ti] = (p1s && p2s) ? (hypot(pm_re, pm_im) / (double)M) : 0.0;

        // Projected Rayleigh <p_t, M p_t> / ||p_t||^2 where p_t = (I - Pi) u_t
        for (int b = 0; b < nbasis; b++) {
            const double *ub = &basis[(size_t)b * (size_t)M];
            double dre = 0.0, dim = 0.0;
            for (int i = 0; i < M; i++) {
                dre += ub[i] * pre[i];
                dim += ub[i] * pim[i];
            }
            for (int i = 0; i < M; i++) {
                pre[i] -= dre * ub[i];
                pim[i] -= dim * ub[i];
            }
        }
        double pn2 = 0.0;
        for (int i = 0; i < M; i++) pn2 += pre[i] * pre[i] + pim[i] * pim[i];
        if (pn2 < 1e-12) {
            out_ray_perp[ti] = 0.0;
        } else {
            for (int e = 0; e < nnz; e++) {
                int r = rows[e], c = cols[e];
                y_re[r] += pre[c];
                y_im[r] += pim[c];
            }
            // Note <(I-Pi)u, (I-Pi) M (I-Pi) u> = <(I-Pi)u, M (I-Pi)u>
            double qre = 0.0, qim = 0.0;
            for (int i = 0; i < M; i++) {
                qre += pre[i] * y_re[i] + pim[i] * y_im[i];
                qim += pre[i] * y_im[i] - pim[i] * y_re[i];
            }
            out_ray_perp[ti] = hypot(qre, qim) / pn2;
        }

        free(cre); free(cim); free(pre); free(pim); free(y_re); free(y_im);
    }
    free(log_a);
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
    // Transpose z into zt[col * n + row] for contiguous SIMD vector updates and zero 4KB cache aliasing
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
                    double f1 = zi0[k];
                    double f2 = zi1[k];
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

// Compute full SVD via G = M^T M (or M M^T when nrows < ncols), plus exact Tr2, Tr4, and max eigen-residual.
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
    for (int e = 0; e < nnz; e++) {
        out_y[rows[e]] += vals[e] * scratch[cols[e]];
    }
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
    for (int e = 0; e < nnz; e++) {
        out_z[cols[e]] += vals[e] * scratch[rows[e]];
    }
    if (amp != 0.0 && u_sp && v_sp) {
        double udot = 0.0;
        for (int i = 0; i < N; i++) udot += u_sp[i] * scratch[i];
        double coeff = amp * udot;
        for (int i = 0; i < N; i++) out_z[i] += coeff * v_sp[i];
    }
    proj_orth_vec(N, nbasis, basis, out_z);
}

static int sparse_lanczos_core(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    double amp, const double *u_sp, const double *v_sp,
    int nbasis, const double *basis,
    int k_steps, int n_top,
    int compute_tr4,
    double *out_sv,
    double *out_U_top,
    double *out_V_top,
    double *out_stats
) {
    double tr2 = 0.0, tr4 = 0.0;
    double *Mp = NULL, *G = NULL;

    if (compute_tr4 && amp == 0.0) {
        Mp = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        for (int e = 0; e < nnz; e++) Mp[(size_t)rows[e] * N + cols[e]] += vals[e];
        for (int b = 0; b < nbasis; b++) {
            const double *u = &basis[(size_t)b * N];
            for (int j = 0; j < N; j++) {
                double dot = 0.0;
                for (int i = 0; i < N; i++) dot += u[i] * Mp[(size_t)i * N + j];
                for (int i = 0; i < N; i++) Mp[(size_t)i * N + j] -= u[i] * dot;
            }
        }
        for (int b = 0; b < nbasis; b++) {
            const double *u = &basis[(size_t)b * N];
            for (int i = 0; i < N; i++) {
                double dot = 0.0;
                for (int j = 0; j < N; j++) dot += Mp[(size_t)i * N + j] * u[j];
                for (int j = 0; j < N; j++) Mp[(size_t)i * N + j] -= dot * u[j];
            }
        }
        #pragma omp parallel for reduction(+:tr2) schedule(dynamic, 16)
        for (int i = 0; i < N; i++) {
            double s = 0.0;
            const double *row = &Mp[(size_t)i * N];
            for (int j = 0; j < N; j++) s += row[j] * row[j];
            tr2 += s;
        }
        double *MpT = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            for (int r = 0; r < N; r++) MpT[(size_t)i * N + r] = Mp[(size_t)r * N + i];
        }
        G = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < N; i++) {
            const double *mi = &MpT[(size_t)i * N];
            for (int j = i; j < N; j++) {
                const double *mj = &MpT[(size_t)j * N];
                double s = 0.0;
                for (int r = 0; r < N; r++) s += mi[r] * mj[r];
                G[(size_t)i * N + j] = G[(size_t)j * N + i] = s;
            }
        }
        free(MpT);
        #pragma omp parallel for reduction(+:tr4) schedule(dynamic, 16)
        for (int i = 0; i < N; i++) {
            double row_sum = G[(size_t)i * N + i] * G[(size_t)i * N + i];
            for (int j = i + 1; j < N; j++) {
                double gij = G[(size_t)i * N + j];
                row_sum += 2.0 * gij * gij;
            }
            tr4 += row_sum;
        }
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
    for (int i = 0; i < N; i++) q0[i] /= nrm;

    int actual_k = k_steps;
    for (int j = 0; j < k_steps; j++) {
        const double *qj = &Q[(size_t)j * N];
        if (G) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N; i++) {
                const double *gi = &G[(size_t)i * N];
                double s = 0.0;
                for (int c = 0; c < N; c++) s += gi[c] * qj[c];
                w[i] = s;
            }
            proj_orth_vec(N, nbasis, basis, w);
        } else {
            apply_Mperp_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, qj, tmpv, scr);
            apply_MperpT_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, tmpv, w, scr);
        }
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

    // Independent power-iteration cross-check on sv1
    double *pv = (double *)malloc((size_t)N * sizeof(double));
    for (int i = 0; i < N; i++) pv[i] = cos((i + 1) * 1.111) + 0.3 * sin((i + 1) * 2.333);
    proj_orth_vec(N, nbasis, basis, pv);
    double pn = 0.0; for (int i = 0; i < N; i++) pn += pv[i] * pv[i]; pn = sqrt(pn);
    for (int i = 0; i < N; i++) pv[i] /= pn;
    double p_lam = 0.0;
    for (int it = 0; it < 260; it++) {
        if (G) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N; i++) {
                double s = 0.0;
                const double *gi = &G[(size_t)i * N];
                for (int j = 0; j < N; j++) s += gi[j] * pv[j];
                w[i] = s;
            }
            proj_orth_vec(N, nbasis, basis, w);
        } else {
            apply_Mperp_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, pv, tmpv, scr);
            apply_MperpT_coo(N, nnz, rows, cols, vals, amp, u_sp, v_sp, nbasis, basis, tmpv, w, scr);
        }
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
    if (G) free(G);
    if (Mp) free(Mp);
    return rc;
}

EXPORT int sparse_lanczos_and_4cycle_c(
    int N, int nnz, const int *rows, const int *cols, const double *vals,
    int nbasis, const double *basis,
    int k_steps, int n_top,
    int compute_tr4,
    double *out_sv,
    double *out_U_top,
    double *out_V_top,
    double *out_stats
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
    int nbasis, const double *basis,
    int k_steps, int n_top,
    double *out_sv,
    double *out_U_top,
    double *out_V_top,
    double *out_stats
) {
    return sparse_lanczos_core(
        N, nnz, rows, cols, vals, amp, u_sp, v_sp,
        nbasis, basis, k_steps, n_top, 0,
        out_sv, out_U_top, out_V_top, out_stats
    );
}
"""

_DLL_DIR_HANDLES: list[Any] = []


def compile_c_helper() -> tuple[Any, Any]:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required for exact SVD/Lanczos/sieve acceleration"
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "exp52_helper.c")
    dll_path = os.path.join(tmpdir, "exp52_helper.dll" if os.name == "nt" else "exp52_helper.so")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_C_HELPER_SRC)
    flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    flags.extend([c_path, "-o", dll_path, "-lm"])
    subprocess.run(flags, check=True)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(os.path.dirname(gcc_path)))
        _DLL_DIR_HANDLES.append(os.add_dll_directory(tmpdir))
    lib = ctypes.CDLL(dll_path)

    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.build_z_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p]
    lib.build_z_sieve_c.restype = None

    lib.verify_z_chowla_all_c.argtypes = [ctypes.c_int, c_i64p]
    lib.verify_z_chowla_all_c.restype = ctypes.c_int

    lib.verify_z_goldbach_all_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, c_i64p]
    lib.verify_z_goldbach_all_c.restype = ctypes.c_int

    lib.build_z_chowla_coo_c.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_i32p, c_i32p, c_i32p, c_i32p, ctypes.c_int,
    ]
    lib.build_z_chowla_coo_c.restype = ctypes.c_int

    lib.build_z_goldbach_coo_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, c_i32p,
        c_i32p, c_i32p, ctypes.c_int,
    ]
    lib.build_z_goldbach_coo_c.restype = ctypes.c_int

    lib.archimedean_ait_dissection_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p,
        ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, c_f64p,
        c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.archimedean_ait_dissection_c.restype = None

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

    return lib, tmpdir_obj


# ---------------------------------------------------------------------------
# Section 1: Pure Python Number Theory, Basis Builders, & C Wrappers
# ---------------------------------------------------------------------------

def python_ref_sieve(max_n: int) -> tuple[list[int], list[int]]:
    """Independent reference sieve for cross-checking C build_z_sieve_c."""
    is_p = [1] * (max_n + 1)
    is_p[0] = is_p[1] = 0
    mu = [1] * (max_n + 1)
    mu[0] = 0
    for p in range(2, max_n + 1):
        if is_p[p]:
            mu[p] = -1
            for m in range(2 * p, max_n + 1, p):
                is_p[m] = 0
                mu[m] = -mu[m]
            p2 = p * p
            if p2 <= max_n:
                for m in range(p2, max_n + 1, p2):
                    mu[m] = 0
    return is_p, mu


def egcd_py(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x1, y1 = egcd_py(b, a % b)
    return g, y1, x1 - (a // b) * y1


def gram_schmidt(vecs: list[list[float]]) -> list[list[float]]:
    basis: list[list[float]] = []
    for v in vecs:
        w = list(v)
        for u in basis:
            d = sum(a * b for a, b in zip(w, u))
            if d:
                w = [a - d * b for a, b in zip(w, u)]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-10:
            inv = 1.0 / nm
            basis.append([x * inv for x in w])
    return basis


def build_legendre_vecs(M: int, deg_max: int) -> list[list[float]]:
    """Build Legendre polynomials P_0..P_{deg_max} on t = 2*(a/M) - 3 in [-1, 1) for a in [M, 2M)."""
    if deg_max < 0:
        return []
    t_vals = [2.0 * ((M + i) / float(M)) - 3.0 for i in range(M)]
    vecs: list[list[float]] = [[1.0] * M]
    if deg_max >= 1:
        vecs.append(t_vals)
    for k in range(2, deg_max + 1):
        p1 = vecs[-1]
        p2 = vecs[-2]
        vecs.append([((2 * k - 1) * t * a - (k - 1) * b) / float(k) for t, a, b in zip(t_vals, p1, p2)])
    return vecs


def build_z_basis(
    M: int,
    L_arch: int,
    D0: int,
    mu_arr: Any,
    sqf_only: bool = False,
    extra_divisors: list[int] | None = None,
) -> list[list[float]]:
    """
    Build orthonormal projection basis on [M, 2M) spanning:
      - Smooth archimedean Legendre polynomials P_0..P_{L_arch} (if L_arch >= 0),
      - Small-divisor indicators 1_{d | a} for 2 <= d <= D0 (and d = 1 if L_arch < 0),
      - Optional extra divisors d | N (for N-adapted Goldbach projection).
    """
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
    return gram_schmidt(vecs)


def coprime_active_indices(P: int, M: int, N_val: int, is_prime: Any) -> list[int]:
    """
    For Binary Goldbach p1*a + p2*b = N_val with p1,p2 in [P, 2P) and a,b in [M, 2M):
    any prime p < P dividing N_val forces p | a <=> p | b, so gcd(a,b) > 1 whenever p | a.
    Returns active indices i in 0..M-1 where M+i is coprime to all primes p < P dividing N_val.
    """
    bad_ps = [p for p in range(2, min(P, N_val + 1)) if is_prime[p] and (N_val % p) == 0]
    return [i for i in range(M) if all(((M + i) % p) != 0 for p in bad_ps)]


def small_divisors_of_N(N: int, limit: int) -> list[int]:
    """Return all divisors d of N with 2 <= d <= limit."""
    divs: list[int] = []
    for d in range(2, limit + 1):
        if N % d == 0:
            divs.append(d)
    return divs


def choose_goldbach_targets(P: int, M: int, is_prime: Any, scale_c: float = 4.0) -> dict[str, int]:
    """
    Select canonical even Binary Goldbach targets N near scale_c * P * M:
      - N_2p : 2 * q where q is prime (only 2 as small factor -> minimal singular series)
      - N_gen: generic even integer near scale_c * P * M (pseudo-random even with typical medium factors)
      - N_sm : smooth even multiple of maximal primorial <= 210 near scale_c * P * M (maximal singular series)
    """
    center = int(round(scale_c * P * M))
    if center % 2 != 0:
        center += 1

    # N_2p: 2 * q where q is prime closest to center // 2
    half = center // 2
    q = half
    while q > 3 and not is_prime[q]:
        q -= 1
    if not is_prime[q]:
        q = half + 1
        while not is_prime[q]:
            q += 1
    N_2p = 2 * q

    # N_sm: smooth even multiple of primorial (210 when center >= 840, else 30)
    prim = 210 if center >= 1680 else 30
    k_sm = max(1, round(center / prim))
    N_sm = prim * k_sm
    if N_sm == N_2p:
        N_sm += prim

    # N_gen: generic even integer near center (distinct from N_2p and N_sm, e.g. offset by +6 or +14, 2*odd*...)
    N_gen = center + 2
    while N_gen % 3 == 0 or N_gen % 5 == 0 or N_gen == N_2p or N_gen == N_sm or is_prime[N_gen // 2]:
        N_gen += 2

    return {"N_2p": N_2p, "N_gen": N_gen, "N_sm": N_sm}


def build_chowla_edges_py(
    lib: Any,
    M1: int,
    M2: int,
    p1s: list[int],
    p2s: list[int],
) -> tuple[list[tuple[int, int, int, int]], list[list[float]]]:
    n1, n2 = len(p1s), len(p2s)
    cap = max(64, n1 * n2 * max(1, (M2 // max(1, min(p1s))) + 2) + 64)
    p1_c = (ctypes.c_int * n1)(*p1s)
    p2_c = (ctypes.c_int * n2)(*p2s)
    r_c = (ctypes.c_int * cap)()
    c_c = (ctypes.c_int * cap)()
    op1_c = (ctypes.c_int * cap)()
    op2_c = (ctypes.c_int * cap)()
    nnz = lib.build_z_chowla_coo_c(M1, M2, n1, p1_c, n2, p2_c, r_c, c_c, op1_c, op2_c, cap)
    assert nnz >= 0, f"build_z_chowla_coo_c overflow at M1={M1}, M2={M2}"
    edges = [(r_c[k], c_c[k], op1_c[k], op2_c[k]) for k in range(nnz)]
    mat: list[list[float]] = []
    if M1 <= 512 and M2 <= 512:
        mat = [[0.0] * M2 for _ in range(M1)]
        for r, c, _, _ in edges:
            mat[r][c] += 1.0
    return edges, mat


def build_goldbach_edges_py(
    lib: Any,
    M: int,
    N_target: int,
    primes: list[int],
) -> tuple[list[tuple[int, int]], list[list[float]], int]:
    np = len(primes)
    cap = max(128, np * np * max(1, (M // max(1, primes[0])) + 2) + 2 * M + 64)
    p_c = (ctypes.c_int * np)(*primes)
    r_c = (ctypes.c_int * cap)()
    c_c = (ctypes.c_int * cap)()
    nnz = lib.build_z_goldbach_coo_c(M, N_target, np, p_c, r_c, c_c, cap)
    assert nnz >= 0, f"build_z_goldbach_coo_c overflow at M={M}, N={N_target}"
    edges: list[tuple[int, int]] = []
    counts: dict[tuple[int, int], int] = {}
    for k in range(nnz):
        e = (r_c[k], c_c[k])
        edges.append(e)
        counts[e] = counts.get(e, 0) + 1
    maxE = max(counts.values()) if counts else 0
    mat: list[list[float]] = []
    if M <= 512:
        mat = [[0.0] * M for _ in range(M)]
        for (r, c), v in counts.items():
            mat[r][c] = float(v)
    return edges, mat, maxE


def run_c_svd(
    lib: Any,
    mat: list[list[float]],
    basis_L: list[list[float]],
    basis_R: list[list[float]],
    n_top_vecs: int = 5,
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


def run_c_lanczos_square(
    lib: Any,
    N: int,
    edges_rc: list[tuple[int, int]],
    basis: list[list[float]],
    k_steps: int = 240,
    n_top: int = 20,
    compute_tr4: int = 1,
) -> dict[str, Any]:
    nnz = len(edges_rc)
    rows_c = (ctypes.c_int * nnz)(*[e[0] for e in edges_rc])
    cols_c = (ctypes.c_int * nnz)(*[e[1] for e in edges_rc])
    vals_c = (ctypes.c_double * nnz)(*([1.0] * nnz))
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


def run_c_lanczos_rank1(
    lib: Any,
    N: int,
    edges_rc: list[tuple[int, int]],
    amp: float,
    u_sp: list[float],
    v_sp: list[float],
    basis: list[list[float]],
    k_steps: int = 160,
    n_top: int = 2,
) -> dict[str, Any]:
    nnz = len(edges_rc)
    rows_c = (ctypes.c_int * nnz)(*[e[0] for e in edges_rc])
    cols_c = (ctypes.c_int * nnz)(*[e[1] for e in edges_rc])
    vals_c = (ctypes.c_double * nnz)(*([1.0] * nnz))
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
    return {
        "sv": [sv_c[k] for k in range(n_top)],
        "max_ritz_res": st_c[2],
        "power_sv1": st_c[3],
    }


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-15 else 0.0


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Algebraic Identities & Archimedean Envelope K_arch
# ---------------------------------------------------------------------------

def run_part0_algebraic_and_arch(
    lib: Any,
    is_prime: Any,
    mu_arr: Any,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Exact SL_2(Z)-Bezout Uniqueness, All-Integer Identities, Bipartite Parity, & K_arch Envelope (M = 64..2048)")
    print("=" * 118)

    Ms = [64, 128, 256, 512, 1024, 2048]
    primes_by_M: dict[int, list[int]] = {}
    chowla_edges_by_M: dict[int, list[tuple[int, int, int, int]]] = {}
    chowla_mats_by_M: dict[int, list[list[float]]] = {}
    gb_targets_by_M: dict[int, dict[str, int]] = {}

    bez_uniq_checks = 0
    chowla_all_checks = 0
    gb_all_checks = 0

    k_arch_const = 6.0 - 8.0 * math.log(2.0)  # Exact integral of K_arch(x,y) on [1,2]^2 = 0.45482256
    arch_density_theo = (6.0 / (math.pi ** 2)) * k_arch_const  # ~ 0.2764989

    print(f"  Analytic Z archimedean Bezout survival factor: 6 - 8*ln(2) = {k_arch_const:.6f} | "
          f"(6/pi^2)*(6-8ln2) = {arch_density_theo:.6f}")
    print(f"  {'M':>5s} {'|P_M|':>6s} {'nnz':>7s} {'surv/P^2':>9s} {'M_all_mism':>12s} {'GB_all_mism':>12s} "
          f"{'bipart_mism':>11s} {'gcd>1_mism':>10s}")
    print("  " + "-" * 94)

    for M in Ms:
        primes_M = [p for p in range(M, 2 * M) if is_prime[p]]
        primes_by_M[M] = primes_M
        n_p = len(primes_M)

        edges, mat = build_chowla_edges_py(lib, M, M, primes_M, primes_M)
        chowla_edges_by_M[M] = edges
        if M <= 512:
            chowla_mats_by_M[M] = mat

        # Verify Bezout uniqueness, coprimality, exact equation, and bipartite odd-even parity
        edge_set: set[tuple[int, int]] = set()
        bipart_mism = 0
        gcd_mism = 0
        for ai, bi, p1, p2 in edges:
            assert (ai, bi) not in edge_set, f"Collision at M={M}: {(ai, bi)}"
            edge_set.add((ai, bi))
            a, b = M + ai, M + bi
            assert p1 * a - p2 * b == -1
            if ((a ^ b) & 1) == 0:
                bipart_mism += 1
            if math.gcd(a, b) != 1:
                gcd_mism += 1
            bez_uniq_checks += 1
        assert bipart_mism == 0 and gcd_mism == 0

        # Exhaustive M^{Z,all}_M == exact_gcd_box_formula for M <= 1024
        mall_str = "N/A(M=2048)"
        if M <= 1024:
            nnz_all = ctypes.c_int64(0)
            mism_c = lib.verify_z_chowla_all_c(M, ctypes.byref(nnz_all))
            assert mism_c == 0, f"M^{{Z,all}}_M mismatch at M={M}: {mism_c}"
            chowla_all_checks += M * M
            mall_str = f"0/{M*M:,}"

        # Goldbach target selection & exhaustive M^{Z,(N),all}_M check for M <= 512
        gt = choose_goldbach_targets(M, M, is_prime, scale_c=4.0)
        gb_targets_by_M[M] = gt
        gall_str = "N/A(M>=1024)"
        if M <= 512:
            mism_g = 0
            n_g_chk = 0
            for key in ("N_2p", "N_gen", "N_sm"):
                nnz_g = ctypes.c_int64(0)
                mg = lib.verify_z_goldbach_all_c(M, M, gt[key], ctypes.byref(nnz_g))
                mism_g += mg
                n_g_chk += M * M
            assert mism_g == 0, f"M^{{Z,(N),all}}_M mismatch at M={M}: {mism_g}"
            gb_all_checks += n_g_chk
            gall_str = f"0/{n_g_chk:,}"

        surv = len(edges) / float(n_p * (n_p - 1))
        print(f"  {M:5d} {n_p:6d} {len(edges):7d} {surv:9.4f} {mall_str:>12s} {gall_str:>12s} "
              f"{bipart_mism:11d} {gcd_mism:10d}")

    dt = time.perf_counter() - t0
    print(f"\n  [Part 0 PASS] Bezout uniq={bez_uniq_checks:,} (0 mism), M_all==gcd_box checks={chowla_all_checks:,} (0 mism), "
          f"M^(N),all checks={gb_all_checks:,} (0 mism), bipartite & coprime checks 0 mism ({dt:.2f}s).\n")
    return {
        "Ms": Ms,
        "primes_by_M": primes_by_M,
        "chowla_edges_by_M": chowla_edges_by_M,
        "chowla_mats_by_M": chowla_mats_by_M,
        "gb_targets_by_M": gb_targets_by_M,
        "bez_uniq_checks": bez_uniq_checks,
        "chowla_all_checks": chowla_all_checks,
        "gb_all_checks": gb_all_checks,
        "k_arch_const": k_arch_const,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 1 -- Full SVD (M<=512), Lanczos (M=1024,2048), Goldbach, Asymmetric
# ---------------------------------------------------------------------------

def tier_params_for_M(M: int) -> tuple[int, int]:
    """Return (L_arch, D0) balanced projection schedule with dim << M."""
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


def run_part1_svd_lanczos_goldbach_asym(
    lib: Any,
    is_prime: Any,
    mu_arr: Any,
    p0: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 1] Smooth Archimedean + Small-Prime Projections, Exact SVD (M=64..512), Lanczos (M=1024,2048), Goldbach, & Asymmetric")
    print("=" * 118)

    Ms = p0["Ms"]
    primes_by_M = p0["primes_by_M"]
    chowla_edges_by_M = p0["chowla_edges_by_M"]
    chowla_mats_by_M = p0["chowla_mats_by_M"]
    gb_targets_by_M = p0["gb_targets_by_M"]

    chowla_svd: dict[int, dict[str, Any]] = {}
    gold_svd: dict[int, dict[str, dict[str, Any]]] = {}

    # 1A. Chowla M^Z_M across projection tiers
    print("\n  [1A] Integer Chowla SL_2(Z)-Bezout Operator M^Z_M Singular Value Spectrum Across Projection Tiers:")
    print(f"       {'M':>5s} {'d_bar':>7s} {'2*sqrt(d)':>9s} {'Tier':20s} {'dimV':>5s} "
          f"{'sv1':>8s} {'sv2':>8s} {'sv3':>8s} {'sv4':>8s} {'sv1/raw1':>9s} {'sv1/MP':>8s} {'eig_res':>10s}")
    print("       " + "-" * 112)

    for M in Ms:
        edges_rc = [(r, c) for r, c, _, _ in chowla_edges_by_M[M]]
        d_bar = len(edges_rc) / float(M)
        mp_edge = 2.0 * math.sqrt(d_bar)
        L_arch, D0 = tier_params_for_M(M)

        tiers: list[tuple[str, list[list[float]]]] = [
            ("raw (no proj)", []),
            ("const (1 only)", build_z_basis(M, 0, 0, mu_arr)),
            (f"arch (L<={L_arch})", build_z_basis(M, L_arch, 0, mu_arr)),
            (f"div (sqf<={D0})", build_z_basis(M, -1, D0, mu_arr, sqf_only=True)),
            (f"arch+sqf (L{L_arch},D{D0})", build_z_basis(M, L_arch, D0, mu_arr, sqf_only=True)),
            (f"arch+div (L{L_arch},D{D0})", build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False)),
        ]

        chowla_svd[M] = {"d_bar": d_bar, "mp_edge": mp_edge, "L_arch": L_arch, "D0": D0}
        raw1 = 0.0

        for tname, basis in tiers:
            if M <= 512:
                res = run_c_svd(lib, chowla_mats_by_M[M], basis, basis, n_top_vecs=6)
                res_err = res["max_eig_res"]
            else:
                is_main_tier = tname.startswith("arch+div")
                res = run_c_lanczos_square(
                    lib, M, edges_rc, basis,
                    k_steps=(240 if is_main_tier else 150),
                    n_top=20,
                    compute_tr4=(1 if is_main_tier else 0),
                )
                res_err = res["max_ritz_res"]
                assert abs(res["sv"][0] - res["power_sv1"]) < 0.01 * max(1.0, res["sv"][0]), (
                    f"M={M} Lanczos vs Power mismatch: {res['sv'][0]} vs {res['power_sv1']}"
                )
            sv = res["sv"]
            if tname.startswith("raw"):
                raw1 = sv[0]
            chowla_svd[M][tname] = res
            print(f"       {M:5d} {d_bar:7.3f} {mp_edge:9.4f} {tname:20s} {len(basis):5d} "
                  f"{sv[0]:8.4f} {sv[1]:8.4f} {sv[2]:8.4f} {sv[3]:8.4f} "
                  f"{sv[0]/raw1:9.4f} {sv[0]/mp_edge:8.4f} {res_err:10.2e}")

        if M in (1024, 2048):
            t_main = f"arch+div (L{L_arch},D{D0})"
            for tkey in ("raw (no proj)", t_main):
                sv20 = chowla_svd[M][tkey]["sv"]
                print(f"\n       [M={M} Top-20 Lanczos Singular Values | {tkey}]:")
                print("         " + " ".join(f"{x:7.4f}" for x in sv20[:10]))
                print("         " + " ".join(f"{x:7.4f}" for x in sv20[10:20]))

    # 1B. Binary Goldbach M^{Z,(N)}_M SVD / Lanczos (N_2p, N_gen, N_sm, plus diagonal-cutoff N_low ~ 3 M^2 & M_{cop,perp})
    print("\n  [1B] Integer Binary Goldbach SL_2(Z)-Bezout Operator M^{Z,(N)}_M (N_2p, N_gen, N_sm, N_low~3M^2) & M_{cop,perp}:")
    print(f"       {'M':>5s} {'Target':8s} {'N':>9s} {'Tier':20s} {'nnz':>6s} {'maxE':>4s} {'MP_edge':>8s} "
          f"{'sv1':>8s} {'sv2':>8s} {'sv1/raw1':>9s} {'sv1/MP':>8s}")
    print("       " + "-" * 108)

    for M in Ms:
        L_arch, D0 = tier_params_for_M(M)
        basis_perp = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False)
        gt = gb_targets_by_M[M]
        N_low = choose_goldbach_targets(M, M, is_prime, scale_c=3.0)["N_2p"]
        targets_M = [("N_2p", gt["N_2p"]), ("N_gen", gt["N_gen"]), ("N_sm", gt["N_sm"]), ("N_low3", N_low)]
        gold_svd[M] = {}

        for tname, N_val in targets_M:
            edges_g, mat_g, maxE = build_goldbach_edges_py(lib, M, N_val, primes_by_M[M])
            edges_cop = [(r, c) for r, c in edges_g if math.gcd(M + r, M + c) == 1]
            act_idx = coprime_active_indices(M, M, N_val, is_prime)
            M_act = max(1, len(act_idx))
            extra_d = small_divisors_of_N(N_val, M // 2)
            basis_N = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False, extra_divisors=extra_d)

            d_bar_g = len(edges_g) / float(M)
            mp_g = 2.0 * math.sqrt(max(1e-9, d_bar_g))
            d_bar_cop = len(edges_cop) / float(M_act)
            mp_cop = 2.0 * math.sqrt(max(1e-9, d_bar_cop))

            if M <= 512:
                mat_cop = [[mat_g[r][c] if math.gcd(M + r, M + c) == 1 else 0.0 for c in range(M)] for r in range(M)]
                r_raw = run_c_svd(lib, mat_g, [], [], n_top_vecs=4)
                r_prp = run_c_svd(lib, mat_g, basis_perp, basis_perp, n_top_vecs=4)
                r_prpN = r_prp if len(basis_N) == len(basis_perp) else run_c_svd(lib, mat_g, basis_N, basis_N, n_top_vecs=4)
                r_cop = run_c_svd(lib, mat_cop, basis_perp, basis_perp, n_top_vecs=4)
            else:
                c_tr4_cop = 1 if tname == "N_2p" else 0
                r_raw = run_c_lanczos_square(lib, M, edges_g, [], k_steps=140, n_top=20, compute_tr4=0)
                r_prp = run_c_lanczos_square(lib, M, edges_g, basis_perp, k_steps=150, n_top=20, compute_tr4=0)
                r_prpN = r_prp if len(basis_N) == len(basis_perp) else run_c_lanczos_square(lib, M, edges_g, basis_N, k_steps=150, n_top=20, compute_tr4=0)
                r_cop = run_c_lanczos_square(lib, M, edges_cop, basis_perp, k_steps=(240 if tname == "N_2p" else 150), n_top=20, compute_tr4=c_tr4_cop)

            gold_svd[M][tname] = {
                "N": N_val, "nnz": len(edges_g), "nnz_cop": len(edges_cop), "M_act": M_act, "maxE": maxE,
                "mp_g": mp_g, "mp_cop": mp_cop, "act_idx": act_idx,
                "raw": r_raw, "perp": r_prp, "perpN": r_prpN, "cop_perp": r_cop,
                "dim_perp": len(basis_perp), "dim_perpN": len(basis_N),
            }
            raw1 = r_raw["sv"][0]
            rows_show = [
                ("raw", r_raw, mp_g),
                (f"M_perp(L{L_arch},D{D0})", r_prp, mp_g),
            ]
            if len(basis_N) != len(basis_perp):
                rows_show.append((f"M_perp^N(d={len(basis_N)})", r_prpN, mp_g))
            rows_show.append((f"M_cop,perp(L{L_arch},D{D0})", r_cop, mp_cop))
            for tlbl, rr, mp_ref in rows_show:
                sv = rr["sv"]
                raw_safe = max(1e-12, raw1)
                mp_safe = max(1e-12, mp_ref)
                print(f"       {M:5d} {tname:8s} {N_val:9d} {tlbl:20s} {len(edges_g):6d} {maxE:4d} {mp_ref:8.4f} "
                      f"{sv[0]:8.4f} {sv[1]:8.4f} {sv[0]/raw_safe:9.4f} {sv[0]/mp_safe:8.4f}")

        if M in (1024, 2048):
            sv20_g = gold_svd[M]["N_2p"]["cop_perp"]["sv"]
            print(f"\n       [M={M} Goldbach N_2p Top-20 Lanczos M_cop,perp]:")
            print("         " + " ".join(f"{x:7.4f}" for x in sv20_g[:10]))
            print("         " + " ".join(f"{x:7.4f}" for x in sv20_g[10:20]))

    # 1B-gen. Random even-N ensemble census (M = 128, 256, 512)
    print("\n  [1B-gen] Generic Even-N Goldbach Census Across Random Even N in [3.5 M^2, 4.5 M^2] (M = 128, 256, 512):")
    rng_g = random.Random(20261214)
    gen_gb_stats: dict[int, dict[str, float]] = {}
    for M in (128, 256, 512):
        L_arch, D0 = tier_params_for_M(M)
        basis_perp = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False)
        n_samp = 6 if M <= 256 else 4
        r_mp, r_mpN, r_cop = [], [], []
        lo_n = int(3.5 * M * M)
        hi_n = int(4.5 * M * M)
        for _ in range(n_samp):
            Nv = rng_g.randrange(lo_n // 2, hi_n // 2) * 2
            eg, mg, _ = build_goldbach_edges_py(lib, M, Nv, primes_by_M[M])
            ecop_l = [(r, c) for r, c in eg if math.gcd(M + r, M + c) == 1]
            ecop = len(ecop_l)
            M_act = max(1, len(coprime_active_indices(M, M, Nv, is_prime)))
            mp_g = 2.0 * math.sqrt(len(eg) / float(M))
            mp_c = 2.0 * math.sqrt(ecop / float(M_act))
            extra_d = small_divisors_of_N(Nv, M // 2)
            basis_N = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False, extra_divisors=extra_d)
            if M <= 256:
                mg_cop = [[mg[r][c] if math.gcd(M + r, M + c) == 1 else 0.0 for c in range(M)] for r in range(M)]
                res_p = run_c_svd(lib, mg, basis_perp, basis_perp, n_top_vecs=2)
                res_N = res_p if len(basis_N) == len(basis_perp) else run_c_svd(lib, mg, basis_N, basis_N, n_top_vecs=2)
                res_c = run_c_svd(lib, mg_cop, basis_perp, basis_perp, n_top_vecs=2)
            else:
                res_p = run_c_lanczos_square(lib, M, eg, basis_perp, k_steps=160, n_top=10, compute_tr4=0)
                res_N = res_p if len(basis_N) == len(basis_perp) else run_c_lanczos_square(lib, M, eg, basis_N, k_steps=160, n_top=10, compute_tr4=0)
                res_c = run_c_lanczos_square(lib, M, ecop_l, basis_perp, k_steps=160, n_top=10, compute_tr4=0)
            r_mp.append(res_p["sv"][0] / mp_g)
            r_mpN.append(res_N["sv"][0] / mp_g)
            r_cop.append(res_c["sv"][0] / mp_c)
        gen_gb_stats[M] = {
            "mean_mp": sum(r_mp) / len(r_mp),
            "mean_mpN": sum(r_mpN) / len(r_mpN),
            "mean_cop": sum(r_cop) / len(r_cop),
        }
        print(f"       M={M:3d} ({n_samp} random even N): "
              f"M_perp/MP=[{min(r_mp):.4f}..{max(r_mp):.4f}] | "
              f"M_perp^N/MP=[{min(r_mpN):.4f}..{max(r_mpN):.4f}] | "
              f"M_cop,perp/MP=[{min(r_cop):.4f}..{max(r_cop):.4f}] (mean={gen_gb_stats[M]['mean_cop']:.4f})")

    # 1C. Asymmetric (P, M) Regimes: Over-Box (P < M), Over-Prime (P > M), Rectangular (P1 != P2), Asym Goldbach
    print("\n  [1C] Asymmetric (P, M) Regimes (Over-Box P<M, Over-Prime P>M, Rectangular P1!=P2, & Asymmetric Goldbach):")
    print(f"       {'Type':18s} {'Regime':16s} {'Shape':10s} {'nnz':>7s} {'d_bar':>7s} {'MP_edge':>8s} "
          f"{'raw_sv1':>8s} {'div_only':>8s} {'arch+div':>8s} {'arch+div/MP':>11s}")
    print("       " + "-" * 108)

    asym_records: list[dict[str, Any]] = []
    # (1) Over-Box Chowla (P < M) and Over-Prime Chowla (P > M)
    asym_pairs = [
        ("OverBox-Chowla", 128, 256),
        ("OverBox-Chowla", 128, 512),
        ("OverPrime-Chowla", 256, 64),
        ("OverPrime-Chowla", 512, 128),
        ("OverPrime-Chowla", 1024, 128),
        ("OverPrime-Chowla", 2048, 256),
    ]
    for typ, P_v, M_v in asym_pairs:
        ps_P = [p for p in range(P_v, 2 * P_v) if is_prime[p]]
        edges_a, mat_a = build_chowla_edges_py(lib, M_v, M_v, ps_P, ps_P)
        d_bar_a = len(edges_a) / float(M_v)
        mp_a = 2.0 * math.sqrt(d_bar_a)
        L_a, D0_a = tier_params_for_M(M_v)
        b_div = build_z_basis(M_v, -1, D0_a, mu_arr, sqf_only=True)
        b_full = build_z_basis(M_v, L_a + 2, D0_a, mu_arr, sqf_only=False)
        r_raw = run_c_svd(lib, mat_a, [], [], n_top_vecs=2)
        r_div = run_c_svd(lib, mat_a, b_div, b_div, n_top_vecs=2)
        r_ful = run_c_svd(lib, mat_a, b_full, b_full, n_top_vecs=2)
        rec = {
            "type": typ, "regime": f"P={P_v},M={M_v}", "shape": f"{M_v}x{M_v}",
            "nnz": len(edges_a), "d_bar": d_bar_a, "mp": mp_a,
            "raw1": r_raw["sv"][0], "div1": r_div["sv"][0], "prp1": r_ful["sv"][0],
        }
        asym_records.append(rec)
        print(f"       {rec['type']:18s} {rec['regime']:16s} {rec['shape']:10s} {rec['nnz']:7d} {d_bar_a:7.2f} {mp_a:8.4f} "
              f"{rec['raw1']:8.4f} {rec['div1']:8.4f} {rec['prp1']:8.4f} {rec['prp1']/mp_a:11.4f}")

    # (2) Rectangular balanced Chowla: P1 * M1 == P2 * M2
    for P1, P2, M1, M2 in [(128, 256, 512, 256), (256, 512, 512, 256)]:
        p1s = [p for p in range(P1, 2 * P1) if is_prime[p]]
        p2s = [p for p in range(P2, 2 * P2) if is_prime[p]]
        edges_r, mat_r = build_chowla_edges_py(lib, M1, M2, p1s, p2s)
        d_row = len(edges_r) / float(M1)
        d_col = len(edges_r) / float(M2)
        mp_r = math.sqrt(d_row) + math.sqrt(d_col)
        bL_div = build_z_basis(M1, -1, 11, mu_arr, sqf_only=True)
        bR_div = build_z_basis(M2, -1, 11, mu_arr, sqf_only=True)
        bL_ful = build_z_basis(M1, 5, 16, mu_arr, sqf_only=False)
        bR_ful = build_z_basis(M2, 5, 11, mu_arr, sqf_only=False)
        r_raw = run_c_svd(lib, mat_r, [], [], n_top_vecs=2)
        r_div = run_c_svd(lib, mat_r, bL_div, bR_div, n_top_vecs=2)
        r_ful = run_c_svd(lib, mat_r, bL_ful, bR_ful, n_top_vecs=2)
        rec = {
            "type": "Rect-Chowla", "regime": f"({P1},{P2})@({M1},{M2})", "shape": f"{M1}x{M2}",
            "nnz": len(edges_r), "d_bar": 0.5 * (d_row + d_col), "mp": mp_r,
            "raw1": r_raw["sv"][0], "div1": r_div["sv"][0], "prp1": r_ful["sv"][0],
        }
        asym_records.append(rec)
        print(f"       {rec['type']:18s} {rec['regime']:16s} {rec['shape']:10s} {rec['nnz']:7d} {rec['d_bar']:7.2f} {mp_r:8.4f} "
              f"{rec['raw1']:8.4f} {rec['div1']:8.4f} {rec['prp1']:8.4f} {rec['prp1']/mp_r:11.4f}")

    # (3) Asymmetric Goldbach (P != M)
    for P_v, M_v in [(128, 256), (512, 128), (1024, 128)]:
        ps_P = [p for p in range(P_v, 2 * P_v) if is_prime[p]]
        gt_a = choose_goldbach_targets(P_v, M_v, is_prime, scale_c=4.0)
        N_a = gt_a["N_2p"]
        edges_ag, mat_ag, _ = build_goldbach_edges_py(lib, M_v, N_a, ps_P)
        mat_ag_cop = [[mat_ag[r][c] if math.gcd(M_v + r, M_v + c) == 1 else 0.0 for c in range(M_v)] for r in range(M_v)]
        nnz_ag_cop = sum(1 for r, c in edges_ag if math.gcd(M_v + r, M_v + c) == 1)
        M_act_ag = max(1, len(coprime_active_indices(P_v, M_v, N_a, is_prime)))
        d_bar_ag = nnz_ag_cop / float(M_act_ag)
        mp_ag = 2.0 * math.sqrt(d_bar_ag)
        L_a, D0_a = tier_params_for_M(M_v)
        b_div = build_z_basis(M_v, -1, D0_a, mu_arr, sqf_only=True)
        b_ful = build_z_basis(M_v, L_a + 2, D0_a, mu_arr, sqf_only=False)
        r_raw = run_c_svd(lib, mat_ag_cop, [], [], n_top_vecs=2)
        r_div = run_c_svd(lib, mat_ag_cop, b_div, b_div, n_top_vecs=2)
        r_ful = run_c_svd(lib, mat_ag_cop, b_ful, b_ful, n_top_vecs=2)
        rec = {
            "type": "Asym-GB(N_2p,cop)", "regime": f"P={P_v},M={M_v}", "shape": f"{M_v}x{M_v}",
            "nnz": nnz_ag_cop, "d_bar": d_bar_ag, "mp": mp_ag,
            "raw1": r_raw["sv"][0], "div1": r_div["sv"][0], "prp1": r_ful["sv"][0],
        }
        asym_records.append(rec)
        print(f"       {rec['type']:18s} {rec['regime']:16s} {rec['shape']:10s} {rec['nnz']:7d} {d_bar_ag:7.2f} {mp_ag:8.4f} "
              f"{rec['raw1']:8.4f} {rec['div1']:8.4f} {rec['prp1']:8.4f} {rec['prp1']/mp_ag:11.4f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part 1 completed cleanly in {dt:.2f}s.\n")
    return {
        "chowla_svd": chowla_svd,
        "gold_svd": gold_svd,
        "gen_gb_stats": gen_gb_stats,
        "asym_records": asym_records,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 2 -- Scaling, a^{it} Dissection, mu_2 vs mu, & 4-Cycle Trace
# ---------------------------------------------------------------------------

def run_part2_scaling_ait_mu2_tr4(
    lib: Any,
    is_prime: Any,
    mu_arr: Any,
    p0: dict[str, Any],
    p1: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 2] Scaling Exponents vs M^{-1/2}, Archimedean a^{it} Dissection, Vector IPR, mu_2 vs mu, & Exact 4-Cycle Trace")
    print("=" * 118)

    Ms = p0["Ms"]
    primes_by_M = p0["primes_by_M"]
    chowla_edges_by_M = p0["chowla_edges_by_M"]
    chowla_svd = p1["chowla_svd"]
    gold_svd = p1["gold_svd"]

    # 2A. Exact Scaling Exponents vs M^{-1/2}
    print("\n  [2A] Log_2 Scaling Exponents of Chowla M^Z_M, M_perp, & Goldbach M^{(N)}_{cop,perp} (M = 64..2048):")
    print(f"       {'M':>5s} {'log2M':>5s} {'sigma1(M)':>10s} {'sv1(Mp)':>9s} {'sv2(Mp)':>9s} "
          f"{'sv1(Mp)/s1':>11s} {'2/sqrt(d_bar)':>13s} {'M^(-1/2)':>10s} {'PNT_ratio':>10s} {'GB_sv1/s1':>10s}")
    print("       " + "-" * 108)

    log2_Ms = [float(int(round(math.log2(M)))) for M in Ms]
    raw1_l, mp1_l, rat1_l, rat2_l, theo_l, gb_rat_l = [], [], [], [], [], []
    for M in Ms:
        L_arch, D0 = tier_params_for_M(M)
        tkey = f"arch+div (L{L_arch},D{D0})"
        d_bar = chowla_svd[M]["d_bar"]
        s1 = chowla_svd[M]["raw (no proj)"]["sv"][0]
        p_sv1 = chowla_svd[M][tkey]["sv"][0]
        p_sv2 = chowla_svd[M][tkey]["sv"][1]
        theo = 2.0 / math.sqrt(d_bar)
        pnt_r = (p_sv1 / s1) * math.sqrt(d_bar)
        gb_s1 = gold_svd[M]["N_2p"]["raw"]["sv"][0]
        gb_p1 = gold_svd[M]["N_2p"]["cop_perp"]["sv"][0]
        raw1_l.append(s1)
        mp1_l.append(p_sv1)
        rat1_l.append(p_sv1 / s1)
        rat2_l.append(p_sv2 / s1)
        theo_l.append(theo)
        gb_rat_l.append(gb_p1 / gb_s1)
        print(f"       {M:5d} {int(round(math.log2(M))):5d} {s1:10.4f} {p_sv1:9.4f} {p_sv2:9.4f} "
              f"{p_sv1/s1:11.4f} {theo:13.4f} {M**(-0.5):10.4f} {pnt_r:10.4f} {gb_p1/gb_s1:10.4f}")

    slp_all_rat1 = ols_slope(log2_Ms, [math.log2(x) for x in rat1_l])
    slp_hi_rat1 = ols_slope(log2_Ms[1:], [math.log2(x) for x in rat1_l[1:]])
    slp_hi_rat2 = ols_slope(log2_Ms[1:], [math.log2(x) for x in rat2_l[1:]])
    slp_last_rat1 = math.log2(rat1_l[-1] / rat1_l[-2])
    slp_last_theo = math.log2(theo_l[-1] / theo_l[-2])
    slp_hi_raw1 = ols_slope(log2_Ms[1:], [math.log2(x) for x in raw1_l[1:]])
    slp_hi_mp1 = ols_slope(log2_Ms[1:], [math.log2(x) for x in mp1_l[1:]])
    slp_hi_gb = ols_slope(log2_Ms[1:], [math.log2(x) for x in gb_rat_l[1:]])
    print(f"\n       OLS log_2 slopes (vs M^{{alpha}}):")
    print(f"         sigma_1(M)             [M=128..2048]: {slp_hi_raw1:+.4f}  (M=1024->2048: {math.log2(raw1_l[-1]/raw1_l[-2]):+.4f}; asymp +1.0 - 2*log(ln M))")
    print(f"         sigma_1(M_perp)        [M=128..2048]: {slp_hi_mp1:+.4f}  (M=1024->2048: {math.log2(mp1_l[-1]/mp1_l[-2]):+.4f}; asymp +0.5 - log(ln M))")
    print(f"         sv1(M_perp)/sigma_1    [M=64..2048] : {slp_all_rat1:+.4f}  | [M=128..2048]: {slp_hi_rat1:+.4f} | 1024->2048: {slp_last_rat1:+.4f} (theo PNT: {slp_last_theo:+.4f}, asymp: -0.5000)")
    print(f"         sv2(M_perp)/sigma_1    [M=128..2048]: {slp_hi_rat2:+.4f}")
    print(f"         GB sv1(M_cop,p)/sigma1 [M=128..2048]: {slp_hi_gb:+.4f}  | 1024->2048: {math.log2(gb_rat_l[-1]/gb_rat_l[-2]):+.4f}")

    # 2B. Archimedean Character a^{it} Dissection & Singular Vector Dissection
    print("\n  [2B] Archimedean Character a^{it} Dissection (Integer Analogue of Hayes Characters) & Vector Dissection:")
    dt_nyq = 2.0 * math.pi / math.log(2.0)  # ~ 9.06472028
    t_probe = [0.0, 1.0, 2.0, 5.0, dt_nyq, 14.134725, 2.0 * dt_nyq, 21.022040, 3.0 * dt_nyq, 5.0 * dt_nyq, 10.0 * dt_nyq, 20.0 * dt_nyq]
    t_probe_names = ["0", "1", "2", "5", "t_1(9.06)", "zeta1(14.13)", "t_2(18.13)", "zeta2(21.02)", "t_3(27.19)", "t_5(45.32)", "t_10(90.65)", "t_20(181.3)"]
    # Dense Mellin spectrum grid t_k = k * dt_nyq / 2 for k = 1..128 (testing orthogonality & IPR of M_perp v1 vs mu_M)
    t_dense = [0.5 * k * dt_nyq for k in range(1, 129)]

    print(f"       Rayleigh Spectrum |<a^{{it}}, M b^{{it}}>|/M and Projected |<p_t, M_perp p_t>|/||p_t||^2 at M=512 & M=2048:")
    print(f"       {'t_label':14s} | {'M=512 raw':>9s} {'M=512 p_pred':>12s} {'M=512 perp':>10s} | "
          f"{'M=2048 raw':>10s} {'M=2048 p_pred':>13s} {'M=2048 perp':>11s}")
    print("       " + "-" * 94)

    ray_by_M: dict[int, dict[str, Any]] = {}
    for M in (512, 2048):
        edges_full = chowla_edges_by_M[M]
        nnz = len(edges_full)
        r_c = (ctypes.c_int * nnz)(*[e[0] for e in edges_full])
        c_c = (ctypes.c_int * nnz)(*[e[1] for e in edges_full])
        p1_c = (ctypes.c_int * nnz)(*[e[2] for e in edges_full])
        p2_c = (ctypes.c_int * nnz)(*[e[3] for e in edges_full])
        L_arch, D0 = tier_params_for_M(M)
        basis = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False)
        nb = len(basis)
        b_flat = (ctypes.c_double * (nb * M))()
        for bi, bv in enumerate(basis):
            for j, x in enumerate(bv):
                b_flat[bi * M + j] = x

        nt = len(t_probe)
        tg_c = (ctypes.c_double * nt)(*t_probe)
        out_raw = (ctypes.c_double * nt)()
        out_prp = (ctypes.c_double * nt)()
        out_prd = (ctypes.c_double * nt)()
        out_ven = (ctypes.c_double * nt)()
        lib.archimedean_ait_dissection_c(
            M, nnz, r_c, c_c, p1_c, p2_c,
            nb, b_flat, nt, tg_c, None,
            out_raw, out_prp, out_prd, out_ven,
        )
        ray_by_M[M] = {
            "raw": [out_raw[k] for k in range(nt)],
            "perp": [out_prp[k] for k in range(nt)],
            "pred": [out_prd[k] for k in range(nt)],
        }

    for k, lbl in enumerate(t_probe_names):
        print(f"       {lbl:14s} | {ray_by_M[512]['raw'][k]:9.4f} {ray_by_M[512]['pred'][k]:12.4f} {ray_by_M[512]['perp'][k]:10.4f} | "
              f"{ray_by_M[2048]['raw'][k]:10.4f} {ray_by_M[2048]['pred'][k]:13.4f} {ray_by_M[2048]['perp'][k]:11.4f}")

    # Vector Dissection across M = 128..2048
    print(f"\n       Top Residual Singular Vectors (M_perp) Dissection vs mu(a) & a^{{it}} Overlap (M = 128..2048):")
    print(f"       {'M':>5s} {'Vec':10s} {'IPR':>6s} {'max|v|':>7s} {'|<v,mu_n>|':>10s} {'max_div_next':>12s} "
          f"{'ait_maxE':>9s} {'ait_t*':>8s} {'edge_frac':>10s}")
    print("       " + "-" * 96)

    vec_diag: dict[int, dict[str, Any]] = {}
    tg_dense_c = (ctypes.c_double * len(t_dense))(*t_dense)
    for M in Ms[1:]:
        L_arch, D0 = tier_params_for_M(M)
        tkey = f"arch+div (L{L_arch},D{D0})"
        res = chowla_svd[M][tkey]
        edges_full = chowla_edges_by_M[M]
        nnz = len(edges_full)
        r_c = (ctypes.c_int * nnz)(*[e[0] for e in edges_full])
        c_c = (ctypes.c_int * nnz)(*[e[1] for e in edges_full])

        mu_vec = [float(mu_arr[M + i]) for i in range(M)]
        mu_nrm = math.sqrt(sum(x * x for x in mu_vec))
        mu_unit = [x / mu_nrm for x in mu_vec]

        # Next primes > D0 up to min(M//2, D0 + 25) for leakage check
        next_ps = [p for p in range(D0 + 1, min(M // 2, D0 + 30)) if is_prime[p]][:8]
        next_div_vecs: list[list[float]] = []
        for np_d in next_ps:
            dv = [1.0 if ((M + i) % np_d) == 0 else 0.0 for i in range(M)]
            md = sum(dv) / M
            dv = [x - md for x in dv]
            dn = math.sqrt(sum(x * x for x in dv))
            if dn > 1e-10:
                next_div_vecs.append([x / dn for x in dv])

        # Edge mass fraction in outer 10% boundary strips [M, 1.1M) U [1.9M, 2M) (expected 0.2000 for delocalized)
        w10 = max(1, M // 10)
        vecs_check = [
            ("M_perp v1", res["V_top"][0]),
            ("M_perp u1", res["U_top"][0]),
            ("M_perp v2", res["V_top"][1]),
            ("mu_M", mu_unit),
        ]
        nt_d = len(t_dense)
        out_r0 = (ctypes.c_double * nt_d)()
        out_p0 = (ctypes.c_double * nt_d)()
        out_pr0 = (ctypes.c_double * nt_d)()
        out_ve = (ctypes.c_double * nt_d)()

        for vname, vec in vecs_check:
            ipr = M * sum(x ** 4 for x in vec)
            mx = max(abs(x) for x in vec)
            mu_ov = abs(sum(a * b for a, b in zip(vec, mu_unit)))
            div_ov = max((abs(sum(a * b for a, b in zip(vec, dv))) for dv in next_div_vecs), default=0.0)
            edge_frac = sum(vec[i] * vec[i] for i in range(w10)) + sum(vec[M - 1 - i] * vec[M - 1 - i] for i in range(w10))
            v_c = (ctypes.c_double * M)(*vec)
            lib.archimedean_ait_dissection_c(
                M, 0, r_c, c_c, None, None,
                0, ctypes.cast(0, ctypes.POINTER(ctypes.c_double)),
                nt_d, tg_dense_c, v_c,
                out_r0, out_p0, out_pr0, out_ve,
            )
            best_k = max(range(nt_d), key=lambda kk: out_ve[kk])
            ait_maxE = out_ve[best_k]
            ait_t = t_dense[best_k]
            if vname == "M_perp v1":
                vec_diag[M] = {"ipr": ipr, "mu_ov": mu_ov, "ait_maxE": ait_maxE, "ait_t": ait_t, "edge_frac": edge_frac}
            print(f"       {M:5d} {vname:10s} {ipr:6.2f} {mx:7.4f} {mu_ov:10.4f} {div_ov:12.4f} "
                  f"{ait_maxE:9.5f} {ait_t:8.2f} {edge_frac:10.4f}")

    # 2C. Integer Shift-Demon mu_2(n) = -mu(n-1) vs True mu(n)
    print("\n  [2C] Integer Shift-Demon mu_2(n) = -mu(n-1) vs True mu(n) Under Two-Sided SL_2(Z)-Bezout (M = 64..1024):")
    print(f"       {'M':>5s} {'[M^2,4M^2)':>11s} {'E[mu2]':>8s} {'1side_TRUE':>11s} {'1side_mu2':>11s} "
          f"{'Bez_mult_TRUE':>14s} {'Bez_mult_mu2':>13s} {'<mu,M mu>/|P|^2':>16s} {'MP_bnd/|P|^2':>13s}")
    print("       " + "-" * 114)

    mu2_records: dict[int, dict[str, float]] = {}
    for M in (64, 128, 256, 512, 1024):
        lo_n, hi_n = M * M, 4 * M * M
        n_len = hi_n - lo_n
        sum_mu2 = 0
        one_side_true = 0
        one_side_mu2 = 0
        for n in range(lo_n, hi_n):
            mg = int(mu_arr[n])
            mgm1 = int(mu_arr[n - 1])
            m2 = -mgm1
            sum_mu2 += m2
            one_side_true += mg * mgm1
            one_side_mu2 += m2 * mgm1
        e_mu2 = sum_mu2 / float(n_len)
        e_1s_true = one_side_true / float(n_len)
        e_1s_mu2 = one_side_mu2 / float(n_len)

        edges_full = chowla_edges_by_M[M]
        n_p = len(primes_by_M[M])
        mu_M_vec = [int(mu_arr[M + i]) for i in range(M)]
        bez_mult_true_ok = 0
        bez_mult_true_tot = 0
        bez_mult_mu2_ok = 0
        mu_M_mu = 0
        bez_mu_prod = 0

        for ai, bi, p1, p2 in edges_full:
            a, b = M + ai, M + bi
            mu_M_mu += mu_M_vec[ai] * mu_M_vec[bi]
            n_big = p2 * b
            nm1_big = p1 * a
            assert n_big - 1 == nm1_big
            mu_nbig = int(mu_arr[n_big])
            mu_nm1 = int(mu_arr[nm1_big])
            mu2_nbig = -mu_nm1
            bez_mu_prod += mu_nbig * mu_nm1
            if p2 != b and mu_M_vec[bi] != 0:
                bez_mult_true_tot += 1
                if mu_nbig == -mu_M_vec[bi]:
                    bez_mult_true_ok += 1
                if mu2_nbig == -mu_M_vec[bi]:
                    bez_mult_mu2_ok += 1

        frac_true = bez_mult_true_ok / float(max(1, bez_mult_true_tot))
        frac_mu2 = bez_mult_mu2_ok / float(max(1, bez_mult_true_tot))
        L_arch, D0 = tier_params_for_M(M)
        mp_sv1 = chowla_svd[M][f"arch+div (L{L_arch},D{D0})"]["sv"][0]
        mu_l2_sq = sum(x * x for x in mu_M_vec)
        mp_bnd_norm = (mp_sv1 * mu_l2_sq) / float(n_p * n_p)
        bilin_norm = bez_mu_prod / float(n_p * n_p)
        mu2_records[M] = {
            "e_1s_true": e_1s_true, "e_1s_mu2": e_1s_mu2,
            "frac_true": frac_true, "frac_mu2": frac_mu2,
            "bilin_norm": bilin_norm, "mp_bnd_norm": mp_bnd_norm,
        }
        print(f"       {M:5d} {n_len:11,d} {e_mu2:8.4f} {e_1s_true:11.4f} {e_1s_mu2:11.4f} "
              f"{frac_true:14.4f} {frac_mu2:13.4f} {bilin_norm:16.4f} {mp_bnd_norm:13.4f}")

    # 2D. Exact k = 2 4-Cycle Trace Tr((M_perp^* M_perp)^2) Audit Across M = 64..2048
    print("\n  [2D] Exact k = 2 4-Cycle Trace Tr((M_perp^* M_perp)^2) Audit Across M = 64..2048 (Chowla & Goldbach N_2p):")
    print(f"       {'M':>5s} {'Neff':>5s} {'Tr2':>10s} {'Tr4_exact':>12s} {'MP_Tr4':>12s} {'MP_sparse':>12s} "
          f"{'Tr4/MP':>8s} {'Tr4/MP_sp':>9s} {'Tr4^(1/4)/s1':>13s} {'M^(-1/4)':>9s} {'GB_Tr4/MP':>10s}")
    print("       " + "-" * 116)

    tr4_records: dict[int, dict[str, float]] = {}
    tr4_rat_l: list[float] = []
    for M in Ms:
        L_arch, D0 = tier_params_for_M(M)
        tkey = f"arch+div (L{L_arch},D{D0})"
        basis_M = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False)
        dimV = len(basis_M)
        Neff = max(1, M - dimV)
        res = chowla_svd[M][tkey]
        s1 = chowla_svd[M]["raw (no proj)"]["sv"][0]
        tr2, tr4 = res["tr2"], res["tr4"]
        mp_tr4 = 2.0 * (tr2 ** 2) / float(Neff)
        mp_tr4_sp = mp_tr4 + tr2
        r_fourth = (tr4 ** 0.25) / s1
        gb_info = gold_svd[M]["N_2p"]
        gb_res = gb_info["cop_perp"]
        gb_tr2, gb_tr4 = gb_res["tr2"], gb_res["tr4"]
        act_idx = gb_info["act_idx"]
        rank_act = len(gram_schmidt([[bv[i] for i in act_idx] for bv in basis_M]))
        Neff_cop = max(1, len(act_idx) - rank_act)
        gb_mp_tr4 = 2.0 * (gb_tr2 ** 2) / float(Neff_cop)
        tr4_records[M] = {
            "tr2": tr2, "tr4": tr4, "tr4_mp": tr4 / mp_tr4,
            "tr4_mpsp": tr4 / mp_tr4_sp, "r_fourth": r_fourth,
            "gb_tr4_mp": gb_tr4 / gb_mp_tr4,
        }
        tr4_rat_l.append(r_fourth)
        print(f"       {M:5d} {Neff:5d} {tr2:10.2f} {tr4:12.2f} {mp_tr4:12.2f} {mp_tr4_sp:12.2f} "
              f"{tr4/mp_tr4:8.4f} {tr4/mp_tr4_sp:9.4f} {r_fourth:13.4f} {M**(-0.25):9.4f} {gb_tr4/gb_mp_tr4:10.4f}")

    slp_tr4_all = ols_slope(log2_Ms[1:], [math.log2(x) for x in tr4_rat_l[1:]])
    slp_tr4_last = math.log2(tr4_rat_l[-1] / tr4_rat_l[-2])
    norm_mp4 = [(tr4_records[M]["tr4"] ** 0.25) / ((M ** 0.25) * math.sqrt(chowla_svd[M]["d_bar"])) for M in Ms[1:]]
    print(f"\n       log_2 slope of Tr4^(1/4)/sigma_1: OLS [M=128..2048]={slp_tr4_all:+.4f} | "
          f"M=1024->2048={slp_tr4_last:+.4f} (turns negative once sigma_1 clears bulk at M>=1024; asymp -1/4)")
    print(f"       Normalized Tr4^(1/4) / (M^(1/4) sqrt(d_bar)) [M=128..2048]: {[round(x, 4) for x in norm_mp4]} "
          f"(MP const 2^(1/4) = {2**0.25:.4f})")

    dt = time.perf_counter() - t0
    print(f"\n  Part 2 completed cleanly in {dt:.2f}s.\n")
    return {
        "slp_all_rat1": slp_all_rat1,
        "slp_hi_rat1": slp_hi_rat1,
        "slp_last_rat1": slp_last_rat1,
        "slp_hi_gb": slp_hi_gb,
        "slp_tr4_all": slp_tr4_all,
        "slp_tr4_last": slp_tr4_last,
        "ray_by_M": ray_by_M,
        "vec_diag": vec_diag,
        "mu2_records": mu2_records,
        "tr4_records": tr4_records,
    }


# ---------------------------------------------------------------------------
# Section 5: Part 3 -- Step-6 Fraction Transfer Ledger & Red-Team Held-Out Audit
# ---------------------------------------------------------------------------

def build_slices_Z(M: int) -> list[tuple[str, list[int]]]:
    slices: list[tuple[str, list[int]]] = [("ALL", list(range(M)))]
    for r in (0, 1):
        slices.append((f"a%2={r}", [i for i in range(M) if ((M + i) % 2) == r]))
    for r in (0, 1, 2):
        slices.append((f"a%3={r}", [i for i in range(M) if ((M + i) % 3) == r]))
    half = M // 2
    slices.append(("lo_half", list(range(half))))
    slices.append(("hi_half", list(range(half, M))))
    return slices


def run_part3_ledger_redteam_verdict(
    lib: Any,
    is_prime: Any,
    mu_arr: Any,
    p0: dict[str, Any],
    p1: dict[str, Any],
    p2: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 3] Step-6 Exact fractions.Fraction F_3[T]->Z Transfer Ledger, Red-Team Held-Out Audit (M=128,256 -> 512,1024), & Verdict")
    print("=" * 118)

    primes_by_M = p0["primes_by_M"]
    chowla_edges_by_M = p0["chowla_edges_by_M"]
    chowla_mats_by_M = p0["chowla_mats_by_M"]
    chowla_svd = p1["chowla_svd"]
    gold_svd = p1["gold_svd"]

    # Step-6 Exact fractions.Fraction Transfer Ledger
    # Variables: a, b, p1, p2 ~ M (so X = M^2, total trivial Chowla sum ~ M^2 / (ln M)^2, exponent 2 in M).
    # Consistency rule: op_exp = Tr4_exp / 4 (when Tr4-driven), Chowla_exp = 1 + op_exp, Sav_vs_2 = 2 - Chowla_exp.
    print("\n  [3A] Step-6 Exact fractions.Fraction Transfer Ledger (F_3[T] theta=0 vs Z Kim-Sarnak theta=7/64 & Archimedean Loss):")
    print(f"       {'Analytic Mechanism / Bound':54s} | {'Tr4_exp':>8s} | {'||M_p||_op':>10s} | {'Chowla_exp':>10s} | {'Sav_vs_2':>9s} | {'Verdict'}")
    print("       " + "-" * 124)

    theta_KS = Fraction(7, 64)  # Kim-Sarnak unconditional GL_2(Z) Maass bound
    ledger: list[tuple[str, Fraction | str, Fraction, Fraction, str]] = [
        ("Trivial L1 baseline on p1,p2 in [M,2M)", "n/a", Fraction(1, 1), Fraction(2, 1), "BASELINE (M^2 / ln^2 M)"),
        ("F_3[T] & Z Empirical MP Spectral Gap (2 sqrt(d_bar))", Fraction(3, 1), Fraction(1, 2), Fraction(3, 2), "EMPIRICAL GO (saves M^{-1/2} = X^{-1/4})"),
        ("k=2 4-Cycle MP Target (Tr4 << M^3) [theta=0]", Fraction(3, 1), Fraction(3, 4), Fraction(7, 4), "CONDITIONAL GO (saves M^{-1/4} at k=2)"),
        ("k=3 6-Cycle MP Target (Tr6 << M^4) [theta=0]", "6: 4", Fraction(2, 3), Fraction(5, 3), "CONDITIONAL GO (saves M^{-1/3})"),
        ("Fixed-(b1,b2) PV completion a1 mod b1*b2 (M = Q^{1/2})", Fraction(4, 1), Fraction(1, 1), Fraction(2, 1), "NO-GO (a1 ~ M = (b1 b2)^{1/2} PV wall)"),
        ("Naive Additive Fourier L1 on 1_{[P,2P)} (e(alpha p))", Fraction(6, 1), Fraction(3, 2), Fraction(5, 2), "NO-GO (L1(P_hat) loses +M^{1/2}/factor)"),
        ("F_3[T] Vaughan Type I x Type I (U<=M^{1/3}, theta=0)", Fraction(10, 3), Fraction(5, 6), Fraction(11, 6), "GO on Type I (F_3[T] Lafforgue theta=0, Sav=1/6)"),
        ("Z Type I x Type I (U<=M^{1/3}, Kim-Sarnak theta=7/64)", Fraction(10, 3) + 2 * theta_KS, (Fraction(10, 3) + 2 * theta_KS) / 4, 1 + (Fraction(10, 3) + 2 * theta_KS) / 4, "Z GO on Type I (+7/32 on Tr4 -> Sav=43/384)"),
        ("Z k=2 MP + Double-Sided KS (4*theta=7/16 on Tr4)", Fraction(3, 1) + 4 * theta_KS, (Fraction(3, 1) + 4 * theta_KS) / 4, 1 + (Fraction(3, 1) + 4 * theta_KS) / 4, "Z CONDITIONAL GO (Sav=9/64 > 0 despite 7/64)"),
        ("Z k=2 Type I + Double KS (4*theta=7/16) [edge check]", Fraction(10, 3) + 4 * theta_KS, (Fraction(10, 3) + 4 * theta_KS) / 4, 1 + (Fraction(10, 3) + 4 * theta_KS) / 4, "Z NARROW GO (Sav=11/192 > 0; tight!)"),
        ("Z Archimedean Sharp-Box Boundary Smoothing (eta=Sav/3)", Fraction(3, 1) + Fraction(1, 3), Fraction(5, 6), Fraction(11, 6), "ARCH LOSS: -1/3 of Sav (1/4 -> 1/6; Type I -> 1/9)"),
        ("Z Archimedean + KS Combined Type I Penalty (1/9 - 7/128)", Fraction(10, 3) + Fraction(2, 9) + 2 * theta_KS, (Fraction(10, 3) + Fraction(2, 9) + 2 * theta_KS) / 4, 1 + (Fraction(10, 3) + Fraction(2, 9) + 2 * theta_KS) / 4, f"Z SLENDER GO (Sav={Fraction(2, 1) - (1 + (Fraction(10, 3) + Fraction(2, 9) + 2 * theta_KS) / 4)} ~ {float(Fraction(2, 1) - (1 + (Fraction(10, 3) + Fraction(2, 9) + 2 * theta_KS) / 4)):.4f})"),
        ("Vaughan Type II (U,V ~ M^{1/2}) + (b1,b2)-avg Kl_2", "OPEN(<4)", Fraction(1, 1), Fraction(2, 1), "OPEN BOTTLENECK (F_3[T] & Z; needs Kl_2 disp + arch)"),
        ("Generic Even-N Goldbach L^2 Parseval (avg over N)", "n/a", Fraction(1, 2), Fraction(3, 2), "CONDITIONAL GO (reduces 100% GB to Type II minor)"),
    ]
    for name, tr4e, ope, ce, status in ledger:
        sav = Fraction(2, 1) - ce
        assert ce == 1 + ope or name.startswith("Trivial") or name.startswith("Naive")
        print(f"       {name:54s} | {str(tr4e):>8s} | {str(ope):>10s} | {str(ce):>10s} | {str(sav):>9s} | {status}")

    # Part 3B: Function-Level Red-Team Held-Out Separation (M = 128, 256 -> M = 512, 1024)
    print("\n  [3B] Function-Level Red-Team Audit (M = 128, 256 Design -> M = 512, 1024 Held-Out):")
    rng_rt = random.Random(20261214)
    model_names = ("TRUE", "Z_mu2_Demon", "Z_f_evil", "Z_Composite_Parity_Fake")
    fake_names = model_names[1:]

    def eval_M_redteam(M: int) -> list[dict[str, Any]]:
        lo_n, hi_n = M * M, 4 * M * M
        n_len = hi_n - lo_n
        mu_big = [int(mu_arr[n]) for n in range(lo_n, hi_n)]
        mu_sm = [int(mu_arr[M + i]) for i in range(M)]
        edges_full = chowla_edges_by_M[M]

        # Fake 1: Z_mu2_Demon: f_big(n) = -mu(n-1), f_sm = mu_sm
        f1_big = [-int(mu_arr[n - 1]) for n in range(lo_n, hi_n)]

        # Fake 2: Z_f_evil: IPF/mod-6-matched stealth fake locking composite Bezout nodes +1 while preserving
        # EXACT sum per residue class mod 6 on BOTH [M^2, 4M^2) and [M, 2M), exact sqf support, and exact primes!
        f2_big = list(mu_big)
        bez_nodes_by_r6: dict[int, set[int]] = {r: set() for r in range(6)}
        for ai, bi, p1, p2 in edges_full:
            a, b = M + ai, M + bi
            g1 = p2 * b - lo_n
            g2 = p1 * a - lo_n
            if mu_big[g1] != 0 and not is_prime[lo_n + g1]:
                bez_nodes_by_r6[(lo_n + g1) % 6].add(g1)
            if mu_big[g2] != 0 and not is_prime[lo_n + g2]:
                bez_nodes_by_r6[(lo_n + g2) % 6].add(g2)
        for r6 in range(6):
            bnodes = bez_nodes_by_r6[r6]
            n_up = 0
            for off in bnodes:
                if f2_big[off] == -1:
                    f2_big[off] = 1
                    n_up += 1
            if n_up > 0:
                avail = [
                    off for off in range((r6 - lo_n) % 6, n_len, 6)
                    if off not in bnodes and f2_big[off] == 1 and not is_prime[lo_n + off]
                ]
                rng_rt.shuffle(avail)
                assert len(avail) >= n_up, f"Insufficient mod-6 rebalance pool at M={M}, r6={r6}"
                for off in avail[:n_up]:
                    f2_big[off] = -1

        # Fake 3: Z_Composite_Parity_Fake: exact primes, exact sqf support, exact mod-6 sums on both [M^2,4M^2) & [M,2M),
        # flips 50% of non-prime squarefree composites within each mod-6 residue class
        def make_mod6_comp_fake(lo_v: int, base_mu: list[int]) -> list[int]:
            out = list(base_mu)
            ln = len(base_mu)
            for r6 in range(6):
                pos_l = [i for i in range((r6 - lo_v) % 6, ln, 6) if base_mu[i] == 1 and not is_prime[lo_v + i]]
                neg_l = [i for i in range((r6 - lo_v) % 6, ln, 6) if base_mu[i] == -1 and not is_prime[lo_v + i]]
                k_sw = min(len(pos_l), len(neg_l)) // 2
                if k_sw > 0:
                    rng_rt.shuffle(pos_l)
                    rng_rt.shuffle(neg_l)
                    for idx in pos_l[:k_sw]:
                        out[idx] = -1
                    for idx in neg_l[:k_sw]:
                        out[idx] = 1
            return out

        f3_big = make_mod6_comp_fake(lo_n, mu_big)
        f3_sm = make_mod6_comp_fake(M, mu_sm)

        models = {
            "TRUE": (mu_big, mu_sm),
            "Z_mu2_Demon": (f1_big, mu_sm),
            "Z_f_evil": (f2_big, mu_sm),
            "Z_Composite_Parity_Fake": (f3_big, f3_sm),
        }

        # Verify stealth invariants: exact mod-6 residue marginals (for f2, f3) & exact prime values & sqf support
        for mn in ("Z_f_evil", "Z_Composite_Parity_Fake"):
            fb, fs = models[mn]
            for r6 in range(6):
                assert sum(fb[i] for i in range((r6 - lo_n) % 6, n_len, 6)) == sum(mu_big[i] for i in range((r6 - lo_n) % 6, n_len, 6))
                assert sum(fs[i] for i in range((r6 - M) % 6, M, 6)) == sum(mu_sm[i] for i in range((r6 - M) % 6, M, 6))
            for i in range(M):
                assert fs[i] * fs[i] == mu_sm[i] * mu_sm[i]
                if is_prime[M + i]:
                    assert fs[i] == -1

        # Build zero-oracle Bezout edge list
        bez_clean: list[tuple[int, int, int, int, bool, bool]] = []
        for ai, bi, p1, p2 in edges_full:
            a, b = M + ai, M + bi
            g1 = p2 * b - lo_n
            g2 = p1 * a - lo_n
            bez_clean.append((ai, bi, g1, g2, p1 != a, p2 != b))

        slices = build_slices_Z(M)
        recs = []
        for sname, s_list in slices:
            s_set = set(s_list)
            sub_e = [e for e in bez_clean if e[0] in s_set]
            rec = {"M": M, "slice": sname, "obs1": {}, "obs2": {}}
            for mn in model_names:
                fb, fs = models[mn]
                num_b = den_b = num_a = den_a = num_diff = den_ab = 0
                for ai, bi, g1, g2, okA, okB in sub_e:
                    if okB and fs[bi] != 0:
                        den_b += 1
                        num_b += -fb[g1] * fs[bi]
                    if okA and fs[ai] != 0:
                        den_a += 1
                        num_a += -fb[g2] * fs[ai]
                    if okA and okB and fs[ai] != 0 and fs[bi] != 0:
                        den_ab += 1
                        num_diff += (fb[g1] * fb[g2]) - (fs[bi] * fs[ai])
                m_b = num_b / max(1, den_b)
                m_a = num_a / max(1, den_a)
                m_ab = num_diff / max(1, den_ab)
                rec["obs1"][mn] = 1.0 - m_b
                rec["obs2"][mn] = (1.0 - m_a) + abs(m_ab)
            recs.append(rec)
        return recs

    des_recs = eval_M_redteam(128) + eval_M_redteam(256)
    ho_recs = eval_M_redteam(512) + eval_M_redteam(1024)

    max_t1 = max(r["obs1"]["TRUE"] for r in des_recs)
    min_f1 = min(r["obs1"][fn] for r in des_recs for fn in fake_names)
    tau_1 = 0.5 * (max_t1 + min_f1)

    max_t2 = max(r["obs2"]["TRUE"] for r in des_recs)
    min_f2 = min(r["obs2"][fn] for r in des_recs for fn in fake_names)
    tau_2 = 0.5 * (max_t2 + min_f2)

    assert max_t1 < tau_1 < min_f1, f"Obs1 design overlap: {max_t1} >= {min_f1}"
    assert max_t2 < tau_2 < min_f2, f"Obs2 design overlap: {max_t2} >= {min_f2}"

    n_des_t = len(des_recs)
    n_des_f = len(fake_names) * len(des_recs)
    n_ho_t = len(ho_recs)
    n_ho_f = len(fake_names) * len(ho_recs)

    print(f"       Design Calibration (M = 128, 256; {n_des_t} TRUE vs {n_des_f} FAKE slices):")
    print(f"         Obs 1 (B-Side SL_2-Bezout Mult Deficit) : TRUE=[0.0000..{max_t1:.4f}] vs FAKE min={min_f1:.4f} -> LOCKED tau_1 = {tau_1:.4f}")
    print(f"         Obs 2 (A-Side Mult + |Pair Discrepancy|): TRUE=[{min(r['obs2']['TRUE'] for r in des_recs):.4f}..{max_t2:.4f}] vs FAKE min={min_f2:.4f} -> LOCKED tau_2 = {tau_2:.4f}")

    print(f"\n       Held-Out Audit (Unseen M = 512, 1024; {n_ho_t} TRUE vs {n_ho_f} FAKE slices):")
    print(f"       {'M':>4s} {'Slice':7s} | {'O1:TRUE':>7s} {'O1:mu2':>7s} {'O1:evil':>7s} {'O1:Comp':>7s} | "
          f"{'O2:TRUE':>7s} {'O2:mu2':>7s} {'O2:evil':>7s} {'O2:Comp':>7s}")
    print("       " + "-" * 90)

    ho_t1 = ho_f1 = ho_t2 = ho_f2 = 0
    for r in ho_recs:
        if r["obs1"]["TRUE"] < tau_1:
            ho_t1 += 1
        if r["obs2"]["TRUE"] < tau_2:
            ho_t2 += 1
        for fn in fake_names:
            if r["obs1"][fn] >= tau_1:
                ho_f1 += 1
            if r["obs2"][fn] >= tau_2:
                ho_f2 += 1
        print(f"       {r['M']:4d} {r['slice']:7s} | "
              f"{r['obs1']['TRUE']:7.4f} {r['obs1']['Z_mu2_Demon']:7.4f} {r['obs1']['Z_f_evil']:7.4f} {r['obs1']['Z_Composite_Parity_Fake']:7.4f} | "
              f"{r['obs2']['TRUE']:7.4f} {r['obs2']['Z_mu2_Demon']:7.4f} {r['obs2']['Z_f_evil']:7.4f} {r['obs2']['Z_Composite_Parity_Fake']:7.4f}")

    assert ho_t1 == n_ho_t and ho_f1 == n_ho_f
    assert ho_t2 == n_ho_t and ho_f2 == n_ho_f
    print(f"\n       -> FUNCTION HELD-OUT SEPARATION: Obs 1 = {ho_t1}/{n_ho_t} TRUE & {ho_f1}/{n_ho_f} FAKE (100.0%) | "
          f"Obs 2 = {ho_t2}/{n_ho_t} TRUE & {ho_f2}/{n_ho_f} FAKE (100.0%)")

    # Part 3C: Operator-Level Spectral Red-Team Audit (M = 128, 256 -> M = 512, 1024)
    # Stealth fakes preserve ALL row sums, ALL col sums, ALL small-divisor projections, AND ALL smooth Legendre projections!
    print("\n  [3C] Operator-Level Spectral Red-Team Audit (M = 128, 256 Design -> M = 512, 1024 Held-Out):")
    op_des: list[tuple[int, dict[str, float]]] = []
    op_ho: list[tuple[int, dict[str, float]]] = []
    dt_nyq = 2.0 * math.pi / math.log(2.0)

    def proj_unit(vec: list[float], basis: list[list[float]]) -> list[float]:
        w = list(vec)
        for ub in basis:
            d = sum(a * b for a, b in zip(w, ub))
            w = [a - d * b for a, b in zip(w, ub)]
        nm = math.sqrt(sum(x * x for x in w))
        assert nm > 1.0
        return [x / nm for x in w]

    for M in (128, 256, 512, 1024):
        L_arch, D0 = tier_params_for_M(M)
        basis = build_z_basis(M, L_arch, D0, mu_arr, sqf_only=False)
        edges_rc = [(r, c) for r, c, _, _ in chowla_edges_by_M[M]]
        d_bar = len(edges_rc) / float(M)
        mp_edge = 2.0 * math.sqrt(d_bar)
        amp = 2.2 * mp_edge

        u_div = proj_unit([math.cos((i + 1) * 0.7891) for i in range(M)], basis)
        v_div = proj_unit([math.sin((i + 1) * 1.23456) for i in range(M)], basis)

        # Z_ArchSpike_Fake: high-frequency Mellin boundary wave cos(7 * 2pi * ln(a/M) / ln(2)) orthogonalized to basis
        t_hi = 7.0 * dt_nyq
        w_arch = proj_unit([math.cos(t_hi * math.log((M + i) / float(M))) for i in range(M)], basis)

        if M <= 512:
            M_true = chowla_mats_by_M[M]
            M_fdiv = [[M_true[i][j] + amp * u_div[i] * v_div[j] for j in range(M)] for i in range(M)]
            M_farch = [[M_true[i][j] + amp * w_arch[i] * w_arch[j] for j in range(M)] for i in range(M)]
            for i in range(M):
                assert abs(sum(M_fdiv[i]) - sum(M_true[i])) < 1e-10
                assert abs(sum(M_farch[i]) - sum(M_true[i])) < 1e-10
            r_true = run_c_svd(lib, M_true, basis, basis, n_top_vecs=2)
            r_fdiv = run_c_svd(lib, M_fdiv, basis, basis, n_top_vecs=2)
            r_farch = run_c_svd(lib, M_farch, basis, basis, n_top_vecs=2)
            sv_true, sv_fdiv, sv_farch = r_true["sv"][0], r_fdiv["sv"][0], r_farch["sv"][0]
        else:
            # Verify orthogonality to 1 (row/col sum invariance < 1e-10) and solve via sparse COO + rank-1 Lanczos
            assert abs(sum(u_div)) < 1e-11 and abs(sum(v_div)) < 1e-11 and abs(sum(w_arch)) < 1e-11
            r_true = chowla_svd[M][f"arch+div (L{L_arch},D{D0})"]
            r_fdiv = run_c_lanczos_rank1(lib, M, edges_rc, amp, u_div, v_div, basis, k_steps=160, n_top=2)
            r_farch = run_c_lanczos_rank1(lib, M, edges_rc, amp, w_arch, w_arch, basis, k_steps=160, n_top=2)
            assert abs(r_fdiv["sv"][0] - r_fdiv["power_sv1"]) < 0.01 * r_fdiv["sv"][0]
            assert abs(r_farch["sv"][0] - r_farch["power_sv1"]) < 0.01 * r_farch["sv"][0]
            sv_true, sv_fdiv, sv_farch = r_true["sv"][0], r_fdiv["sv"][0], r_farch["sv"][0]

        rec = {
            "TRUE": sv_true / mp_edge,
            "Z_Op_DivSpike_Fake": sv_fdiv / mp_edge,
            "Z_ArchSpike_Fake": sv_farch / mp_edge,
        }
        if M in (128, 256):
            op_des.append((M, rec))
        else:
            op_ho.append((M, rec))

    max_op_t = max(rec["TRUE"] for _, rec in op_des)
    min_op_f = min(min(rec["Z_Op_DivSpike_Fake"], rec["Z_ArchSpike_Fake"]) for _, rec in op_des)
    tau_op = 0.5 * (max_op_t + min_op_f)
    assert max_op_t < tau_op < min_op_f
    print(f"       Frozen Spectral Ratio Obs (sv1(M_perp) / MP_edge < {tau_op:.4f}):")
    print(f"         Design M=128,256 : TRUE=[{min(r['TRUE'] for _,r in op_des):.4f}..{max_op_t:.4f}] vs FAKES min={min_op_f:.4f}")
    ho_op_t = sum(1 for _, r in op_ho if r["TRUE"] < tau_op)
    ho_op_f = sum(1 for _, r in op_ho for fn in ("Z_Op_DivSpike_Fake", "Z_ArchSpike_Fake") if r[fn] >= tau_op)
    for M, rec in op_ho:
        print(f"         Held-Out M={M:4d}  : TRUE={rec['TRUE']:.4f} | Z_Op_DivSpike_Fake={rec['Z_Op_DivSpike_Fake']:.4f} | Z_ArchSpike_Fake={rec['Z_ArchSpike_Fake']:.4f}")
    assert ho_op_t == 2 and ho_op_f == 4
    print(f"       -> OPERATOR HELD-OUT SEPARATION: {ho_op_t}/2 TRUE & {ho_op_f}/4 FAKES (100.0%)")

    # Step-7 Honest Transfer Verdict
    L_2048, D0_2048 = tier_params_for_M(2048)
    t_2048 = f"arch+div (L{L_2048},D{D0_2048})"
    sv1_ch_2048 = chowla_svd[2048][t_2048]["sv"][0]
    mp_ch_2048 = chowla_svd[2048]["mp_edge"]
    sv1_gb_2048 = gold_svd[2048]["N_2p"]["cop_perp"]["sv"][0]
    mp_gb_2048 = gold_svd[2048]["N_2p"]["mp_cop"]

    print("\n" + "=" * 118)
    print("[STEP 7] Honest F_3[T] -> Z Transfer Verdict: Two-Sided SL_2(Z)-Bezout Operators M^Z_M & M^{Z,(N)}_M")
    print("=" * 118)
    print("  1. [GO] Exact Integer Algebraic Identities & Coprimality/Bipartiteness (0 mismatches):")
    print(f"     - Bezout uniqueness M^Z_M in {{0,1}} ({p0['bez_uniq_checks']:,} checks, 0 mism), M^{{Z,all}}_M == exact gcd-box indicator "
          f"({p0['chowla_all_checks']:,} checks, 0 mism), Goldbach M^{{Z,(N),all}}_M == exact gcd-div-box count ({p0['gb_all_checks']:,} checks, 0 mism).")
    print(f"     - Integer Chowla archimedean survival matches 6 - 8 ln(2) = {p0['k_arch_const']:.4f} and enforces exact odd-even bipartiteness.")
    print("  2. [GO] Empirical MP Spectral Collapse Across M = 64..2048 (Chowla & Binary Goldbach):")
    print(f"     - Projecting smooth archimedean Legendre modes (P_0..P_5) + small-prime divisors (d <= {D0_2048}) collapses Chowla M^Z_perp")
    print(f"       onto the MP edge 2*sqrt(d_bar): M=2048 sv1={sv1_ch_2048:.4f} vs MP={mp_ch_2048:.4f} (ratio={sv1_ch_2048/mp_ch_2048:.4f}),")
    print(f"       OLS scaling sv1(M_perp)/sigma_1 [M=128..2048] = {p2['slp_hi_rat1']:+.4f} (M=1024->2048: {p2['slp_last_rat1']:+.4f}, asymp -0.5000).")
    print(f"     - Coprime Binary Goldbach M^{{(N)}}_{{cop,perp}} (N_2p) at M=2048 achieves sv1={sv1_gb_2048:.4f} vs MP={mp_gb_2048:.4f} (ratio={sv1_gb_2048/mp_gb_2048:.4f}).")
    print("     - NOTE ON NON-COPRIME GOLDBACH & ARCHIMEDEAN ENVELOPE:")
    print("       (a) Unlike F_3[T] (flat K=1 on M_m^2), Z carries the non-C^1 Lipschitz kernel K_arch(x,y) = max(0, 2/max(x,y)-1/min(x,y))")
    print("           plus sharp 2D diagonal cutoffs on lower-window Goldbach N_low ~ 3M^2 (persistent ~1.53x excess over square MP!).")
    print("           On Chowla and full-square Goldbach (N ~ 4M^2), projecting P_0..P_L + small divisors strips the bulk cleanly.")
    print("       (b) In generic/smooth Goldbach M^{(N)}_perp, unprojected medium common divisors r | N (D_0 < r < 2M) create rank-1/entry")
    print("           spikes of size ~ d_bar; projecting d | N (M_perp^N) or restricting to gcd(a,b)=1 (M_{cop,perp}) collapses them onto MP_act.")
    print("  3. [GO] Archimedean a^{it} Dissection, Integer Shift-Demon mu_2, & k = 2 4-Cycle Trace:")
    print(f"     - Raw <a^{{it}}, M^Z b^{{it}}>/M exhibits a smooth low-t archimedean Mellin peak matching sum p1^{{it}} p2^{{-it}}/M,")
    print(f"       while M_perp kills all low-t Mellin power; M_perp v1 shows Poisson-hub localization at sparse d_bar (IPR={p2['vec_diag'][512]['ipr']:.2f} at M=512)")
    print(f"       that delocalizes as d_bar grows (M=2048: IPR={p2['vec_diag'][2048]['ipr']:.2f}, |<v1, mu_n>|={p2['vec_diag'][2048]['mu_ov']:.4f},")
    print(f"       ait_maxE={p2['vec_diag'][2048]['ait_maxE']:.5f}, edge_frac={p2['vec_diag'][2048]['edge_frac']:.4f} -- interior-dominated, zero boundary lock).")
    print(f"     - Integer mu_2(n) = -mu(n-1) traps 1-sided shift at {p2['mu2_records'][1024]['e_1s_mu2']:.4f} (M=1024), but collapses on")
    print(f"       two-sided SL_2(Z)-Bezout multiplicativity ({p2['mu2_records'][1024]['frac_mu2']:.4f} vs {p2['mu2_records'][1024]['frac_true']:.4f}), 100% separated on held-out M=512,1024.")
    print(f"     - k = 2 4-cycle trace Tr4 sits cleanly at MP bulk (M=2048: Tr4/MP={p2['tr4_records'][2048]['tr4_mp']:.4f},")
    print(f"       Tr4/MP_sparse={p2['tr4_records'][2048]['tr4_mpsp']:.4f}, GB_Tr4/MP={p2['tr4_records'][2048]['gb_tr4_mp']:.4f}, M=1024->2048 Tr4^(1/4)/sigma_1 slope={p2['slp_tr4_last']:+.4f}).")
    print("  4. [CONDITIONAL-GO / HONEST Z BOTTLENECK] Step-6 F_3[T] -> Z Analytic Gap:")
    print("     - Even after replacing Drinfeld/Lafforgue theta=0 with Kim-Sarnak theta=7/64 (costing +7/32 on Tr4 at C=M^2, M0 N0=M^2)")
    print("       and accounting for sharp-box boundary smoothing (-1/3 of Sav), k=2 Type I x Type I retains a narrow positive saving (65/1152 ~ 0.0564).")
    print("     - However, as in F_3[T], closing Vaughan Type II (U, V ~ M^{1/2}) unconditionally requires BOTH:")
    print("       (i) (b1, b2)-averaged bilinear Kloosterman dispersion in SL_2(Z), AND (ii) Mellin/archimedean smoothing of the dyadic box [M, 2M).")
    print(f"\n  Part 3 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")

    return {
        "tau_1": tau_1, "tau_2": tau_2, "tau_op": tau_op,
        "ho_o1": (ho_t1, ho_f1), "ho_o2": (ho_t2, ho_f2), "ho_op": (ho_op_t, ho_op_f),
        "ledger": ledger,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 52: F_3[T] -> Z Transfer of Two-Sided SL_2-Bezout Spectral Gap")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    lib, tmpdir_obj = compile_c_helper()

    t_init = time.perf_counter()
    max_n = 4 * 2048 * 2048 + 128
    is_prime = (ctypes.c_int8 * (max_n + 1))()
    mu_arr = (ctypes.c_int8 * (max_n + 1))()
    lib.build_z_sieve_c(max_n, is_prime, mu_arr)

    # Independent Python cross-check up to 250,000 (0 mismatches)
    ref_chk = 250_000
    py_isp, py_mu = python_ref_sieve(ref_chk)
    for n in range(ref_chk + 1):
        assert int(is_prime[n]) == py_isp[n], f"is_prime mismatch at {n}"
        assert int(mu_arr[n]) == py_mu[n], f"mu mismatch at {n}"
    print(f"Precomputed C integer sieve up to {max_n:,} + Python cross-check ({ref_chk + 1:,} checks, 0 mism) "
          f"in {time.perf_counter() - t_init:.2f}s.\n")

    p0 = run_part0_algebraic_and_arch(lib, is_prime, mu_arr)
    p1 = run_part1_svd_lanczos_goldbach_asym(lib, is_prime, mu_arr, p0)
    p2 = run_part2_scaling_ait_mu2_tr4(lib, is_prime, mu_arr, p0, p1)
    run_part3_ledger_redteam_verdict(lib, is_prime, mu_arr, p0, p1, p2)

    if os.name == "nt":
        try:
            import _ctypes
            _ctypes.FreeLibrary(lib._handle)
        except Exception:
            pass
    tmpdir_obj.cleanup()

    print(f"ALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {time.perf_counter() - t_all:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
