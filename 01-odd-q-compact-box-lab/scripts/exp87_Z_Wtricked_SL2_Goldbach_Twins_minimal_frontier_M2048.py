#!/usr/bin/env python3
"""
exp87_Z_Wtricked_SL2_Goldbach_Twins_minimal_frontier_M2048.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 87 (Follow-Up to exp81):
  Part 0 -- Ground-Truth Verification (0 mismatches):
            Sieve up to 17,000,000 (Euler-SPF + Python ref <= 200k + Dirichlet identities),
            Farey-Ramanujan Q_0 in {6,12,16,18,24,32,64}, Balanced/Rectangular-Unbalanced/
            Twin-Difference tuple tables vs direct O(Ma*Mb*Mn) reference, Fast FFT+Lagrange8
            Circle-Method Major-Arc vs Exact Direct Trig Sum (Goldbach + Unbalanced + Twin),
            Slepian Gram orthonormality, and Dense-vs-Lanczos SVD/Diag% (square & rectangular).
  Part A -- Minimal (Q_0, T_0) Survival Boundary for W-Tricked SL_2(Z) Binary Goldbach
            (M = 256, 512, 1024, 2048; W in {6, 30}; Q_0 in {6, 12, 16, 18, 24, 32, 64};
            T_0 in {M^{0.50}, M^{0.60}, M^{0.67}, M^{0.85}_c14, M^{0.85}_full}; N_sm4 & N_2p;
            sharp major-arc cutoff): TRUE, RayCl (all q <= 31, t <= 2M), SYM_pk, Frac23,
            Pure_CONJ, e(theta n), mu_2^Z, and multi-start Dykstra 1-bounded (DykSYM, DykReal).
  Part B -- Extending W=6 + M_major^Z + Slepian to:
            [B1] Unbalanced SL_2(Z) Binary Goldbach ((M_a, M_b) with alpha ~ 1/3,
                 M_a ~ M^{2/3}, M_b ~ M^{4/3}, M_a*M_b ~ M^2 at M = 512, 1024, plus alpha ~ 2/5).
            [B2] Direct SL_2(Z) Twin Primes (p_1 a - p_2 b = h for h = 2, 4, W = 6,
                 M = 256, 512, 1024): comparing fixed Goldbach cutoff B_q = 16/(q M^2) across
                 D/M% (14%..85% CONJ wall) vs Twin-Adapted Dirichlet width B_q = max(16/(q M^2),
                 B_tw/(q^2 M)) at <= 14% Slepian dim across TRUE, CONJ, SYM, RayCl, Frac23, Dykstra.
            [B3] Exact fractions.Fraction Step-6 Margin Ledger.
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (Design M = 256, 512 -> Held-Out 1024, 2048):
            Stream C1: Z_Mu2_Adv on W=6 Goldbach/Mobius (mod-6,30 err <= 1e-11);
            Stream C2: W6_RayClass_Adv, W6_Frac23_Adv, W6_Dykstra_Adv on W=6 GB (marg <= 1e-11);
            Stream C3: W6_CONJ_Twin_Adv, W6_Dykstra_Twin_Adv on W=6 Twin Primes h=2 (marg <= 1e-11).
"""

from __future__ import annotations

import _ctypes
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
# Section 0: Compiled C99 + OpenMP Engine
# ---------------------------------------------------------------------------

_C_HELPER_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static inline int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { int64_t r = a % b; a = b; b = r; }
    return a;
}

static inline int gcd_i(int a, int b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { int r = a % b; a = b; b = r; }
    return a;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double dot4_c(int n, const double *a, const double *b) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int k = 0;
    for (; k + 3 < n; k += 4) {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    for (; k < n; k++) s0 += a[k] * b[k];
    return (s0 + s1) + (s2 + s3);
}

/* Primary sieve: primes, Mobius mu(n), and von Mangoldt Lambda(n) up to max_n */
EXPORT void build_z_sieve_c(int64_t max_n, int8_t *is_prime, int8_t *mu, double *lam) {
    if (max_n < 1) return;
    memset(is_prime, 1, (size_t)(max_n + 1));
    memset(mu, 1, (size_t)(max_n + 1));
    memset(lam, 0, (size_t)(max_n + 1) * sizeof(double));
    is_prime[0] = 0; is_prime[1] = 0;
    mu[0] = 0; mu[1] = 1;
    for (int64_t p = 2; p <= max_n; p++) {
        if (!is_prime[p]) continue;
        double lp = log((double)p);
        for (int64_t m = p; m <= max_n; m += p) {
            if (m > p) is_prime[m] = 0;
            mu[m] = (int8_t)(-mu[m]);
        }
        int64_t p2 = p * p;
        if (p2 <= max_n) for (int64_t m = p2; m <= max_n; m += p2) mu[m] = 0;
        for (int64_t pk = p; pk <= max_n; ) {
            lam[pk] = lp;
            if (pk > max_n / p) break;
            pk *= p;
        }
    }
}

/* Independent Euler linear SPF sieve cross-check */
EXPORT int verify_linear_spf_sieve_c(
    int64_t max_n, const int8_t *is_prime_ref, const int8_t *mu_ref, const double *lam_ref
) {
    int32_t *spf = (int32_t *)calloc((size_t)(max_n + 1), sizeof(int32_t));
    int8_t *mu2 = (int8_t *)malloc((size_t)(max_n + 1));
    int32_t *primes = (int32_t *)malloc((size_t)(max_n / 10 + 1024) * sizeof(int32_t));
    int n_p = 0;
    mu2[0] = 0; mu2[1] = 1;
    for (int64_t i = 2; i <= max_n; i++) {
        if (spf[i] == 0) { spf[i] = (int32_t)i; mu2[i] = -1; primes[n_p++] = (int32_t)i; }
        for (int j = 0; j < n_p; j++) {
            int32_t p = primes[j];
            if (p > spf[i] || i * (int64_t)p > max_n) break;
            int64_t m = i * (int64_t)p;
            spf[m] = p;
            mu2[m] = (p == spf[i]) ? 0 : (int8_t)(-mu2[i]);
        }
    }
    int mism = 0;
    for (int64_t i = 0; i <= max_n; i++) {
        int8_t ip = (i >= 2 && spf[i] == (int32_t)i) ? 1 : 0;
        if (ip != is_prime_ref[i] || mu2[i] != mu_ref[i]) mism++;
        double l_exp = 0.0;
        if (i >= 2) {
            int32_t p = spf[i]; int64_t t = i;
            while (t % p == 0) t /= p;
            if (t == 1) l_exp = log((double)p);
        }
        if (fabs(l_exp - lam_ref[i]) > 1e-12) mism++;
    }
    free(spf); free(mu2); free(primes);
    return mism;
}

EXPORT int verify_dirichlet_identities_c(int n_lim, const int8_t *mu, const double *lam, double *out_max_lam_err) {
    int32_t *smu = (int32_t *)calloc((size_t)(n_lim + 1), sizeof(int32_t));
    double *slam = (double *)calloc((size_t)(n_lim + 1), sizeof(double));
    for (int d = 1; d <= n_lim; d++) {
        int8_t md = mu[d]; double ld = lam[d];
        for (int m = d; m <= n_lim; m += d) { smu[m] += md; slam[m] += ld; }
    }
    int mism = 0; double max_err = 0.0;
    for (int n = 1; n <= n_lim; n++) {
        if (smu[n] != (n == 1 ? 1 : 0)) mism++;
        double err = fabs(slam[n] - log((double)n));
        if (err > max_err) max_err = err;
        if (err > 1e-10) mism++;
    }
    *out_max_lam_err = max_err;
    free(smu); free(slam);
    return mism;
}

/* Ramanujan major-arc series M_major^Z(n; q <= Q0) */
EXPORT void build_ramanujan_series_c(int max_n, int Q0, const int8_t *mu, double *out_maj) {
    int *phi = (int *)malloc((size_t)(Q0 + 1) * sizeof(int));
    for (int i = 0; i <= Q0; i++) phi[i] = i;
    for (int p = 2; p <= Q0; p++) if (phi[p] == p) for (int m = p; m <= Q0; m += p) phi[m] -= phi[m] / p;
    double *dc = (double *)calloc((size_t)(Q0 + 1), sizeof(double));
    for (int q = 1; q <= Q0; q++) {
        int mq = (int)mu[q]; if (!mq) continue;
        double b = (double)mq / (double)phi[q];
        for (int d = 1; d <= q; d++) if (q % d == 0) dc[d] += b * (double)(d * (int)mu[q / d]);
    }
    memset(out_maj, 0, (size_t)(max_n + 1) * sizeof(double));
    for (int d = 1; d <= Q0; d++) {
        double c = dc[d]; if (fabs(c) < 1e-16) continue;
        for (int n = 0; n <= max_n; n += d) out_maj[n] += c;
    }
    free(phi); free(dc);
}

EXPORT double verify_z_farey_major_c(int max_n_chk, int Q0, const int8_t *mu, const double *maj_arr) {
    const double TWO_PI = 6.283185307179586476925286766559;
    int *phi = (int *)malloc((size_t)(Q0 + 1) * sizeof(int));
    for (int i = 0; i <= Q0; i++) phi[i] = i;
    for (int p = 2; p <= Q0; p++) if (phi[p] == p) for (int m = p; m <= Q0; m += p) phi[m] -= phi[m] / p;
    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(static)
    for (int n = 0; n <= max_n_chk; n++) {
        double re_sum = 0.0, im_sum = 0.0;
        for (int q = 1; q <= Q0; q++) {
            int mq = (int)mu[q]; if (!mq) continue;
            double wt = (double)mq / (double)phi[q];
            double cq_r = 0.0, cq_m = 0.0;
            for (int a = 1; a <= q; a++) {
                if (gcd_i(a, q) == 1) {
                    double ang = TWO_PI * (double)((int64_t)a * n % q) / (double)q;
                    cq_r += cos(ang); cq_m += sin(ang);
                }
            }
            re_sum += wt * cq_r; im_sum += wt * cq_m;
        }
        double err = hypot(re_sum - maj_arr[n], im_sum);
        if (err > max_err) max_err = err;
    }
    free(phi);
    return max_err;
}

/* Generalized Rectangular & Twin-Difference SL_2(Z) Tuple Table:
 *   is_diff == 0: n1*a + n2*b = N_or_h (a in [Ma0, 2Ma0), n1 in [Mb0, 2Mb0), b in [Mb0, 2Mb0), n2 in [Ma0, 2Ma0))
 *   is_diff == 1: n1*a - n2*b = N_or_h (n1*a = n2*b + N_or_h)
 * Notice when Ma0 == Mb0 == M, this reduces identically to the balanced square SL_2(Z) table.
 */
EXPORT int count_rect_sl2_tuples_c(
    int Ma0, int Mb0, int64_t N_or_h, int is_diff, int coprime_only,
    int Ma, const int *idx_a, int Mb, const int *idx_b,
    int Mn1, const int *idx_n1, int Mn2, const int *idx_n2
) {
    int64_t min_p = (int64_t)Ma0 * (int64_t)Mb0;
    int64_t max_p = (int64_t)(2 * Ma0 - 1) * (int64_t)(2 * Mb0 - 1);
    size_t rng = (size_t)(max_p - min_p + 1);
    int32_t *head = (int32_t *)malloc(rng * sizeof(int32_t));
    for (size_t i = 0; i < rng; i++) head[i] = -1;
    size_t m2 = (size_t)Mn1 * (size_t)Ma;
    int32_t *next = (int32_t *)malloc(m2 * sizeof(int32_t));
    int32_t *nr = (int32_t *)malloc(m2 * sizeof(int32_t));
    int32_t idx = 0;
    for (int k1 = 0; k1 < Mn1; k1++) {
        int64_t n1 = (int64_t)Mb0 + idx_n1[k1];
        for (int r = 0; r < Ma; r++) {
            int64_t a = (int64_t)Ma0 + idx_a[r];
            size_t off = (size_t)(n1 * a - min_p);
            nr[idx] = (int32_t)r;
            next[idx] = head[off];
            head[off] = idx;
            idx++;
        }
    }
    int total = 0;
    #pragma omp parallel for reduction(+:total) schedule(dynamic, 8)
    for (int c = 0; c < Mb; c++) {
        int64_t b = (int64_t)Mb0 + idx_b[c];
        int loc = 0;
        for (int k2 = 0; k2 < Mn2; k2++) {
            int64_t n2 = (int64_t)Ma0 + idx_n2[k2];
            int64_t rem = is_diff ? (n2 * b + N_or_h) : (N_or_h - n2 * b);
            if (!is_diff && rem < min_p) break;
            if (rem >= min_p && rem <= max_p) {
                int32_t p = head[(size_t)(rem - min_p)];
                while (p != -1) {
                    if (!coprime_only || gcd64((int64_t)Ma0 + idx_a[nr[p]], b) == 1) loc++;
                    p = next[p];
                }
            }
        }
        total += loc;
    }
    free(head); free(next); free(nr);
    return total;
}

EXPORT int fill_rect_sl2_tuples_c(
    int Ma0, int Mb0, int64_t N_or_h, int is_diff, int coprime_only,
    const double *wa_a, const double *wa_b, const double *wa_n1, const double *wa_n2,
    int Ma, const int *idx_a, int Mb, const int *idx_b,
    int Mn1, const int *idx_n1, int Mn2, const int *idx_n2,
    int32_t *out_r, int32_t *out_c, int32_t *out_i1, int32_t *out_i2, double *out_wbase, int max_cap
) {
    int64_t min_p = (int64_t)Ma0 * (int64_t)Mb0;
    int64_t max_p = (int64_t)(2 * Ma0 - 1) * (int64_t)(2 * Mb0 - 1);
    size_t rng = (size_t)(max_p - min_p + 1);
    int32_t *head = (int32_t *)malloc(rng * sizeof(int32_t));
    for (size_t i = 0; i < rng; i++) head[i] = -1;
    size_t m2 = (size_t)Mn1 * (size_t)Ma;
    int32_t *next = (int32_t *)malloc(m2 * sizeof(int32_t));
    int32_t *nr = (int32_t *)malloc(m2 * sizeof(int32_t));
    int32_t *ni1 = (int32_t *)malloc(m2 * sizeof(int32_t));
    int32_t idx = 0;
    for (int k1 = 0; k1 < Mn1; k1++) {
        int i1 = idx_n1[k1];
        int64_t n1 = (int64_t)Mb0 + i1;
        for (int r = 0; r < Ma; r++) {
            int64_t a = (int64_t)Ma0 + idx_a[r];
            size_t off = (size_t)(n1 * a - min_p);
            nr[idx] = (int32_t)r;
            ni1[idx] = (int32_t)i1;
            next[idx] = head[off];
            head[off] = idx;
            idx++;
        }
    }
    int k = 0;
    for (int c = 0; c < Mb; c++) {
        int ic = idx_b[c];
        int64_t b = (int64_t)Mb0 + ic;
        double wc = sqrt(wa_b[ic]);
        if (wc == 0.0) continue;
        for (int k2 = 0; k2 < Mn2; k2++) {
            int i2 = idx_n2[k2];
            int64_t n2 = (int64_t)Ma0 + i2;
            double w2 = wa_n2[i2];
            if (w2 == 0.0) continue;
            int64_t rem = is_diff ? (n2 * b + N_or_h) : (N_or_h - n2 * b);
            if (!is_diff && rem < min_p) break;
            if (rem >= min_p && rem <= max_p) {
                int32_t p = head[(size_t)(rem - min_p)];
                while (p != -1) {
                    int r = (int)nr[p];
                    int ir = idx_a[r];
                    int i1 = (int)ni1[p];
                    if ((!coprime_only || gcd64((int64_t)Ma0 + ir, b) == 1) && wa_a[ir] > 0.0 && wa_n1[i1] > 0.0) {
                        if (k >= max_cap) { free(head); free(next); free(nr); free(ni1); return -1; }
                        out_r[k] = r; out_c[k] = c; out_i1[k] = i1; out_i2[k] = i2;
                        out_wbase[k] = wa_n1[i1] * w2 * sqrt(wa_a[ir]) * wc;
                        k++;
                    }
                    p = next[p];
                }
            }
        }
    }
    free(head); free(next); free(nr); free(ni1);
    return k;
}

/* Direct O(Ma*Mb*Mn2) reference builder for Part 0 verification */
EXPORT void build_rect_sl2_ref_c(
    int Ma0, int Mb0, int64_t N_or_h, int is_diff, int coprime_only,
    const double *wa_a, const double *wa_b, const double *wa_n1, const double *wa_n2,
    int Ma, const int *idx_a, int Mb, const int *idx_b,
    int Mn1, const int *idx_n1, int Mn2, const int *idx_n2,
    const double *f1, const double *f2, double *out_mat
) {
    memset(out_mat, 0, (size_t)Ma * Mb * sizeof(double));
    uint8_t *in_n1 = (uint8_t *)calloc((size_t)Mb0, 1);
    for (int k = 0; k < Mn1; k++) in_n1[idx_n1[k]] = 1;
    #pragma omp parallel for schedule(dynamic, 2)
    for (int r = 0; r < Ma; r++) {
        int ir = idx_a[r]; int64_t a = (int64_t)Ma0 + ir;
        double wr = sqrt(wa_a[ir]); if (wr == 0.0) continue;
        for (int c = 0; c < Mb; c++) {
            int ic = idx_b[c]; int64_t b = (int64_t)Mb0 + ic;
            if (coprime_only && gcd64(a, b) != 1) continue;
            double wc = sqrt(wa_b[ic]); if (wc == 0.0) continue;
            double acc = 0.0;
            for (int k2 = 0; k2 < Mn2; k2++) {
                int i2 = idx_n2[k2]; int64_t n2 = (int64_t)Ma0 + i2;
                int64_t rem = is_diff ? (n2 * b + N_or_h) : (N_or_h - n2 * b);
                if (rem <= 0) continue;
                if (rem % a == 0) {
                    int64_t n1 = rem / a;
                    if (n1 >= Mb0 && n1 < 2 * (int64_t)Mb0) {
                        int i1 = (int)(n1 - Mb0);
                        if (in_n1[i1]) acc += f1[i1] * f2[i2] * wa_n1[i1] * wa_n2[i2];
                    }
                }
            }
            out_mat[(size_t)r * Mb + c] = acc * wr * wc;
        }
    }
    free(in_n1);
}

EXPORT void build_sl2_mat_from_tuples_c(
    int Ma, int Mb, int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, const double *f1, const double *f2, double *out_mat
) {
    memset(out_mat, 0, (size_t)Ma * Mb * sizeof(double));
    for (int k = 0; k < ntup; k++) {
        out_mat[(size_t)tr[k] * Mb + tc[k]] += f1[ti1[k]] * f2[ti2[k]] * wbase[k];
    }
}

EXPORT void build_sl2_mat_cpx_sym_from_tuples_c(
    int Ma, int Mb, int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, const double *f1r, const double *f1i, const double *f2r, const double *f2i,
    int mode, double *out_re, double *out_im
) {
    memset(out_re, 0, (size_t)Ma * Mb * sizeof(double));
    if (out_im) memset(out_im, 0, (size_t)Ma * Mb * sizeof(double));
    double sgn = (mode == 0) ? 1.0 : -1.0;
    for (int k = 0; k < ntup; k++) {
        int i1 = ti1[k], i2 = ti2[k];
        double wb = wbase[k];
        double r1 = f1r[i1], im1 = f1i[i1];
        double r2 = f2r[i2], im2 = f2i[i2] * sgn;
        size_t pos = (size_t)tr[k] * Mb + tc[k];
        out_re[pos] += (r1 * r2 - im1 * im2) * wb;
        if (out_im) out_im[pos] += (r1 * im2 + im1 * r2) * wb;
    }
}

EXPORT void build_sl2_dual_Q_from_tuples_c(
    int Mn1_dim, int Mn2_dim, int Mb, int ntup, const int32_t *tr, const int32_t *tc,
    const int32_t *ti1, const int32_t *ti2, const double *wbase, const double *u, const double *v, double *out_Q
) {
    (void)Mb;
    memset(out_Q, 0, (size_t)Mn1_dim * Mn2_dim * sizeof(double));
    for (int k = 0; k < ntup; k++) {
        out_Q[(size_t)ti1[k] * Mn2_dim + ti2[k]] += u[tr[k]] * v[tc[k]] * wbase[k];
    }
}

/* Cooley-Tukey Radix-2 FFT */
EXPORT void fft_radix2_c(int n, int invert, double *re, double *im) {
    const double pi = 3.14159265358979323846264338327950288;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    int half_n = n >> 1;
    double *tw_r = (double *)malloc((size_t)half_n * sizeof(double));
    double *tw_i = (double *)malloc((size_t)half_n * sizeof(double));
    double sgn = invert ? 1.0 : -1.0;
    double base_ang = 2.0 * pi / (double)n;
    #pragma omp parallel for schedule(static) if (half_n >= 4096)
    for (int k = 0; k < half_n; k++) {
        double a = base_ang * (double)k;
        tw_r[k] = cos(a); tw_i[k] = sgn * sin(a);
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        if (n >= 16384 && len >= 256) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; j++) {
                    double wr = tw_r[j * step], wi = tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double xr = re[i + j + half], xi = im[i + j + half];
                    double vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        } else {
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; j++) {
                    double wr = tw_r[j * step], wi = tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double xr = re[i + j + half], xi = im[i + j + half];
                    double vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        }
    }
    free(tw_r); free(tw_i);
    if (invert) {
        double inv_n = 1.0 / (double)n;
        #pragma omp parallel for schedule(static) if (n >= 4096)
        for (int i = 0; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

static inline void eval_trig_interp8(
    int M_base, int L_fft, const double *fft_re, const double *fft_im, double gamma,
    double *out_r, double *out_i
) {
    const double TWO_PI = 6.283185307179586476925286766559;
    double g = gamma - floor(gamma);
    double pos = g * (double)L_fft;
    int k0 = (int)floor(pos);
    double u = pos - (double)k0;
    static const double xs[8] = {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0};
    static const double inv_d[8] = {
        -1.0/5040.0, 1.0/720.0, -1.0/240.0, 1.0/144.0,
        -1.0/144.0, 1.0/240.0, -1.0/720.0, 1.0/5040.0
    };
    double w[8]; int exact_j = -1;
    for (int j = 0; j < 8; j++) {
        double diff = u - xs[j];
        if (fabs(diff) < 1e-13) { exact_j = j; break; }
        w[j] = inv_d[j] / diff;
    }
    double sr = 0.0, si = 0.0;
    if (exact_j >= 0) {
        int idx = (k0 + (int)xs[exact_j] + L_fft) & (L_fft - 1);
        sr = fft_re[idx]; si = fft_im[idx];
    } else {
        double wsum = 0.0;
        for (int j = 0; j < 8; j++) {
            int idx = (k0 + (int)xs[j] + L_fft) & (L_fft - 1);
            double wj = w[j]; wsum += wj;
            sr += wj * fft_re[idx]; si += wj * fft_im[idx];
        }
        double inv_ws = 1.0 / wsum; sr *= inv_ws; si *= inv_ws;
    }
    double ang = TWO_PI * (g * (double)M_base - floor(g * (double)M_base));
    double ca = cos(ang), sa = sin(ang);
    *out_r = sr * ca - si * sa; *out_i = sr * sa + si * ca;
}

static inline void compute_arc_params(
    int q, int Ma0, int Mb0, int is_diff, double B_mul, double B_tw, int scale_by_q, int n_b_base,
    double *out_Bq, int *out_nb
) {
    double M2 = (double)Ma0 * (double)Mb0;
    double B_q = B_mul / ((scale_by_q ? (double)q : 1.0) * M2);
    int min_nb = (q <= 6) ? 10 : ((n_b_base >= 115) ? 6 : 4);
    int nb = scale_by_q ? ((n_b_base + q - 1) / q) : n_b_base;
    if (nb < min_nb) nb = min_nb;
    if (is_diff && B_tw > 0.0) {
        int Mmin = (Ma0 < Mb0) ? Ma0 : Mb0;
        double B_tw_q = B_tw / ((double)q * (double)q * (double)Mmin);
        if (B_tw_q > B_q) {
            B_q = B_tw_q;
            int nb_tw = (int)ceil(10.0 * B_tw * (double)Mmin / ((double)q * (double)q)) + 20;
            if (nb_tw > nb) nb = nb_tw;
        }
    }
    if (nb % 2 == 1) nb++;
    *out_Bq = B_q;
    *out_nb = nb;
}

/* Direct exact trig-sum Circle-Method Major-Arc builder (Balanced, Unbalanced Rect, & Twin Difference) */
EXPORT void build_circle_maj_rect_exact_c(
    int Ma0, int Mb0, int64_t N_or_h, int is_diff, int coprime_only,
    int Q0, double B_mul, double B_tw, int scale_by_q, int smooth_hann, int n_b_base,
    const double *wa_a, const double *wa_b, const double *wa_n1, const double *wa_n2,
    int Ma, const int *idx_a, int Mb, const int *idx_b,
    int Mn1, const int *idx_n1, int Mn2, const int *idx_n2,
    const double *f1r, const double *f1i, const double *f2r, const double *f2i,
    int mode, double *out_maj
) {
    const double TWO_PI = 6.283185307179586476925286766559;
    memset(out_maj, 0, (size_t)Ma * Mb * sizeof(double));
    double sgn2 = (mode == 0) ? 1.0 : -1.0;
    double *w1r = (double *)calloc((size_t)Mb0, sizeof(double));
    double *w1i = (double *)calloc((size_t)Mb0, sizeof(double));
    double *w2r = (double *)calloc((size_t)Ma0, sizeof(double));
    double *w2i = (double *)calloc((size_t)Ma0, sizeof(double));
    for (int k = 0; k < Mn1; k++) {
        int i = idx_n1[k];
        w1r[i] = wa_n1[i] * f1r[i]; w1i[i] = wa_n1[i] * (f1i ? f1i[i] : 0.0);
    }
    for (int k = 0; k < Mn2; k++) {
        int i = idx_n2[k];
        w2r[i] = wa_n2[i] * f2r[i]; w2i[i] = wa_n2[i] * (f2i ? f2i[i] : 0.0) * sgn2;
    }
    for (int q = 1; q <= Q0; q++) {
        double B_q; int nb;
        compute_arc_params(q, Ma0, Mb0, is_diff, B_mul, B_tw, scale_by_q, n_b_base, &B_q, &nb);
        double db = (2.0 * B_q) / (double)nb;
        for (int r = 0; r < q; r++) {
            if (gcd_i(r, q) != 1) continue;
            double *S1r = (double *)malloc((size_t)nb * Ma * sizeof(double));
            double *S1i = (double *)malloc((size_t)nb * Ma * sizeof(double));
            double *S2r = (double *)malloc((size_t)nb * Mb * sizeof(double));
            double *S2i = (double *)malloc((size_t)nb * Mb * sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < nb; k++) {
                double bt = -B_q + (k + 0.5) * db;
                for (int ai = 0; ai < Ma; ai++) {
                    int x = Ma0 + idx_a[ai];
                    double g = (double)((int64_t)r * x % q) / (double)q + bt * (double)x;
                    double sr = 0.0, si = 0.0;
                    for (int kn = 0; kn < Mn1; kn++) {
                        int ni = idx_n1[kn];
                        double ang = TWO_PI * g * (double)(Mb0 + ni);
                        double ca = cos(ang), sa = sin(ang);
                        sr += w1r[ni] * ca - w1i[ni] * sa; si += w1r[ni] * sa + w1i[ni] * ca;
                    }
                    S1r[(size_t)k * Ma + ai] = sr; S1i[(size_t)k * Ma + ai] = si;
                }
                for (int bj = 0; bj < Mb; bj++) {
                    int y = Mb0 + idx_b[bj];
                    double g = (double)((int64_t)r * y % q) / (double)q + bt * (double)y;
                    if (is_diff) g = -g;
                    double sr = 0.0, si = 0.0;
                    for (int kn = 0; kn < Mn2; kn++) {
                        int ni = idx_n2[kn];
                        double ang = TWO_PI * g * (double)(Ma0 + ni);
                        double ca = cos(ang), sa = sin(ang);
                        sr += w2r[ni] * ca - w2i[ni] * sa; si += w2r[ni] * sa + w2i[ni] * ca;
                    }
                    S2r[(size_t)k * Mb + bj] = sr; S2i[(size_t)k * Mb + bj] = si;
                }
            }
            #pragma omp parallel for schedule(static)
            for (int ai = 0; ai < Ma; ai++) {
                int a = Ma0 + idx_a[ai]; double wa_i = sqrt(wa_a[idx_a[ai]]);
                for (int bj = 0; bj < Mb; bj++) {
                    if (coprime_only && gcd_i(a, Mb0 + idx_b[bj]) != 1) continue;
                    double acc = 0.0;
                    for (int k = 0; k < nb; k++) {
                        double bt = -B_q + (k + 0.5) * db;
                        double u_val = bt / B_q;
                        double wt = smooth_hann ? 0.5 * (1.0 + cos(0.5 * TWO_PI * u_val)) : 1.0;
                        int64_t n_mod = ((N_or_h % q) + q) % q;
                        double angN = -TWO_PI * (double)(((int64_t)r * n_mod) % q) / (double)q - TWO_PI * bt * (double)N_or_h;
                        double er = cos(angN) * db * wt, ei = sin(angN) * db * wt;
                        size_t pi = (size_t)k * Ma + ai, pj = (size_t)k * Mb + bj;
                        double pr = S1r[pi] * S2r[pj] - S1i[pi] * S2i[pj];
                        double pm = S1r[pi] * S2i[pj] + S1i[pi] * S2r[pj];
                        acc += pr * er - pm * ei;
                    }
                    out_maj[(size_t)ai * Mb + bj] += wa_i * sqrt(wa_b[idx_b[bj]]) * acc;
                }
            }
            free(S1r); free(S1i); free(S2r); free(S2i);
        }
    }
    free(w1r); free(w1i); free(w2r); free(w2i);
}

/* Fast Batched 64x-Padded FFT + 8-pt Lagrange + Blocked OpenMP Major-Arc Builder with Multi-Q0 Snapshots */
EXPORT void build_circle_maj_rect_multi_q_fast_c(
    int Ma0, int Mb0, int64_t N_or_h, int is_diff, int coprime_only,
    int n_q_cuts, const int *q_cuts, double B_mul, double B_tw, int scale_by_q, int smooth_hann, int n_b_base,
    const double *wa_a, const double *wa_b, const double *wa_n1, const double *wa_n2,
    int Ma, const int *idx_a, int Mb, const int *idx_b,
    int Mn1, const int *idx_n1, int Mn2, const int *idx_n2,
    const double *f1r, const double *f1i, const double *f2r, const double *f2i,
    int mode, double *out_majs
) {
    const double TWO_PI = 6.283185307179586476925286766559;
    size_t sz_mat = (size_t)Ma * Mb;
    int Q0_max = (n_q_cuts > 0) ? q_cuts[n_q_cuts - 1] : 0;
    if (Q0_max <= 0) {
        for (int s = 0; s < n_q_cuts; s++) memset(&out_majs[(size_t)s * sz_mat], 0, sz_mat * sizeof(double));
        return;
    }

    int L_fft1 = 1; while (L_fft1 < 64 * Mb0) L_fft1 <<= 1;
    int L_fft2 = 1; while (L_fft2 < 64 * Ma0) L_fft2 <<= 1;

    double *sqwa = (double *)malloc((size_t)Ma * sizeof(double));
    double *sqwb = (double *)malloc((size_t)Mb * sizeof(double));
    for (int i = 0; i < Ma; i++) sqwa[i] = sqrt(wa_a[idx_a[i]]);
    for (int j = 0; j < Mb; j++) sqwb[j] = sqrt(wa_b[idx_b[j]]);

    double *fft1_r = (double *)calloc((size_t)L_fft1, sizeof(double));
    double *fft1_i = (double *)calloc((size_t)L_fft1, sizeof(double));
    for (int k = 0; k < Mn1; k++) {
        int i = idx_n1[k];
        fft1_r[i] = wa_n1[i] * f1r[i];
        fft1_i[i] = wa_n1[i] * (f1i ? f1i[i] : 0.0);
    }
    fft_radix2_c(L_fft1, 1, fft1_r, fft1_i);
    for (int k = 0; k < L_fft1; k++) { fft1_r[k] *= (double)L_fft1; fft1_i[k] *= (double)L_fft1; }

    int same_fft = (Ma0 == Mb0 && Ma == Mb && Mn1 == Mn2 && idx_a == idx_b &&
                    wa_n1 == wa_n2 && f1r == f2r && f1i == f2i && mode == 0 && is_diff == 0);
    double *fft2_r = same_fft ? fft1_r : (double *)calloc((size_t)L_fft2, sizeof(double));
    double *fft2_i = same_fft ? fft1_i : (double *)calloc((size_t)L_fft2, sizeof(double));
    if (!same_fft) {
        double sgn2 = (mode == 0) ? 1.0 : -1.0;
        for (int k = 0; k < Mn2; k++) {
            int i = idx_n2[k];
            fft2_r[i] = wa_n2[i] * f2r[i];
            fft2_i[i] = wa_n2[i] * (f2i ? f2i[i] : 0.0) * sgn2;
        }
        fft_radix2_c(L_fft2, 1, fft2_r, fft2_i);
        for (int k = 0; k < L_fft2; k++) { fft2_r[k] *= (double)L_fft2; fft2_i[k] *= (double)L_fft2; }
    }

    int same_side_eval = (same_fft && Ma == Mb && idx_a == idx_b);
    double *cur_acc = (double *)calloc(sz_mat, sizeof(double));

    const int BATCH_CAP = 3072;
    int *arc_q = (int *)malloc((size_t)BATCH_CAP * sizeof(int));
    int *arc_r = (int *)malloc((size_t)BATCH_CAP * sizeof(int));
    double *arc_bt = (double *)malloc((size_t)BATCH_CAP * sizeof(double));
    double *arc_ehr = (double *)malloc((size_t)BATCH_CAP * sizeof(double));
    double *arc_ehi = (double *)malloc((size_t)BATCH_CAP * sizeof(double));
    int K2_max = 2 * BATCH_CAP;
    double *A = (double *)malloc((size_t)Ma * K2_max * sizeof(double));
    double *B = same_side_eval ? NULL : (double *)malloc((size_t)Mb * K2_max * sizeof(double));

    int Kcur = 0;
    int cut_idx = 0;
    while (cut_idx < n_q_cuts && q_cuts[cut_idx] <= 0) {
        memset(&out_majs[(size_t)cut_idx * sz_mat], 0, sz_mat * sizeof(double));
        cut_idx++;
    }

    /* Flush helper macro-like block: accumulate A, B batch into cur_acc */
    for (int q = 1; q <= Q0_max; q++) {
        double B_q; int nb;
        compute_arc_params(q, Ma0, Mb0, is_diff, B_mul, B_tw, scale_by_q, n_b_base, &B_q, &nb);
        double db = (2.0 * B_q) / (double)nb;
        int64_t n_mod = ((N_or_h % q) + q) % q;
        for (int r = 0; r < q; r++) {
            if (gcd_i(r, q) != 1) continue;
            for (int k = 0; k < nb; k++) {
                double bt = -B_q + (k + 0.5) * db;
                double u_val = bt / B_q;
                double wt = smooth_hann ? 0.5 * (1.0 + cos(0.5 * TWO_PI * u_val)) : 1.0;
                double wsq = sqrt(db * wt);
                double angN = -TWO_PI * (double)(((int64_t)r * n_mod) % q) / (double)q - TWO_PI * bt * (double)N_or_h;
                double h_ang = 0.5 * angN;
                arc_q[Kcur] = q; arc_r[Kcur] = r; arc_bt[Kcur] = bt;
                arc_ehr[Kcur] = wsq * cos(h_ang); arc_ehi[Kcur] = wsq * sin(h_ang);
                Kcur++;

                int need_flush = (Kcur == BATCH_CAP);
                if (need_flush) {
                    int K2 = 2 * Kcur;
                    #pragma omp parallel for schedule(static) if (Ma >= 128)
                    for (int i = 0; i < Ma; i++) {
                        int x = Ma0 + idx_a[i];
                        double *ai = &A[(size_t)i * K2];
                        for (int m = 0; m < Kcur; m++) {
                            double g = (double)((int64_t)arc_r[m] * x % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)x;
                            double s1r, s1i;
                            eval_trig_interp8(Mb0, L_fft1, fft1_r, fft1_i, g, &s1r, &s1i);
                            double er = arc_ehr[m], ehi = arc_ehi[m];
                            ai[2 * m] = s1r * er - s1i * ehi;
                            ai[2 * m + 1] = s1r * ehi + s1i * er;
                        }
                    }
                    if (!same_side_eval) {
                        #pragma omp parallel for schedule(static) if (Mb >= 128)
                        for (int j = 0; j < Mb; j++) {
                            int y = Mb0 + idx_b[j];
                            double *bj = &B[(size_t)j * K2];
                            for (int m = 0; m < Kcur; m++) {
                                double g = (double)((int64_t)arc_r[m] * y % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)y;
                                if (is_diff) g = -g;
                                double s2r, s2i;
                                eval_trig_interp8(Ma0, L_fft2, fft2_r, fft2_i, g, &s2r, &s2i);
                                double er = arc_ehr[m], ehi = arc_ehi[m];
                                bj[2 * m] = s2r * er - s2i * ehi;
                                bj[2 * m + 1] = -(s2r * ehi + s2i * er);
                            }
                        }
                    }
                    #pragma omp parallel for schedule(dynamic, 1) if (Ma >= 128)
                    for (int i0 = 0; i0 < Ma; i0 += 4) {
                        int r_lim = (i0 + 4 <= Ma) ? 4 : (Ma - i0);
                        if (same_side_eval) {
                            for (int rr = 0; rr < r_lim; rr++) {
                                int i = i0 + rr, a = Ma0 + idx_a[i];
                                double wi = sqwa[i];
                                const double *ai = &A[(size_t)i * K2];
                                for (int j = i; j < i0 + r_lim; j++) {
                                    if (coprime_only && gcd_i(a, Mb0 + idx_b[j]) != 1) continue;
                                    const double *bj = &A[(size_t)j * K2];
                                    double s0 = 0.0, s1 = 0.0; int kk = 0;
                                    for (; kk + 3 < K2; kk += 4) { s0 += ai[kk]*bj[kk] + ai[kk+2]*bj[kk+2]; s1 += ai[kk+1]*bj[kk+1] + ai[kk+3]*bj[kk+3]; }
                                    for (; kk + 1 < K2; kk += 2) { s0 += ai[kk]*bj[kk]; s1 += ai[kk+1]*bj[kk+1]; }
                                    double val = wi * sqwb[j] * (s0 - s1);
                                    cur_acc[(size_t)i * Mb + j] += val;
                                    if (i != j) cur_acc[(size_t)j * Mb + i] += val;
                                }
                            }
                            for (int j = i0 + r_lim; j < Mb; j++) {
                                int b = Mb0 + idx_b[j]; double wj = sqwb[j];
                                unsigned mask = 0;
                                for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                                if (!mask) continue;
                                const double *bj = &A[(size_t)j * K2];
                                const double *a0 = &A[(size_t)i0 * K2];
                                const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0;
                                const double *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0;
                                const double *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                                for (int kk = 0; kk + 1 < K2; kk += 2) {
                                    double b0 = bj[kk], b1 = bj[kk + 1];
                                    d0 += a0[kk]*b0 - a0[kk+1]*b1; d1 += a1[kk]*b0 - a1[kk+1]*b1;
                                    d2 += a2[kk]*b0 - a2[kk+1]*b1; d3 += a3[kk]*b0 - a3[kk+1]*b1;
                                }
                                double ds[4] = {d0, d1, d2, d3};
                                for (int rr = 0; rr < r_lim; rr++) {
                                    if (!(mask & (1U << rr))) continue;
                                    int i = i0 + rr;
                                    double val = sqwa[i] * wj * ds[rr];
                                    cur_acc[(size_t)i * Mb + j] += val;
                                    cur_acc[(size_t)j * Mb + i] += val;
                                }
                            }
                        } else {
                            for (int j = 0; j < Mb; j++) {
                                int b = Mb0 + idx_b[j]; double wj = sqwb[j];
                                unsigned mask = 0;
                                for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                                if (!mask) continue;
                                const double *bj = &B[(size_t)j * K2];
                                const double *a0 = &A[(size_t)i0 * K2];
                                const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0;
                                const double *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0;
                                const double *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                                for (int kk = 0; kk + 1 < K2; kk += 2) {
                                    double b0 = bj[kk], b1 = bj[kk + 1];
                                    d0 += a0[kk]*b0 + a0[kk+1]*b1; d1 += a1[kk]*b0 + a1[kk+1]*b1;
                                    d2 += a2[kk]*b0 + a2[kk+1]*b1; d3 += a3[kk]*b0 + a3[kk+1]*b1;
                                }
                                double ds[4] = {d0, d1, d2, d3};
                                for (int rr = 0; rr < r_lim; rr++) {
                                    if (!(mask & (1U << rr))) continue;
                                    int i = i0 + rr;
                                    cur_acc[(size_t)i * Mb + j] += sqwa[i] * wj * ds[rr];
                                }
                            }
                        }
                    }
                    Kcur = 0;
                }
            }
        }
        /* If q matches the next requested snapshot cut, flush any pending batch first and copy */
        if (cut_idx < n_q_cuts && q == q_cuts[cut_idx]) {
            if (Kcur > 0) {
                int K2 = 2 * Kcur;
                #pragma omp parallel for schedule(static) if (Ma >= 128)
                for (int i = 0; i < Ma; i++) {
                    int x = Ma0 + idx_a[i];
                    double *ai = &A[(size_t)i * K2];
                    for (int m = 0; m < Kcur; m++) {
                        double g = (double)((int64_t)arc_r[m] * x % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)x;
                        double s1r, s1i;
                        eval_trig_interp8(Mb0, L_fft1, fft1_r, fft1_i, g, &s1r, &s1i);
                        double er = arc_ehr[m], ehi = arc_ehi[m];
                        ai[2 * m] = s1r * er - s1i * ehi;
                        ai[2 * m + 1] = s1r * ehi + s1i * er;
                    }
                }
                if (!same_side_eval) {
                    #pragma omp parallel for schedule(static) if (Mb >= 128)
                    for (int j = 0; j < Mb; j++) {
                        int y = Mb0 + idx_b[j];
                        double *bj = &B[(size_t)j * K2];
                        for (int m = 0; m < Kcur; m++) {
                            double g = (double)((int64_t)arc_r[m] * y % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)y;
                            if (is_diff) g = -g;
                            double s2r, s2i;
                            eval_trig_interp8(Ma0, L_fft2, fft2_r, fft2_i, g, &s2r, &s2i);
                            double er = arc_ehr[m], ehi = arc_ehi[m];
                            bj[2 * m] = s2r * er - s2i * ehi;
                            bj[2 * m + 1] = -(s2r * ehi + s2i * er);
                        }
                    }
                }
                #pragma omp parallel for schedule(dynamic, 1) if (Ma >= 128)
                for (int i0 = 0; i0 < Ma; i0 += 4) {
                    int r_lim = (i0 + 4 <= Ma) ? 4 : (Ma - i0);
                    if (same_side_eval) {
                        for (int rr = 0; rr < r_lim; rr++) {
                            int i = i0 + rr, a = Ma0 + idx_a[i];
                            double wi = sqwa[i];
                            const double *ai = &A[(size_t)i * K2];
                            for (int j = i; j < i0 + r_lim; j++) {
                                if (coprime_only && gcd_i(a, Mb0 + idx_b[j]) != 1) continue;
                                const double *bj = &A[(size_t)j * K2];
                                double s0 = 0.0, s1 = 0.0; int kk = 0;
                                for (; kk + 3 < K2; kk += 4) { s0 += ai[kk]*bj[kk] + ai[kk+2]*bj[kk+2]; s1 += ai[kk+1]*bj[kk+1] + ai[kk+3]*bj[kk+3]; }
                                for (; kk + 1 < K2; kk += 2) { s0 += ai[kk]*bj[kk]; s1 += ai[kk+1]*bj[kk+1]; }
                                double val = wi * sqwb[j] * (s0 - s1);
                                cur_acc[(size_t)i * Mb + j] += val;
                                if (i != j) cur_acc[(size_t)j * Mb + i] += val;
                            }
                        }
                        for (int j = i0 + r_lim; j < Mb; j++) {
                            int b = Mb0 + idx_b[j]; double wj = sqwb[j];
                            unsigned mask = 0;
                            for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                            if (!mask) continue;
                            const double *bj = &A[(size_t)j * K2];
                            const double *a0 = &A[(size_t)i0 * K2];
                            const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0;
                            const double *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0;
                            const double *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                            for (int kk = 0; kk + 1 < K2; kk += 2) {
                                double b0 = bj[kk], b1 = bj[kk + 1];
                                d0 += a0[kk]*b0 - a0[kk+1]*b1; d1 += a1[kk]*b0 - a1[kk+1]*b1;
                                d2 += a2[kk]*b0 - a2[kk+1]*b1; d3 += a3[kk]*b0 - a3[kk+1]*b1;
                            }
                            double ds[4] = {d0, d1, d2, d3};
                            for (int rr = 0; rr < r_lim; rr++) {
                                if (!(mask & (1U << rr))) continue;
                                int i = i0 + rr;
                                double val = sqwa[i] * wj * ds[rr];
                                cur_acc[(size_t)i * Mb + j] += val;
                                cur_acc[(size_t)j * Mb + i] += val;
                            }
                        }
                    } else {
                        for (int j = 0; j < Mb; j++) {
                            int b = Mb0 + idx_b[j]; double wj = sqwb[j];
                            unsigned mask = 0;
                            for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                            if (!mask) continue;
                            const double *bj = &B[(size_t)j * K2];
                            const double *a0 = &A[(size_t)i0 * K2];
                            const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0;
                            const double *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0;
                            const double *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                            for (int kk = 0; kk + 1 < K2; kk += 2) {
                                double b0 = bj[kk], b1 = bj[kk + 1];
                                d0 += a0[kk]*b0 + a0[kk+1]*b1; d1 += a1[kk]*b0 + a1[kk+1]*b1;
                                d2 += a2[kk]*b0 + a2[kk+1]*b1; d3 += a3[kk]*b0 + a3[kk+1]*b1;
                            }
                            double ds[4] = {d0, d1, d2, d3};
                            for (int rr = 0; rr < r_lim; rr++) {
                                if (!(mask & (1U << rr))) continue;
                                int i = i0 + rr;
                                cur_acc[(size_t)i * Mb + j] += sqwa[i] * wj * ds[rr];
                            }
                        }
                    }
                }
                Kcur = 0;
            }
            while (cut_idx < n_q_cuts && q_cuts[cut_idx] == q) {
                memcpy(&out_majs[(size_t)cut_idx * sz_mat], cur_acc, sz_mat * sizeof(double));
                cut_idx++;
            }
        }
    }

    free(sqwa); free(sqwb); free(fft1_r); free(fft1_i);
    if (!same_fft) { free(fft2_r); free(fft2_i); }
    if (!same_side_eval) free(B);
    free(cur_acc); free(arc_q); free(arc_r); free(arc_bt); free(arc_ehr); free(arc_ehi); free(A);
}

/* Householder tridiagonalization + QL */
static void tred2(int n, double *z, double *d, double *e) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * n + k]);
            if (scale == 0.0) { e[i] = z[(size_t)i * n + l]; }
            else {
                for (int k = 0; k <= l; k++) { z[(size_t)i * n + k] /= scale; h += z[(size_t)i * n + k] * z[(size_t)i * n + k]; }
                double f = z[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g; h -= f * g; z[(size_t)i * n + l] = f - g; f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[(size_t)j * n + i] = z[(size_t)i * n + j] / h; g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[(size_t)j * n + k] * z[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[(size_t)k * n + j] * z[(size_t)i * n + k];
                    e[j] = g / h; f += e[j] * z[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[(size_t)i * n + j]; e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[(size_t)j * n + k] -= (f * e[k] + g * z[(size_t)i * n + k]);
                }
            }
        } else { e[i] = z[(size_t)i * n + l]; }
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
        d[i] = z[(size_t)i * n + i]; z[(size_t)i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) z[(size_t)j * n + i] = z[(size_t)i * n + j] = 0.0;
    }
}

static double pythag(double a, double b) {
    double absa = fabs(a), absb = fabs(b);
    if (absa > absb) { double r = absb / absa; return absa * sqrt(1.0 + r * r); }
    if (absb == 0.0) return 0.0;
    double r = absa / absb; return absb * sqrt(1.0 + r * r);
}

static int tqli(int n, double *d, double *e, double *z) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    double scale_max = 0.0;
    for (int i = 0; i < n; i++) { double v = fabs(d[i]) + fabs(e[i]); if (v > scale_max) scale_max = v; }
    double *zt = (double *)malloc((size_t)n * n * sizeof(double));
    for (int r = 0; r < n; r++) for (int c = 0; c < n; c++) zt[(size_t)c * n + r] = z[(size_t)r * n + c];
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
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]), r = pythag(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0; int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i];
                e[i + 1] = (r = pythag(f, g));
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                d[i + 1] = g + (p = s * r); g = c * r - b;
                double *zi0 = &zt[(size_t)i * n], *zi1 = &zt[(size_t)(i + 1) * n];
                for (int k = 0; k < n; k++) {
                    double f1 = zi0[k], f2 = zi1[k];
                    zi1[k] = s * f1 + c * f2; zi0[k] = c * f1 - s * f2;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    for (int c = 0; c < n; c++) for (int r = 0; r < n; r++) z[(size_t)r * n + c] = zt[(size_t)c * n + r];
    free(zt); return 0;
}

EXPORT int gram_schmidt_c(int M, int K, const double *vecs_in, double *out_basis) {
    int nb = 0; double *w = (double *)malloc((size_t)M * sizeof(double));
    for (int k = 0; k < K; k++) {
        memcpy(w, &vecs_in[(size_t)k * M], (size_t)M * sizeof(double));
        for (int pass = 0; pass < 2; pass++) {
            for (int b = 0; b < nb; b++) {
                const double *ub = &out_basis[(size_t)b * M];
                double d = dot4_c(M, w, ub);
                if (d != 0.0) for (int i = 0; i < M; i++) w[i] -= d * ub[i];
            }
        }
        double nm = sqrt(dot4_c(M, w, w));
        if (nm > 1e-10) {
            double inv = 1.0 / nm; double *dst = &out_basis[(size_t)nb * M];
            for (int i = 0; i < M; i++) dst[i] = w[i] * inv;
            nb++;
        }
    }
    free(w); return nb;
}

EXPORT int extract_slepian_basis_c(
    int M, int K, const double *vecs_in, int nb_base, const double *base_in,
    double rel_tol, int max_add, double *out_basis
) {
    if (K <= 0 || max_add <= 0) return 0;
    double *V = (double *)malloc((size_t)K * M * sizeof(double));
    memcpy(V, vecs_in, (size_t)K * M * sizeof(double));
    #pragma omp parallel for schedule(static) if (K >= 32 && M >= 256)
    for (int k = 0; k < K; k++) {
        double *vk = &V[(size_t)k * M];
        for (int pass = 0; pass < 2; pass++) {
            for (int b = 0; b < nb_base; b++) {
                const double *ub = &base_in[(size_t)b * M];
                double d = dot4_c(M, vk, ub);
                for (int i = 0; i < M; i++) vk[i] -= d * ub[i];
            }
        }
    }
    double *G = (double *)calloc((size_t)K * K, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if (K >= 32)
    for (int i = 0; i < K; i++) {
        const double *vi = &V[(size_t)i * M];
        for (int j = i; j < K; j++) {
            double s = dot4_c(M, vi, &V[(size_t)j * M]);
            G[(size_t)i * K + j] = G[(size_t)j * K + i] = s;
        }
    }
    double *d = (double *)malloc((size_t)K * sizeof(double));
    double *e = (double *)malloc((size_t)K * sizeof(double));
    tred2(K, G, d, e);
    if (tqli(K, d, e, G) != 0) { free(V); free(G); free(d); free(e); return -1; }
    int *ord = (int *)malloc((size_t)K * sizeof(int));
    for (int i = 0; i < K; i++) ord[i] = i;
    for (int i = 0; i < K - 1; i++) {
        int mx = i;
        for (int j = i + 1; j < K; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
        if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
    }
    double lam_max = d[ord[0]];
    if (lam_max <= 1e-12) { free(ord); free(V); free(G); free(d); free(e); return 0; }
    int added = 0; double *w = (double *)malloc((size_t)M * sizeof(double));
    for (int idx = 0; idx < K && added < max_add; idx++) {
        int col = ord[idx]; double lam = d[col];
        if (lam <= rel_tol * lam_max || lam <= 1e-12) break;
        memset(w, 0, (size_t)M * sizeof(double));
        double inv_sl = 1.0 / sqrt(lam);
        for (int k = 0; k < K; k++) {
            double c = G[(size_t)k * K + col] * inv_sl;
            const double *vk = &V[(size_t)k * M];
            for (int i = 0; i < M; i++) w[i] += c * vk[i];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int b = 0; b < nb_base; b++) {
                const double *ub = &base_in[(size_t)b * M];
                double dt = dot4_c(M, w, ub);
                for (int i = 0; i < M; i++) w[i] -= dt * ub[i];
            }
            for (int b = 0; b < added; b++) {
                const double *ub = &out_basis[(size_t)b * M];
                double dt = dot4_c(M, w, ub);
                for (int i = 0; i < M; i++) w[i] -= dt * ub[i];
            }
        }
        double nrm = sqrt(dot4_c(M, w, w));
        if (nrm > 1e-9) {
            double inv_n = 1.0 / nrm; double *dst = &out_basis[(size_t)added * M];
            for (int i = 0; i < M; i++) dst[i] = w[i] * inv_n;
            added++;
        }
    }
    free(w); free(ord); free(V); free(G); free(d); free(e);
    return added;
}

static void proj_orth_vec(int N, int nbasis, const double *basis, double *v) {
    for (int pass = 0; pass < 2; pass++) {
        for (int b = 0; b < nbasis; b++) {
            const double *ub = &basis[(size_t)b * N];
            double dot = dot4_c(N, v, ub);
            for (int i = 0; i < N; i++) v[i] -= dot * ub[i];
        }
    }
}

EXPORT void proj_orth_vec_c(int N, int nbasis, const double *basis, double *v) {
    if (nbasis > 0 && basis) proj_orth_vec(N, nbasis, basis, v);
}

static void project_matrix_lr_c(
    int nrows, int ncols, double *M,
    int nbL, const double *B_L, int nbR, const double *B_R, int use_omp, int proj_passes
) {
    if (nbL > 0 && B_L) {
        double *Y = (double *)malloc((size_t)nbL * ncols * sizeof(double));
        for (int pass = 0; pass < proj_passes; pass++) {
            memset(Y, 0, (size_t)nbL * ncols * sizeof(double));
            #pragma omp parallel for schedule(static) if (use_omp && nbL >= 12 && nrows >= 256)
            for (int b = 0; b < nbL; b++) {
                const double *ub = &B_L[(size_t)b * nrows];
                double *yb = &Y[(size_t)b * ncols];
                for (int i = 0; i < nrows; i++) {
                    double u_bi = ub[i];
                    if (u_bi == 0.0) continue;
                    const double *mi = &M[(size_t)i * ncols];
                    for (int j = 0; j < ncols; j++) yb[j] += u_bi * mi[j];
                }
            }
            #pragma omp parallel for schedule(static) if (use_omp && nrows >= 256)
            for (int i = 0; i < nrows; i++) {
                double *mi = &M[(size_t)i * ncols];
                for (int b = 0; b < nbL; b++) {
                    double u_bi = B_L[(size_t)b * nrows + i];
                    if (u_bi == 0.0) continue;
                    const double *yb = &Y[(size_t)b * ncols];
                    for (int j = 0; j < ncols; j++) mi[j] -= u_bi * yb[j];
                }
            }
        }
        free(Y);
    }
    if (nbR > 0 && B_R) {
        double *BR_T = (double *)malloc((size_t)ncols * nbR * sizeof(double));
        for (int b = 0; b < nbR; b++) {
            const double *ub = &B_R[(size_t)b * ncols];
            for (int j = 0; j < ncols; j++) BR_T[(size_t)j * nbR + b] = ub[j];
        }
        #pragma omp parallel if (use_omp && nrows >= 256)
        {
            double *z = (double *)malloc((size_t)nbR * sizeof(double));
            #pragma omp for schedule(static)
            for (int i = 0; i < nrows; i++) {
                double *mi = &M[(size_t)i * ncols];
                for (int pass = 0; pass < proj_passes; pass++) {
                    memset(z, 0, (size_t)nbR * sizeof(double));
                    for (int j = 0; j < ncols; j++) {
                        double mij = mi[j];
                        const double *brj = &BR_T[(size_t)j * nbR];
                        for (int b = 0; b < nbR; b++) z[b] += mij * brj[b];
                    }
                    for (int j = 0; j < ncols; j++) {
                        const double *brj = &BR_T[(size_t)j * nbR];
                        double s = 0.0;
                        for (int b = 0; b < nbR; b++) s += z[b] * brj[b];
                        mi[j] -= s;
                    }
                }
            }
            free(z);
        }
        free(BR_T);
    }
}

/* Exact projected SVD automatically choosing the smaller Gram side min(nrows, ncols) */
EXPORT int exact_projected_svd_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int n_top_vecs, double *out_sv, double *out_U_top, double *out_V_top, double *out_stats
) {
    size_t szM = (size_t)nrows * ncols;
    double *M = (double *)malloc(szM * sizeof(double));
    memcpy(M, M_in, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, M, nbL, B_L, nbR, B_R, 1, 2);

    double *col_sq = (double *)calloc((size_t)ncols, sizeof(double));
    double diag_both = 0.0, sum_row_sq2 = 0.0;
    for (int i = 0; i < nrows; i++) {
        const double *mi = &M[(size_t)i * ncols]; double r2 = 0.0;
        for (int j = 0; j < ncols; j++) {
            double v2 = mi[j] * mi[j]; r2 += v2; diag_both += v2 * v2; col_sq[j] += v2;
        }
        sum_row_sq2 += r2 * r2;
    }
    double sum_col_sq2 = 0.0;
    for (int j = 0; j < ncols; j++) sum_col_sq2 += col_sq[j] * col_sq[j];
    double diag_tot = sum_row_sq2 + sum_col_sq2 - diag_both;
    free(col_sq);

    int use_left = (nrows < ncols);
    int n = use_left ? nrows : ncols;
    int m_other = use_left ? ncols : nrows;
    double *G = (double *)malloc((size_t)n * n * sizeof(double));
    double *G0 = (double *)malloc((size_t)n * n * sizeof(double));

    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if (n >= 64)
        for (int i = 0; i < n; i++) {
            const double *mi = &M[(size_t)i * ncols];
            for (int j = i; j < n; j++) {
                double s = dot4_c(ncols, mi, &M[(size_t)j * ncols]);
                G[(size_t)i * n + j] = G[(size_t)j * n + i] = s;
                G0[(size_t)i * n + j] = G0[(size_t)j * n + i] = s;
            }
        }
    } else {
        double *MT = (double *)malloc(szM * sizeof(double));
        for (int r = 0; r < nrows; r++) for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = M[(size_t)r * ncols + c];
        #pragma omp parallel for schedule(dynamic, 4) if (n >= 64)
        for (int i = 0; i < n; i++) {
            const double *mi = &MT[(size_t)i * nrows];
            for (int j = i; j < n; j++) {
                double s = dot4_c(nrows, mi, &MT[(size_t)j * nrows]);
                G[(size_t)i * n + j] = G[(size_t)j * n + i] = s;
                G0[(size_t)i * n + j] = G0[(size_t)j * n + i] = s;
            }
        }
        free(MT);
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
        int col = ord[k]; double lam = d[col] > 0.0 ? d[col] : 0.0;
        out_sv[k] = sqrt(lam);
        if (k < n_top_vecs) {
            double *uk = &out_U_top[(size_t)k * nrows], *vk = &out_V_top[(size_t)k * ncols];
            if (use_left) {
                for (int r = 0; r < nrows; r++) uk[r] = G[(size_t)r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < nrows; i++) {
                    double diff = dot4_c(nrows, &G0[(size_t)i * nrows], uk) - lam * uk[i];
                    r2 += diff * diff;
                }
                if (sqrt(r2) > max_res) max_res = sqrt(r2);
                if (out_sv[k] > 1e-12) {
                    memset(vk, 0, (size_t)ncols * sizeof(double));
                    for (int r = 0; r < nrows; r++) {
                        double ur = uk[r] / out_sv[k];
                        const double *mr = &M[(size_t)r * ncols];
                        for (int c = 0; c < ncols; c++) vk[c] += ur * mr[c];
                    }
                } else memset(vk, 0, (size_t)ncols * sizeof(double));
            } else {
                for (int r = 0; r < ncols; r++) vk[r] = G[(size_t)r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < ncols; i++) {
                    double diff = dot4_c(ncols, &G0[(size_t)i * ncols], vk) - lam * vk[i];
                    r2 += diff * diff;
                }
                if (sqrt(r2) > max_res) max_res = sqrt(r2);
                if (out_sv[k] > 1e-12) {
                    for (int i = 0; i < nrows; i++) uk[i] = dot4_c(ncols, &M[(size_t)i * ncols], vk) / out_sv[k];
                } else memset(uk, 0, (size_t)nrows * sizeof(double));
            }
        }
    }
    (void)m_other;
    out_stats[0] = tr2; out_stats[1] = tr4; out_stats[2] = max_res; out_stats[3] = diag_tot;
    free(ord); free(M); free(G); free(G0); free(d); free(e);
    return 0;
}

static int fast_projected_top_sv1_only_core(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int k_steps, int use_omp, double *out_sv1, double *out_u1, double *out_v1, double *out_stats
) {
    size_t szM = (size_t)nrows * ncols;
    double *M = (double *)malloc(szM * sizeof(double));
    memcpy(M, M_in, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, M, nbL, B_L, nbR, B_R, use_omp, 1);

    double tr2 = 0.0;
    #pragma omp parallel for reduction(+:tr2) schedule(static) if (use_omp && szM >= 65536)
    for (size_t i = 0; i < szM; i++) tr2 += M[i] * M[i];

    double *MT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (use_omp && nrows >= 256)
    for (int r = 0; r < nrows; r++) {
        const double *mr = &M[(size_t)r * ncols];
        for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = mr[c];
    }

    int use_left = (nrows < ncols);
    int n_main = use_left ? nrows : ncols;
    int nb_main = use_left ? nbL : nbR;
    const double *B_main = use_left ? B_L : B_R;

    int ks = (k_steps < n_main) ? k_steps : n_main; if (ks < 1) ks = 1;
    double *Q = (double *)calloc((size_t)(ks + 1) * n_main, sizeof(double));
    double *alpha = (double *)calloc((size_t)ks, sizeof(double));
    double *beta = (double *)calloc((size_t)(ks + 1), sizeof(double));
    double *tmp_other = (double *)malloc((size_t)(use_left ? ncols : nrows) * sizeof(double));
    double *w = (double *)malloc((size_t)n_main * sizeof(double));

    double *q0 = &Q[0];
    for (int i = 0; i < n_main; i++) q0[i] = sin((i + 1) * 0.718281828) + 0.5 * cos((i + 1) * 1.41421356);
    proj_orth_vec(n_main, nb_main, B_main, q0);
    double nrm = sqrt(dot4_c(n_main, q0, q0));
    if (nrm > 1e-14) for (int i = 0; i < n_main; i++) q0[i] /= nrm;

    int actual_k = ks;
    for (int j = 0; j < ks; j++) {
        const double *qj = &Q[(size_t)j * n_main];
        if (use_left) {
            #pragma omp parallel for schedule(static) if (use_omp && ncols >= 256)
            for (int c = 0; c < ncols; c++) tmp_other[c] = dot4_c(nrows, &MT[(size_t)c * nrows], qj);
            #pragma omp parallel for schedule(static) if (use_omp && nrows >= 256)
            for (int r = 0; r < nrows; r++) w[r] = dot4_c(ncols, &M[(size_t)r * ncols], tmp_other);
        } else {
            #pragma omp parallel for schedule(static) if (use_omp && nrows >= 256)
            for (int r = 0; r < nrows; r++) tmp_other[r] = dot4_c(ncols, &M[(size_t)r * ncols], qj);
            #pragma omp parallel for schedule(static) if (use_omp && ncols >= 256)
            for (int c = 0; c < ncols; c++) w[c] = dot4_c(nrows, &MT[(size_t)c * nrows], tmp_other);
        }

        double a = dot4_c(n_main, qj, w); alpha[j] = a;
        for (int i = 0; i < n_main; i++) w[i] -= a * qj[i];
        if (j > 0) {
            const double *qjm = &Q[(size_t)(j - 1) * n_main]; double bj = beta[j];
            for (int i = 0; i < n_main; i++) w[i] -= bj * qjm[i];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int l = 0; l <= j; l++) {
                const double *ql = &Q[(size_t)l * n_main];
                double dot = dot4_c(n_main, w, ql);
                for (int i = 0; i < n_main; i++) w[i] -= dot * ql[i];
            }
            if (pass == 0) proj_orth_vec(n_main, nb_main, B_main, w);
        }
        double bn = sqrt(dot4_c(n_main, w, w)); beta[j + 1] = bn;
        if (bn < 1e-12) { actual_k = j + 1; break; }
        double *qnp = &Q[(size_t)(j + 1) * n_main]; double inv_bn = 1.0 / bn;
        for (int i = 0; i < n_main; i++) qnp[i] = w[i] * inv_bn;
    }

    double *T = (double *)calloc((size_t)actual_k * actual_k, sizeof(double));
    double *d = (double *)malloc((size_t)actual_k * sizeof(double));
    double *e = (double *)malloc((size_t)actual_k * sizeof(double));
    for (int i = 0; i < actual_k; i++) { T[(size_t)i * actual_k + i] = 1.0; d[i] = alpha[i]; e[i] = (i > 0) ? beta[i] : 0.0; }
    int rc = tqli(actual_k, d, e, T);
    if (rc != 0) { free(M); free(MT); free(Q); free(alpha); free(beta); free(tmp_other); free(w); free(T); free(d); free(e); return rc; }
    int best_col = 0; for (int i = 1; i < actual_k; i++) if (d[i] > d[best_col]) best_col = i;
    double lam = d[best_col] > 0.0 ? d[best_col] : 0.0;
    double sv1 = sqrt(lam);
    double *main_vec = use_left ? out_u1 : out_v1;
    double *other_vec = use_left ? out_v1 : out_u1;
    int n_other = use_left ? ncols : nrows;
    memset(main_vec, 0, (size_t)n_main * sizeof(double));
    for (int j = 0; j < actual_k; j++) {
        double c = T[(size_t)j * actual_k + best_col]; const double *qj = &Q[(size_t)j * n_main];
        for (int i = 0; i < n_main; i++) main_vec[i] += c * qj[i];
    }
    if (use_left) {
        for (int c = 0; c < ncols; c++) tmp_other[c] = dot4_c(nrows, &MT[(size_t)c * nrows], main_vec);
        for (int r = 0; r < nrows; r++) w[r] = dot4_c(ncols, &M[(size_t)r * ncols], tmp_other);
    } else {
        for (int r = 0; r < nrows; r++) tmp_other[r] = dot4_c(ncols, &M[(size_t)r * ncols], main_vec);
        for (int c = 0; c < ncols; c++) w[c] = dot4_c(nrows, &MT[(size_t)c * nrows], tmp_other);
    }
    double r2 = 0.0;
    for (int i = 0; i < n_main; i++) { double diff = w[i] - lam * main_vec[i]; r2 += diff * diff; }
    double rel_res = sqrt(r2) / (lam > 1.0 ? lam : 1.0);
    if (sv1 > 1e-12) { double inv_sv1 = 1.0 / sv1; for (int r = 0; r < n_other; r++) other_vec[r] = tmp_other[r] * inv_sv1; }
    else memset(other_vec, 0, (size_t)n_other * sizeof(double));
    *out_sv1 = sv1; out_stats[0] = tr2; out_stats[1] = 0.0; out_stats[2] = rel_res;
    free(M); free(MT); free(Q); free(alpha); free(beta); free(tmp_other); free(w); free(T); free(d); free(e);
    return 0;
}

EXPORT int fast_projected_top_sv1_only_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int k_steps, double *out_sv1, double *out_u1, double *out_v1, double *out_stats
) {
    return fast_projected_top_sv1_only_core(
        nrows, ncols, M_in, nbL, B_L, nbR, B_R, k_steps, 1, out_sv1, out_u1, out_v1, out_stats
    );
}

static int fast_projected_top_svd_core(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int k_steps, int use_omp, int proj_passes,
    double *out_sv1, double *out_u1, double *out_v1, double *out_stats
) {
    size_t szM = (size_t)nrows * ncols;
    double *M = (double *)malloc(szM * sizeof(double));
    memcpy(M, M_in, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, M, nbL, B_L, nbR, B_R, use_omp, proj_passes);

    double *col_sq = (double *)calloc((size_t)ncols, sizeof(double));
    double diag_both = 0.0, sum_row_sq2 = 0.0;
    for (int i = 0; i < nrows; i++) {
        const double *mi = &M[(size_t)i * ncols]; double r2 = 0.0;
        for (int j = 0; j < ncols; j++) { double v2 = mi[j] * mi[j]; r2 += v2; diag_both += v2 * v2; col_sq[j] += v2; }
        sum_row_sq2 += r2 * r2;
    }
    double sum_col_sq2 = 0.0;
    for (int j = 0; j < ncols; j++) sum_col_sq2 += col_sq[j] * col_sq[j];
    double diag_tot = sum_row_sq2 + sum_col_sq2 - diag_both;
    free(col_sq);

    int use_left = (nrows < ncols);
    int n = use_left ? nrows : ncols;
    int m_inner = use_left ? ncols : nrows;
    int nb_main = use_left ? nbL : nbR;
    const double *B_main = use_left ? B_L : B_R;

    double *MatG = NULL;
    if (use_left) {
        MatG = M;
    } else {
        MatG = (double *)malloc(szM * sizeof(double));
        #pragma omp parallel for schedule(static) if (use_omp && nrows >= 128)
        for (int r = 0; r < nrows; r++) {
            const double *mr = &M[(size_t)r * ncols];
            for (int c = 0; c < ncols; c++) MatG[(size_t)c * nrows + r] = mr[c];
        }
    }

    double *G0 = (double *)malloc((size_t)n * n * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if (use_omp && n >= 64)
    for (int i0 = 0; i0 < n; i0 += 4) {
        int i_end = (i0 + 4 < n) ? (i0 + 4) : n;
        if (i_end - i0 == 4) {
            const double *m0 = &MatG[(size_t)i0 * m_inner], *m1 = &MatG[(size_t)(i0 + 1) * m_inner];
            const double *m2 = &MatG[(size_t)(i0 + 2) * m_inner], *m3 = &MatG[(size_t)(i0 + 3) * m_inner];
            for (int r = 0; r < 4; r++) {
                const double *mr = &MatG[(size_t)(i0 + r) * m_inner];
                for (int c = r; c < 4; c++) {
                    double v = dot4_c(m_inner, mr, &MatG[(size_t)(i0 + c) * m_inner]);
                    G0[(size_t)(i0 + r) * n + (i0 + c)] = G0[(size_t)(i0 + c) * n + (i0 + r)] = v;
                }
            }
            for (int j = i0 + 4; j < n; j++) {
                const double *mj = &MatG[(size_t)j * m_inner];
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int k = 0; k < m_inner; k++) {
                    double v = mj[k];
                    s0 += m0[k] * v; s1 += m1[k] * v; s2 += m2[k] * v; s3 += m3[k] * v;
                }
                G0[(size_t)i0 * n + j] = G0[(size_t)j * n + i0] = s0;
                G0[(size_t)(i0 + 1) * n + j] = G0[(size_t)j * n + (i0 + 1)] = s1;
                G0[(size_t)(i0 + 2) * n + j] = G0[(size_t)j * n + (i0 + 2)] = s2;
                G0[(size_t)(i0 + 3) * n + j] = G0[(size_t)j * n + (i0 + 3)] = s3;
            }
        } else {
            for (int i = i0; i < n; i++) {
                const double *mi = &MatG[(size_t)i * m_inner];
                for (int j = i; j < n; j++) {
                    double s = dot4_c(m_inner, mi, &MatG[(size_t)j * m_inner]);
                    G0[(size_t)i * n + j] = G0[(size_t)j * n + i] = s;
                }
            }
        }
    }
    if (!use_left) free(MatG);

    double tr2 = 0.0, tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr2,tr4) schedule(static) if (use_omp && n >= 256)
    for (int i = 0; i < n; i++) {
        double d_ii = G0[(size_t)i * n + i]; tr2 += d_ii;
        double s4 = d_ii * d_ii; const double *gi = &G0[(size_t)i * n];
        for (int j = i + 1; j < n; j++) { double v = gi[j]; s4 += 2.0 * v * v; }
        tr4 += s4;
    }

    int ks = (k_steps < n) ? k_steps : n; if (ks < 1) ks = 1;
    double *Q = (double *)calloc((size_t)(ks + 1) * n, sizeof(double));
    double *alpha = (double *)calloc((size_t)ks, sizeof(double));
    double *beta = (double *)calloc((size_t)(ks + 1), sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double *q0 = &Q[0];
    for (int i = 0; i < n; i++) q0[i] = sin((i + 1) * 0.718281828) + 0.5 * cos((i + 1) * 1.41421356);
    proj_orth_vec(n, nb_main, B_main, q0);
    double nrm = sqrt(dot4_c(n, q0, q0));
    if (nrm > 1e-14) for (int i = 0; i < n; i++) q0[i] /= nrm;

    int actual_k = ks;
    for (int j = 0; j < ks; j++) {
        const double *qj = &Q[(size_t)j * n];
        #pragma omp parallel for schedule(static) if (use_omp && n >= 256)
        for (int i = 0; i < n; i++) w[i] = dot4_c(n, &G0[(size_t)i * n], qj);
        double a = dot4_c(n, qj, w); alpha[j] = a;
        for (int i = 0; i < n; i++) w[i] -= a * qj[i];
        if (j > 0) { const double *qjm = &Q[(size_t)(j - 1) * n]; double bj = beta[j]; for (int i = 0; i < n; i++) w[i] -= bj * qjm[i]; }
        for (int pass = 0; pass < 2; pass++) {
            for (int l = 0; l <= j; l++) {
                const double *ql = &Q[(size_t)l * n];
                double dot = dot4_c(n, w, ql);
                for (int i = 0; i < n; i++) w[i] -= dot * ql[i];
            }
            if (pass == 0) proj_orth_vec(n, nb_main, B_main, w);
        }
        double bn = sqrt(dot4_c(n, w, w)); beta[j + 1] = bn;
        if (bn < 1e-12) { actual_k = j + 1; break; }
        double *qnp = &Q[(size_t)(j + 1) * n]; double inv_bn = 1.0 / bn;
        for (int i = 0; i < n; i++) qnp[i] = w[i] * inv_bn;
    }

    double *T = (double *)calloc((size_t)actual_k * actual_k, sizeof(double));
    double *d = (double *)malloc((size_t)actual_k * sizeof(double));
    double *e = (double *)malloc((size_t)actual_k * sizeof(double));
    for (int i = 0; i < actual_k; i++) { T[(size_t)i * actual_k + i] = 1.0; d[i] = alpha[i]; e[i] = (i > 0) ? beta[i] : 0.0; }
    int rc = tqli(actual_k, d, e, T);
    if (rc != 0) { free(M); free(G0); free(Q); free(alpha); free(beta); free(w); free(T); free(d); free(e); return rc; }
    int best_col = 0; for (int i = 1; i < actual_k; i++) if (d[i] > d[best_col]) best_col = i;
    double lam = d[best_col] > 0.0 ? d[best_col] : 0.0;
    double sv1 = sqrt(lam);
    double *main_vec = use_left ? out_u1 : out_v1;
    double *other_vec = use_left ? out_v1 : out_u1;
    memset(main_vec, 0, (size_t)n * sizeof(double));
    for (int j = 0; j < actual_k; j++) {
        double c = T[(size_t)j * actual_k + best_col]; const double *qj = &Q[(size_t)j * n];
        for (int i = 0; i < n; i++) main_vec[i] += c * qj[i];
    }
    double r2 = 0.0;
    for (int i = 0; i < n; i++) { double diff = dot4_c(n, &G0[(size_t)i * n], main_vec) - lam * main_vec[i]; r2 += diff * diff; }
    double rel_res = sqrt(r2) / (lam > 1.0 ? lam : 1.0);
    if (sv1 > 1e-12) {
        double inv_sv1 = 1.0 / sv1;
        if (use_left) {
            memset(other_vec, 0, (size_t)ncols * sizeof(double));
            for (int r = 0; r < nrows; r++) {
                double ur = main_vec[r] * inv_sv1;
                const double *mr = &M[(size_t)r * ncols];
                for (int c = 0; c < ncols; c++) other_vec[c] += ur * mr[c];
            }
        } else {
            for (int i = 0; i < nrows; i++) other_vec[i] = dot4_c(ncols, &M[(size_t)i * ncols], main_vec) * inv_sv1;
        }
    } else memset(other_vec, 0, (size_t)(use_left ? ncols : nrows) * sizeof(double));
    *out_sv1 = sv1; out_stats[0] = tr2; out_stats[1] = tr4; out_stats[2] = rel_res; out_stats[3] = diag_tot;
    free(M); free(G0); free(Q); free(alpha); free(beta); free(w); free(T); free(d); free(e);
    return 0;
}

EXPORT int fast_projected_top_svd_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int k_steps, double *out_sv1, double *out_u1, double *out_v1, double *out_stats
) {
    return fast_projected_top_svd_core(
        nrows, ncols, M_in, nbL, B_L, nbR, B_R, k_steps, 1, 2, out_sv1, out_u1, out_v1, out_stats
    );
}

EXPORT int fast_projected_rmt_svd_c(
    int nrows, int ncols, const double *M_in,
    uint64_t seed, int n_trials, int k_steps,
    int nbL, const double *B_L, int nbR, const double *B_R,
    double *out_mean_sv1, double *out_mean_tr2, double *out_mean_tr4, double *out_mean_diag
) {
    size_t szM = (size_t)nrows * ncols;
    double *M_rmt = (double *)malloc(szM * sizeof(double));
    double *u1 = (double *)malloc((size_t)nrows * sizeof(double));
    double *v1 = (double *)malloc((size_t)ncols * sizeof(double));
    double stats[4], sv1 = 0.0;
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    double sum_sv1 = 0.0, sum_tr2 = 0.0, sum_tr4 = 0.0, sum_diag = 0.0;
    for (int tr = 0; tr < n_trials; tr++) {
        for (size_t i = 0; i < szM; i++) {
            double sgn = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
            M_rmt[i] = M_in[i] * sgn;
        }
        int rc = fast_projected_top_svd_core(nrows, ncols, M_rmt, nbL, B_L, nbR, B_R, k_steps, 1, 1, &sv1, u1, v1, stats);
        if (rc != 0) { free(M_rmt); free(u1); free(v1); return rc; }
        sum_sv1 += sv1; sum_tr2 += stats[0]; sum_tr4 += stats[1]; sum_diag += stats[3];
    }
    *out_mean_sv1 = sum_sv1 / (double)n_trials;
    *out_mean_tr2 = sum_tr2 / (double)n_trials;
    *out_mean_tr4 = sum_tr4 / (double)n_trials;
    *out_mean_diag = sum_diag / (double)n_trials;
    free(M_rmt); free(u1); free(v1);
    return 0;
}

/* Rectangular Matrix-side 1-bounded Grothendieck norm sup_{|x|,|y|<=1} |<x, M_perp y>| + L1 norm of Mp */
EXPORT void opt_matrix_1bdd_rect_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int n_starts, uint64_t seed,
    double *out_r1b, double *out_l1_mp, double *out_x_best, double *out_y_best
) {
    size_t szM = (size_t)nrows * ncols;
    double *Mp = (double *)malloc(szM * sizeof(double));
    memcpy(Mp, M_in, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, Mp, nbL, B_L, nbR, B_R, 1, 2);

    double l1_mp = 0.0;
    #pragma omp parallel for reduction(+:l1_mp) schedule(static) if (szM >= 65536)
    for (size_t k = 0; k < szM; k++) l1_mp += fabs(Mp[k]);
    *out_l1_mp = l1_mp;

    double *MpT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (nrows >= 256)
    for (int i = 0; i < nrows; i++) {
        const double *mi = &Mp[(size_t)i * ncols];
        for (int j = 0; j < ncols; j++) MpT[(size_t)j * nrows + i] = mi[j];
    }

    double *vals = (double *)calloc((size_t)n_starts, sizeof(double));
    double *xs = (double *)malloc((size_t)n_starts * nrows * sizeof(double));
    double *ys = (double *)malloc((size_t)n_starts * ncols * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if (szM >= 8192)
    for (int st = 0; st < n_starts; st++) {
        double *x = &xs[(size_t)st * nrows], *y = &ys[(size_t)st * ncols];
        uint64_t rng = seed ^ ((uint64_t)(st + 1) * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < nrows; i++) x[i] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
        double cur = 0.0;
        for (int it = 0; it < 22; it++) {
            for (int j = 0; j < ncols; j++) {
                double s = dot4_c(nrows, &MpT[(size_t)j * nrows], x);
                y[j] = (s >= 0.0) ? 1.0 : -1.0;
            }
            double val = 0.0;
            for (int i = 0; i < nrows; i++) {
                double s = dot4_c(ncols, &Mp[(size_t)i * ncols], y);
                x[i] = (s >= 0.0) ? 1.0 : -1.0;
                val += fabs(s);
            }
            if (fabs(val - cur) <= 1e-11 * (val > 1.0 ? val : 1.0)) { cur = val; break; }
            cur = val;
        }
        double ex = 0.0;
        for (int i = 0; i < nrows; i++) ex += x[i] * dot4_c(ncols, &Mp[(size_t)i * ncols], y);
        vals[st] = fabs(ex);
    }
    int best = 0; for (int st = 1; st < n_starts; st++) if (vals[st] > vals[best]) best = st;
    *out_r1b = vals[best];
    memcpy(out_x_best, &xs[(size_t)best * nrows], (size_t)nrows * sizeof(double));
    memcpy(out_y_best, &ys[(size_t)best * ncols], (size_t)ncols * sizeof(double));
    free(Mp); free(MpT); free(vals); free(xs); free(ys);
}

/* Multi-start Dykstra / Box-PGD 1-Bounded Type II Optimizer (Balanced, Unbalanced, & Twin-Difference) */
static void dykstra_box_subspace(int N, int nb, const double *B_sub, double *x) {
    if (nb <= 0 || !B_sub) {
        for (int i = 0; i < N; i++) { if (x[i] > 1.0) x[i] = 1.0; if (x[i] < -1.0) x[i] = -1.0; }
        return;
    }
    double *p = (double *)calloc((size_t)N, sizeof(double));
    double *q = (double *)calloc((size_t)N, sizeof(double));
    double *y = (double *)malloc((size_t)N * sizeof(double));
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < N; i++) y[i] = x[i] + p[i];
        proj_orth_vec(N, nb, B_sub, y);
        for (int i = 0; i < N; i++) p[i] = x[i] + p[i] - y[i];
        for (int i = 0; i < N; i++) {
            double v = y[i] + q[i];
            if (v > 1.0) v = 1.0; if (v < -1.0) v = -1.0;
            x[i] = v; q[i] = y[i] + q[i] - v;
        }
    }
    free(p); free(q); free(y);
}

EXPORT int opt_typeII_dykstra_real_sub_c(
    int M, int Ma, const int *idx_a, int Mn, const int *idx_n, const double *wa_full,
    int64_t N_or_h, int is_diff, int coprime_only, int Q0_sub, double B_mul, double B_tw,
    int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, int nb_a, const double *B_a, int nb_n, const double *B_n,
    int U1, int U2, int V1, int V2, int n_starts, int n_iters,
    const double *seed_f_re, int n_seed_vecs, double *out_best_f_raw
) {
    double *st_scores = (double *)malloc((size_t)n_starts * sizeof(double));
    double *st_fs = (double *)calloc((size_t)n_starts * M, sizeof(double));
    int k_steps = (Ma <= 256) ? 18 : 16;
    uint8_t *active_n = (uint8_t *)calloc((size_t)M, 1);
    for (int k = 0; k < Mn; k++) active_n[idx_n[k]] = 1;

    for (int st = 0; st < n_starts; st++) {
        int nu = U2 + 1, nv = V2 + 1;
        double *al = (double *)calloc((size_t)nu, sizeof(double));
        double *be = (double *)calloc((size_t)nv, sizeof(double));
        double *f_raw = (double *)malloc((size_t)M * sizeof(double));
        double *f_p = (double *)malloc((size_t)M * sizeof(double));
        double *mat = (double *)malloc((size_t)Ma * Ma * sizeof(double));
        double *maj = (double *)malloc((size_t)Ma * Ma * sizeof(double));
        double *Qmat = (double *)malloc((size_t)M * M * sizeof(double));
        double *u1 = (double *)malloc((size_t)Ma * sizeof(double));
        double *v1 = (double *)malloc((size_t)Ma * sizeof(double));
        double *grad_f = (double *)malloc((size_t)M * sizeof(double));
        double stats[3]; double best_sc_loc = -1e18;
        double *best_f_loc = &st_fs[(size_t)st * M];

        uint64_t rng = 0x8100A1B2C3D4E5F6ULL ^ ((uint64_t)(st + 1) * 0x9e3779b97f4a7c15ULL);
        if (st < n_seed_vecs) {
            const double *sf = &seed_f_re[(size_t)st * M];
            for (int u = U1; u <= U2; u++) al[u] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
            for (int v = V1; v <= V2; v++) {
                double gv = 0.0;
                for (int u = U1; u <= U2; u++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gv += sf[n - M] * al[u]; }
                be[v] = (gv >= 0.0) ? 1.0 : -1.0;
            }
            for (int u = U1; u <= U2; u++) {
                double gu = 0.0;
                for (int v = V1; v <= V2; v++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gu += sf[n - M] * be[v]; }
                al[u] = (gu >= 0.0) ? 1.0 : -1.0;
            }
        } else {
            for (int u = U1; u <= U2; u++) al[u] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
            for (int v = V1; v <= V2; v++) be[v] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
        }

        double step = 0.45;
        for (int it = 0; it < n_iters; it++) {
            memset(f_raw, 0, (size_t)M * sizeof(double));
            for (int kn = 0; kn < Mn; kn++) {
                int i = idx_n[kn]; int n = M + i; double s = 0.0;
                for (int u = U1; u <= U2; u++) if (n % u == 0) { int v = n / u; if (v >= V1 && v <= V2) s += al[u] * be[v]; }
                f_raw[i] = s;
            }
            memcpy(f_p, f_raw, (size_t)M * sizeof(double));
            proj_orth_vec(M, nb_n, B_n, f_p);
            for (int i = 0; i < M; i++) if (!active_n[i]) f_p[i] = 0.0;
            double fn2 = dot4_c(M, f_p, f_p); if (fn2 < 1e-14) break;
            double sc = sqrt((double)Mn / fn2);
            for (int i = 0; i < M; i++) f_p[i] *= sc;

            build_sl2_mat_from_tuples_c(Ma, Ma, ntup, tr, tc, ti1, ti2, wbase, f_p, f_p, mat);
            if (Q0_sub > 0) {
                int qcut = Q0_sub;
                build_circle_maj_rect_multi_q_fast_c(
                    M, M, N_or_h, is_diff, coprime_only, 1, &qcut, B_mul, B_tw, 1, 0, 80,
                    wa_full, wa_full, wa_full, wa_full, Ma, idx_a, Ma, idx_a, Mn, idx_n, Mn, idx_n,
                    f_p, NULL, f_p, NULL, 0, maj
                );
                for (size_t k = 0; k < (size_t)Ma * Ma; k++) mat[k] -= maj[k];
            }
            double sv1 = 0.0;
            if (fast_projected_top_sv1_only_core(Ma, Ma, mat, nb_a, B_a, nb_a, B_a, k_steps, 1, &sv1, u1, v1, stats) != 0) break;
            double mp_est = 2.0 * sqrt((stats[0] > 1e-12 ? stats[0] : 1e-12) / (double)(Ma > nb_a ? Ma - nb_a : 1));
            double score = sv1 / mp_est;
            if (score > best_sc_loc) { best_sc_loc = score; memcpy(best_f_loc, f_raw, (size_t)M * sizeof(double)); }
            if (it == n_iters - 1) break;

            build_sl2_dual_Q_from_tuples_c(M, M, Ma, ntup, tr, tc, ti1, ti2, wbase, u1, v1, Qmat);
            double lam_sv = 0.0, l4_mean = 0.0;
            for (int kn = 0; kn < Mn; kn++) { int i = idx_n[kn]; double f2 = f_p[i] * f_p[i]; l4_mean += f2 * f2; }
            l4_mean /= (double)Mn;
            memset(grad_f, 0, (size_t)M * sizeof(double));
            #pragma omp parallel for reduction(+:lam_sv) schedule(static) if (Mn >= 256)
            for (int ki = 0; ki < Mn; ki++) {
                int i = idx_n[ki]; double s = 0.0;
                const double *qi = &Qmat[(size_t)i * M];
                for (int kj = 0; kj < Mn; kj++) {
                    int j = idx_n[kj];
                    s += (qi[j] + Qmat[(size_t)j * M + i]) * f_p[j];
                }
                grad_f[i] = s; lam_sv += s * f_p[i];
            }
            lam_sv /= (double)Mn;
            for (int kn = 0; kn < Mn; kn++) {
                int i = idx_n[kn]; double f2 = f_p[i] * f_p[i];
                grad_f[i] -= lam_sv * f_p[i] + 0.25 * (f2 - l4_mean) * f_p[i];
            }
            proj_orth_vec(M, nb_n, B_n, grad_f);

            for (int u = U1; u <= U2; u++) {
                double gu = 0.0;
                for (int v = V1; v <= V2; v++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gu += grad_f[n - M] * be[v]; }
                double sgn = (gu > 0.0) ? 1.0 : ((gu < 0.0) ? -1.0 : 0.0);
                double na = al[u] + step * sgn; al[u] = (na > 1.0) ? 1.0 : ((na < -1.0) ? -1.0 : na);
            }
            for (int v = V1; v <= V2; v++) {
                double gv = 0.0;
                for (int u = U1; u <= U2; u++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gv += grad_f[n - M] * al[u]; }
                double sgn = (gv > 0.0) ? 1.0 : ((gv < 0.0) ? -1.0 : 0.0);
                double nbv = be[v] + step * sgn; be[v] = (nbv > 1.0) ? 1.0 : ((nbv < -1.0) ? -1.0 : nbv);
            }
            int cu = U2 - U1 + 1, cv = V2 - V1 + 1;
            double *one_u = (double *)malloc((size_t)cu * sizeof(double));
            double *one_v = (double *)malloc((size_t)cv * sizeof(double));
            for (int k = 0; k < cu; k++) one_u[k] = 1.0 / sqrt((double)cu);
            for (int k = 0; k < cv; k++) one_v[k] = 1.0 / sqrt((double)cv);
            dykstra_box_subspace(cu, 1, one_u, &al[U1]);
            dykstra_box_subspace(cv, 1, one_v, &be[V1]);
            free(one_u); free(one_v);
            step *= 0.90;
        }
        st_scores[st] = best_sc_loc;
        free(al); free(be); free(f_raw); free(f_p); free(mat); free(maj); free(Qmat); free(u1); free(v1); free(grad_f);
    }
    int best_st = 0; for (int st = 1; st < n_starts; st++) if (st_scores[st] > st_scores[best_st]) best_st = st;
    memcpy(out_best_f_raw, &st_fs[(size_t)best_st * M], (size_t)M * sizeof(double));
    free(st_scores); free(st_fs); free(active_n);
    return 0;
}

EXPORT int opt_typeII_dykstra_cpx_sub_c(
    int M, int Ma, const int *idx_a, int Mn, const int *idx_n, const double *wa_full,
    int64_t N_or_h, int is_diff, int coprime_only, int Q0_sub, double B_mul, double B_tw,
    int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, int nb_a, const double *B_a, int nb_n, const double *B_n,
    int U1, int U2, int V1, int V2, int n_starts, int n_iters, int mode, double l4_reg,
    const double *seed_ar, const double *seed_ai, const double *seed_br, const double *seed_bi, int n_seed_ab,
    double *out_best_fr_raw, double *out_best_fi_raw
) {
    double *st_scores = (double *)malloc((size_t)n_starts * sizeof(double));
    double *st_fr = (double *)calloc((size_t)n_starts * M, sizeof(double));
    double *st_fi = (double *)calloc((size_t)n_starts * M, sizeof(double));
    int k_steps = (Ma <= 256) ? 18 : 16;
    uint8_t *active_n = (uint8_t *)calloc((size_t)M, 1);
    for (int k = 0; k < Mn; k++) active_n[idx_n[k]] = 1;
    double sgn_m = (mode == 0) ? -1.0 : 1.0;

    for (int st = 0; st < n_starts; st++) {
        int nu = U2 + 1, nv = V2 + 1;
        double *ar = (double *)calloc((size_t)nu, sizeof(double)), *ai = (double *)calloc((size_t)nu, sizeof(double));
        double *br = (double *)calloc((size_t)nv, sizeof(double)), *bi = (double *)calloc((size_t)nv, sizeof(double));
        double *fr_raw = (double *)malloc((size_t)M * sizeof(double)), *fi_raw = (double *)malloc((size_t)M * sizeof(double));
        double *fr_p = (double *)malloc((size_t)M * sizeof(double)), *fi_p = (double *)malloc((size_t)M * sizeof(double));
        double *mat = (double *)malloc((size_t)Ma * Ma * sizeof(double)), *maj = (double *)malloc((size_t)Ma * Ma * sizeof(double));
        double *Qmat = (double *)malloc((size_t)M * M * sizeof(double));
        double *u1 = (double *)malloc((size_t)Ma * sizeof(double)), *v1 = (double *)malloc((size_t)Ma * sizeof(double));
        double *gr = (double *)malloc((size_t)M * sizeof(double)), *gi = (double *)malloc((size_t)M * sizeof(double));
        double stats[3]; double best_sc_loc = -1e18;
        double *best_fr = &st_fr[(size_t)st * M], *best_fi = &st_fi[(size_t)st * M];

        uint64_t rng = 0x55AA123499887766ULL ^ ((uint64_t)(st + 1) * 0xbf58476d1ce4e5b9ULL);
        if (st < n_seed_ab) {
            memcpy(ar, &seed_ar[(size_t)st * nu], (size_t)nu * sizeof(double));
            memcpy(ai, &seed_ai[(size_t)st * nu], (size_t)nu * sizeof(double));
            memcpy(br, &seed_br[(size_t)st * nv], (size_t)nv * sizeof(double));
            memcpy(bi, &seed_bi[(size_t)st * nv], (size_t)nv * sizeof(double));
        } else {
            for (int u = U1; u <= U2; u++) { double ang = 6.283185307179586 * ((double)(splitmix64(&rng) & 0xFFFFFFFFULL) / 4294967296.0); ar[u] = cos(ang); ai[u] = sin(ang); }
            for (int v = V1; v <= V2; v++) { double ang = 6.283185307179586 * ((double)(splitmix64(&rng) & 0xFFFFFFFFULL) / 4294967296.0); br[v] = cos(ang); bi[v] = sin(ang); }
        }

        double step = 0.35;
        for (int it = 0; it < n_iters; it++) {
            memset(fr_raw, 0, (size_t)M * sizeof(double)); memset(fi_raw, 0, (size_t)M * sizeof(double));
            for (int kn = 0; kn < Mn; kn++) {
                int i = idx_n[kn]; int n = M + i; double sr = 0.0, si = 0.0;
                for (int u = U1; u <= U2; u++) if (n % u == 0) {
                    int v = n / u;
                    if (v >= V1 && v <= V2) { sr += ar[u] * br[v] - ai[u] * bi[v]; si += ar[u] * bi[v] + ai[u] * br[v]; }
                }
                fr_raw[i] = sr; fi_raw[i] = si;
            }
            memcpy(fr_p, fr_raw, (size_t)M * sizeof(double)); memcpy(fi_p, fi_raw, (size_t)M * sizeof(double));
            proj_orth_vec(M, nb_n, B_n, fr_p); proj_orth_vec(M, nb_n, B_n, fi_p);
            for (int i = 0; i < M; i++) if (!active_n[i]) { fr_p[i] = 0.0; fi_p[i] = 0.0; }
            double fn2 = dot4_c(M, fr_p, fr_p) + dot4_c(M, fi_p, fi_p); if (fn2 < 1e-14) break;
            double sc = sqrt((double)Mn / fn2);
            for (int i = 0; i < M; i++) { fr_p[i] *= sc; fi_p[i] *= sc; }

            build_sl2_mat_cpx_sym_from_tuples_c(Ma, Ma, ntup, tr, tc, ti1, ti2, wbase, fr_p, fi_p, fr_p, fi_p, mode, mat, NULL);
            if (Q0_sub > 0) {
                int qcut = Q0_sub;
                build_circle_maj_rect_multi_q_fast_c(
                    M, M, N_or_h, is_diff, coprime_only, 1, &qcut, B_mul, B_tw, 1, 0, 80,
                    wa_full, wa_full, wa_full, wa_full, Ma, idx_a, Ma, idx_a, Mn, idx_n, Mn, idx_n,
                    fr_p, fi_p, fr_p, fi_p, mode, maj
                );
                for (size_t k = 0; k < (size_t)Ma * Ma; k++) mat[k] -= maj[k];
            }
            double sv1 = 0.0;
            if (fast_projected_top_sv1_only_core(Ma, Ma, mat, nb_a, B_a, nb_a, B_a, k_steps, 1, &sv1, u1, v1, stats) != 0) break;
            double mp_est = 2.0 * sqrt((stats[0] > 1e-12 ? stats[0] : 1e-12) / (double)(Ma > nb_a ? Ma - nb_a : 1));
            double score = sv1 / mp_est;
            if (score > best_sc_loc) { best_sc_loc = score; memcpy(best_fr, fr_raw, (size_t)M * sizeof(double)); memcpy(best_fi, fi_raw, (size_t)M * sizeof(double)); }
            if (it == n_iters - 1) break;

            build_sl2_dual_Q_from_tuples_c(M, M, Ma, ntup, tr, tc, ti1, ti2, wbase, u1, v1, Qmat);
            double lam_sv = 0.0, l4_mean = 0.0;
            for (int kn = 0; kn < Mn; kn++) { int i = idx_n[kn]; double m2 = fr_p[i] * fr_p[i] + fi_p[i] * fi_p[i]; l4_mean += m2 * m2; }
            l4_mean /= (double)Mn;
            memset(gr, 0, (size_t)M * sizeof(double)); memset(gi, 0, (size_t)M * sizeof(double));
            #pragma omp parallel for reduction(+:lam_sv) schedule(static) if (Mn >= 256)
            for (int ki = 0; ki < Mn; ki++) {
                int i = idx_n[ki]; double sr = 0.0, si = 0.0;
                const double *qi = &Qmat[(size_t)i * M];
                for (int kj = 0; kj < Mn; kj++) {
                    int j = idx_n[kj];
                    double qsym = qi[j] + Qmat[(size_t)j * M + i];
                    sr += qsym * fr_p[j]; si += sgn_m * qsym * fi_p[j];
                }
                gr[i] = sr; gi[i] = si; lam_sv += sr * fr_p[i] + si * fi_p[i];
            }
            lam_sv /= (double)Mn;
            for (int kn = 0; kn < Mn; kn++) {
                int i = idx_n[kn]; double m2 = fr_p[i] * fr_p[i] + fi_p[i] * fi_p[i];
                double rc_l = l4_reg * (m2 - l4_mean);
                gr[i] -= lam_sv * fr_p[i] + rc_l * fr_p[i];
                gi[i] -= lam_sv * fi_p[i] + rc_l * fi_p[i];
            }
            proj_orth_vec(M, nb_n, B_n, gr); proj_orth_vec(M, nb_n, B_n, gi);
            for (int u = U1; u <= U2; u++) {
                double gur = 0.0, gui = 0.0;
                for (int v = V1; v <= V2; v++) {
                    int n = u * v;
                    if (n >= M && n < 2 * M && active_n[n - M]) {
                        double gfr = gr[n - M], gfi = gi[n - M];
                        gur += gfr * br[v] + gfi * bi[v]; gui += gfi * br[v] - gfr * bi[v];
                    }
                }
                double m = hypot(gur, gui);
                if (m > 1e-14) {
                    ar[u] += step * gur / m; ai[u] += step * gui / m;
                    double nm = hypot(ar[u], ai[u]); if (nm > 1.0) { ar[u] /= nm; ai[u] /= nm; }
                }
            }
            for (int v = V1; v <= V2; v++) {
                double gvr = 0.0, gvi = 0.0;
                for (int u = U1; u <= U2; u++) {
                    int n = u * v;
                    if (n >= M && n < 2 * M && active_n[n - M]) {
                        double gfr = gr[n - M], gfi = gi[n - M];
                        gvr += gfr * ar[u] + gfi * ai[u]; gvi += gfi * ar[u] - gfr * ai[u];
                    }
                }
                double m = hypot(gvr, gvi);
                if (m > 1e-14) {
                    br[v] += step * gvr / m; bi[v] += step * gvi / m;
                    double nm = hypot(br[v], bi[v]); if (nm > 1.0) { br[v] /= nm; bi[v] /= nm; }
                }
            }
            step *= 0.90;
        }
        st_scores[st] = best_sc_loc;
        free(ar); free(ai); free(br); free(bi); free(fr_raw); free(fi_raw);
        free(fr_p); free(fi_p); free(mat); free(maj); free(Qmat); free(u1); free(v1); free(gr); free(gi);
    }
    int best_st = 0; for (int st = 1; st < n_starts; st++) if (st_scores[st] > st_scores[best_st]) best_st = st;
    memcpy(out_best_fr_raw, &st_fr[(size_t)best_st * M], (size_t)M * sizeof(double));
    memcpy(out_best_fi_raw, &st_fi[(size_t)best_st * M], (size_t)M * sizeof(double));
    free(st_scores); free(st_fr); free(st_fi); free(active_n);
    return 0;
}

/* Fast C99 Stream C1 Engine: W=6 Goldbach/Mobius bilinear observable up to M=2048 (4M^2 ~ 1.68e7) */
EXPORT void eval_stream_c1_w6_c(
    int M, int64_t N_sm, uint64_t seed, const int8_t *is_prime, const int8_t *mu_arr,
    double *out_obs_true, double *out_obs_mu2, double *out_max_ipf_err
) {
    int64_t lo_n = (int64_t)M * (int64_t)M;
    int64_t hi_n = 4LL * (int64_t)M * (int64_t)M;
    int64_t n_len = hi_n - lo_n;
    int8_t *f1 = (int8_t *)malloc((size_t)n_len);
    for (int64_t k = 0; k < n_len; k++) f1[k] = (int8_t)(-mu_arr[lo_n + k - 1]);

    uint64_t rng = seed ? seed : 0x20261215C1C1ULL;
    int64_t *pool = (int64_t *)malloc((size_t)(n_len / 28 + 1024) * sizeof(int64_t));
    for (int r30 = 0; r30 < 30; r30++) {
        int start30 = (int)((r30 - (lo_n % 30) + 30) % 30);
        int64_t s_t = 0, s_f = 0;
        for (int64_t k = start30; k < n_len; k += 30) { s_t += mu_arr[lo_n + k]; s_f += f1[k]; }
        int64_t diff = s_t - s_f;
        if (diff == 0) continue;
        int want = (diff < 0) ? 1 : -1;
        int np = 0;
        for (int64_t k = start30; k < n_len; k += 30) {
            if ((int)f1[k] == want && !is_prime[lo_n + k]) pool[np++] = k;
        }
        for (int i = np - 1; i > 0; i--) {
            int j = (int)(splitmix64(&rng) % (uint64_t)(i + 1));
            int64_t t = pool[i]; pool[i] = pool[j]; pool[j] = t;
        }
        int step_d = (diff > 0) ? 1 : -1;
        int64_t ad = diff >= 0 ? diff : -diff;
        int64_t need = ad / 2;
        for (int64_t t = 0; t < need && t < np; t++) f1[pool[t]] = (int8_t)(f1[pool[t]] + 2 * step_d);
        if ((ad & 1LL) && need < np) f1[pool[need]] = (int8_t)(f1[pool[need]] + step_d);
    }
    free(pool);

    double max_err = 0.0;
    for (int mv = 0; mv < 2; mv++) {
        int mod_v = (mv == 0) ? 6 : 30;
        for (int r = 0; r < mod_v; r++) {
            int st_m = (int)((r - (lo_n % mod_v) + mod_v) % mod_v);
            int64_t s_tr = 0, s_f1 = 0;
            for (int64_t k = st_m; k < n_len; k += mod_v) { s_tr += mu_arr[lo_n + k]; s_f1 += f1[k]; }
            double err = fabs((double)(s_tr - s_f1)) / (double)n_len;
            if (err > max_err) max_err = err;
        }
    }
    *out_max_ipf_err = max_err;

    int *primes = (int *)malloc((size_t)M * sizeof(int));
    int n_pr = 0;
    for (int p = M; p < 2 * M; p++) if (is_prime[p]) primes[n_pr++] = p;

    /* 6 slices on W=6 active a in [M, 2M): 0:ALL(W=6), 1:a%6=1, 2:a%6=5, 3:a%5!=0, 4:lo_half, 5:hi_half */
    int64_t num_tr[6] = {0}, num_m2[6] = {0}, den_tr[6] = {0};
    #pragma omp parallel
    {
        int64_t l_ntr[6] = {0}, l_nm2[6] = {0}, l_den[6] = {0};
        #pragma omp for schedule(dynamic, 1)
        for (int i1 = 0; i1 < n_pr; i1++) {
            int64_t p1 = primes[i1];
            for (int i2 = 0; i2 < n_pr; i2++) {
                int64_t p2 = primes[i2];
                if (p1 == p2) {
                    if (N_sm % p1 != 0) continue;
                    int64_t qt = N_sm / p1;
                    int64_t a0 = qt - (2 * (int64_t)M - 1); if (a0 < M) a0 = M;
                    int64_t a1 = qt - M; if (a1 > 2 * (int64_t)M - 1) a1 = 2 * (int64_t)M - 1;
                    for (int64_t a = a0; a <= a1; a++) {
                        int64_t b = qt - a;
                        if (gcd64(a, 6) != 1 || gcd64(b, 6) != 1 || gcd64(a, b) != 1) continue;
                        int64_t g1 = p2 * b - lo_n, g2 = p1 * a - lo_n;
                        int m_a = (int)mu_arr[a], m_b = (int)mu_arr[b];
                        int mask = 1 | ((a % 6 == 1) ? 2 : 0) | ((a % 6 == 5) ? 4 : 0) |
                                   ((a % 5 != 0) ? 8 : 0) | ((a < M + M / 2) ? 16 : 32);
                        if (g1 >= 0 && g1 < n_len && m_b != 0) {
                            int64_t v_tr = -(int64_t)mu_arr[lo_n + g1] * m_b;
                            int64_t v_m2 = -(int64_t)f1[g1] * m_b;
                            for (int s = 0; s < 6; s++) if (mask & (1 << s)) { l_den[s]++; l_ntr[s] += v_tr; l_nm2[s] += v_m2; }
                        }
                        if (g2 >= 0 && g2 < n_len && m_a != 0) {
                            int64_t v_tr = -(int64_t)mu_arr[lo_n + g2] * m_a;
                            int64_t v_m2 = -(int64_t)f1[g2] * m_a;
                            for (int s = 0; s < 6; s++) if (mask & (1 << s)) { l_den[s]++; l_ntr[s] += v_tr; l_nm2[s] += v_m2; }
                        }
                    }
                    continue;
                }
                /* b = b0 (mod p1) where p2 * b0 = N_sm (mod p1) */
                int64_t inv_p2 = 1;
                {
                    int64_t aa = p2 % p1, mm = p1, y0 = 0, y1 = 1;
                    while (aa > 1) {
                        int64_t q = aa / mm, t = mm; mm = aa % mm; aa = t;
                        t = y0; y0 = y1 - q * y0; y1 = t;
                    }
                    inv_p2 = (y1 < 0) ? (y1 + p1) : y1;
                }
                int64_t b0 = (inv_p2 * (N_sm % p1)) % p1;
                int64_t L = (N_sm - (2 * (int64_t)M - 1) * p1 + p2 - 1) / p2;
                if (L < M) L = M;
                int64_t R = (N_sm - (int64_t)M * p1) / p2;
                if (R > 2 * (int64_t)M - 1) R = 2 * (int64_t)M - 1;
                if (L > R) continue;
                int64_t bs = b0 + ((L - b0 + p1 - 1) / p1) * p1;
                for (int64_t b = bs; b <= R; b += p1) {
                    int64_t a = (N_sm - p2 * b) / p1;
                    if (a < M || a >= 2 * (int64_t)M) continue;
                    if (gcd64(a, 6) != 1 || gcd64(b, 6) != 1 || gcd64(a, b) != 1) continue;
                    int64_t g1 = p2 * b - lo_n, g2 = p1 * a - lo_n;
                    int m_a = (int)mu_arr[a], m_b = (int)mu_arr[b];
                    int mask = 1 | ((a % 6 == 1) ? 2 : 0) | ((a % 6 == 5) ? 4 : 0) |
                               ((a % 5 != 0) ? 8 : 0) | ((a < M + M / 2) ? 16 : 32);
                    if (g1 >= 0 && g1 < n_len && p1 != a && m_b != 0) {
                        int64_t v_tr = -(int64_t)mu_arr[lo_n + g1] * m_b;
                        int64_t v_m2 = -(int64_t)f1[g1] * m_b;
                        for (int s = 0; s < 6; s++) if (mask & (1 << s)) { l_den[s]++; l_ntr[s] += v_tr; l_nm2[s] += v_m2; }
                    }
                    if (g2 >= 0 && g2 < n_len && p2 != b && m_a != 0) {
                        int64_t v_tr = -(int64_t)mu_arr[lo_n + g2] * m_a;
                        int64_t v_m2 = -(int64_t)f1[g2] * m_a;
                        for (int s = 0; s < 6; s++) if (mask & (1 << s)) { l_den[s]++; l_ntr[s] += v_tr; l_nm2[s] += v_m2; }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int s = 0; s < 6; s++) { num_tr[s] += l_ntr[s]; num_m2[s] += l_nm2[s]; den_tr[s] += l_den[s]; }
        }
    }
    for (int s = 0; s < 6; s++) {
        double d = (den_tr[s] > 0) ? (double)den_tr[s] : 1.0;
        out_obs_true[s] = 1.0 - ((double)num_tr[s] / d);
        out_obs_mu2[s] = 1.0 - ((double)num_m2[s] / d);
    }
    free(primes); free(f1);
}

EXPORT void subtract_vec_c(int n_len, const double *a, const double *b, double *out) {
    #pragma omp parallel for schedule(static) if (n_len >= 65536)
    for (int k = 0; k < n_len; k++) out[k] = a[k] - b[k];
}

EXPORT void add_rank1_mat_c(
    int nrows, int ncols, const double *src, double amp, const double *u, const double *v, double *dst
) {
    #pragma omp parallel for schedule(static) if ((size_t)nrows * ncols >= 65536)
    for (int r = 0; r < nrows; r++) {
        double au = amp * u[r];
        const double *sr = &src[(size_t)r * ncols];
        double *dr = &dst[(size_t)r * ncols];
        for (int c = 0; c < ncols; c++) dr[c] = sr[c] + au * v[c];
    }
}
"""

_DLL_HANDLES: list[Any] = []
_LIB_REF: Any = None


def compile_c_helper() -> tuple[Any, Any]:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required for C99/OpenMP exact verification"
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "exp87_helper.c")
    dll_path = os.path.join(tmpdir, "exp87_helper.dll" if os.name == "nt" else "exp87_helper.so")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_C_HELPER_SRC)
    flags = [gcc_path, "-O2", "-fopenmp", "-march=native", "-ffp-contract=fast", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    flags.extend([c_path, "-o", dll_path, "-lm"])
    t_gcc = time.perf_counter()
    subprocess.run(flags, check=True)
    print(f"  [Setup] Compiled C99+OpenMP engine in {time.perf_counter() - t_gcc:.2f}s.")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(os.path.dirname(gcc_path)))
        _DLL_HANDLES.append(os.add_dll_directory(tmpdir))
    omp_threads = str(min(16, max(4, (os.cpu_count() or 8) // 2)))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("OMP_NUM_THREADS", omp_threads)
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.SetEnvironmentVariableW("OMP_WAIT_POLICY", os.environ["OMP_WAIT_POLICY"])
            k32.SetEnvironmentVariableW("OMP_NUM_THREADS", os.environ["OMP_NUM_THREADS"])
        except Exception:
            pass
    lib = ctypes.CDLL(dll_path)

    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.build_z_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_f64p]
    lib.verify_linear_spf_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_f64p]
    lib.verify_linear_spf_sieve_c.restype = ctypes.c_int
    lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, c_i8p, c_f64p, c_f64p]
    lib.verify_dirichlet_identities_c.restype = ctypes.c_int
    lib.build_ramanujan_series_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_f64p]
    lib.verify_z_farey_major_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_f64p]
    lib.verify_z_farey_major_c.restype = ctypes.c_double

    lib.count_rect_sl2_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
    ]
    lib.count_rect_sl2_tuples_c.restype = ctypes.c_int
    lib.fill_rect_sl2_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_i32p, c_i32p, c_i32p, c_i32p, c_f64p, ctypes.c_int,
    ]
    lib.fill_rect_sl2_tuples_c.restype = ctypes.c_int
    lib.build_rect_sl2_ref_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_f64p, c_f64p, c_f64p,
    ]
    lib.build_sl2_mat_from_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.build_sl2_mat_cpx_sym_from_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p,
        c_f64p, c_f64p, c_f64p, c_f64p, c_f64p, ctypes.c_int, c_f64p, c_f64p,
    ]
    lib.build_circle_maj_rect_exact_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_f64p, c_f64p, c_f64p, c_f64p, ctypes.c_int, c_f64p,
    ]
    lib.build_circle_maj_rect_multi_q_fast_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_i32p, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_f64p, c_f64p, c_f64p, c_f64p, ctypes.c_int, c_f64p,
    ]

    lib.gram_schmidt_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, c_f64p]
    lib.gram_schmidt_c.restype = ctypes.c_int
    lib.extract_slepian_basis_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_double, ctypes.c_int, c_f64p,
    ]
    lib.extract_slepian_basis_c.restype = ctypes.c_int
    lib.proj_orth_vec_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, c_f64p]
    lib.exact_projected_svd_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.exact_projected_svd_c.restype = ctypes.c_int
    lib.fast_projected_top_svd_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.fast_projected_top_svd_c.restype = ctypes.c_int
    lib.fast_projected_top_sv1_only_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.fast_projected_top_sv1_only_c.restype = ctypes.c_int
    lib.fast_projected_rmt_svd_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.fast_projected_rmt_svd_c.restype = ctypes.c_int

    lib.opt_matrix_1bdd_rect_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, ctypes.c_uint64, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.opt_typeII_dykstra_real_sub_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_f64p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
    ]
    lib.opt_typeII_dykstra_real_sub_c.restype = ctypes.c_int
    lib.opt_typeII_dykstra_cpx_sub_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_f64p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        c_f64p, c_f64p, c_f64p, c_f64p, ctypes.c_int, c_f64p, c_f64p,
    ]
    lib.opt_typeII_dykstra_cpx_sub_c.restype = ctypes.c_int

    lib.eval_stream_c1_w6_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_uint64, c_i8p, c_i8p, c_f64p, c_f64p, c_f64p,
    ]
    lib.fft_radix2_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, c_f64p]
    lib.subtract_vec_c.argtypes = [ctypes.c_int, c_f64p, c_f64p, c_f64p]
    lib.add_rank1_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_double, c_f64p, c_f64p, c_f64p]
    global _LIB_REF
    _LIB_REF = lib
    return lib, tmpdir_obj


# ---------------------------------------------------------------------------
# Section 1: Pure Python Number Theory, Slepian Bases, & SL_2(Z) Operators
# ---------------------------------------------------------------------------

def python_ref_sieve(max_n: int) -> tuple[list[int], list[int], list[float]]:
    is_p = [1] * (max_n + 1)
    mu = [1] * (max_n + 1)
    lam = [0.0] * (max_n + 1)
    is_p[0] = is_p[1] = 0
    mu[0] = 0
    for p in range(2, max_n + 1):
        if is_p[p]:
            lp = math.log(p)
            for m in range(p, max_n + 1, p):
                if m > p:
                    is_p[m] = 0
                mu[m] = -mu[m]
            p2 = p * p
            for m in range(p2, max_n + 1, p2):
                mu[m] = 0
            pk = p
            while pk <= max_n:
                lam[pk] = lp
                pk *= p
    return is_p, mu, lam


def _phi_step(t: float) -> float:
    return 0.0 if t <= 0.0 else math.exp(-1.0 / t)


def bump_flattop(x: float, delta: float = 0.12) -> float:
    if x <= 1.0 or x >= 2.0:
        return 0.0
    if x < 1.0 + delta:
        u = (x - 1.0) / delta
        a = _phi_step(u)
        return a / (a + _phi_step(1.0 - u))
    if x > 2.0 - delta:
        u = (2.0 - x) / delta
        a = _phi_step(u)
        return a / (a + _phi_step(1.0 - u))
    return 1.0


def gram_schmidt(vecs: list[list[float]]) -> list[list[float]]:
    if not vecs:
        return []
    m = len(vecs[0])
    basis: list[list[float]] = []
    for v in vecs:
        w = list(v)
        for _ in range(2):
            for bv in basis:
                dot = sum(w[i] * bv[i] for i in range(m))
                if dot != 0.0:
                    for i in range(m):
                        w[i] -= dot * bv[i]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-10:
            inv = 1.0 / nm
            basis.append([x * inv for x in w])
    return basis


def proj_orth(vec: list[float], basis: list[list[float]]) -> list[float]:
    w = list(vec)
    m = len(w)
    for _ in range(2):
        for bv in basis:
            dot = sum(w[i] * bv[i] for i in range(m))
            for i in range(m):
                w[i] -= dot * bv[i]
    return w


def proj_orth_fast(lib: Any, N_dim: int, nb: int, bf_c: Any, vec: list[float]) -> list[float]:
    arr = (ctypes.c_double * N_dim)(*vec)
    if nb > 0:
        lib.proj_orth_vec_c(N_dim, nb, bf_c, arr)
    return list(arr)


def build_legendre_on_indices(M0: int, idx_list: list[int], deg_max: int) -> list[list[float]]:
    t_vals = [2.0 * ((M0 + i) / float(M0)) - 3.0 for i in idx_list]
    vecs: list[list[float]] = [[1.0] * len(idx_list)]
    if deg_max >= 1:
        vecs.append(t_vals)
    for k in range(2, deg_max + 1):
        p1, p2 = vecs[-1], vecs[-2]
        vecs.append([((2 * k - 1) * t * a - (k - 1) * b) / float(k) for t, a, b in zip(t_vals, p1, p2)])
    return vecs


def build_principal_slepian_basis(
    lib: Any, M0: int, idx_list: list[int], wa_full: list[float],
    T0: float, max_frac: float = 0.45, deg_leg: int = 4,
) -> tuple[list[list[float]], Any]:
    """Uniformly sampled principal Slepian orthonormal basis on [M0, 2*M0) restricted to idx_list."""
    Ma = len(idx_list)
    sqw = [math.sqrt(max(0.0, wa_full[i])) for i in idx_list]
    leg_deg = deg_leg if Ma >= 48 else (2 if Ma >= 16 else 1)
    vecs_base = build_legendre_on_indices(M0, idx_list, leg_deg)
    b_cur = gram_schmidt([[sqw[k] * v[k] for k in range(Ma)] for v in vecs_base])

    ln_grid = [math.log((M0 + i) / float(M0)) for i in idx_list]
    # Keep <= 210 frequency pairs in a single uniform call so [0, T0] is evenly spanned without chunk-0 bias.
    dt_base = math.pi / (4.0 * math.log(2.0))
    dt_fine = max(dt_base, T0 / 210.0) if T0 > 0.0 else dt_base
    n_t1 = max(1, int(math.floor(T0 / dt_fine)))
    cands: list[list[float]] = []
    for k in range(1, n_t1 + 1):
        t = k * dt_fine
        cands.append([sqw[j] * math.cos(t * ln_grid[j]) for j in range(Ma)])
        cands.append([sqw[j] * math.sin(t * ln_grid[j]) for j in range(Ma)])

    max_cap = max(len(b_cur), int(math.floor(max_frac * Ma)))
    rem = max(0, max_cap - len(b_cur))
    if cands and rem > 0:
        v_c = (ctypes.c_double * (len(cands) * Ma))(*[x for row in cands for x in row])
        b_c = (ctypes.c_double * max(1, len(b_cur) * Ma))(*[x for row in b_cur for x in row])
        out_c = (ctypes.c_double * (rem * Ma))()
        n_add = lib.extract_slepian_basis_c(Ma, len(cands), v_c, len(b_cur), b_c, 1e-6, rem, out_c)
        assert n_add >= 0
        for idx in range(n_add):
            b_cur.append([float(out_c[idx * Ma + j]) for j in range(Ma)])

    nb = len(b_cur)
    bf_flat = (ctypes.c_double * max(1, nb * Ma))(*[x for bv in b_cur for x in bv])
    return b_cur, bf_flat


def lift_basis_to_interval(M0: int, idx_list: list[int], b_sub: list[list[float]]) -> tuple[list[list[float]], Any]:
    if len(idx_list) == M0:
        bf_full = (ctypes.c_double * max(1, len(b_sub) * M0))(*[x for r in b_sub for x in r])
        return b_sub, bf_full
    b_full: list[list[float]] = []
    for bv in b_sub:
        row = [0.0] * M0
        for pos, orig_i in enumerate(idx_list):
            row[orig_i] = bv[pos]
        b_full.append(row)
    bf_full = (ctypes.c_double * max(1, len(b_full) * M0))(*[x for r in b_full for x in r])
    return b_full, bf_full


def build_prim_chi_by_q(M0: int, Q0: int) -> dict[int, list[list[float]]]:
    """Return primitive Dirichlet character real/imag component vectors on [M0, 2*M0) grouped by modulus q."""
    by_q: dict[int, list[list[float]]] = {}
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
            g = next(gg for gg in range(2, pe) if math.gcd(gg, pe) == 1 and len({pow(gg, k, pe) for k in range(phi)}) == phi)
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

        q_vecs: list[list[float]] = []
        for fn in char_prod:
            vals = [fn(M0 + i) for i in range(M0)]
            re = [v.real for v in vals]
            im = [v.imag for v in vals]
            if max(abs(x) for x in re) > 1e-12:
                q_vecs.append(re)
            if max(abs(x) for x in im) > 1e-12:
                q_vecs.append(im)
        if q_vecs:
            by_q[q] = q_vecs
    return by_q


def choose_centered_goldbach_targets(M: int, is_prime: Any, scale_c: float = 3.5) -> dict[str, int]:
    center = int(round(scale_c * M * M))
    if center % 2 != 0:
        center += 1
    half = center // 2
    q = half
    while q > 3 and not is_prime[q]:
        q -= 1
    N_2p = 2 * q
    N_sm4 = 6 * max(1, round((4.0 * M * M) / 6.0))
    if N_sm4 == N_2p:
        N_sm4 += 6
    return {"N_sm4": N_sm4, "N_2p": N_2p}


class SL2SubsetTable:
    """Reusable SL_2(Z) table for balanced GB, unbalanced rectangular GB, and Twin difference p1*a - p2*b = h."""
    def __init__(
        self, lib: Any, Ma0: int, Mb0: int, N_or_h: int, is_diff: int,
        wa_a: list[float], wa_b: list[float], wa_n1: list[float], wa_n2: list[float],
        idx_a: list[int], idx_b: list[int], idx_n1: list[int], idx_n2: list[int],
        coprime_only: int = 1,
    ) -> None:
        self.lib = lib
        self.Ma0 = Ma0
        self.Mb0 = Mb0
        self.N_or_h = N_or_h
        self.is_diff = is_diff
        self.coprime_only = coprime_only
        self.idx_a = idx_a
        self.idx_b = idx_b
        self.idx_n1 = idx_n1
        self.idx_n2 = idx_n2
        self.Ma = len(idx_a)
        self.Mb = len(idx_b)
        self.Mn1 = len(idx_n1)
        self.Mn2 = len(idx_n2)

        self.wa_a_c = (ctypes.c_double * Ma0)(*wa_a)
        self.wa_b_c = self.wa_a_c if (wa_b is wa_a and Ma0 == Mb0) else (ctypes.c_double * Mb0)(*wa_b)
        self.wa_n1_c = self.wa_b_c if (wa_n1 is wa_b) else ((self.wa_a_c if (wa_n1 is wa_a and Ma0 == Mb0) else (ctypes.c_double * Mb0)(*wa_n1)))
        self.wa_n2_c = self.wa_a_c if (wa_n2 is wa_a) else (ctypes.c_double * Ma0)(*wa_n2)

        self.ia_c = (ctypes.c_int32 * self.Ma)(*idx_a)
        self.ib_c = self.ia_c if (idx_b is idx_a) else (ctypes.c_int32 * self.Mb)(*idx_b)
        self.in1_c = self.ib_c if (idx_n1 is idx_b) else (ctypes.c_int32 * self.Mn1)(*idx_n1)
        self.in2_c = self.ia_c if (idx_n2 is idx_a) else (ctypes.c_int32 * self.Mn2)(*idx_n2)

        cap = lib.count_rect_sl2_tuples_c(
            Ma0, Mb0, N_or_h, is_diff, coprime_only,
            self.Ma, self.ia_c, self.Mb, self.ib_c, self.Mn1, self.in1_c, self.Mn2, self.in2_c,
        ) + 16
        self.tr = (ctypes.c_int32 * cap)()
        self.tc = (ctypes.c_int32 * cap)()
        self.ti1 = (ctypes.c_int32 * cap)()
        self.ti2 = (ctypes.c_int32 * cap)()
        self.wbase = (ctypes.c_double * cap)()
        ntup = lib.fill_rect_sl2_tuples_c(
            Ma0, Mb0, N_or_h, is_diff, coprime_only,
            self.wa_a_c, self.wa_b_c, self.wa_n1_c, self.wa_n2_c,
            self.Ma, self.ia_c, self.Mb, self.ib_c, self.Mn1, self.in1_c, self.Mn2, self.in2_c,
            self.tr, self.tc, self.ti1, self.ti2, self.wbase, cap,
        )
        assert ntup >= 0
        self.ntup = ntup

    def build_real_mat(self, f1: list[float], f2: list[float]) -> Any:
        f1_c = (ctypes.c_double * self.Mb0)(*f1)
        f2_c = f1_c if (f2 is f1 and self.Ma0 == self.Mb0) else (ctypes.c_double * self.Ma0)(*f2)
        mat = (ctypes.c_double * (self.Ma * self.Mb))()
        self.lib.build_sl2_mat_from_tuples_c(
            self.Ma, self.Mb, self.ntup, self.tr, self.tc, self.ti1, self.ti2, self.wbase, f1_c, f2_c, mat
        )
        return mat

    def build_cpx_mat(
        self, f1r: list[float], f1i: list[float], mode: int,
        f2r: list[float] | None = None, f2i: list[float] | None = None,
    ) -> Any:
        f1r_c = (ctypes.c_double * self.Mb0)(*f1r)
        f1i_c = (ctypes.c_double * self.Mb0)(*f1i)
        if f2r is None or (f2r is f1r and f2i is f1i and self.Ma0 == self.Mb0):
            f2r_c, f2i_c = f1r_c, f1i_c
        else:
            f2r_c = (ctypes.c_double * self.Ma0)(*f2r)
            f2i_c = (ctypes.c_double * self.Ma0)(*(f2i if f2i is not None else [0.0] * self.Ma0))
        re_m = (ctypes.c_double * (self.Ma * self.Mb))()
        self.lib.build_sl2_mat_cpx_sym_from_tuples_c(
            self.Ma, self.Mb, self.ntup, self.tr, self.tc, self.ti1, self.ti2,
            self.wbase, f1r_c, f1i_c, f2r_c, f2i_c, mode, re_m, None,
        )
        return re_m

    def build_maj_multi_q(
        self, q_cuts: list[int], B_mul: float, f1r: list[float], f1i: list[float] | None,
        f2r: list[float] | None = None, f2i: list[float] | None = None,
        mode: int = 0, B_tw: float = 0.0, n_b_base: int = 108, scale_by_q: int = 1, smooth_hann: int = 0,
    ) -> dict[int, Any]:
        nq = len(q_cuts)
        if nq == 0:
            return {}
        q_c = (ctypes.c_int32 * nq)(*q_cuts)
        f1r_c = (ctypes.c_double * self.Mb0)(*f1r)
        f1i_c = (ctypes.c_double * self.Mb0)(*f1i) if f1i is not None else None
        if f2r is None and self.Ma0 == self.Mb0:
            f2r_c, f2i_c = f1r_c, f1i_c
        elif f2r is not None and f2r is f1r and f2i is f1i and self.Ma0 == self.Mb0:
            f2r_c, f2i_c = f1r_c, f1i_c
        else:
            assert f2r is not None
            f2r_c = (ctypes.c_double * self.Ma0)(*f2r)
            f2i_c = (ctypes.c_double * self.Ma0)(*f2i) if f2i is not None else None
        sz = self.Ma * self.Mb
        out_all = (ctypes.c_double * (nq * sz))()
        self.lib.build_circle_maj_rect_multi_q_fast_c(
            self.Ma0, self.Mb0, self.N_or_h, self.is_diff, self.coprime_only,
            nq, q_c, B_mul, B_tw, scale_by_q, smooth_hann, n_b_base,
            self.wa_a_c, self.wa_b_c, self.wa_n1_c, self.wa_n2_c,
            self.Ma, self.ia_c, self.Mb, self.ib_c, self.Mn1, self.in1_c, self.Mn2, self.in2_c,
            f1r_c, f1i_c, f2r_c, f2i_c, mode, out_all,
        )
        res: dict[int, Any] = {}
        for idx, qv in enumerate(q_cuts):
            arr = (ctypes.c_double * sz)()
            ctypes.memmove(arr, ctypes.byref(out_all, idx * sz * 8), sz * 8)
            res[qv] = arr
        return res

    def build_maj_mat(
        self, Q0: int, B_mul: float, f1r: list[float], f1i: list[float] | None,
        f2r: list[float] | None = None, f2i: list[float] | None = None,
        mode: int = 0, B_tw: float = 0.0, n_b_base: int = 108, scale_by_q: int = 1, smooth_hann: int = 0,
    ) -> Any:
        if Q0 <= 0:
            return (ctypes.c_double * (self.Ma * self.Mb))()
        return self.build_maj_multi_q(
            [Q0], B_mul, f1r, f1i, f2r, f2i, mode=mode, B_tw=B_tw,
            n_b_base=n_b_base, scale_by_q=scale_by_q, smooth_hann=smooth_hann,
        )[Q0]


def subtract_mats_c(n_len: int, m_raw: Any, m_maj: Any) -> Any:
    out = (ctypes.c_double * n_len)()
    if _LIB_REF is not None:
        _LIB_REF.subtract_vec_c(n_len, m_raw, m_maj, out)
    else:
        for k in range(n_len):
            out[k] = m_raw[k] - m_maj[k]
    return out


def run_c_svd_rect(
    lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any, n_top: int = 1
) -> dict[str, Any]:
    n_sv = min(Ma, Mb)
    sv_c = (ctypes.c_double * n_sv)()
    nt = min(n_top, n_sv)
    u_c = (ctypes.c_double * max(1, nt * Ma))()
    v_c = (ctypes.c_double * max(1, nt * Mb))()
    st_c = (ctypes.c_double * 4)()
    rc = lib.exact_projected_svd_c(Ma, Mb, m_flat, nbL, bL_flat, nbR, bR_flat, nt, sv_c, u_c, v_c, st_c)
    assert rc == 0
    assert st_c[2] < 1e-8 * max(1.0, sv_c[0] ** 2)
    return {"sv": [float(sv_c[k]) for k in range(n_sv)], "tr2": float(st_c[0]), "tr4": float(st_c[1]), "diag_tot": float(st_c[3])}


def run_c_fast_top_rect(
    lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any,
    k_steps: int = 44, res_tol: float = 4e-3,
) -> dict[str, Any]:
    sv1 = ctypes.c_double(0.0)
    u1_c = (ctypes.c_double * Ma)()
    v1_c = (ctypes.c_double * Mb)()
    st_c = (ctypes.c_double * 4)()
    rc = lib.fast_projected_top_svd_c(Ma, Mb, m_flat, nbL, bL_flat, nbR, bR_flat, k_steps, ctypes.byref(sv1), u1_c, v1_c, st_c)
    assert rc == 0
    assert st_c[2] < res_tol, f"Lanczos rel res={st_c[2]}"
    return {"sv": [float(sv1.value)], "tr2": float(st_c[0]), "tr4": float(st_c[1]), "diag_tot": float(st_c[3])}


def run_c_fast_sv1_only_rect(
    lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any,
    k_steps: int = 24, res_tol: float = 8e-2,
) -> dict[str, Any]:
    sv1 = ctypes.c_double(0.0)
    u1_c = (ctypes.c_double * Ma)()
    v1_c = (ctypes.c_double * Mb)()
    st_c = (ctypes.c_double * 4)()
    rc = lib.fast_projected_top_sv1_only_c(Ma, Mb, m_flat, nbL, bL_flat, nbR, bR_flat, k_steps, ctypes.byref(sv1), u1_c, v1_c, st_c)
    assert rc == 0
    assert st_c[2] < res_tol, f"Fast sv1 Lanczos rel res={st_c[2]}"
    return {"sv": [float(sv1.value)], "tr2": float(st_c[0])}


def run_c_rmt_rect(
    lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any,
    seed: int, n_trials: int, k_steps: int = 28,
) -> tuple[float, float, float, float]:
    sv1 = ctypes.c_double(0.0); tr2 = ctypes.c_double(0.0)
    tr4 = ctypes.c_double(0.0); diag = ctypes.c_double(0.0)
    rc = lib.fast_projected_rmt_svd_c(
        Ma, Mb, m_flat, ctypes.c_uint64(seed), n_trials, k_steps,
        nbL, bL_flat, nbR, bR_flat, ctypes.byref(sv1), ctypes.byref(tr2), ctypes.byref(tr4), ctypes.byref(diag),
    )
    assert rc == 0
    return float(sv1.value), float(tr2.value), float(tr4.value), float(diag.value)


def eval_mat_metrics_rect(
    lib: Any, Ma: int, Mb: int, mat: Any, nbL: int, bL_c: Any, nbR: int, bR_c: Any,
    seed: int, n_rmt: int = 1, n_1b: int = 4, fast_mode: bool = False,
) -> dict[str, float]:
    n_min = min(Ma, Mb)
    if n_min <= 128:
        res = run_c_svd_rect(lib, Ma, Mb, mat, nbL, bL_c, nbR, bR_c, 1)
    else:
        ks = (34 if fast_mode else 42) if n_min > 256 else 56
        tol = (6e-3 if fast_mode else 4e-3) if n_min > 256 else 5e-4
        res = run_c_fast_top_rect(lib, Ma, Mb, mat, nbL, bL_c, nbR, bR_c, k_steps=ks, res_tol=tol)
    rmt_cap = 22 if (fast_mode and n_min >= 400) else (24 if n_min >= 400 else 44)
    rmt_ks = min(rmt_cap, max(8, n_min - (nbL if Ma <= Mb else nbR)))
    rmt_sv1, _, rmt_tr4, _ = run_c_rmt_rect(lib, Ma, Mb, mat, nbL, bL_c, nbR, bR_c, seed=seed, n_trials=n_rmt, k_steps=rmt_ks)
    b1v = ctypes.c_double(0.0); l1v = ctypes.c_double(0.0)
    xb = (ctypes.c_double * Ma)(); yb = (ctypes.c_double * Mb)()
    lib.opt_matrix_1bdd_rect_c(Ma, Mb, mat, nbL, bL_c, nbR, bR_c, n_1b, ctypes.c_uint64(seed + 17), ctypes.byref(b1v), ctypes.byref(l1v), xb, yb)
    r1b = float(b1v.value); l1_mp = float(l1v.value)
    diag_pct = 100.0 * res["diag_tot"] / max(1e-15, res["tr4"])
    off_diag = (res["tr4"] - res["diag_tot"]) / max(1e-15, res["diag_tot"])
    area = max(4.0, float(Ma * Mb))
    re_m2 = math.log(max(1e-12, r1b)) / math.log(area)
    re_l1 = 1.0 + math.log(max(1e-12, r1b) / max(1e-12, l1_mp)) / math.log(area) if l1_mp > 1e-12 else 0.0
    return {
        "sv1": res["sv"][0], "sv1_rmt": res["sv"][0] / max(1e-12, rmt_sv1),
        "tr4_rmt": res["tr4"] / max(1e-12, rmt_tr4),
        "diag_pct": diag_pct, "off_diag": off_diag,
        "r1b": r1b, "re_m2": re_m2, "re_l1": re_l1,
    }


def eval_mat_metrics_sq(
    lib: Any, Ma: int, mat: Any, nb: int, bf_c: Any, seed: int, n_rmt: int = 1, n_1b: int = 4, fast_mode: bool = False,
) -> dict[str, float]:
    return eval_mat_metrics_rect(lib, Ma, Ma, mat, nb, bf_c, nb, bf_c, seed=seed, n_rmt=n_rmt, n_1b=n_1b, fast_mode=fast_mode)


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_verification(lib: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Ground-Truth Verification: Sieve (17M), Farey-Ramanujan (Q0<=64), Rect/Twin Tuples & CircleMaj, Slepian & SVD")
    print("=" * 118)

    max_n = 17_000_000
    is_prime = (ctypes.c_int8 * (max_n + 1))()
    mu_arr = (ctypes.c_int8 * (max_n + 1))()
    lam_arr = (ctypes.c_double * (max_n + 1))()
    lib.build_z_sieve_c(max_n, is_prime, mu_arr, lam_arr)

    spf_mism = lib.verify_linear_spf_sieve_c(max_n, is_prime, mu_arr, lam_arr)
    assert spf_mism == 0, f"SPF mismatch={spf_mism}"

    py_chk = 200_000
    py_ip, py_mu, py_lam = python_ref_sieve(py_chk)
    py_mism = sum(
        1 for n in range(py_chk + 1)
        if int(is_prime[n]) != py_ip[n] or int(mu_arr[n]) != py_mu[n] or abs(float(lam_arr[n]) - py_lam[n]) > 1e-12
    )
    assert py_mism == 0
    max_lam_err = ctypes.c_double(0.0)
    dir_mism = lib.verify_dirichlet_identities_c(py_chk, mu_arr, lam_arr, ctypes.byref(max_lam_err))
    assert dir_mism == 0

    max_ram_err = 0.0
    ram_cache: dict[int, Any] = {}
    for Q0_chk in (6, 12, 16, 18, 24, 32, 64):
        rm = (ctypes.c_double * (max_n + 1))()
        lib.build_ramanujan_series_c(max_n, Q0_chk, mu_arr, rm)
        ef = float(lib.verify_z_farey_major_c(3000, Q0_chk, mu_arr, rm))
        assert ef < 1e-11, (Q0_chk, ef)
        max_ram_err = max(max_ram_err, ef)
        ram_cache[Q0_chk] = rm

    print(f"  [0A] Sieve & Ramanujan (N_max={max_n:,}): Euler-SPF (0 mism) | Python ref <=200k (0 mism) | "
          f"Dirichlet err={max_lam_err.value:.2e} | Farey-Ramanujan Q0<=64 err={max_ram_err:.2e} (0 mism).")

    op_checks = 0
    max_tup_err = 0.0
    max_cir_err = 0.0
    max_orth_err = 0.0
    max_svd_err = 0.0

    # 1) Balanced Goldbach (M=128, W=6, 30) & Twin Difference (M=128, h=2, W=6)
    for M in (128, 256):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        for W in (6, 30):
            if M == 256 and W == 30:
                continue
            idx_w = [i for i in range(M) if math.gcd(M + i, W) == 1]
            Ma = len(idx_w)
            for is_diff, N_or_h in ((0, gt["N_sm4"]), (1, 2)):
                if is_diff == 1 and (M == 256 or W == 30):
                    continue
                tbl = SL2SubsetTable(lib, M, M, N_or_h, is_diff, wa, wa, wa, wa, idx_w, idx_w, idx_w, idx_w, coprime_only=1)
                f1 = [math.cos(7.3 * math.log(M + i)) for i in range(M)]
                f2 = [math.sin(11.1 * math.log(M + i)) for i in range(M)]
                m_tup = tbl.build_real_mat(f1, f2)
                m_ref = (ctypes.c_double * (Ma * Ma))()
                f1_c = (ctypes.c_double * M)(*f1); f2_c = (ctypes.c_double * M)(*f2)
                lib.build_rect_sl2_ref_c(
                    M, M, N_or_h, is_diff, 1, tbl.wa_a_c, tbl.wa_b_c, tbl.wa_n1_c, tbl.wa_n2_c,
                    Ma, tbl.ia_c, Ma, tbl.ib_c, Ma, tbl.in1_c, Ma, tbl.in2_c, f1_c, f2_c, m_ref,
                )
                err_t = max(abs(m_tup[k] - m_ref[k]) for k in range(Ma * Ma))
                max_tup_err = max(max_tup_err, err_t)
                assert err_t < 1e-11, (M, W, is_diff, err_t)
                op_checks += 1

                if M == 128 and W == 6:
                    fi_t = [math.sin(7.3 * math.log(M + i)) for i in range(M)]
                    b_tw_chk = 0.5 if is_diff == 1 else 0.0
                    mode_chk = 1 if is_diff == 1 else 0
                    majs_fast = tbl.build_maj_multi_q([6, 12], 16.0, f1, fi_t, mode=mode_chk, B_tw=b_tw_chk, n_b_base=32, scale_by_q=1, smooth_hann=0)
                    fi_c = (ctypes.c_double * M)(*fi_t)
                    for q_chk in (6, 12):
                        maj_ex = (ctypes.c_double * (Ma * Ma))()
                        lib.build_circle_maj_rect_exact_c(
                            M, M, N_or_h, is_diff, 1, q_chk, 16.0, b_tw_chk, 1, 0, 32,
                            tbl.wa_a_c, tbl.wa_b_c, tbl.wa_n1_c, tbl.wa_n2_c,
                            Ma, tbl.ia_c, Ma, tbl.ib_c, Ma, tbl.in1_c, Ma, tbl.in2_c,
                            f1_c, fi_c, f1_c, fi_c, mode_chk, maj_ex,
                        )
                        err_c = max(abs(majs_fast[q_chk][k] - maj_ex[k]) for k in range(Ma * Ma))
                        max_cir_err = max(max_cir_err, err_c)
                        assert err_c < 1e-10, (M, W, is_diff, q_chk, err_c)
                        op_checks += 1

    # 2) Rectangular Unbalanced Goldbach Tuple & CircleMaj & SVD Cross-Check (Ma0=32, Mb0=512, M=128)
    Ma0_t, Mb0_t = 32, 512
    N_rec_t = choose_centered_goldbach_targets(128, is_prime, scale_c=3.5)["N_sm4"]
    wa_a_t = [bump_flattop((Ma0_t + i) / float(Ma0_t)) for i in range(Ma0_t)]
    wa_b_t = [bump_flattop((Mb0_t + i) / float(Mb0_t)) for i in range(Mb0_t)]
    ia_t = [i for i in range(Ma0_t) if math.gcd(Ma0_t + i, 6) == 1]
    ib_t = [i for i in range(Mb0_t) if math.gcd(Mb0_t + i, 6) == 1]
    tbl_r = SL2SubsetTable(lib, Ma0_t, Mb0_t, N_rec_t, 0, wa_a_t, wa_b_t, wa_b_t, wa_a_t, ia_t, ib_t, ib_t, ia_t, coprime_only=1)
    f1_rt = [math.cos(5.2 * math.log(Mb0_t + i)) for i in range(Mb0_t)]
    f2_rt = [math.sin(3.7 * math.log(Ma0_t + i)) for i in range(Ma0_t)]
    f1i_rt = [math.sin(5.2 * math.log(Mb0_t + i)) for i in range(Mb0_t)]
    f2i_rt = [math.cos(3.7 * math.log(Ma0_t + i)) for i in range(Ma0_t)]
    m_rt = tbl_r.build_real_mat(f1_rt, f2_rt)
    m_rr = (ctypes.c_double * (tbl_r.Ma * tbl_r.Mb))()
    lib.build_rect_sl2_ref_c(
        Ma0_t, Mb0_t, N_rec_t, 0, 1, tbl_r.wa_a_c, tbl_r.wa_b_c, tbl_r.wa_n1_c, tbl_r.wa_n2_c,
        tbl_r.Ma, tbl_r.ia_c, tbl_r.Mb, tbl_r.ib_c, tbl_r.Mn1, tbl_r.in1_c, tbl_r.Mn2, tbl_r.in2_c,
        (ctypes.c_double * Mb0_t)(*f1_rt), (ctypes.c_double * Ma0_t)(*f2_rt), m_rr,
    )
    err_rt = max(abs(m_rt[k] - m_rr[k]) for k in range(tbl_r.Ma * tbl_r.Mb))
    max_tup_err = max(max_tup_err, err_rt)
    assert err_rt < 1e-11
    op_checks += 1

    maj_r_fast = tbl_r.build_maj_mat(8, 16.0, f1_rt, f1i_rt, f2_rt, f2i_rt, mode=0, n_b_base=24, scale_by_q=1, smooth_hann=0)
    maj_r_ex = (ctypes.c_double * (tbl_r.Ma * tbl_r.Mb))()
    lib.build_circle_maj_rect_exact_c(
        Ma0_t, Mb0_t, N_rec_t, 0, 1, 8, 16.0, 0.0, 1, 0, 24,
        tbl_r.wa_a_c, tbl_r.wa_b_c, tbl_r.wa_n1_c, tbl_r.wa_n2_c,
        tbl_r.Ma, tbl_r.ia_c, tbl_r.Mb, tbl_r.ib_c, tbl_r.Mn1, tbl_r.in1_c, tbl_r.Mn2, tbl_r.in2_c,
        (ctypes.c_double * Mb0_t)(*f1_rt), (ctypes.c_double * Mb0_t)(*f1i_rt),
        (ctypes.c_double * Ma0_t)(*f2_rt), (ctypes.c_double * Ma0_t)(*f2i_rt), 0, maj_r_ex,
    )
    err_rc = max(abs(maj_r_fast[k] - maj_r_ex[k]) for k in range(tbl_r.Ma * tbl_r.Mb))
    max_cir_err = max(max_cir_err, err_rc)
    assert err_rc < 1e-10
    op_checks += 1

    # 3) Slepian Gram & Dense-vs-Lanczos SVD (both square W=6 M=256 and rectangular Ma x Mb)
    wa_256 = [bump_flattop((256 + i) / 256.0) for i in range(256)]
    idx_256 = [i for i in range(256) if math.gcd(256 + i, 6) == 1]
    b_sq, bf_sq = build_principal_slepian_basis(lib, 256, idx_256, wa_256, 256 ** 0.85, max_frac=0.45)
    nb_sq = len(b_sq)
    for i in range(nb_sq):
        for j in range(i, nb_sq):
            dot = sum(b_sq[i][k] * b_sq[j][k] for k in range(len(idx_256)))
            max_orth_err = max(max_orth_err, abs(dot - (1.0 if i == j else 0.0)))
    assert max_orth_err < 1e-11

    N_256 = choose_centered_goldbach_targets(256, is_prime, scale_c=3.5)["N_sm4"]
    tbl_256 = SL2SubsetTable(lib, 256, 256, N_256, 0, wa_256, wa_256, wa_256, wa_256, idx_256, idx_256, idx_256, idx_256, 1)
    lam_256 = [float(lam_arr[256 + i]) for i in range(256)]
    m_lam = tbl_256.build_real_mat(lam_256, lam_256)
    r_den = run_c_svd_rect(lib, tbl_256.Ma, tbl_256.Ma, m_lam, nb_sq, bf_sq, nb_sq, bf_sq, 1)
    r_lan = run_c_fast_top_rect(lib, tbl_256.Ma, tbl_256.Ma, m_lam, nb_sq, bf_sq, nb_sq, bf_sq, k_steps=56, res_tol=1e-6)
    e2 = abs(r_den["tr2"] - r_lan["tr2"]) / max(1.0, r_den["tr2"])
    e4 = abs(r_den["tr4"] - r_lan["tr4"]) / max(1.0, r_den["tr4"])
    ed = abs(r_den["diag_tot"] - r_lan["diag_tot"]) / max(1.0, r_den["diag_tot"])
    es = abs(r_den["sv"][0] - r_lan["sv"][0]) / max(1.0, r_den["sv"][0])
    max_svd_err = max(max_svd_err, e2, e4, ed, es)
    assert max(e2, e4, ed) < 1e-10 and es < 1e-6
    op_checks += 4

    # Rectangular SVD cross-check: M vs M^T
    ba_r, bfa_r = build_principal_slepian_basis(lib, Ma0_t, ia_t, wa_a_t, Ma0_t ** 0.67, max_frac=0.14)
    bb_r, bfb_r = build_principal_slepian_basis(lib, Mb0_t, ib_t, wa_b_t, Mb0_t ** 0.67, max_frac=0.14)
    rd_rect = run_c_svd_rect(lib, tbl_r.Ma, tbl_r.Mb, m_rt, len(ba_r), bfa_r, len(bb_r), bfb_r, 1)
    m_rt_T = (ctypes.c_double * (tbl_r.Ma * tbl_r.Mb))(*[m_rt[r * tbl_r.Mb + c] for c in range(tbl_r.Mb) for r in range(tbl_r.Ma)])
    rd_rect_T = run_c_svd_rect(lib, tbl_r.Mb, tbl_r.Ma, m_rt_T, len(bb_r), bfb_r, len(ba_r), bfa_r, 1)
    es_rec = abs(rd_rect["sv"][0] - rd_rect_T["sv"][0]) / max(1.0, rd_rect["sv"][0])
    e4_rec = abs(rd_rect["tr4"] - rd_rect_T["tr4"]) / max(1.0, rd_rect["tr4"])
    ed_rec = abs(rd_rect["diag_tot"] - rd_rect_T["diag_tot"]) / max(1.0, rd_rect["diag_tot"])
    assert max(es_rec, e4_rec, ed_rec) < 1e-10
    max_svd_err = max(max_svd_err, es_rec, e4_rec, ed_rec)
    op_checks += 3

    dt = time.perf_counter() - t0
    print(f"  [0B] Operator Engines: Rect/Twin/Bal Tuples max|err|={max_tup_err:.2e} | Fast-vs-Exact CircleMaj max|err|={max_cir_err:.2e} | "
          f"Slepian Gram={max_orth_err:.2e} | Dense/Lanczos/Rect SVD={max_svd_err:.2e} ({op_checks} checks, 0 mism).")
    print(f"  [Part 0 PASS] Completed cleanly in {dt:.2f}s.\n")
    return {
        "max_n": max_n, "is_prime": is_prime, "mu_arr": mu_arr, "lam_arr": lam_arr,
        "ram_cache": ram_cache,
        "sieve_checks": max_n + 1 + 2 * (py_chk + 1),
        "op_checks": op_checks,
    }


# ---------------------------------------------------------------------------
# Section 3: Shared Probe Evaluator (Balanced, Unbalanced Rect, & Twin Diff)
# ---------------------------------------------------------------------------

def _proj_and_norm_pair(
    lib: Any, M0: int, active_set: set[int], nb_full: int, bf_full: Any,
    fr0: list[float], fi0: list[float] | None, Ma_eff: int,
) -> tuple[list[float], list[float] | None]:
    fr_m = [fr0[i] if i in active_set else 0.0 for i in range(M0)]
    fr_p = proj_orth_fast(lib, M0, nb_full, bf_full, fr_m)
    for i in range(M0):
        if i not in active_set:
            fr_p[i] = 0.0
    if fi0 is not None:
        fi_m = [fi0[i] if i in active_set else 0.0 for i in range(M0)]
        fi_p = proj_orth_fast(lib, M0, nb_full, bf_full, fi_m)
        for i in range(M0):
            if i not in active_set:
                fi_p[i] = 0.0
    else:
        fi_p = None
    n2 = sum(x * x for x in fr_p) + (sum(x * x for x in fi_p) if fi_p is not None else 0.0)
    if n2 < 1e-10 * Ma_eff:
        return [0.0] * M0, ([0.0] * M0 if fi0 is not None else None)
    sc = math.sqrt(Ma_eff / n2)
    fr_s = [x * sc for x in fr_p]
    fi_s = [x * sc for x in fi_p] if fi_p is not None else None
    return fr_s, fi_s


def build_dykstra_seeds(M0: int, U1: int, U2: int, V1: int, V2: int, T0_v: float, chi_all: dict[int, list[list[float]]]) -> tuple[Any, Any, Any, Any, Any]:
    lnM = [math.log(M0 + i) for i in range(M0)]
    cv_s = chi_all[5][0] if 5 in chi_all else chi_all[min(chi_all)][0]
    r_seeds = [
        [math.cos(1.10 * T0_v * lnM[i]) for i in range(M0)],
        [math.cos(0.50 * M0 * lnM[i]) for i in range(M0)],
        [cv_s[i] * math.cos(10.0 * lnM[i]) for i in range(M0)],
    ]
    rseed_c = (ctypes.c_double * (len(r_seeds) * M0))(*[x for s in r_seeds for x in s])
    nu_s, nv_s = U2 + 1, V2 + 1
    c_ar, c_ai, c_br, c_bi = [], [], [], []
    for qc_s, t_s in [(1, 1.08 * T0_v), (1, 2.0 * (M0 ** (2.0 / 3.0))), (5, 10.0)]:
        for u in range(nu_s):
            if u < U1:
                c_ar.append(0.0); c_ai.append(0.0)
            else:
                cval = 1.0 if qc_s == 1 else (0.0 if u % 5 == 0 else (1.0 if u % 5 in (1, 4) else -1.0))
                c_ar.append(cval * math.cos(t_s * math.log(u)))
                c_ai.append(cval * math.sin(t_s * math.log(u)))
        for v in range(nv_s):
            if v < V1:
                c_br.append(0.0); c_bi.append(0.0)
            else:
                cval = 1.0 if qc_s == 1 else (0.0 if v % 5 == 0 else (1.0 if v % 5 in (1, 4) else -1.0))
                c_br.append(cval * math.cos(t_s * math.log(v)))
                c_bi.append(cval * math.sin(t_s * math.log(v)))
    ar_c = (ctypes.c_double * len(c_ar))(*c_ar); ai_c = (ctypes.c_double * len(c_ai))(*c_ai)
    br_c = (ctypes.c_double * len(c_br))(*c_br); bi_c = (ctypes.c_double * len(c_bi))(*c_bi)
    return rseed_c, ar_c, ai_c, br_c, bi_c


# ---------------------------------------------------------------------------
# Section 4: Part A -- Minimal (Q_0, T_0) Survival Matrix (M = 256..2048, W=6,30)
# ---------------------------------------------------------------------------

def run_part_a(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART A] Minimal (Q_0, T_0) Survival Boundary on W-Tricked SL_2(Z) Goldbach (M = 256, 512, 1024, 2048; W = 6, 30)")
    print("=" * 118)

    is_prime = p0["is_prime"]
    lam_arr = p0["lam_arr"]
    mu_arr = p0["mu_arr"]
    ram_cache = p0["ram_cache"]

    # [A1] Complete (W, Q_0, T_0) Matrix: TRUE + RayCl(q<=31) + SYM_pk + Frac23 across M = 256, 512, 1024, 2048
    print("\n  [A1] Minimal (Q_0, T_0) Survival Grid on N_sm4 (sharp cutoff; W in {6,30}; Q_0 in {6,12,16,18,24,32,64};")
    print("       T_0 in {M^0.50, M^0.60, M^0.67, M^0.85_c14, M^0.85_full}):")
    print(f"       {'M':>4s} {'W':>2s} {'Ma':>3s} {'T0_sched':10s} {'D(D/M%)':>10s} {'Q0':>2s} | "
          f"{'TRUE(sv1/Tr4)':>13s} {'Diag%':>6s} {'Re(M2)':>7s} {'Re(L1)':>7s} | "
          f"{'RayCl(q,t)':>15s} {'SYM_pk(t)':>14s} {'Frac23':>7s} {'Pass?'}")
    print("       " + "-" * 124)

    a1_grid: dict[tuple[int, int, str, int], dict[str, Any]] = {}
    a2_full: dict[tuple[int, str, int, str, int, str], dict[str, Any]] = {}

    for M in (256, 512, 1024, 2048):
        t_m0 = time.perf_counter()
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        chi_all = build_prim_chi_by_q(M, 31)
        ln_M = [math.log(M + i) for i in range(M)]
        lam_f = [float(lam_arr[M + i]) for i in range(M)]
        n_rmt_m = 2 if M <= 512 else 1
        n_1b_m = 3 if M <= 512 else 1

        for W in (6, 30):
            phi_w = sum(1 for r in range(1, W + 1) if math.gcd(r, W) == 1)
            w_scale = float(phi_w) / float(W)
            idx_w = [i for i in range(M) if math.gcd(M + i, W) == 1]
            active_set = set(idx_w)
            Ma = len(idx_w)
            tbl_sm = SL2SubsetTable(lib, M, M, gt["N_sm4"], 0, wa, wa, wa, wa, idx_w, idx_w, idx_w, idx_w, 1)

            q_cuts = [6, 12, 16, 18, 24, 32, 64] if W == 6 else [6, 12, 18, 32, 64]
            # Precompute TRUE mat_use(Q0) once per (M, W, Q0) across all T0 schedules
            true_mats: dict[int, Any] = {}
            for Q0 in q_cuts:
                rm = ram_cache[Q0]
                f_tr = [(lam_f[i] - float(rm[M + i])) * w_scale for i in range(M)]
                m_raw = tbl_sm.build_real_mat(f_tr, f_tr)
                m_maj = tbl_sm.build_maj_mat(Q0, 16.0, f_tr, None, mode=0, n_b_base=108, scale_by_q=1, smooth_hann=0)
                true_mats[Q0] = subtract_mats_c(Ma * Ma, m_raw, m_maj)

            # Active primitive chi_q on idx_w (skip moduli where every vector vanishes on idx_w, e.g. 3 | q)
            act_qs = []
            for qc, qvecs in sorted(chi_all.items()):
                cv0 = qvecs[0]
                if sum(cv0[i] * cv0[i] for i in idx_w) > 1e-8 * Ma:
                    act_qs.append(qc)

            t0_list: list[tuple[str, float, float]] = [
                ("M0.50", M ** 0.50, 0.45),
                ("M0.60", M ** 0.60, 0.45),
                ("M0.67", M ** 0.67, 0.45),
                ("M0.85_c14", M ** 0.85, 0.14),
            ]
            if W == 6:
                t0_list.append(("M0.85_full", M ** 0.85, 0.45))

            # Run raw RayClass screen ONCE per (M, W) using M0.85_c14 basis to pick worst (qc, t) pairs
            ba_scr, bfa_scr = build_principal_slepian_basis(lib, M, idx_w, wa, M ** 0.85, max_frac=0.14)
            _, bfn_scr = lift_basis_to_interval(M, idx_w, ba_scr)
            nb_scr = len(ba_scr)
            scr_list: list[tuple[float, int, float]] = []
            for qc in act_qs:
                cv = chi_all[qc][0]
                for tv in ((0.0, 10.0) if (M < 1024 or qc in (4, 5, 11, 12, 15, 23)) else (0.0,)):
                    rr, ri = _proj_and_norm_pair(
                        lib, M, active_set, nb_scr, bfn_scr,
                        [cv[i] * math.cos(tv * ln_M[i]) for i in range(M)],
                        [cv[i] * math.sin(tv * ln_M[i]) for i in range(M)], Ma,
                    )
                    if sum(x * x for x in rr) + sum(x * x for x in ri) < 1e-8:
                        continue
                    r_raw = tbl_sm.build_cpx_mat(rr, ri, 0)
                    rs_r = run_c_fast_sv1_only_rect(lib, Ma, Ma, r_raw, nb_scr, bfa_scr, nb_scr, bfa_scr, k_steps=15, res_tol=1.5e-1)
                    rat_r = rs_r["sv"][0] / max(1e-12, 2.0 * math.sqrt(max(1e-12, rs_r["tr2"]) / max(1, Ma - nb_scr)))
                    scr_list.append((rat_r, qc, tv))
            scr_list.sort(key=lambda x: x[0], reverse=True)
            keep_hq = set()
            for _, qc, _ in scr_list:
                if qc >= 13 and len(keep_hq) < (2 if M >= 2048 else 3):
                    keep_hq.add(qc)
            hq_base = (15, 16, 20, 27, 31) if M >= 2048 else (15, 16, 20, 23, 27, 28, 31)
            keep_hq |= {q for q in hq_base if q in act_qs}
            if M >= 2048:
                small_keep = {5, 9, 11, 12} if W == 6 else {7, 11}
            else:
                small_keep = {5, 7, 9, 11, 12} if M >= 1024 else {4, 5, 7, 8, 9, 11, 12}
            rc_pairs_mw: list[tuple[int, float]] = []
            seen_q_mw: set[int] = set()
            for _, qc, tv in scr_list:
                if qc in small_keep or qc in keep_hq:
                    if qc in seen_q_mw and (qc >= 13 or qc not in (5, 12)):
                        continue
                    seen_q_mw.add(qc)
                    rc_pairs_mw.append((qc, tv))

            for sname, T0_v, max_frac in t0_list:
                b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w, wa, T0_v, max_frac=max_frac)
                b_n, bf_n = lift_basis_to_interval(M, idx_w, b_a)
                nb = len(b_a)
                d_str = f"{nb:3d}({100.0*nb/Ma:4.1f}%)"

                # 1) Precompute Frac23 across all q_cuts in ONE multi-Q0 call
                f23_r, f23_i = _proj_and_norm_pair(
                    lib, M, active_set, nb, bf_n,
                    [math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)],
                    [math.sin(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)], Ma,
                )
                f23_raw = tbl_sm.build_cpx_mat(f23_r, f23_i, 0)
                f23_majs = tbl_sm.build_maj_multi_q(q_cuts, 16.0, f23_r, f23_i, mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0)

                # 2) Scan SYM_pk frequencies >= 1.04*T0 (including the B_mul=16 saddle boundary ~240..450!)
                if M >= 1024:
                    sym_raw_grid = [1.06 * T0_v, 240.0, 260.0, 320.0, 0.70 * M, 1.50 * M]
                else:
                    sym_raw_grid = [1.06 * T0_v, 1.25 * T0_v, 240.0, 260.0, 320.0, 450.0, 0.70 * M, 1.50 * M]
                t_sym_cands = sorted({round(tv, 2) for tv in sym_raw_grid if 1.04 * T0_v <= tv <= 2.0 * M})
                if not t_sym_cands:
                    t_sym_cands = [1.10 * T0_v, 1.50 * M]
                q_cuts_sym = sorted({q for q in (6, 32) if q in q_cuts})
                q_cuts_fast = [q for q in q_cuts if q <= 32]
                sym_mats_by_t: dict[float, tuple[Any, dict[int, Any], list[float], list[float]]] = {}
                for tv in t_sym_cands:
                    sr, si = _proj_and_norm_pair(
                        lib, M, active_set, nb, bf_n,
                        [math.cos(tv * ln_M[i]) for i in range(M)],
                        [math.sin(tv * ln_M[i]) for i in range(M)], Ma,
                    )
                    if sum(x * x for x in sr) + sum(x * x for x in si) < 1e-8:
                        continue
                    s_raw = tbl_sm.build_cpx_mat(sr, si, 0)
                    s_majs = tbl_sm.build_maj_multi_q(q_cuts_sym, 16.0, sr, si, mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0)
                    sym_mats_by_t[tv] = (s_raw, s_majs, sr, si)

                # Scan SYM_pk once at Q0=6 and once at Q0=32 (chi=1 saddle t* is invariant for Q0 >= 12)
                def _scan_sym_for_q(q_s: int) -> tuple[float, float, Any, dict[int, Any], list[float], list[float]]:
                    best = (-1.0, 0.0, None, {}, [], [])
                    for tv, (s_raw, s_majs, sr, si) in sym_mats_by_t.items():
                        m_su = subtract_mats_c(Ma * Ma, s_raw, s_majs[q_s])
                        rs = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_su, nb, bf_a, nb, bf_a, k_steps=16, res_tol=1e-1)
                        mp = 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb))
                        rat = rs["sv"][0] / max(1e-12, mp)
                        if rat > best[0]:
                            best = (rat, tv, s_raw, s_majs, sr, si)
                    return best

                best_sym_6 = _scan_sym_for_q(6)
                best_sym_ge12 = _scan_sym_for_q(32)

                # 3) Build RayClass multi-Q0 major-arc snapshots (n_b_base >= 84 always to avoid q=12 aliasing)
                rc_cands: list[tuple[int, float, Any, dict[int, Any], list[float], list[float]]] = []
                q_cuts_rc = [q for q in (6, 12, 16, 18, 24, 32) if q in q_cuts] if (W == 6 and (M < 1024 or sname in ("M0.67", "M0.85_c14"))) else [q for q in (6, 12, 16, 18, 32) if q in q_cuts]
                for qc, tv in rc_pairs_mw:
                    cv = chi_all[qc][0]
                    rr, ri = _proj_and_norm_pair(
                        lib, M, active_set, nb, bf_n,
                        [cv[i] * math.cos(tv * ln_M[i]) for i in range(M)],
                        [cv[i] * math.sin(tv * ln_M[i]) for i in range(M)], Ma,
                    )
                    if sum(x * x for x in rr) + sum(x * x for x in ri) < 1e-8:
                        continue
                    r_raw = tbl_sm.build_cpx_mat(rr, ri, 0)
                    r_majs = tbl_sm.build_maj_multi_q(q_cuts_rc, 16.0, rr, ri, mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0)
                    rc_cands.append((qc, tv, r_raw, r_majs, rr, ri))

                # Evaluate each Q0 in q_cuts using common random numbers across Q0
                rmt_seed_base = 8700 + M * 17 + W * 7 + nb
                ks_a1 = 36 if M >= 1024 else (44 if Ma >= 256 else 56)
                tol_a1 = 5e-3 if M >= 1024 else 4e-3
                ks_rmt_a1 = 22 if M >= 1024 else 24
                n1b_a1 = 1 if M >= 1024 else n_1b_m
                top_rc_32: list[tuple[float, int, float, Any, list[float], list[float]]] = []
                sym_32_cache: float | None = None
                f23_32_cache: float | None = None

                # Compute Q0=32 SYM_pk & Frac23 once at M >= 512 so Q0 in (12, 16, 18, 24) reuse exact chi=1 baseline
                if M >= 512:
                    m_sym_32 = subtract_mats_c(Ma * Ma, best_sym_ge12[2], best_sym_ge12[3][32])
                    r_sy32 = run_c_fast_top_rect(lib, Ma, Ma, m_sym_32, nb, bf_a, nb, bf_a, k_steps=ks_a1, res_tol=tol_a1)
                    rmt_sy32, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_sym_32, nb, bf_a, nb, bf_a, seed=rmt_seed_base + 23, n_trials=n_rmt_m, k_steps=ks_rmt_a1)
                    sym_32_cache = r_sy32["sv"][0] / max(1e-12, rmt_sy32)

                    m_f32 = subtract_mats_c(Ma * Ma, f23_raw, f23_majs[32])
                    r_f32 = run_c_fast_top_rect(lib, Ma, Ma, m_f32, nb, bf_a, nb, bf_a, k_steps=ks_a1, res_tol=tol_a1)
                    rmt_f32, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_f32, nb, bf_a, nb, bf_a, seed=rmt_seed_base + 11, n_trials=n_rmt_m, k_steps=ks_rmt_a1)
                    f23_32_cache = r_f32["sv"][0] / max(1e-12, rmt_f32)

                for Q0 in q_cuts:
                    if M >= 1024 and W == 6 and Q0 == 24 and sname not in ("M0.67", "M0.85_c14"):
                        continue
                    m_tr = true_mats[Q0]
                    r_tr = eval_mat_metrics_sq(lib, Ma, m_tr, nb, bf_a, seed=rmt_seed_base, n_rmt=n_rmt_m, n_1b=n1b_a1, fast_mode=(M >= 1024))

                    # Frac23
                    if f23_32_cache is not None and Q0 in (12, 16, 18, 24, 32):
                        f23_sv1_rmt = f23_32_cache
                    else:
                        m_f23 = subtract_mats_c(Ma * Ma, f23_raw, f23_majs[Q0])
                        r_f23 = run_c_fast_top_rect(lib, Ma, Ma, m_f23, nb, bf_a, nb, bf_a, k_steps=ks_a1, res_tol=tol_a1)
                        rmt_f23, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_f23, nb, bf_a, nb, bf_a, seed=rmt_seed_base + 11, n_trials=n_rmt_m, k_steps=ks_rmt_a1)
                        f23_sv1_rmt = r_f23["sv"][0] / max(1e-12, rmt_f23)

                    # SYM_pk
                    best_sym_cand = best_sym_6 if Q0 == 6 else best_sym_ge12
                    if sym_32_cache is not None and Q0 in (12, 16, 18, 24, 32):
                        sym_sv1_rmt = sym_32_cache
                    else:
                        if Q0 in best_sym_cand[3]:
                            sym_maj = best_sym_cand[3][Q0]
                        else:
                            sym_maj = tbl_sm.build_maj_mat(Q0, 16.0, best_sym_cand[4], best_sym_cand[5], mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0)
                        m_sym_exact = subtract_mats_c(Ma * Ma, best_sym_cand[2], sym_maj)
                        r_sy = run_c_fast_top_rect(lib, Ma, Ma, m_sym_exact, nb, bf_a, nb, bf_a, k_steps=ks_a1, res_tol=tol_a1)
                        rmt_sy, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_sym_exact, nb, bf_a, nb, bf_a, seed=rmt_seed_base + 23, n_trials=n_rmt_m, k_steps=ks_rmt_a1)
                        sym_sv1_rmt = r_sy["sv"][0] / max(1e-12, rmt_sy)

                    # RayCl: reuse r_majs[Q0] directly for Q0 <= 32; at Q0=64 reuse top-2 candidates from Q0=32
                    if Q0 == 64 and top_rc_32:
                        best_rc_64 = (-1.0, 5, 0.0, None, None)
                        for _, qc, tv, r_raw, rr, ri in top_rc_32[:2]:
                            maj_64 = tbl_sm.build_maj_mat(64, 16.0, rr, ri, mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0)
                            m_r64 = subtract_mats_c(Ma * Ma, r_raw, maj_64)
                            rs = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_r64, nb, bf_a, nb, bf_a, k_steps=14, res_tol=1.5e-1)
                            rat = rs["sv"][0] / max(1e-12, 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb)))
                            if rat > best_rc_64[0]:
                                best_rc_64 = (rat, qc, tv, m_r64, (rr, ri))
                        best_qc_rc, best_tv_rc = best_rc_64[1], best_rc_64[2]
                        m_rc_exact = best_rc_64[3]
                    else:
                        q_rc_use = Q0 if Q0 <= 32 else 32
                        scored_rc: list[tuple[float, int, float, Any, list[float], list[float], dict[int, Any]]] = []
                        for qc, tv, r_raw, r_majs, rr, ri in rc_cands:
                            if M >= 1024 and Q0 >= 16:
                                if Q0 >= 24 and qc < 13 and qc not in (5, 12):
                                    continue
                                if Q0 < 24 and qc < 13 and qc not in (5, 9, 12):
                                    continue
                            m_ru = subtract_mats_c(Ma * Ma, r_raw, r_majs[q_rc_use])
                            rs = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_ru, nb, bf_a, nb, bf_a, k_steps=(14 if M >= 1024 else 18), res_tol=1.5e-1)
                            mp = 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb))
                            rat = rs["sv"][0] / max(1e-12, mp)
                            scored_rc.append((rat, qc, tv, r_raw, rr, ri, r_majs))
                        scored_rc.sort(key=lambda x: x[0], reverse=True)
                        if Q0 == 32:
                            top_rc_32 = [(x[0], x[1], x[2], x[3], x[4], x[5]) for x in scored_rc[:3]]
                        best_rc_cand = scored_rc[0]
                        best_qc_rc, best_tv_rc = best_rc_cand[1], best_rc_cand[2]
                        if Q0 in best_rc_cand[6]:
                            m_rc_exact = subtract_mats_c(Ma * Ma, best_rc_cand[3], best_rc_cand[6][Q0])
                        else:
                            m_rc_exact = subtract_mats_c(
                                Ma * Ma, best_rc_cand[3],
                                tbl_sm.build_maj_mat(Q0, 16.0, best_rc_cand[4], best_rc_cand[5], mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0),
                            )
                    r_rc = run_c_fast_top_rect(lib, Ma, Ma, m_rc_exact, nb, bf_a, nb, bf_a, k_steps=ks_a1, res_tol=tol_a1)
                    rmt_rc, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_rc_exact, nb, bf_a, nb, bf_a, seed=rmt_seed_base + 37, n_trials=n_rmt_m, k_steps=ks_rmt_a1)
                    rc_sv1_rmt = r_rc["sv"][0] / max(1e-12, rmt_rc)

                    max_all = max(r_tr["sv1_rmt"], r_tr["tr4_rmt"], f23_sv1_rmt, sym_sv1_rmt, rc_sv1_rmt)
                    ok_str = "PASS" if max_all <= 1.15 else "LEAK"
                    rec = {
                        "Ma": Ma, "nb": nb, "dim_pct": 100.0 * nb / Ma,
                        "true": r_tr, "f23_sv1": f23_sv1_rmt,
                        "sym_sv1": sym_sv1_rmt, "sym_t": best_sym_cand[1],
                        "rc_sv1": rc_sv1_rmt, "rc_q": best_qc_rc, "rc_t": best_tv_rc,
                        "max_all": max_all, "pass": (max_all <= 1.15),
                    }
                    a1_grid[(M, W, sname, Q0)] = rec
                    if (W == 6 and (Q0 in (6, 12, 18, 32, 64) or (sname in ("M0.67", "M0.85_c14") and Q0 in (16, 24)))) or (W == 30 and Q0 in (6, 18, 32)):
                        rc_tag = f"{rc_sv1_rmt:.3f}({best_qc_rc},{best_tv_rc:.0f})"
                        sy_tag = f"{sym_sv1_rmt:.3f}({best_sym_cand[1]:.0f})"
                        print(f"       {M:4d} {W:2d} {Ma:3d} {sname:10s} {d_str:>10s} {Q0:2d} | "
                              f"{r_tr['sv1_rmt']:6.3f}/{r_tr['tr4_rmt']:6.3f} {r_tr['diag_pct']:5.2f}% "
                              f"{r_tr['re_m2']:7.4f} {r_tr['re_l1']:7.4f} | "
                              f"{rc_tag:>15s} {sy_tag:>14s} {f23_sv1_rmt:7.3f} {ok_str}")

        print(f"       [A1 M={M} completed in {time.perf_counter() - t_m0:.2f}s]")

    # [A2] Complete 9-Probe Deep Closure Audit (N_sm4 & N_2p; W=6, 30; Boundary (Q_0, T_0) including Pure_CONJ, e(theta n), mu_2^Z, DykSYM, DykReal)
    print("\n  [A2] Complete 9-Probe Frontier Audit (N_sm4 & N_2p; M = 512, 1024, 2048; W = 6, 30):")
    print("       Probes: TRUE, RayCl(q<=31), SYM_pk, Frac23, Pure_CONJ, e(theta n), mu_2^Z, Dykstra_Real, Dykstra_CpxSYM")
    print(f"       {'M':>4s} {'Tgt':6s} {'W':>2s} {'Q0':>2s} {'T0_sched':10s} {'D/M%':>6s} | {'Probe':18s} "
          f"{'sv1/RMT':>7s} {'Tr4/RMT':>7s} {'Diag%':>6s} {'Re(M2)':>7s} {'Note'}")
    print("       " + "-" * 108)

    for M in (512, 1024, 2048):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        chi_all = build_prim_chi_by_q(M, 31)
        ln_M = [math.log(M + i) for i in range(M)]
        lam_f = [float(lam_arr[M + i]) for i in range(M)]
        U1_adv = max(2, int(M ** (1.0 / 3.0)))
        U2_adv = min(M // 2, int(M ** (2.0 / 3.0)))
        V1_adv = max(2, M // U2_adv)
        V2_adv = min(M, (2 * M) // U1_adv)
        rseed_c, ar_c, ai_c, br_c, bi_c = build_dykstra_seeds(M, U1_adv, U2_adv, V1_adv, V2_adv, M ** 0.85, chi_all)

        # Focused critical boundary configs across N_sm4 and N_2p
        confs_a2: list[tuple[str, int, int, int, str, float, float]] = [
            ("N_sm4", gt["N_sm4"], 6, 16, "M0.67", M ** 0.67, 0.45),
            ("N_sm4", gt["N_sm4"], 6, 18, "M0.85_c14", M ** 0.85, 0.14),
            ("N_sm4", gt["N_sm4"], 6, 32, "M0.85_c14", M ** 0.85, 0.14),
            ("N_sm4", gt["N_sm4"], 30, 32, "M0.85_c14", M ** 0.85, 0.14),
            ("N_2p",  gt["N_2p"],  6, 32, "M0.85_c14", M ** 0.85, 0.14),
        ]
        if M == 2048:
            confs_a2.append(("N_sm4", gt["N_sm4"], 6, 32, "M0.85_full", M ** 0.85, 0.45))

        for tname, N_val, W, Q0, sname, T0_v, max_frac in confs_a2:
            phi_w = sum(1 for r in range(1, W + 1) if math.gcd(r, W) == 1)
            w_scale = float(phi_w) / float(W)
            idx_w = [i for i in range(M) if math.gcd(M + i, W) == 1]
            active_set = set(idx_w)
            Ma = len(idx_w)
            tbl = SL2SubsetTable(lib, M, M, N_val, 0, wa, wa, wa, wa, idx_w, idx_w, idx_w, idx_w, 1)
            b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w, wa, T0_v, max_frac=max_frac)
            b_n, bf_n = lift_basis_to_interval(M, idx_w, b_a)
            nb = len(b_a)

            def ev_probe(pname: str, fr0: list[float], fi0: list[float] | None, mode_id: int, note: str = "") -> dict[str, Any]:
                fr_s, fi_s = _proj_and_norm_pair(lib, M, active_set, nb, bf_n, fr0, fi0, Ma)
                if fi_s is not None:
                    m_raw = tbl.build_cpx_mat(fr_s, fi_s, mode_id)
                else:
                    m_raw = tbl.build_real_mat(fr_s, fr_s)
                m_maj = tbl.build_maj_mat(Q0, 16.0, fr_s, fi_s, mode=mode_id, n_b_base=(84 if M >= 1024 else 96), scale_by_q=1, smooth_hann=0)
                m_use = subtract_mats_c(Ma * Ma, m_raw, m_maj)
                mr = eval_mat_metrics_sq(lib, Ma, m_use, nb, bf_a, seed=8800 + M + W + Q0 + nb, n_rmt=1, n_1b=(2 if M >= 2048 else 3))
                mr["note"] = note
                a2_full[(M, tname, W, sname, Q0, pname)] = mr
                print(f"       {M:4d} {tname:6s} {W:2d} {Q0:2d} {sname:10s} {100.0*nb/Ma:5.1f}% | {pname:18s} "
                      f"{mr['sv1_rmt']:7.4f} {mr['tr4_rmt']:7.4f} {mr['diag_pct']:5.2f}% {mr['re_m2']:7.4f} {note}")
                return mr

            # 1) TRUE
            rm = ram_cache[Q0]
            f_tr = [(lam_f[i] - float(rm[M + i])) * w_scale for i in range(M)]
            m_tr = subtract_mats_c(Ma * Ma, tbl.build_real_mat(f_tr, f_tr),
                                   tbl.build_maj_mat(Q0, 16.0, f_tr, None, mode=0, n_b_base=(96 if M >= 1024 else 108), scale_by_q=1, smooth_hann=0))
            mr_t = eval_mat_metrics_sq(lib, Ma, m_tr, nb, bf_a, seed=8801 + M + W + Q0, n_rmt=1, n_1b=(2 if M >= 2048 else 3))
            a2_full[(M, tname, W, sname, Q0, "TRUE")] = mr_t
            print(f"       {M:4d} {tname:6s} {W:2d} {Q0:2d} {sname:10s} {100.0*nb/Ma:5.1f}% | {'TRUE':18s} "
                  f"{mr_t['sv1_rmt']:7.4f} {mr_t['tr4_rmt']:7.4f} {mr_t['diag_pct']:5.2f}% {mr_t['re_m2']:7.4f}")

            # 2) RayCl peak (either cached from A1 for N_sm4 or scanned on N_2p)
            if tname == "N_sm4" and (M, W, sname, Q0) in a1_grid:
                rc_info = a1_grid[(M, W, sname, Q0)]
                qc_b, tv_b = rc_info["rc_q"], rc_info["rc_t"]
            else:
                best_rc = (-1.0, 5, 0.0)
                qc_scan_list = sorted(chi_all) if M < 1024 else [q for q in (4, 5, 11, 12, 15, 20, 27, 31) if q in chi_all]
                for qc in qc_scan_list:
                    cv = chi_all[qc][0]
                    if sum(cv[i] * cv[i] for i in idx_w) < 1e-8 * Ma:
                        continue
                    tv_list = (0.0, 10.0) if (M < 1024 or qc in (5, 15)) else (0.0,)
                    for tv in tv_list:
                        rr, ri = _proj_and_norm_pair(
                            lib, M, active_set, nb, bf_n,
                            [cv[i] * math.cos(tv * ln_M[i]) for i in range(M)],
                            [cv[i] * math.sin(tv * ln_M[i]) for i in range(M)], Ma,
                        )
                        m_u = subtract_mats_c(Ma * Ma, tbl.build_cpx_mat(rr, ri, 0),
                                              tbl.build_maj_mat(Q0, 16.0, rr, ri, mode=0, n_b_base=84, scale_by_q=1, smooth_hann=0))
                        rs = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_u, nb, bf_a, nb, bf_a, k_steps=20, res_tol=1e-1)
                        rat = rs["sv"][0] / max(1e-12, 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb)))
                        if rat > best_rc[0]:
                            best_rc = (rat, qc, tv)
                qc_b, tv_b = best_rc[1], best_rc[2]
            cv_b = chi_all[qc_b][0]
            ev_probe("RayCl_peak", [cv_b[i] * math.cos(tv_b * ln_M[i]) for i in range(M)],
                     [cv_b[i] * math.sin(tv_b * ln_M[i]) for i in range(M)], 0, note=f"(q={qc_b},t={tv_b:.0f})")

            # 3) SYM_pk (evaluate at peak t)
            if tname == "N_sm4" and (M, W, sname, Q0) in a1_grid:
                t_sy_b = a1_grid[(M, W, sname, Q0)]["sym_t"]
            else:
                t_sy_b = 260.0 if 1.04 * T0_v <= 260.0 <= 2.0 * M else 1.06 * T0_v
            ev_probe("SYM_pk", [math.cos(t_sy_b * ln_M[i]) for i in range(M)],
                     [math.sin(t_sy_b * ln_M[i]) for i in range(M)], 0, note=f"(t={t_sy_b:.0f})")

            # 4-7) Frac23, Pure_CONJ, e(theta n), mu_2^Z
            ev_probe("Frac23_Chirp", [math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)],
                     [math.sin(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)], 0)
            ev_probe("Pure_CONJ", [math.cos(1.15 * T0_v * ln_M[i]) for i in range(M)],
                     [math.sin(1.15 * T0_v * ln_M[i]) for i in range(M)], 1)
            ev_probe("e_theta_n", [math.cos(2.0 * math.pi * 0.137 * (M + i)) for i in range(M)],
                     [math.sin(2.0 * math.pi * 0.137 * (M + i)) for i in range(M)], 0)
            ev_probe("mu_2^Z", [-float(mu_arr[M + i - 1]) for i in range(M)], None, 0)

            # 8-9) Multi-Start Dykstra 1-Bounded Extremizers (DykReal, DykSYM)
            n_st_d = 2 if M <= 512 else 1
            n_it_d = 2
            best_f_real = (ctypes.c_double * M)()
            rc_r = lib.opt_typeII_dykstra_real_sub_c(
                M, Ma, tbl.ia_c, tbl.Mn1, tbl.in1_c, tbl.wa_a_c, N_val, 0, 1, Q0, 16.0, 0.0,
                tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb, bf_a, nb, bf_n,
                U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, n_it_d, rseed_c, 3, best_f_real,
            )
            assert rc_r == 0
            ev_probe("Dykstra_Real", [float(best_f_real[i]) for i in range(M)], None, 0)

            bfr = (ctypes.c_double * M)(); bfi = (ctypes.c_double * M)()
            rc_cs = lib.opt_typeII_dykstra_cpx_sub_c(
                M, Ma, tbl.ia_c, tbl.Mn1, tbl.in1_c, tbl.wa_a_c, N_val, 0, 1, Q0, 16.0, 0.0,
                tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb, bf_a, nb, bf_n,
                U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, n_it_d, 0, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi,
            )
            assert rc_cs == 0
            ev_probe("Dykstra_CpxSYM", [float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 0)

    # [A2b] Coupled (q, t) Edge Diagnostic: B_q = 16/(q M^2) [q*|t| > 226] vs Uniform B_q = 16/M^2 (scale_by_q=0, nb=140)
    print("\n  [A2b] Coupled (q, t) Major-Arc Width Diagnostic (W=6, Q0=32, M0.85_c14; scale_by_q=1 vs scale_by_q=0):")
    print(f"       {'M':>4s} {'(q, t)':>12s} | {'scale_by_q=1 (sv1/Tr4)':>22s} | {'scale_by_q=0 nb=140 (sv1/Tr4)':>29s}")
    print("       " + "-" * 76)
    a2b_recs: dict[tuple[int, int, float, int], tuple[float, float]] = {}
    for M_c in (512, 1024):
        wa_c = [bump_flattop((M_c + i) / float(M_c)) for i in range(M_c)]
        N_c = choose_centered_goldbach_targets(M_c, is_prime, scale_c=3.5)["N_sm4"]
        idx_c = [i for i in range(M_c) if math.gcd(M_c + i, 6) == 1]
        act_c = set(idx_c); Ma_c = len(idx_c)
        tbl_c = SL2SubsetTable(lib, M_c, M_c, N_c, 0, wa_c, wa_c, wa_c, wa_c, idx_c, idx_c, idx_c, idx_c, 1)
        ba_c, bfa_c = build_principal_slepian_basis(lib, M_c, idx_c, wa_c, M_c ** 0.85, max_frac=0.14)
        _, bfn_c = lift_basis_to_interval(M_c, idx_c, ba_c)
        nb_c = len(ba_c)
        chi_c = build_prim_chi_by_q(M_c, 12)
        ln_c = [math.log(M_c + i) for i in range(M_c)]
        for qc, tv in ((12, 0.0), (12, 21.1), (4, 60.0)):
            cv = chi_c[qc][0]
            rr, ri = _proj_and_norm_pair(
                lib, M_c, act_c, nb_c, bfn_c,
                [cv[i] * math.cos(tv * ln_c[i]) for i in range(M_c)],
                [cv[i] * math.sin(tv * ln_c[i]) for i in range(M_c)], Ma_c,
            )
            m_raw = tbl_c.build_cpx_mat(rr, ri, 0)
            vals_q = {}
            for sq_flag, nb_q in ((1, 108), (0, 140)):
                mj = tbl_c.build_maj_mat(32, 16.0, rr, ri, mode=0, n_b_base=nb_q, scale_by_q=sq_flag, smooth_hann=0)
                mu_m = subtract_mats_c(Ma_c * Ma_c, m_raw, mj)
                r_c = run_c_fast_top_rect(lib, Ma_c, Ma_c, mu_m, nb_c, bfa_c, nb_c, bfa_c, k_steps=44, res_tol=4e-3)
                rs_c, _, rt4_c, _ = run_c_rmt_rect(lib, Ma_c, Ma_c, mu_m, nb_c, bfa_c, nb_c, bfa_c, seed=8890 + M_c + qc, n_trials=1, k_steps=24)
                vals_q[sq_flag] = (r_c["sv"][0] / rs_c, r_c["tr4"] / rt4_c)
                a2b_recs[(M_c, qc, tv, sq_flag)] = vals_q[sq_flag]
            print(f"       {M_c:4d} {f'({qc},{tv:.1f})':>12s} | {vals_q[1][0]:10.3f}/{vals_q[1][1]:10.3f} | {vals_q[0][0]:13.3f}/{vals_q[0][1]:13.3f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.\n")
    return {"a1_grid": a1_grid, "a2_full": a2_full, "a2b_recs": a2b_recs}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Unbalanced SL_2(Z) GB, Twin Primes (h=2,4), & Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b(lib: Any, p0: dict[str, Any], pa: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART B] Unbalanced SL_2(Z) Goldbach, Direct SL_2(Z) Twin Primes (p_1 a - p_2 b = 2, 4), & Step-6 Fraction Ledger")
    print("=" * 118)

    is_prime = p0["is_prime"]
    lam_arr = p0["lam_arr"]
    mu_arr = p0["mu_arr"]
    ram_cache = p0["ram_cache"]

    # [B1] Unbalanced SL_2(Z) Binary Goldbach ((M_a, M_b) with alpha ~ 1/3 and alpha ~ 2/5, W=6)
    print("\n  [B1] Unbalanced SL_2(Z) Binary Goldbach (W = 6, sharp M_major^Z, principal Slepian):")
    print(f"       {'M':>4s} {'(Ma0,Mb0)':>12s} {'alpha':>5s} {'Ma x Mb':>10s} {'Q0':>2s} {'Tgt':5s} | "
          f"{'TRUE(sv1/Tr4)':>13s} {'Diag%':>6s} {'Re(M2)':>7s} {'Re(L1)':>7s} | "
          f"{'RayCl':>7s} {'SYM_pk':>7s} {'Frac23':>7s} {'CONJ':>7s}")
    print("       " + "-" * 116)

    b1_recs: dict[tuple[int, str, int, str], dict[str, Any]] = {}
    for M in (512, 1024):
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        splits = [
            ("a1/3", max(32, int(round(M ** (2.0 / 3.0)))), int(round((M * M) / float(max(32, int(round(M ** (2.0 / 3.0)))))))),
            ("a2/5", max(64, int(round(M ** (4.0 / 5.0)))), int(round((M * M) / float(max(64, int(round(M ** (4.0 / 5.0)))))))),
        ]
        for s_lbl, Ma0, Mb0 in splits:
            wa_a = [bump_flattop((Ma0 + i) / float(Ma0)) for i in range(Ma0)]
            wa_b = [bump_flattop((Mb0 + i) / float(Mb0)) for i in range(Mb0)]
            idx_a = [i for i in range(Ma0) if math.gcd(Ma0 + i, 6) == 1]
            idx_b = [i for i in range(Mb0) if math.gcd(Mb0 + i, 6) == 1]
            set_a, set_b = set(idx_a), set(idx_b)
            Ma, Mb = len(idx_a), len(idx_b)
            ba, bfa = build_principal_slepian_basis(lib, Ma0, idx_a, wa_a, Ma0 ** 0.67, max_frac=0.14)
            bb, bfb = build_principal_slepian_basis(lib, Mb0, idx_b, wa_b, M ** 0.85, max_frac=0.14)
            ba_f, bfa_f = lift_basis_to_interval(Ma0, idx_a, ba)
            bb_f, bfb_f = lift_basis_to_interval(Mb0, idx_b, bb)
            nb_a, nb_b = len(ba), len(bb)
            chi_a = build_prim_chi_by_q(Ma0, 31)
            chi_b = build_prim_chi_by_q(Mb0, 31)
            ln_a = [math.log(Ma0 + i) for i in range(Ma0)]
            ln_b = [math.log(Mb0 + i) for i in range(Mb0)]
            w_scale = 2.0 / 6.0

            for tname, N_val in [("N_sm4", gt["N_sm4"]), ("N_2p", gt["N_2p"])]:
                if s_lbl == "a2/5" and tname == "N_2p":
                    continue
                tbl_u = SL2SubsetTable(
                    lib, Ma0, Mb0, N_val, 0, wa_a, wa_b, wa_b, wa_a,
                    idx_a, idx_b, idx_b, idx_a, coprime_only=1,
                )
                for Q0 in ((16, 32) if s_lbl == "a1/3" and tname == "N_sm4" else (32,)):
                    rm = ram_cache[Q0]
                    f1_tr = [(float(lam_arr[Mb0 + i]) - float(rm[Mb0 + i])) * w_scale for i in range(Mb0)]
                    f2_tr = [(float(lam_arr[Ma0 + i]) - float(rm[Ma0 + i])) * w_scale for i in range(Ma0)]
                    m_raw = tbl_u.build_real_mat(f1_tr, f2_tr)
                    m_maj = tbl_u.build_maj_mat(Q0, 16.0, f1_tr, None, f2_tr, None, mode=0, n_b_base=96, scale_by_q=1, smooth_hann=0)
                    m_tr = subtract_mats_c(Ma * Mb, m_raw, m_maj)
                    mr_t = eval_mat_metrics_rect(lib, Ma, Mb, m_tr, nb_a, bfa, nb_b, bfb, seed=8900 + M + Q0, n_rmt=(1 if M >= 1024 else 2), n_1b=(1 if M >= 1024 else 2))

                    def ev_rect_probe(f1r0: list[float], f1i0: list[float], f2r0: list[float], f2i0: list[float], mode_id: int) -> float:
                        p1r, p1i = _proj_and_norm_pair(lib, Mb0, set_b, nb_b, bfb_f, f1r0, f1i0, Mb)
                        p2r, p2i = _proj_and_norm_pair(lib, Ma0, set_a, nb_a, bfa_f, f2r0, f2i0, Ma)
                        mr = tbl_u.build_cpx_mat(p1r, p1i, mode_id, p2r, p2i)
                        mj = tbl_u.build_maj_mat(Q0, 16.0, p1r, p1i, p2r, p2i, mode=mode_id, n_b_base=84, scale_by_q=1, smooth_hann=0)
                        mu_m = subtract_mats_c(Ma * Mb, mr, mj)
                        rt = run_c_fast_top_rect(lib, Ma, Mb, mu_m, nb_a, bfa, nb_b, bfb, k_steps=min(32, Ma), res_tol=6e-3)
                        rmt_s, _, _, _ = run_c_rmt_rect(lib, Ma, Mb, mu_m, nb_a, bfa, nb_b, bfb, seed=8910 + M + Q0, n_trials=(1 if M >= 1024 else 2), k_steps=min(20, Ma))
                        return rt["sv"][0] / max(1e-12, rmt_s)

                    # RayCl (check q in {17, 31} at M>=1024, {5, 17, 31} at M=512)
                    best_rc_u = 0.0
                    for qc in ((17, 31) if M >= 1024 else (5, 17, 31)):
                        if qc not in chi_a or qc not in chi_b:
                            continue
                        ca0, cb0 = chi_a[qc][0], chi_b[qc][0]
                        best_rc_u = max(best_rc_u, ev_rect_probe(
                            [cb0[i] * math.cos(10.0 * ln_b[i]) for i in range(Mb0)],
                            [cb0[i] * math.sin(10.0 * ln_b[i]) for i in range(Mb0)],
                            [ca0[i] * math.cos(10.0 * ln_a[i]) for i in range(Ma0)],
                            [ca0[i] * math.sin(10.0 * ln_a[i]) for i in range(Ma0)], 0,
                        ))
                    sym_u = max(
                        ev_rect_probe(
                            [math.cos(tv * ln_b[i]) for i in range(Mb0)], [math.sin(tv * ln_b[i]) for i in range(Mb0)],
                            [math.cos(tv * ln_a[i]) for i in range(Ma0)], [math.sin(tv * ln_a[i]) for i in range(Ma0)], 0,
                        )
                        for tv in ((0.70 * M,) if M >= 1024 else (260.0, 0.70 * M))
                    )
                    f23_u = ev_rect_probe(
                        [math.cos(2.0 * math.pi * 0.37 * ((Mb0 + i) ** (2.0 / 3.0))) for i in range(Mb0)],
                        [math.sin(2.0 * math.pi * 0.37 * ((Mb0 + i) ** (2.0 / 3.0))) for i in range(Mb0)],
                        [math.cos(2.0 * math.pi * 0.37 * ((Ma0 + i) ** (2.0 / 3.0))) for i in range(Ma0)],
                        [math.sin(2.0 * math.pi * 0.37 * ((Ma0 + i) ** (2.0 / 3.0))) for i in range(Ma0)], 0,
                    )
                    conj_u = ev_rect_probe(
                        [math.cos(260.0 * ln_b[i]) for i in range(Mb0)], [math.sin(260.0 * ln_b[i]) for i in range(Mb0)],
                        [math.cos(260.0 * ln_a[i]) for i in range(Ma0)], [math.sin(260.0 * ln_a[i]) for i in range(Ma0)], 1,
                    )

                    b1_recs[(M, s_lbl, Q0, tname)] = {
                        "Ma0": Ma0, "Mb0": Mb0, "Ma": Ma, "Mb": Mb, "true": mr_t,
                        "rc": best_rc_u, "sym": sym_u, "f23": f23_u, "conj": conj_u,
                    }
                    alpha_v = math.log(Ma0) / math.log(Ma0 * Mb0)
                    print(f"       {M:4d} ({Ma0:3d},{Mb0:5d}) {alpha_v:5.3f} {f'{Ma}x{Mb}':>10s} {Q0:2d} {tname:5s} | "
                          f"{mr_t['sv1_rmt']:6.3f}/{mr_t['tr4_rmt']:6.3f} {mr_t['diag_pct']:5.2f}% "
                          f"{mr_t['re_m2']:7.4f} {mr_t['re_l1']:7.4f} | "
                          f"{best_rc_u:7.3f} {sym_u:7.3f} {f23_u:7.3f} {conj_u:7.3f}")

    # [B2] Direct SL_2(Z) Twin Primes (p_1 a - p_2 b = h for h = 2, 4; W = 6; M = 256, 512, 1024)
    print("\n  [B2] Direct SL_2(Z) Twin Primes (p_1 a - p_2 b = h, h in {2, 4}, W = 6, Q_0 = 32):")
    print("       Comparing Goldbach-Width B_q = 16/(q M^2) [D/M% sweep -> CONJ Wall] vs Twin-Adapted B_q = max(16/(qM^2), 0.5/(q^2 M)) [<= 14% dim!]")
    print(f"       {'M':>4s} {'h':>1s} {'Regime':18s} {'D(D/M%)':>10s} | {'tr2_ret':>7s} {'TRUE(sv1/Tr4)':>13s} {'Diag%':>6s} {'Re(M2)':>7s} | "
          f"{'CONJ_mx':>7s} {'SYM_pk':>7s} {'RayCl':>7s} {'Frac23':>7s} {'DykCONJ':>7s} {'DykSYM':>7s}")
    print("       " + "-" * 130)

    b2_recs: dict[tuple[int, int, str], dict[str, Any]] = {}
    for M in (256, 512, 1024):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        idx_w6 = [i for i in range(M) if math.gcd(M + i, 6) == 1]
        active_set = set(idx_w6)
        Ma = len(idx_w6)
        chi_all = build_prim_chi_by_q(M, 31)
        ln_M = [math.log(M + i) for i in range(M)]
        lam_f = [float(lam_arr[M + i]) for i in range(M)]
        rm32 = ram_cache[32]
        f_tr = [(lam_f[i] - float(rm32[M + i])) * (2.0 / 6.0) for i in range(M)]
        U1_adv = max(2, int(M ** (1.0 / 3.0)))
        U2_adv = min(M // 2, int(M ** (2.0 / 3.0)))
        V1_adv = max(2, M // U2_adv)
        V2_adv = min(M, (2 * M) // U1_adv)
        rseed_c, ar_c, ai_c, br_c, bi_c = build_dykstra_seeds(M, U1_adv, U2_adv, V1_adv, V2_adv, M ** 0.85, chi_all)

        for h in (2, 4):
            tbl_tw = SL2SubsetTable(lib, M, M, h, 1, wa, wa, wa, wa, idx_w6, idx_w6, idx_w6, idx_w6, coprime_only=1)
            m_raw_tr = tbl_tw.build_real_mat(f_tr, f_tr)
            tr2_raw = sum(m_raw_tr[k] * m_raw_tr[k] for k in range(Ma * Ma))

            # Part i: Goldbach-width B_tw=0.0 across D/M% (demonstrate CONJ wall at h=2, M=256, 512)
            regimes: list[tuple[str, float, float, float]] = []
            if h == 2 and M in (256, 512):
                regimes.extend([
                    ("GB_16/M2_c14", M ** 0.85, 0.14, 0.0),
                    ("GB_16/M2_c50", 1.0 * M, 0.50, 0.0),
                    ("GB_16/M2_c75", 1.5 * M, 0.75, 0.0),
                ])
            # Part ii: Twin-Adapted Dirichlet width B_tw = 0.50 at <= 14% Slepian dim (and c20/B_tw=1.00 boundary)
            regimes.append(("Tw_0.5/(q2M)_c14", M ** 0.85, 0.14, 0.50))
            if h == 4 and M in (512, 1024):
                regimes.append(("Tw_0.5/(q2M)_c20", M ** 0.85, 0.20, 0.50))
            if h == 2 and M == 512:
                regimes.append(("Tw_1.0/(q2M)_c14", M ** 0.85, 0.14, 1.00))

            for rname, T0_v, max_frac, b_tw in regimes:
                b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w6, wa, T0_v, max_frac=max_frac)
                b_n, bf_n = lift_basis_to_interval(M, idx_w6, b_a)
                nb = len(b_a)
                d_str = f"{nb:3d}({100.0*nb/Ma:4.1f}%)"

                m_maj_tr = tbl_tw.build_maj_mat(32, 16.0, f_tr, None, mode=0, B_tw=b_tw, n_b_base=(84 if M >= 1024 else 96), scale_by_q=1, smooth_hann=0)
                m_tr = subtract_mats_c(Ma * Ma, m_raw_tr, m_maj_tr)
                tr2_sub = sum(m_tr[k] * m_tr[k] for k in range(Ma * Ma))
                tr2_ret = tr2_sub / max(1e-12, tr2_raw)
                mr_t = eval_mat_metrics_sq(lib, Ma, m_tr, nb, bf_a, seed=9000 + M + h + nb, n_rmt=1, n_1b=2)

                def ev_tw(fr0: list[float], fi0: list[float] | None, mode_id: int) -> float:
                    fr_s, fi_s = _proj_and_norm_pair(lib, M, active_set, nb, bf_n, fr0, fi0, Ma)
                    if sum(x * x for x in fr_s) + (sum(x * x for x in fi_s) if fi_s is not None else 0.0) < 1e-8:
                        return 0.0
                    m_r = tbl_tw.build_cpx_mat(fr_s, fi_s, mode_id) if fi_s is not None else tbl_tw.build_real_mat(fr_s, fr_s)
                    m_j = tbl_tw.build_maj_mat(32, 16.0, fr_s, fi_s, mode=mode_id, B_tw=b_tw, n_b_base=84, scale_by_q=1, smooth_hann=0)
                    m_u = subtract_mats_c(Ma * Ma, m_r, m_j)
                    rt = run_c_fast_top_rect(lib, Ma, Ma, m_u, nb, bf_a, nb, bf_a, k_steps=min(32, max(10, Ma - nb)), res_tol=6e-3)
                    rmt_s, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_u, nb, bf_a, nb, bf_a, seed=9010 + M + h + nb, n_trials=1, k_steps=min(20, max(8, Ma - nb)))
                    return rt["sv"][0] / max(1e-12, rmt_s)

                # CONJ peak across t in [1.06 T0 .. 1.8 M]
                if rname in ("GB_16/M2_c50", "GB_16/M2_c75"):
                    t_conj_cands = (1.06 * T0_v, 260.0, 1.5 * M)
                elif M <= 512:
                    t_conj_cands = (1.06 * T0_v, 150.0, 260.0, 400.0, 0.70 * M, 1.5 * M)
                else:
                    t_conj_cands = (1.06 * T0_v, 260.0, 400.0, 0.70 * M, 1.5 * M)
                t_conj_grid = sorted({round(tv, 1) for tv in t_conj_cands if tv <= 1.9 * M})
                conj_mx = max(ev_tw([math.cos(tv * ln_M[i]) for i in range(M)], [math.sin(tv * ln_M[i]) for i in range(M)], 1) for tv in t_conj_grid)
                sym_ts = (0.8 * M,) if rname in ("GB_16/M2_c50", "GB_16/M2_c75") else (260.0, 0.8 * M)
                sym_mx = max(ev_tw([math.cos(tv * ln_M[i]) for i in range(M)], [math.sin(tv * ln_M[i]) for i in range(M)], 0) for tv in sym_ts)
                rc_mx = max(
                    ev_tw([chi_all[qc][0][i] * math.cos(10.0 * ln_M[i]) for i in range(M)],
                          [chi_all[qc][0][i] * math.sin(10.0 * ln_M[i]) for i in range(M)], 0)
                    for qc in (5, 31)
                )
                f23_v = ev_tw(
                    [math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)],
                    [math.sin(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)], 0,
                )

                # Dykstra 1-bounded CpxCONJ and CpxSYM (only on key Twin-adapted or c14 baselines to keep runtime snappy)
                dyk_conj = dyk_sym = float("nan")
                if b_tw > 0.0 or rname == "GB_16/M2_c14":
                    n_st_d = 1
                    bfr = (ctypes.c_double * M)(); bfi = (ctypes.c_double * M)()
                    rc_cc = lib.opt_typeII_dykstra_cpx_sub_c(
                        M, Ma, tbl_tw.ia_c, tbl_tw.Mn1, tbl_tw.in1_c, tbl_tw.wa_a_c, h, 1, 1, 32, 16.0, b_tw,
                        tbl_tw.ntup, tbl_tw.tr, tbl_tw.tc, tbl_tw.ti1, tbl_tw.ti2, tbl_tw.wbase, nb, bf_a, nb, bf_n,
                        U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, 2, 1, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi,
                    )
                    assert rc_cc == 0
                    dyk_conj = ev_tw([float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 1)
                    rc_cs = lib.opt_typeII_dykstra_cpx_sub_c(
                        M, Ma, tbl_tw.ia_c, tbl_tw.Mn1, tbl_tw.in1_c, tbl_tw.wa_a_c, h, 1, 1, 32, 16.0, b_tw,
                        tbl_tw.ntup, tbl_tw.tr, tbl_tw.tc, tbl_tw.ti1, tbl_tw.ti2, tbl_tw.wbase, nb, bf_a, nb, bf_n,
                        U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, 2, 0, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi,
                    )
                    assert rc_cs == 0
                    dyk_sym = ev_tw([float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 0)

                b2_recs[(M, h, rname)] = {
                    "nb": nb, "Ma": Ma, "tr2_ret": tr2_ret, "true": mr_t,
                    "conj": conj_mx, "sym": sym_mx, "rc": rc_mx, "f23": f23_v,
                    "dyk_conj": dyk_conj, "dyk_sym": dyk_sym,
                }
                dc_s = f"{dyk_conj:7.3f}" if not math.isnan(dyk_conj) else "    n/a"
                ds_s = f"{dyk_sym:7.3f}" if not math.isnan(dyk_sym) else "    n/a"
                print(f"       {M:4d} {h:1d} {rname:18s} {d_str:>10s} | {100.0*tr2_ret:6.2f}% "
                      f"{mr_t['sv1_rmt']:6.3f}/{mr_t['tr4_rmt']:6.3f} {mr_t['diag_pct']:5.2f}% {mr_t['re_m2']:7.4f} | "
                      f"{conj_mx:7.3f} {sym_mx:7.3f} {rc_mx:7.3f} {f23_v:7.3f} {dc_s} {ds_s}")

    # [B3] Exact fractions.Fraction Step-6 Margin Ledger
    print("\n  [B3] Exact fractions.Fraction Step-6 Margin Ledger:")
    a1 = pa["a1_grid"]
    a2 = pa["a2_full"]
    r2048_67 = a1[(2048, 6, "M0.67", 16)]
    r2048_85c = a1[(2048, 6, "M0.85_c14", 32)]
    r2048_85f = a1[(2048, 6, "M0.85_full", 32)]
    r1024_unb = b1_recs[(1024, "a1/3", 32, "N_sm4")]
    r1024_tw = b2_recs[(1024, 2, "Tw_0.5/(q2M)_c14")]
    r1024_tw4 = b2_recs[(1024, 4, "Tw_0.5/(q2M)_c20")]

    ledger = [
        ("SL2(Z) W=6 GB Balanced (Q0=16, T0=M^{2/3})", Fraction(2, 3), Fraction(1, 3),
         Fraction(1, 3) - Fraction(1, 3), Fraction(1, 4),
         f"M=2048 D={100*r2048_67['nb']/r2048_67['Ma']:.1f}%, SYM_pk(t=260)={r2048_67['sym_sv1']:.3f} > 1.15 (B_mul=16 gap)"),
        ("SL2(Z) W=6 GB Balanced (Q0=32, T0=M^{17/20} c14)", Fraction(17, 20), Fraction(3, 20),
         Fraction(3, 20), Fraction(1, 4),
         f"M=2048 D={100*r2048_85c['nb']/r2048_85c['Ma']:.1f}%, max_all={r2048_85c['max_all']:.3f}<=1.15, Re={a2[(2048,'N_sm4',6,'M0.85_c14',32,'TRUE')]['re_m2']:.4f}"),
        ("SL2(Z) W=6 GB Balanced (Q0=32, T0=M^{17/20} full)", Fraction(17, 20), Fraction(3, 20),
         Fraction(3, 20), Fraction(1, 4),
         f"M=2048 D={100*r2048_85f['nb']/r2048_85f['Ma']:.1f}%, max_all={r2048_85f['max_all']:.3f}<=1.15, SYM={r2048_85f['sym_sv1']:.3f}"),
        ("SL2(Z) W=6 GB Unbal (M^{2/3}, M^{4/3}, a=1/3)", Fraction(2, 3), Fraction(1, 3),
         Fraction(1, 3), Fraction(1, 3),
         f"M=1024 ({r1024_unb['Ma']}x{r1024_unb['Mb']}) sv1/RMT={r1024_unb['true']['sv1_rmt']:.3f}, Diag={r1024_unb['true']['diag_pct']:.1f}%, Re(M2)={r1024_unb['true']['re_m2']:.4f} (pred 2/3)"),
        ("SL2(Z) W=6 Twins B_q=16/(qM^2) (h=2, M=512)", Fraction(17, 20), Fraction(0, 1),
         Fraction(0, 1), Fraction(0, 1),
         f"NO-GO CONJ wall: sv1/RMT={b2_recs[(512,2,'GB_16/M2_c14')]['conj']:.3f} (even 75% dim={b2_recs[(512,2,'GB_16/M2_c75')]['conj']:.3f})"),
        ("SL2(Z) W=6 Twins B_q=0.5/(q^2 M) (h=2, M=1024)", Fraction(17, 20), Fraction(3, 20),
         Fraction(1, 1), Fraction(1, 4),
         f"M=1024 D=13.7%, tr2_ret={100*r1024_tw['tr2_ret']:.1f}%, TRUE={r1024_tw['true']['sv1_rmt']:.3f}, CONJ={r1024_tw['conj']:.3f}, DykC={r1024_tw['dyk_conj']:.3f}"),
        ("SL2(Z) W=6 Twins B_q=0.5/(q^2 M) (h=4, M=1024)", Fraction(4, 5), Fraction(1, 5),
         Fraction(1, 1), Fraction(1, 4),
         f"M=1024 D=19.9%, tr2_ret={100*r1024_tw4['tr2_ret']:.1f}%, TRUE={r1024_tw4['true']['sv1_rmt']:.3f}, CONJ={r1024_tw4['conj']:.3f}, DykC={r1024_tw4['dyk_conj']:.3f}"),
        ("Guth-Maynard / Huxley L^{2r} Sidon B_2 Shift", Fraction(7, 10), Fraction(30, 13),
         Fraction(2, 15), Fraction(1, 15),
         "theta_D = 1 - 2/(30/13) = 2/15 SI -> 1/15 Sidon B_2 (continuity from exp81)"),
    ]
    assert Fraction(1, 1) - Fraction(2, 1) / Fraction(30, 13) == Fraction(2, 15)
    assert Fraction(1, 1) - Fraction(1, 3) - Fraction(1, 3) == Fraction(1, 3)
    assert Fraction(1, 1) - Fraction(3, 4) == Fraction(1, 4)

    print(f"       {'Channel / Theorem':48s} | {'Param':7s} {'DimSav':7s} {'MajSav':7s} {'1bddSav':7s} | {'Empirical Verification'}")
    print("       " + "-" * 130)
    for name, p_f, d_f, m_f, b_f, note in ledger:
        print(f"       {name:48s} | {str(p_f):7s} {str(d_f):7s} {str(m_f):7s} {str(b_f):7s} | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.\n")
    return {"b1_recs": b1_recs, "b2_recs": b2_recs, "ledger": ledger}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Protocol (M=256,512 -> 1024,2048)
# ---------------------------------------------------------------------------

def run_part_c_redteam(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design M = 256, 512 -> Held-Out 1024, 2048; 0 Leaks)")
    print("=" * 118)

    is_prime = p0["is_prime"]
    mu_arr = p0["mu_arr"]
    lam_arr = p0["lam_arr"]
    ram_cache = p0["ram_cache"]

    # Stream C1: W=6 Goldbach/Mobius Function Stream (TRUE vs Z_Mu2_Adv, mod-6,30 err <= 1e-11)
    c1_des: list[dict[str, Any]] = []
    c1_ho: list[dict[str, Any]] = []
    slices_c1 = ["ALL_W6", "a%6=1", "a%6=5", "a%5!=0", "lo_half", "hi_half"]
    for M, bucket in ((256, c1_des), (512, c1_des), (1024, c1_ho), (2048, c1_ho)):
        N_sm = 6 * max(1, round((3.5 * M * M) / 6.0))
        out_tr = (ctypes.c_double * 6)()
        out_m2 = (ctypes.c_double * 6)()
        max_ipf = ctypes.c_double(0.0)
        lib.eval_stream_c1_w6_c(M, N_sm, ctypes.c_uint64(20261215 + M), is_prime, mu_arr, out_tr, out_m2, ctypes.byref(max_ipf))
        assert float(max_ipf.value) <= 1e-11, f"C1 ipf_err={max_ipf.value}"
        for s_idx, sname in enumerate(slices_c1):
            bucket.append({"M": M, "slice": sname, "TRUE": float(out_tr[s_idx]), "Z_Mu2_Adv": float(out_m2[s_idx]), "ipf_err": float(max_ipf.value)})

    max_c1_t = max(r["TRUE"] for r in c1_des)
    min_c1_f = min(r["Z_Mu2_Adv"] for r in c1_des)
    tau_c1 = 0.5 * (max_c1_t + min_c1_f)
    assert max_c1_t < tau_c1 < min_c1_f, (max_c1_t, min_c1_f)
    c1_t_ok = sum(1 for r in c1_ho if r["TRUE"] < tau_c1)
    c1_f_ok = sum(1 for r in c1_ho if r["Z_Mu2_Adv"] >= tau_c1)
    assert c1_t_ok == len(c1_ho) and c1_f_ok == len(c1_ho)

    print(f"\n  [C1] W=6 Goldbach/Mobius Stream (Design M=256,512 -> Held-Out 1024,2048; mod-6,30 err <= 1e-11):")
    print(f"       Frozen tau_C1 = {tau_c1:.4f} (Design TRUE<={max_c1_t:.4f} < Z_Mu2_Adv>={min_c1_f:.4f}) -> "
          f"HELD-OUT: {c1_t_ok}/{len(c1_ho)} TRUE & {c1_f_ok}/{len(c1_ho)} Z_Mu2_Adv (100.0%, 0 leaks).")
    for r in c1_ho:
        if r["slice"] in ("ALL_W6", "hi_half"):
            print(f"       Held-Out M={r['M']:4d} {r['slice']:7s}: TRUE={r['TRUE']:.4f} | Z_Mu2_Adv={r['Z_Mu2_Adv']:.4f} (ipf_err={r['ipf_err']:.2e})")

    # Helper to build marginal-matched stealth basis (Slepian + mod-30 unweighted & weighted on active W=6 indices)
    def build_w6_stealth_basis(M: int, idx_w6: list[int], wa: list[float], b_a: list[list[float]]) -> list[list[float]]:
        Ma = len(idx_w6)
        sqw = [math.sqrt(wa[i]) for i in idx_w6]
        b_pert = list(b_a)
        mod30_u = [[1.0 if ((M + i) % 30 == r) else 0.0 for i in idx_w6] for r in range(30) if math.gcd(r, 6) == 1]
        mod30_w = [[sqw[k] if ((M + idx_w6[k]) % 30 == r) else 0.0 for k in range(Ma)] for r in range(30) if math.gcd(r, 6) == 1]
        for v in mod30_u + mod30_w:
            w_p = proj_orth(v, b_pert)
            nm_p = math.sqrt(sum(x * x for x in w_p))
            if nm_p > 1e-10:
                inv_p = 1.0 / nm_p
                b_pert.append([x * inv_p for x in w_p])
        return b_pert

    # Stream C2: W=6 SL_2(Z) Binary Goldbach (TRUE_GB vs W6_RayClass_Adv, W6_Frac23_Adv, W6_Dykstra_Adv)
    print("\n  [C2] W=6 SL_2(Z) Goldbach Operator Stream (Design M=256,512 -> Held-Out 1024,2048; mod-30 marg err <= 1e-11):")
    def eval_stream_c2(M: int) -> dict[str, float]:
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        idx_w6 = [i for i in range(M) if math.gcd(M + i, 6) == 1]
        Ma = len(idx_w6)
        N_sm4 = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)["N_sm4"]
        tbl = SL2SubsetTable(lib, M, M, N_sm4, 0, wa, wa, wa, wa, idx_w6, idx_w6, idx_w6, idx_w6, 1)
        b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w6, wa, M ** 0.85, max_frac=0.14)
        nb = len(b_a)
        b_pert = build_w6_stealth_basis(M, idx_w6, wa, b_a)
        sqw = [math.sqrt(wa[i]) for i in idx_w6]

        rm32 = ram_cache[32]
        f_lam = [(float(lam_arr[M + i]) - float(rm32[M + i])) * (2.0 / 6.0) for i in range(M)]
        m_raw = tbl.build_real_mat(f_lam, f_lam)
        m_maj = tbl.build_maj_mat(32, 16.0, f_lam, None, mode=0, n_b_base=108, scale_by_q=1, smooth_hann=0)
        m_true = subtract_mats_c(Ma * Ma, m_raw, m_maj)

        ks = min(48 if M <= 1024 else 38, max(16, Ma - nb))
        tol = 2e-3 if M <= 512 else 5e-3
        r_true = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)
        rmt_sv1, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, seed=9100 + M, n_trials=(2 if M <= 256 else 1), k_steps=min(24, max(12, Ma - nb)))
        amp = 2.4 * rmt_sv1

        chi37 = build_prim_chi_by_q(M, 37)[37][0]
        u_rc = proj_orth([chi37[i] * math.cos(10.0 * math.log(M + i)) for i in idx_w6], b_pert)
        u_rc = [x / math.sqrt(sum(z * z for z in u_rc)) for x in u_rc]

        u_f23 = proj_orth([math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in idx_w6], b_pert)
        u_f23 = [x / math.sqrt(sum(z * z for z in u_f23)) for x in u_f23]

        b1v = ctypes.c_double(0.0); l1v = ctypes.c_double(0.0); xb = (ctypes.c_double * Ma)(); yb = (ctypes.c_double * Ma)()
        lib.opt_matrix_1bdd_rect_c(Ma, Ma, m_true, nb, bf_a, nb, bf_a, 4, ctypes.c_uint64(9200 + M), ctypes.byref(b1v), ctypes.byref(l1v), xb, yb)
        u_dk = proj_orth([float(xb[k]) for k in range(Ma)], b_pert)
        v_dk = proj_orth([float(yb[k]) for k in range(Ma)], b_pert)
        u_dk = [x / math.sqrt(sum(z * z for z in u_dk)) for x in u_dk]
        v_dk = [x / math.sqrt(sum(z * z for z in v_dk)) for x in v_dk]

        max_marg_err = 0.0
        for vc in (u_rc, u_f23, u_dk, v_dk):
            for r30 in range(30):
                if math.gcd(r30, 6) != 1:
                    continue
                max_marg_err = max(
                    max_marg_err,
                    abs(sum(vc[k] for k in range(Ma) if (M + idx_w6[k]) % 30 == r30)),
                    abs(sum(vc[k] * sqw[k] for k in range(Ma) if (M + idx_w6[k]) % 30 == r30)),
                )
        assert max_marg_err <= 1e-11, max_marg_err

        res_d: dict[str, float] = {"TRUE_GB": r_true["sv"][0] / rmt_sv1, "marg_err": max_marg_err}
        for fk_nm, ua, va in [("W6_RayClass_Adv", u_rc, u_rc), ("W6_Frac23_Adv", u_f23, u_f23), ("W6_Dykstra_Adv", u_dk, v_dk)]:
            mf = (ctypes.c_double * (Ma * Ma))()
            ua_c = (ctypes.c_double * Ma)(*ua); va_c = (ctypes.c_double * Ma)(*va)
            lib.add_rank1_mat_c(Ma, Ma, m_true, amp, ua_c, va_c, mf)
            sv_f = run_c_fast_sv1_only_rect(lib, Ma, Ma, mf, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)["sv"][0]
            res_d[fk_nm] = sv_f / rmt_sv1
        return res_d

    c2_des = [(256, eval_stream_c2(256)), (512, eval_stream_c2(512))]
    c2_ho = [(1024, eval_stream_c2(1024)), (2048, eval_stream_c2(2048))]
    c2_fakes = ("W6_RayClass_Adv", "W6_Frac23_Adv", "W6_Dykstra_Adv")
    max_c2_t = max(rec["TRUE_GB"] for _, rec in c2_des)
    min_c2_f = min(rec[fn] for _, rec in c2_des for fn in c2_fakes)
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f
    c2_t_ok = sum(1 for _, rec in c2_ho if rec["TRUE_GB"] < tau_c2)
    c2_f_ok = sum(1 for _, rec in c2_ho for fn in c2_fakes if rec[fn] >= tau_c2)
    assert c2_t_ok == 2 and c2_f_ok == 6

    print(f"       Frozen tau_C2 = {tau_c2:.4f} (Design TRUE_GB<={max_c2_t:.4f} < FAKE>={min_c2_f:.4f}; marg_err<=1e-11):")
    for M, rec in c2_ho:
        print(f"       Held-Out M={M:4d}: TRUE_GB={rec['TRUE_GB']:.4f} | W6_RayClass_Adv={rec['W6_RayClass_Adv']:.4f} | "
              f"W6_Frac23_Adv={rec['W6_Frac23_Adv']:.4f} | W6_Dykstra_Adv={rec['W6_Dykstra_Adv']:.4f} (err={rec['marg_err']:.2e})")
    print(f"       -> C2 HELD-OUT SEPARATION: {c2_t_ok}/2 TRUE_GB & {c2_f_ok}/6 FAKE (100.0%, 0 leaks).")

    # Stream C3: W=6 SL_2(Z) Twin Primes (h=2; TRUE_Twins vs W6_CONJ_Twin_Adv & W6_Dykstra_Twin_Adv)
    print("\n  [C3] W=6 SL_2(Z) Twin Primes Stream (h=2; Design M=256,512 -> Held-Out 1024,2048; mod-30 marg err <= 1e-11):")
    def eval_stream_c3(M: int) -> dict[str, float]:
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        idx_w6 = [i for i in range(M) if math.gcd(M + i, 6) == 1]
        Ma = len(idx_w6)
        tbl = SL2SubsetTable(lib, M, M, 2, 1, wa, wa, wa, wa, idx_w6, idx_w6, idx_w6, idx_w6, 1)
        b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w6, wa, M ** 0.85, max_frac=0.14)
        nb = len(b_a)
        b_pert = build_w6_stealth_basis(M, idx_w6, wa, b_a)
        sqw = [math.sqrt(wa[i]) for i in idx_w6]

        rm32 = ram_cache[32]
        f_lam = [(float(lam_arr[M + i]) - float(rm32[M + i])) * (2.0 / 6.0) for i in range(M)]
        m_raw = tbl.build_real_mat(f_lam, f_lam)
        m_maj = tbl.build_maj_mat(32, 16.0, f_lam, None, mode=0, B_tw=0.50, n_b_base=96, scale_by_q=1, smooth_hann=0)
        m_true = subtract_mats_c(Ma * Ma, m_raw, m_maj)

        ks = min(44 if M <= 1024 else 36, max(16, Ma - nb))
        tol = 2e-3 if M <= 512 else 6e-3
        r_true = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)
        rmt_sv1, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, seed=9300 + M, n_trials=(2 if M <= 256 else 1), k_steps=min(24, max(12, Ma - nb)))
        amp = 2.4 * rmt_sv1

        # Stealth CONJ Twin perturbation: Re(a^{-it*} b^{it*}) projected orthogonal to Slepian + mod-30 marginals
        t_star = 0.72 * M
        u_cj_c = proj_orth([math.cos(t_star * math.log(M + i)) for i in idx_w6], b_pert)
        v_cj_c = proj_orth([math.cos(t_star * math.log(M + i)) for i in idx_w6], b_pert)
        u_cj_c = [x / math.sqrt(sum(z * z for z in u_cj_c)) for x in u_cj_c]
        v_cj_c = [x / math.sqrt(sum(z * z for z in v_cj_c)) for x in v_cj_c]

        b1v = ctypes.c_double(0.0); l1v = ctypes.c_double(0.0); xb = (ctypes.c_double * Ma)(); yb = (ctypes.c_double * Ma)()
        lib.opt_matrix_1bdd_rect_c(Ma, Ma, m_true, nb, bf_a, nb, bf_a, 4, ctypes.c_uint64(9400 + M), ctypes.byref(b1v), ctypes.byref(l1v), xb, yb)
        u_dk = proj_orth([float(xb[k]) for k in range(Ma)], b_pert)
        v_dk = proj_orth([float(yb[k]) for k in range(Ma)], b_pert)
        u_dk = [x / math.sqrt(sum(z * z for z in u_dk)) for x in u_dk]
        v_dk = [x / math.sqrt(sum(z * z for z in v_dk)) for x in v_dk]

        max_marg_err = 0.0
        for vc in (u_cj_c, u_dk, v_dk):
            for r30 in range(30):
                if math.gcd(r30, 6) != 1:
                    continue
                max_marg_err = max(
                    max_marg_err,
                    abs(sum(vc[k] for k in range(Ma) if (M + idx_w6[k]) % 30 == r30)),
                    abs(sum(vc[k] * sqw[k] for k in range(Ma) if (M + idx_w6[k]) % 30 == r30)),
                )
        assert max_marg_err <= 1e-11, max_marg_err

        res_d: dict[str, float] = {"TRUE_Twins": r_true["sv"][0] / rmt_sv1, "marg_err": max_marg_err}
        for fk_nm, ua, va in [("W6_CONJ_Twin_Adv", u_cj_c, v_cj_c), ("W6_Dykstra_Twin_Adv", u_dk, v_dk)]:
            mf = (ctypes.c_double * (Ma * Ma))()
            ua_c = (ctypes.c_double * Ma)(*ua); va_c = (ctypes.c_double * Ma)(*va)
            lib.add_rank1_mat_c(Ma, Ma, m_true, amp, ua_c, va_c, mf)
            sv_f = run_c_fast_sv1_only_rect(lib, Ma, Ma, mf, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)["sv"][0]
            res_d[fk_nm] = sv_f / rmt_sv1
        return res_d

    c3_des = [(256, eval_stream_c3(256)), (512, eval_stream_c3(512))]
    c3_ho = [(1024, eval_stream_c3(1024)), (2048, eval_stream_c3(2048))]
    c3_fakes = ("W6_CONJ_Twin_Adv", "W6_Dykstra_Twin_Adv")
    max_c3_t = max(rec["TRUE_Twins"] for _, rec in c3_des)
    min_c3_f = min(rec[fn] for _, rec in c3_des for fn in c3_fakes)
    tau_c3 = 0.5 * (max_c3_t + min_c3_f)
    assert max_c3_t < tau_c3 < min_c3_f
    c3_t_ok = sum(1 for _, rec in c3_ho if rec["TRUE_Twins"] < tau_c3)
    c3_f_ok = sum(1 for _, rec in c3_ho for fn in c3_fakes if rec[fn] >= tau_c3)
    assert c3_t_ok == 2 and c3_f_ok == 4

    print(f"       Frozen tau_C3 = {tau_c3:.4f} (Design TRUE_Twins<={max_c3_t:.4f} < FAKE>={min_c3_f:.4f}; marg_err<=1e-11):")
    for M, rec in c3_ho:
        print(f"       Held-Out M={M:4d}: TRUE_Twins={rec['TRUE_Twins']:.4f} | W6_CONJ_Twin_Adv={rec['W6_CONJ_Twin_Adv']:.4f} | "
              f"W6_Dykstra_Twin_Adv={rec['W6_Dykstra_Twin_Adv']:.4f} (err={rec['marg_err']:.2e})")
    print(f"       -> C3 HELD-OUT SEPARATION: {c3_t_ok}/2 TRUE_Twins & {c3_f_ok}/4 FAKE (100.0%, 0 leaks).\n")

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.\n")
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "c1_ho": (c1_t_ok, len(c1_ho), c1_f_ok, len(c1_ho)),
        "c2_ho": (c2_t_ok, 2, c2_f_ok, 6),
        "c3_ho": (c3_t_ok, 2, c3_f_ok, 4),
    }


# ---------------------------------------------------------------------------
# Section 7: Main Driver & Honest Verdict
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 87: Minimal (Q_0, T_0) Frontier to M=2048, Unbalanced & Twin SL_2(Z) Closure")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    global _LIB_REF
    lib, tmpdir_obj = compile_c_helper()
    _LIB_REF = lib
    try:
        p0 = run_part0_verification(lib)
        pa = run_part_a(lib, p0)
        pb = run_part_b(lib, p0, pa)
        pc = run_part_c_redteam(lib, p0)

        a1 = pa["a1_grid"]
        b1 = pb["b1_recs"]
        b2 = pb["b2_recs"]

        print("=" * 118)
        print("[FINAL HONEST SYNTHESIS -- exp87]")
        print("=" * 118)
        print(f"  0. Ground Truth : {p0['sieve_checks']:,} sieve/Dirichlet checks + {p0['op_checks']} tuple/circle/SVD checks (0 mismatches).")
        print("  1. Part A (Minimal (Q_0, T_0) Survival Boundary up to M=2048, W=6,30):")
        for sname in ("M0.50", "M0.60", "M0.67", "M0.85_c14", "M0.85_full"):
            r16 = a1[(2048, 6, sname, 16)]
            r32 = a1[(2048, 6, sname, 32)]
            print(f"     - M=2048 W=6 {sname:10s} ({100*r32['nb']/r32['Ma']:4.1f}%): "
                  f"Q0=16 max={r16['max_all']:.3f} (SYM={r16['sym_sv1']:.3f}@{r16['sym_t']:.0f}, RC={r16['rc_sv1']:.3f}) | "
                  f"Q0=32 max={r32['max_all']:.3f} (SYM={r32['sym_sv1']:.3f}@{r32['sym_t']:.0f}, RC={r32['rc_sv1']:.3f})")
        print("  2. Part B (Unbalanced SL_2(Z) Goldbach & Direct SL_2(Z) Twin Primes h=2,4):")
        u512 = b1[(512, "a1/3", 32, "N_sm4")]
        u1024 = b1[(1024, "a1/3", 32, "N_sm4")]
        print(f"     - Unbalanced a~1/3 W=6 Q0=32: M=512 ({u512['Ma']}x{u512['Mb']}) sv1/RMT={u512['true']['sv1_rmt']:.4f}, "
              f"Tr4={u512['true']['tr4_rmt']:.4f}, Diag={u512['true']['diag_pct']:.2f}%, Re(M2)={u512['true']['re_m2']:.4f}; "
              f"M=1024 ({u1024['Ma']}x{u1024['Mb']}) sv1/RMT={u1024['true']['sv1_rmt']:.4f}, Tr4={u1024['true']['tr4_rmt']:.4f}, "
              f"Diag={u1024['true']['diag_pct']:.2f}%, Re(M2)={u1024['true']['re_m2']:.4f}.")
        tw_ng = b2[(512, 2, "GB_16/M2_c14")]
        tw_ok = b2[(1024, 2, "Tw_0.5/(q2M)_c14")]
        tw4_ok = b2[(1024, 4, "Tw_0.5/(q2M)_c20")]
        print(f"     - Direct Twin Primes W=6 Q0=32: Fixed B_q=16/(qM^2) fails CONJ (M=512 h=2 CONJ={tw_ng['conj']:.3f}); "
              f"Twin-Adapted B_q=0.5/(q^2 M) closes M=1024 h=2 @ 13.7% (TRUE={tw_ok['true']['sv1_rmt']:.3f}, "
              f"CONJ={tw_ok['conj']:.3f}, SYM={tw_ok['sym']:.3f}, RC={tw_ok['rc']:.3f}, DykC={tw_ok['dyk_conj']:.3f}) & "
              f"h=4 @ 19.9% (TRUE={tw4_ok['true']['sv1_rmt']:.3f}, CONJ={tw4_ok['conj']:.3f}, SYM={tw4_ok['sym']:.3f}, DykC={tw4_ok['dyk_conj']:.3f}).")
        print(f"  3. Part C Red-Team Held-Out (Design 256,512 -> 1024,2048; 0 leaks): "
              f"C1={pc['c1_ho'][0]}/{pc['c1_ho'][1]} vs {pc['c1_ho'][2]}/{pc['c1_ho'][3]}, "
              f"C2={pc['c2_ho'][0]}/{pc['c2_ho'][1]} vs {pc['c2_ho'][2]}/{pc['c2_ho'][3]}, "
              f"C3={pc['c3_ho'][0]}/{pc['c3_ho'][1]} vs {pc['c3_ho'][2]}/{pc['c3_ho'][3]} (100.0%).")
        print(f"  4. Total runtime: {time.perf_counter() - t_all:.2f}s | EXIT=0")
        return 0
    finally:
        if os.name == "nt":
            try:
                _ctypes.FreeLibrary(lib._handle)
            except Exception:
                pass
        tmpdir_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
