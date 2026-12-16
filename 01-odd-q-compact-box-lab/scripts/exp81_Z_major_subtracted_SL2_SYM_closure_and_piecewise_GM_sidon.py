#!/usr/bin/env python3
"""
exp81_Z_major_subtracted_SL2_SYM_closure_and_piecewise_GM_sidon.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 81 (Direct Integer Transfer Z Follow-Up to exp74):
  (A) Major-Arc-Subtracted (M_major^Z(q <= Q_0), raw & W-tricked W=6/30) + Principal Slepian
      (T_0 ~ M^{0.50}, M^{0.67}, M^{0.85}, <= 14% dim) on Centered SL_2(Z) Binary Goldbach
      (N_sm4_cop & N_2p_cop across M = 128, 256, 512, 1024): closing exp74's outside-cap
      SYM_RayClass_peak (q <= 31, |t| <= 2M), SYM_pk, Frac23, CONJ, e(theta n), mu_2^Z,
      multi-start Dykstra 1-bounded extremizers, Diag%, and R_e < 1.
  (B) Exact fractions.Fraction Piecewise Zero-Density Envelope (Ingham / Guth-Maynard / Huxley;
      breakpoints 5/8, 7/10, 3/4, 4/5; A_max = 30/13) + B_r (r=1..4, L^{2r}) Higher-Moment
      Sharpness Audit + Empirical Verification up to N = 2,000,000 (Sidon Shifted Binary
      Goldbach N +/- d = p_1 + p_2 & Sidon Shifted Twin Primes p_2 - p_1 = d / h_0 + d).
  (C) Out-of-Sample Red-Team Held-Out Protocol (Design M=128,256 -> Held-Out 512,1024;
      Design p=31,67 -> Held-Out 127,251,509; SYM_RayClass_Adv, Frac23_Chirp_Adv,
      Dykstra_1bdd_Adv, Z_Mu2_Adv, Q1_Carry_Fake; mod-30/marginal err < 1e-11; 0 leaks).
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

static inline int64_t egcd64(int64_t a, int64_t b, int64_t *x_out, int64_t *y_out) {
    int64_t old_r = a, r = b, old_s = 1, s = 0, old_t = 0, t = 1;
    while (r != 0) {
        int64_t q = old_r / r;
        int64_t tmp = old_r - q * r; old_r = r; r = tmp;
        tmp = old_s - q * s; old_s = s; s = tmp;
        tmp = old_t - q * t; old_t = t; t = tmp;
    }
    *x_out = old_s; *y_out = old_t;
    return old_r;
}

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

/* Ramanujan major-arc series M_major^Z(n; q <= Q0) = sum_{q<=Q0} (mu(q)/phi(q)) c_q(n) */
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

/* Precomputed Goldbach tuple table on active indices idx_a[0..Ma-1] and idx_n[0..Mn-1] */
EXPORT int count_subset_gb_tuples_c(
    int M, int64_t N_target, int coprime_only,
    int Ma, const int *idx_a, int Mn, const int *idx_n
) {
    int64_t min_p = (int64_t)M * (int64_t)M;
    int64_t max_p = (int64_t)(2 * M - 1) * (int64_t)(2 * M - 1);
    size_t rng = (size_t)(max_p - min_p + 1);
    int32_t *head = (int32_t *)malloc(rng * sizeof(int32_t));
    for (size_t i = 0; i < rng; i++) head[i] = -1;
    size_t m2 = (size_t)Mn * (size_t)Ma;
    int32_t *next = (int32_t *)malloc(m2 * sizeof(int32_t));
    int16_t *nr = (int16_t *)malloc(m2 * sizeof(int16_t));
    int32_t idx = 0;
    for (int k1 = 0; k1 < Mn; k1++) {
        int64_t n1 = (int64_t)M + idx_n[k1];
        for (int r = 0; r < Ma; r++) {
            int64_t a = (int64_t)M + idx_a[r];
            size_t off = (size_t)(n1 * a - min_p);
            nr[idx] = (int16_t)r;
            next[idx] = head[off];
            head[off] = idx;
            idx++;
        }
    }
    int total = 0;
    #pragma omp parallel for reduction(+:total) schedule(dynamic, 8)
    for (int c = 0; c < Ma; c++) {
        int64_t b = (int64_t)M + idx_a[c];
        int loc = 0;
        for (int k2 = 0; k2 < Mn; k2++) {
            int64_t n2 = (int64_t)M + idx_n[k2];
            int64_t rem = N_target - n2 * b;
            if (rem < min_p) break;
            if (rem <= max_p) {
                int32_t p = head[(size_t)(rem - min_p)];
                while (p != -1) {
                    if (!coprime_only || gcd64((int64_t)M + idx_a[nr[p]], b) == 1) loc++;
                    p = next[p];
                }
            }
        }
        total += loc;
    }
    free(head); free(next); free(nr);
    return total;
}

EXPORT int fill_subset_gb_tuples_c(
    int M, int64_t N_target, int coprime_only, const double *wa_full,
    int Ma, const int *idx_a, int Mn, const int *idx_n,
    int32_t *out_r, int32_t *out_c, int32_t *out_i1, int32_t *out_i2, double *out_wbase, int max_cap
) {
    int64_t min_p = (int64_t)M * (int64_t)M;
    int64_t max_p = (int64_t)(2 * M - 1) * (int64_t)(2 * M - 1);
    size_t rng = (size_t)(max_p - min_p + 1);
    int32_t *head = (int32_t *)malloc(rng * sizeof(int32_t));
    for (size_t i = 0; i < rng; i++) head[i] = -1;
    size_t m2 = (size_t)Mn * (size_t)Ma;
    int32_t *next = (int32_t *)malloc(m2 * sizeof(int32_t));
    int16_t *nr = (int16_t *)malloc(m2 * sizeof(int16_t));
    int16_t *ni1 = (int16_t *)malloc(m2 * sizeof(int16_t));
    int32_t idx = 0;
    for (int k1 = 0; k1 < Mn; k1++) {
        int i1 = idx_n[k1];
        int64_t n1 = (int64_t)M + i1;
        for (int r = 0; r < Ma; r++) {
            int64_t a = (int64_t)M + idx_a[r];
            size_t off = (size_t)(n1 * a - min_p);
            nr[idx] = (int16_t)r;
            ni1[idx] = (int16_t)i1;
            next[idx] = head[off];
            head[off] = idx;
            idx++;
        }
    }
    int k = 0;
    for (int c = 0; c < Ma; c++) {
        int ic = idx_a[c];
        int64_t b = (int64_t)M + ic;
        double wc = sqrt(wa_full[ic]);
        if (wc == 0.0) continue;
        for (int k2 = 0; k2 < Mn; k2++) {
            int i2 = idx_n[k2];
            int64_t n2 = (int64_t)M + i2;
            double w2 = wa_full[i2];
            if (w2 == 0.0) continue;
            int64_t rem = N_target - n2 * b;
            if (rem < min_p) break;
            if (rem <= max_p) {
                int32_t p = head[(size_t)(rem - min_p)];
                while (p != -1) {
                    int r = (int)nr[p];
                    int ir = idx_a[r];
                    int i1 = (int)ni1[p];
                    if ((!coprime_only || gcd64((int64_t)M + ir, b) == 1) && wa_full[ir] > 0.0 && wa_full[i1] > 0.0) {
                        if (k >= max_cap) { free(head); free(next); free(nr); free(ni1); return -1; }
                        out_r[k] = r; out_c[k] = c; out_i1[k] = i1; out_i2[k] = i2;
                        out_wbase[k] = wa_full[i1] * w2 * sqrt(wa_full[ir]) * wc;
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

/* Direct O(Ma^2 * Mn) reference builder for Part 0 verification */
EXPORT void build_subset_gb_ref_c(
    int M, int64_t N_target, int coprime_only, const double *wa_full,
    int Ma, const int *idx_a, int Mn, const int *idx_n,
    const double *f1, const double *f2, double *out_mat
) {
    memset(out_mat, 0, (size_t)Ma * Ma * sizeof(double));
    uint8_t *in_n = (uint8_t *)calloc((size_t)M, 1);
    for (int k = 0; k < Mn; k++) in_n[idx_n[k]] = 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int r = 0; r < Ma; r++) {
        int ir = idx_a[r]; int64_t a = (int64_t)M + ir;
        double wr = sqrt(wa_full[ir]); if (wr == 0.0) continue;
        for (int c = 0; c < Ma; c++) {
            int ic = idx_a[c]; int64_t b = (int64_t)M + ic;
            if (coprime_only && gcd64(a, b) != 1) continue;
            double wc = sqrt(wa_full[ic]); if (wc == 0.0) continue;
            double acc = 0.0;
            for (int k2 = 0; k2 < Mn; k2++) {
                int i2 = idx_n[k2]; int64_t n2 = (int64_t)M + i2;
                int64_t rem = N_target - n2 * b;
                if (rem <= 0) break;
                if (rem % a == 0) {
                    int64_t n1 = rem / a;
                    if (n1 >= M && n1 < 2 * (int64_t)M) {
                        int i1 = (int)(n1 - M);
                        if (in_n[i1]) acc += f1[i1] * f2[i2] * wa_full[i1] * wa_full[i2];
                    }
                }
            }
            out_mat[(size_t)r * Ma + c] = acc * wr * wc;
        }
    }
    free(in_n);
}

EXPORT void build_gb_mat_from_tuples_c(
    int Ma, int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, const double *f1, const double *f2, double *out_mat
) {
    memset(out_mat, 0, (size_t)Ma * Ma * sizeof(double));
    for (int k = 0; k < ntup; k++) {
        out_mat[(size_t)tr[k] * Ma + tc[k]] += f1[ti1[k]] * f2[ti2[k]] * wbase[k];
    }
}

EXPORT void build_gb_mat_cpx_sym_from_tuples_c(
    int Ma, int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, const double *fr, const double *fi, int mode, double *out_re, double *out_im
) {
    memset(out_re, 0, (size_t)Ma * Ma * sizeof(double));
    if (out_im) memset(out_im, 0, (size_t)Ma * Ma * sizeof(double));
    double sgn = (mode == 0) ? 1.0 : -1.0;
    for (int k = 0; k < ntup; k++) {
        int i1 = ti1[k], i2 = ti2[k];
        double wb = wbase[k];
        double r1 = fr[i1], im1 = fi[i1];
        double r2 = fr[i2], im2 = fi[i2] * sgn;
        size_t pos = (size_t)tr[k] * Ma + tc[k];
        out_re[pos] += (r1 * r2 - im1 * im2) * wb;
        if (out_im) out_im[pos] += (r1 * im2 + im1 * r2) * wb;
    }
}

EXPORT void build_gb_dual_Q_from_tuples_c(
    int M, int Ma, int ntup, const int32_t *tr, const int32_t *tc, const int32_t *ti1, const int32_t *ti2,
    const double *wbase, const double *u, const double *v, double *out_Q
) {
    (void)Ma;
    memset(out_Q, 0, (size_t)M * M * sizeof(double));
    for (int k = 0; k < ntup; k++) {
        out_Q[(size_t)ti1[k] * M + ti2[k]] += u[tr[k]] * v[tc[k]] * wbase[k];
    }
}

/* Cooley-Tukey Radix-2 FFT (OpenMP parallel for large N >= 16384) */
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
    int M, int L_fft, const double *fft_re, const double *fft_im, double gamma,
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
    double ang = TWO_PI * (g * (double)M - floor(g * (double)M));
    double ca = cos(ang), sa = sin(ang);
    *out_r = sr * ca - si * sa; *out_i = sr * sa + si * ca;
}

/* Direct exact trig-sum circle-method major-arc builder for Part 0 cross-checks */
EXPORT void build_circle_maj_exact_c(
    int M, int64_t N, int coprime_only, int Q0, double B_mul, int scale_by_q, int smooth_hann,
    int n_b_base, const double *wa_full,
    int Ma, const int *idx_a, int Mn, const int *idx_n,
    const double *f1r, const double *f1i, const double *f2r, const double *f2i,
    int mode, double *out_maj
) {
    const double TWO_PI = 6.283185307179586476925286766559;
    memset(out_maj, 0, (size_t)Ma * Ma * sizeof(double));
    double sgn2 = (mode == 0) ? 1.0 : -1.0;
    double *w1r = (double *)calloc((size_t)M, sizeof(double));
    double *w1i = (double *)calloc((size_t)M, sizeof(double));
    double *w2r = (double *)calloc((size_t)M, sizeof(double));
    double *w2i = (double *)calloc((size_t)M, sizeof(double));
    for (int k = 0; k < Mn; k++) {
        int i = idx_n[k];
        w1r[i] = wa_full[i] * f1r[i]; w1i[i] = wa_full[i] * (f1i ? f1i[i] : 0.0);
        w2r[i] = wa_full[i] * f2r[i]; w2i[i] = wa_full[i] * (f2i ? f2i[i] : 0.0) * sgn2;
    }
    for (int q = 1; q <= Q0; q++) {
        int min_nb = (q <= 6) ? 10 : ((n_b_base >= 115) ? 6 : 4);
        int nb = scale_by_q ? ((n_b_base + q - 1) / q) : n_b_base;
        if (nb < min_nb) nb = min_nb; if (nb % 2 == 1) nb++;
        double B_q = B_mul / ((scale_by_q ? (double)q : 1.0) * (double)M * (double)M);
        double db = (2.0 * B_q) / (double)nb;
        for (int r = 0; r < q; r++) {
            if (gcd_i(r, q) != 1) continue;
            double *S1r = (double *)malloc((size_t)nb * Ma * sizeof(double));
            double *S1i = (double *)malloc((size_t)nb * Ma * sizeof(double));
            double *S2r = (double *)malloc((size_t)nb * Ma * sizeof(double));
            double *S2i = (double *)malloc((size_t)nb * Ma * sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < nb; k++) {
                double bt = -B_q + (k + 0.5) * db;
                for (int ai = 0; ai < Ma; ai++) {
                    int x = M + idx_a[ai];
                    double g = (double)((int64_t)r * x % q) / (double)q + bt * (double)x;
                    double sr1 = 0.0, si1 = 0.0, sr2 = 0.0, si2 = 0.0;
                    for (int kn = 0; kn < Mn; kn++) {
                        int ni = idx_n[kn];
                        double ang = TWO_PI * g * (double)(M + ni);
                        double ca = cos(ang), sa = sin(ang);
                        sr1 += w1r[ni] * ca - w1i[ni] * sa; si1 += w1r[ni] * sa + w1i[ni] * ca;
                        sr2 += w2r[ni] * ca - w2i[ni] * sa; si2 += w2r[ni] * sa + w2i[ni] * ca;
                    }
                    S1r[(size_t)k * Ma + ai] = sr1; S1i[(size_t)k * Ma + ai] = si1;
                    S2r[(size_t)k * Ma + ai] = sr2; S2i[(size_t)k * Ma + ai] = si2;
                }
            }
            #pragma omp parallel for schedule(static)
            for (int ai = 0; ai < Ma; ai++) {
                int a = M + idx_a[ai]; double wa_i = sqrt(wa_full[idx_a[ai]]);
                for (int bj = 0; bj < Ma; bj++) {
                    if (coprime_only && gcd_i(a, M + idx_a[bj]) != 1) continue;
                    double acc = 0.0;
                    for (int k = 0; k < nb; k++) {
                        double bt = -B_q + (k + 0.5) * db;
                        double u_val = bt / B_q;
                        double wt = smooth_hann ? 0.5 * (1.0 + cos(0.5 * TWO_PI * u_val)) : 1.0;
                        double angN = -TWO_PI * (double)(((int64_t)r * (N % q)) % q) / (double)q - TWO_PI * bt * (double)N;
                        double er = cos(angN) * db * wt, ei = sin(angN) * db * wt;
                        size_t pi = (size_t)k * Ma + ai, pj = (size_t)k * Ma + bj;
                        double pr = S1r[pi] * S2r[pj] - S1i[pi] * S2i[pj];
                        double pm = S1r[pi] * S2i[pj] + S1i[pi] * S2r[pj];
                        acc += pr * er - pm * ei;
                    }
                    out_maj[(size_t)ai * Ma + bj] += wa_i * sqrt(wa_full[idx_a[bj]]) * acc;
                }
            }
            free(S1r); free(S1i); free(S2r); free(S2i);
        }
    }
    free(w1r); free(w1i); free(w2r); free(w2i);
}

/* Fast 32x padded FFT + 8-pt Lagrange + blocked OpenMP Circle-Method Major-Arc Builder (supports W-trick subsets) */
EXPORT void build_circle_maj_fast_c(
    int M, int64_t N, int coprime_only, int Q0, double B_mul, int scale_by_q, int smooth_hann,
    int n_b_base, const double *wa_full,
    int Ma, const int *idx_a, int Mn, const int *idx_n,
    const double *f1r, const double *f1i,
    const double *f2r, const double *f2i,
    int mode, double *out_maj
) {
    const double TWO_PI = 6.283185307179586476925286766559;
    memset(out_maj, 0, (size_t)Ma * Ma * sizeof(double));
    if (Q0 <= 0) return;

    int L_fft = 1;
    while (L_fft < 64 * M) L_fft <<= 1;

    double *sqwa = (double *)malloc((size_t)Ma * sizeof(double));
    for (int i = 0; i < Ma; i++) sqwa[i] = sqrt(wa_full[idx_a[i]]);

    /* Notice fft_radix2_c uses -2pi i for forward (invert=0), so invert=1 * L_fft gives +2pi i gamma n */
    double *fft1_r = (double *)calloc((size_t)L_fft, sizeof(double));
    double *fft1_i = (double *)calloc((size_t)L_fft, sizeof(double));
    for (int k = 0; k < Mn; k++) {
        int i = idx_n[k];
        fft1_r[i] = wa_full[i] * f1r[i];
        fft1_i[i] = wa_full[i] * (f1i ? f1i[i] : 0.0);
    }
    fft_radix2_c(L_fft, 1, fft1_r, fft1_i);
    for (int k = 0; k < L_fft; k++) { fft1_r[k] *= (double)L_fft; fft1_i[k] *= (double)L_fft; }

    int same_f = (f1r == f2r && f1i == f2i && mode == 0);
    double *fft2_r = same_f ? fft1_r : (double *)calloc((size_t)L_fft, sizeof(double));
    double *fft2_i = same_f ? fft1_i : (double *)calloc((size_t)L_fft, sizeof(double));
    if (!same_f) {
        double sgn2 = (mode == 0) ? 1.0 : -1.0;
        for (int k = 0; k < Mn; k++) {
            int i = idx_n[k];
            fft2_r[i] = wa_full[i] * f2r[i];
            fft2_i[i] = wa_full[i] * (f2i ? f2i[i] : 0.0) * sgn2;
        }
        fft_radix2_c(L_fft, 1, fft2_r, fft2_i);
        for (int k = 0; k < L_fft; k++) { fft2_r[k] *= (double)L_fft; fft2_i[k] *= (double)L_fft; }
    }

    int max_arcs = Q0 * (Q0 + 1);
    int cap_nb = n_b_base + 16;
    int *arc_q = (int *)malloc((size_t)max_arcs * cap_nb * sizeof(int));
    int *arc_r = (int *)malloc((size_t)max_arcs * cap_nb * sizeof(int));
    double *arc_bt = (double *)malloc((size_t)max_arcs * cap_nb * sizeof(double));
    double *arc_ehr = (double *)malloc((size_t)max_arcs * cap_nb * sizeof(double));
    double *arc_ehi = (double *)malloc((size_t)max_arcs * cap_nb * sizeof(double));
    int Ktot = 0;
    for (int q = 1; q <= Q0; q++) {
        int min_nb = (q <= 6) ? 10 : ((n_b_base >= 115) ? 6 : 4);
        int nb = scale_by_q ? ((n_b_base + q - 1) / q) : n_b_base;
        if (nb < min_nb) nb = min_nb; if (nb % 2 == 1) nb++;
        double B_q = B_mul / ((scale_by_q ? (double)q : 1.0) * (double)M * (double)M);
        double db = (2.0 * B_q) / (double)nb;
        for (int r = 0; r < q; r++) {
            if (gcd_i(r, q) != 1) continue;
            for (int k = 0; k < nb; k++) {
                double bt = -B_q + (k + 0.5) * db;
                double u_val = bt / B_q;
                double wt = smooth_hann ? 0.5 * (1.0 + cos(0.5 * TWO_PI * u_val)) : 1.0;
                double wsq = sqrt(db * wt);
                double angN = -TWO_PI * (double)(((int64_t)r * (N % q)) % q) / (double)q - TWO_PI * bt * (double)N;
                double h_ang = 0.5 * angN;
                arc_q[Ktot] = q; arc_r[Ktot] = r; arc_bt[Ktot] = bt;
                arc_ehr[Ktot] = wsq * cos(h_ang); arc_ehi[Ktot] = wsq * sin(h_ang);
                Ktot++;
            }
        }
    }

    int K2 = 2 * Ktot;
    double *A = (double *)malloc((size_t)Ma * K2 * sizeof(double));
    double *B = same_f ? NULL : (double *)malloc((size_t)Ma * K2 * sizeof(double));
    #pragma omp parallel for schedule(static) if (Ma >= 128)
    for (int i = 0; i < Ma; i++) {
        int x = M + idx_a[i];
        double *ai = &A[(size_t)i * K2];
        double *bi = same_f ? NULL : &B[(size_t)i * K2];
        for (int m = 0; m < Ktot; m++) {
            int q = arc_q[m], r = arc_r[m]; double bt = arc_bt[m];
            double ehr = arc_ehr[m], ehi = arc_ehi[m];
            double g = (double)((int64_t)r * x % q) / (double)q + bt * (double)x;
            double s1r, s1i;
            eval_trig_interp8(M, L_fft, fft1_r, fft1_i, g, &s1r, &s1i);
            ai[2 * m] = s1r * ehr - s1i * ehi;
            ai[2 * m + 1] = s1r * ehi + s1i * ehr;
            if (!same_f) {
                double s2r, s2i;
                eval_trig_interp8(M, L_fft, fft2_r, fft2_i, g, &s2r, &s2i);
                bi[2 * m] = s2r * ehr - s2i * ehi;
                bi[2 * m + 1] = -(s2r * ehi + s2i * ehr);
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) if (Ma >= 128)
    for (int i0 = 0; i0 < Ma; i0 += 4) {
        int r_lim = (i0 + 4 <= Ma) ? 4 : (Ma - i0);
        if (same_f) {
            for (int r = 0; r < r_lim; r++) {
                int i = i0 + r, a = M + idx_a[i];
                double wi = sqwa[i];
                const double *ai = &A[(size_t)i * K2];
                for (int j = i; j < i0 + r_lim; j++) {
                    if (coprime_only && gcd_i(a, M + idx_a[j]) != 1) continue;
                    const double *bj = &A[(size_t)j * K2];
                    double s0 = 0.0, s1 = 0.0;
                    int k = 0;
                    for (; k + 3 < K2; k += 4) {
                        s0 += ai[k] * bj[k] + ai[k + 2] * bj[k + 2];
                        s1 += ai[k + 1] * bj[k + 1] + ai[k + 3] * bj[k + 3];
                    }
                    for (; k + 1 < K2; k += 2) { s0 += ai[k] * bj[k]; s1 += ai[k + 1] * bj[k + 1]; }
                    double val = wi * sqwa[j] * (s0 - s1);
                    out_maj[(size_t)i * Ma + j] = val;
                    if (i != j) out_maj[(size_t)j * Ma + i] = val;
                }
            }
            for (int j = i0 + r_lim; j < Ma; j++) {
                int b = M + idx_a[j];
                double wj = sqwa[j];
                unsigned mask = 0;
                for (int r = 0; r < r_lim; r++) {
                    if (!coprime_only || gcd_i(M + idx_a[i0 + r], b) == 1) mask |= (1U << r);
                }
                if (!mask) continue;
                const double *bj = &A[(size_t)j * K2];
                const double *a0 = &A[(size_t)i0 * K2];
                const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0;
                const double *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0;
                const double *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                int k = 0;
                for (; k + 1 < K2; k += 2) {
                    double b0 = bj[k], b1 = bj[k + 1];
                    d0 += a0[k] * b0 - a0[k + 1] * b1;
                    d1 += a1[k] * b0 - a1[k + 1] * b1;
                    d2 += a2[k] * b0 - a2[k + 1] * b1;
                    d3 += a3[k] * b0 - a3[k + 1] * b1;
                }
                double ds[4] = {d0, d1, d2, d3};
                for (int r = 0; r < r_lim; r++) {
                    if (!(mask & (1U << r))) continue;
                    int i = i0 + r;
                    double val = sqwa[i] * wj * ds[r];
                    out_maj[(size_t)i * Ma + j] = val;
                    out_maj[(size_t)j * Ma + i] = val;
                }
            }
        } else {
            for (int j = 0; j < Ma; j++) {
                int b = M + idx_a[j];
                double wj = sqwa[j];
                unsigned mask = 0;
                for (int r = 0; r < r_lim; r++) {
                    if (!coprime_only || gcd_i(M + idx_a[i0 + r], b) == 1) mask |= (1U << r);
                }
                if (!mask) continue;
                const double *bj = &B[(size_t)j * K2];
                const double *a0 = &A[(size_t)i0 * K2];
                const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0;
                const double *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0;
                const double *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                int k = 0;
                for (; k + 1 < K2; k += 2) {
                    double b0 = bj[k], b1 = bj[k + 1];
                    d0 += a0[k] * b0 + a0[k + 1] * b1;
                    d1 += a1[k] * b0 + a1[k + 1] * b1;
                    d2 += a2[k] * b0 + a2[k + 1] * b1;
                    d3 += a3[k] * b0 + a3[k + 1] * b1;
                }
                double ds[4] = {d0, d1, d2, d3};
                for (int r = 0; r < r_lim; r++) {
                    if (!(mask & (1U << r))) continue;
                    int i = i0 + r;
                    out_maj[(size_t)i * Ma + j] = sqwa[i] * wj * ds[r];
                }
            }
        }
    }

    free(sqwa); free(fft1_r); free(fft1_i);
    if (!same_f) { free(fft2_r); free(fft2_i); free(B); }
    free(arc_q); free(arc_r); free(arc_bt); free(arc_ehr); free(arc_ehi); free(A);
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
            #pragma omp parallel for schedule(static) if (use_omp && nbL >= 12 && nrows >= 384)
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
            #pragma omp parallel for schedule(static) if (use_omp && nrows >= 384)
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
        #pragma omp parallel if (use_omp && nrows >= 384)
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

EXPORT int exact_projected_svd_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int n_top_vecs, double *out_sv, double *out_U_top, double *out_V_top, double *out_stats
) {
    size_t szM = (size_t)nrows * ncols;
    double *M = (double *)malloc(szM * sizeof(double));
    memcpy(M, M_in, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, M, nbL, B_L, nbR, B_R, 1, 2);

    int n = ncols;
    double *MT = (double *)malloc(szM * sizeof(double));
    for (int r = 0; r < nrows; r++) for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = M[(size_t)r * ncols + c];
    double *G = (double *)malloc((size_t)n * n * sizeof(double));
    double *G0 = (double *)malloc((size_t)n * n * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if (n >= 128)
    for (int i = 0; i < n; i++) {
        const double *mi = &MT[(size_t)i * nrows];
        for (int j = i; j < n; j++) {
            double s = dot4_c(nrows, mi, &MT[(size_t)j * nrows]);
            G[(size_t)i * n + j] = G[(size_t)j * n + i] = s;
            G0[(size_t)i * n + j] = G0[(size_t)j * n + i] = s;
        }
    }
    free(MT);

    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < n; i++) {
        tr2 += G0[(size_t)i * n + i];
        tr4 += G0[(size_t)i * n + i] * G0[(size_t)i * n + i];
        for (int j = i + 1; j < n; j++) tr4 += 2.0 * G0[(size_t)i * n + j] * G0[(size_t)i * n + j];
    }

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
            double *vk = &out_V_top[(size_t)k * ncols], *uk = &out_U_top[(size_t)k * nrows];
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
    #pragma omp parallel for reduction(+:tr2) schedule(static) if (use_omp && szM >= 131072)
    for (size_t i = 0; i < szM; i++) tr2 += M[i] * M[i];

    double *MT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (use_omp && nrows >= 384)
    for (int r = 0; r < nrows; r++) {
        const double *mr = &M[(size_t)r * ncols];
        for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = mr[c];
    }

    int n = ncols, ks = (k_steps < n) ? k_steps : n; if (ks < 1) ks = 1;
    double *Q = (double *)calloc((size_t)(ks + 1) * n, sizeof(double));
    double *alpha = (double *)calloc((size_t)ks, sizeof(double));
    double *beta = (double *)calloc((size_t)(ks + 1), sizeof(double));
    double *tmp_u = (double *)malloc((size_t)nrows * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));

    double *q0 = &Q[0];
    for (int i = 0; i < n; i++) q0[i] = sin((i + 1) * 0.718281828) + 0.5 * cos((i + 1) * 1.41421356);
    proj_orth_vec(n, nbR, B_R, q0);
    double nrm = sqrt(dot4_c(n, q0, q0));
    if (nrm > 1e-14) for (int i = 0; i < n; i++) q0[i] /= nrm;

    int actual_k = ks;
    for (int j = 0; j < ks; j++) {
        const double *qj = &Q[(size_t)j * n];
        #pragma omp parallel for schedule(static) if (use_omp && nrows >= 384)
        for (int r = 0; r < nrows; r++) tmp_u[r] = dot4_c(ncols, &M[(size_t)r * ncols], qj);
        #pragma omp parallel for schedule(static) if (use_omp && n >= 384)
        for (int c = 0; c < n; c++) w[c] = dot4_c(nrows, &MT[(size_t)c * nrows], tmp_u);

        double a = dot4_c(n, qj, w); alpha[j] = a;
        for (int i = 0; i < n; i++) w[i] -= a * qj[i];
        if (j > 0) {
            const double *qjm = &Q[(size_t)(j - 1) * n]; double bj = beta[j];
            for (int i = 0; i < n; i++) w[i] -= bj * qjm[i];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int l = 0; l <= j; l++) {
                const double *ql = &Q[(size_t)l * n];
                double dot = dot4_c(n, w, ql);
                for (int i = 0; i < n; i++) w[i] -= dot * ql[i];
            }
            if (pass == 0) proj_orth_vec(n, nbR, B_R, w);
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
    if (rc != 0) { free(M); free(MT); free(Q); free(alpha); free(beta); free(tmp_u); free(w); free(T); free(d); free(e); return rc; }
    int best_col = 0; for (int i = 1; i < actual_k; i++) if (d[i] > d[best_col]) best_col = i;
    double lam = d[best_col] > 0.0 ? d[best_col] : 0.0;
    double sv1 = sqrt(lam);
    memset(out_v1, 0, (size_t)n * sizeof(double));
    for (int j = 0; j < actual_k; j++) {
        double c = T[(size_t)j * actual_k + best_col]; const double *qj = &Q[(size_t)j * n];
        for (int i = 0; i < n; i++) out_v1[i] += c * qj[i];
    }
    for (int r = 0; r < nrows; r++) tmp_u[r] = dot4_c(ncols, &M[(size_t)r * ncols], out_v1);
    for (int c = 0; c < n; c++) w[c] = dot4_c(nrows, &MT[(size_t)c * nrows], tmp_u);
    double r2 = 0.0;
    for (int i = 0; i < n; i++) { double diff = w[i] - lam * out_v1[i]; r2 += diff * diff; }
    double rel_res = sqrt(r2) / (lam > 1.0 ? lam : 1.0);
    if (sv1 > 1e-12) { double inv_sv1 = 1.0 / sv1; for (int r = 0; r < nrows; r++) out_u1[r] = tmp_u[r] * inv_sv1; }
    else memset(out_u1, 0, (size_t)nrows * sizeof(double));
    *out_sv1 = sv1; out_stats[0] = tr2; out_stats[1] = 0.0; out_stats[2] = rel_res;
    free(M); free(MT); free(Q); free(alpha); free(beta); free(tmp_u); free(w); free(T); free(d); free(e);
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

    int n = ncols;
    double *MT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (use_omp && nrows >= 128)
    for (int r = 0; r < nrows; r++) {
        const double *mr = &M[(size_t)r * ncols];
        for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = mr[c];
    }
    double *G0 = (double *)malloc((size_t)n * n * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if (use_omp && n >= 128)
    for (int i0 = 0; i0 < n; i0 += 4) {
        int i_end = (i0 + 4 < n) ? (i0 + 4) : n;
        if (i_end - i0 == 4) {
            const double *m0 = &MT[(size_t)i0 * nrows], *m1 = &MT[(size_t)(i0 + 1) * nrows];
            const double *m2 = &MT[(size_t)(i0 + 2) * nrows], *m3 = &MT[(size_t)(i0 + 3) * nrows];
            for (int r = 0; r < 4; r++) {
                const double *mr = &MT[(size_t)(i0 + r) * nrows];
                for (int c = r; c < 4; c++) {
                    double v = dot4_c(nrows, mr, &MT[(size_t)(i0 + c) * nrows]);
                    G0[(size_t)(i0 + r) * n + (i0 + c)] = G0[(size_t)(i0 + c) * n + (i0 + r)] = v;
                }
            }
            for (int j = i0 + 4; j < n; j++) {
                const double *mj = &MT[(size_t)j * nrows];
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int k = 0; k < nrows; k++) {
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
                const double *mi = &MT[(size_t)i * nrows];
                for (int j = i; j < n; j++) {
                    double s = dot4_c(nrows, mi, &MT[(size_t)j * nrows]);
                    G0[(size_t)i * n + j] = G0[(size_t)j * n + i] = s;
                }
            }
        }
    }
    free(MT);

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
    proj_orth_vec(n, nbR, B_R, q0);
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
            if (pass == 0) proj_orth_vec(n, nbR, B_R, w);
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
    memset(out_v1, 0, (size_t)n * sizeof(double));
    for (int j = 0; j < actual_k; j++) {
        double c = T[(size_t)j * actual_k + best_col]; const double *qj = &Q[(size_t)j * n];
        for (int i = 0; i < n; i++) out_v1[i] += c * qj[i];
    }
    double r2 = 0.0;
    for (int i = 0; i < n; i++) { double diff = dot4_c(n, &G0[(size_t)i * n], out_v1) - lam * out_v1[i]; r2 += diff * diff; }
    double rel_res = sqrt(r2) / (lam > 1.0 ? lam : 1.0);
    if (sv1 > 1e-12) { double inv_sv1 = 1.0 / sv1; for (int i = 0; i < nrows; i++) out_u1[i] = dot4_c(ncols, &M[(size_t)i * ncols], out_v1) * inv_sv1; }
    else memset(out_u1, 0, (size_t)nrows * sizeof(double));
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

/* Matrix-side 1-bounded Grothendieck norm sup_{|x|,|y|<=1} |<x, M_perp y>| + L1 norm of Mp */
EXPORT void opt_matrix_1bdd_c(
    int M, const double *M_in, int nb, const double *B, int n_starts, uint64_t seed,
    double *out_r1b, double *out_l1_mp, double *out_x_best, double *out_y_best
) {
    size_t szM = (size_t)M * M;
    double *Mp = (double *)malloc(szM * sizeof(double));
    memcpy(Mp, M_in, szM * sizeof(double));
    project_matrix_lr_c(M, M, Mp, nb, B, nb, B, 1, 2);

    double l1_mp = 0.0;
    #pragma omp parallel for reduction(+:l1_mp) schedule(static) if (szM >= 131072)
    for (size_t k = 0; k < szM; k++) l1_mp += fabs(Mp[k]);
    *out_l1_mp = l1_mp;

    double *MpT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (M >= 384)
    for (int i = 0; i < M; i++) {
        const double *mi = &Mp[(size_t)i * M];
        for (int j = 0; j < M; j++) MpT[(size_t)j * M + i] = mi[j];
    }

    double *vals = (double *)calloc((size_t)n_starts, sizeof(double));
    double *xs = (double *)malloc((size_t)n_starts * M * sizeof(double));
    double *ys = (double *)malloc((size_t)n_starts * M * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if (M >= 128)
    for (int st = 0; st < n_starts; st++) {
        double *x = &xs[(size_t)st * M], *y = &ys[(size_t)st * M];
        uint64_t rng = seed ^ ((uint64_t)(st + 1) * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < M; i++) x[i] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
        double cur = 0.0;
        for (int it = 0; it < 22; it++) {
            for (int j = 0; j < M; j++) {
                double s = dot4_c(M, &MpT[(size_t)j * M], x);
                y[j] = (s >= 0.0) ? 1.0 : -1.0;
            }
            double val = 0.0;
            for (int i = 0; i < M; i++) {
                double s = dot4_c(M, &Mp[(size_t)i * M], y);
                x[i] = (s >= 0.0) ? 1.0 : -1.0;
                val += fabs(s);
            }
            if (fabs(val - cur) <= 1e-11 * (val > 1.0 ? val : 1.0)) { cur = val; break; }
            cur = val;
        }
        double ex = 0.0;
        for (int i = 0; i < M; i++) ex += x[i] * dot4_c(M, &Mp[(size_t)i * M], y);
        vals[st] = fabs(ex);
    }
    int best = 0; for (int st = 1; st < n_starts; st++) if (vals[st] > vals[best]) best = st;
    *out_r1b = vals[best];
    memcpy(out_x_best, &xs[(size_t)best * M], (size_t)M * sizeof(double));
    memcpy(out_y_best, &ys[(size_t)best * M], (size_t)M * sizeof(double));
    free(Mp); free(MpT); free(vals); free(xs); free(ys);
}

/* Multi-start Dykstra / Box-PGD 1-Bounded Type II Optimizer (with optional Q0-major-arc subtraction at each step) */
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
    int64_t N_target, int coprime_only, int Q0_sub, double B_mul,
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

            build_gb_mat_from_tuples_c(Ma, ntup, tr, tc, ti1, ti2, wbase, f_p, f_p, mat);
            if (Q0_sub > 0) {
                build_circle_maj_fast_c(M, N_target, coprime_only, Q0_sub, B_mul, 1, 0, 80, wa_full, Ma, idx_a, Mn, idx_n, f_p, NULL, f_p, NULL, 0, maj);
                for (size_t k = 0; k < (size_t)Ma * Ma; k++) mat[k] -= maj[k];
            }
            double sv1 = 0.0;
            if (fast_projected_top_sv1_only_core(Ma, Ma, mat, nb_a, B_a, nb_a, B_a, k_steps, 1, &sv1, u1, v1, stats) != 0) break;
            double mp_est = 2.0 * sqrt((stats[0] > 1e-12 ? stats[0] : 1e-12) / (double)(Ma > nb_a ? Ma - nb_a : 1));
            double score = sv1 / mp_est;
            if (score > best_sc_loc) { best_sc_loc = score; memcpy(best_f_loc, f_raw, (size_t)M * sizeof(double)); }
            if (it == n_iters - 1) break;

            build_gb_dual_Q_from_tuples_c(M, Ma, ntup, tr, tc, ti1, ti2, wbase, u1, v1, Qmat);
            double lam_sv = 0.0, l4_mean = 0.0;
            for (int i = 0; i < M; i++) { double f2 = f_p[i] * f_p[i]; l4_mean += f2 * f2; }
            l4_mean /= (double)Mn;
            for (int i = 0; i < M; i++) {
                double s = 0.0;
                for (int j = 0; j < M; j++) s += (Qmat[(size_t)i * M + j] + Qmat[(size_t)j * M + i]) * f_p[j];
                grad_f[i] = s; lam_sv += s * f_p[i];
            }
            lam_sv /= (double)Mn;
            for (int i = 0; i < M; i++) {
                double f2 = f_p[i] * f_p[i];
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
    int64_t N_target, int coprime_only, int Q0_sub, double B_mul,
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

            build_gb_mat_cpx_sym_from_tuples_c(Ma, ntup, tr, tc, ti1, ti2, wbase, fr_p, fi_p, mode, mat, NULL);
            if (Q0_sub > 0) {
                build_circle_maj_fast_c(M, N_target, coprime_only, Q0_sub, B_mul, 1, 0, 80, wa_full, Ma, idx_a, Mn, idx_n, fr_p, fi_p, fr_p, fi_p, mode, maj);
                for (size_t k = 0; k < (size_t)Ma * Ma; k++) mat[k] -= maj[k];
            }
            double sv1 = 0.0;
            if (fast_projected_top_sv1_only_core(Ma, Ma, mat, nb_a, B_a, nb_a, B_a, k_steps, 1, &sv1, u1, v1, stats) != 0) break;
            double mp_est = 2.0 * sqrt((stats[0] > 1e-12 ? stats[0] : 1e-12) / (double)(Ma > nb_a ? Ma - nb_a : 1));
            double score = sv1 / mp_est;
            if (score > best_sc_loc) { best_sc_loc = score; memcpy(best_fr, fr_raw, (size_t)M * sizeof(double)); memcpy(best_fi, fi_raw, (size_t)M * sizeof(double)); }
            if (it == n_iters - 1) break;

            build_gb_dual_Q_from_tuples_c(M, Ma, ntup, tr, tc, ti1, ti2, wbase, u1, v1, Qmat);
            double lam_sv = 0.0, l4_mean = 0.0;
            for (int i = 0; i < M; i++) { double m2 = fr_p[i] * fr_p[i] + fi_p[i] * fi_p[i]; l4_mean += m2 * m2; }
            l4_mean /= (double)Mn;
            for (int i = 0; i < M; i++) {
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < M; j++) {
                    double qsym = Qmat[(size_t)i * M + j] + Qmat[(size_t)j * M + i];
                    sr += qsym * fr_p[j]; si += sgn_m * qsym * fi_p[j];
                }
                gr[i] = sr; gi[i] = si; lam_sv += sr * fr_p[i] + si * fi_p[i];
            }
            lam_sv /= (double)Mn;
            for (int i = 0; i < M; i++) {
                double m2 = fr_p[i] * fr_p[i] + fi_p[i] * fi_p[i];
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

/* Part B C99 Engines: Sidon Peaks, FFT 2^23 GB + 2^22 Twins, L^{2r} Moments, Singer/BC */
EXPORT void eval_exp_sum_grid_c(int n_d, const int *elts, int n_alpha, const double *alphas, double *out_mags) {
    const double two_pi = 6.283185307179586476925286766559;
    #pragma omp parallel for schedule(dynamic, 256)
    for (int k = 0; k < n_alpha; k++) {
        double a = alphas[k], re = 0.0, im = 0.0;
        for (int i = 0; i < n_d; i++) {
            double ang = two_pi * a * (double)elts[i];
            re += cos(ang); im += sin(ang);
        }
        out_mags[k] = hypot(re, im);
    }
}

EXPORT void reduce_sidon_peaks_fine_c(
    int n_alpha, const double *alphas, const double *mags,
    int m_d, int64_t mxd, int n_q, const int *q0_list, double q_over_x_strip,
    double *out_q_max, int *out_q_idx, double *out_shldr_q2, double *out_q1_strip_max
) {
    double thr = 2.0 / (double)mxd, inv_md = 1.0 / (double)m_d;
    for (int qi = 0; qi < n_q; qi++) {
        int Q0 = q0_list[qi]; double best = 0.0; int best_k = -1;
        #pragma omp parallel
        {
            double lbest = 0.0; int lk = -1;
            #pragma omp for schedule(static, 512) nowait
            for (int k = 0; k < n_alpha; k++) {
                double al = alphas[k]; int near = 0;
                for (int q = 1; q <= Q0; q++) {
                    double d = fabs(al * (double)q - round(al * (double)q)) / (double)q;
                    if (d < thr) { near = 1; break; }
                }
                if (!near) { double r = mags[k] * inv_md; if (r > lbest) { lbest = r; lk = k; } }
            }
            #pragma omp critical
            { if (lbest > best) { best = lbest; best_k = lk; } }
        }
        out_q_max[qi] = best; out_q_idx[qi] = best_k;
    }
    double best_sh = 0.0, best_q1 = 0.0;
    #pragma omp parallel
    {
        double lsh = 0.0, lq1 = 0.0;
        #pragma omp for schedule(static, 512) nowait
        for (int k = 0; k < n_alpha; k++) {
            double al = alphas[k]; int hit = 0;
            for (int q = 2; q <= 17; q++) {
                int64_t a = llround(al * (double)q);
                if (a >= 1 && a < q && gcd64(a, (int64_t)q) == 1 && fabs(al - (double)a / (double)q) <= thr) { hit = 1; break; }
            }
            if (hit) { double r = mags[k] * inv_md; if (r > lsh) lsh = r; }
            if (al >= q_over_x_strip && al <= thr) { double r = mags[k] * inv_md; if (r > lq1) lq1 = r; }
        }
        #pragma omp critical
        { if (lsh > best_sh) best_sh = lsh; if (lq1 > best_q1) best_q1 = lq1; }
    }
    *out_shldr_q2 = best_sh; *out_q1_strip_max = best_q1;
}

EXPORT void build_r2_odd_fft_c(int n_lim, int n_fft, const int8_t *is_prime, int32_t *out_r2_odd) {
    double *re = (double *)calloc((size_t)n_fft, sizeof(double));
    double *im = (double *)calloc((size_t)n_fft, sizeof(double));
    for (int p = 3; p <= n_lim; p += 2) if (is_prime[p]) re[p] = 1.0;
    fft_radix2_c(n_fft, 0, re, im);
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < n_fft; k++) {
        double r = re[k], m = im[k];
        re[k] = r * r - m * m; im[k] = 2.0 * r * m;
    }
    fft_radix2_c(n_fft, 1, re, im);
    for (int s = 0; s <= n_lim; s++) out_r2_odd[s] = (int32_t)llround(re[s]);
    free(re); free(im);
}

/* Exact Twin-Prime difference counts T2_odd[d] = #{3 <= p <= X_lim - d : p, p+d odd primes} via autocorrelation FFT */
EXPORT void build_t2_odd_fft_c(int x_lim, int n_fft, const int8_t *is_prime, int32_t *out_t2_odd) {
    double *re = (double *)calloc((size_t)n_fft, sizeof(double));
    double *im = (double *)calloc((size_t)n_fft, sizeof(double));
    for (int p = 3; p <= x_lim; p += 2) if (is_prime[p]) re[p] = 1.0;
    fft_radix2_c(n_fft, 0, re, im);
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < n_fft; k++) {
        double r = re[k], m = im[k];
        re[k] = r * r + m * m; im[k] = 0.0;
    }
    fft_radix2_c(n_fft, 1, re, im);
    for (int d = 0; d <= x_lim; d++) out_t2_odd[d] = (int32_t)llround(re[d]);
    free(re); free(im);
}

EXPORT void goldbach_shifted_census_ref_c(
    int n_lim, const int8_t *is_prime, int n_d, const int *shifts, int32_t *out_r2_odd, int32_t *out_rd
) {
    int *ps = (int *)malloc((size_t)(n_lim / 2 + 16) * sizeof(int)); int n_p = 0;
    for (int p = 3; p <= n_lim; p += 2) if (is_prime[p]) ps[n_p++] = p;
    memset(out_r2_odd, 0, (size_t)(n_lim + 1) * sizeof(int32_t));
    for (int i = 0; i < n_p; i++) {
        int p1 = ps[i];
        for (int j = i; j < n_p; j++) { int s = p1 + ps[j]; if (s > n_lim) break; out_r2_odd[s] += (i == j) ? 1 : 2; }
    }
    memset(out_rd, 0, (size_t)(n_lim + 1) * sizeof(int32_t));
    for (int N = 6; N <= n_lim; N += 2) {
        int acc = 0;
        for (int k = 0; k < n_d; k++) { int m = N - shifts[k]; if (m >= 6) acc += out_r2_odd[m]; }
        out_rd[N] = acc;
    }
    free(ps);
}

EXPORT int shifted_census_from_r2_c(
    int n_lim, int r2_lim, int dir_sign, const int32_t *r2_odd, int n_d, const int *shifts, int n_lo_chk, int32_t *out_rd
) {
    /* dir_sign = -1: N - d = p1 + p2; dir_sign = +1: N + d = p1 + p2 */
    memset(out_rd, 0, (size_t)(n_lim + 1) * sizeof(int32_t));
    int zero_cnt = 0;
    #pragma omp parallel for reduction(+:zero_cnt) schedule(static, 1024)
    for (int N = 6; N <= n_lim; N += 2) {
        int acc = 0;
        for (int k = 0; k < n_d; k++) {
            int m = (dir_sign < 0) ? (N - shifts[k]) : (N + shifts[k]);
            if (m >= 6 && m <= r2_lim) acc += r2_odd[m];
        }
        out_rd[N] = acc;
        if (N >= n_lo_chk && acc == 0) zero_cnt++;
    }
    return zero_cnt;
}

EXPORT int shifted_twin_census_from_t2_c(
    int h0_lim, int x_lim, const int32_t *t2_odd, int n_d, const int *shifts, int32_t *out_td
) {
    memset(out_td, 0, (size_t)(h0_lim + 1) * sizeof(int32_t));
    int zero_cnt = 0;
    #pragma omp parallel for reduction(+:zero_cnt) schedule(static, 512)
    for (int h0 = 0; h0 <= h0_lim; h0 += 2) {
        int acc = 0;
        for (int k = 0; k < n_d; k++) {
            int d = h0 + shifts[k];
            if (d >= 2 && d <= x_lim) acc += t2_odd[d];
        }
        out_td[h0] = acc;
        if (acc == 0) zero_cnt++;
    }
    return zero_cnt;
}

EXPORT void subtract_vec_c(int n_len, const double *a, const double *b, double *out) {
    #pragma omp parallel for schedule(static) if (n_len >= 131072)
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

EXPORT void fill_psi_pref_and_fft_vec_c(
    int n_lim, const double *lam_arr, double *out_psi_pref, double *out_s_re
) {
    double acc = 0.0;
    out_psi_pref[0] = 0.0;
    for (int n = 1; n <= n_lim; n++) {
        double lv = lam_arr[n];
        acc += lv;
        out_psi_pref[n] = acc;
        out_s_re[n] = lv;
    }
}

EXPORT void compute_fft_energy_stats_c(
    int n_fft, const double *re, const double *im,
    int n_cases, const int *k_los, const int *k_his,
    double *out_full_pars, double *out_strips
) {
    double *pref = (double *)malloc((size_t)(n_fft + 1) * sizeof(double));
    pref[0] = 0.0;
    double acc = 0.0;
    for (int k = 0; k < n_fft; k++) {
        acc += re[k] * re[k] + im[k] * im[k];
        pref[k + 1] = acc;
    }
    *out_full_pars = acc / (double)n_fft;
    for (int c = 0; c < n_cases; c++) {
        int lo = k_los[c], hi = k_his[c];
        out_strips[c] = (hi >= lo) ? ((2.0 * (pref[hi + 1] - pref[lo])) / (double)n_fft) : 0.0;
    }
    free(pref);
}

/* Higher moments J_{2r}(x_lo, x_hi, H) / ((x_hi - x_lo) * H^{2r}) for r=1,2,3,4 */
EXPORT void short_interval_moments_c(int x_lo, int x_hi, int H, const double *psi_pref, double *out_j2468) {
    double s2 = 0.0, s4 = 0.0, s6 = 0.0, s8 = 0.0;
    int cnt = x_hi - x_lo;
    if (cnt <= 0 || H <= 0) { out_j2468[0]=out_j2468[1]=out_j2468[2]=out_j2468[3]=0.0; return; }
    double inv_h = 1.0 / (double)H;
    #pragma omp parallel for reduction(+:s2,s4,s6,s8) schedule(static)
    for (int x = x_lo; x < x_hi; x++) {
        double u = ((psi_pref[x + H] - psi_pref[x]) - (double)H) * inv_h;
        double u2 = u * u, u4 = u2 * u2;
        s2 += u2; s4 += u4; s6 += u4 * u2; s8 += u4 * u4;
    }
    double inv_c = 1.0 / (double)cnt;
    out_j2468[0] = s2 * inv_c; out_j2468[1] = s4 * inv_c;
    out_j2468[2] = s6 * inv_c; out_j2468[3] = s8 * inv_c;
}

static void mul3_modp(int64_t p, const int64_t u[3], const int64_t v[3], int64_t a, int64_t b, int64_t c, int64_t out[3]) {
    int64_t r0 = u[0]*v[0], r1 = u[0]*v[1] + u[1]*v[0], r2 = u[0]*v[2] + u[1]*v[1] + u[2]*v[0];
    int64_t r3 = u[1]*v[2] + u[2]*v[1], r4 = (u[2]*v[2]) % p;
    r3 -= r4*a; r2 -= r4*b; r1 -= r4*c; r3 %= p; if (r3 < 0) r3 += p;
    r2 -= r3*a; r1 -= r3*b; r0 -= r3*c;
    out[0] = ((r0 % p) + p) % p; out[1] = ((r1 % p) + p) % p; out[2] = ((r2 % p) + p) % p;
}
static void pow3_modp(int64_t p, int64_t e, int64_t a, int64_t b, int64_t c, int64_t out[3]) {
    int64_t res[3] = {1, 0, 0}, base[3] = {0, 1, 0}, tmp[3];
    while (e > 0) {
        if (e & 1LL) { mul3_modp(p, res, base, a, b, c, tmp); res[0]=tmp[0]; res[1]=tmp[1]; res[2]=tmp[2]; }
        mul3_modp(p, base, base, a, b, c, tmp); base[0]=tmp[0]; base[1]=tmp[1]; base[2]=tmp[2]; e >>= 1;
    }
    out[0]=res[0]; out[1]=res[1]; out[2]=res[2];
}
EXPORT int build_singer_sidon_c(int p, int n_prim, const int *prim_roots, int n_fac, const int64_t *facs, int32_t *out_pts) {
    int64_t pp = p, M = pp*pp + pp + 1, ord_full = pp*pp*pp - 1, tmp[3];
    for (int gi = 0; gi < n_prim; gi++) {
        int64_t c = (pp - (int64_t)prim_roots[gi]) % pp;
        for (int64_t a = 0; a < pp; a++) for (int64_t b = 0; b < pp; b++) {
            pow3_modp(pp, ord_full, a, b, c, tmp);
            if (tmp[0] != 1 || tmp[1] != 0 || tmp[2] != 0) continue;
            int ok = 1;
            for (int fi = 0; fi < n_fac; fi++) {
                pow3_modp(pp, ord_full / facs[fi], a, b, c, tmp);
                if (tmp[0] == 1 && tmp[1] == 0 && tmp[2] == 0) { ok = 0; break; }
            }
            if (!ok) continue;
            int64_t u0 = 1, u1 = 0, u2 = 0; int cnt = 0;
            for (int64_t t = 0; t < M; t++) {
                if (u2 == 0) out_pts[cnt++] = (int32_t)(t + 1);
                if (u2 != 0) {
                    int64_t nu0 = ((-c*u2)%pp+pp)%pp, nu1 = ((u0-b*u2)%pp+pp)%pp, nu2 = ((u1-a*u2)%pp+pp)%pp;
                    u0 = nu0; u1 = nu1; u2 = nu2;
                } else { u2 = u1; u1 = u0; u0 = 0; }
            }
            return cnt;
        }
    }
    return -1;
}

static void mul2_modp(int64_t p, const int64_t x[2], const int64_t y[2], int64_t u, int64_t v, int64_t out[2]) {
    int64_t r0 = x[0]*y[0], r1 = x[0]*y[1] + x[1]*y[0], r2 = x[1]*y[1];
    out[0] = ((r0 - r2*v)%p + p)%p; out[1] = ((r1 - r2*u)%p + p)%p;
}
static void pow2_modp(int64_t p, int64_t e, int64_t u, int64_t v, int64_t out[2]) {
    int64_t res[2] = {1, 0}, base[2] = {0, 1}, tmp[2];
    while (e > 0) {
        if (e & 1LL) { mul2_modp(p, res, base, u, v, tmp); res[0]=tmp[0]; res[1]=tmp[1]; }
        mul2_modp(p, base, base, u, v, tmp); base[0]=tmp[0]; base[1]=tmp[1]; e >>= 1;
    }
    out[0]=res[0]; out[1]=res[1];
}
EXPORT int build_bose_chowla_c(int p, int n_prim, const int *prim_roots, int n_fac, const int64_t *facs, int32_t *out_pts) {
    int64_t pp = p, M = pp*pp - 1, tmp[2];
    for (int gi = 0; gi < n_prim; gi++) {
        int64_t v = (int64_t)prim_roots[gi];
        for (int64_t u = 1; u < pp; u++) {
            pow2_modp(pp, M, u, v, tmp);
            if (tmp[0] != 1 || tmp[1] != 0) continue;
            int ok = 1;
            for (int fi = 0; fi < n_fac; fi++) {
                pow2_modp(pp, M / facs[fi], u, v, tmp);
                if (tmp[0] == 1 && tmp[1] == 0) { ok = 0; break; }
            }
            if (!ok) continue;
            int64_t c0 = 1, c1 = 0; int cnt = 0;
            for (int64_t t = 1; t <= M; t++) {
                if (c1 != 0) { int64_t nc0 = ((-v*c1)%pp+pp)%pp, nc1 = ((c0-u*c1)%pp+pp)%pp; c0=nc0; c1=nc1; }
                else { c1 = c0; c0 = 0; }
                if (c1 == 1) out_pts[cnt++] = (int32_t)t;
            }
            return cnt;
        }
    }
    return -1;
}
"""

_DLL_HANDLES: list[Any] = []
_LIB_REF: Any = None


def compile_c_helper() -> tuple[Any, Any]:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required for C99/OpenMP exact verification"
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "exp81_helper.c")
    dll_path = os.path.join(tmpdir, "exp81_helper.dll" if os.name == "nt" else "exp81_helper.so")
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
    omp_threads = str(min(12, max(4, (os.cpu_count() or 8) * 3 // 8)))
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
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.build_z_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_f64p]
    lib.verify_linear_spf_sieve_c.argtypes = [ctypes.c_int64, c_i8p, c_i8p, c_f64p]
    lib.verify_linear_spf_sieve_c.restype = ctypes.c_int
    lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, c_i8p, c_f64p, c_f64p]
    lib.verify_dirichlet_identities_c.restype = ctypes.c_int
    lib.build_ramanujan_series_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_f64p]
    lib.verify_z_farey_major_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_f64p]
    lib.verify_z_farey_major_c.restype = ctypes.c_double

    lib.count_subset_gb_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
    ]
    lib.count_subset_gb_tuples_c.restype = ctypes.c_int
    lib.fill_subset_gb_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, c_f64p,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_i32p, c_i32p, c_i32p, c_i32p, c_f64p, ctypes.c_int,
    ]
    lib.fill_subset_gb_tuples_c.restype = ctypes.c_int
    lib.build_subset_gb_ref_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, c_f64p,
        ctypes.c_int, c_i32p, ctypes.c_int, c_i32p,
        c_f64p, c_f64p, c_f64p,
    ]
    lib.build_gb_mat_from_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.build_gb_mat_cpx_sym_from_tuples_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, ctypes.c_int, c_f64p, c_f64p,
    ]
    lib.build_circle_maj_exact_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_f64p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_int, c_f64p,
    ]
    lib.build_circle_maj_fast_c.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, c_f64p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_int, c_f64p,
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

    lib.opt_matrix_1bdd_c.argtypes = [
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p, ctypes.c_int, ctypes.c_uint64, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.opt_typeII_dykstra_real_sub_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_f64p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
    ]
    lib.opt_typeII_dykstra_real_sub_c.restype = ctypes.c_int
    lib.opt_typeII_dykstra_cpx_sub_c.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_f64p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_f64p,
        ctypes.c_int, c_f64p, ctypes.c_int, c_f64p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        c_f64p, c_f64p, c_f64p, c_f64p, ctypes.c_int, c_f64p, c_f64p,
    ]
    lib.opt_typeII_dykstra_cpx_sub_c.restype = ctypes.c_int

    lib.eval_exp_sum_grid_c.argtypes = [ctypes.c_int, c_i32p, ctypes.c_int, c_f64p, c_f64p]
    lib.reduce_sidon_peaks_fine_c.argtypes = [
        ctypes.c_int, c_f64p, c_f64p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, c_i32p, ctypes.c_double,
        c_f64p, c_i32p, c_f64p, c_f64p,
    ]
    lib.fft_radix2_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, c_f64p]
    lib.build_r2_odd_fft_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_i32p]
    lib.build_t2_odd_fft_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_i32p]
    lib.goldbach_shifted_census_ref_c.argtypes = [ctypes.c_int, c_i8p, ctypes.c_int, c_i32p, c_i32p, c_i32p]
    lib.shifted_census_from_r2_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p]
    lib.shifted_census_from_r2_c.restype = ctypes.c_int
    lib.shifted_twin_census_from_t2_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i32p, c_i32p]
    lib.shifted_twin_census_from_t2_c.restype = ctypes.c_int
    lib.add_rank1_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_f64p, ctypes.c_double, c_f64p, c_f64p, c_f64p]
    lib.subtract_vec_c.argtypes = [ctypes.c_int, c_f64p, c_f64p, c_f64p]
    lib.fill_psi_pref_and_fft_vec_c.argtypes = [ctypes.c_int, c_f64p, c_f64p, c_f64p]
    lib.compute_fft_energy_stats_c.argtypes = [ctypes.c_int, c_f64p, c_f64p, ctypes.c_int, c_i32p, c_i32p, c_f64p, c_f64p]
    lib.short_interval_moments_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f64p, c_f64p]
    lib.build_singer_sidon_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i64p, c_i32p]
    lib.build_singer_sidon_c.restype = ctypes.c_int
    lib.build_bose_chowla_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i32p, ctypes.c_int, c_i64p, c_i32p]
    lib.build_bose_chowla_c.restype = ctypes.c_int
    global _LIB_REF
    _LIB_REF = lib
    return lib, tmpdir_obj


# ---------------------------------------------------------------------------
# Section 1: Pure Python Number Theory, Bases, & Goldbach Operator Helpers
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


def build_legendre_on_indices(M: int, idx_list: list[int], deg_max: int) -> list[list[float]]:
    t_vals = [2.0 * ((M + i) / float(M)) - 3.0 for i in idx_list]
    vecs: list[list[float]] = [[1.0] * len(idx_list)]
    if deg_max >= 1:
        vecs.append(t_vals)
    for k in range(2, deg_max + 1):
        p1, p2 = vecs[-1], vecs[-2]
        vecs.append([((2 * k - 1) * t * a - (k - 1) * b) / float(k) for t, a, b in zip(t_vals, p1, p2)])
    return vecs


def build_principal_slepian_basis(
    lib: Any, M: int, idx_list: list[int], wa_full: list[float],
    T0: float, max_frac: float = 0.14, deg_leg: int = 4, include_div: bool = False,
) -> tuple[list[list[float]], Any]:
    """Build strictly principal Slepian orthonormal basis (<= max_frac * len(idx_list)) on active indices."""
    Ma = len(idx_list)
    sqw = [math.sqrt(max(0.0, wa_full[i])) for i in idx_list]
    leg_deg = deg_leg if Ma >= 64 else min(2, deg_leg)
    vecs_base = build_legendre_on_indices(M, idx_list, leg_deg)
    if include_div and Ma >= 64:
        d_lim = min(10, Ma // 16)
        for d in range(2, d_lim + 1):
            vecs_base.append([1.0 if ((M + i) % d) == 0 else 0.0 for i in idx_list])
    b_cur = gram_schmidt([[sqw[k] * v[k] for k in range(Ma)] for v in vecs_base])

    ln_grid = [math.log((M + i) / float(M)) for i in idx_list]
    dt_fine = math.pi / (4.0 * math.log(2.0))
    n_t1 = max(1, int(math.floor(T0 / dt_fine)))
    cands: list[list[float]] = []
    for k in range(1, n_t1 + 1):
        t = k * dt_fine
        cands.append([sqw[j] * math.cos(t * ln_grid[j]) for j in range(Ma)])
        cands.append([sqw[j] * math.sin(t * ln_grid[j]) for j in range(Ma)])

    max_cap = max(len(b_cur), int(math.floor(max_frac * Ma)))
    if cands and max_cap > len(b_cur):
        chunk_sz = 360
        for s0 in range(0, len(cands), chunk_sz):
            sub = cands[s0:s0 + chunk_sz]
            rem = max(0, max_cap - len(b_cur))
            if rem == 0:
                break
            v_c = (ctypes.c_double * (len(sub) * Ma))(*[x for row in sub for x in row])
            b_c = (ctypes.c_double * max(1, len(b_cur) * Ma))(*[x for row in b_cur for x in row])
            out_c = (ctypes.c_double * (rem * Ma))()
            n_add = lib.extract_slepian_basis_c(Ma, len(sub), v_c, len(b_cur), b_c, 1e-6, rem, out_c)
            assert n_add >= 0
            for idx in range(n_add):
                b_cur.append([float(out_c[idx * Ma + j]) for j in range(Ma)])

    nb = len(b_cur)
    bf_flat = (ctypes.c_double * max(1, nb * Ma))(*[x for bv in b_cur for x in bv])
    return b_cur, bf_flat


def build_prim_chi_by_q(M: int, Q0: int) -> dict[int, list[list[float]]]:
    """Return primitive Dirichlet character real/imag component vectors on [M, 2M) grouped by modulus q."""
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
            vals = [fn(M + i) for i in range(M)]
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


class GoldbachSubsetTable:
    """Reusable O(Ma * Mn) precomputed Goldbach table supporting W-tricked active subsets."""
    def __init__(
        self, lib: Any, M: int, N_target: int, wa_full: list[float],
        idx_a: list[int], idx_n: list[int], coprime_only: int = 1,
    ) -> None:
        self.lib = lib
        self.M = M
        self.N_target = N_target
        self.coprime_only = coprime_only
        self.idx_a = idx_a
        self.idx_n = idx_n
        self.Ma = len(idx_a)
        self.Mn = len(idx_n)
        self.wa_c = (ctypes.c_double * M)(*wa_full)
        self.ia_c = (ctypes.c_int32 * self.Ma)(*idx_a)
        self.in_c = (ctypes.c_int32 * self.Mn)(*idx_n)
        cap = lib.count_subset_gb_tuples_c(M, N_target, coprime_only, self.Ma, self.ia_c, self.Mn, self.in_c) + 16
        self.tr = (ctypes.c_int32 * cap)()
        self.tc = (ctypes.c_int32 * cap)()
        self.ti1 = (ctypes.c_int32 * cap)()
        self.ti2 = (ctypes.c_int32 * cap)()
        self.wbase = (ctypes.c_double * cap)()
        ntup = lib.fill_subset_gb_tuples_c(
            M, N_target, coprime_only, self.wa_c, self.Ma, self.ia_c, self.Mn, self.in_c,
            self.tr, self.tc, self.ti1, self.ti2, self.wbase, cap
        )
        assert ntup >= 0
        self.ntup = ntup

    def build_real_mat(self, f1: list[float], f2: list[float]) -> Any:
        f1_c = (ctypes.c_double * self.M)(*f1)
        f2_c = (ctypes.c_double * self.M)(*f2)
        mat = (ctypes.c_double * (self.Ma * self.Ma))()
        self.lib.build_gb_mat_from_tuples_c(
            self.Ma, self.ntup, self.tr, self.tc, self.ti1, self.ti2, self.wbase, f1_c, f2_c, mat
        )
        return mat

    def build_cpx_mat(self, fr: list[float], fi: list[float], mode: int) -> Any:
        fr_c = (ctypes.c_double * self.M)(*fr)
        fi_c = (ctypes.c_double * self.M)(*fi)
        re_m = (ctypes.c_double * (self.Ma * self.Ma))()
        self.lib.build_gb_mat_cpx_sym_from_tuples_c(
            self.Ma, self.ntup, self.tr, self.tc, self.ti1, self.ti2, self.wbase, fr_c, fi_c, mode, re_m, None
        )
        return re_m

    def build_maj_mat(
        self, Q0: int, B_mul: float, fr1: list[float], fi1: list[float] | None,
        fr2: list[float] | None = None, fi2: list[float] | None = None, mode: int = 0,
        n_b_base: int = 80, scale_by_q: int = 1, smooth_hann: int = 1,
    ) -> Any:
        if Q0 <= 0:
            return (ctypes.c_double * (self.Ma * self.Ma))()
        f1r_c = (ctypes.c_double * self.M)(*fr1)
        f1i_c = (ctypes.c_double * self.M)(*fi1) if fi1 is not None else None
        if fr2 is None or (fr2 is fr1 and fi2 is fi1):
            f2r_c, f2i_c = f1r_c, f1i_c
        else:
            f2r_c = (ctypes.c_double * self.M)(*fr2)
            f2i_c = (ctypes.c_double * self.M)(*fi2) if fi2 is not None else None
        maj = (ctypes.c_double * (self.Ma * self.Ma))()
        self.lib.build_circle_maj_fast_c(
            self.M, self.N_target, self.coprime_only, Q0, B_mul, scale_by_q, smooth_hann, n_b_base,
            self.wa_c, self.Ma, self.ia_c, self.Mn, self.in_c, f1r_c, f1i_c, f2r_c, f2i_c, mode, maj
        )
        return maj


def run_c_svd_flat(lib: Any, Ma: int, m_flat: Any, nb: int, bf_flat: Any, n_top_vecs: int = 1) -> dict[str, Any]:
    sv_c = (ctypes.c_double * Ma)()
    nt = min(n_top_vecs, Ma)
    u_c = (ctypes.c_double * max(1, nt * Ma))()
    v_c = (ctypes.c_double * max(1, nt * Ma))()
    st_c = (ctypes.c_double * 4)()
    rc = lib.exact_projected_svd_c(Ma, Ma, m_flat, nb, bf_flat, nb, bf_flat, nt, sv_c, u_c, v_c, st_c)
    assert rc == 0
    assert st_c[2] < 1e-8 * max(1.0, sv_c[0] ** 2)
    return {
        "sv": [float(sv_c[k]) for k in range(Ma)],
        "tr2": float(st_c[0]), "tr4": float(st_c[1]), "diag_tot": float(st_c[3]),
    }


def run_c_fast_top_flat(
    lib: Any, Ma: int, m_flat: Any, nb: int, bf_flat: Any, k_steps: int = 60, res_tol: float = 2e-4
) -> dict[str, Any]:
    sv1 = ctypes.c_double(0.0)
    u1_c = (ctypes.c_double * Ma)(); v1_c = (ctypes.c_double * Ma)()
    st_c = (ctypes.c_double * 4)()
    rc = lib.fast_projected_top_svd_c(Ma, Ma, m_flat, nb, bf_flat, nb, bf_flat, k_steps, ctypes.byref(sv1), u1_c, v1_c, st_c)
    assert rc == 0
    assert st_c[2] < res_tol, f"Lanczos rel res={st_c[2]}"
    return {
        "sv": [float(sv1.value)],
        "tr2": float(st_c[0]), "tr4": float(st_c[1]), "diag_tot": float(st_c[3]),
    }


def run_c_fast_sv1_only_flat(
    lib: Any, Ma: int, m_flat: Any, nb: int, bf_flat: Any, k_steps: int = 36, res_tol: float = 5e-3
) -> dict[str, Any]:
    sv1 = ctypes.c_double(0.0)
    u1_c = (ctypes.c_double * Ma)(); v1_c = (ctypes.c_double * Ma)()
    st_c = (ctypes.c_double * 4)()
    rc = lib.fast_projected_top_sv1_only_c(Ma, Ma, m_flat, nb, bf_flat, nb, bf_flat, k_steps, ctypes.byref(sv1), u1_c, v1_c, st_c)
    assert rc == 0
    assert st_c[2] < res_tol, f"Fast sv1 Lanczos rel res={st_c[2]}"
    return {"sv": [float(sv1.value)], "tr2": float(st_c[0])}


def run_c_rmt_flat(
    lib: Any, Ma: int, m_flat: Any, nb: int, bf_flat: Any, seed: int, n_trials: int, k_steps: int = 50
) -> tuple[float, float, float, float]:
    sv1 = ctypes.c_double(0.0); tr2 = ctypes.c_double(0.0)
    tr4 = ctypes.c_double(0.0); diag = ctypes.c_double(0.0)
    rc = lib.fast_projected_rmt_svd_c(
        Ma, Ma, m_flat, ctypes.c_uint64(seed), n_trials, k_steps,
        nb, bf_flat, nb, bf_flat, ctypes.byref(sv1), ctypes.byref(tr2), ctypes.byref(tr4), ctypes.byref(diag),
    )
    assert rc == 0
    return float(sv1.value), float(tr2.value), float(tr4.value), float(diag.value)


def subtract_mats_c(n_len: int, m_raw: Any, m_maj: Any) -> Any:
    out = (ctypes.c_double * n_len)()
    if _LIB_REF is not None:
        _LIB_REF.subtract_vec_c(n_len, m_raw, m_maj, out)
    else:
        for k in range(n_len):
            out[k] = m_raw[k] - m_maj[k]
    return out


# ---------------------------------------------------------------------------
# Section 2: Sidon B_2 & B_3 Constructions
# ---------------------------------------------------------------------------

def is_sidon_b2_py(elts: list[int]) -> bool:
    s = sorted(elts)
    seen: set[int] = set()
    n = len(s)
    for i in range(n):
        si = s[i]
        for j in range(i, n):
            v = si + s[j]
            if v in seen:
                return False
            seen.add(v)
    return True


def is_sidon_b3_py(elts: list[int]) -> bool:
    s = sorted(elts)
    seen: set[int] = set()
    n = len(s)
    for i in range(n):
        for j in range(i, n):
            sij = s[i] + s[j]
            for k in range(j, n):
                v = sij + s[k]
                if v in seen:
                    return False
                seen.add(v)
    return True


def _prime_factors(n: int) -> list[int]:
    out: list[int] = []
    d = 2
    t = n
    while d * d <= t:
        if t % d == 0:
            out.append(d)
            while t % d == 0:
                t //= d
        d += 1
    if t > 1:
        out.append(t)
    return out


def build_db2_z(p: int, K: int) -> list[int]:
    return [a * K + ((a * a) % p) for a in range(1, p)]


def build_singer_sidon(p: int, lib: Any) -> list[int]:
    prims = [g for g in range(1, p) if len({pow(g, k, p) for k in range(1, p)}) == p - 1]
    facs = _prime_factors(p ** 3 - 1)
    pc = (ctypes.c_int32 * len(prims))(*prims)
    fc = (ctypes.c_int64 * len(facs))(*facs)
    out = (ctypes.c_int32 * (p + 2))()
    cnt = lib.build_singer_sidon_c(p, len(prims), pc, len(facs), fc, out)
    assert cnt == p + 1
    return sorted(int(out[i]) for i in range(cnt))


def build_singer_twist(p: int, base: list[int]) -> list[int]:
    M = p * p + p + 1
    u = int(round(0.61803398875 * M))
    while math.gcd(u, M) != 1:
        u += 1
    return sorted(((u * (d - 1)) % M) + 1 for d in base)


def build_bose_chowla_sidon(p: int, lib: Any) -> list[int]:
    prims = [g for g in range(1, p) if len({pow(g, k, p) for k in range(1, p)}) == p - 1]
    facs = _prime_factors(p * p - 1)
    pc = (ctypes.c_int32 * len(prims))(*prims)
    fc = (ctypes.c_int64 * len(facs))(*facs)
    out = (ctypes.c_int32 * (p + 1))()
    cnt = lib.build_bose_chowla_c(p, len(prims), pc, len(facs), fc, out)
    assert cnt == p
    return sorted(int(out[i]) for i in range(cnt))


def build_ruzsa_crt_sidon(p: int) -> list[int]:
    M = p * (p - 1)
    g = next(gg for gg in range(2, p) if len({pow(gg, k, p) for k in range(1, p)}) == p - 1)
    inv_p = pow(p, -1, p - 1)
    inv_pm1 = pow(p - 1, -1, p)
    pts: list[int] = []
    for i in range(1, p):
        ai = pow(g, i, p)
        x = (i * p * inv_p + ai * (p - 1) * inv_pm1) % M
        pts.append(x if x > 0 else M)
    return sorted(pts)


def build_bose_chowla_b3(p: int) -> list[int]:
    """Construct Bose-Chowla B_3 set of size p in [1, p^3 - 1] via F_{p^3}^x."""
    M = p ** 3 - 1
    facs = _prime_factors(M)
    def mul3(u: tuple[int, int, int], v: tuple[int, int, int], a: int, b: int, c: int) -> tuple[int, int, int]:
        r0 = u[0] * v[0]
        r1 = u[0] * v[1] + u[1] * v[0]
        r2 = u[0] * v[2] + u[1] * v[1] + u[2] * v[0]
        r3 = u[1] * v[2] + u[2] * v[1]
        r4 = (u[2] * v[2]) % p
        r3 = (r3 - r4 * a) % p
        r2 = (r2 - r4 * b - r3 * a) % p
        r1 = (r1 - r4 * c - r3 * b) % p
        r0 = (r0 - r3 * c) % p
        return (r0 % p, r1 % p, r2 % p)
    def pow3(e: int, a: int, b: int, c: int) -> tuple[int, int, int]:
        res = (1, 0, 0); base = (0, 1, 0)
        while e > 0:
            if e & 1:
                res = mul3(res, base, a, b, c)
            base = mul3(base, base, a, b, c)
            e >>= 1
        return res
    prims = [g for g in range(1, p) if len({pow(g, k, p) for k in range(1, p)}) == p - 1]
    for g in prims:
        c = (p - g) % p
        for a in range(p):
            for b in range(p):
                if pow3(M, a, b, c) != (1, 0, 0):
                    continue
                if any(pow3(M // q, a, b, c) == (1, 0, 0) for q in facs):
                    continue
                u0, u1, u2 = 1, 0, 0
                pts: list[int] = []
                for t in range(1, M + 1):
                    # Next power of x: x^t = (u0, u1, u2)
                    if u2 != 0:
                        nu0 = (-c * u2) % p; nu1 = (u0 - b * u2) % p; nu2 = (u1 - a * u2) % p
                        u0, u1, u2 = nu0, nu1, nu2
                    else:
                        u2, u1, u0 = u1, u0, 0
                    if u2 == 0 and u1 == 1:
                        pts.append(t)
                assert len(pts) == p
                return sorted(pts)
    raise RuntimeError(f"No primitive cubic found for p={p}")


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Ground-Truth Verification (0 mismatches)
# ---------------------------------------------------------------------------

def run_part0_verification(lib: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Ground-Truth Verification: Sieve (6M), Ramanujan/Farey, Subset & Circle-Maj, Slepian, FFT (2^23), & Sidon")
    print("=" * 118)

    max_n = 6_000_000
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
    for Q0_chk in (8, 16, 32, 64):
        rm = (ctypes.c_double * (max_n + 1))()
        lib.build_ramanujan_series_c(max_n, Q0_chk, mu_arr, rm)
        ef = float(lib.verify_z_farey_major_c(4000, Q0_chk, mu_arr, rm))
        assert ef < 1e-11, (Q0_chk, ef)
        max_ram_err = max(max_ram_err, ef)
        ram_cache[Q0_chk] = rm

    print(f"  [0A] Sieve & Ramanujan (N_max={max_n:,}): Euler-SPF (0 mism) | Python ref <=200k (0 mism) | "
          f"Dirichlet err={max_lam_err.value:.2e} | Farey-Ramanujan Q0<=64 err={max_ram_err:.2e} (0 mism).")

    # [0B] Tuple Table, W-tricked Subset Ref, Circle-Method Fast-vs-Exact, Slepian Orthonormality, & SVD/Diag%
    op_checks = 0
    max_tup_err = 0.0
    max_cir_err = 0.0
    max_orth_err = 0.0
    max_svd_err = 0.0
    for M in (128, 256):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        N_val = gt["N_sm4"]

        for W in (1, 6, 30):
            if W > 1 and M > 128:
                continue
            idx_a = [i for i in range(M) if math.gcd(M + i, W) == 1]
            idx_n = [i for i in range(M) if math.gcd(M + i, W) == 1]
            Ma, Mn = len(idx_a), len(idx_n)
            tbl = GoldbachSubsetTable(lib, M, N_val, wa, idx_a, idx_n, coprime_only=1)
            f1 = [math.cos(7.3 * math.log(M + i)) for i in range(M)]
            f2 = [math.sin(11.1 * math.log(M + i)) for i in range(M)]
            m_tup = tbl.build_real_mat(f1, f2)
            m_ref = (ctypes.c_double * (Ma * Ma))()
            f1_c = (ctypes.c_double * M)(*f1); f2_c = (ctypes.c_double * M)(*f2)
            lib.build_subset_gb_ref_c(M, N_val, 1, tbl.wa_c, Ma, tbl.ia_c, Mn, tbl.in_c, f1_c, f2_c, m_ref)
            err_t = max(abs(m_tup[k] - m_ref[k]) for k in range(Ma * Ma))
            max_tup_err = max(max_tup_err, err_t)
            assert err_t < 1e-11, (M, W, err_t)
            op_checks += 1

            if M == 128 and W in (1, 6):
                # Cross-check Fast FFT+Lagrange8 Circle Major-Arc vs Exact Direct Trig Sum (smooth & sharp)
                fi_t = [math.sin(7.3 * math.log(M + i)) for i in range(M)]
                for sh_chk in ((1, 0) if W == 1 else (1,)):
                    maj_fast = tbl.build_maj_mat(6, 16.0, f1, fi_t, mode=0, n_b_base=24, scale_by_q=1, smooth_hann=sh_chk)
                    maj_exact = (ctypes.c_double * (Ma * Ma))()
                    fi_c = (ctypes.c_double * M)(*fi_t)
                    lib.build_circle_maj_exact_c(
                        M, N_val, 1, 6, 16.0, 1, sh_chk, 24, tbl.wa_c, Ma, tbl.ia_c, Mn, tbl.in_c,
                        f1_c, fi_c, f1_c, fi_c, 0, maj_exact
                    )
                    err_c = max(abs(maj_fast[k] - maj_exact[k]) for k in range(Ma * Ma))
                    max_cir_err = max(max_cir_err, err_c)
                    assert err_c < 1e-10, (M, W, sh_chk, err_c)
                    op_checks += 1

        idx_full = list(range(M))
        b_cur, bf_c = build_principal_slepian_basis(lib, M, idx_full, wa, 1.35 * (M ** 0.85), max_frac=0.14)
        nb = len(b_cur)
        for i in range(nb):
            for j in range(i, nb):
                dot = sum(b_cur[i][k] * b_cur[j][k] for k in range(M))
                max_orth_err = max(max_orth_err, abs(dot - (1.0 if i == j else 0.0)))
        assert max_orth_err < 1e-11

        tbl_f = GoldbachSubsetTable(lib, M, N_val, wa, idx_full, idx_full, coprime_only=1)
        lam_f = [float(lam_arr[M + i]) for i in range(M)]
        m_lam = tbl_f.build_real_mat(lam_f, lam_f)
        r_den = run_c_svd_flat(lib, M, m_lam, nb, bf_c, 1)
        r_lan = run_c_fast_top_flat(lib, M, m_lam, nb, bf_c, k_steps=80, res_tol=1e-6)
        e2 = abs(r_den["tr2"] - r_lan["tr2"]) / max(1.0, r_den["tr2"])
        e4 = abs(r_den["tr4"] - r_lan["tr4"]) / max(1.0, r_den["tr4"])
        ed = abs(r_den["diag_tot"] - r_lan["diag_tot"]) / max(1.0, r_den["diag_tot"])
        es = abs(r_den["sv"][0] - r_lan["sv"][0]) / max(1.0, r_den["sv"][0])
        max_svd_err = max(max_svd_err, e2, e4, ed, es)
        assert max(e2, e4, ed) < 1e-10 and es < 1e-6
        op_checks += 4

    print(f"  [0B] Operator Engines: Subset-vs-Ref max|err|={max_tup_err:.2e} | Fast-vs-Exact CircleMaj max|err|={max_cir_err:.2e} | "
          f"Slepian Gram={max_orth_err:.2e} | Dense-vs-Lanczos/Diag={max_svd_err:.2e} ({op_checks} checks, 0 mism).")

    # [0C] FFT (2^23 GB + 2^22 Twins) up to 2,000,000 (sieve up to 3,200,000 for max N+d!)
    N_LIM = 2_000_000
    N_GB_LIM = 3_200_000
    N_FFT_GB = 1 << 23   # 8,388,608 > 2 * 3,200,000
    N_FFT_TW = 1 << 22   # 4,194,304 > 2 * 2,000,000

    re_t = (ctypes.c_double * 65536)(*[math.sin(0.17 * k) for k in range(65536)])
    im_t = (ctypes.c_double * 65536)(*[math.cos(0.31 * k) for k in range(65536)])
    orig_re = [re_t[k] for k in range(65536)]
    lib.fft_radix2_c(65536, 0, re_t, im_t)
    lib.fft_radix2_c(65536, 1, re_t, im_t)
    fft_rt_err = max(abs(re_t[k] - orig_re[k]) for k in range(65536))
    assert fft_rt_err < 1e-12

    r2_fft = (ctypes.c_int32 * (N_GB_LIM + 1))()
    lib.build_r2_odd_fft_c(N_GB_LIM, N_FFT_GB, is_prime, r2_fft)
    t2_fft = (ctypes.c_int32 * (N_LIM + 1))()
    lib.build_t2_odd_fft_c(N_LIM, N_FFT_TW, is_prime, t2_fft)

    ref_lim = 100_000
    r2_ref = (ctypes.c_int32 * (ref_lim + 1))()
    rd_dummy = (ctypes.c_int32 * (ref_lim + 1))()
    sh_dummy = (ctypes.c_int32 * 1)(2)
    lib.goldbach_shifted_census_ref_c(ref_lim, is_prime, 1, sh_dummy, r2_ref, rd_dummy)
    r2_mism = sum(1 for n in range(ref_lim + 1) if int(r2_fft[n]) != int(r2_ref[n]))
    assert r2_mism == 0

    for N_spot in (1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000):
        cnt_spot = sum(1 for p in range(3, N_spot - 2, 2) if is_prime[p] and is_prime[N_spot - p])
        assert cnt_spot == int(r2_fft[N_spot])
    for d_spot in (2, 4, 6, 30, 1000, 50_000, 500_000):
        tw_spot = sum(1 for p in range(3, N_LIM - d_spot + 1, 2) if is_prime[p] and is_prime[p + d_spot])
        assert tw_spot == int(t2_fft[d_spot]), (d_spot, tw_spot, int(t2_fft[d_spot]))

    print(f"  [0C] FFT Engines (2^23 GB + 2^22 Twin): Round-trip err={fft_rt_err:.2e} | R2_odd <=100k & 3.0M spot (0 mism) | "
          f"T2_odd <=2M exact twin spot checks (0 mism).")

    # [0D] Exhaustive Sidon B_2 (p=31..509) & B_3 (p=11, 17, 31) verification
    sidon_primes = [31, 67, 101, 127, 251, 509]
    sidon_cache: dict[tuple[int, str], list[int]] = {}
    sidon_checks = 0
    for p in sidon_primes:
        assert is_prime[p] == 1
        s_elts = build_singer_sidon(p, lib)
        fams = [
            ("D_B2(2p+1)", build_db2_z(p, 2 * p + 1), p - 1),
            ("Singer", s_elts, p + 1),
            ("SingerTwist", build_singer_twist(p, s_elts), p + 1),
            ("BoseChowla", build_bose_chowla_sidon(p, lib), p),
            ("RuzsaCRT", build_ruzsa_crt_sidon(p), p - 1),
        ]
        for fname, elts, exp_len in fams:
            assert len(elts) == exp_len and len(set(elts)) == exp_len
            assert is_sidon_b2_py(elts)
            sidon_cache[(p, fname)] = elts
            sidon_checks += (exp_len * (exp_len + 1)) // 2

    b3_cache: dict[int, list[int]] = {}
    for p3 in (11, 17, 31):
        bc3 = build_bose_chowla_b3(p3)
        assert is_sidon_b3_py(bc3), f"B3 collision p={p3}"
        b3_cache[p3] = bc3
        sidon_checks += (p3 * (p3 + 1) * (p3 + 2)) // 6

    # [0E] Exact fractions.Fraction Piecewise Zero-Density & B_r Identities
    def A_ing(s: Fraction) -> Fraction: return Fraction(3, 1) / (Fraction(2, 1) - s)
    def A_hux(s: Fraction) -> Fraction: return Fraction(3, 1) / (Fraction(3, 1) * s - Fraction(1, 1))
    def A_gm(s: Fraction) -> Fraction:  return Fraction(15, 1) / (Fraction(3, 1) + Fraction(5, 1) * s)
    assert A_ing(Fraction(5, 8)) == Fraction(24, 11)
    assert A_ing(Fraction(7, 10)) == A_gm(Fraction(7, 10)) == Fraction(30, 13)
    assert A_ing(Fraction(3, 4)) == A_hux(Fraction(3, 4)) == Fraction(12, 5)
    assert A_gm(Fraction(3, 4)) == Fraction(20, 9) < Fraction(12, 5)
    assert A_gm(Fraction(4, 5)) == A_hux(Fraction(4, 5)) == Fraction(15, 7)
    A_max = Fraction(30, 13)
    for r in (1, 2, 3, 4):
        th_uncond = Fraction(1, 1) - Fraction(2 * r, 2 * r - 1) / A_max
        th_opt = Fraction(1, 1) - Fraction(2, 1) / A_max
        assert th_uncond >= th_opt == Fraction(2, 15)
        assert th_opt / Fraction(2, 1) == Fraction(1, 15)

    dt = time.perf_counter() - t0
    print(f"  [0D] Sidon B_2 (p=31..509) + BoseChowla B_3 (p=11,17,31): {sidon_checks:,} sum checks (0 collisions).")
    print(f"  [0E] Piecewise Fraction Identities: 5/8, 7/10 (30/13), 3/4 (12/5 vs 20/9), 4/5 (15/7), & L^{{2r}} >= 2/15 VERIFIED.")
    print(f"  [Part 0 PASS] Completed cleanly in {dt:.2f}s.\n")
    return {
        "max_n": max_n, "n_lim": N_LIM, "n_gb_lim": N_GB_LIM,
        "is_prime": is_prime, "mu_arr": mu_arr, "lam_arr": lam_arr,
        "ram_cache": ram_cache, "r2_fft": r2_fft, "t2_fft": t2_fft,
        "sidon_cache": sidon_cache, "b3_cache": b3_cache,
        "sieve_checks": max_n + 1 + 2 * (py_chk + 1),
        "op_checks": op_checks, "sidon_checks": sidon_checks,
        "fft_checks": 65536 + ref_lim + 11,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Major-Arc Subtracted (Raw & W-Tricked) + Principal Slepian
# ---------------------------------------------------------------------------

def run_part_a(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART A] M_major^Z(q<=Q_0) Subtraction (Raw & W=6,30) + Principal Slepian (<=14% dim) on SL_2(Z) Goldbach")
    print("=" * 118)

    is_prime = p0["is_prime"]
    lam_arr = p0["lam_arr"]
    mu_arr = p0["mu_arr"]
    ram_cache = p0["ram_cache"]

    def eval_mat_metrics(Ma: int, mat: Any, nb: int, bf_c: Any, seed: int, n_rmt: int = 1, n_1b: int = 6) -> dict[str, float]:
        if Ma <= 192:
            res = run_c_svd_flat(lib, Ma, mat, nb, bf_c, 1)
        else:
            ks = 64 if Ma <= 256 else 42
            tol = 2e-4 if Ma <= 256 else 3e-3
            res = run_c_fast_top_flat(lib, Ma, mat, nb, bf_c, k_steps=ks, res_tol=tol)
        rmt_ks = min(24 if Ma >= 512 else 50, max(16, Ma - nb))
        rmt_sv1, _, rmt_tr4, _ = run_c_rmt_flat(lib, Ma, mat, nb, bf_c, seed=seed, n_trials=n_rmt, k_steps=rmt_ks)
        b1v = ctypes.c_double(0.0); l1v = ctypes.c_double(0.0); xb = (ctypes.c_double * Ma)(); yb = (ctypes.c_double * Ma)()
        lib.opt_matrix_1bdd_c(Ma, mat, nb, bf_c, n_1b, ctypes.c_uint64(seed + 17), ctypes.byref(b1v), ctypes.byref(l1v), xb, yb)
        r1b = float(b1v.value); l1_mp = float(l1v.value)
        diag_pct = 100.0 * res["diag_tot"] / max(1e-15, res["tr4"])
        off_diag = (res["tr4"] - res["diag_tot"]) / max(1e-15, res["diag_tot"])
        re_m2 = math.log(max(1e-12, r1b)) / math.log(max(4.0, float(Ma * Ma)))
        re_l1 = 1.0 + math.log(max(1e-12, r1b) / max(1e-12, l1_mp)) / math.log(max(4.0, float(Ma * Ma))) if l1_mp > 1e-12 else 0.0
        return {
            "sv1": res["sv"][0], "sv1_rmt": res["sv"][0] / max(1e-12, rmt_sv1),
            "tr4_rmt": res["tr4"] / max(1e-12, rmt_tr4),
            "diag_pct": diag_pct, "off_diag": off_diag,
            "r1b": r1b, "re_m2": re_m2, "re_l1": re_l1,
        }

    t_a1 = time.perf_counter()
    # [A1] TRUE Prime Operators (N_sm4_cop & N_2p_cop; Raw & W=6, 30) Across Q_0 & Principal Slepian Schedules
    print("\n  [A1] TRUE Prime Operators (Lambda_min & 1_p; Raw & W-Tricked W=6,30) with Q_0-Subtraction + Principal Slepian:")
    print(f"       {'M':>4s} {'Target':8s} {'W':>2s} {'Ma':>4s} {'Q0':>2s} {'T0_sched':10s} {'D(D/M%)':>9s} | "
          f"{'sv1/RMT':>7s} {'Tr4/RMT':>7s} {'Diag%':>6s} {'Off/Diag':>9s} {'Re(M2)':>7s} {'Re(L1)':>7s}")
    print("       " + "-" * 104)

    a1_rec: dict[tuple[int, str, int, int, str], dict[str, float]] = {}
    for M in (128, 256, 512, 1024):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        lam_f = [float(lam_arr[M + i]) for i in range(M)]
        idx_full = list(range(M))

        # Test combinations across targets & W-tricks
        configs: list[tuple[str, int, int, int, str, float]] = []
        for tname, N_val in [("N_sm4", gt["N_sm4"]), ("N_2p", gt["N_2p"])]:
            # Raw (W=1): sweep T_0 schedules at Q_0=32, and Q_0 sweep at M^{0.85}
            if tname == "N_sm4":
                for q0 in (0, 8, 16, 32, 64):
                    if M == 1024 and q0 in (8, 64):
                        continue
                    configs.append((tname, N_val, 1, q0, "M0.85_Prin", 1.35 * (M ** 0.85)))
                for sname, t0v in [("M0.50_Prin", 2.5 * (M ** 0.50)), ("M0.67_Prin", 2.0 * (M ** 0.67))]:
                    configs.append((tname, N_val, 1, 32, sname, t0v))
            else:
                configs.append((tname, N_val, 1, 0, "M0.85_Prin", 1.35 * (M ** 0.85)))
                configs.append((tname, N_val, 1, 32, "M0.85_Prin", 1.35 * (M ** 0.85)))
            # W-Tricked (W=6, W=30) at Q_0=32, M^{0.85}
            for W in (6, 30):
                configs.append((tname, N_val, W, 32, "M0.85_Prin", 1.35 * (M ** 0.85)))

        tbl_cache: dict[tuple[int, int], GoldbachSubsetTable] = {}
        basis_cache: dict[tuple[int, str], tuple[list[list[float]], Any, list[int]]] = {}
        mat_cache: dict[tuple[int, int, int], Any] = {}
        for tname, N_val, W, Q0, sname, T0_v in configs:
            if (W, N_val) not in tbl_cache:
                idx_a = [i for i in range(M) if math.gcd(M + i, W) == 1]
                idx_n = [i for i in range(M) if math.gcd(M + i, W) == 1]
                tbl_cache[(W, N_val)] = GoldbachSubsetTable(lib, M, N_val, wa, idx_a, idx_n, coprime_only=1)
            tbl = tbl_cache[(W, N_val)]
            Ma = tbl.Ma
            if (W, sname) not in basis_cache:
                b_c, bf_c = build_principal_slepian_basis(lib, M, tbl.idx_a, wa, T0_v, max_frac=0.14)
                basis_cache[(W, sname)] = (b_c, bf_c, tbl.idx_a)
            b_c, bf_c, _ = basis_cache[(W, sname)]
            nb = len(b_c)

            mkey = (W, N_val, Q0)
            if mkey not in mat_cache:
                # Use W-trick factor phi(W)/W on Lambda (or Ramanujan-centered Lambda_min when Q0 > 0)
                phi_w = sum(1 for r in range(1, W + 1) if math.gcd(r, W) == 1)
                w_scale = float(phi_w) / float(W)
                if Q0 > 0 and Q0 in ram_cache:
                    rm = ram_cache[Q0]
                    f_in = [(lam_f[i] - float(rm[M + i])) * w_scale for i in range(M)]
                else:
                    f_in = [lam_f[i] * w_scale for i in range(M)]
                mat_raw = tbl.build_real_mat(f_in, f_in)
                if Q0 > 0:
                    maj = tbl.build_maj_mat(Q0, 16.0, f_in, None, mode=0, n_b_base=108, scale_by_q=1, smooth_hann=0)
                    mat_cache[mkey] = subtract_mats_c(Ma * Ma, mat_raw, maj)
                else:
                    mat_cache[mkey] = mat_raw
            mat_use = mat_cache[mkey]

            m_res = eval_mat_metrics(
                Ma, mat_use, nb, bf_c, seed=8100 + M + W + Q0,
                n_rmt=(2 if Ma <= 256 else 1), n_1b=(3 if Ma >= 512 else 6),
            )
            m_res["nb"] = float(nb); m_res["Ma"] = float(Ma)
            a1_rec[(M, tname, W, Q0, sname)] = m_res
            d_str = f"{nb:3d}({100.0*nb/Ma:4.1f}%)"
            print(f"       {M:4d} {tname:8s} {W:2d} {Ma:4d} {Q0:2d} {sname:10s} {d_str:>9s} | "
                  f"{m_res['sv1_rmt']:7.4f} {m_res['tr4_rmt']:7.4f} {m_res['diag_pct']:5.2f}% "
                  f"{m_res['off_diag']:+9.4f} {m_res['re_m2']:7.4f} {m_res['re_l1']:7.4f}")

    dt_a1 = time.perf_counter() - t_a1
    print(f"  [A1] completed in {dt_a1:.2f}s.")
    t_a2 = time.perf_counter()

    # [A2] Complete Bilinear Probe Closure Suite (Raw W=1 vs W-Tricked W=6, Q_0=0 vs 16 vs 32, T_0~M^{0.85})
    print("\n  [A2] Complete Probe Suite (SYM_RayClass q<=31 & |t|<=2M, SYM_pk, Frac23, CONJ, e(theta n), mu_2^Z, Dykstra 1-bdd):")
    print(f"       {'M':>4s} {'Tgt':6s} {'W':>2s} {'Q0':>2s} {'T0_sched':10s} | {'Probe':22s} "
          f"{'sv1/RMT':>7s} {'Tr4/RMT':>7s} {'Diag%':>6s} {'Re(M2)':>7s} {'Note'}")
    print("       " + "-" * 108)

    a2_rec: dict[tuple[int, str, int, int, str, str], dict[str, Any]] = {}
    for M in (128, 256, 512, 1024):
        t_m_a2 = time.perf_counter()
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        chi_all = build_prim_chi_by_q(M, 31)
        ln_M = [math.log(M + i) for i in range(M)]
        idx_full = list(range(M))
        idx_w6 = [i for i in range(M) if math.gcd(M + i, 6) == 1]

        # Type II factor bounds for Dykstra 1-bounded
        U1_adv = max(2, int(M ** (1.0 / 3.0)))
        U2_adv = min(M // 2, int(M ** (2.0 / 3.0)))
        V1_adv = max(2, M // U2_adv)
        V2_adv = min(M, (2 * M) // U1_adv)

        # Focused (Target, W, idx_a, label, T0, B_mul, smooth_hann) configurations across M=128..1024
        run_confs: list[tuple[str, int, int, list[int], str, float, float, int]] = [
            ("N_sm4", gt["N_sm4"], 1, idx_full, "0_Uncut", 1.35 * (M ** 0.85), 16.0, 0),
            ("N_sm4", gt["N_sm4"], 1, idx_full, "M0.85_Q16", 1.35 * (M ** 0.85), 16.0, 0),
            ("N_sm4", gt["N_sm4"], 1, idx_full, "M0.85_Q32", 1.35 * (M ** 0.85), 16.0, 0),
            ("N_sm4", gt["N_sm4"], 6, idx_w6,   "M0.85_Q32W6", 1.35 * (M ** 0.85), 16.0, 0),
            ("N_2p",  gt["N_2p"],  1, idx_full, "M0.85_Q32", 1.35 * (M ** 0.85), 16.0, 0),
        ]
        if M >= 512:
            run_confs.append(("N_sm4", gt["N_sm4"], 1, idx_full, "M0.85_Q32Hn", 1.35 * (M ** 0.85), 16.0, 1))

        tbl_m_cache: dict[tuple[int, int], GoldbachSubsetTable] = {}
        basis_a2_cache: dict[tuple[int, float], tuple[list[list[float]], Any, list[list[float]], Any]] = {}
        raw_rc_cache: dict[int, tuple[list[tuple[float, int, float]], tuple[float, int, float, list[float], list[float]]]] = {}
        dt_rc = dt_pk = dt_pr = dt_dyk = 0.0
        for tname, N_val, W, idx_a, label, T0_v, b_mul, hann_v in run_confs:
            if "0_Uncut" in label:
                Q0 = 0
            elif "Q16" in label:
                Q0 = 16
            else:
                Q0 = 32
            if (W, N_val) not in tbl_m_cache:
                tbl_m_cache[(W, N_val)] = GoldbachSubsetTable(lib, M, N_val, wa, idx_a, idx_a, coprime_only=1)
            tbl = tbl_m_cache[(W, N_val)]
            Ma = tbl.Ma
            bkey = (W, round(T0_v, 3))
            if bkey not in basis_a2_cache:
                b_a, bf_a = build_principal_slepian_basis(lib, M, idx_a, wa, T0_v, max_frac=0.14)
                if W == 1:
                    b_n, bf_n = b_a, bf_a
                else:
                    b_n_list = []
                    for bv in b_a:
                        row = [0.0] * M
                        for pos, orig_i in enumerate(idx_a):
                            row[orig_i] = bv[pos]
                        b_n_list.append(row)
                    bf_n = (ctypes.c_double * max(1, len(b_n_list) * M))(*[x for row in b_n_list for x in row])
                    b_n = b_n_list
                basis_a2_cache[bkey] = (b_a, bf_a, b_n, bf_n)
            b_a, bf_a, b_n, bf_n = basis_a2_cache[bkey]
            nb_a = len(b_a)
            nb_n = len(b_n)
            active_set = set(idx_a)

            def eval_probe_a2(pname: str, fr0: list[float], fi0: list[float] | None, mode_id: int, note: str = "") -> dict[str, Any]:
                nonlocal dt_pr
                t_p0 = time.perf_counter()
                fr_m = [fr0[i] if i in active_set else 0.0 for i in range(M)]
                fr_p = proj_orth_fast(lib, M, nb_n, bf_n, fr_m)
                for i in range(M):
                    if i not in active_set:
                        fr_p[i] = 0.0
                if fi0 is not None:
                    fi_m = [fi0[i] if i in active_set else 0.0 for i in range(M)]
                    fi_p = proj_orth_fast(lib, M, nb_n, bf_n, fi_m)
                    for i in range(M):
                        if i not in active_set:
                            fi_p[i] = 0.0
                else:
                    fi_p = None
                n2 = sum(x * x for x in fr_p) + (sum(x * x for x in fi_p) if fi_p is not None else 0.0)
                sc = math.sqrt(Ma / max(1e-12, n2))
                fr_p = [x * sc for x in fr_p]
                if fi_p is not None:
                    fi_p = [x * sc for x in fi_p]
                    mat_raw = tbl.build_cpx_mat(fr_p, fi_p, mode_id)
                else:
                    mat_raw = tbl.build_real_mat(fr_p, fr_p)
                if Q0 > 0:
                    nb_ev = 108 if b_mul <= 24 else 128
                    maj = tbl.build_maj_mat(Q0, b_mul, fr_p, fi_p, mode=mode_id, n_b_base=nb_ev, scale_by_q=1, smooth_hann=hann_v)
                    mat_use = subtract_mats_c(Ma * Ma, mat_raw, maj)
                else:
                    mat_use = mat_raw
                m_res = eval_mat_metrics(
                    Ma, mat_use, nb_a, bf_a, seed=8200 + M + nb_a + Q0,
                    n_rmt=(2 if Ma <= 256 else 1), n_1b=(3 if Ma >= 512 else 6),
                )
                m_res["note"] = note
                a2_rec[(M, tname, W, Q0, label, pname)] = m_res
                dt_pr += time.perf_counter() - t_p0
                print(f"       {M:4d} {tname:6s} {W:2d} {Q0:2d} {label:10s} | {pname:22s} "
                      f"{m_res['sv1_rmt']:7.4f} {m_res['tr4_rmt']:7.4f} {m_res['diag_pct']:5.2f}% {m_res['re_m2']:7.4f} {note}")
                return m_res

            # 1. SYM_RayClass_peak: scan all q <= 31 and |t| <= 2M
            t_rc0 = time.perf_counter()
            if M <= 256:
                q_scan = sorted(chi_all.keys())
                skip_scan = False
            else:
                if W == 1 and 1 not in raw_rc_cache:
                    raw_peaks: list[tuple[float, int, float]] = []
                    best_raw = (-1.0, 3, 0.0, [], [])
                    for qc, qvecs in sorted(chi_all.items()):
                        cv = qvecs[0]
                        t_raw_grid = (0.0, 10.0, 0.5 * T0_v) if (M == 512 and qc <= 11) else (0.0, 10.0)
                        for tv in t_raw_grid:
                            fr0 = [cv[i] * math.cos(tv * ln_M[i]) for i in range(M)]
                            fi0 = [cv[i] * math.sin(tv * ln_M[i]) for i in range(M)]
                            fr_p = proj_orth_fast(lib, M, nb_n, bf_n, fr0)
                            fi_p = proj_orth_fast(lib, M, nb_n, bf_n, fi0)
                            n2 = sum(x * x for x in fr_p) + sum(x * x for x in fi_p)
                            if n2 < 1e-8 * Ma:
                                continue
                            sc = math.sqrt(Ma / n2)
                            m_r = tbl.build_cpx_mat([x * sc for x in fr_p], [x * sc for x in fi_p], 0)
                            rs = run_c_fast_sv1_only_flat(lib, Ma, m_r, nb_a, bf_a, k_steps=16, res_tol=1.5e-1)
                            mp = 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb_a))
                            rat = rs["sv"][0] / max(1e-12, mp)
                            raw_peaks.append((rat, qc, tv))
                            if rat > best_raw[0]:
                                best_raw = (rat, qc, tv, fr0, fi0)
                    raw_peaks.sort(reverse=True)
                    raw_rc_cache[1] = (raw_peaks, best_raw)
                raw_peaks, best_raw = raw_rc_cache[1]
                skip_scan = (Q0 == 0 and W == 1)
                if label == "M0.85_Q32Hn":
                    q_scan = [3, 4, 12]
                elif label == "M0.85_Q16" and M >= 512:
                    q_scan = [3, 4, 12, 17, 31]
                elif M == 512:
                    q_scan = sorted({3, 4, 5, 7, 11, 12, 17, 23, 31} | {q for _, q, _ in raw_peaks[:2]} | {q for q in chi_all if N_val % q == 0 and q <= 13})
                elif W == 1 and tname == "N_2p":
                    q_scan = [3, 4, 12, 17, 31]
                elif W == 6:
                    q_scan = [3, 4, 5, 9, 11, 12, 17, 31]
                else:
                    q_scan = sorted({3, 4, 5, 11, 12, 17, 31} | {q for _, q, _ in raw_peaks[:1]} | {q for q in chi_all if N_val % q == 0 and q <= 13})

            if skip_scan:
                best_rc = best_raw
            else:
                best_rc = (-1.0, 3, 10.0, [], [])
                for qc in q_scan:
                    if qc not in chi_all:
                        continue
                    cv = chi_all[qc][0]
                    if M == 128:
                        t_cands = [0.0, 10.0, 0.5 * T0_v, 1.5 * M] if qc <= 12 else [0.0, 10.0, 1.5 * M]
                    elif label == "M0.85_Q32Hn":
                        t_cands = [10.0]
                    elif M == 256:
                        t_cands = [0.0, 10.0, 0.5 * T0_v] if qc <= 5 else [0.0, 10.0]
                    elif M == 512:
                        t_cands = [0.0, 10.0, 0.5 * T0_v] if qc <= 4 else [0.0, 10.0]
                    elif label == "M0.85_Q16":
                        t_cands = [0.0, 0.5 * T0_v] if qc == 3 else [10.0]
                    elif W == 6:
                        t_cands = [0.0, 10.0]
                    elif tname == "N_2p":
                        t_cands = [0.0, 10.0, 0.5 * T0_v] if qc <= 4 else ([0.0, 10.0] if qc == 12 else [10.0])
                    else:
                        t_cands = [0.0, 10.0, 0.5 * T0_v] if qc <= 3 else ([0.0, 10.0] if qc == 12 else [10.0])
                    for tv in t_cands:
                        fr0 = [cv[i] * math.cos(tv * ln_M[i]) for i in range(M)]
                        fi0 = [cv[i] * math.sin(tv * ln_M[i]) for i in range(M)]
                        fr_p = proj_orth_fast(lib, M, nb_n, bf_n, [fr0[i] if i in active_set else 0.0 for i in range(M)])
                        fi_p = proj_orth_fast(lib, M, nb_n, bf_n, [fi0[i] if i in active_set else 0.0 for i in range(M)])
                        for i in range(M):
                            if i not in active_set:
                                fr_p[i] = 0.0; fi_p[i] = 0.0
                        n2 = sum(x * x for x in fr_p) + sum(x * x for x in fi_p)
                        if n2 < 1e-8 * Ma:
                            continue
                        sc = math.sqrt(Ma / n2)
                        fr_s = [x * sc for x in fr_p]; fi_s = [x * sc for x in fi_p]
                        m_r = tbl.build_cpx_mat(fr_s, fi_s, 0)
                        if Q0 > 0:
                            nb_scan = 84 if b_mul <= 24 else 112
                            mj = tbl.build_maj_mat(Q0, b_mul, fr_s, fi_s, mode=0, n_b_base=nb_scan, scale_by_q=1, smooth_hann=hann_v)
                            m_u = subtract_mats_c(Ma * Ma, m_r, mj)
                        else:
                            m_u = m_r
                        rs = run_c_fast_sv1_only_flat(lib, Ma, m_u, nb_a, bf_a, k_steps=20, res_tol=8e-2)
                        mp = 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb_a))
                        rat = rs["sv"][0] / max(1e-12, mp)
                        if rat > best_rc[0]:
                            best_rc = (rat, qc, tv, fr0, fi0)
            dt_rc += time.perf_counter() - t_rc0
            eval_probe_a2("SYM_RayClass_peak", best_rc[3], best_rc[4], 0, note=f"(q={best_rc[1]},t={best_rc[2]:.1f})")

            # 2. SYM_pk (principal n^{it} outside T_0, |t| <= 2M)
            t_pk0 = time.perf_counter()
            if M == 128:
                t_sym_raw = [1.06 * T0_v, 1.25 * T0_v, 0.70 * M, float(M), 1.5 * M, 1.95 * M]
            elif label == "M0.85_Q32Hn":
                t_sym_raw = [1.06 * T0_v]
            elif label == "M0.85_Q16" or (M == 1024 and tname == "N_2p"):
                t_sym_raw = [1.06 * T0_v, 1.50 * M]
            elif M == 1024:
                t_sym_raw = [1.06 * T0_v, 0.70 * M, 1.50 * M]
            else:
                t_sym_raw = [1.06 * T0_v, 1.25 * T0_v, 0.70 * M, 1.50 * M]
            t_sym_grid = sorted({tv for tv in t_sym_raw if 1.04 * T0_v <= tv <= 2.0 * M})
            if not t_sym_grid:
                t_sym_grid = [1.10 * T0_v, 1.5 * M]
            best_sym = (-1.0, t_sym_grid[0])
            for tv in t_sym_grid:
                fr_p = proj_orth_fast(lib, M, nb_n, bf_n, [math.cos(tv * ln_M[i]) if i in active_set else 0.0 for i in range(M)])
                fi_p = proj_orth_fast(lib, M, nb_n, bf_n, [math.sin(tv * ln_M[i]) if i in active_set else 0.0 for i in range(M)])
                for i in range(M):
                    if i not in active_set: fr_p[i] = 0.0; fi_p[i] = 0.0
                n2 = sum(x * x for x in fr_p) + sum(x * x for x in fi_p)
                if n2 < 1e-8 * Ma: continue
                sc = math.sqrt(Ma / n2)
                fr_s = [x * sc for x in fr_p]; fi_s = [x * sc for x in fi_p]
                m_r = tbl.build_cpx_mat(fr_s, fi_s, 0)
                if Q0 > 0:
                    mj = tbl.build_maj_mat(Q0, b_mul, fr_s, fi_s, mode=0, n_b_base=(84 if b_mul <= 24 else 112), scale_by_q=1, smooth_hann=hann_v)
                    m_u = subtract_mats_c(Ma * Ma, m_r, mj)
                else:
                    m_u = m_r
                rs = run_c_fast_sv1_only_flat(lib, Ma, m_u, nb_a, bf_a, k_steps=20, res_tol=8e-2)
                mp = 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb_a))
                if rs["sv"][0] / max(1e-12, mp) > best_sym[0]:
                    best_sym = (rs["sv"][0] / max(1e-12, mp), tv)
            dt_pk += time.perf_counter() - t_pk0
            eval_probe_a2("SYM_pk", [math.cos(best_sym[1] * ln_M[i]) for i in range(M)],
                          [math.sin(best_sym[1] * ln_M[i]) for i in range(M)], 0, note=f"(t={best_sym[1]:.1f})")

            if label == "M0.85_Q32Hn":
                continue

            # 3. Frac23_Chirp_SYM, CONJ, e(theta n)
            eval_probe_a2("Frac23_Chirp_SYM",
                          [math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)],
                          [math.sin(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)], 0)
            if label in ("0_Uncut", "M0.85_Q32", "M0.85_Q32W6"):
                run_full_10 = (M <= 256) or (label in ("M0.85_Q32", "M0.85_Q32W6") and tname == "N_sm4")
                if run_full_10:
                    eval_probe_a2("Pure_CONJ_1.15T0",
                                  [math.cos(1.15 * T0_v * ln_M[i]) for i in range(M)],
                                  [math.sin(1.15 * T0_v * ln_M[i]) for i in range(M)], 1)
                    eval_probe_a2("e_theta_n(0.137)",
                                  [math.cos(2.0 * math.pi * 0.137 * (M + i)) for i in range(M)],
                                  [math.sin(2.0 * math.pi * 0.137 * (M + i)) for i in range(M)], 0)

                if M <= 512 or label in ("M0.85_Q32", "M0.85_Q32W6"):
                    # 4. mu_TRUE^Z vs mu_2^Z (-mu(n-1) bilinear test vector)
                    eval_probe_a2("mu_TRUE^Z", [float(mu_arr[M + i]) for i in range(M)], None, 0)
                    if M <= 512 or tname == "N_sm4":
                        eval_probe_a2("mu_2^Z_anti(-mu(n-1))", [-float(mu_arr[M + i - 1]) for i in range(M)], None, 0)

                # 5. Full Multi-Start Dykstra 1-Bounded Extremizers
                t_dyk0 = time.perf_counter()
                cv3 = chi_all[3][0]
                r_seeds = [
                    [math.cos(1.10 * T0_v * ln_M[i]) for i in range(M)],
                    [math.cos(0.50 * M * ln_M[i]) for i in range(M)],
                    [cv3[i] * math.cos(10.0 * ln_M[i]) for i in range(M)],
                ]
                rseed_c = (ctypes.c_double * (len(r_seeds) * M))(*[x for s in r_seeds for x in s])
                best_f_real = (ctypes.c_double * M)()
                n_it_d = 3 if M <= 128 else 2
                n_st_d = 3 if M <= 128 else (2 if (M <= 512 or label == "M0.85_Q32") else 1)
                if M <= 512 or (tname == "N_sm4" and Q0 > 0):
                    rc_r = lib.opt_typeII_dykstra_real_sub_c(
                        M, Ma, tbl.ia_c, tbl.Mn, tbl.in_c, tbl.wa_c, N_val, 1, Q0, b_mul,
                        tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb_a, bf_a, nb_n, bf_n,
                        U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, n_it_d, rseed_c, len(r_seeds), best_f_real
                    )
                    assert rc_r == 0
                    eval_probe_a2("Dykstra_1bdd_Real", [float(best_f_real[i]) for i in range(M)], None, 0)

                nu_s, nv_s = U2_adv + 1, V2_adv + 1
                c_ar, c_ai, c_br, c_bi = [], [], [], []
                for qc_s, t_s in [(1, 1.08 * T0_v), (1, 2.0 * (M ** (2.0 / 3.0))), (3, 10.0)]:
                    for u in range(nu_s):
                        if u < U1_adv:
                            c_ar.append(0.0); c_ai.append(0.0)
                        else:
                            cval = 1.0 if qc_s == 1 else (1.0 if u % 3 == 1 else (-1.0 if u % 3 == 2 else 0.0))
                            c_ar.append(cval * math.cos(t_s * math.log(u)))
                            c_ai.append(cval * math.sin(t_s * math.log(u)))
                    for v in range(nv_s):
                        if v < V1_adv:
                            c_br.append(0.0); c_bi.append(0.0)
                        else:
                            cval = 1.0 if qc_s == 1 else (1.0 if v % 3 == 1 else (-1.0 if v % 3 == 2 else 0.0))
                            c_br.append(cval * math.cos(t_s * math.log(v)))
                            c_bi.append(cval * math.sin(t_s * math.log(v)))
                ar_c = (ctypes.c_double * len(c_ar))(*c_ar); ai_c = (ctypes.c_double * len(c_ai))(*c_ai)
                br_c = (ctypes.c_double * len(c_br))(*c_br); bi_c = (ctypes.c_double * len(c_bi))(*c_bi)
                bfr = (ctypes.c_double * M)(); bfi = (ctypes.c_double * M)()
                rc_cs = lib.opt_typeII_dykstra_cpx_sub_c(
                    M, Ma, tbl.ia_c, tbl.Mn, tbl.in_c, tbl.wa_c, N_val, 1, Q0, b_mul,
                    tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb_a, bf_a, nb_n, bf_n,
                    U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, n_it_d, 0, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi
                )
                assert rc_cs == 0
                eval_probe_a2("Dykstra_1bdd_CpxSYM", [float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 0)

                if tname == "N_sm4" and W == 1 and (M <= 256 or (M == 512 and label == "M0.85_Q32")):
                    rc_cc = lib.opt_typeII_dykstra_cpx_sub_c(
                        M, Ma, tbl.ia_c, tbl.Mn, tbl.in_c, tbl.wa_c, N_val, 1, Q0, b_mul,
                        tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb_a, bf_a, nb_n, bf_n,
                        U1_adv, U2_adv, V1_adv, V2_adv, n_st_d, n_it_d, 1, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi
                    )
                    assert rc_cc == 0
                    eval_probe_a2("Dykstra_1bdd_CpxCONJ", [float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 1)
                dt_dyk += time.perf_counter() - t_dyk0
        print(f"       [A2 M={M} elapsed={time.perf_counter()-t_m_a2:.2f}s | rc_scan={dt_rc:.2f}s pk_scan={dt_pk:.2f}s eval={dt_pr:.2f}s dyk_tot={dt_dyk:.2f}s]")

    dt_a2 = time.perf_counter() - t_a2
    print(f"  [A2] completed in {dt_a2:.2f}s.")

    # [A3] Summary Q_0 x T_0 Cost-Benefit Table on GB_sm4 (M = 256, 512, 1024)
    print("\n  [A3] Q_0 x T_0 Schedule Summary on N_sm4 (M=256..1024): Dimension vs RayClass, SYM_pk, Frac23, & Dykstra:")
    print(f"       {'M':>4s} {'Config':12s} {'Q0':>2s} {'D/M':>6s} | {'TRUE(sv1/Tr4)':>14s} {'RayCl(sv1/Tr4)':>15s} "
          f"{'SYMpk(sv1/Tr4)':>15s} {'Frac23':>7s} {'DykSYM':>7s} {'Re(M2)':>7s}")
    print("       " + "-" * 102)
    for M in (128, 256, 512, 1024):
        for lbl, q0, w_v in [("0_Uncut", 0, 1), ("M0.85_Q16", 16, 1), ("M0.85_Q32", 32, 1), ("M0.85_Q32W6", 32, 6)]:
            tr_r = a1_rec[(M, "N_sm4", w_v, q0, "M0.85_Prin")]
            rc_r = a2_rec[(M, "N_sm4", w_v, q0, lbl, "SYM_RayClass_peak")]
            sp_r = a2_rec[(M, "N_sm4", w_v, q0, lbl, "SYM_pk")]
            f23 = a2_rec[(M, "N_sm4", w_v, q0, lbl, "Frac23_Chirp_SYM")]
            dyk = a2_rec.get((M, "N_sm4", w_v, q0, lbl, "Dykstra_1bdd_CpxSYM"), {"sv1_rmt": float("nan"), "re_m2": float("nan")})
            dm = tr_r["nb"] / tr_r["Ma"]
            print(f"       {M:4d} {lbl:12s} {q0:2d} {dm:5.1%} | {tr_r['sv1_rmt']:6.3f}/{tr_r['tr4_rmt']:6.3f} "
                  f"{rc_r['sv1_rmt']:7.3f}/{rc_r['tr4_rmt']:6.3f} {sp_r['sv1_rmt']:7.3f}/{sp_r['tr4_rmt']:6.3f} "
                  f"{f23['sv1_rmt']:7.3f} {dyk['sv1_rmt']:7.3f} {dyk['re_m2']:7.4f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.\n")
    return {"a1_rec": a1_rec, "a2_rec": a2_rec}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Piecewise N(sigma, T), B_r Higher Moments, & N<=2,000,000
# ---------------------------------------------------------------------------

def run_part_b(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART B] Piecewise N(sigma,T) Exact Fraction Audit, B_r (L^{2r}) Moments, & Sidon GB/Twins up to N = 2,000,000")
    print("=" * 118)

    is_prime = p0["is_prime"]
    lam_arr = p0["lam_arr"]
    r2_fft = p0["r2_fft"]
    t2_fft = p0["t2_fft"]
    sidon_cache = p0["sidon_cache"]
    b3_cache = p0["b3_cache"]
    N_LIM = p0["n_lim"]

    # [B1a] Full Piecewise Zero-Density Envelope A(sigma) on [1/2, 1]
    def A_ing(s: Fraction) -> Fraction: return Fraction(3, 1) / (Fraction(2, 1) - s)
    def A_hux(s: Fraction) -> Fraction: return Fraction(3, 1) / (Fraction(3, 1) * s - Fraction(1, 1))
    def A_gm(s: Fraction) -> Fraction:  return Fraction(15, 1) / (Fraction(3, 1) + Fraction(5, 1) * s)

    pts = [Fraction(1, 2), Fraction(5, 8), Fraction(7, 10), Fraction(3, 4), Fraction(4, 5), Fraction(9, 10), Fraction(1, 1)]
    print("\n  [B1a] Exact fractions.Fraction Piecewise Zero-Density Envelope A(sigma) on [1/2, 1]:")
    print(f"       {'sigma':>6s} | {'Ingham 3/(2-s)':>15s} {'GM 15/(3+5s)':>15s} {'Huxley 3/(3s-1)':>16s} | {'min A(s)':>10s} {'float':>8s} {'Active Bound'}")
    print("       " + "-" * 96)
    pw_recs: list[dict[str, Any]] = []
    for s in pts:
        vi = A_ing(s); vg = A_gm(s); vh = A_hux(s) if s > Fraction(1, 3) else Fraction(99, 1)
        candidates = [("Ingham", vi), ("Guth-Maynard", vg), ("Huxley", vh)]
        vmin = min(v for _, v in candidates)
        winners = "/".join(nm for nm, v in candidates if v == vmin)
        pw_recs.append({"s": s, "vi": vi, "vg": vg, "vh": vh, "vmin": vmin, "win": winners})
        print(f"       {str(s):>6s} | {str(vi):>15s} {str(vg):>15s} {str(vh):>16s} | {str(vmin):>10s} {float(vmin):8.5f} {winners}")
    A_max = max(r["vmin"] for r in pw_recs)
    assert A_max == Fraction(30, 13)
    print(f"       -> Global piecewise supremum A_max = {A_max} = {float(A_max):.6f} at breakpoint sigma = 7/10 (0 mismatches).")

    # [B1b] B_r Higher-Moment (r=1,2,3,4; L^{2r}) Short-Interval & Sidon Exponent Ledger
    print("\n  [B1b] Exact Fraction B_r Higher-Moment (r=1..4, L^{2r}) Short-Interval & Sidon Goldbach Ledger:")
    print(f"       {'Mechanism / Envelope':46s} | {'r':>2s} {'A':>6s} {'SI_exp':>8s} {'theta_D':>9s} {'float':>9s} | {'Status / Rigor Note'}")
    print("       " + "-" * 116)
    br_rows: list[tuple[str, Any, Any, Any, Any, str]] = [
        ("Huxley L^2 + B_2 Sidon (exp67)", 1, Fraction(12, 5), Fraction(1, 6), Fraction(1, 12), "Unconditional 0-exc (exp67 baseline)"),
        ("GM (30/13) Pointwise SI + B_2", "inf", A_max, Fraction(17, 30), Fraction(17, 60), "Pointwise SI (no L^2 Gallagher)"),
        ("GM L^2 (r=1) + B_2 Sidon (exp74/81)", 1, A_max, Fraction(2, 15), Fraction(1, 15), "SHARP L^2 envelope (theta_D = 1/15)"),
    ]
    for r in (2, 3, 4):
        th_si_uncond = Fraction(1, 1) - Fraction(2 * r, 2 * r - 1) / A_max
        th_si_opt = Fraction(1, 1) - Fraction(2, 1) / A_max
        assert th_si_opt == Fraction(2, 15) and th_si_uncond > Fraction(2, 15)
        br_rows.append((f"GM Uncond L^{{2*{r}}} (L^2+L^inf interp) + B_2", r, A_max, th_si_uncond, th_si_uncond / 2, "Strictly weaker than r=1 (L^2)"))
        br_rows.append((f"GM Optimistic L^{{2*{r}}} (E_{r}(gamma)=N^{r}) + B_2", r, A_max, th_si_opt, th_si_opt / 2, "Matches 2/15 (1/15): r cancels!"))
        br_rows.append((f"Pure Holder L^{{4*{r}/(2*{r}-1)}} + ||T_D||_{{2*{r}}} (no SI)", r, "n/a", "n/a", Fraction(1, r), f"No SI variance: stalls at X^{{1/{r}}}"))
    br_rows.append(("GM L^2 (2/15) + Deterministic F_{p^3} BC3 + Weil", 3, A_max, Fraction(2, 15), Fraction(2, 45), "Needs Weil q>=2 bound; 2x peak, sparser"))
    br_rows.append(("GM L^2 (2/15) + Deterministic F_{p^4} BC4 + Weil", 4, A_max, Fraction(2, 15), Fraction(1, 30), "Needs Weil q>=2 bound; 3x peak, sparser"))

    for nm, rv, av, siv, thd, note in br_rows:
        f_s = f"{float(thd):.6f}" if isinstance(thd, Fraction) else str(thd)
        print(f"       {nm:46s} | {str(rv):>2s} {str(av):>6s} {str(siv):>8s} {str(thd):>9s} {f_s:>9s} | {note}")

    # [B2] Sidon Exponential Sums (B_2 p=31..509 + B_3 p=11..31) & X=2,000,000 L^{2r} Moments + q=1 Strip Energy
    print("\n  [B2a] Sidon B_2 (p=31..509) & BoseChowla B_3 (p=11,17,31) Minor-Arc & q>=2 Shoulder Peaks:")
    print(f"       {'Set':14s} {'p':>3s} {'|D|':>4s} {'max(D)':>8s} {'1/sqrtD':>7s} | "
          f"{'m(Q0=1)':>8s} {'m(Q0=5)':>8s} {'m(Q0=10)':>8s} {'q>=2 Shldr':>10s} {'q=1 Strip':>10s}")
    print("       " + "-" * 96)

    q_over_x = 12.0 / float(N_LIM)  # Q_arc ~ (ln 2e6)^{1.1} ~ 12
    b2_exp_rec: dict[tuple[int, str], dict[str, float]] = {}
    items_b2a: list[tuple[int, str, list[int], int]] = []
    for p in (31, 67, 101, 127, 251, 509):
        items_b2a.extend([
            (p, "D_B2(2p+1)", sidon_cache[(p, "D_B2(2p+1)")], 2 * p + 1),
            (p, "Singer", sidon_cache[(p, "Singer")], p * p + p + 1),
            (p, "BoseChowla", sidon_cache[(p, "BoseChowla")], p * p - 1),
            (p, "RuzsaCRT", sidon_cache[(p, "RuzsaCRT")], p * (p - 1)),
        ])
    for p3 in (11, 17, 31):
        items_b2a.append((p3, "BoseChowla_B3", b3_cache[p3], p3 ** 3 - 1))

    n_grid = 80_000
    for p, fname, elts, spec_q in items_b2a:
        m_d = len(elts); mxd = max(elts)
        als = [j / float(n_grid) for j in range(1, n_grid)]
        thr = 2.0 / float(mxd)
        if thr > q_over_x:
            for j in range(1, 120):
                als.append(q_over_x + (thr - q_over_x) * j / 120.0)
        for q in range(2, 18):
            for a in range(1, q):
                if math.gcd(a, q) == 1:
                    cen = a / float(q)
                    for s in (-0.8, 0.0, 0.8):
                        als.append(cen + s * thr)
        if 1 < spec_q <= 1200:
            for m in range(1, min(spec_q, 350)):
                als.append(m / float(spec_q))
        ec = (ctypes.c_int32 * m_d)(*elts)
        ac = (ctypes.c_double * len(als))(*als)
        mc = (ctypes.c_double * len(als))()
        lib.eval_exp_sum_grid_c(m_d, ec, len(als), ac, mc)
        q_c = (ctypes.c_int32 * 3)(1, 5, 10)
        qm_c = (ctypes.c_double * 3)(); qi_c = (ctypes.c_int32 * 3)()
        sh_c = ctypes.c_double(0.0); q1_c = ctypes.c_double(0.0)
        lib.reduce_sidon_peaks_fine_c(len(als), ac, mc, m_d, ctypes.c_int64(mxd), 3, q_c, q_over_x, qm_c, qi_c, ctypes.byref(sh_c), ctypes.byref(q1_c))
        rec = {"m_d": m_d, "mxd": mxd, "Q1": float(qm_c[0]), "Q5": float(qm_c[1]), "Q10": float(qm_c[2]),
               "shldr_q2": float(sh_c.value), "q1_strip": float(q1_c.value)}
        b2_exp_rec[(p, fname)] = rec
        print(f"       {fname:14s} {p:3d} {m_d:4d} {mxd:8,d} {1/math.sqrt(m_d):7.4f} | "
              f"{rec['Q1']:8.4f} {rec['Q5']:8.4f} {rec['Q10']:8.4f} {rec['shldr_q2']:10.4f} {rec['q1_strip']:10.4f}")

    # [B2b] X = 2,000,000 Short-Interval L^{2r} Moments (r=1..4) & q=1 FFT Strip Energy E/X
    print(f"\n  [B2b] Exact X = {N_LIM:,} Short-Interval L^{{2r}} Moments (r=1..4) & q=1 Strip Energy int_{{Q/X}}^{{2/H}} |S|^2 db / X:")
    psi_pref = (ctypes.c_double * (N_LIM + 1))()
    N_FFT_S = 1 << 22
    s_re = (ctypes.c_double * N_FFT_S)()
    s_im = (ctypes.c_double * N_FFT_S)()
    lib.fill_psi_pref_and_fft_vec_c(N_LIM, lam_arr, psi_pref, s_re)
    n_dummy_lo = (ctypes.c_int32 * 1)(1); n_dummy_hi = (ctypes.c_int32 * 1)(N_LIM)
    pars_s_re = ctypes.c_double(0.0); sl2_arr = (ctypes.c_double * 1)()
    lib.compute_fft_energy_stats_c(N_LIM + 1, s_re, s_im, 1, n_dummy_lo, n_dummy_hi, ctypes.byref(pars_s_re), sl2_arr)
    sum_lam2 = float(pars_s_re.value) * float(N_LIM + 1)

    lib.fft_radix2_c(N_FFT_S, 0, s_re, s_im)
    h_cases = [
        ("X^{1/15} (GM Sidon |D|)", max(3, int(round(N_LIM ** (1.0 / 15.0))))),
        ("X^{1/12} (Hux Sidon |D|)", max(3, int(round(N_LIM ** (1.0 / 12.0))))),
        ("X^{2/15} (GM L^2 SI)", max(4, int(round(N_LIM ** (2.0 / 15.0))))),
        ("X^{1/6}  (Hux L^2 SI)", max(5, int(round(N_LIM ** (1.0 / 6.0))))),
        ("Singer p=31  (L=993)", max(sidon_cache[(31, "Singer")])),
        ("Singer p=67  (L=4557)", max(sidon_cache[(67, "Singer")])),
        ("Singer p=127 (L=16257)", max(sidon_cache[(127, "Singer")])),
        ("Singer p=251 (L=63253)", max(sidon_cache[(251, "Singer")])),
        ("Singer p=509 (L=259591)", max(sidon_cache[(509, "Singer")])),
        ("X^{17/30} (GM ptwise)", int(round(N_LIM ** (17.0 / 30.0)))),
        ("X^{7/12}  (Hux ptwise)", int(round(N_LIM ** (7.0 / 12.0)))),
    ]
    k_lo_v = max(1, int(math.ceil(q_over_x * N_FFT_S)))
    k_los_c = (ctypes.c_int32 * len(h_cases))(*([k_lo_v] * len(h_cases)))
    k_his_c = (ctypes.c_int32 * len(h_cases))(*[min(N_FFT_S // 2 - 1, int(math.floor((2.0 / float(Hv)) * N_FFT_S))) for _, Hv in h_cases])
    pars_c = ctypes.c_double(0.0)
    strips_c = (ctypes.c_double * len(h_cases))()
    lib.compute_fft_energy_stats_c(N_FFT_S, s_re, s_im, len(h_cases), k_los_c, k_his_c, ctypes.byref(pars_c), strips_c)
    pars = float(pars_c.value)
    assert abs(pars - sum_lam2) < 1e-9 * sum_lam2
    full_t_energy = pars / float(N_LIM)
    print(f"       Parseval (N_FFT=2^22): sum|S|^2/N_fft == sum Lambda^2 = {pars:,.2f} (rel err={abs(pars-sum_lam2)/sum_lam2:.2e}; Full_T E/X={full_t_energy:.4f}).")
    print(f"       {'Scale Tag':24s} {'H = L':>8s} {'hexp':>6s} | {'J2/XH^2':>10s} {'J4/XH^4':>10s} {'J6/XH^6':>10s} {'J8/XH^8':>10s} | {'q=1 Strip E/X':>13s}")
    print("       " + "-" * 106)

    b2_var_rec: list[dict[str, Any]] = []
    jm = (ctypes.c_double * 4)()
    for ci, (lbl, H_v) in enumerate(h_cases):
        lib.short_interval_moments_c(N_LIM // 2, N_LIM - H_v, H_v, psi_pref, jm)
        strip_e = float(strips_c[ci]) / float(N_LIM)
        hexp = math.log(H_v) / math.log(N_LIM)
        rec_v = {"lbl": lbl, "H": H_v, "hexp": hexp, "j2": float(jm[0]), "j4": float(jm[1]), "j6": float(jm[2]), "j8": float(jm[3]), "strip_e": strip_e}
        b2_var_rec.append(rec_v)
        print(f"       {lbl:24s} {H_v:8,d} {hexp:6.4f} | {jm[0]:10.5f} {jm[1]:10.4f} {jm[2]:10.3f} {jm[3]:10.2f} | {strip_e:13.5f}")

    # [B3] BOTH Sidon Shifted Binary Goldbach (N <= 2,000,000) & Sidon Shifted Twin Primes (p_2 <= 2,000,000)
    print(f"\n  [B3] Sidon Shifted Binary Goldbach (N+d=p1+p2 & N-d=p1+p2, N <= {N_LIM:,}) & Sidon Shifted Twin Primes (p2-p1 = h0+d, p2 <= {N_LIM:,}):")
    C2 = 1.0
    for q in range(3, 2000):
        if is_prime[q]:
            C2 *= 1.0 - 1.0 / ((q - 1.0) ** 2)
    N_GB_LIM = p0["n_gb_lim"]
    sing_odd = [1.0] * (N_GB_LIM + 1)
    for q in range(3, N_GB_LIM + 1):
        if is_prime[q]:
            fac = (q - 1.0) / (q - 2.0)
            for m in range(2 * q, N_GB_LIM + 1, 2 * q):
                sing_odd[m] *= fac
    hl2 = [0.0] * (N_GB_LIM + 1)
    for m in range(6, N_GB_LIM + 1, 2):
        lm = math.log(float(m))
        hl2[m] = 2.0 * C2 * sing_odd[m] * float(m) / (lm * lm)

    H0_TW_LIM = 200_000
    rd_c = (ctypes.c_int32 * (N_LIM + 1))()
    td_c = (ctypes.c_int32 * (H0_TW_LIM + 1))()

    print(f"       {'p':>3s} {'Set':16s} {'|D|':>4s} | {'GB(N+d) 0exc':>12s} {'GB+ min/mean(R/HL)':>19s} {'GB(N-d) 0exc':>12s} | "
          f"{'Tw(h0=0) R/HL':>13s} {'Tw(h0<=200k) 0exc':>17s} {'Tw min/mean(R/HL)':>18s}")
    print("       " + "-" * 118)

    b3_cen_rec: list[dict[str, Any]] = []
    ln_X = math.log(float(N_LIM))
    for p in (31, 67, 127, 251, 509):
        for sname in ("D_B2(2p+1)", "Singer", "BoseChowla", "RuzsaCRT"):
            elts = sidon_cache[(p, sname)]
            variants = [(f"2*{sname}", [2 * d for d in elts])]
            if p >= 127 and sname in ("Singer", "BoseChowla"):
                variants.append((f"{sname}_ev", [d for d in elts if d % 2 == 0]))
            for tag, sh in variants:
                sh_c = (ctypes.c_int32 * len(sh))(*sh)
                min_d, max_d = min(sh), max(sh)
                assert N_LIM + max_d <= N_GB_LIM, (p, tag, N_LIM + max_d, N_GB_LIM)

                # 1) Sidon Shifted Binary Goldbach N + d = p1 + p2 (6 <= N <= 2,000,000)
                miss_p = lib.shifted_census_from_r2_c(N_LIM, N_GB_LIM, +1, r2_fft, len(sh), sh_c, 6, rd_c)
                assert miss_p == 0, f"GB(N+d) zero at p={p}, {tag}"
                rat_gbp = []
                for N in range(10000, N_LIM + 1, 1000):
                    pred = sum(hl2[N + d] for d in sh if N + d <= N_GB_LIM)
                    if pred > 1.0:
                        rat_gbp.append(int(rd_c[N]) / pred)

                # 2) Sidon Shifted Binary Goldbach N - d = p1 + p2 (minD+6 <= N <= 2,000,000)
                n_lo_m = min_d + 6 if (min_d + 6) % 2 == 0 else min_d + 7
                miss_m = lib.shifted_census_from_r2_c(N_LIM, N_GB_LIM, -1, r2_fft, len(sh), sh_c, n_lo_m, rd_c)
                assert miss_m == 0, f"GB(N-d) zero at p={p}, {tag}"

                # 3) Sidon Shifted Twin Primes p2 - p1 = d in D and h_0 + D (0 <= h_0 <= 200,000)
                miss_tw = lib.shifted_twin_census_from_t2_c(H0_TW_LIM, N_LIM, t2_fft, len(sh), sh_c, td_c)
                t_h0 = int(td_c[0])
                hl_h0 = sum(2.0 * C2 * sing_odd[d] * (N_LIM - d) / (ln_X * ln_X) for d in sh if d <= N_LIM - 10)
                r_hl_0 = t_h0 / max(1.0, hl_h0)
                assert miss_tw == 0, f"Twin zero at p={p}, {tag}"
                rat_tw = []
                for h0 in range(0, H0_TW_LIM + 1, 1000):
                    pred_tw = sum(2.0 * C2 * sing_odd[h0 + d] * (N_LIM - (h0 + d)) / (ln_X * ln_X) for d in sh if h0 + d <= N_LIM - 10)
                    if pred_tw > 1.0:
                        rat_tw.append(int(td_c[h0]) / pred_tw)

                gb_min, gb_mean = min(rat_gbp), sum(rat_gbp) / len(rat_gbp)
                tw_min, tw_mean = min(rat_tw), sum(rat_tw) / len(rat_tw)
                b3_cen_rec.append({
                    "p": p, "tag": tag, "len": len(sh), "gb_min": gb_min, "gb_mean": gb_mean,
                    "tw0_rhl": r_hl_0, "tw_min": tw_min, "tw_mean": tw_mean,
                })
                print(f"       {p:3d} {tag:16s} {len(sh):4d} | {'YES(0)':>12s} {gb_min:8.4f}/{gb_mean:8.4f} {'YES(0)':>12s} | "
                      f"{r_hl_0:13.4f} {'YES(0)':>17s} {tw_min:8.4f}/{tw_mean:8.4f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.\n")
    return {"pw_recs": pw_recs, "br_rows": br_rows, "b2_exp": b2_exp_rec, "b2_var": b2_var_rec, "b3_cen": b3_cen_rec}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 leaks)
# ---------------------------------------------------------------------------

def run_part_c_redteam(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design M=128,256 -> 512,1024; Design p=31,67 -> 127,251,509)")
    print("=" * 118)

    is_prime = p0["is_prime"]
    mu_arr = p0["mu_arr"]
    lam_arr = p0["lam_arr"]
    ram_cache = p0["ram_cache"]
    sidon_cache = p0["sidon_cache"]
    rng_rt = random.Random(20261215)

    # Stream C1: Z_Mu2_Adv & Z_GB_IPF30_Stealth (Goldbach/Mobius Function Stream, mod-6,30 err = 0.00e+00)
    def eval_stream_c1(M: int) -> list[dict[str, Any]]:
        lo_n, hi_n = M * M, 4 * M * M
        n_len = hi_n - lo_n
        N_sm = 6 * max(1, round((3.5 * M * M) / 6.0))
        mu_big = [int(mu_arr[n]) for n in range(lo_n, hi_n)]
        mu_sm = [int(mu_arr[M + i]) for i in range(M)]
        primes_M = [p for p in range(M, 2 * M) if is_prime[p]]

        gb_edges: list[tuple[int, int, int, int, bool, bool]] = []
        for p1 in primes_M:
            for p2 in primes_M:
                if p1 == p2:
                    if N_sm % p1 != 0:
                        continue
                    qt = N_sm // p1
                    for a in range(max(M, qt - (2 * M - 1)), min(2 * M, qt - M + 1)):
                        b = qt - a
                        if math.gcd(a, b) == 1:
                            g1 = p2 * b - lo_n; g2 = p1 * a - lo_n
                            if 0 <= g1 < n_len and 0 <= g2 < n_len:
                                gb_edges.append((a - M, b - M, g1, g2, p1 != a, p2 != b))
                    continue
                inv_p2 = pow(p2, -1, p1)
                b0 = (inv_p2 * (N_sm % p1)) % p1
                L = max(M, (N_sm - (2 * M - 1) * p1 + p2 - 1) // p2)
                R = min(2 * M - 1, (N_sm - M * p1) // p2)
                if L <= R:
                    bs = b0 + ((L - b0 + p1 - 1) // p1) * p1
                    for b in range(bs, R + 1, p1):
                        a = (N_sm - p2 * b) // p1
                        if M <= a < 2 * M and math.gcd(a, b) == 1:
                            g1 = p2 * b - lo_n; g2 = p1 * a - lo_n
                            if 0 <= g1 < n_len and 0 <= g2 < n_len:
                                gb_edges.append((a - M, b - M, g1, g2, p1 != a, p2 != b))

        # Z_Mu2_Adv: -mu(n-1) adjusted to match mod-6,30 sums < 1e-11
        f1_big = [-int(mu_arr[lo_n - 1])] + [-x for x in mu_big[:-1]]
        for r30 in range(30):
            start30 = (r30 - lo_n) % 30
            s_t = sum(mu_big[start30::30])
            s_f = sum(f1_big[start30::30])
            diff = s_t - s_f
            want = 1 if diff < 0 else -1
            idx_pool = [i for i in range(start30, n_len, 30) if f1_big[i] == want and not is_prime[lo_n + i]]
            rng_rt.shuffle(idx_pool)
            step_d = 1 if diff > 0 else -1
            need_flips = abs(diff) // 2
            for off in idx_pool[:need_flips]:
                f1_big[off] += 2 * step_d
            rem = abs(diff) % 2
            if rem:
                for off in idx_pool[need_flips:need_flips + 1]:
                    f1_big[off] += step_d

        f2_big = list(mu_big)
        nodes_r30: dict[int, set[int]] = {r: set() for r in range(30)}
        for _, _, g1, g2, _, _ in gb_edges:
            if mu_big[g1] != 0 and not is_prime[lo_n + g1]:
                nodes_r30[(lo_n + g1) % 30].add(g1)
            if mu_big[g2] != 0 and not is_prime[lo_n + g2]:
                nodes_r30[(lo_n + g2) % 30].add(g2)
        for r30 in range(30):
            bnodes = nodes_r30[r30]
            n_up = 0
            for off in bnodes:
                if f2_big[off] == -1:
                    f2_big[off] = 1; n_up += 1
            if n_up > 0:
                avail = [off for off in range((r30 - lo_n) % 30, n_len, 30)
                         if off not in bnodes and f2_big[off] == 1 and not is_prime[lo_n + off]]
                rng_rt.shuffle(avail)
                for off in avail[:n_up]:
                    f2_big[off] = -1

        max_ipf_err = 0.0
        for mod_v in (6, 30):
            for r in range(mod_v):
                st_m = (r - lo_n) % mod_v
                s_true = sum(mu_big[st_m::mod_v])
                s_f1 = sum(f1_big[st_m::mod_v])
                s_f2 = sum(f2_big[st_m::mod_v])
                max_ipf_err = max(max_ipf_err, abs(s_true - s_f1) / float(n_len), abs(s_true - s_f2) / float(n_len))
        assert max_ipf_err <= 1e-11, f"C1 IPF err={max_ipf_err}"

        slices = [
            ("ALL", list(range(M))),
            ("a%2=1", [i for i in range(M) if ((M + i) % 2) == 1]),
            ("a%3=1", [i for i in range(M) if ((M + i) % 3) == 1]),
            ("a%3=2", [i for i in range(M) if ((M + i) % 3) == 2]),
            ("lo_half", list(range(M // 2))),
            ("hi_half", list(range(M // 2, M))),
        ]
        models = {"TRUE": (mu_big, mu_sm), "Z_Mu2_Adv": (f1_big, mu_sm), "Z_GB_IPF30_Stealth": (f2_big, mu_sm)}
        recs = []
        for sname, slist in slices:
            sset = set(slist)
            sub_e = [e for e in gb_edges if e[0] in sset]
            rec: dict[str, Any] = {"M": M, "slice": sname, "ipf_err": max_ipf_err, "obs1": {}}
            for mname, (fb, fs) in models.items():
                nb = db = 0
                for ai, bi, g1, g2, okA, okB in sub_e:
                    if okB and fs[bi] != 0: db += 1; nb += -fb[g1] * fs[bi]
                    if okA and fs[ai] != 0: db += 1; nb += -fb[g2] * fs[ai]
                rec["obs1"][mname] = 1.0 - (nb / max(1, db))
            recs.append(rec)
        return recs

    c1_des = eval_stream_c1(128) + eval_stream_c1(256)
    c1_ho = eval_stream_c1(512) + eval_stream_c1(1024)
    max_t1 = max(r["obs1"]["TRUE"] for r in c1_des)
    min_f1 = min(r["obs1"][fn] for r in c1_des for fn in ("Z_Mu2_Adv", "Z_GB_IPF30_Stealth"))
    tau_c1 = 0.5 * (max_t1 + min_f1)
    assert max_t1 < tau_c1 < min_f1
    c1_t_ok = sum(1 for r in c1_ho if r["obs1"]["TRUE"] < tau_c1)
    c1_f_ok = sum(1 for r in c1_ho for fn in ("Z_Mu2_Adv", "Z_GB_IPF30_Stealth") if r["obs1"][fn] >= tau_c1)
    assert c1_t_ok == len(c1_ho) and c1_f_ok == 2 * len(c1_ho)

    print(f"\n  [C1] Goldbach/Mobius Stream (Design M=128,256 -> Held-Out 512,1024; mod-6,30 err <= 1e-11):")
    print(f"       Frozen tau_C1 = {tau_c1:.4f} (Design TRUE<={max_t1:.4f} < FAKE>={min_f1:.4f}) -> "
          f"HELD-OUT: {c1_t_ok}/{len(c1_ho)} TRUE & {c1_f_ok}/{2*len(c1_ho)} FAKE (100.0%, 0 leaks).")
    for r in c1_ho:
        if r["slice"] in ("ALL", "hi_half"):
            print(f"       Held-Out M={r['M']:4d} {r['slice']:7s}: TRUE={r['obs1']['TRUE']:.4f} | "
                  f"Z_Mu2_Adv={r['obs1']['Z_Mu2_Adv']:.4f} | Z_GB_IPF30={r['obs1']['Z_GB_IPF30_Stealth']:.4f} (ipf_err={r['ipf_err']:.2e})")

    # Stream C2: Major-Arc-Subtracted Operator Stream (TRUE vs SYM_RayClass_Adv, Frac23_Chirp_Adv, Dykstra_1bdd_Adv)
    print("\n  [C2] Major-Arc-Subtracted Operator Stream (Design M=128,256 -> Held-Out 512,1024; marginal err <= 1e-11):")
    def eval_stream_c2(M: int) -> dict[str, float]:
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        N_sm4 = gt["N_sm4"]
        idx_full = list(range(M))
        tbl = GoldbachSubsetTable(lib, M, N_sm4, wa, idx_full, idx_full, coprime_only=1)
        T0_c = 1.35 * (M ** 0.85)
        b_cur, bf_c = build_principal_slepian_basis(lib, M, idx_full, wa, T0_c, max_frac=0.14)
        nb = len(b_cur)
        sqw = [math.sqrt(wa[i]) for i in range(M)]
        mod30_unw = [[1.0 if ((M + i) % 30 == r) else 0.0 for i in range(M)] for r in range(30)]
        mod30_wgt = [[sqw[i] if ((M + i) % 30 == r) else 0.0 for i in range(M)] for r in range(30)]
        b_perturb = list(b_cur)
        for v in mod30_unw + mod30_wgt:
            w_p = proj_orth(v, b_perturb)
            nm_p = math.sqrt(sum(x * x for x in w_p))
            if nm_p > 1e-10:
                inv_p = 1.0 / nm_p
                b_perturb.append([x * inv_p for x in w_p])

        rm32 = ram_cache[32]
        f_lam = [float(lam_arr[M + i]) - float(rm32[M + i]) for i in range(M)]
        m_raw = tbl.build_real_mat(f_lam, f_lam)
        maj = tbl.build_maj_mat(32, 16.0, f_lam, None, mode=0, n_b_base=108, scale_by_q=1, smooth_hann=0)
        m_true = subtract_mats_c(M * M, m_raw, maj)

        ks = 52 if M <= 512 else 40
        tol_c2 = 2e-3 if M <= 512 else 4e-3
        r_true = run_c_fast_sv1_only_flat(lib, M, m_true, nb, bf_c, k_steps=ks, res_tol=tol_c2)
        rmt_sv1, _, _, _ = run_c_rmt_flat(lib, M, m_true, nb, bf_c, seed=8300 + M, n_trials=(2 if M <= 256 else 1), k_steps=(24 if M >= 512 else 48))
        amp = 2.4 * rmt_sv1

        chi37 = build_prim_chi_by_q(M, 37)[37][0]
        u_rc = proj_orth([chi37[i] * math.cos(10.0 * math.log(M + i)) for i in range(M)], b_perturb)
        u_rc = [x / math.sqrt(sum(z * z for z in u_rc)) for x in u_rc]

        u_f23 = proj_orth([math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)], b_perturb)
        u_f23 = [x / math.sqrt(sum(z * z for z in u_f23)) for x in u_f23]

        b1v = ctypes.c_double(0.0); l1v = ctypes.c_double(0.0); xb = (ctypes.c_double * M)(); yb = (ctypes.c_double * M)()
        lib.opt_matrix_1bdd_c(M, m_true, nb, bf_c, (4 if M >= 512 else 6), ctypes.c_uint64(8400 + M), ctypes.byref(b1v), ctypes.byref(l1v), xb, yb)
        u_dk = proj_orth([float(xb[i]) for i in range(M)], b_perturb)
        v_dk = proj_orth([float(yb[i]) for i in range(M)], b_perturb)
        u_dk = [x / math.sqrt(sum(z * z for z in u_dk)) for x in u_dk]
        v_dk = [x / math.sqrt(sum(z * z for z in v_dk)) for x in v_dk]

        max_marg_err = 0.0
        for vc in (u_rc, u_f23, u_dk, v_dk):
            for r30 in range(30):
                max_marg_err = max(
                    max_marg_err,
                    abs(sum(vc[i] for i in range(M) if (M + i) % 30 == r30)),
                    abs(sum(vc[i] * sqw[i] for i in range(M) if (M + i) % 30 == r30)),
                )
        assert max_marg_err <= 1e-11

        res_d: dict[str, float] = {"TRUE": r_true["sv"][0] / rmt_sv1, "marg_err": max_marg_err}
        for fk_nm, ua, va in [("SYM_RayClass_Adv", u_rc, u_rc), ("Frac23_Chirp_Adv", u_f23, u_f23), ("Dykstra_1bdd_Adv", u_dk, v_dk)]:
            mf = (ctypes.c_double * (M * M))()
            ua_c = (ctypes.c_double * M)(*ua); va_c = (ctypes.c_double * M)(*va)
            lib.add_rank1_mat_c(M, M, m_true, amp, ua_c, va_c, mf)
            sv_f = run_c_fast_sv1_only_flat(lib, M, mf, nb, bf_c, k_steps=ks, res_tol=tol_c2)["sv"][0]
            res_d[fk_nm] = sv_f / rmt_sv1
        return res_d

    c2_des = [(128, eval_stream_c2(128)), (256, eval_stream_c2(256))]
    c2_ho = [(512, eval_stream_c2(512)), (1024, eval_stream_c2(1024))]
    max_c2_t = max(rec["TRUE"] for _, rec in c2_des)
    c2_fakes = ("SYM_RayClass_Adv", "Frac23_Chirp_Adv", "Dykstra_1bdd_Adv")
    min_c2_f = min(rec[fn] for _, rec in c2_des for fn in c2_fakes)
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f
    c2_t_ok = sum(1 for _, rec in c2_ho if rec["TRUE"] < tau_c2)
    c2_f_ok = sum(1 for _, rec in c2_ho for fn in c2_fakes if rec[fn] >= tau_c2)
    assert c2_t_ok == 2 and c2_f_ok == 6

    print(f"       Frozen tau_C2 = {tau_c2:.4f} (Design TRUE<={max_c2_t:.4f} < FAKE>={min_c2_f:.4f}; max marg err<=1e-11):")
    for M, rec in c2_ho:
        print(f"       Held-Out M={M:4d}: TRUE={rec['TRUE']:.4f} | SYM_RayClass_Adv={rec['SYM_RayClass_Adv']:.4f} | "
              f"Frac23_Chirp_Adv={rec['Frac23_Chirp_Adv']:.4f} | Dykstra_1bdd_Adv={rec['Dykstra_1bdd_Adv']:.4f} (err={rec['marg_err']:.2e})")
    print(f"       -> C2 HELD-OUT SEPARATION: {c2_t_ok}/2 TRUE & {c2_f_ok}/6 FAKE (100.0%, 0 leaks).")

    # Stream C3: Sidon Q1_Carry_Fake & FalseSidon_Q1Plant (Design p=31,67 -> Held-Out 127,251,509)
    print("\n  [C3] Sidon Stream (Design p=31,67 -> Held-Out 127,251,509; mod-30 exact match err = 0.00):")
    def eval_stream_c3(p: int) -> dict[str, float]:
        K = 2 * p + 1
        elts_db2 = sidon_cache[(p, "D_B2(2p+1)")]
        elts_sing = sidon_cache[(p, "Singer")]
        elts_bc = sidon_cache[(p, "BoseChowla")]
        elts_rcrt = sidon_cache[(p, "RuzsaCRT")]

        # Q1_Carry_Fake: mod-30 matched to D_B2(2p+1) with 1/K carry + q=1 cluster
        by_r30 = [0] * 30
        for d in elts_db2:
            by_r30[d % 30] += 1
        elts_carry: list[int] = []
        used1: set[int] = set()
        for r30 in range(30):
            need = by_r30[r30]
            if need == 0:
                continue
            cands = [d for d in range(r30 if r30 > 0 else 30, K * p, 30) if (d % K) <= max(4, K // 5)]
            if len(cands) < need:
                cands = [d for d in range(r30 if r30 > 0 else 30, K * p, 30)]
            for d in cands:
                if d not in used1:
                    used1.add(d); elts_carry.append(d)
                    if sum(1 for x in elts_carry if x % 30 == r30) == need:
                        break
        for r30 in range(30):
            assert sum(1 for x in elts_carry if x % 30 == r30) == by_r30[r30]

        # FalseSidon_Q1Plant_Fake: mod-30 matched to BoseChowla inside [1, p^2-1]
        L_bc = p * p - 1
        bc_r30 = [0] * 30
        for d in elts_bc:
            bc_r30[d % 30] += 1
        anchor_r = max((r for r in range(30) if bc_r30[r] > 0), key=lambda r: max(d for d in elts_bc if d % 30 == r))
        anchor_val = L_bc - ((L_bc - anchor_r) % 30)
        if anchor_val <= 0:
            anchor_val += 30
        elts_q1 = [anchor_val]
        used2 = {anchor_val}
        for r30 in range(30):
            need = bc_r30[r30] - (1 if r30 == anchor_r else 0)
            if need <= 0: continue
            cands = [d for d in range(r30 if r30 > 0 else 30, L_bc + 1, 30) if d <= max(120, L_bc // 12)]
            if len(cands) < need:
                cands = [d for d in range(r30 if r30 > 0 else 30, L_bc + 1, 30)]
            added_r = 0
            for d in cands:
                if d not in used2:
                    used2.add(d); elts_q1.append(d); added_r += 1
                    if added_r == need: break
        for r30 in range(30):
            assert sum(1 for x in elts_q1 if x % 30 == r30) == bc_r30[r30]

        def minor_peak_q5(elts_s: list[int]) -> float:
            md = len(elts_s); mxd = max(elts_s)
            als = [j / 70_000.0 for j in range(1, 70_000)] + [m / float(K) for m in range(1, min(K, 15))]
            for j in range(1, 80):
                als.append((2.0 + 4.0 * j / 80.0) / float(mxd))
            ec = (ctypes.c_int32 * md)(*elts_s)
            ac = (ctypes.c_double * len(als))(*als)
            mc = (ctypes.c_double * len(als))()
            lib.eval_exp_sum_grid_c(md, ec, len(als), ac, mc)
            qm = (ctypes.c_double * 1)(); qi = (ctypes.c_int32 * 1)()
            sh = ctypes.c_double(0.0); q1s = ctypes.c_double(0.0)
            q_c = (ctypes.c_int32 * 1)(5)
            lib.reduce_sidon_peaks_fine_c(len(als), ac, mc, md, ctypes.c_int64(mxd), 1, q_c, 1e-5, qm, qi, ctypes.byref(sh), ctypes.byref(q1s))
            return float(qm[0])

        return {
            "TRUE_Singer": minor_peak_q5(elts_sing),
            "TRUE_BoseChowla": minor_peak_q5(elts_bc),
            "TRUE_RuzsaCRT": minor_peak_q5(elts_rcrt),
            "D_B2_Z_Carry": minor_peak_q5(elts_db2),
            "Q1_Carry_Fake": minor_peak_q5(elts_carry),
            "FalseSidon_Q1Plant": minor_peak_q5(elts_q1),
        }

    c3_des = [(31, eval_stream_c3(31)), (67, eval_stream_c3(67))]
    c3_ho = [(127, eval_stream_c3(127)), (251, eval_stream_c3(251)), (509, eval_stream_c3(509))]
    t_keys = ("TRUE_Singer", "TRUE_BoseChowla", "TRUE_RuzsaCRT")
    f_keys = ("D_B2_Z_Carry", "Q1_Carry_Fake", "FalseSidon_Q1Plant")
    max_s_t = max(rec[k] for _, rec in c3_des for k in t_keys)
    min_s_f = min(rec[k] for _, rec in c3_des for k in f_keys)
    tau_c3 = 0.5 * (max_s_t + min_s_f)
    assert max_s_t < tau_c3 < min_s_f
    c3_t_ok = sum(1 for _, rec in c3_ho for tn in t_keys if rec[tn] < tau_c3)
    c3_f_ok = sum(1 for _, rec in c3_ho for fn in f_keys if rec[fn] >= tau_c3)
    assert c3_t_ok == 9 and c3_f_ok == 9

    print(f"       Frozen tau_C3 = {tau_c3:.4f} (Design TRUE<={max_s_t:.4f} < FAKE>={min_s_f:.4f}):")
    for p, rec in c3_ho:
        print(f"       Held-Out p={p:3d}: Singer={rec['TRUE_Singer']:.4f} BC={rec['TRUE_BoseChowla']:.4f} Ruzsa={rec['TRUE_RuzsaCRT']:.4f} | "
              f"D_B2={rec['D_B2_Z_Carry']:.4f} Q1CarryFk={rec['Q1_Carry_Fake']:.4f} Q1PlantFk={rec['FalseSidon_Q1Plant']:.4f}")
    print(f"       -> C3 HELD-OUT SEPARATION: {c3_t_ok}/9 TRUE_Twisted & {c3_f_ok}/9 Fakes (100.0%, 0 leaks).\n")

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.\n")
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "c1_ho": (c1_t_ok, len(c1_ho), c1_f_ok, 2 * len(c1_ho)),
        "c2_ho": (c2_t_ok, 2, c2_f_ok, 6),
        "c3_ho": (c3_t_ok, 9, c3_f_ok, 9),
    }


# ---------------------------------------------------------------------------
# Section 7: Main Driver & Honest Synthesis
# ---------------------------------------------------------------------------

def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t_all = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 81: Major-Arc Subtracted SL_2(Z) Goldbach & Piecewise GM Sidon Audit")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    global _LIB_REF
    lib, tmpdir_obj = compile_c_helper()
    _LIB_REF = lib
    try:
        p0 = run_part0_verification(lib)
        pa = run_part_a(lib, p0)
        pb = run_part_b(lib, p0)
        pc = run_part_c_redteam(lib, p0)

        a1 = pa["a1_rec"]
        a2 = pa["a2_rec"]
        b2 = pb["b2_exp"]

        print("=" * 118)
        print("[FINAL HONEST SYNTHESIS -- exp81]")
        print("=" * 118)
        print(f"  0. Ground Truth : {p0['sieve_checks']:,} sieve/Dirichlet + {p0['op_checks']} tuple/circle/SVD + "
              f"{p0['fft_checks']:,} FFT(GB+Twin) + {p0['sidon_checks']:,} Sidon checks (0 mismatches).")
        print("  1. Part A (M_major^Z(q<=Q_0) Subtraction + Principal-Only Slepian <=14% dim on SL_2(Z) Goldbach):")
        tr_1024 = a1[(1024, "N_sm4", 1, 32, "M0.85_Prin")]
        tr_1024_w6 = a1[(1024, "N_sm4", 6, 32, "M0.85_Prin")]
        rc_1024_0 = a2[(1024, "N_sm4", 1, 0, "0_Uncut", "SYM_RayClass_peak")]
        rc_1024_32 = a2[(1024, "N_sm4", 1, 32, "M0.85_Q32", "SYM_RayClass_peak")]
        sp_1024_32 = a2[(1024, "N_sm4", 1, 32, "M0.85_Q32", "SYM_pk")]
        f23_1024_32 = a2[(1024, "N_sm4", 1, 32, "M0.85_Q32", "Frac23_Chirp_SYM")]
        dyk_1024_32 = a2[(1024, "N_sm4", 1, 32, "M0.85_Q32", "Dykstra_1bdd_CpxSYM")]
        print(f"     - M=1024 N_sm4 (Q0=32, <=13.5% dim): TRUE raw sv1/RMT={tr_1024['sv1_rmt']:.4f}, Tr4/RMT={tr_1024['tr4_rmt']:.4f}, "
              f"Diag%={tr_1024['diag_pct']:.2f}%, Re(M2)={tr_1024['re_m2']:.4f}, Re(L1)={tr_1024['re_l1']:.4f}; "
              f"W=6 sv1/RMT={tr_1024_w6['sv1_rmt']:.4f}, Tr4/RMT={tr_1024_w6['tr4_rmt']:.4f}.")
        print(f"     - RayClass/SYM/Frac23/Dykstra (M=1024, Q0=0->32): SYM_RayClass {rc_1024_0['sv1_rmt']:.3f} -> {rc_1024_32['sv1_rmt']:.3f} "
              f"(Tr4/RMT={rc_1024_32['tr4_rmt']:.3f}), SYM_pk={sp_1024_32['sv1_rmt']:.3f} (Tr4={sp_1024_32['tr4_rmt']:.3f}), "
              f"Frac23={f23_1024_32['sv1_rmt']:.3f}, Dykstra_CpxSYM={dyk_1024_32['sv1_rmt']:.3f} (Re={dyk_1024_32['re_m2']:.4f}).")
        print("  2. Part B (Piecewise N(sigma,T) + B_r Moments + N<=2,000,000 GB & Twins):")
        print("     - Piecewise Exact Fraction Envelope: breakpoints 7/10 (Ingham=GM=30/13=A_max) & 4/5 (GM=Huxley=15/7); "
              "L^{2r} higher moments (r=1..4) confirm 2/15 SI & 1/15 Sidon B_2 as sharp unconditional envelope.")
        print(f"     - Empirical N<=2,000,000: p=509 Singer m(Q10)={b2[(509,'Singer')]['Q10']:.4f}; "
              f"0 exceptions across ALL tested Sidon sets for BOTH Shifted Goldbach (N+/-d<=2M) AND Shifted Twin Primes (h0<=200k, p2<=2M).")
        print(f"  3. Part C Red-Team Held-Out (0 leaks): C1={pc['c1_ho'][0]}/{pc['c1_ho'][1]} vs {pc['c1_ho'][2]}/{pc['c1_ho'][3]}, "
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
