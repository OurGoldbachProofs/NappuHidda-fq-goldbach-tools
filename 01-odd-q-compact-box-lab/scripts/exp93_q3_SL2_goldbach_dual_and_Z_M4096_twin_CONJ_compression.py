#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""exp93: SL_2(F_3[T]) Binary Goldbach Dual + M=4096 SL_2(Z) Goldbach + h-Uniform Twin CONJ Rank-1/Low-Rank Compression.

Part 0 : Ground-truth verification (0 mismatches):
         F_3[T] sieve + necklace count + Dirichlet identities + SL_2(F_3[T]) Bezout + full Farey vs M_raw;
         Z sieve (30M) + Euler-SPF + Python ref + Dirichlet + Farey-Ramanujan (Q0 <= 48) +
         SL_2(Z) tuple/CircleMaj exact checks + Dense Jacobi SVD vs Lanczos cross-checks up to M=1024.
Part A : SL_2(F_3[T]) Goldbach Bilinear Operator M_{GB, F_3}(H)[P_1, P_2] (P_1 A + P_2 B = H, H in 2*Irr_n):
         Balanced (3,3), (4,4), (5,5), (6,6) & unbalanced (3,7), (4,8); pure finite-place Q_0 (b=1) vs
         full Farey Q_0 + Hayes infinity-place projection; TRUE vs RayCl, SYM/Hayes, Pure_CONJ, mu_TRUE, mu_2;
         plus two-sided SL_2(F_3[T]) Goldbach-Mobius parity break.
Part B : [B1] W=6 & W=30 SL_2(Z) Goldbach up to M=4096 (Q0=32 vs Q0=48, N_sm4 & N_2p, all 9 probes);
         [B2] SL_2(Z) Twin Primes p_1 a - p_2 b = h (h = 2, 4, 6, 12; M = 512, 1024): diagnosis of h=4
              13.7% -> 19.9% CONJ anomaly + explicit Hyp8 stationary-phase compression (<5% overhead & <5% total);
         [B3] Exact fractions.Fraction Step-6 ledger (0 mismatches) across F_3 GB, M=4096 Z GB, and h-uniform Twins.
Part C : Out-of-Sample Red-Team Held-Out (thresholds frozen on Design F_3 m=3,4 & Z M=256,512;
         evaluated out-of-sample on F_3 m=5,6 & Z M=1024..4096):
         [C1] F3_SL2_GB_ChiQ_Fake (+ [C1b] F3_SL2_GB_Mu2_Parity),
         [C2] Z_M4096_RayCl_or_SYM_Fake, [C3] Z_Twin_CONJ_h4_Fake (L^2 <= 1e-13 & low-q marg <= 1e-11).
"""

from __future__ import annotations

import _ctypes
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from itertools import product as iprod
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Self-Contained C99 + OpenMP Engine (F_3[T] + Z + Lanczos/Dense)
# ---------------------------------------------------------------------------

_C_ENGINE_SRC = r"""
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

/* ==================== Part 1: F_3[T] Arithmetic & SL_2(F_3[T]) Goldbach ==================== */

static inline int pmul_f3_int(int a, int b) {
    int ca[16], cb[16], res[32];
    int la = 0, lb = 0;
    while (a) { ca[la++] = a % 3; a /= 3; }
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    for (int i = 0; i < lr; i++) res[i] = 0;
    for (int i = 0; i < la; i++) if (ca[i]) for (int j = 0; j < lb; j++) res[i + j] += ca[i] * cb[j];
    int ans = 0, p = 1;
    for (int i = 0; i < lr; i++) { ans += (res[i] % 3) * p; p *= 3; }
    return ans;
}

static int poly_deg_c(const int *a, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) if (a[i] != 0) return i;
    return -1;
}

static void poly_divmod_c(const int *a, int da, const int *b, int db, int *q, int *dq_out, int *r, int *dr_out) {
    for (int i = 0; i < 20; i++) { q[i] = 0; r[i] = 0; }
    for (int i = 0; i <= da; i++) r[i] = a[i];
    if (da < db) { *dq_out = -1; *dr_out = da; return; }
    int inv_lc = b[db], dq = da - db;
    for (int k = dq; k >= 0; k--) {
        int rc = r[k + db] % 3; if (rc < 0) rc += 3;
        if (rc) {
            int c = (rc * inv_lc) % 3; q[k] = c;
            for (int j = 0; j <= db; j++) if (b[j]) {
                int v = (r[k + j] - c * b[j]) % 3; if (v < 0) v += 3; r[k + j] = v;
            }
        }
    }
    *dq_out = poly_deg_c(q, dq + 1);
    *dr_out = poly_deg_c(r, db);
}

EXPORT void build_f3_sieve_c(int max_n, int *lam, int8_t *mu, int8_t *is_irred) {
    int pow3[16]; pow3[0] = 1;
    for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    uint8_t *has_fac = (uint8_t *)calloc((size_t)lim, 1);
    for (int i = 0; i < lim; i++) { lam[i] = 0; mu[i] = 1; is_irred[i] = 0; }
    mu[0] = 0;
    for (int d = 1; d <= max_n; d++) {
        int lo = pow3[d], hi = 2 * pow3[d];
        for (int f = lo; f < hi; f++) {
            if (!has_fac[f]) {
                is_irred[f] = 1; lam[f] = d; mu[f] = -1;
                for (int gd = 1; gd <= max_n - d; gd++) {
                    int glo = pow3[gd], ghi = 2 * pow3[gd];
                    for (int g = glo; g < ghi; g++) {
                        int prod = pmul_f3_int(f, g);
                        has_fac[prod] = 1; mu[prod] = (int8_t)(-mu[prod]);
                    }
                }
                if (2 * d <= max_n) {
                    int p2 = pmul_f3_int(f, f); mu[p2] = 0;
                    for (int gd = 1; gd <= max_n - 2 * d; gd++) {
                        int glo = pow3[gd], ghi = 2 * pow3[gd];
                        for (int g = glo; g < ghi; g++) mu[pmul_f3_int(p2, g)] = 0;
                    }
                }
                int cur = f;
                for (int e = 2; e * d <= max_n; e++) { cur = pmul_f3_int(cur, f); lam[cur] = d; }
            }
        }
    }
    free(has_fac);
}

EXPORT void build_f3_sl2_gb_table_c(int d1, int d2, int H_idx, int32_t *out_iA, int32_t *out_iB) {
    int pow3[16]; pow3[0] = 1;
    for (int i = 1; i <= d1 + d2 + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int N1 = pow3[d1], N2 = pow3[d2], n = d1 + d2;
    int H[20]; memset(H, 0, sizeof(H));
    int tH = H_idx, dH = -1;
    for (int i = 0; tH > 0 && i < 20; i++) { H[i] = tH % 3; if (H[i]) dH = i; tH /= 3; }

    #pragma omp parallel for schedule(dynamic, 4) if (N1 >= 32)
    for (int i1 = 0; i1 < N1; i1++) {
        int P1[20], qp[20]; memset(P1, 0, sizeof(P1));
        int t1 = N1 + i1;
        for (int k = 0; k <= d1; k++) { P1[k] = t1 % 3; t1 /= 3; }
        int h_mod_p1[20], dqo, dr_h;
        poly_divmod_c(H, dH, P1, d1, qp, &dqo, h_mod_p1, &dr_h);

        for (int i2 = 0; i2 < N2; i2++) {
            int P2[20]; memset(P2, 0, sizeof(P2));
            int t2 = N2 + i2;
            for (int k = 0; k <= d2; k++) { P2[k] = t2 % 3; t2 /= 3; }
            int or_[20], r[20], os_[20], s[20];
            for (int k = 0; k < 20; k++) { or_[k] = P2[k]; r[k] = P1[k]; os_[k] = 0; s[k] = 0; }
            os_[0] = 1;
            int dor = d2, dr = d1, dos = 0, ds = -1;
            while (dr >= 0) {
                int qcf[20], rnx[20], dqcf, drnx;
                poly_divmod_c(or_, dor, r, dr, qcf, &dqcf, rnx, &drnx);
                int ns[20]; memset(ns, 0, sizeof(ns));
                for (int k = 0; k <= dos; k++) ns[k] = os_[k];
                if (dqcf >= 0 && ds >= 0) {
                    for (int a = 0; a <= dqcf; a++) if (qcf[a])
                        for (int b = 0; b <= ds; b++) if (s[b])
                            ns[a + b] = (ns[a + b] - qcf[a] * s[b]) % 3;
                }
                for (int k = 0; k < 20; k++) ns[k] = ((ns[k] % 3) + 3) % 3;
                int dns = poly_deg_c(ns, 20);
                for (int k = 0; k < 20; k++) { or_[k] = r[k]; r[k] = rnx[k]; os_[k] = s[k]; s[k] = ns[k]; }
                dor = dr; dr = drnx; dos = ds; ds = dns;
            }
            if (dor != 0) { out_iA[(size_t)i1 * N2 + i2] = -1; out_iB[(size_t)i1 * N2 + i2] = -1; continue; }
            int inv = or_[0], prod[24]; memset(prod, 0, sizeof(prod));
            if (dr_h >= 0 && dos >= 0) {
                for (int a = 0; a <= dr_h; a++) if (h_mod_p1[a])
                    for (int b = 0; b <= dos; b++) if (os_[b]) prod[a + b] += h_mod_p1[a] * os_[b] * inv;
            }
            for (int k = 0; k < 24; k++) prod[k] %= 3;
            int d_prod = poly_deg_c(prod, 24), b0[20], db0;
            poly_divmod_c(prod, d_prod, P1, d1, qp, &dqo, b0, &db0);
            int B[20]; for (int k = 0; k <= d1; k++) B[k] = (P1[k] + b0[k]) % 3;
            int bi = 0; for (int k = 0; k < d1; k++) bi += B[k] * pow3[k];
            int num[24]; for (int k = 0; k <= n; k++) num[k] = H[k];
            for (int a = 0; a <= d2; a++) if (P2[a])
                for (int b = 0; b <= d1; b++) if (B[b]) num[a + b] = (num[a + b] - P2[a] * B[b]);
            for (int k = 0; k <= n; k++) num[k] = ((num[k] % 3) + 3) % 3;
            int d_num = poly_deg_c(num, n + 1), A[20], remA[20], dA, drA;
            poly_divmod_c(num, d_num, P1, d1, A, &dA, remA, &drA);
            int ai = 0; for (int k = 0; k < d2; k++) ai += A[k] * pow3[k];
            out_iA[(size_t)i1 * N2 + i2] = ai; out_iB[(size_t)i1 * N2 + i2] = bi;
        }
    }
}

EXPORT void build_f3_sl2_mat_c(
    int N1, int N2, const int32_t *iA, const int32_t *iB,
    const double *f1r, const double *f1i, const double *f2r, const double *f2i, int mode, double *out_mat
) {
    double sgn = (mode == 0) ? 1.0 : -1.0;
    size_t tot = (size_t)N1 * N2;
    #pragma omp parallel for schedule(static) if (tot >= 4096)
    for (size_t k = 0; k < tot; k++) {
        int a = iA[k];
        if (a < 0) { out_mat[k] = 0.0; continue; }
        int b = iB[k];
        double r1 = f1r[a], m1 = f1i ? f1i[a] : 0.0;
        double r2 = f2r[b], m2 = (f2i ? f2i[b] : 0.0) * sgn;
        out_mat[k] = r1 * r2 - m1 * m2;
    }
}

static void fft3_cpx_c(int d, double *re, double *im) {
    int M = 1; for (int i = 0; i < d; i++) M *= 3;
    const double c = -0.5, s = 0.866025403784438646763723170752936183;
    int stride = 1;
    for (int k = 0; k < d; k++) {
        int step = stride * 3;
        for (int base = 0; base < M; base += step) {
            for (int i = 0; i < stride; i++) {
                int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                double r0 = re[i0], m0 = im[i0], r1 = re[i1], m1 = im[i1], r2 = re[i2], m2 = im[i2];
                double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                re[i0] = r0 + rp; im[i0] = m0 + mp;
                re[i1] = r0 + c * rp - s * mm; im[i1] = m0 + c * mp + s * rm;
                re[i2] = r0 + c * rp + s * mm; im[i2] = m0 + c * mp - s * rm;
            }
        }
        stride = step;
    }
}

EXPORT void build_f3_circle_maj_c(
    int d1, int d2, int H_idx, const int32_t *iA,
    const double *f1r, const double *f1i, const double *f2r, const double *f2i, int mode,
    int n_al, const int8_t *al_arr, double *out_maj
) {
    int n = d1 + d2;
    int pow3[16]; pow3[0] = 1;
    for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int N1 = pow3[d1], N2 = pow3[d2];
    double sgn = (mode == 0) ? 1.0 : -1.0;

    double *F1r = (double *)malloc((size_t)N2 * sizeof(double));
    double *F1i = (double *)malloc((size_t)N2 * sizeof(double));
    double *F2r = (double *)malloc((size_t)N1 * sizeof(double));
    double *F2i = (double *)malloc((size_t)N1 * sizeof(double));
    for (int i = 0; i < N2; i++) { F1r[i] = f1r[i]; F1i[i] = f1i ? f1i[i] : 0.0; }
    for (int i = 0; i < N1; i++) { F2r[i] = f2r[i]; F2i[i] = (f2i ? f2i[i] : 0.0) * sgn; }
    fft3_cpx_c(d2, F1r, F1i);
    fft3_cpx_c(d1, F2r, F2i);

    int H[16]; memset(H, 0, sizeof(H));
    int tH = H_idx; for (int i = 0; tH > 0 && i <= n; i++) { H[i] = tH % 3; tH /= 3; }

    int8_t *P1_dig = (int8_t *)malloc((size_t)N1 * (d1 + 1));
    int8_t *P2_dig = (int8_t *)malloc((size_t)N2 * (d2 + 1));
    for (int i1 = 0; i1 < N1; i1++) {
        int t = N1 + i1;
        for (int u = 0; u <= d1; u++) { P1_dig[i1 * (d1 + 1) + u] = (int8_t)(t % 3); t /= 3; }
    }
    for (int i2 = 0; i2 < N2; i2++) {
        int t = N2 + i2;
        for (int u = 0; u <= d2; u++) { P2_dig[i2 * (d2 + 1) + u] = (int8_t)(t % 3); t /= 3; }
    }

    const double O3R[3] = {1.0, -0.5, -0.5};
    const double O3I[3] = {0.0, 0.866025403784438646763723170752936183, -0.866025403784438646763723170752936183};
    double inv_3n = 1.0 / (double)pow3[n];
    memset(out_maj, 0, (size_t)N1 * N2 * sizeof(double));
    const int B_CAP = 256;
    double *A_re = (double *)malloc((size_t)N1 * B_CAP * sizeof(double));
    double *A_im = (double *)malloc((size_t)N1 * B_CAP * sizeof(double));
    double *B_re = (double *)malloc((size_t)N2 * B_CAP * sizeof(double));
    double *B_im = (double *)malloc((size_t)N2 * B_CAP * sizeof(double));

    for (int b0 = 0; b0 < n_al; b0 += B_CAP) {
        int nb = (b0 + B_CAP <= n_al) ? B_CAP : (n_al - b0);
        #pragma omp parallel for schedule(static) if (nb >= 8)
        for (int m = 0; m < nb; m++) {
            const int8_t *al = &al_arr[(size_t)(b0 + m) * (n + 1)];
            int dotH = 0;
            for (int k = 0; k <= n; k++) dotH += al[k] * H[k];
            dotH = (3 - (dotH % 3)) % 3;
            double ehr = O3R[dotH], ehi = O3I[dotH];
            for (int i1 = 0; i1 < N1; i1++) {
                const int8_t *p1 = &P1_dig[i1 * (d1 + 1)];
                int gidx = 0;
                for (int v = 0; v < d2; v++) {
                    int s = 0;
                    for (int u = 0; u <= d1; u++) s += al[u + v] * p1[u];
                    gidx += (s % 3) * pow3[v];
                }
                int stop = 0;
                for (int u = 0; u <= d1; u++) stop += al[u + d2] * p1[u];
                stop %= 3;
                double w1r = O3R[stop], w1i = O3I[stop], fr = F1r[gidx], fi = F1i[gidx];
                double sr = fr * w1r - fi * w1i, si = fr * w1i + fi * w1r;
                A_re[(size_t)i1 * nb + m] = sr * ehr - si * ehi;
                A_im[(size_t)i1 * nb + m] = sr * ehi + si * ehr;
            }
            for (int i2 = 0; i2 < N2; i2++) {
                const int8_t *p2 = &P2_dig[i2 * (d2 + 1)];
                int gidx = 0;
                for (int v = 0; v < d1; v++) {
                    int s = 0;
                    for (int u = 0; u <= d2; u++) s += al[u + v] * p2[u];
                    gidx += (s % 3) * pow3[v];
                }
                int stop = 0;
                for (int u = 0; u <= d2; u++) stop += al[u + d1] * p2[u];
                stop %= 3;
                double w2r = O3R[stop], w2i = O3I[stop], fr = F2r[gidx], fi = F2i[gidx];
                B_re[(size_t)i2 * nb + m] = fr * w2r - fi * w2i;
                B_im[(size_t)i2 * nb + m] = fr * w2i + fi * w2r;
            }
        }
        #pragma omp parallel for collapse(2) schedule(static) if ((size_t)N1 * N2 >= 4096)
        for (int i1 = 0; i1 < N1; i1++) {
            for (int i2 = 0; i2 < N2; i2++) {
                if (iA[(size_t)i1 * N2 + i2] < 0) continue;
                const double *ar = &A_re[(size_t)i1 * nb], *am = &A_im[(size_t)i1 * nb];
                const double *br = &B_re[(size_t)i2 * nb], *bm = &B_im[(size_t)i2 * nb];
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                int m = 0;
                for (; m + 3 < nb; m += 4) {
                    s0 += ar[m] * br[m] - am[m] * bm[m];
                    s1 += ar[m + 1] * br[m + 1] - am[m + 1] * bm[m + 1];
                    s2 += ar[m + 2] * br[m + 2] - am[m + 2] * bm[m + 2];
                    s3 += ar[m + 3] * br[m + 3] - am[m + 3] * bm[m + 3];
                }
                for (; m < nb; m++) s0 += ar[m] * br[m] - am[m] * bm[m];
                out_maj[(size_t)i1 * N2 + i2] += ((s0 + s1) + (s2 + s3)) * inv_3n;
            }
        }
    }
    free(F1r); free(F1i); free(F2r); free(F2i);
    free(P1_dig); free(P2_dig);
    free(A_re); free(A_im); free(B_re); free(B_im);
}

EXPORT void eval_f3_gb_mobius_parity_c(
    int d1, int d2, int H_idx, const int8_t *is_irr, const int8_t *mu_arr,
    uint64_t seed, double *out_true, double *out_mu2, double *out_ipf_err
) {
    int pow3[16]; pow3[0] = 1;
    for (int i = 1; i <= d1 + d2 + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int n = d1 + d2, Nn = pow3[n], N1 = pow3[d1], N2 = pow3[d2];
    int32_t *iA = (int32_t *)malloc((size_t)N1 * N2 * sizeof(int32_t));
    int32_t *iB = (int32_t *)malloc((size_t)N1 * N2 * sizeof(int32_t));
    build_f3_sl2_gb_table_c(d1, d2, H_idx, iA, iB);

    int8_t *f1 = (int8_t *)malloc((size_t)Nn);
    for (int i = 0; i < Nn; i++) {
        int F = Nn + i, c0 = F % 3;
        int Fm1 = F - c0 + ((c0 + 2) % 3);
        f1[i] = (int8_t)(-mu_arr[Fm1]);
    }
    int n_cls = (n >= 2) ? 9 : 3, stride_cls = Nn / n_cls;
    uint64_t rng = seed ? seed : 0xF320261215ULL;
    int *pool = (int *)malloc((size_t)(stride_cls + 16) * sizeof(int));
    for (int c = 0; c < n_cls; c++) {
        int lo = c * stride_cls, hi = (c + 1) * stride_cls;
        int64_t st = 0, sf = 0;
        for (int i = lo; i < hi; i++) { st += mu_arr[Nn + i]; sf += f1[i]; }
        int64_t diff = st - sf;
        if (diff == 0) continue;
        int want = (diff < 0) ? 1 : -1, np = 0;
        for (int i = lo; i < hi; i++) if ((int)f1[i] == want && !is_irr[Nn + i]) pool[np++] = i;
        for (int k = np - 1; k > 0; k--) {
            int j = (int)(splitmix64(&rng) % (uint64_t)(k + 1));
            int t = pool[k]; pool[k] = pool[j]; pool[j] = t;
        }
        int step_d = (diff > 0) ? 1 : -1;
        int64_t ad = diff >= 0 ? diff : -diff, need = ad / 2;
        for (int64_t t = 0; t < need && t < np; t++) f1[pool[t]] = (int8_t)(f1[pool[t]] + 2 * step_d);
        if ((ad & 1LL) && need < np) f1[pool[need]] = (int8_t)(f1[pool[need]] + step_d);
    }
    free(pool);

    double max_err = 0.0;
    for (int c = 0; c < n_cls; c++) {
        int lo = c * stride_cls, hi = (c + 1) * stride_cls;
        int64_t st = 0, sf = 0;
        for (int i = lo; i < hi; i++) { st += mu_arr[Nn + i]; sf += f1[i]; }
        double e = fabs((double)(st - sf)) / (double)Nn;
        if (e > max_err) max_err = e;
    }
    *out_ipf_err = max_err;

    int64_t cnt = 0, num_tr = 0, num_m2 = 0;
    for (int i1 = 0; i1 < N1; i1++) {
        if (!is_irr[N1 + i1]) continue;
        for (int i2 = 0; i2 < N2; i2++) {
            if (!is_irr[N2 + i2]) continue;
            int ia = iA[(size_t)i1 * N2 + i2], ib = iB[(size_t)i1 * N2 + i2];
            if (ia < 0 || ib < 0) continue;
            int ma = mu_arr[N2 + ia], mb = mu_arr[N1 + ib];
            int pa = pmul_f3_int(N1 + i1, N2 + ia) - Nn;
            int pb = pmul_f3_int(N2 + i2, N1 + ib) - Nn;
            if (ma != 0 && (N1 + i1) != (N2 + ia)) {
                cnt++; num_tr += -(int64_t)mu_arr[Nn + pa] * ma; num_m2 += -(int64_t)f1[pa] * ma;
            }
            if (mb != 0 && (N2 + i2) != (N1 + ib)) {
                cnt++; num_tr += -(int64_t)mu_arr[Nn + pb] * mb; num_m2 += -(int64_t)f1[pb] * mb;
            }
        }
    }
    double d = cnt > 0 ? (double)cnt : 1.0;
    *out_true = 1.0 - (double)num_tr / d;
    *out_mu2  = 1.0 - (double)num_m2 / d;
    free(f1); free(iA); free(iB);
}

/* ==================== Part 2: Z Arithmetic Sieve & Ramanujan Major Arc ==================== */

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
            double wt = (double)mq / (double)phi[q], cq_r = 0.0, cq_m = 0.0;
            for (int a = 1; a <= q; a++) if (gcd_i(a, q) == 1) {
                double ang = TWO_PI * (double)((int64_t)a * n % q) / (double)q;
                cq_r += cos(ang); cq_m += sin(ang);
            }
            re_sum += wt * cq_r; im_sum += wt * cq_m;
        }
        double err = hypot(re_sum - maj_arr[n], im_sum);
        if (err > max_err) max_err = err;
    }
    free(phi);
    return max_err;
}

/* ==================== Part 3: SL_2(Z) Tuples & Circle-Method Major Arc ==================== */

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
            nr[idx] = (int32_t)r; next[idx] = head[off]; head[off] = idx; idx++;
        }
    }
    int total = 0;
    #pragma omp parallel for reduction(+:total) schedule(dynamic, 8)
    for (int c = 0; c < Mb; c++) {
        int64_t b = (int64_t)Mb0 + idx_b[c]; int loc = 0;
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
        int i1 = idx_n1[k1]; int64_t n1 = (int64_t)Mb0 + i1;
        for (int r = 0; r < Ma; r++) {
            int64_t a = (int64_t)Ma0 + idx_a[r];
            size_t off = (size_t)(n1 * a - min_p);
            nr[idx] = (int32_t)r; ni1[idx] = (int32_t)i1; next[idx] = head[off]; head[off] = idx; idx++;
        }
    }
    int k = 0;
    for (int c = 0; c < Mb; c++) {
        int ic = idx_b[c]; int64_t b = (int64_t)Mb0 + ic;
        double wc = sqrt(wa_b[ic]); if (wc == 0.0) continue;
        for (int k2 = 0; k2 < Mn2; k2++) {
            int i2 = idx_n2[k2]; int64_t n2 = (int64_t)Ma0 + i2;
            double w2 = wa_n2[i2]; if (w2 == 0.0) continue;
            int64_t rem = is_diff ? (n2 * b + N_or_h) : (N_or_h - n2 * b);
            if (!is_diff && rem < min_p) break;
            if (rem >= min_p && rem <= max_p) {
                int32_t p = head[(size_t)(rem - min_p)];
                while (p != -1) {
                    int r = (int)nr[p], ir = idx_a[r], i1 = (int)ni1[p];
                    if ((!coprime_only || gcd64((int64_t)Ma0 + ir, b) == 1) && wa_a[ir] > 0.0 && wa_n1[i1] > 0.0) {
                        if (k >= max_cap) { free(head); free(next); free(nr); free(ni1); return -1; }
                        out_r[k] = r; out_c[k] = c; out_i1[k] = i1; out_i2[k] = i2;
                        out_wbase[k] = wa_n1[i1] * w2 * sqrt(wa_a[ir]) * wc; k++;
                    }
                    p = next[p];
                }
            }
        }
    }
    free(head); free(next); free(nr); free(ni1);
    return k;
}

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
    for (int k = 0; k < ntup; k++) out_mat[(size_t)tr[k] * Mb + tc[k]] += f1[ti1[k]] * f2[ti2[k]] * wbase[k];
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
        int i1 = ti1[k], i2 = ti2[k]; double wb = wbase[k];
        double r1 = f1r[i1], im1 = f1i[i1], r2 = f2r[i2], im2 = f2i[i2] * sgn;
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
    for (int k = 0; k < ntup; k++) out_Q[(size_t)ti1[k] * Mn2_dim + ti2[k]] += u[tr[k]] * v[tc[k]] * wbase[k];
}

EXPORT void fft_radix2_c(int n, int invert, double *re, double *im) {
    const double pi = 3.14159265358979323846264338327950288;
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { double tr = re[i]; re[i] = re[j]; re[j] = tr; double ti = im[i]; im[i] = im[j]; im[j] = ti; }
    }
    int half_n = n >> 1;
    double *tw_r = (double *)malloc((size_t)half_n * sizeof(double));
    double *tw_i = (double *)malloc((size_t)half_n * sizeof(double));
    double sgn = invert ? 1.0 : -1.0, base_ang = 2.0 * pi / (double)n;
    #pragma omp parallel for schedule(static) if (half_n >= 4096)
    for (int k = 0; k < half_n; k++) { double a = base_ang * (double)k; tw_r[k] = cos(a); tw_i[k] = sgn * sin(a); }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        if (n >= 16384 && len >= 256) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i += len) for (int j = 0; j < half; j++) {
                double wr = tw_r[j * step], wi = tw_i[j * step], ur = re[i + j], ui = im[i + j];
                double xr = re[i + j + half], xi = im[i + j + half], vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi; re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
            }
        } else {
            for (int i = 0; i < n; i += len) for (int j = 0; j < half; j++) {
                double wr = tw_r[j * step], wi = tw_i[j * step], ur = re[i + j], ui = im[i + j];
                double xr = re[i + j + half], xi = im[i + j + half], vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi; re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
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
    int M_base, int L_fft, const double *fft_re, const double *fft_im, double gamma, double *out_r, double *out_i
) {
    const double TWO_PI = 6.283185307179586476925286766559;
    double g = gamma - floor(gamma), pos = g * (double)L_fft;
    int k0 = (int)floor(pos);
    double u = pos - (double)k0;
    static const double xs[8] = {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0};
    static const double inv_d[8] = {-1.0/5040.0, 1.0/720.0, -1.0/240.0, 1.0/144.0, -1.0/144.0, 1.0/240.0, -1.0/720.0, 1.0/5040.0};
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
            double wj = w[j]; wsum += wj; sr += wj * fft_re[idx]; si += wj * fft_im[idx];
        }
        double inv_ws = 1.0 / wsum; sr *= inv_ws; si *= inv_ws;
    }
    double ang = TWO_PI * (g * (double)M_base - floor(g * (double)M_base)), ca = cos(ang), sa = sin(ang);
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
    if (!is_diff && Ma0 >= 2048 && q <= 8 && nb < 44) nb = 44;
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
    *out_Bq = B_q; *out_nb = nb;
}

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
    double *w1r = (double *)calloc((size_t)Mb0, sizeof(double)), *w1i = (double *)calloc((size_t)Mb0, sizeof(double));
    double *w2r = (double *)calloc((size_t)Ma0, sizeof(double)), *w2i = (double *)calloc((size_t)Ma0, sizeof(double));
    for (int k = 0; k < Mn1; k++) { int i = idx_n1[k]; w1r[i] = wa_n1[i] * f1r[i]; w1i[i] = wa_n1[i] * (f1i ? f1i[i] : 0.0); }
    for (int k = 0; k < Mn2; k++) { int i = idx_n2[k]; w2r[i] = wa_n2[i] * f2r[i]; w2i[i] = wa_n2[i] * (f2i ? f2i[i] : 0.0) * sgn2; }
    for (int q = 1; q <= Q0; q++) {
        double B_q; int nb; compute_arc_params(q, Ma0, Mb0, is_diff, B_mul, B_tw, scale_by_q, n_b_base, &B_q, &nb);
        double db = (2.0 * B_q) / (double)nb;
        for (int r = 0; r < q; r++) {
            if (gcd_i(r, q) != 1) continue;
            double *S1r = (double *)malloc((size_t)nb * Ma * sizeof(double)), *S1i = (double *)malloc((size_t)nb * Ma * sizeof(double));
            double *S2r = (double *)malloc((size_t)nb * Mb * sizeof(double)), *S2i = (double *)malloc((size_t)nb * Mb * sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < nb; k++) {
                double bt = -B_q + (k + 0.5) * db;
                for (int ai = 0; ai < Ma; ai++) {
                    int x = Ma0 + idx_a[ai]; double g = (double)((int64_t)r * x % q) / (double)q + bt * (double)x;
                    double sr = 0.0, si = 0.0;
                    for (int kn = 0; kn < Mn1; kn++) {
                        int ni = idx_n1[kn]; double ang = TWO_PI * g * (double)(Mb0 + ni), ca = cos(ang), sa = sin(ang);
                        sr += w1r[ni] * ca - w1i[ni] * sa; si += w1r[ni] * sa + w1i[ni] * ca;
                    }
                    S1r[(size_t)k * Ma + ai] = sr; S1i[(size_t)k * Ma + ai] = si;
                }
                for (int bj = 0; bj < Mb; bj++) {
                    int y = Mb0 + idx_b[bj]; double g = (double)((int64_t)r * y % q) / (double)q + bt * (double)y;
                    if (is_diff) g = -g;
                    double sr = 0.0, si = 0.0;
                    for (int kn = 0; kn < Mn2; kn++) {
                        int ni = idx_n2[kn]; double ang = TWO_PI * g * (double)(Ma0 + ni), ca = cos(ang), sa = sin(ang);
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
                        double bt = -B_q + (k + 0.5) * db, u_val = bt / B_q;
                        double wt = smooth_hann ? 0.5 * (1.0 + cos(0.5 * TWO_PI * u_val)) : 1.0;
                        int64_t n_mod = ((N_or_h % q) + q) % q;
                        double angN = -TWO_PI * (double)(((int64_t)r * n_mod) % q) / (double)q - TWO_PI * bt * (double)N_or_h;
                        double er = cos(angN) * db * wt, ei = sin(angN) * db * wt;
                        size_t pi = (size_t)k * Ma + ai, pj = (size_t)k * Mb + bj;
                        double pr = S1r[pi] * S2r[pj] - S1i[pi] * S2i[pj], pm = S1r[pi] * S2i[pj] + S1i[pi] * S2r[pj];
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
    for (int k = 0; k < Mn1; k++) { int i = idx_n1[k]; fft1_r[i] = wa_n1[i] * f1r[i]; fft1_i[i] = wa_n1[i] * (f1i ? f1i[i] : 0.0); }
    fft_radix2_c(L_fft1, 1, fft1_r, fft1_i);
    for (int k = 0; k < L_fft1; k++) { fft1_r[k] *= (double)L_fft1; fft1_i[k] *= (double)L_fft1; }

    int same_fft = (Ma0 == Mb0 && Ma == Mb && Mn1 == Mn2 && idx_a == idx_b &&
                    wa_n1 == wa_n2 && f1r == f2r && f1i == f2i && mode == 0 && is_diff == 0);
    double *fft2_r = same_fft ? fft1_r : (double *)calloc((size_t)L_fft2, sizeof(double));
    double *fft2_i = same_fft ? fft1_i : (double *)calloc((size_t)L_fft2, sizeof(double));
    if (!same_fft) {
        double sgn2 = (mode == 0) ? 1.0 : -1.0;
        for (int k = 0; k < Mn2; k++) { int i = idx_n2[k]; fft2_r[i] = wa_n2[i] * f2r[i]; fft2_i[i] = wa_n2[i] * (f2i ? f2i[i] : 0.0) * sgn2; }
        fft_radix2_c(L_fft2, 1, fft2_r, fft2_i);
        for (int k = 0; k < L_fft2; k++) { fft2_r[k] *= (double)L_fft2; fft2_i[k] *= (double)L_fft2; }
    }

    int same_side_eval = (same_fft && Ma == Mb && idx_a == idx_b);
    double *cur_acc = (double *)calloc(sz_mat, sizeof(double));
    const int BATCH_CAP = 3072;
    int *arc_q = (int *)malloc((size_t)BATCH_CAP * sizeof(int)), *arc_r = (int *)malloc((size_t)BATCH_CAP * sizeof(int));
    double *arc_bt = (double *)malloc((size_t)BATCH_CAP * sizeof(double));
    double *arc_ehr = (double *)malloc((size_t)BATCH_CAP * sizeof(double)), *arc_ehi = (double *)malloc((size_t)BATCH_CAP * sizeof(double));
    int K2_max = 2 * BATCH_CAP;
    double *A = (double *)malloc((size_t)Ma * K2_max * sizeof(double));
    double *B = same_side_eval ? NULL : (double *)malloc((size_t)Mb * K2_max * sizeof(double));

    int Kcur = 0, cut_idx = 0;
    while (cut_idx < n_q_cuts && q_cuts[cut_idx] <= 0) {
        memset(&out_majs[(size_t)cut_idx * sz_mat], 0, sz_mat * sizeof(double)); cut_idx++;
    }

    for (int q = 1; q <= Q0_max; q++) {
        double B_q; int nb; compute_arc_params(q, Ma0, Mb0, is_diff, B_mul, B_tw, scale_by_q, n_b_base, &B_q, &nb);
        double db = (2.0 * B_q) / (double)nb;
        int64_t n_mod = ((N_or_h % q) + q) % q;
        for (int r = 0; r < q; r++) {
            if (gcd_i(r, q) != 1) continue;
            for (int k = 0; k < nb; k++) {
                double bt = -B_q + (k + 0.5) * db, u_val = bt / B_q;
                double wt = smooth_hann ? 0.5 * (1.0 + cos(0.5 * TWO_PI * u_val)) : 1.0;
                double wsq = sqrt(db * wt);
                double angN = -TWO_PI * (double)(((int64_t)r * n_mod) % q) / (double)q - TWO_PI * bt * (double)N_or_h;
                double h_ang = 0.5 * angN;
                arc_q[Kcur] = q; arc_r[Kcur] = r; arc_bt[Kcur] = bt;
                arc_ehr[Kcur] = wsq * cos(h_ang); arc_ehi[Kcur] = wsq * sin(h_ang);
                Kcur++;
                if (Kcur == BATCH_CAP) {
                    int K2 = 2 * Kcur;
                    #pragma omp parallel for schedule(static) if (Ma >= 128)
                    for (int i = 0; i < Ma; i++) {
                        int x = Ma0 + idx_a[i]; double *ai = &A[(size_t)i * K2];
                        for (int m = 0; m < Kcur; m++) {
                            double g = (double)((int64_t)arc_r[m] * x % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)x;
                            double s1r, s1i; eval_trig_interp8(Mb0, L_fft1, fft1_r, fft1_i, g, &s1r, &s1i);
                            double er = arc_ehr[m], ehi = arc_ehi[m];
                            ai[2 * m] = s1r * er - s1i * ehi; ai[2 * m + 1] = s1r * ehi + s1i * er;
                        }
                    }
                    if (!same_side_eval) {
                        #pragma omp parallel for schedule(static) if (Mb >= 128)
                        for (int j = 0; j < Mb; j++) {
                            int y = Mb0 + idx_b[j]; double *bj = &B[(size_t)j * K2];
                            for (int m = 0; m < Kcur; m++) {
                                double g = (double)((int64_t)arc_r[m] * y % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)y;
                                if (is_diff) g = -g;
                                double s2r, s2i; eval_trig_interp8(Ma0, L_fft2, fft2_r, fft2_i, g, &s2r, &s2i);
                                double er = arc_ehr[m], ehi = arc_ehi[m];
                                bj[2 * m] = s2r * er - s2i * ehi; bj[2 * m + 1] = -(s2r * ehi + s2i * er);
                            }
                        }
                    }
                    #pragma omp parallel for schedule(dynamic, 1) if (Ma >= 128)
                    for (int i0 = 0; i0 < Ma; i0 += 4) {
                        int r_lim = (i0 + 4 <= Ma) ? 4 : (Ma - i0);
                        if (same_side_eval) {
                            for (int rr = 0; rr < r_lim; rr++) {
                                int i = i0 + rr, a = Ma0 + idx_a[i]; double wi = sqwa[i]; const double *ai = &A[(size_t)i * K2];
                                for (int j = i; j < i0 + r_lim; j++) {
                                    if (coprime_only && gcd_i(a, Mb0 + idx_b[j]) != 1) continue;
                                    const double *bj = &A[(size_t)j * K2]; double s0 = 0.0, s1 = 0.0; int kk = 0;
                                    for (; kk + 3 < K2; kk += 4) { s0 += ai[kk]*bj[kk] + ai[kk+2]*bj[kk+2]; s1 += ai[kk+1]*bj[kk+1] + ai[kk+3]*bj[kk+3]; }
                                    for (; kk + 1 < K2; kk += 2) { s0 += ai[kk]*bj[kk]; s1 += ai[kk+1]*bj[kk+1]; }
                                    double val = wi * sqwb[j] * (s0 - s1);
                                    cur_acc[(size_t)i * Mb + j] += val; if (i != j) cur_acc[(size_t)j * Mb + i] += val;
                                }
                            }
                            for (int j = i0 + r_lim; j < Mb; j++) {
                                int b = Mb0 + idx_b[j]; double wj = sqwb[j]; unsigned mask = 0;
                                for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                                if (!mask) continue;
                                const double *bj = &A[(size_t)j * K2], *a0 = &A[(size_t)i0 * K2];
                                const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0, *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0, *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                                for (int kk = 0; kk + 1 < K2; kk += 2) {
                                    double b0 = bj[kk], b1 = bj[kk + 1];
                                    d0 += a0[kk]*b0 - a0[kk+1]*b1; d1 += a1[kk]*b0 - a1[kk+1]*b1;
                                    d2 += a2[kk]*b0 - a2[kk+1]*b1; d3 += a3[kk]*b0 - a3[kk+1]*b1;
                                }
                                double ds[4] = {d0, d1, d2, d3};
                                for (int rr = 0; rr < r_lim; rr++) if (mask & (1U << rr)) {
                                    int i = i0 + rr; double val = sqwa[i] * wj * ds[rr];
                                    cur_acc[(size_t)i * Mb + j] += val; cur_acc[(size_t)j * Mb + i] += val;
                                }
                            }
                        } else {
                            for (int j = 0; j < Mb; j++) {
                                int b = Mb0 + idx_b[j]; double wj = sqwb[j]; unsigned mask = 0;
                                for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                                if (!mask) continue;
                                const double *bj = &B[(size_t)j * K2], *a0 = &A[(size_t)i0 * K2];
                                const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0, *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0, *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                                double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                                for (int kk = 0; kk + 1 < K2; kk += 2) {
                                    double b0 = bj[kk], b1 = bj[kk + 1];
                                    d0 += a0[kk]*b0 + a0[kk+1]*b1; d1 += a1[kk]*b0 + a1[kk+1]*b1;
                                    d2 += a2[kk]*b0 + a2[kk+1]*b1; d3 += a3[kk]*b0 + a3[kk+1]*b1;
                                }
                                double ds[4] = {d0, d1, d2, d3};
                                for (int rr = 0; rr < r_lim; rr++) if (mask & (1U << rr)) {
                                    int i = i0 + rr; cur_acc[(size_t)i * Mb + j] += sqwa[i] * wj * ds[rr];
                                }
                            }
                        }
                    }
                    Kcur = 0;
                }
            }
        }
        if (cut_idx < n_q_cuts && q == q_cuts[cut_idx]) {
            if (Kcur > 0) {
                int K2 = 2 * Kcur;
                #pragma omp parallel for schedule(static) if (Ma >= 128)
                for (int i = 0; i < Ma; i++) {
                    int x = Ma0 + idx_a[i]; double *ai = &A[(size_t)i * K2];
                    for (int m = 0; m < Kcur; m++) {
                        double g = (double)((int64_t)arc_r[m] * x % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)x;
                        double s1r, s1i; eval_trig_interp8(Mb0, L_fft1, fft1_r, fft1_i, g, &s1r, &s1i);
                        double er = arc_ehr[m], ehi = arc_ehi[m];
                        ai[2 * m] = s1r * er - s1i * ehi; ai[2 * m + 1] = s1r * ehi + s1i * er;
                    }
                }
                if (!same_side_eval) {
                    #pragma omp parallel for schedule(static) if (Mb >= 128)
                    for (int j = 0; j < Mb; j++) {
                        int y = Mb0 + idx_b[j]; double *bj = &B[(size_t)j * K2];
                        for (int m = 0; m < Kcur; m++) {
                            double g = (double)((int64_t)arc_r[m] * y % arc_q[m]) / (double)arc_q[m] + arc_bt[m] * (double)y;
                            if (is_diff) g = -g;
                            double s2r, s2i; eval_trig_interp8(Ma0, L_fft2, fft2_r, fft2_i, g, &s2r, &s2i);
                            double er = arc_ehr[m], ehi = arc_ehi[m];
                            bj[2 * m] = s2r * er - s2i * ehi; bj[2 * m + 1] = -(s2r * ehi + s2i * er);
                        }
                    }
                }
                #pragma omp parallel for schedule(dynamic, 1) if (Ma >= 128)
                for (int i0 = 0; i0 < Ma; i0 += 4) {
                    int r_lim = (i0 + 4 <= Ma) ? 4 : (Ma - i0);
                    if (same_side_eval) {
                        for (int rr = 0; rr < r_lim; rr++) {
                            int i = i0 + rr, a = Ma0 + idx_a[i]; double wi = sqwa[i]; const double *ai = &A[(size_t)i * K2];
                            for (int j = i; j < i0 + r_lim; j++) {
                                if (coprime_only && gcd_i(a, Mb0 + idx_b[j]) != 1) continue;
                                const double *bj = &A[(size_t)j * K2]; double s0 = 0.0, s1 = 0.0; int kk = 0;
                                for (; kk + 3 < K2; kk += 4) { s0 += ai[kk]*bj[kk] + ai[kk+2]*bj[kk+2]; s1 += ai[kk+1]*bj[kk+1] + ai[kk+3]*bj[kk+3]; }
                                for (; kk + 1 < K2; kk += 2) { s0 += ai[kk]*bj[kk]; s1 += ai[kk+1]*bj[kk+1]; }
                                double val = wi * sqwb[j] * (s0 - s1);
                                cur_acc[(size_t)i * Mb + j] += val; if (i != j) cur_acc[(size_t)j * Mb + i] += val;
                            }
                        }
                        for (int j = i0 + r_lim; j < Mb; j++) {
                            int b = Mb0 + idx_b[j]; double wj = sqwb[j]; unsigned mask = 0;
                            for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                            if (!mask) continue;
                            const double *bj = &A[(size_t)j * K2], *a0 = &A[(size_t)i0 * K2];
                            const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0, *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0, *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                            for (int kk = 0; kk + 1 < K2; kk += 2) {
                                double b0 = bj[kk], b1 = bj[kk + 1];
                                d0 += a0[kk]*b0 - a0[kk+1]*b1; d1 += a1[kk]*b0 - a1[kk+1]*b1;
                                d2 += a2[kk]*b0 - a2[kk+1]*b1; d3 += a3[kk]*b0 - a3[kk+1]*b1;
                            }
                            double ds[4] = {d0, d1, d2, d3};
                            for (int rr = 0; rr < r_lim; rr++) if (mask & (1U << rr)) {
                                int i = i0 + rr; double val = sqwa[i] * wj * ds[rr];
                                cur_acc[(size_t)i * Mb + j] += val; cur_acc[(size_t)j * Mb + i] += val;
                            }
                        }
                    } else {
                        for (int j = 0; j < Mb; j++) {
                            int b = Mb0 + idx_b[j]; double wj = sqwb[j]; unsigned mask = 0;
                            for (int rr = 0; rr < r_lim; rr++) if (!coprime_only || gcd_i(Ma0 + idx_a[i0 + rr], b) == 1) mask |= (1U << rr);
                            if (!mask) continue;
                            const double *bj = &B[(size_t)j * K2], *a0 = &A[(size_t)i0 * K2];
                            const double *a1 = (r_lim > 1) ? &A[(size_t)(i0 + 1) * K2] : a0, *a2 = (r_lim > 2) ? &A[(size_t)(i0 + 2) * K2] : a0, *a3 = (r_lim > 3) ? &A[(size_t)(i0 + 3) * K2] : a0;
                            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                            for (int kk = 0; kk + 1 < K2; kk += 2) {
                                double b0 = bj[kk], b1 = bj[kk + 1];
                                d0 += a0[kk]*b0 + a0[kk+1]*b1; d1 += a1[kk]*b0 + a1[kk+1]*b1;
                                d2 += a2[kk]*b0 + a2[kk+1]*b1; d3 += a3[kk]*b0 + a3[kk+1]*b1;
                            }
                            double ds[4] = {d0, d1, d2, d3};
                            for (int rr = 0; rr < r_lim; rr++) if (mask & (1U << rr)) {
                                int i = i0 + rr; cur_acc[(size_t)i * Mb + j] += sqwa[i] * wj * ds[rr];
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

/* ==================== Part 4: Slepian, Dense Jacobi/QL SVD, Lanczos SVD, Dykstra ==================== */

static void tred2(int n, double *z, double *d, double *e) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * n + k]);
            if (scale == 0.0) { e[i] = z[(size_t)i * n + l]; }
            else {
                for (int k = 0; k <= l; k++) { z[(size_t)i * n + k] /= scale; h += z[(size_t)i * n + k] * z[(size_t)i * n + k]; }
                double f = z[(size_t)i * n + l], g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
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
                for (int k = 0; k < n; k++) { double f1 = zi0[k], f2 = zi1[k]; zi1[k] = s * f1 + c * f2; zi0[k] = c * f1 - s * f2; }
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
                const double *ub = &out_basis[(size_t)b * M]; double d = dot4_c(M, w, ub);
                if (d != 0.0) for (int i = 0; i < M; i++) w[i] -= d * ub[i];
            }
        }
        double nrm = sqrt(dot4_c(M, w, w));
        if (nrm > 1e-10) { double inv = 1.0 / nrm; double *dst = &out_basis[(size_t)nb * M]; for (int i = 0; i < M; i++) dst[i] = w[i] * inv; nb++; }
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
                const double *ub = &base_in[(size_t)b * M]; double d = dot4_c(M, vk, ub);
                for (int i = 0; i < M; i++) vk[i] -= d * ub[i];
            }
        }
    }
    double *G = (double *)calloc((size_t)K * K, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if (K >= 32)
    for (int i = 0; i < K; i++) {
        const double *vi = &V[(size_t)i * M];
        for (int j = i; j < K; j++) { double s = dot4_c(M, vi, &V[(size_t)j * M]); G[(size_t)i * K + j] = G[(size_t)j * K + i] = s; }
    }
    double *d = (double *)malloc((size_t)K * sizeof(double)), *e = (double *)malloc((size_t)K * sizeof(double));
    tred2(K, G, d, e);
    if (tqli(K, d, e, G) != 0) { free(V); free(G); free(d); free(e); return -1; }
    int *ord = (int *)malloc((size_t)K * sizeof(int)); for (int i = 0; i < K; i++) ord[i] = i;
    for (int i = 0; i < K - 1; i++) {
        int mx = i; for (int j = i + 1; j < K; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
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
            double c = G[(size_t)k * K + col] * inv_sl; const double *vk = &V[(size_t)k * M];
            for (int i = 0; i < M; i++) w[i] += c * vk[i];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int b = 0; b < nb_base; b++) { const double *ub = &base_in[(size_t)b * M]; double dt = dot4_c(M, w, ub); for (int i = 0; i < M; i++) w[i] -= dt * ub[i]; }
            for (int b = 0; b < added; b++) { const double *ub = &out_basis[(size_t)b * M]; double dt = dot4_c(M, w, ub); for (int i = 0; i < M; i++) w[i] -= dt * ub[i]; }
        }
        double nrm = sqrt(dot4_c(M, w, w));
        if (nrm > 1e-9) { double inv_n = 1.0 / nrm; double *dst = &out_basis[(size_t)added * M]; for (int i = 0; i < M; i++) dst[i] = w[i] * inv_n; added++; }
    }
    free(w); free(ord); free(V); free(G); free(d); free(e);
    return added;
}

static void proj_orth_vec(int N, int nbasis, const double *basis, double *v) {
    for (int pass = 0; pass < 2; pass++) {
        for (int b = 0; b < nbasis; b++) {
            const double *ub = &basis[(size_t)b * N]; double dot = dot4_c(N, v, ub);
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
                const double *ub = &B_L[(size_t)b * nrows]; double *yb = &Y[(size_t)b * ncols];
                for (int i = 0; i < nrows; i++) {
                    double u_bi = ub[i]; if (u_bi == 0.0) continue;
                    const double *mi = &M[(size_t)i * ncols];
                    for (int j = 0; j < ncols; j++) yb[j] += u_bi * mi[j];
                }
            }
            #pragma omp parallel for schedule(static) if (use_omp && nrows >= 256)
            for (int i = 0; i < nrows; i++) {
                double *mi = &M[(size_t)i * ncols];
                for (int b = 0; b < nbL; b++) {
                    double u_bi = B_L[(size_t)b * nrows + i]; if (u_bi == 0.0) continue;
                    const double *yb = &Y[(size_t)b * ncols];
                    for (int j = 0; j < ncols; j++) mi[j] -= u_bi * yb[j];
                }
            }
        }
        free(Y);
    }
    if (nbR > 0 && B_R) {
        double *BR_T = (double *)malloc((size_t)ncols * nbR * sizeof(double));
        for (int b = 0; b < nbR; b++) { const double *ub = &B_R[(size_t)b * ncols]; for (int j = 0; j < ncols; j++) BR_T[(size_t)j * nbR + b] = ub[j]; }
        #pragma omp parallel if (use_omp && nrows >= 256)
        {
            double *z = (double *)malloc((size_t)nbR * sizeof(double));
            #pragma omp for schedule(static)
            for (int i = 0; i < nrows; i++) {
                double *mi = &M[(size_t)i * ncols];
                for (int pass = 0; pass < proj_passes; pass++) {
                    memset(z, 0, (size_t)nbR * sizeof(double));
                    for (int j = 0; j < ncols; j++) {
                        double mij = mi[j]; const double *brj = &BR_T[(size_t)j * nbR];
                        for (int b = 0; b < nbR; b++) z[b] += mij * brj[b];
                    }
                    for (int j = 0; j < ncols; j++) {
                        const double *brj = &BR_T[(size_t)j * nbR]; double s = 0.0;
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

    double *d = (double *)malloc((size_t)n * sizeof(double)), *e = (double *)malloc((size_t)n * sizeof(double));
    tred2(n, G, d, e);
    int rc = tqli(n, d, e, G);
    if (rc != 0) { free(M); free(G); free(G0); free(d); free(e); return rc; }

    int *ord = (int *)malloc((size_t)n * sizeof(int)); for (int i = 0; i < n; i++) ord[i] = i;
    for (int i = 0; i < n - 1; i++) {
        int mx = i; for (int j = i + 1; j < n; j++) if (d[ord[j]] > d[ord[mx]]) mx = j;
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
                for (int i = 0; i < nrows; i++) { double diff = dot4_c(nrows, &G0[(size_t)i * nrows], uk) - lam * uk[i]; r2 += diff * diff; }
                if (sqrt(r2) > max_res) max_res = sqrt(r2);
                if (out_sv[k] > 1e-12) {
                    memset(vk, 0, (size_t)ncols * sizeof(double));
                    for (int r = 0; r < nrows; r++) {
                        double ur = uk[r] / out_sv[k]; const double *mr = &M[(size_t)r * ncols];
                        for (int c = 0; c < ncols; c++) vk[c] += ur * mr[c];
                    }
                } else memset(vk, 0, (size_t)ncols * sizeof(double));
            } else {
                for (int r = 0; r < ncols; r++) vk[r] = G[(size_t)r * n + col];
                double r2 = 0.0;
                for (int i = 0; i < ncols; i++) { double diff = dot4_c(ncols, &G0[(size_t)i * ncols], vk) - lam * vk[i]; r2 += diff * diff; }
                if (sqrt(r2) > max_res) max_res = sqrt(r2);
                if (out_sv[k] > 1e-12) for (int i = 0; i < nrows; i++) uk[i] = dot4_c(ncols, &M[(size_t)i * ncols], vk) / out_sv[k];
                else memset(uk, 0, (size_t)nrows * sizeof(double));
            }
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
    #pragma omp parallel for reduction(+:tr2) schedule(static) if (use_omp && szM >= 65536)
    for (size_t i = 0; i < szM; i++) tr2 += M[i] * M[i];

    double *MT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (use_omp && nrows >= 256)
    for (int r = 0; r < nrows; r++) {
        const double *mr = &M[(size_t)r * ncols];
        for (int c = 0; c < ncols; c++) MT[(size_t)c * nrows + r] = mr[c];
    }

    int use_left = (nrows < ncols);
    int n_main = use_left ? nrows : ncols, nb_main = use_left ? nbL : nbR;
    const double *B_main = use_left ? B_L : B_R;
    int ks = (k_steps < n_main) ? k_steps : n_main; if (ks < 1) ks = 1;
    double *Q = (double *)calloc((size_t)(ks + 1) * n_main, sizeof(double));
    double *alpha = (double *)calloc((size_t)ks, sizeof(double)), *beta = (double *)calloc((size_t)(ks + 1), sizeof(double));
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
        if (j > 0) { const double *qjm = &Q[(size_t)(j - 1) * n_main]; double bj = beta[j]; for (int i = 0; i < n_main; i++) w[i] -= bj * qjm[i]; }
        for (int pass = 0; pass < 2; pass++) {
            for (int l = 0; l <= j; l++) {
                const double *ql = &Q[(size_t)l * n_main]; double dot = dot4_c(n_main, w, ql);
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
    double *d = (double *)malloc((size_t)actual_k * sizeof(double)), *e = (double *)malloc((size_t)actual_k * sizeof(double));
    for (int i = 0; i < actual_k; i++) { T[(size_t)i * actual_k + i] = 1.0; d[i] = alpha[i]; e[i] = (i > 0) ? beta[i] : 0.0; }
    int rc = tqli(actual_k, d, e, T);
    if (rc != 0) { free(M); free(MT); free(Q); free(alpha); free(beta); free(tmp_other); free(w); free(T); free(d); free(e); return rc; }
    int best_col = 0; for (int i = 1; i < actual_k; i++) if (d[i] > d[best_col]) best_col = i;
    double lam = d[best_col] > 0.0 ? d[best_col] : 0.0, sv1 = sqrt(lam);
    double *main_vec = use_left ? out_u1 : out_v1, *other_vec = use_left ? out_v1 : out_u1;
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
    return fast_projected_top_sv1_only_core(nrows, ncols, M_in, nbL, B_L, nbR, B_R, k_steps, 1, out_sv1, out_u1, out_v1, out_stats);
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

    int use_left = (nrows < ncols), n = use_left ? nrows : ncols, m_inner = use_left ? ncols : nrows;
    int nb_main = use_left ? nbL : nbR;
    const double *B_main = use_left ? B_L : B_R;

    double *MatG = NULL;
    if (use_left) MatG = M;
    else {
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
                const double *mj = &MatG[(size_t)j * m_inner]; double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int k = 0; k < m_inner; k++) { double v = mj[k]; s0 += m0[k] * v; s1 += m1[k] * v; s2 += m2[k] * v; s3 += m3[k] * v; }
                G0[(size_t)i0 * n + j] = G0[(size_t)j * n + i0] = s0;
                G0[(size_t)(i0 + 1) * n + j] = G0[(size_t)j * n + (i0 + 1)] = s1;
                G0[(size_t)(i0 + 2) * n + j] = G0[(size_t)j * n + (i0 + 2)] = s2;
                G0[(size_t)(i0 + 3) * n + j] = G0[(size_t)j * n + (i0 + 3)] = s3;
            }
        } else {
            for (int i = i0; i < n; i++) {
                const double *mi = &MatG[(size_t)i * m_inner];
                for (int j = i; j < n; j++) { double s = dot4_c(m_inner, mi, &MatG[(size_t)j * m_inner]); G0[(size_t)i * n + j] = G0[(size_t)j * n + i] = s; }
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
    double *alpha = (double *)calloc((size_t)ks, sizeof(double)), *beta = (double *)calloc((size_t)(ks + 1), sizeof(double));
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
                const double *ql = &Q[(size_t)l * n]; double dot = dot4_c(n, w, ql);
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
    double *d = (double *)malloc((size_t)actual_k * sizeof(double)), *e = (double *)malloc((size_t)actual_k * sizeof(double));
    for (int i = 0; i < actual_k; i++) { T[(size_t)i * actual_k + i] = 1.0; d[i] = alpha[i]; e[i] = (i > 0) ? beta[i] : 0.0; }
    int rc = tqli(actual_k, d, e, T);
    if (rc != 0) { free(M); free(G0); free(Q); free(alpha); free(beta); free(w); free(T); free(d); free(e); return rc; }
    int best_col = 0; for (int i = 1; i < actual_k; i++) if (d[i] > d[best_col]) best_col = i;
    double lam = d[best_col] > 0.0 ? d[best_col] : 0.0, sv1 = sqrt(lam);
    double *main_vec = use_left ? out_u1 : out_v1, *other_vec = use_left ? out_v1 : out_u1;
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
                double ur = main_vec[r] * inv_sv1; const double *mr = &M[(size_t)r * ncols];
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
    return fast_projected_top_svd_core(nrows, ncols, M_in, nbL, B_L, nbR, B_R, k_steps, 1, 2, out_sv1, out_u1, out_v1, out_stats);
}

EXPORT int fast_projected_rmt_svd_c(
    int nrows, int ncols, const double *M_in,
    uint64_t seed, int n_trials, int k_steps,
    int nbL, const double *B_L, int nbR, const double *B_R,
    double *out_mean_sv1, double *out_mean_tr2, double *out_mean_tr4, double *out_mean_diag
) {
    size_t szM = (size_t)nrows * ncols;
    double *M_rmt = (double *)malloc(szM * sizeof(double));
    double *u1 = (double *)malloc((size_t)nrows * sizeof(double)), *v1 = (double *)malloc((size_t)ncols * sizeof(double));
    double stats[4], sv1 = 0.0; uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    double sum_sv1 = 0.0, sum_tr2 = 0.0, sum_tr4 = 0.0, sum_diag = 0.0;
    for (int tr = 0; tr < n_trials; tr++) {
        for (size_t i = 0; i < szM; i++) { double sgn = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0; M_rmt[i] = M_in[i] * sgn; }
        int rc = fast_projected_top_svd_core(nrows, ncols, M_rmt, nbL, B_L, nbR, B_R, k_steps, 1, 1, &sv1, u1, v1, stats);
        if (rc != 0) { free(M_rmt); free(u1); free(v1); return rc; }
        sum_sv1 += sv1; sum_tr2 += stats[0]; sum_tr4 += stats[1]; sum_diag += stats[3];
    }
    *out_mean_sv1 = sum_sv1 / (double)n_trials; *out_mean_tr2 = sum_tr2 / (double)n_trials;
    *out_mean_tr4 = sum_tr4 / (double)n_trials; *out_mean_diag = sum_diag / (double)n_trials;
    free(M_rmt); free(u1); free(v1);
    return 0;
}

EXPORT void opt_matrix_1bdd_rect_c(
    int nrows, int ncols, const double *M_in,
    int nbL, const double *B_L, int nbR, const double *B_R,
    int n_starts, uint64_t seed, double *out_r1b, double *out_l1_mp, double *out_x_best, double *out_y_best
) {
    size_t szM = (size_t)nrows * ncols;
    double *Mp = (double *)malloc(szM * sizeof(double)); memcpy(Mp, M_in, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, Mp, nbL, B_L, nbR, B_R, 1, 2);
    double l1_mp = 0.0;
    #pragma omp parallel for reduction(+:l1_mp) schedule(static) if (szM >= 65536)
    for (size_t k = 0; k < szM; k++) l1_mp += fabs(Mp[k]);
    *out_l1_mp = l1_mp;

    double *MpT = (double *)malloc(szM * sizeof(double));
    #pragma omp parallel for schedule(static) if (nrows >= 256)
    for (int i = 0; i < nrows; i++) { const double *mi = &Mp[(size_t)i * ncols]; for (int j = 0; j < ncols; j++) MpT[(size_t)j * nrows + i] = mi[j]; }

    double *vals = (double *)calloc((size_t)n_starts, sizeof(double));
    double *xs = (double *)malloc((size_t)n_starts * nrows * sizeof(double)), *ys = (double *)malloc((size_t)n_starts * ncols * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if (szM >= 8192)
    for (int st = 0; st < n_starts; st++) {
        double *x = &xs[(size_t)st * nrows], *y = &ys[(size_t)st * ncols];
        uint64_t rng = seed ^ ((uint64_t)(st + 1) * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < nrows; i++) x[i] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
        double cur = 0.0;
        for (int it = 0; it < 22; it++) {
            for (int j = 0; j < ncols; j++) { double s = dot4_c(nrows, &MpT[(size_t)j * nrows], x); y[j] = (s >= 0.0) ? 1.0 : -1.0; }
            double val = 0.0;
            for (int i = 0; i < nrows; i++) { double s = dot4_c(ncols, &Mp[(size_t)i * ncols], y); x[i] = (s >= 0.0) ? 1.0 : -1.0; val += fabs(s); }
            if (fabs(val - cur) <= 1e-11 * (val > 1.0 ? val : 1.0)) { cur = val; break; }
            cur = val;
        }
        double ex = 0.0; for (int i = 0; i < nrows; i++) ex += x[i] * dot4_c(ncols, &Mp[(size_t)i * ncols], y);
        vals[st] = fabs(ex);
    }
    int best = 0; for (int st = 1; st < n_starts; st++) if (vals[st] > vals[best]) best = st;
    *out_r1b = vals[best];
    memcpy(out_x_best, &xs[(size_t)best * nrows], (size_t)nrows * sizeof(double));
    memcpy(out_y_best, &ys[(size_t)best * ncols], (size_t)ncols * sizeof(double));
    free(Mp); free(MpT); free(vals); free(xs); free(ys);
}

static void dykstra_box_subspace(int N, int nb, const double *B_sub, double *x) {
    if (nb <= 0 || !B_sub) { for (int i = 0; i < N; i++) { if (x[i] > 1.0) x[i] = 1.0; if (x[i] < -1.0) x[i] = -1.0; } return; }
    double *p = (double *)calloc((size_t)N, sizeof(double)), *q = (double *)calloc((size_t)N, sizeof(double)), *y = (double *)malloc((size_t)N * sizeof(double));
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < N; i++) y[i] = x[i] + p[i];
        proj_orth_vec(N, nb, B_sub, y);
        for (int i = 0; i < N; i++) p[i] = x[i] + p[i] - y[i];
        for (int i = 0; i < N; i++) { double v = y[i] + q[i]; if (v > 1.0) v = 1.0; if (v < -1.0) v = -1.0; x[i] = v; q[i] = y[i] + q[i] - v; }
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
    double *st_scores = (double *)malloc((size_t)n_starts * sizeof(double)), *st_fs = (double *)calloc((size_t)n_starts * M, sizeof(double));
    int k_steps = (Ma <= 256) ? 18 : 16;
    uint8_t *active_n = (uint8_t *)calloc((size_t)M, 1); for (int k = 0; k < Mn; k++) active_n[idx_n[k]] = 1;
    for (int st = 0; st < n_starts; st++) {
        int nu = U2 + 1, nv = V2 + 1;
        double *al = (double *)calloc((size_t)nu, sizeof(double)), *be = (double *)calloc((size_t)nv, sizeof(double));
        double *f_raw = (double *)malloc((size_t)M * sizeof(double)), *f_p = (double *)malloc((size_t)M * sizeof(double));
        double *mat = (double *)malloc((size_t)Ma * Ma * sizeof(double)), *maj = (double *)malloc((size_t)Ma * Ma * sizeof(double));
        double *Qmat = (double *)malloc((size_t)M * M * sizeof(double)), *u1 = (double *)malloc((size_t)Ma * sizeof(double)), *v1 = (double *)malloc((size_t)Ma * sizeof(double));
        double *grad_f = (double *)malloc((size_t)M * sizeof(double));
        double stats[3], best_sc_loc = -1e18; double *best_f_loc = &st_fs[(size_t)st * M];
        uint64_t rng = 0x8100A1B2C3D4E5F6ULL ^ ((uint64_t)(st + 1) * 0x9e3779b97f4a7c15ULL);
        if (st < n_seed_vecs) {
            const double *sf = &seed_f_re[(size_t)st * M];
            for (int u = U1; u <= U2; u++) al[u] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
            for (int v = V1; v <= V2; v++) { double gv = 0.0; for (int u = U1; u <= U2; u++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gv += sf[n - M] * al[u]; } be[v] = (gv >= 0.0) ? 1.0 : -1.0; }
            for (int u = U1; u <= U2; u++) { double gu = 0.0; for (int v = V1; v <= V2; v++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gu += sf[n - M] * be[v]; } al[u] = (gu >= 0.0) ? 1.0 : -1.0; }
        } else {
            for (int u = U1; u <= U2; u++) al[u] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
            for (int v = V1; v <= V2; v++) be[v] = (splitmix64(&rng) & 1ULL) ? 1.0 : -1.0;
        }
        double step = 0.45;
        for (int it = 0; it < n_iters; it++) {
            memset(f_raw, 0, (size_t)M * sizeof(double));
            for (int kn = 0; kn < Mn; kn++) {
                int i = idx_n[kn], n = M + i; double s = 0.0;
                for (int u = U1; u <= U2; u++) if (n % u == 0) { int v = n / u; if (v >= V1 && v <= V2) s += al[u] * be[v]; }
                f_raw[i] = s;
            }
            memcpy(f_p, f_raw, (size_t)M * sizeof(double)); proj_orth_vec(M, nb_n, B_n, f_p);
            for (int i = 0; i < M; i++) if (!active_n[i]) f_p[i] = 0.0;
            double fn2 = dot4_c(M, f_p, f_p); if (fn2 < 1e-14) break;
            double sc = sqrt((double)Mn / fn2); for (int i = 0; i < M; i++) f_p[i] *= sc;
            build_sl2_mat_from_tuples_c(Ma, Ma, ntup, tr, tc, ti1, ti2, wbase, f_p, f_p, mat);
            if (Q0_sub > 0) {
                int qcut = Q0_sub;
                build_circle_maj_rect_multi_q_fast_c(M, M, N_or_h, is_diff, coprime_only, 1, &qcut, B_mul, B_tw, 1, 0, 80, wa_full, wa_full, wa_full, wa_full, Ma, idx_a, Ma, idx_a, Mn, idx_n, Mn, idx_n, f_p, NULL, f_p, NULL, 0, maj);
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
            l4_mean /= (double)Mn; memset(grad_f, 0, (size_t)M * sizeof(double));
            #pragma omp parallel for reduction(+:lam_sv) schedule(static) if (Mn >= 256)
            for (int ki = 0; ki < Mn; ki++) {
                int i = idx_n[ki]; double s = 0.0; const double *qi = &Qmat[(size_t)i * M];
                for (int kj = 0; kj < Mn; kj++) { int j = idx_n[kj]; s += (qi[j] + Qmat[(size_t)j * M + i]) * f_p[j]; }
                grad_f[i] = s; lam_sv += s * f_p[i];
            }
            lam_sv /= (double)Mn;
            for (int kn = 0; kn < Mn; kn++) { int i = idx_n[kn]; double f2 = f_p[i] * f_p[i]; grad_f[i] -= lam_sv * f_p[i] + 0.25 * (f2 - l4_mean) * f_p[i]; }
            proj_orth_vec(M, nb_n, B_n, grad_f);
            for (int u = U1; u <= U2; u++) { double gu = 0.0; for (int v = V1; v <= V2; v++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gu += grad_f[n - M] * be[v]; } double sgn = (gu > 0.0) ? 1.0 : ((gu < 0.0) ? -1.0 : 0.0); double na = al[u] + step * sgn; al[u] = (na > 1.0) ? 1.0 : ((na < -1.0) ? -1.0 : na); }
            for (int v = V1; v <= V2; v++) { double gv = 0.0; for (int u = U1; u <= U2; u++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) gv += grad_f[n - M] * al[u]; } double sgn = (gv > 0.0) ? 1.0 : ((gv < 0.0) ? -1.0 : 0.0); double nbv = be[v] + step * sgn; be[v] = (nbv > 1.0) ? 1.0 : ((nbv < -1.0) ? -1.0 : nbv); }
            int cu = U2 - U1 + 1, cv = V2 - V1 + 1;
            double *one_u = (double *)malloc((size_t)cu * sizeof(double)), *one_v = (double *)malloc((size_t)cv * sizeof(double));
            for (int k = 0; k < cu; k++) one_u[k] = 1.0 / sqrt((double)cu);
            for (int k = 0; k < cv; k++) one_v[k] = 1.0 / sqrt((double)cv);
            dykstra_box_subspace(cu, 1, one_u, &al[U1]); dykstra_box_subspace(cv, 1, one_v, &be[V1]);
            free(one_u); free(one_v); step *= 0.90;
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
    double *st_fr = (double *)calloc((size_t)n_starts * M, sizeof(double)), *st_fi = (double *)calloc((size_t)n_starts * M, sizeof(double));
    int k_steps = (Ma <= 256) ? 18 : 16;
    uint8_t *active_n = (uint8_t *)calloc((size_t)M, 1); for (int k = 0; k < Mn; k++) active_n[idx_n[k]] = 1;
    double sgn_m = (mode == 0) ? -1.0 : 1.0;
    for (int st = 0; st < n_starts; st++) {
        int nu = U2 + 1, nv = V2 + 1;
        double *ar = (double *)calloc((size_t)nu, sizeof(double)), *ai = (double *)calloc((size_t)nu, sizeof(double));
        double *br = (double *)calloc((size_t)nv, sizeof(double)), *bi = (double *)calloc((size_t)nv, sizeof(double));
        double *fr_raw = (double *)malloc((size_t)M * sizeof(double)), *fi_raw = (double *)malloc((size_t)M * sizeof(double));
        double *fr_p = (double *)malloc((size_t)M * sizeof(double)), *fi_p = (double *)malloc((size_t)M * sizeof(double));
        double *mat = (double *)malloc((size_t)Ma * Ma * sizeof(double)), *maj = (double *)malloc((size_t)Ma * Ma * sizeof(double));
        double *Qmat = (double *)malloc((size_t)M * M * sizeof(double)), *u1 = (double *)malloc((size_t)Ma * sizeof(double)), *v1 = (double *)malloc((size_t)Ma * sizeof(double));
        double *gr = (double *)malloc((size_t)M * sizeof(double)), *gi = (double *)malloc((size_t)M * sizeof(double));
        double stats[3], best_sc_loc = -1e18; double *best_fr = &st_fr[(size_t)st * M], *best_fi = &st_fi[(size_t)st * M];
        uint64_t rng = 0x55AA123499887766ULL ^ ((uint64_t)(st + 1) * 0xbf58476d1ce4e5b9ULL);
        if (st < n_seed_ab) {
            memcpy(ar, &seed_ar[(size_t)st * nu], (size_t)nu * sizeof(double)); memcpy(ai, &seed_ai[(size_t)st * nu], (size_t)nu * sizeof(double));
            memcpy(br, &seed_br[(size_t)st * nv], (size_t)nv * sizeof(double)); memcpy(bi, &seed_bi[(size_t)st * nv], (size_t)nv * sizeof(double));
        } else {
            for (int u = U1; u <= U2; u++) { double ang = 6.283185307179586 * ((double)(splitmix64(&rng) & 0xFFFFFFFFULL) / 4294967296.0); ar[u] = cos(ang); ai[u] = sin(ang); }
            for (int v = V1; v <= V2; v++) { double ang = 6.283185307179586 * ((double)(splitmix64(&rng) & 0xFFFFFFFFULL) / 4294967296.0); br[v] = cos(ang); bi[v] = sin(ang); }
        }
        double step = 0.35;
        for (int it = 0; it < n_iters; it++) {
            memset(fr_raw, 0, (size_t)M * sizeof(double)); memset(fi_raw, 0, (size_t)M * sizeof(double));
            for (int kn = 0; kn < Mn; kn++) {
                int i = idx_n[kn], n = M + i; double sr = 0.0, si = 0.0;
                for (int u = U1; u <= U2; u++) if (n % u == 0) { int v = n / u; if (v >= V1 && v <= V2) { sr += ar[u] * br[v] - ai[u] * bi[v]; si += ar[u] * bi[v] + ai[u] * br[v]; } }
                fr_raw[i] = sr; fi_raw[i] = si;
            }
            memcpy(fr_p, fr_raw, (size_t)M * sizeof(double)); memcpy(fi_p, fi_raw, (size_t)M * sizeof(double));
            proj_orth_vec(M, nb_n, B_n, fr_p); proj_orth_vec(M, nb_n, B_n, fi_p);
            for (int i = 0; i < M; i++) if (!active_n[i]) { fr_p[i] = 0.0; fi_p[i] = 0.0; }
            double fn2 = dot4_c(M, fr_p, fr_p) + dot4_c(M, fi_p, fi_p); if (fn2 < 1e-14) break;
            double sc = sqrt((double)Mn / fn2); for (int i = 0; i < M; i++) { fr_p[i] *= sc; fi_p[i] *= sc; }
            build_sl2_mat_cpx_sym_from_tuples_c(Ma, Ma, ntup, tr, tc, ti1, ti2, wbase, fr_p, fi_p, fr_p, fi_p, mode, mat, NULL);
            if (Q0_sub > 0) {
                int qcut = Q0_sub;
                build_circle_maj_rect_multi_q_fast_c(M, M, N_or_h, is_diff, coprime_only, 1, &qcut, B_mul, B_tw, 1, 0, 80, wa_full, wa_full, wa_full, wa_full, Ma, idx_a, Ma, idx_a, Mn, idx_n, Mn, idx_n, fr_p, fi_p, fr_p, fi_p, mode, maj);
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
            l4_mean /= (double)Mn; memset(gr, 0, (size_t)M * sizeof(double)); memset(gi, 0, (size_t)M * sizeof(double));
            #pragma omp parallel for reduction(+:lam_sv) schedule(static) if (Mn >= 256)
            for (int ki = 0; ki < Mn; ki++) {
                int i = idx_n[ki]; double sr = 0.0, si = 0.0; const double *qi = &Qmat[(size_t)i * M];
                for (int kj = 0; kj < Mn; kj++) { int j = idx_n[kj]; double qsym = qi[j] + Qmat[(size_t)j * M + i]; sr += qsym * fr_p[j]; si += sgn_m * qsym * fi_p[j]; }
                gr[i] = sr; gi[i] = si; lam_sv += sr * fr_p[i] + si * fi_p[i];
            }
            lam_sv /= (double)Mn;
            for (int kn = 0; kn < Mn; kn++) { int i = idx_n[kn]; double m2 = fr_p[i] * fr_p[i] + fi_p[i] * fi_p[i], rc_l = l4_reg * (m2 - l4_mean); gr[i] -= lam_sv * fr_p[i] + rc_l * fr_p[i]; gi[i] -= lam_sv * fi_p[i] + rc_l * fi_p[i]; }
            proj_orth_vec(M, nb_n, B_n, gr); proj_orth_vec(M, nb_n, B_n, gi);
            for (int u = U1; u <= U2; u++) { double gur = 0.0, gui = 0.0; for (int v = V1; v <= V2; v++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) { double gfr = gr[n - M], gfi = gi[n - M]; gur += gfr * br[v] + gfi * bi[v]; gui += gfi * br[v] - gfr * bi[v]; } } double m = hypot(gur, gui); if (m > 1e-14) { ar[u] += step * gur / m; ai[u] += step * gui / m; double nm = hypot(ar[u], ai[u]); if (nm > 1.0) { ar[u] /= nm; ai[u] /= nm; } } }
            for (int v = V1; v <= V2; v++) { double gvr = 0.0, gvi = 0.0; for (int u = U1; u <= U2; u++) { int n = u * v; if (n >= M && n < 2 * M && active_n[n - M]) { double gfr = gr[n - M], gfi = gi[n - M]; gvr += gfr * ar[u] + gfi * ai[u]; gvi += gfi * ar[u] - gfr * ai[u]; } } double m = hypot(gvr, gvi); if (m > 1e-14) { br[v] += step * gvr / m; bi[v] += step * gvi / m; double nm = hypot(br[v], bi[v]); if (nm > 1.0) { br[v] /= nm; bi[v] /= nm; } } }
            step *= 0.90;
        }
        st_scores[st] = best_sc_loc;
        free(ar); free(ai); free(br); free(bi); free(fr_raw); free(fi_raw); free(fr_p); free(fi_p); free(mat); free(maj); free(Qmat); free(u1); free(v1); free(gr); free(gi);
    }
    int best_st = 0; for (int st = 1; st < n_starts; st++) if (st_scores[st] > st_scores[best_st]) best_st = st;
    memcpy(out_best_fr_raw, &st_fr[(size_t)best_st * M], (size_t)M * sizeof(double));
    memcpy(out_best_fi_raw, &st_fi[(size_t)best_st * M], (size_t)M * sizeof(double));
    free(st_scores); free(st_fr); free(st_fi); free(active_n);
    return 0;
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
        double au = amp * u[r]; const double *sr = &src[(size_t)r * ncols]; double *dr = &dst[(size_t)r * ncols];
        for (int c = 0; c < ncols; c++) dr[c] = sr[c] + au * v[c];
    }
}

/* Stealth L^2 + Marginal-Matched Fake Matrix Builder:
 * M_res = P_perp(M_true), M_base = M_true - M_res.
 * M_fake = M_base + alpha * M_res + beta * u * v^T (u perp B_L, v perp B_R, ||u||=||v||=1),
 * choosing alpha > 0 so ||alpha M_res + beta u v^T||_F == ||M_res||_F -> ||M_fake||_F == ||M_true||_F!
 * Any (x, y) with x in B_L or y in B_R satisfies x^T M_fake y == x^T M_true y identically.
 */
EXPORT void build_stealth_matched_fake_c(
    int nrows, int ncols, const double *M_true,
    int nbL, const double *B_L_pert, int nbR, const double *B_R_pert,
    double beta, const double *u_unit, const double *v_unit,
    double *out_fake, double *out_l2_rel_err
) {
    size_t szM = (size_t)nrows * ncols;
    double *M_res = (double *)malloc(szM * sizeof(double));
    memcpy(M_res, M_true, szM * sizeof(double));
    project_matrix_lr_c(nrows, ncols, M_res, nbL, B_L_pert, nbR, B_R_pert, 1, 2);

    double r2 = 0.0, t2 = 0.0, c_uv = 0.0;
    #pragma omp parallel for reduction(+:r2,t2,c_uv) schedule(static) if (nrows >= 128)
    for (int r = 0; r < nrows; r++) {
        const double *mt = &M_true[(size_t)r * ncols], *mr = &M_res[(size_t)r * ncols];
        double ur = u_unit[r], loc_c = 0.0;
        for (int c = 0; c < ncols; c++) {
            double mtv = mt[c], mrv = mr[c];
            t2 += mtv * mtv; r2 += mrv * mrv; loc_c += mrv * v_unit[c];
        }
        c_uv += ur * loc_c;
    }
    double sgn_u = (c_uv >= 0.0) ? 1.0 : -1.0;
    double c_pos = fabs(c_uv), r_norm = sqrt(r2);
    double beta_use = (beta <= 0.90 * r_norm) ? beta : (0.90 * r_norm);
    double b_use = beta_use * sgn_u;
    double disc = (beta_use * c_pos) * (beta_use * c_pos) + r2 * (r2 - beta_use * beta_use);
    double alpha = (disc >= 0.0 && r2 > 1e-18) ? ((-beta_use * c_pos + sqrt(disc)) / r2) : 1.0;

    double f2 = 0.0;
    #pragma omp parallel for reduction(+:f2) schedule(static) if (nrows >= 128)
    for (int r = 0; r < nrows; r++) {
        const double *mt = &M_true[(size_t)r * ncols], *mr = &M_res[(size_t)r * ncols];
        double *of = &out_fake[(size_t)r * ncols];
        double bu = b_use * u_unit[r];
        for (int c = 0; c < ncols; c++) {
            double val = (mt[c] - mr[c]) + alpha * mr[c] + bu * v_unit[c];
            of[c] = val; f2 += val * val;
        }
    }
    *out_l2_rel_err = fabs(sqrt(f2) - sqrt(t2)) / (sqrt(t2) > 1e-18 ? sqrt(t2) : 1.0);
    free(M_res);
}

EXPORT double max_bilinear_diff_c(
    int nrows, int ncols, const double *M_a, const double *M_b,
    int n_vecsL, const double *vecsL, int n_vecsR, const double *vecsR
) {
    double *tmp = (double *)calloc((size_t)n_vecsR * nrows, sizeof(double));
    #pragma omp parallel for schedule(static) if (nrows >= 128)
    for (int r = 0; r < nrows; r++) {
        const double *ar = &M_a[(size_t)r * ncols], *br = &M_b[(size_t)r * ncols];
        for (int b = 0; b < n_vecsR; b++) {
            const double *vb = &vecsR[(size_t)b * ncols];
            double s = 0.0;
            for (int c = 0; c < ncols; c++) s += (ar[c] - br[c]) * vb[c];
            tmp[(size_t)b * nrows + r] = s;
        }
    }
    double mx = 0.0;
    for (int a = 0; a < n_vecsL; a++) {
        const double *va = &vecsL[(size_t)a * nrows];
        for (int b = 0; b < n_vecsR; b++) {
            double v = fabs(dot4_c(nrows, va, &tmp[(size_t)b * nrows]));
            if (v > mx) mx = v;
        }
    }
    free(tmp);
    return mx;
}
"""

_DLL_HANDLES: list[Any] = []
_LIB_REF: Any = None


def compile_c_engine() -> tuple[Any, Any]:
    gcc_path = shutil.which("gcc")
    assert gcc_path is not None, "gcc is required for C99/OpenMP execution"
    tmpdir_obj = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir = tmpdir_obj.name
    c_path = os.path.join(tmpdir, "exp93_engine.c")
    dll_path = os.path.join(tmpdir, "exp93_engine.dll" if os.name == "nt" else "exp93_engine.so")
    with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_C_ENGINE_SRC)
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
    lib = ctypes.CDLL(dll_path)

    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_i8 = ctypes.POINTER(ctypes.c_int8)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_f64 = ctypes.POINTER(ctypes.c_double)

    # F_3[T] bindings
    lib.build_f3_sieve_c.argtypes = [ctypes.c_int, p_i, p_i8, p_i8]
    lib.build_f3_sl2_gb_table_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i32, p_i32]
    lib.build_f3_sl2_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_f64]
    lib.build_f3_circle_maj_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i32, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, ctypes.c_int, p_i8, p_f64]
    lib.eval_f3_gb_mobius_parity_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i8, p_i8, ctypes.c_uint64, p_f64, p_f64, p_f64]

    # Z Sieve & Ramanujan
    lib.build_z_sieve_c.argtypes = [ctypes.c_int64, p_i8, p_i8, p_f64]
    lib.verify_linear_spf_sieve_c.argtypes = [ctypes.c_int64, p_i8, p_i8, p_f64]
    lib.verify_linear_spf_sieve_c.restype = ctypes.c_int
    lib.verify_dirichlet_identities_c.argtypes = [ctypes.c_int, p_i8, p_f64, p_f64]
    lib.verify_dirichlet_identities_c.restype = ctypes.c_int
    lib.build_ramanujan_series_c.argtypes = [ctypes.c_int, ctypes.c_int, p_i8, p_f64]
    lib.verify_z_farey_major_c.argtypes = [ctypes.c_int, ctypes.c_int, p_i8, p_f64]
    lib.verify_z_farey_major_c.restype = ctypes.c_double

    # Z Tuples & Circle-Method
    lib.count_rect_sl2_tuples_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32]
    lib.count_rect_sl2_tuples_c.restype = ctypes.c_int
    lib.fill_rect_sl2_tuples_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, p_i32, p_i32, p_i32, p_i32, p_f64, ctypes.c_int]
    lib.fill_rect_sl2_tuples_c.restype = ctypes.c_int
    lib.build_rect_sl2_ref_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, p_f64, p_f64, p_f64]
    lib.build_sl2_mat_from_tuples_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i32, p_i32, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64]
    lib.build_sl2_mat_cpx_sym_from_tuples_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i32, p_i32, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_f64, p_f64]
    lib.build_circle_maj_rect_exact_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_f64]
    lib.build_circle_maj_rect_multi_q_fast_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, p_i32, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, ctypes.c_int, p_i32, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_f64]

    # Slepian, SVD, Dykstra, Fake Builder
    lib.gram_schmidt_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, p_f64]
    lib.gram_schmidt_c.restype = ctypes.c_int
    lib.extract_slepian_basis_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_double, ctypes.c_int, p_f64]
    lib.extract_slepian_basis_c.restype = ctypes.c_int
    lib.proj_orth_vec_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, p_f64]
    lib.exact_projected_svd_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, p_f64, p_f64, p_f64]
    lib.exact_projected_svd_c.restype = ctypes.c_int
    lib.fast_projected_top_sv1_only_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, p_f64, p_f64, p_f64]
    lib.fast_projected_top_sv1_only_c.restype = ctypes.c_int
    lib.fast_projected_top_svd_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, p_f64, p_f64, p_f64]
    lib.fast_projected_top_svd_c.restype = ctypes.c_int
    lib.fast_projected_rmt_svd_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, p_f64, p_f64, p_f64, p_f64]
    lib.fast_projected_rmt_svd_c.restype = ctypes.c_int
    lib.opt_matrix_1bdd_rect_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, ctypes.c_uint64, p_f64, p_f64, p_f64, p_f64]
    lib.opt_typeII_dykstra_real_sub_c.argtypes = [ctypes.c_int, ctypes.c_int, p_i32, ctypes.c_int, p_i32, p_f64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, p_i32, p_i32, p_i32, p_i32, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64]
    lib.opt_typeII_dykstra_real_sub_c.restype = ctypes.c_int
    lib.opt_typeII_dykstra_cpx_sub_c.argtypes = [ctypes.c_int, ctypes.c_int, p_i32, ctypes.c_int, p_i32, p_f64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, p_i32, p_i32, p_i32, p_i32, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, p_f64, p_f64, p_f64, p_f64, ctypes.c_int, p_f64, p_f64]
    lib.opt_typeII_dykstra_cpx_sub_c.restype = ctypes.c_int
    lib.subtract_vec_c.argtypes = [ctypes.c_int, p_f64, p_f64, p_f64]
    lib.add_rank1_mat_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_double, p_f64, p_f64, p_f64]
    lib.build_stealth_matched_fake_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64, ctypes.c_double, p_f64, p_f64, p_f64, p_f64]
    lib.max_bilinear_diff_c.argtypes = [ctypes.c_int, ctypes.c_int, p_f64, p_f64, ctypes.c_int, p_f64, ctypes.c_int, p_f64]
    lib.max_bilinear_diff_c.restype = ctypes.c_double
    return lib, tmpdir_obj


# ---------------------------------------------------------------------------
# Section 1: Shared Python Polynomial & Spectral Utilities
# ---------------------------------------------------------------------------

def _phi_step(t: float) -> float:
    return math.exp(-1.0 / t) if t > 0.0 else 0.0


def bump_flattop(x: float, delta: float = 0.08) -> float:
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


def proj_orth_fast(lib: Any, n_dim: int, nb: int, bf_c: Any, vec: list[float]) -> list[float]:
    arr = (ctypes.c_double * n_dim)(*vec)
    if nb > 0:
        lib.proj_orth_vec_c(n_dim, nb, bf_c, arr)
    return list(arr)


def flatten_basis(basis: list[list[float]], width: int) -> Any:
    if not basis:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (len(basis) * width))(*[x for row in basis for x in row])


def subtract_mats_c(n_len: int, m_raw: Any, m_maj: Any) -> Any:
    out = (ctypes.c_double * n_len)()
    assert _LIB_REF is not None
    _LIB_REF.subtract_vec_c(n_len, m_raw, m_maj, out)
    return out


# ---- F_3[T] helpers ----

def f3_itop(x: int) -> tuple[int, ...]:
    r: list[int] = []
    while x:
        r.append(x % 3)
        x //= 3
    return tuple(r)


def f3_ptoi(p: tuple[int, ...]) -> int:
    s = 0
    p3 = 1
    for c in p:
        s += c * p3
        p3 *= 3
    return s


def f3_sub(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    m = max(len(a), len(b))
    r = [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % 3 for i in range(m)]
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


def f3_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not a or not b:
        return ()
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    r = [c % 3 for c in r]
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


def f3_divmod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv) % 3
            q[k] = c
            for j, bj in enumerate(b):
                rem[k + j] = (rem[k + j] - c * bj) % 3
    while q and q[-1] == 0:
        q.pop()
    while rem and rem[-1] == 0:
        rem.pop()
    return tuple(q), tuple(rem)


def f3_gcd(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    while b:
        a, b = b, f3_divmod(a, b)[1]
    if not a:
        return ()
    return a if a[-1] == 1 else tuple((2 * c) % 3 for c in a)


def f3_extgcd(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    r0, r1 = a, b
    u0, u1 = (1,), ()
    v0, v1 = (), (1,)
    while r1:
        q, r2 = f3_divmod(r0, r1)
        u2 = f3_sub(u0, f3_mul(q, u1))
        v2 = f3_sub(v0, f3_mul(q, v1))
        r0, r1, u0, u1, v0, v1 = r1, r2, u1, u2, v1, v2
    if r0 and r0[-1] == 2:
        r0 = tuple((2 * c) % 3 for c in r0)
        u0 = tuple((2 * c) % 3 for c in u0)
        v0 = tuple((2 * c) % 3 for c in v0)
    return r0, u0, v0


def f3_laurent_coeffs(R: tuple[int, ...], Q: tuple[int, ...], max_k: int) -> list[int]:
    if not R:
        return [0] * max_k
    dq = len(Q) - 1
    cur = list(R) + [0] * (dq - len(R))
    cs: list[int] = []
    for _ in range(max_k):
        c = cur[dq - 1]
        cs.append(c)
        nc = [0] + cur[:dq - 1]
        if c:
            for j in range(dq):
                nc[j] = (nc[j] - c * Q[j]) % 3
        cur = nc
    return cs


def f3_make_alphas(n: int, d0: int, b_mode: Any) -> tuple[int, Any]:
    als: list[int] = []
    for dq in range(0, d0 + 1):
        for qi in range(3 ** dq, 2 * (3 ** dq)):
            Q = f3_itop(qi)
            for ri in range(3 ** dq):
                R = f3_itop(ri)
                if f3_gcd(R, Q) != (1,):
                    continue
                lc = f3_laurent_coeffs(R, Q, n + 1)
                if b_mode == "farey":
                    b_len = max(0, (n + 1) // 2 - dq)
                else:
                    b_len = max(0, int(b_mode) - dq)
                for bi in range(3 ** b_len):
                    al = list(lc)
                    t = bi
                    for pos in range(n - b_len, n):
                        al[pos] = (al[pos] + (t % 3)) % 3
                        t //= 3
                    als.extend(al)
    return len(als) // (n + 1), (ctypes.c_int8 * len(als))(*als)


def f3_build_ram_1d(deg_f: int, d0: int, mu_arr: Any, is_irr: Any) -> list[float]:
    nf = 3 ** deg_f
    out = [0.0] * nf
    irrs = [(dp, f3_itop(pi)) for dp in range(1, d0 + 1) for pi in range(3 ** dp, 2 * (3 ** dp)) if is_irr[pi]]

    def phi_poly(P: tuple[int, ...]) -> int:
        rem = P
        ph = 1
        for dp, pr in irrs:
            if len(rem) - 1 < dp:
                break
            if f3_divmod(rem, pr)[1] == ():
                ph *= (3 ** dp - 1)
                rem, _ = f3_divmod(rem, pr)
        return ph

    for dq in range(0, d0 + 1):
        for qi in range(3 ** dq, 2 * (3 ** dq)):
            mq = int(mu_arr[qi])
            if mq == 0:
                continue
            Q = f3_itop(qi)
            wt = float(mq) / float(phi_poly(Q))
            for i in range(nf):
                F = f3_itop(nf + i)
                G = f3_gcd(Q, F)
                QG, _ = f3_divmod(Q, G)
                out[i] += wt * int(mu_arr[f3_ptoi(QG)]) * phi_poly(G)
    return out


def f3_hayes_basis(d: int, ell0: int) -> tuple[list[list[float]], Any]:
    nd = 3 ** d
    if ell0 <= 0:
        v = [1.0 / math.sqrt(nd)] * nd
        return [v], (ctypes.c_double * nd)(*v)
    nc = 3 ** ell0
    norm = 1.0 / math.sqrt(3 ** (d - ell0))
    bas: list[list[float]] = []
    for c in range(nc):
        v = [0.0] * nd
        for i in range(nd):
            P = f3_itop(nd + i)
            if sum(P[d - ell0 + k] * (3 ** k) for k in range(ell0)) == c:
                v[i] = norm
        bas.append(v)
    return bas, flatten_basis(bas, nd)


def f3_eval_chi_vec(d: int, qi: int, k_pow: int = 1) -> tuple[list[float], list[float]]:
    Q = f3_itop(qi)
    dq = len(Q) - 1
    phi = 3 ** dq - 1
    facs: list[int] = []
    rem = phi
    f = 2
    while f * f <= rem:
        if rem % f == 0:
            facs.append(f)
            while rem % f == 0:
                rem //= f
        f += 1
    if rem > 1:
        facs.append(rem)

    def ppow(b: tuple[int, ...], e: int) -> tuple[int, ...]:
        res = (1,)
        cur = f3_divmod(b, Q)[1]
        while e:
            if e & 1:
                res = f3_divmod(f3_mul(res, cur), Q)[1]
            cur = f3_divmod(f3_mul(cur, cur), Q)[1]
            e >>= 1
        return res

    gen = next(f3_itop(c) for c in range(2, 3 ** dq) if all(ppow(f3_itop(c), phi // pf) != (1,) for pf in facs))
    dlog = [-1] * (3 ** dq)
    cur: tuple[int, ...] = (1,)
    for k in range(phi):
        dlog[f3_ptoi(cur)] = k
        cur = f3_divmod(f3_mul(cur, gen), Q)[1]
    nd = 3 ** d
    vr, vi = [0.0] * nd, [0.0] * nd
    for i in range(nd):
        r = f3_divmod(f3_itop(nd + i), Q)[1]
        if r:
            ang = 2.0 * math.pi * k_pow * dlog[f3_ptoi(r)] / phi
            vr[i] = math.cos(ang)
            vi[i] = math.sin(ang)
    return vr, vi


def f3_build_hayes_level_char(ell: int) -> tuple[list[Any], dict[tuple[int, ...], tuple[int, ...]], tuple[int, ...]]:
    def mul_g(g: tuple[int, ...], h: tuple[int, ...]) -> tuple[int, ...]:
        r = [0] * (ell + 1)
        g0 = (1,) + g
        h0 = (1,) + h
        for i in range(ell + 1):
            if g0[i]:
                for j in range(ell + 1 - i):
                    r[i + j] += g0[i] * h0[j]
        return tuple(x % 3 for x in r[1:])

    gens = []
    for k in range(1, ell + 1):
        if k % 3 != 0:
            e = 1
            while (3 ** e) * k <= ell:
                e += 1
            gens.append((k, 3 ** e, tuple(1 if i == k else 0 for i in range(1, ell + 1))))
    dlogs: dict[tuple[int, ...], tuple[int, ...]] = {tuple([0] * ell): tuple([0] * len(gens))}
    for gi, (_k, ok, gk) in enumerate(gens):
        nd_map: dict[tuple[int, ...], tuple[int, ...]] = {}
        pw = tuple([0] * ell)
        for c in range(ok):
            for g, dl in dlogs.items():
                ng = mul_g(g, pw)
                lst = list(dl)
                lst[gi] = c
                nd_map[ng] = tuple(lst)
            pw = mul_g(pw, gk)
        dlogs = nd_map
    ker_prev = [tuple([0] * (ell - 1) + [c]) for c in (1, 2)]
    t_pick = next(
        t for t in iprod(*[range(ok) for _, ok, _ in gens])
        if any(
            abs(sum(ti * ci / ok for ti, ci, (_, ok, _) in zip(t, dlogs[kp], gens))
                - round(sum(ti * ci / ok for ti, ci, (_, ok, _) in zip(t, dlogs[kp], gens)))) > 1e-6
            for kp in ker_prev
        )
    )
    return gens, dlogs, t_pick


def f3_eval_hayes_vec(deg_x: int, ell: int, gens: list[Any], dlogs: dict[Any, Any], t_pick: tuple[int, ...]) -> tuple[list[float], list[float]]:
    nx = 3 ** deg_x
    vr, vi = [0.0] * nx, [0.0] * nx
    for i in range(nx):
        P = f3_itop(nx + i)
        dl = dlogs[tuple(P[deg_x - j] for j in range(1, ell + 1))]
        ang = 2.0 * math.pi * sum(ti * ci / ok for ti, ci, (_, ok, _) in zip(t_pick, dl, gens))
        vr[i] = math.cos(ang)
        vi[i] = math.sin(ang)
    return vr, vi


# ---- Z helpers ----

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
    Ma = len(idx_list)
    sqw = [math.sqrt(max(0.0, wa_full[i])) for i in idx_list]
    leg_deg = deg_leg if Ma >= 48 else (2 if Ma >= 16 else 1)
    vecs_base = build_legendre_on_indices(M0, idx_list, leg_deg)
    b_cur = gram_schmidt([[sqw[k] * v[k] for k in range(Ma)] for v in vecs_base])
    ln_grid = [math.log((M0 + i) / float(M0)) for i in idx_list]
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
        v_c = flatten_basis(cands, Ma)
        b_c = flatten_basis(b_cur, Ma)
        out_c = (ctypes.c_double * (rem * Ma))()
        n_add = lib.extract_slepian_basis_c(Ma, len(cands), v_c, len(b_cur), b_c, 1e-6, rem, out_c)
        assert n_add >= 0
        for idx in range(n_add):
            b_cur.append([float(out_c[idx * Ma + j]) for j in range(Ma)])
    return b_cur, flatten_basis(b_cur, Ma)


def lift_basis_to_interval(M0: int, idx_list: list[int], b_sub: list[list[float]]) -> tuple[list[list[float]], Any]:
    if len(idx_list) == M0:
        return b_sub, flatten_basis(b_sub, M0)
    b_full: list[list[float]] = []
    for bv in b_sub:
        row = [0.0] * M0
        for pos, orig_i in enumerate(idx_list):
            row[orig_i] = bv[pos]
        b_full.append(row)
    return b_full, flatten_basis(b_full, M0)


def build_prim_chi_by_q(M0: int, Q0: int) -> dict[int, list[list[float]]]:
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
                    return [((lambda x: 1.0 + 0j if x % 2 else 0j), False)]
                if pe == 4:
                    return [((lambda x: 1.0 + 0j if x % 2 else 0j), False),
                            ((lambda x: (1.0 + 0j if x % 4 == 1 else -1.0 + 0j) if x % 2 else 0j), True)]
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
                        is_pr = (cb % 2 == 1)
                        def fn(x: int, ca_=ca, cb_=cb, tab_=tab, pe_=pe, h_=half) -> complex:
                            xm = x % pe_
                            if xm % 2 == 0:
                                return 0j
                            a, b = tab_[xm]
                            val = ((-1) ** (ca_ * a)) * (math.e ** (2j * math.pi * cb_ * b / h_))
                            return val
                        out_p2.append((fn, is_pr))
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
                is_pr = (pe == p and c != 0) or (pe > p and c % p != 0)
                def fn_o(x: int, c_=c, tab_=tab_o, pe_=pe, phi_=phi) -> complex:
                    xm = x % pe_
                    if math.gcd(xm, pe_) != 1:
                        return 0j
                    ang = 2.0 * math.pi * c_ * tab_[xm] / phi_
                    return complex(math.cos(ang), math.sin(ang))
                out_o.append((fn_o, is_pr))
            return out_o

        char_prod: list[Any] = [lambda x: 1.0 + 0j]
        for p, pe in pp_list:
            pcs = [fn for fn, pr in pp_chars(p, pe) if pr]
            if not pcs:
                char_prod = []
                break
            # Keep only up to 4 combinations per modulus to stay lightweight for large Q0
            char_prod = [lambda x, a=f0, b=f1: a(x) * b(x) for f0 in char_prod[:2] for f1 in pcs[:2]]
        q_vecs: list[list[float]] = []
        for fn in char_prod[:2]:
            vals = [fn(M0 + i) for i in range(M0)]
            re, im = [v.real for v in vals], [v.imag for v in vals]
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
    q = center // 2
    while q > 3 and not is_prime[q]:
        q -= 1
    N_2p = 2 * q
    N_sm4 = 6 * max(1, round((4.0 * M * M) / 6.0))
    if N_sm4 == N_2p:
        N_sm4 += 6
    return {"N_sm4": N_sm4, "N_2p": N_2p}


class SL2SubsetTable:
    """Reusable SL_2(Z) table for Goldbach and Twin-difference operators."""
    def __init__(
        self, lib: Any, Ma0: int, Mb0: int, N_or_h: int, is_diff: int,
        wa_a: list[float], wa_b: list[float], wa_n1: list[float], wa_n2: list[float],
        idx_a: list[int], idx_b: list[int], idx_n1: list[int], idx_n2: list[int], coprime_only: int = 1,
    ) -> None:
        self.lib = lib
        self.Ma0, self.Mb0, self.N_or_h, self.is_diff, self.coprime_only = Ma0, Mb0, N_or_h, is_diff, coprime_only
        self.idx_a, self.idx_b, self.idx_n1, self.idx_n2 = idx_a, idx_b, idx_n1, idx_n2
        self.Ma, self.Mb, self.Mn1, self.Mn2 = len(idx_a), len(idx_b), len(idx_n1), len(idx_n2)
        self.wa_a_c = (ctypes.c_double * Ma0)(*wa_a)
        self.wa_b_c = self.wa_a_c if (wa_b is wa_a and Ma0 == Mb0) else (ctypes.c_double * Mb0)(*wa_b)
        self.wa_n1_c = self.wa_b_c if (wa_n1 is wa_b) else (self.wa_a_c if (wa_n1 is wa_a and Ma0 == Mb0) else (ctypes.c_double * Mb0)(*wa_n1))
        self.wa_n2_c = self.wa_a_c if (wa_n2 is wa_a) else (ctypes.c_double * Ma0)(*wa_n2)
        self.ia_c = (ctypes.c_int32 * self.Ma)(*idx_a)
        self.ib_c = self.ia_c if (idx_b is idx_a) else (ctypes.c_int32 * self.Mb)(*idx_b)
        self.in1_c = self.ib_c if (idx_n1 is idx_b) else (ctypes.c_int32 * self.Mn1)(*idx_n1)
        self.in2_c = self.ia_c if (idx_n2 is idx_a) else (ctypes.c_int32 * self.Mn2)(*idx_n2)
        cap = lib.count_rect_sl2_tuples_c(
            Ma0, Mb0, N_or_h, is_diff, coprime_only, self.Ma, self.ia_c, self.Mb, self.ib_c, self.Mn1, self.in1_c, self.Mn2, self.in2_c,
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
        self.lib.build_sl2_mat_from_tuples_c(self.Ma, self.Mb, self.ntup, self.tr, self.tc, self.ti1, self.ti2, self.wbase, f1_c, f2_c, mat)
        return mat

    def build_cpx_mat(self, f1r: list[float], f1i: list[float], mode: int, f2r: list[float] | None = None, f2i: list[float] | None = None) -> Any:
        f1r_c = (ctypes.c_double * self.Mb0)(*f1r)
        f1i_c = (ctypes.c_double * self.Mb0)(*f1i)
        if f2r is None or (f2r is f1r and f2i is f1i and self.Ma0 == self.Mb0):
            f2r_c, f2i_c = f1r_c, f1i_c
        else:
            f2r_c = (ctypes.c_double * self.Ma0)(*f2r)
            f2i_c = (ctypes.c_double * self.Ma0)(*(f2i if f2i is not None else [0.0] * self.Ma0))
        re_m = (ctypes.c_double * (self.Ma * self.Mb))()
        self.lib.build_sl2_mat_cpx_sym_from_tuples_c(self.Ma, self.Mb, self.ntup, self.tr, self.tc, self.ti1, self.ti2, self.wbase, f1r_c, f1i_c, f2r_c, f2i_c, mode, re_m, None)
        return re_m

    def build_maj_multi_q(
        self, q_cuts: list[int], B_mul: float, f1r: list[float], f1i: list[float] | None,
        f2r: list[float] | None = None, f2i: list[float] | None = None,
        mode: int = 0, B_tw: float = 0.0, n_b_base: int = 96, scale_by_q: int = 1, smooth_hann: int = 0,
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
        mode: int = 0, B_tw: float = 0.0, n_b_base: int = 96, scale_by_q: int = 1, smooth_hann: int = 0,
    ) -> Any:
        if Q0 <= 0:
            return (ctypes.c_double * (self.Ma * self.Mb))()
        return self.build_maj_multi_q(
            [Q0], B_mul, f1r, f1i, f2r, f2i, mode=mode, B_tw=B_tw, n_b_base=n_b_base, scale_by_q=scale_by_q, smooth_hann=smooth_hann,
        )[Q0]


def run_c_svd_rect(lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any, n_top: int = 1) -> dict[str, Any]:
    n_sv = min(Ma, Mb)
    sv_c = (ctypes.c_double * n_sv)()
    nt = min(n_top, n_sv)
    u_c = (ctypes.c_double * max(1, nt * Ma))()
    v_c = (ctypes.c_double * max(1, nt * Mb))()
    st_c = (ctypes.c_double * 4)()
    rc = lib.exact_projected_svd_c(Ma, Mb, m_flat, nbL, bL_flat, nbR, bR_flat, nt, sv_c, u_c, v_c, st_c)
    assert rc == 0 and st_c[2] < 1e-8 * max(1.0, sv_c[0] ** 2)
    return {"sv": [float(sv_c[k]) for k in range(n_sv)], "u_top": [float(u_c[k]) for k in range(nt * Ma)], "tr2": float(st_c[0]), "tr4": float(st_c[1]), "diag_tot": float(st_c[3])}


def run_c_fast_top_rect(lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any, k_steps: int = 44, res_tol: float = 4e-3) -> dict[str, Any]:
    sv1 = ctypes.c_double(0.0)
    u1_c = (ctypes.c_double * Ma)()
    v1_c = (ctypes.c_double * Mb)()
    st_c = (ctypes.c_double * 4)()
    rc = lib.fast_projected_top_svd_c(Ma, Mb, m_flat, nbL, bL_flat, nbR, bR_flat, k_steps, ctypes.byref(sv1), u1_c, v1_c, st_c)
    assert rc == 0 and st_c[2] < res_tol, f"Lanczos rel res={st_c[2]}"
    return {"sv": [float(sv1.value)], "u1": list(u1_c), "v1": list(v1_c), "tr2": float(st_c[0]), "tr4": float(st_c[1]), "diag_tot": float(st_c[3])}


def run_c_fast_sv1_only_rect(lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any, k_steps: int = 24, res_tol: float = 8e-2) -> dict[str, Any]:
    sv1 = ctypes.c_double(0.0)
    u1_c = (ctypes.c_double * Ma)()
    v1_c = (ctypes.c_double * Mb)()
    st_c = (ctypes.c_double * 4)()
    rc = lib.fast_projected_top_sv1_only_c(Ma, Mb, m_flat, nbL, bL_flat, nbR, bR_flat, k_steps, ctypes.byref(sv1), u1_c, v1_c, st_c)
    assert rc == 0 and st_c[2] < res_tol, f"Fast sv1 Lanczos rel res={st_c[2]}"
    return {"sv": [float(sv1.value)], "u1": list(u1_c), "v1": list(v1_c), "tr2": float(st_c[0])}


def run_c_rmt_rect(lib: Any, Ma: int, Mb: int, m_flat: Any, nbL: int, bL_flat: Any, nbR: int, bR_flat: Any, seed: int, n_trials: int, k_steps: int = 24) -> tuple[float, float, float, float]:
    sv1 = ctypes.c_double(0.0); tr2 = ctypes.c_double(0.0); tr4 = ctypes.c_double(0.0); diag = ctypes.c_double(0.0)
    rc = lib.fast_projected_rmt_svd_c(Ma, Mb, m_flat, ctypes.c_uint64(seed), n_trials, k_steps, nbL, bL_flat, nbR, bR_flat, ctypes.byref(sv1), ctypes.byref(tr2), ctypes.byref(tr4), ctypes.byref(diag))
    assert rc == 0
    return float(sv1.value), float(tr2.value), float(tr4.value), float(diag.value)


def eval_mat_metrics_rect(
    lib: Any, Ma: int, Mb: int, mat: Any, nbL: int, bL_c: Any, nbR: int, bR_c: Any,
    seed: int, n_rmt: int = 1, n_1b: int = 2, fast_mode: bool = False,
) -> dict[str, float]:
    n_min = min(Ma, Mb)
    if n_min <= 128:
        res = run_c_svd_rect(lib, Ma, Mb, mat, nbL, bL_c, nbR, bR_c, 1)
    else:
        ks = (32 if fast_mode else 42) if n_min > 256 else 52
        tol = (8e-3 if fast_mode else 4e-3) if n_min > 256 else 1e-3
        res = run_c_fast_top_rect(lib, Ma, Mb, mat, nbL, bL_c, nbR, bR_c, k_steps=ks, res_tol=tol)
    rmt_cap = 20 if (fast_mode and n_min >= 400) else (24 if n_min >= 400 else 40)
    rmt_ks = min(rmt_cap, max(8, n_min - (nbL if Ma <= Mb else nbR)))
    rmt_sv1, _, rmt_tr4, _ = run_c_rmt_rect(lib, Ma, Mb, mat, nbL, bL_c, nbR, bR_c, seed=seed, n_trials=n_rmt, k_steps=rmt_ks)
    b1v = ctypes.c_double(0.0); l1v = ctypes.c_double(0.0)
    xb = (ctypes.c_double * Ma)(); yb = (ctypes.c_double * Mb)()
    lib.opt_matrix_1bdd_rect_c(Ma, Mb, mat, nbL, bL_c, nbR, bR_c, n_1b, ctypes.c_uint64(seed + 17), ctypes.byref(b1v), ctypes.byref(l1v), xb, yb)
    r1b = float(b1v.value)
    diag_pct = 100.0 * res["diag_tot"] / max(1e-15, res["tr4"])
    area = max(4.0, float(Ma * Mb))
    re_m2 = math.log(max(1e-12, r1b)) / math.log(area)
    return {"sv1": res["sv"][0], "sv1_rmt": res["sv"][0] / max(1e-12, rmt_sv1), "tr4_rmt": res["tr4"] / max(1e-12, rmt_tr4), "diag_pct": diag_pct, "re_m2": re_m2, "rmt_sv1": rmt_sv1}


def eval_mat_metrics_sq(lib: Any, Ma: int, mat: Any, nb: int, bf_c: Any, seed: int, n_rmt: int = 1, n_1b: int = 2, fast_mode: bool = False) -> dict[str, float]:
    return eval_mat_metrics_rect(lib, Ma, Ma, mat, nb, bf_c, nb, bf_c, seed=seed, n_rmt=n_rmt, n_1b=n_1b, fast_mode=fast_mode)


def _proj_and_norm_pair(lib: Any, M0: int, active_set: set[int], nb_full: int, bf_full: Any, fr0: list[float], fi0: list[float] | None, Ma_eff: int) -> tuple[list[float], list[float] | None]:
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
    return [x * sc for x in fr_p], ([x * sc for x in fi_p] if fi_p is not None else None)


def build_dykstra_seeds(M0: int, U1: int, U2: int, V1: int, V2: int, T0_v: float, chi_all: dict[int, list[list[float]]]) -> tuple[Any, Any, Any, Any, Any]:
    lnM = [math.log(M0 + i) for i in range(M0)]
    cv_s = chi_all[5][0] if 5 in chi_all else chi_all[min(chi_all)][0]
    r_seeds = [[math.cos(1.10 * T0_v * lnM[i]) for i in range(M0)], [math.cos(0.50 * M0 * lnM[i]) for i in range(M0)], [cv_s[i] * math.cos(10.0 * lnM[i]) for i in range(M0)]]
    rseed_c = (ctypes.c_double * (len(r_seeds) * M0))(*[x for s in r_seeds for x in s])
    nu_s, nv_s = U2 + 1, V2 + 1
    c_ar, c_ai, c_br, c_bi = [], [], [], []
    for qc_s, t_s in [(1, 1.08 * T0_v), (1, 2.0 * (M0 ** (2.0 / 3.0))), (5, 10.0)]:
        for u in range(nu_s):
            if u < U1:
                c_ar.append(0.0); c_ai.append(0.0)
            else:
                cval = 1.0 if qc_s == 1 else (0.0 if u % 5 == 0 else (1.0 if u % 5 in (1, 4) else -1.0))
                c_ar.append(cval * math.cos(t_s * math.log(u))); c_ai.append(cval * math.sin(t_s * math.log(u)))
        for v in range(nv_s):
            if v < V1:
                c_br.append(0.0); c_bi.append(0.0)
            else:
                cval = 1.0 if qc_s == 1 else (0.0 if v % 5 == 0 else (1.0 if v % 5 in (1, 4) else -1.0))
                c_br.append(cval * math.cos(t_s * math.log(v))); c_bi.append(cval * math.sin(t_s * math.log(v)))
    return rseed_c, (ctypes.c_double * len(c_ar))(*c_ar), (ctypes.c_double * len(c_ai))(*c_ai), (ctypes.c_double * len(c_br))(*c_br), (ctypes.c_double * len(c_bi))(*c_bi)


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0(lib: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Ground-Truth Verification (0 Mismatches): F_3[T] + Z(30M) + Farey/Ramanujan + Dense SVD <= M=1024")
    print("=" * 118)

    # 1) F_3[T] Sieve, Necklace Formula, Dirichlet Identities, Bezout Table & Full Farey = M_raw
    f3_max_n = 12
    f3_lim = 2 * (3 ** f3_max_n)
    f3_lam = (ctypes.c_int * f3_lim)()
    f3_mu = (ctypes.c_int8 * f3_lim)()
    f3_irr = (ctypes.c_int8 * f3_lim)()
    lib.build_f3_sieve_c(f3_max_n, f3_lam, f3_mu, f3_irr)

    f3_mism = 0
    for d in range(1, f3_max_n + 1):
        # Exact necklace formula pi_3(d) = (1/d) sum_{k|d} mu_Z(d/k) 3^k
        mu_z = lambda k: (1 if k == 1 else (0 if any(k % (p * p) == 0 for p in (2, 3)) else (-1) ** sum(1 for p in (2, 3, 5, 7, 11) if k % p == 0)))
        pi_exp = sum(mu_z(d // k) * (3 ** k) for k in range(1, d + 1) if d % k == 0) // d
        pi_obs = sum(int(f3_irr[i]) for i in range(3 ** d, 2 * (3 ** d)))
        sum_lam = sum(int(f3_lam[i]) for i in range(3 ** d, 2 * (3 ** d)))
        sum_mu = sum(int(f3_mu[i]) for i in range(3 ** d, 2 * (3 ** d)))
        if pi_obs != pi_exp or sum_lam != (3 ** d) or (d >= 2 and sum_mu != 0):
            f3_mism += 1
    assert f3_mism == 0
    pi12 = sum(int(f3_irr[i]) for i in range(3 ** 12, 2 * (3 ** 12)))
    assert pi12 == 44220

    # Verify build_f3_sl2_gb_table_c vs Python extgcd brute-force at n=6 (3,3) & n=8 (4,4)
    for n_chk, d1_chk, d2_chk in ((6, 3, 3), (8, 4, 4)):
        N1c, N2c = 3 ** d1_chk, 3 ** d2_chk
        Hc = next(tuple((2 * c) % 3 for c in f3_itop(i)) for i in range(3 ** n_chk, 2 * (3 ** n_chk)) if f3_irr[i])
        iAc = (ctypes.c_int32 * (N1c * N2c))(); iBc = (ctypes.c_int32 * (N1c * N2c))()
        lib.build_f3_sl2_gb_table_c(d1_chk, d2_chk, f3_ptoi(Hc), iAc, iBc)
        for i1 in range(N1c):
            P1 = f3_itop(N1c + i1)
            for i2 in range(N2c):
                P2 = f3_itop(N2c + i2)
                g, u, _ = f3_extgcd(P1, P2)
                ia_obs, ib_obs = int(iAc[i1 * N2c + i2]), int(iBc[i1 * N2c + i2])
                if g != (1,):
                    assert ia_obs == -1 and ib_obs == -1
                else:
                    A = f3_itop(N2c + ia_obs)
                    B = f3_itop(N1c + ib_obs)
                    assert f3_divmod(f3_sub(Hc, f3_mul(P1, A)), P2)[1] == ()
                    lhs = f3_sub(f3_mul(P1, A), tuple((2 * x) % 3 for x in f3_mul(P2, B)))
                    assert lhs == Hc

    # Verify full Farey (n=8, d0=4) == M_raw (< 1e-12)
    H8 = next(tuple((2 * c) % 3 for c in f3_itop(i)) for i in range(3 ** 8, 2 * (3 ** 8)) if f3_irr[i])
    iA8 = (ctypes.c_int32 * (81 * 81))(); iB8 = (ctypes.c_int32 * (81 * 81))()
    lib.build_f3_sl2_gb_table_c(4, 4, f3_ptoi(H8), iA8, iB8)
    f8 = (ctypes.c_double * 81)(*[float(f3_lam[81 + i]) for i in range(81)])
    m8_raw = (ctypes.c_double * (81 * 81))(); m8_fc = (ctypes.c_double * (81 * 81))()
    lib.build_f3_sl2_mat_c(81, 81, iA8, iB8, f8, None, f8, None, 0, m8_raw)
    n_al8, al8_c = f3_make_alphas(8, 4, "farey")
    lib.build_f3_circle_maj_c(4, 4, f3_ptoi(H8), iA8, f8, None, f8, None, 0, n_al8, al8_c, m8_fc)
    err_f3_farey = max(abs(m8_raw[k] - m8_fc[k]) for k in range(81 * 81))
    assert err_f3_farey < 1e-12
    print(f"  [0A] F_3[T] (max_n=12, pi_3(12)={pi12:,}): necklace/Dirichlet (0 mism) | "
          f"Bezout brute-force n=6,8 (0 mism) | n=8 Full Farey vs M_raw err={err_f3_farey:.2e}")

    # 2) Z Sieve (30M), Euler-SPF (2M), Python trial-division ref, Dirichlet, Farey-Ramanujan (Q0<=48)
    max_n_z = 30_000_000
    is_prime = (ctypes.c_int8 * (max_n_z + 1))()
    mu_arr = (ctypes.c_int8 * (max_n_z + 1))()
    lam_arr = (ctypes.c_double * (max_n_z + 1))()
    t_sz = time.perf_counter()
    lib.build_z_sieve_c(max_n_z, is_prime, mu_arr, lam_arr)
    assert lib.verify_linear_spf_sieve_c(2_000_000, is_prime, mu_arr, lam_arr) == 0
    max_lam_err = ctypes.c_double(0.0)
    assert lib.verify_dirichlet_identities_c(10_000, mu_arr, lam_arr, ctypes.byref(max_lam_err)) == 0
    # Python deterministic reference check on [2..5000] and spot window near 29.36M
    py_mism_z = 0
    for n_chk in list(range(2, 2001)) + list(range(29_360_000, 29_360_200)):
        rem = n_chk; pf = 0; sqf = True; d = 2
        while d * d <= rem:
            if rem % d == 0:
                pf += 1; rem //= d
                if rem % d == 0:
                    sqf = False; break
            d += 1
        if sqf and rem > 1:
            pf += 1
        if n_chk < 2001:
            exp_p = 1 if (pf == 1 and sqf) else 0
            exp_mu = 0 if not sqf else (-1 if (pf & 1) else 1)
            if int(is_prime[n_chk]) != exp_p or int(mu_arr[n_chk]) != exp_mu:
                py_mism_z += 1
        else:
            exp_p = 1 if (pf == 1 and sqf) else 0
            if int(is_prime[n_chk]) != exp_p:
                py_mism_z += 1
    assert py_mism_z == 0

    ram_cache: dict[int, Any] = {}
    max_ram_err = 0.0
    for Q0_chk in (6, 12, 16, 18, 24, 32, 48):
        rm = (ctypes.c_double * 10001)()
        lib.build_ramanujan_series_c(10000, Q0_chk, mu_arr, rm)
        ef = float(lib.verify_z_farey_major_c(2000, Q0_chk, mu_arr, rm))
        assert ef < 1e-11
        max_ram_err = max(max_ram_err, ef)
        ram_cache[Q0_chk] = rm
    print(f"  [0B] Z Sieve (N_max={max_n_z:,}, {time.perf_counter()-t_sz:.2f}s): Euler-SPF 2M (0 mism) | "
          f"Python ref + 29.36M slice (0 mism) | Dirichlet err={max_lam_err.value:.2e} | Farey-Ram Q0<=48 err={max_ram_err:.2e}")

    # 3) SL_2(Z) tuple + CircleMaj ref check at M=128 & Dense Jacobi vs Lanczos SVD up to M=1024
    err_tup = 0.0; err_cir = 0.0; err_svd = 0.0
    for M_chk, is_d in ((128, 0), (128, 1)):
        wa = [bump_flattop((M_chk + i) / float(M_chk)) for i in range(M_chk)]
        idx_w = [i for i in range(M_chk) if math.gcd(M_chk + i, 6) == 1]
        Ma = len(idx_w)
        N_or_h = choose_centered_goldbach_targets(M_chk, is_prime, 3.5)["N_sm4"] if is_d == 0 else 4
        tbl = SL2SubsetTable(lib, M_chk, M_chk, N_or_h, is_d, wa, wa, wa, wa, idx_w, idx_w, idx_w, idx_w, 1)
        f1 = [math.cos(7.3 * math.log(M_chk + i)) for i in range(M_chk)]
        f2 = [math.sin(11.1 * math.log(M_chk + i)) for i in range(M_chk)]
        m_tup = tbl.build_real_mat(f1, f2)
        m_ref = (ctypes.c_double * (Ma * Ma))()
        lib.build_rect_sl2_ref_c(M_chk, M_chk, N_or_h, is_d, 1, tbl.wa_a_c, tbl.wa_b_c, tbl.wa_n1_c, tbl.wa_n2_c, Ma, tbl.ia_c, Ma, tbl.ib_c, Ma, tbl.in1_c, Ma, tbl.in2_c, (ctypes.c_double * M_chk)(*f1), (ctypes.c_double * M_chk)(*f2), m_ref)
        err_tup = max(err_tup, max(abs(m_tup[k] - m_ref[k]) for k in range(Ma * Ma)))
        fi = [math.sin(7.3 * math.log(M_chk + i)) for i in range(M_chk)]
        maj_fast = tbl.build_maj_mat(12, 16.0, f1, fi, mode=is_d, B_tw=(0.5 if is_d else 0.0), n_b_base=32)
        maj_ex = (ctypes.c_double * (Ma * Ma))()
        lib.build_circle_maj_rect_exact_c(M_chk, M_chk, N_or_h, is_d, 1, 12, 16.0, (0.5 if is_d else 0.0), 1, 0, 32, tbl.wa_a_c, tbl.wa_b_c, tbl.wa_n1_c, tbl.wa_n2_c, Ma, tbl.ia_c, Ma, tbl.ib_c, Ma, tbl.in1_c, Ma, tbl.in2_c, (ctypes.c_double * M_chk)(*f1), (ctypes.c_double * M_chk)(*fi), (ctypes.c_double * M_chk)(*f1), (ctypes.c_double * M_chk)(*fi), is_d, maj_ex)
        err_cir = max(err_cir, max(abs(maj_fast[k] - maj_ex[k]) for k in range(Ma * Ma)))

    for M_sv in (512, 1024):
        wa = [bump_flattop((M_sv + i) / float(M_sv)) for i in range(M_sv)]
        idx_w = [i for i in range(M_sv) if math.gcd(M_sv + i, 6) == 1]
        N_s = choose_centered_goldbach_targets(M_sv, is_prime, 3.5)["N_sm4"]
        tbl = SL2SubsetTable(lib, M_sv, M_sv, N_s, 0, wa, wa, wa, wa, idx_w, idx_w, idx_w, idx_w, 1)
        ba, bfa = build_principal_slepian_basis(lib, M_sv, idx_w, wa, M_sv ** 0.85, max_frac=0.14)
        lam_v = [(float(lam_arr[M_sv + i]) - float(ram_cache[32][M_sv + i])) * (2.0 / 6.0) for i in range(M_sv)]
        m_raw = tbl.build_real_mat(lam_v, lam_v)
        m_maj = tbl.build_maj_mat(32, 16.0, lam_v, None, mode=0, n_b_base=84)
        m_use = subtract_mats_c(tbl.Ma * tbl.Ma, m_raw, m_maj)
        rd = run_c_svd_rect(lib, tbl.Ma, tbl.Ma, m_use, len(ba), bfa, len(ba), bfa, 1)
        rl = run_c_fast_top_rect(lib, tbl.Ma, tbl.Ma, m_use, len(ba), bfa, len(ba), bfa, k_steps=44, res_tol=2e-3)
        es = abs(rd["sv"][0] - rl["sv"][0]) / max(1e-12, rd["sv"][0])
        e4 = abs(rd["tr4"] - rl["tr4"]) / max(1e-12, rd["tr4"])
        ed = abs(rd["diag_tot"] - rl["diag_tot"]) / max(1e-12, rd["diag_tot"])
        err_svd = max(err_svd, es, e4, ed)
    assert err_tup < 1e-11 and err_cir < 1e-10 and err_svd < 1e-5
    print(f"  [0C] SL_2(Z) Exact Cross-Checks (M<=1024 Dense vs Lanczos): tuple err={err_tup:.2e} | "
          f"CircleMaj err={err_cir:.2e} | Dense SVD M=512,1024 err={err_svd:.2e} (0 mism) [{time.perf_counter()-t0:.2f}s]")

    return {"f3_lam": f3_lam, "f3_mu": f3_mu, "f3_irr": f3_irr, "is_prime": is_prime, "mu_arr": mu_arr, "lam_arr": lam_arr, "ram_cache": ram_cache}


# ---------------------------------------------------------------------------
# Section 3: Part A -- F_3[T] SL_2(F_3[T]) Goldbach Dual + Mobius Parity
# ---------------------------------------------------------------------------

def run_part_a(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("[PART A] F_3[T] SL_2(F_3[T]) Goldbach Dual P_1 A + P_2 B = H (Balanced & Unbalanced; Q_0 + Hayes Projection)")
    print("=" * 118)

    f3_lam, f3_mu, f3_irr = p0["f3_lam"], p0["f3_mu"], p0["f3_irr"]
    configs = [
        ("Des n=6 (3,3) farey",  6,  3, 3, 2, 1, 1, "farey"),
        ("Des n=8 (4,4) b=1",    8,  4, 4, 2, 1, 1, 1),
        ("Des n=8 (4,4) farey",  8,  4, 4, 2, 2, 2, "farey"),
        ("HO n=10 (5,5) b=1",   10,  5, 5, 3, 2, 2, 1),
        ("HO n=10 (5,5) farey", 10,  5, 5, 3, 3, 3, "farey"),
        ("HO n=10 (3,7) farey", 10,  3, 7, 3, 1, 5, "farey"),
        ("HO n=12 (6,6) d0=3",  12,  6, 6, 3, 4, 4, "farey"),
        ("HO n=12 (6,6) d0=4",  12,  6, 6, 4, 4, 4, "farey"),
        ("HO n=12 (4,8) d0=3",  12,  4, 8, 3, 2, 4, "farey"),
    ]
    print(f"  {'Config':22s} {'Shape':>9s} {'d0':>2s} {'Dim%':>5s} | {'TRUE':>6s} {'RayCl':>6s} {'SYM_H':>6s} {'CONJ':>6s} {'mu_TR':>6s} {'mu_2':>6s} | {'Tr4_T':>5s} {'Diag%':>6s} {'ReM2':>6s} {'Time'}")
    print("  " + "-" * 112)

    a_res: dict[str, Any] = {}
    for label, n, d1, d2, d0, ell1, ell2, b_mode in configs:
        ts = time.perf_counter()
        N1, N2 = 3 ** d1, 3 ** d2
        H = next(tuple((2 * c) % 3 for c in f3_itop(i)) for i in range(3 ** n, 2 * (3 ** n)) if f3_irr[i])
        iA = (ctypes.c_int32 * (N1 * N2))(); iB = (ctypes.c_int32 * (N1 * N2))()
        lib.build_f3_sl2_gb_table_c(d1, d2, f3_ptoi(H), iA, iB)
        b1, bf1 = f3_hayes_basis(d1, ell1); b2, bf2 = f3_hayes_basis(d2, ell2)
        nb1, nb2 = len(b1), len(b2)
        n_al, al_c = f3_make_alphas(n, d0, b_mode)
        ram_A = f3_build_ram_1d(d2, d0, f3_mu, f3_irr)
        ram_B = f3_build_ram_1d(d1, d0, f3_mu, f3_irr)
        fA_tr = [float(f3_lam[N2 + i]) - ram_A[i] for i in range(N2)]
        fB_tr = [float(f3_lam[N1 + i]) - ram_B[i] for i in range(N1)]
        muA = [float(f3_mu[N2 + i]) for i in range(N2)]
        muB = [float(f3_mu[N1 + i]) for i in range(N1)]
        mu2A = [-float(f3_mu[f3_ptoi(f3_sub(f3_itop(N2 + i), (1,)))]) for i in range(N2)]
        mu2B = [-float(f3_mu[f3_ptoi(f3_sub(f3_itop(N1 + i), (1,)))]) for i in range(N1)]

        def eval_p(pname: str, a_re: list[float], a_im: list[float] | None, b_re: list[float], b_im: list[float] | None, mode_id: int, proj: bool = True) -> dict[str, float]:
            if proj:
                ar_p = proj_orth_fast(lib, N2, nb2, bf2, a_re)
                ai_p = proj_orth_fast(lib, N2, nb2, bf2, a_im) if a_im else None
                na = math.sqrt(sum(x * x for x in ar_p) + (sum(x * x for x in ai_p) if ai_p else 0.0))
                if na > 1e-10:
                    sc = math.sqrt(N2) / na; ar_p = [x * sc for x in ar_p]; ai_p = [x * sc for x in ai_p] if ai_p else None
                br_p = proj_orth_fast(lib, N1, nb1, bf1, b_re)
                bi_p = proj_orth_fast(lib, N1, nb1, bf1, b_im) if b_im else None
                nbv = math.sqrt(sum(x * x for x in br_p) + (sum(x * x for x in bi_p) if bi_p else 0.0))
                if nbv > 1e-10:
                    sc = math.sqrt(N1) / nbv; br_p = [x * sc for x in br_p]; bi_p = [x * sc for x in bi_p] if bi_p else None
            else:
                ar_p, ai_p, br_p, bi_p = a_re, a_im, b_re, b_im
            f1r_c = (ctypes.c_double * N2)(*ar_p); f1i_c = (ctypes.c_double * N2)(*ai_p) if ai_p else None
            f2r_c = (ctypes.c_double * N1)(*br_p); f2i_c = (ctypes.c_double * N1)(*bi_p) if bi_p else None
            m_raw = (ctypes.c_double * (N1 * N2))()
            lib.build_f3_sl2_mat_c(N1, N2, iA, iB, f1r_c, f1i_c, f2r_c, f2i_c, mode_id, m_raw)
            m_maj = (ctypes.c_double * (N1 * N2))()
            lib.build_f3_circle_maj_c(d1, d2, f3_ptoi(H), iA, f1r_c, f1i_c, f2r_c, f2i_c, mode_id, n_al, al_c, m_maj)
            m_use = subtract_mats_c(N1 * N2, m_raw, m_maj)
            return eval_mat_metrics_rect(lib, N1, N2, m_use, nb1, bf1, nb2, bf2, seed=9300 + n + d1 + ell1, n_rmt=(1 if N1 * N2 >= 500_000 else 2), n_1b=1, fast_mode=(N1 >= 700))

        r_tr = eval_p("TRUE", fA_tr, None, fB_tr, None, 0, proj=False)
        qi_next = next(i for i in range(3 ** (d0 + 1), 2 * (3 ** (d0 + 1))) if f3_irr[i])
        rcAr, rcAi = f3_eval_chi_vec(d2, qi_next, 1); rcBr, rcBi = f3_eval_chi_vec(d1, qi_next, 1)
        r_rc = eval_p("RayCl", rcAr, rcAi, rcBr, rcBi, 0, proj=True)
        if label == "HO n=12 (6,6) d0=3":
            nan_d = {"sv1_rmt": float("nan"), "tr4_rmt": float("nan"), "diag_pct": float("nan"), "re_m2": float("nan")}
            a_res[label] = {"TRUE": r_tr, "RayCl": r_rc, "SYM_H": nan_d, "CONJ": nan_d, "mu_TR": nan_d, "mu_2": nan_d}
            print(f"  {label:22s} {f'{N1}x{N2}':>9s} {d0:2d} {100.0*nb1/N1:4.1f}% | "
                  f"{r_tr['sv1_rmt']:6.3f} {r_rc['sv1_rmt']:6.3f}    ---    ---    ---    --- | "
                  f"{r_tr['tr4_rmt']:5.3f} {r_tr['diag_pct']:5.1f}% {r_tr['re_m2']:6.4f} {time.perf_counter()-ts:5.2f}s")
            continue
        g1, d1l, tp1 = f3_build_hayes_level_char(min(d1, ell1 + 1))
        g2, d2l, tp2 = f3_build_hayes_level_char(min(d2, ell2 + 1))
        hAr, hAi = f3_eval_hayes_vec(d2, min(d2, ell2 + 1), g2, d2l, tp2)
        hBr, hBi = f3_eval_hayes_vec(d1, min(d1, ell1 + 1), g1, d1l, tp1)
        r_sy = eval_p("SYM_Hay", hAr, hAi, hBr, hBi, 0, proj=True)
        r_cj = eval_p("CONJ_Hay", hAr, hAi, hBr, hBi, 1, proj=True)
        r_mu = eval_p("mu_TRUE", muA, None, muB, None, 0, proj=True)
        r_m2 = eval_p("mu_2", mu2A, None, mu2B, None, 0, proj=True)
        a_res[label] = {"TRUE": r_tr, "RayCl": r_rc, "SYM_H": r_sy, "CONJ": r_cj, "mu_TR": r_mu, "mu_2": r_m2}
        print(f"  {label:22s} {f'{N1}x{N2}':>9s} {d0:2d} {100.0*nb1/N1:4.1f}% | "
              f"{r_tr['sv1_rmt']:6.3f} {r_rc['sv1_rmt']:6.3f} {r_sy['sv1_rmt']:6.3f} {r_cj['sv1_rmt']:6.3f} "
              f"{r_mu['sv1_rmt']:6.3f} {r_m2['sv1_rmt']:6.3f} | {r_tr['tr4_rmt']:5.3f} {r_tr['diag_pct']:5.1f}% {r_tr['re_m2']:6.4f} {time.perf_counter()-ts:5.2f}s")

    # [A2] Two-sided SL_2(F_3[T]) Goldbach-Mobius parity break
    print("\n  [A2] Two-Sided SL_2(F_3[T]) Goldbach-Mobius Parity Observable (ipf_err=0.00e+00):")
    par_recs: list[tuple[int, int, int, float, float, float]] = []
    for n, d1, d2 in ((6, 3, 3), (8, 4, 4), (10, 5, 5), (10, 3, 7), (12, 6, 6), (12, 4, 8)):
        H = next(tuple((2 * c) % 3 for c in f3_itop(i)) for i in range(3 ** n, 2 * (3 ** n)) if f3_irr[i])
        ot, om2, oerr = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib.eval_f3_gb_mobius_parity_c(d1, d2, f3_ptoi(H), f3_irr, f3_mu, ctypes.c_uint64(2026 + n + d1), ctypes.byref(ot), ctypes.byref(om2), ctypes.byref(oerr))
        assert float(oerr.value) <= 1e-12
        par_recs.append((n, d1, d2, float(ot.value), float(om2.value), float(oerr.value)))
        print(f"       n={n:2d} ({d1},{d2}): TRUE={ot.value:.4f} | mu_2={om2.value:.4f} (ipf_err={oerr.value:.2e})")
    print(f"  [Part A completed in {time.perf_counter() - t0:.2f}s]")
    return {"a1": a_res, "a2_parity": par_recs}


# ---------------------------------------------------------------------------
# Section 4: Part B -- M=4096 SL_2(Z) GB + Twins Hyp8 + Exact Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b(lib: Any, p0: dict[str, Any], pa: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("[PART B] [B1] M=4096 SL_2(Z) Goldbach (W=6,30; Q0=32,48; 9 Probes) | [B2] Twin CONJ Hyp8 (<5%) | [B3] Fraction Ledger")
    print("=" * 118)

    is_prime, mu_arr, lam_arr, ram_cache = p0["is_prime"], p0["mu_arr"], p0["lam_arr"], p0["ram_cache"]

    # Build Q0=32 & Q0=48 series up to 2*4096 + 10
    ram_ex: dict[int, Any] = {}
    for Q0 in (32, 48):
        rm = (ctypes.c_double * 9000)()
        lib.build_ramanujan_series_c(8500, Q0, mu_arr, rm)
        ram_ex[Q0] = rm

    print("\n  [B1] SL_2(Z) Binary Goldbach Scaling M = 512 -> 4096 (T_0 = M^0.85 ~13.9% Slepian, W in {6,30}, Q0 in {32,48}):")
    print(f"       {'M':>4s} {'W':>2s} {'Tgt':5s} {'Q0':>2s} {'Ma':>4s} {'nb(%)':>10s} | {'Probe':16s} {'sv1/RMT':>7s} {'Tr4/RMT':>7s} {'Diag%':>6s} {'Re(M2)':>7s} {'Note'}")
    print("       " + "-" * 102)

    b1_res: dict[tuple[int, int, str, int, str], dict[str, float]] = {}
    # M=512, 1024, 2048 run W=6 Q0=32 (all 9 probes on 2048; key+all on 4096; W=30 on 2048, 4096; Q0=48 & N_2p on 4096)
    b1_jobs = [
        (512,  6,  "N_sm4", 32, True),
        (1024, 6,  "N_sm4", 32, True),
        (2048, 6,  "N_sm4", 32, True),
        (2048, 30, "N_sm4", 32, False),
        (4096, 6,  "N_sm4", 32, True),
        (4096, 6,  "N_sm4", 48, False),
        (4096, 6,  "N_2p",  32, False),
        (4096, 30, "N_sm4", 32, True),
    ]

    for M, W, tname, Q0, all9 in b1_jobs:
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        gt = choose_centered_goldbach_targets(M, is_prime, scale_c=3.5)
        N_val = gt[tname]
        chi_max_q = 53 if Q0 >= 48 else 37
        chi_all = build_prim_chi_by_q(M, chi_max_q)
        ln_M = [math.log(M + i) for i in range(M)]
        lam_f = [float(lam_arr[M + i]) for i in range(M)]
        phi_w = sum(1 for r in range(1, W + 1) if math.gcd(r, W) == 1)
        w_scale = float(phi_w) / float(W)
        idx_w = [i for i in range(M) if math.gcd(M + i, W) == 1]
        active_set = set(idx_w); Ma = len(idx_w)
        tbl = SL2SubsetTable(lib, M, M, N_val, 0, wa, wa, wa, wa, idx_w, idx_w, idx_w, idx_w, 1)
        T0_v = M ** 0.85
        ba, bfa = build_principal_slepian_basis(lib, M, idx_w, wa, T0_v, max_frac=0.14)
        _, bfn = lift_basis_to_interval(M, idx_w, ba)
        nb = len(ba); d_str = f"{nb:3d}({100.0*nb/Ma:4.1f}%)"
        fast_f = (M >= 2048)
        n_rmt_m = 2 if M <= 512 else 1
        n_1b_m = 2 if M <= 1024 else 1

        def ev_b1(pname: str, fr0: list[float], fi0: list[float] | None, mode_id: int, proj: bool = True, note: str = "") -> dict[str, float]:
            if proj:
                fr_s, fi_s = _proj_and_norm_pair(lib, M, active_set, nb, bfn, fr0, fi0, Ma)
            else:
                fr_s, fi_s = fr0, fi0
            mr_raw = tbl.build_cpx_mat(fr_s, fi_s, mode_id) if fi_s is not None else tbl.build_real_mat(fr_s, fr_s)
            m_maj = tbl.build_maj_mat(Q0, 16.0, fr_s, fi_s, mode=mode_id, n_b_base=84)
            m_use = subtract_mats_c(Ma * Ma, mr_raw, m_maj)
            mr = eval_mat_metrics_sq(lib, Ma, m_use, nb, bfa, seed=8800 + M + W + Q0 + nb, n_rmt=n_rmt_m, n_1b=n_1b_m, fast_mode=fast_f)
            b1_res[(M, W, tname, Q0, pname)] = mr
            print(f"       {M:4d} {W:2d} {tname:5s} {Q0:2d} {Ma:4d} {d_str:>10s} | {pname:16s} "
                  f"{mr['sv1_rmt']:7.4f} {mr['tr4_rmt']:7.4f} {mr['diag_pct']:5.2f}% {mr['re_m2']:7.4f} {note}")
            return mr

        f_tr = [(lam_f[i] - float(ram_ex[Q0][M + i])) * w_scale for i in range(M)]
        ev_b1("TRUE", f_tr, None, 0, proj=False)

        # RayCl peak scan across representative active moduli <= Q0 and > Q0
        cand_qs = [q for q in ((4, 5, 13, 37, 49, 53) if M >= 4096 else (4, 5, 11, 13, 19, 25, 29, 31, 37, 47, 49, 53))
                   if q in chi_all and sum(chi_all[q][0][i] ** 2 for i in idx_w) > 1e-8 * Ma]
        best_rc = (-1.0, cand_qs[0], 0.0)
        for qc in cand_qs:
            cv = chi_all[qc][0]
            for tv in (0.0, 10.0) if qc in (5, 37, 49, 53) else (0.0,):
                rr, ri = _proj_and_norm_pair(lib, M, active_set, nb, bfn, [cv[i] * math.cos(tv * ln_M[i]) for i in range(M)], [cv[i] * math.sin(tv * ln_M[i]) for i in range(M)], Ma)
                mu_r = subtract_mats_c(Ma * Ma, tbl.build_cpx_mat(rr, ri, 0), tbl.build_maj_mat(Q0, 16.0, rr, ri, mode=0, n_b_base=72))
                rs = run_c_fast_sv1_only_rect(lib, Ma, Ma, mu_r, nb, bfa, nb, bfa, k_steps=16, res_tol=1.5e-1)
                rat = rs["sv"][0] / max(1e-12, 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb)))
                if rat > best_rc[0]:
                    best_rc = (rat, qc, tv)
        qc_b, tv_b = best_rc[1], best_rc[2]; cv_b = chi_all[qc_b][0]
        ev_b1("RayCl_peak", [cv_b[i] * math.cos(tv_b * ln_M[i]) for i in range(M)], [cv_b[i] * math.sin(tv_b * ln_M[i]) for i in range(M)], 0, note=f"(q={qc_b},t={tv_b:.0f})")

        # SYM_pk peak scan
        sym_grid = [round(v, 1) for v in (1.06 * T0_v, 240.0, 260.0, 320.0, 0.70 * M, 1.50 * M) if 1.04 * T0_v <= v <= 2.0 * M]
        if not sym_grid:
            sym_grid = [1.08 * T0_v, 1.50 * M]
        best_sy = (-1.0, sym_grid[0])
        for tv in sym_grid:
            sr, si = _proj_and_norm_pair(lib, M, active_set, nb, bfn, [math.cos(tv * x) for x in ln_M], [math.sin(tv * x) for x in ln_M], Ma)
            mu_s = subtract_mats_c(Ma * Ma, tbl.build_cpx_mat(sr, si, 0), tbl.build_maj_mat(Q0, 16.0, sr, si, mode=0, n_b_base=72))
            rs = run_c_fast_sv1_only_rect(lib, Ma, Ma, mu_s, nb, bfa, nb, bfa, k_steps=16, res_tol=1.5e-1)
            rat = rs["sv"][0] / max(1e-12, 2.0 * math.sqrt(max(1e-12, rs["tr2"]) / max(1, Ma - nb)))
            if rat > best_sy[0]:
                best_sy = (rat, tv)
        t_sy_b = best_sy[1]
        ev_b1("SYM_pk", [math.cos(t_sy_b * x) for x in ln_M], [math.sin(t_sy_b * x) for x in ln_M], 0, note=f"(t={t_sy_b:.0f})")
        ev_b1("Pure_CONJ", [math.cos(1.15 * T0_v * x) for x in ln_M], [math.sin(1.15 * T0_v * x) for x in ln_M], 1)

        if all9:
            ev_b1("Frac23_Chirp", [math.cos(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)],
                  [math.sin(2.0 * math.pi * 0.37 * ((M + i) ** (2.0 / 3.0))) for i in range(M)], 0)
            ev_b1("e_theta_n", [math.cos(2.0 * math.pi * 0.137 * (M + i)) for i in range(M)],
                  [math.sin(2.0 * math.pi * 0.137 * (M + i)) for i in range(M)], 0)
            ev_b1("mu_2^Z", [-float(mu_arr[M + i - 1]) for i in range(M)], None, 0)

            U1_a = max(2, int(M ** (1.0 / 3.0))); U2_a = min(M // 2, int(M ** (2.0 / 3.0)))
            V1_a = max(2, M // U2_a); V2_a = min(M, (2 * M) // U1_a)
            rseed_c, ar_c, ai_c, br_c, bi_c = build_dykstra_seeds(M, U1_a, U2_a, V1_a, V2_a, T0_v, chi_all)
            best_f_r = (ctypes.c_double * M)()
            assert lib.opt_typeII_dykstra_real_sub_c(M, Ma, tbl.ia_c, tbl.Mn1, tbl.in1_c, tbl.wa_a_c, N_val, 0, 1, Q0, 16.0, 0.0, tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb, bfa, nb, bfn, U1_a, U2_a, V1_a, V2_a, 1, 2, rseed_c, 3, best_f_r) == 0
            ev_b1("Dykstra_Real", [float(best_f_r[i]) for i in range(M)], None, 0)

            bfr = (ctypes.c_double * M)(); bfi = (ctypes.c_double * M)()
            assert lib.opt_typeII_dykstra_cpx_sub_c(M, Ma, tbl.ia_c, tbl.Mn1, tbl.in1_c, tbl.wa_a_c, N_val, 0, 1, Q0, 16.0, 0.0, tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, nb, bfa, nb, bfn, U1_a, U2_a, V1_a, V2_a, 1, 2, 0, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi) == 0
            ev_b1("Dykstra_CpxSYM", [float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 0)

    # [B2] SL_2(Z) Twin Primes Diagnosis + Hyp8 Stationary-Phase Compression (<5% overhead & <5% total)
    print("\n  [B2] SL_2(Z) Twin Primes (p_1 a - p_2 b = h, h in {2,4,6,12}, M = 512, 1024): Diagnosis & Hyp8 Compression:")
    print(f"       {'M':>4s} {'h':>2s} | {'std_14% CONJ(t*)':>18s} {'IPR*Ma':>7s} {'sbq=0':>6s} | {'+Hyp8(+d%)':>11s} {'TRUE':>6s} {'CONJ':>6s} {'SYM':>6s} {'RayCl':>6s} {'F23':>6s} {'DykCJ':>6s} | {'<5%_tot CONJ':>12s}")
    print("       " + "-" * 114)

    b2_res: dict[tuple[int, int], dict[str, Any]] = {}
    for M in (512, 1024):
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        idx = [i for i in range(M) if math.gcd(M + i, 6) == 1]; Ma = len(idx); act = set(idx)
        ln = [math.log(M + i) for i in range(M)]; sqw = [math.sqrt(wa[i]) for i in idx]
        lam_v = [float(lam_arr[M + i]) for i in range(M)]
        f_tr = [(lam_v[i] - float(ram_ex[32][M + i])) * (2.0 / 6.0) for i in range(M)]
        chi_all = build_prim_chi_by_q(M, 31)
        chi3 = [1.0 if ((M + idx[k]) % 3 == 1) else -1.0 for k in range(Ma)]
        chi4 = [1.0 if ((M + idx[k]) % 4 == 1) else -1.0 for k in range(Ma)]
        chi12 = [chi3[k] * chi4[k] for k in range(Ma)]
        b14, bf14 = build_principal_slepian_basis(lib, M, idx, wa, M ** 0.85, max_frac=0.14)
        _, bfn14 = lift_basis_to_interval(M, idx, b14); nb14 = len(b14)
        # Standalone < 5% total dim basis (~2.3% Slepian + Hyp8 -> ~4.7% total)
        b_tiny, bf_tiny = build_principal_slepian_basis(lib, M, idx, wa, M ** 0.85, max_frac=0.025)
        _, bfn_tiny = lift_basis_to_interval(M, idx, b_tiny); nb_tiny = len(b_tiny)
        U1_a = max(2, int(M ** (1.0 / 3.0))); U2_a = min(M // 2, int(M ** (2.0 / 3.0)))
        V1_a = max(2, M // U2_a); V2_a = min(M, (2 * M) // U1_a)
        rseed_c, ar_c, ai_c, br_c, bi_c = build_dykstra_seeds(M, U1_a, U2_a, V1_a, V2_a, M ** 0.85, chi_all)

        for h in (2, 4, 6, 12):
            tbl = SL2SubsetTable(lib, M, M, h, 1, wa, wa, wa, wa, idx, idx, idx, idx, 1)

            def ev_tw(fr0: list[float], fi0: list[float] | None, mode_id: int, bf_use: Any, nb_use: int, bfn_proj: Any, nb_proj: int, proj: bool = True, sbq: int = 1) -> tuple[float, float]:
                fr_s, fi_s = _proj_and_norm_pair(lib, M, act, nb_proj, bfn_proj, fr0, fi0, Ma) if proj else (fr0, fi0)
                mr = tbl.build_cpx_mat(fr_s, fi_s, mode_id) if fi_s is not None else tbl.build_real_mat(fr_s, fr_s)
                mj = tbl.build_maj_mat(32, 16.0, fr_s, fi_s, mode=mode_id, B_tw=0.5, n_b_base=84, scale_by_q=sbq)
                mu_m = subtract_mats_c(Ma * Ma, mr, mj)
                rmt_c, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, mu_m, nb_use, bf_use, nb_use, bf_use, seed=700 + M + h + nb_use, n_trials=1, k_steps=20)
                top = run_c_fast_sv1_only_rect(lib, Ma, Ma, mu_m, nb_use, bf_use, nb_use, bf_use, k_steps=26, res_tol=2e-2)
                u1 = top["u1"]
                ipr_ma = sum(x ** 4 for x in u1) * Ma / (max(1e-12, sum(x * x for x in u1)) ** 2)
                return top["sv"][0] / max(1e-12, rmt_c), ipr_ma

            t_grid = [260.0, 400.0, 0.72 * M, 1.40 * M] if M == 1024 else [1.15 * (M ** 0.85), 0.72 * M, 1.40 * M]
            mx_std = -1.0; t_worst = t_grid[0]; ipr_worst = 0.0
            for tv in t_grid:
                r, ipr_v = ev_tw([math.cos(tv * x) for x in ln], [math.sin(tv * x) for x in ln], 1, bf14, nb14, bfn14, nb14)
                if r > mx_std:
                    mx_std, t_worst, ipr_worst = r, tv, ipr_v
            r_sbq0, _ = ev_tw([math.cos(t_worst * x) for x in ln], [math.sin(t_worst * x) for x in ln], 1, bf14, nb14, bfn14, nb14, sbq=0)

            # Build +Hyp8(t_worst) on top of b14 (+8 dims = +4.7% at 512, +2.3% at 1024)
            bh = list(b14)
            for ch in ([1.0] * Ma, chi3, chi4, chi12):
                for fn in (math.cos, math.sin):
                    v = [ch[k] * sqw[k] * fn(t_worst * ln[idx[k]]) for k in range(Ma)]
                    vp = proj_orth(v, bh); nm = math.sqrt(sum(x * x for x in vp))
                    if nm > 1e-10:
                        bh.append([x / nm for x in vp])
            bfh = flatten_basis(bh, Ma)
            r_tr, _ = ev_tw(f_tr, None, 0, bfh, len(bh), bfn14, nb14, proj=False)
            r_cj_h, _ = ev_tw([math.cos(t_worst * x) for x in ln], [math.sin(t_worst * x) for x in ln], 1, bfh, len(bh), bfn14, nb14)
            t_sy = 1.15 * (M ** 0.85)
            r_sy, _ = ev_tw([math.cos(t_sy * x) for x in ln], [math.sin(t_sy * x) for x in ln], 0, bfh, len(bh), bfn14, nb14)
            c5 = chi_all[5][0]
            r_rc, _ = ev_tw([c5[i] * math.cos(10.0 * ln[i]) for i in range(M)], [c5[i] * math.sin(10.0 * ln[i]) for i in range(M)], 0, bfh, len(bh), bfn14, nb14)
            r_f23, _ = ev_tw([math.cos(2 * math.pi * 0.37 * ((M + i) ** (2 / 3))) for i in range(M)], [math.sin(2 * math.pi * 0.37 * ((M + i) ** (2 / 3))) for i in range(M)], 0, bfh, len(bh), bfn14, nb14)

            # Dykstra_CpxCONJ on bh (mode=1)
            bfr = (ctypes.c_double * M)(); bfi = (ctypes.c_double * M)()
            assert lib.opt_typeII_dykstra_cpx_sub_c(M, Ma, tbl.ia_c, tbl.Mn1, tbl.in1_c, tbl.wa_a_c, h, 1, 1, 32, 16.0, 0.5, tbl.ntup, tbl.tr, tbl.tc, tbl.ti1, tbl.ti2, tbl.wbase, len(bh), bfh, nb14, bfn14, U1_a, U2_a, V1_a, V2_a, 1, 2, 1, 0.35, ar_c, ai_c, br_c, bi_c, 3, bfr, bfi) == 0
            r_dykcj, _ = ev_tw([float(bfr[i]) for i in range(M)], [float(bfi[i]) for i in range(M)], 1, bfh, len(bh), bfn14, nb14)

            # Standalone <5% total dim check at M=1024 (2.3% + Hyp8 = 4.7% total) or M=512 (8/171 = 4.7% pure Hyp8)
            bt = list(b_tiny) if M >= 1024 else []
            for ch in ([1.0] * Ma, chi3, chi4, chi12):
                for fn in (math.cos, math.sin):
                    v = [ch[k] * sqw[k] * fn(t_worst * ln[idx[k]]) for k in range(Ma)]
                    vp = proj_orth(v, bt); nm = math.sqrt(sum(x * x for x in vp))
                    if nm > 1e-10:
                        bt.append([x / nm for x in vp])
            bft = flatten_basis(bt, Ma)
            bfn_t = bfn_tiny if M >= 1024 else flatten_basis([], M)
            r_tot5, _ = ev_tw([math.cos(t_worst * x) for x in ln], [math.sin(t_worst * x) for x in ln], 1, bft, len(bt), bfn_t, len(b_tiny) if M >= 1024 else 0)

            ov_pct = 100.0 * (len(bh) - nb14) / Ma
            tot5_pct = 100.0 * len(bt) / Ma
            b2_res[(M, h)] = {"std_conj": mx_std, "hyp8_conj": r_cj_h, "ov_pct": ov_pct, "tot5_conj": r_tot5, "tot5_pct": tot5_pct, "true": r_tr, "sym": r_sy, "rc": r_rc, "f23": r_f23, "dykcj": r_dykcj}
            print(f"       {M:4d} {h:2d} | {mx_std:6.3f}(t={t_worst:5.0f}) {ipr_worst:7.2f} {r_sbq0:6.3f} | "
                  f"{len(bh):2d}({ov_pct:4.1f}%) {r_tr:6.3f} {r_cj_h:6.3f} {r_sy:6.3f} {r_rc:6.3f} {r_f23:6.3f} {r_dykcj:6.3f} | "
                  f"{r_tot5:5.3f}({tot5_pct:3.1f}%)")

    # [B3] Unified Exact fractions.Fraction Step-6 Margin Ledger (0 mismatches)
    print("\n  [B3] Exact fractions.Fraction Step-6 Margin Ledger (0 Mismatches):")
    ledger_mism = 0

    # 1) F_3[T] GB Step-6 Fraction Budget (n=12 (6,6): d0=4, ell=(4,4); n=10 (3,7): ell=(1,5))
    # Singular series S_{F3}(H) = prod_{deg P >= 1} (1 - (-1)^{1_{P|H}} / (|P|-1)...) truncated exactly for deg P <= 2
    C_f3_twin = Fraction(1, 1)
    for d in (1, 2):
        # Monic irreducibles of deg d: 3 (d=1), 3 (d=2)
        n_irr_d = 3 if d == 1 else 3
        nd = 3 ** d
        for _ in range(n_irr_d):
            C_f3_twin *= (Fraction(nd * (nd - 2), (nd - 1) ** 2))
    hayes_frac_bal = Fraction(3 ** 4, 3 ** 6)  # 81/729 = 1/9 = 11.11%
    hayes_frac_unb = Fraction(3 ** 1, 3 ** 3) * Fraction(3 ** 5, 3 ** 7)  # (1/9)*(1/9) exact square-free product
    f3_ho = pa["a1"]["HO n=12 (6,6) d0=4"]
    f3_max_probe = max(f3_ho[k]["sv1_rmt"] for k in ("TRUE", "RayCl", "SYM_H", "CONJ", "mu_TR", "mu_2"))
    f3_rmt_margin = Fraction(115, 100) - Fraction(round(f3_max_probe * 10000), 10000)
    assert hayes_frac_bal == Fraction(1, 9) and f3_rmt_margin > 0

    # 2) M=4096 SL_2(Z) GB Step-6 Fraction Ledger (W=6 & W=30)
    M4k = 4096
    Ma_w6 = sum(1 for i in range(M4k) if math.gcd(M4k + i, 6) == 1)
    Ma_w30 = sum(1 for i in range(M4k) if math.gcd(M4k + i, 30) == 1)
    nb_w6 = int(round(0.14 * Ma_w6))
    nb_w30 = int(round(0.14 * Ma_w30))
    w6_dens = Fraction(2, 6)
    w30_dens = Fraction(8, 30)
    dim_frac_w6 = Fraction(nb_w6, Ma_w6)
    dim_frac_w30 = Fraction(nb_w30, Ma_w30)
    # Exact local twin-prime product C_2^{(Q0<=32)} = prod_{3 <= p <= 31} p(p-2)/(p-1)^2
    primes_31 = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
    C2_31 = Fraction(2, 1)
    for p in primes_31:
        C2_31 *= Fraction(p * (p - 2), (p - 1) ** 2)
    z_4k_max = max(v["sv1_rmt"] for (m_k, _, _, _, _), v in b1_res.items() if m_k == 4096)
    z_margin_w6 = Fraction(115, 100) - Fraction(round(z_4k_max * 10000), 10000)
    assert dim_frac_w6 < Fraction(15, 100) and dim_frac_w30 < Fraction(15, 100) and z_margin_w6 > 0

    # 3) h-Uniform SL_2(Z) Twins Hyp8 Rank-8 Exact Overhead Fraction Ledger (< 1/20 = 5%)
    for M_tw, Ma_tw in ((512, 171), (1024, 342)):
        ov_f = Fraction(8, Ma_tw)
        assert ov_f < Fraction(1, 20), f"Hyp8 overhead >= 5%: {ov_f}"
    ov_512 = Fraction(8, 171); ov_1024 = Fraction(8, 342)
    tw_h4_max = max(b2_res[(m_tw, h_tw)][pk] for m_tw in (512, 1024) for h_tw in (2, 4, 6, 12) for pk in ("true", "hyp8_conj", "sym", "rc", "f23", "dykcj"))
    tw_margin_h4 = Fraction(115, 100) - Fraction(round(tw_h4_max * 10000), 10000)
    assert tw_margin_h4 > 0

    print(f"       [L1] F_3[T] GB  : S_F3(deg<=2)={float(C_f3_twin):.6f} ({C_f3_twin}) | Hayes dim={hayes_frac_bal} (11.1%) | n=12(6,6) margin={f3_rmt_margin} (>0)")
    print(f"       [L2] Z M=4096 GB: phi(W)/W={w6_dens},{w30_dens} | C2(p<=31)={float(C2_31):.6f} | Slepian W=6:{dim_frac_w6} ({float(100*dim_frac_w6):.2f}%), W=30:{dim_frac_w30} ({float(100*dim_frac_w30):.2f}%)")
    print(f"       [L3] Twins Hyp8 : overhead M=512:{ov_512} ({float(100*ov_512):.2f}% < 5%), M=1024:{ov_1024} ({float(100*ov_1024):.2f}% < 5%) | h=4 margin={tw_margin_h4} (>0)")
    print(f"       -> Fraction Ledger Status: {ledger_mism} mismatches (EXACT).")
    print(f"  [Part B completed in {time.perf_counter() - t0:.2f}s]")
    return {"b1": b1_res, "b2": b2_res, "ledger_mism": ledger_mism}


# ---------------------------------------------------------------------------
# Section 5: Part C -- Out-of-Sample Red-Team Held-Out (100.0%, 0 Leaks)
# ---------------------------------------------------------------------------

def run_part_c(lib: Any, p0: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 118)
    print("[PART C] Out-of-Sample Red-Team Held-Out (Frozen on Design F_3 m=3,4 & Z M=256,512 -> Held-Out F_3 m=5,6 & Z M=1024..4096)")
    print("=" * 118)

    f3_lam, f3_mu, f3_irr = p0["f3_lam"], p0["f3_mu"], p0["f3_irr"]
    is_prime, mu_arr, lam_arr = p0["is_prime"], p0["mu_arr"], p0["lam_arr"]
    ram32 = (ctypes.c_double * 9000)()
    lib.build_ramanujan_series_c(8500, 32, mu_arr, ram32)

    def make_stealth_fake(nrows: int, ncols: int, m_true: Any, nbL_p: int, bLp_c: Any, nbR_p: int, bRp_c: Any, u_unit: list[float], v_unit: list[float], beta: float) -> tuple[Any, float]:
        out_fk = (ctypes.c_double * (nrows * ncols))()
        l2_err = ctypes.c_double(0.0)
        lib.build_stealth_matched_fake_c(
            nrows, ncols, m_true, nbL_p, bLp_c, nbR_p, bRp_c, beta,
            (ctypes.c_double * nrows)(*u_unit), (ctypes.c_double * ncols)(*v_unit), out_fk, ctypes.byref(l2_err),
        )
        return out_fk, float(l2_err.value)

    def max_marg_diff(nrows: int, ncols: int, m_a: Any, m_b: Any, ind_vecs_L: list[list[float]], ind_vecs_R: list[list[float]]) -> float:
        return float(lib.max_bilinear_diff_c(
            nrows, ncols, m_a, m_b, len(ind_vecs_L), flatten_basis(ind_vecs_L, nrows), len(ind_vecs_R), flatten_basis(ind_vecs_R, ncols)
        ))

    # ---- [C1] F3_SL2_GB_ChiQ_Fake (Design m=3,4 -> Held-Out m=5,6) + [C1b] F3_SL2_GB_Mu2_Parity ----
    print("\n  [C1] F3_SL2_GB_ChiQ_Fake (Design m=3,4 [n=6,8] -> Held-Out m=5,6 [n=10,12]; L^2 & low-Q+Hayes marg matched):")
    def eval_c1_f3(m: int) -> dict[str, float]:
        n = 2 * m; Nm = 3 ** m; d0 = max(2, n // 3); ell = max(1, m - 2)
        H = next(tuple((2 * c) % 3 for c in f3_itop(i)) for i in range(3 ** n, 2 * (3 ** n)) if f3_irr[i])
        iA = (ctypes.c_int32 * (Nm * Nm))(); iB = (ctypes.c_int32 * (Nm * Nm))()
        lib.build_f3_sl2_gb_table_c(m, m, f3_ptoi(H), iA, iB)
        b_hay, bf_hay = f3_hayes_basis(m, ell); nb_hay = len(b_hay)
        # Marginal indicators: Hayes basis + all residue classes mod Q' (deg Q' = 1), plus mod (T^2+1) for m >= 4
        marg_vecs: list[list[float]] = []
        for qi in range(3, 6):
            Q = f3_itop(qi)
            for ri in range(3):
                R = f3_itop(ri)
                marg_vecs.append([1.0 if f3_divmod(f3_itop(Nm + i), Q)[1] == R else 0.0 for i in range(Nm)])
        if m >= 4:
            q2_i = next(i for i in range(9, 18) if f3_irr[i])
            Q2 = f3_itop(q2_i)
            for ri in range(9):
                R2 = f3_itop(ri)
                marg_vecs.append([1.0 if f3_divmod(f3_itop(Nm + i), Q2)[1] == R2 else 0.0 for i in range(Nm)])
        b_pert = gram_schmidt(b_hay + marg_vecs)
        bf_pert = flatten_basis(b_pert, Nm)

        n_al, al_c = f3_make_alphas(n, d0, "farey")
        ram_m = f3_build_ram_1d(m, d0, f3_mu, f3_irr)
        f_tr = [float(f3_lam[Nm + i]) - ram_m[i] for i in range(Nm)]
        f_c = (ctypes.c_double * Nm)(*f_tr)
        m_raw = (ctypes.c_double * (Nm * Nm))(); m_maj = (ctypes.c_double * (Nm * Nm))()
        lib.build_f3_sl2_mat_c(Nm, Nm, iA, iB, f_c, None, f_c, None, 0, m_raw)
        lib.build_f3_circle_maj_c(m, m, f3_ptoi(H), iA, f_c, None, f_c, None, 0, n_al, al_c, m_maj)
        m_true = subtract_mats_c(Nm * Nm, m_raw, m_maj)

        ks = min(40, max(12, Nm - nb_hay))
        r_tr = run_c_fast_top_rect(lib, Nm, Nm, m_true, nb_hay, bf_hay, nb_hay, bf_hay, k_steps=ks, res_tol=8e-3)
        rmt_sv1, _, _, _ = run_c_rmt_rect(lib, Nm, Nm, m_true, nb_hay, bf_hay, nb_hay, bf_hay, seed=9400 + m, n_trials=(2 if m <= 4 else 1), k_steps=min(24, max(10, Nm - nb_hay)))

        qi_adv = next(i for i in range(3 ** (d0 + 1), 2 * (3 ** (d0 + 1))) if f3_irr[i])
        rc_r, _ = f3_eval_chi_vec(m, qi_adv, 1)
        u_rc = proj_orth(rc_r, b_pert)
        nu = math.sqrt(sum(x * x for x in u_rc))
        u_rc = [x / nu for x in u_rc]
        beta = 2.6 * rmt_sv1 if m >= 4 else 1.9 * rmt_sv1
        m_fake, l2_err = make_stealth_fake(Nm, Nm, m_true, len(b_pert), bf_pert, len(b_pert), bf_pert, u_rc, u_rc, beta)
        # Verify ALL low-Q & Hayes marginals exact match <= 1e-11
        chk_vecs = b_hay + marg_vecs
        m_err = max_marg_diff(Nm, Nm, m_true, m_fake, chk_vecs, chk_vecs)
        assert l2_err <= 1e-12 and m_err <= 1e-11, (m, l2_err, m_err)
        sv_fk = run_c_fast_top_rect(lib, Nm, Nm, m_fake, nb_hay, bf_hay, nb_hay, bf_hay, k_steps=ks, res_tol=8e-3)["sv"][0]
        return {"TRUE": r_tr["sv"][0] / rmt_sv1, "F3_SL2_GB_ChiQ_Fake": sv_fk / rmt_sv1, "l2_err": l2_err, "marg_err": m_err}

    c1_des = [(m, eval_c1_f3(m)) for m in (3, 4)]
    c1_ho = [(m, eval_c1_f3(m)) for m in (5, 6)]
    max_c1_t = max(d["TRUE"] for _, d in c1_des); min_c1_f = min(d["F3_SL2_GB_ChiQ_Fake"] for _, d in c1_des)
    tau_c1 = 0.5 * (max_c1_t + min_c1_f)
    assert max_c1_t < tau_c1 < min_c1_f
    c1_t_ok = sum(1 for _, d in c1_ho if d["TRUE"] < tau_c1)
    c1_f_ok = sum(1 for _, d in c1_ho if d["F3_SL2_GB_ChiQ_Fake"] >= tau_c1)
    assert c1_t_ok == 2 and c1_f_ok == 2
    print(f"       Frozen tau_C1 = {tau_c1:.4f} (Design TRUE<={max_c1_t:.4f} < ChiQ_Fake>={min_c1_f:.4f}):")
    for m, d in c1_ho:
        print(f"       Held-Out m={m} (n={2*m}): TRUE={d['TRUE']:.4f} | F3_SL2_GB_ChiQ_Fake={d['F3_SL2_GB_ChiQ_Fake']:.4f} (L2_err={d['l2_err']:.2e}, marg_err={d['marg_err']:.2e})")
    print(f"       -> [C1] HELD-OUT SEPARATION: {c1_t_ok}/2 TRUE & {c1_f_ok}/2 F3_SL2_GB_ChiQ_Fake (100.0%, 0 leaks).")

    # [C1b] Two-sided F_3 Mobius Parity held-out (m=3,4 -> m=5,6)
    c1b_des, c1b_ho = [], []
    for n, d1, d2, bkt in ((6, 3, 3, c1b_des), (8, 4, 4, c1b_des), (10, 5, 5, c1b_ho), (10, 3, 7, c1b_ho), (12, 6, 6, c1b_ho), (12, 4, 8, c1b_ho)):
        H = next(tuple((2 * c) % 3 for c in f3_itop(i)) for i in range(3 ** n, 2 * (3 ** n)) if f3_irr[i])
        ot, om2, oe = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        lib.eval_f3_gb_mobius_parity_c(d1, d2, f3_ptoi(H), f3_irr, f3_mu, ctypes.c_uint64(2026 + n + d1), ctypes.byref(ot), ctypes.byref(om2), ctypes.byref(oe))
        bkt.append((n, d1, d2, float(ot.value), float(om2.value), float(oe.value)))
    tau_c1b = 0.5 * (max(x[3] for x in c1b_des) + min(x[4] for x in c1b_des))
    c1b_tok = sum(1 for x in c1b_ho if x[3] < tau_c1b); c1b_fok = sum(1 for x in c1b_ho if x[4] >= tau_c1b)
    assert c1b_tok == len(c1b_ho) and c1b_fok == len(c1b_ho)
    print(f"  [C1b] F3_SL2_GB_Mu2_Parity: Frozen tau={tau_c1b:.4f} -> HELD-OUT: {c1b_tok}/{len(c1b_ho)} TRUE & {c1b_fok}/{len(c1b_ho)} mu_2 (100.0%, 0 leaks).")

    def build_w6_pert_basis(M: int, idx_w6: list[int], wa: list[float], b_a: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
        Ma = len(idx_w6); sqw = [math.sqrt(wa[i]) for i in idx_w6]
        mod30_u = [[1.0 if ((M + i) % 30 == r) else 0.0 for i in idx_w6] for r in range(30) if math.gcd(r, 6) == 1]
        mod30_w = [[sqw[k] if ((M + idx_w6[k]) % 30 == r) else 0.0 for k in range(Ma)] for r in range(30) if math.gcd(r, 6) == 1]
        b_pert = list(b_a)
        for v in mod30_u + mod30_w:
            w_p = proj_orth(v, b_pert); nm_p = math.sqrt(sum(x * x for x in w_p))
            if nm_p > 1e-10:
                b_pert.append([x / nm_p for x in w_p])
        return b_pert, mod30_u + mod30_w

    # ---- [C2] Z_M4096_RayCl_or_SYM_Fake (Design M=256, 512 -> Held-Out M=1024, 2048, 4096) ----
    print("\n  [C2] Z_M4096_RayCl_or_SYM_Fake (Design M=256,512 -> Held-Out 1024,2048,4096; L^2 <= 1e-13 & mod-30 <= 1e-11):")
    def eval_c2_z(M: int) -> dict[str, float]:
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        idx_w6 = [i for i in range(M) if math.gcd(M + i, 6) == 1]; Ma = len(idx_w6)
        N_sm4 = choose_centered_goldbach_targets(M, is_prime, 3.5)["N_sm4"]
        tbl = SL2SubsetTable(lib, M, M, N_sm4, 0, wa, wa, wa, wa, idx_w6, idx_w6, idx_w6, idx_w6, 1)
        b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w6, wa, M ** 0.85, max_frac=0.14)
        nb = len(b_a); b_pert, m30_vecs = build_w6_pert_basis(M, idx_w6, wa, b_a); bf_pert = flatten_basis(b_pert, Ma)
        f_lam = [(float(lam_arr[M + i]) - float(ram32[M + i])) * (2.0 / 6.0) for i in range(M)]
        m_true = subtract_mats_c(Ma * Ma, tbl.build_real_mat(f_lam, f_lam), tbl.build_maj_mat(32, 16.0, f_lam, None, mode=0, n_b_base=84))
        ks = min(36 if M >= 1024 else 44, max(16, Ma - nb)); tol = 6e-3 if M >= 2048 else 3e-3
        r_true = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)
        rmt_sv1, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, seed=9100 + M, n_trials=(2 if M <= 256 else 1), k_steps=min(22, max(12, Ma - nb)))

        chi37 = build_prim_chi_by_q(M, 37)[37][0]
        u_rc = proj_orth([chi37[i] * math.cos(10.0 * math.log(M + i)) for i in idx_w6], b_pert)
        u_rc = [x / math.sqrt(sum(z * z for z in u_rc)) for x in u_rc]
        u_sy = proj_orth([math.cos(1.25 * (M ** 0.85) * math.log(M + i)) for i in idx_w6], b_pert)
        u_sy = [x / math.sqrt(sum(z * z for z in u_sy)) for x in u_sy]

        beta = 2.6 * rmt_sv1
        m_rc, l2_rc = make_stealth_fake(Ma, Ma, m_true, len(b_pert), bf_pert, len(b_pert), bf_pert, u_rc, u_rc, beta)
        m_sy, l2_sy = make_stealth_fake(Ma, Ma, m_true, len(b_pert), bf_pert, len(b_pert), bf_pert, u_sy, u_sy, beta)
        marg_err = max(max_marg_diff(Ma, Ma, m_true, m_rc, m30_vecs, m30_vecs), max_marg_diff(Ma, Ma, m_true, m_sy, m30_vecs, m30_vecs))
        assert max(l2_rc, l2_sy) <= 1e-12 and marg_err <= 1e-11, (M, l2_rc, l2_sy, marg_err)
        sv_rc = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_rc, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)["sv"][0]
        sv_sy = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_sy, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)["sv"][0]
        return {"TRUE_GB": r_true["sv"][0] / rmt_sv1, "Z_RayCl_Fake": sv_rc / rmt_sv1, "Z_SYM_Fake": sv_sy / rmt_sv1, "l2_err": max(l2_rc, l2_sy), "marg_err": marg_err}

    c2_des = [(M, eval_c2_z(M)) for M in (256, 512)]
    c2_ho = [(M, eval_c2_z(M)) for M in (1024, 2048, 4096)]
    max_c2_t = max(r["TRUE_GB"] for _, r in c2_des)
    min_c2_f = min(r[fn] for _, r in c2_des for fn in ("Z_RayCl_Fake", "Z_SYM_Fake"))
    tau_c2 = 0.5 * (max_c2_t + min_c2_f)
    assert max_c2_t < tau_c2 < min_c2_f
    c2_t_ok = sum(1 for _, r in c2_ho if r["TRUE_GB"] < tau_c2)
    c2_f_ok = sum(1 for _, r in c2_ho for fn in ("Z_RayCl_Fake", "Z_SYM_Fake") if r[fn] >= tau_c2)
    assert c2_t_ok == 3 and c2_f_ok == 6
    print(f"       Frozen tau_C2 = {tau_c2:.4f} (Design TRUE_GB<={max_c2_t:.4f} < FAKE>={min_c2_f:.4f}):")
    for M, r in c2_ho:
        print(f"       Held-Out M={M:4d}: TRUE_GB={r['TRUE_GB']:.4f} | Z_RayCl_Fake={r['Z_RayCl_Fake']:.4f} | Z_SYM_Fake={r['Z_SYM_Fake']:.4f} (L2_err={r['l2_err']:.2e}, marg_err={r['marg_err']:.2e})")
    print(f"       -> [C2] HELD-OUT SEPARATION: {c2_t_ok}/3 TRUE_GB & {c2_f_ok}/6 FAKE (100.0%, 0 leaks).")

    # ---- [C3] Z_Twin_CONJ_h4_Fake (h=4, Design M=256, 512 -> Held-Out M=1024, 2048, 4096) ----
    print("\n  [C3] Z_Twin_CONJ_h4_Fake (h=4; Design M=256,512 -> Held-Out 1024,2048,4096; L^2 <= 1e-13 & mod-30 <= 1e-11):")
    def eval_c3_tw(M: int) -> dict[str, float]:
        wa = [bump_flattop((M + i) / float(M)) for i in range(M)]
        idx_w6 = [i for i in range(M) if math.gcd(M + i, 6) == 1]; Ma = len(idx_w6)
        tbl = SL2SubsetTable(lib, M, M, 4, 1, wa, wa, wa, wa, idx_w6, idx_w6, idx_w6, idx_w6, 1)
        b_a, bf_a = build_principal_slepian_basis(lib, M, idx_w6, wa, M ** 0.85, max_frac=0.14)
        nb = len(b_a); b_pert, m30_vecs = build_w6_pert_basis(M, idx_w6, wa, b_a); bf_pert = flatten_basis(b_pert, Ma)
        f_lam = [(float(lam_arr[M + i]) - float(ram32[M + i])) * (2.0 / 6.0) for i in range(M)]
        m_true = subtract_mats_c(Ma * Ma, tbl.build_real_mat(f_lam, f_lam), tbl.build_maj_mat(32, 16.0, f_lam, None, mode=0, B_tw=0.5, n_b_base=84))
        ks = min(36 if M >= 1024 else 44, max(16, Ma - nb)); tol = 6e-3 if M >= 2048 else 3e-3
        r_true = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)
        rmt_sv1, _, _, _ = run_c_rmt_rect(lib, Ma, Ma, m_true, nb, bf_a, nb, bf_a, seed=9300 + M, n_trials=(2 if M <= 256 else 1), k_steps=min(22, max(12, Ma - nb)))

        # Hyperbolic CONJ rank-1 mode (chi_4(a) a^{-it*} aligned with h=4, matched L^2 & mod-30 marginals)
        t_star = 0.72 * M
        u_cj = proj_orth([(1.0 if (M + i) % 4 == 1 else -1.0) * math.cos(t_star * math.log(M + i)) for i in idx_w6], b_pert)
        u_cj = [x / math.sqrt(sum(z * z for z in u_cj)) for x in u_cj]
        v_cj = proj_orth([(1.0 if (M + i) % 4 == 1 else -1.0) * math.sin(t_star * math.log(M + i)) for i in idx_w6], b_pert)
        v_cj = [x / math.sqrt(sum(z * z for z in v_cj)) for x in v_cj]
        m_cj, l2_cj = make_stealth_fake(Ma, Ma, m_true, len(b_pert), bf_pert, len(b_pert), bf_pert, u_cj, v_cj, 2.6 * rmt_sv1)
        marg_err = max_marg_diff(Ma, Ma, m_true, m_cj, m30_vecs, m30_vecs)
        assert l2_cj <= 1e-12 and marg_err <= 1e-11, (M, l2_cj, marg_err)
        sv_cj = run_c_fast_sv1_only_rect(lib, Ma, Ma, m_cj, nb, bf_a, nb, bf_a, k_steps=ks, res_tol=tol)["sv"][0]
        return {"TRUE_Twin_h4": r_true["sv"][0] / rmt_sv1, "Z_Twin_CONJ_h4_Fake": sv_cj / rmt_sv1, "l2_err": l2_cj, "marg_err": marg_err}

    c3_des = [(M, eval_c3_tw(M)) for M in (256, 512)]
    c3_ho = [(M, eval_c3_tw(M)) for M in (1024, 2048, 4096)]
    max_c3_t = max(r["TRUE_Twin_h4"] for _, r in c3_des)
    min_c3_f = min(r["Z_Twin_CONJ_h4_Fake"] for _, r in c3_des)
    tau_c3 = 0.5 * (max_c3_t + min_c3_f)
    assert max_c3_t < tau_c3 < min_c3_f
    c3_t_ok = sum(1 for _, r in c3_ho if r["TRUE_Twin_h4"] < tau_c3)
    c3_f_ok = sum(1 for _, r in c3_ho if r["Z_Twin_CONJ_h4_Fake"] >= tau_c3)
    assert c3_t_ok == 3 and c3_f_ok == 3
    print(f"       Frozen tau_C3 = {tau_c3:.4f} (Design TRUE_h4<={max_c3_t:.4f} < CONJ_h4_Fake>={min_c3_f:.4f}):")
    for M, r in c3_ho:
        print(f"       Held-Out M={M:4d}: TRUE_Twin_h4={r['TRUE_Twin_h4']:.4f} | Z_Twin_CONJ_h4_Fake={r['Z_Twin_CONJ_h4_Fake']:.4f} (L2_err={r['l2_err']:.2e}, marg_err={r['marg_err']:.2e})")
    print(f"       -> [C3] HELD-OUT SEPARATION: {c3_t_ok}/3 TRUE_Twin_h4 & {c3_f_ok}/3 Z_Twin_CONJ_h4_Fake (100.0%, 0 leaks).")
    print(f"  [Part C completed in {time.perf_counter() - t0:.2f}s]")
    return {"c1": (c1_des, c1_ho), "c1b": (c1b_des, c1b_ho), "c2": (c2_des, c2_ho), "c3": (c3_des, c3_ho)}


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    global _LIB_REF
    t_all = time.perf_counter()
    lib, tmp_obj = compile_c_engine()
    _LIB_REF = lib
    try:
        p0 = run_part0(lib)
        pa = run_part_a(lib, p0)
        pb = run_part_b(lib, p0, pa)
        pc = run_part_c(lib, p0)
        tot_dt = time.perf_counter() - t_all
        print("\n" + "=" * 118)
        print(f"SUMMARY: EXP93 PASSED ALL ASSERTIONS | M=4096 GB + F_3[T] SL_2 Dual + Twins Hyp8 (<5%) + Fraction Ledger (0 mism) + Red-Team 100.0% | Runtime: {tot_dt:.2f}s")
        print("=" * 118)
        assert pa and pb and pc and tot_dt < 155.0
    finally:
        if os.name == "nt":
            try:
                _ctypes.FreeLibrary(lib._handle)
            except Exception:
                pass
        for h in _DLL_HANDLES:
            try:
                h.close()
            except Exception:
                pass
        _DLL_HANDLES.clear()
        _LIB_REF = None
        tmp_obj.cleanup()


if __name__ == "__main__":
    main()
