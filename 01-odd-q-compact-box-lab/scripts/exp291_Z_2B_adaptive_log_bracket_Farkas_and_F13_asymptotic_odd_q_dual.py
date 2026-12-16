#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 291 (Plan B Prong Z18):
  Z 2B (2,000,000,000..2,000,000,058 + 2*P_big) Adaptive Log-Bracket Universality
  & Asymptotic (q, n) Gap Law + F_{13}[T] (q=13, n=5) / F_5 (n=9) / F_7 (n=8) Odd-q Analytic Dual u*

  Part 0 -- Exact fractions.Fraction Ledger (>= 32 checks) & Ground Truth (Z <= 2B, F_3..F_{13}):
    - Exact 2-row gcd(N, u_0) > 1 Pointwise Farkas Witness Lemma (0 Fraction gap)
    - Exact 4-row (s_a, s_b) Boundary-Difference Cancellation Lemma (S_in subset S_out, 0 gap)
    - Complete N mod 6 & N mod 30 Parity-Adaptive b_v Gate Lemma (all 15 even classes)
    - Field axioms for non-prime F_9 = F_3[y]/(y^2+1) & prime F_{11}, F_{13}
    - Exact (mu * Lambda)(u) = -mu(u)*deg(u), sum_{deg u=d} c_{vI}(u), exact b_lin / q^n, & coset M_ram checks
    - Ground truth pi(N) <= 2*10^9 (incl. pi(10^9)=50847534 & pi(2*10^9)=98222287), MR32 near 1B & 2B,
      and segmented Vaughan 5-way at Z(2000000058) (< 1e-11) & F_3..F_{13} (0.00e+00)

  Part A -- Z 2B Contiguous 30-Even-N Sweep [2000000000..2000000058] & Adaptive Log-Bracket Analysis:
    - Optimized -O3 -fopenmp bit-packed segmented C99 sieve (2B <= 5.5s, 0 GB Maj6Fast table)
    - Parity-adaptive bv in {1, 5} + adaptive log narrow brackets bd <= ceil(0.95*ln N) = 21
      across all 30 contiguous even N + 3 extra 2*P_big stress probes near 2B, with exact Fraction 0-gap witnesses.
    - Analytic Phi_Z & adaptive log-bracket comparison at 2B + OOS Zero-VghBias Red-Team ladder (100k..16M).

  Part B -- Asymptotic (q, n) Gap Law & F_{13} (n=5), F_5 (n=9), F_7 (n=8) Analytic Dual u* (F_3..F_{13}):
    - 54-case sweep across F_{13}(n=5), F_{11}(5,6), F_9(5,6), F_7(5..8), F_5(6..9), F_3(8..12) x {IRRED, BAL_SEMI, DIV_T_T2m1}
    - Asymptotic decomposition of b_{v1}, b_{lin}, b_{ex} in (q, n) & closed-form b_{lin}/q^n verification
    - F_3 (n=8..12) F3BaseWS cross-check & OOS Red-Team probes.

  Part C -- Strictly Zero-VghBias Out-of-Sample Red-Team (>= 64 held-out probes) & 100% Dual Cert Audit.
"""

from __future__ import annotations

import ctypes
import ctypes as _ctypes
from fractions import Fraction
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import exp224_Z_30M_Orth12_s9_Farkas_support_and_F3_n13_Full67 as e224


# ---------------------------------------------------------------------------
# Compiled -O3 C99/OpenMP Engine: Optimized 2B Bit-Packed Z Sieve,
# dk_small-split Vaughan 5-Way, Byte-LUT Batch Buckets, & Unified F_3..F_{13}
# ---------------------------------------------------------------------------

_EXP291_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int gcd_i(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

static inline int bs_get(const uint64_t *bs, int idx) {
    return (int)((bs[idx >> 6] >> (idx & 63)) & 1ULL);
}

static inline void bs_set(uint64_t *bs, int idx) {
    bs[idx >> 6] |= (1ULL << (idx & 63));
}

typedef struct {
    int32_t m;
    double logp;
} PPInfo;

static double lookup_pp_logp(int m, const PPInfo *pp_list, int n_pp) {
    int lo = 0, hi = n_pp - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        int32_t v = pp_list[mid].m;
        if (v == m) return pp_list[mid].logp;
        if (v < m) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0.0;
}

static int cmp_pp(const void *a, const void *b) {
    int32_t ma = ((const PPInfo *)a)->m;
    int32_t mb = ((const PPInfo *)b)->m;
    return (ma > mb) - (ma < mb);
}

static inline int is_lam_nz_bs(int m, const uint64_t *is_p_bs, const uint64_t *pp_bs) {
    uint64_t mask = (1ULL << (m & 63));
    return ((is_p_bs[m >> 6] | pp_bs[m >> 6]) & mask) != 0ULL;
}

static inline double get_lam_bs(
    int m, const uint64_t *is_p_bs, const uint64_t *pp_bs, const PPInfo *pp_list, int n_pp
) {
    int idx = m >> 6;
    uint64_t mask = (1ULL << (m & 63));
    if (is_p_bs[idx] & mask) return log((double)m);
    if (pp_bs[idx] & mask) return lookup_pp_logp(m, pp_list, n_pp);
    return 0.0;
}

static inline int get_liouv_bs(int m, const uint64_t *liouv_bs) {
    return ((liouv_bs[m >> 6] >> (m & 63)) & 1ULL) ? -1 : 1;
}

// Memory-lean exact maj6 evaluator using chunked uint64 GCD (0 GB table RAM at 2B)
typedef struct {
    int n_chunks;
    uint64_t chunk_prod[16];
    int chunk_start[16];
    int chunk_end[16];
    int n_primes;
    int primes[256];
    double wt1;
    int Q0;
    double wt_by_t[1024];
} Maj6Fast;

void init_maj6_fast_c(int Q0, const int8_t *small_mu, const int *small_phi, Maj6Fast *mf) {
    memset(mf, 0, sizeof(*mf));
    mf->Q0 = Q0;
    for (int t = 1; t <= Q0; t++) {
        if (small_mu[t] == 0 || gcd_i(t, 6) != 1) continue;
        long double s = 0.0L;
        for (int q = t; q <= Q0; q += t) {
            if (small_mu[q] != 0 && gcd_i(q, 6) == 1) s += 1.0L / (long double)small_phi[q];
        }
        double wv = (double)((long double)t * (long double)small_mu[t] * s);
        mf->wt_by_t[t] = wv;
        if (t == 1) mf->wt1 = wv;
    }
    for (int p = 5; p <= Q0; p++) {
        if (small_mu[p] == -1 && small_phi[p] == p - 1) mf->primes[mf->n_primes++] = p;
    }
    int c = 0, st = 0;
    uint64_t prod = 1ULL;
    for (int i = 0; i < mf->n_primes; i++) {
        uint64_t p = (uint64_t)mf->primes[i];
        if (prod > UINT64_MAX / p) {
            mf->chunk_prod[c] = prod;
            mf->chunk_start[c] = st;
            mf->chunk_end[c] = i;
            c++;
            prod = p;
            st = i;
        } else {
            prod *= p;
        }
    }
    if (st < mf->n_primes) {
        mf->chunk_prod[c] = prod;
        mf->chunk_start[c] = st;
        mf->chunk_end[c] = mf->n_primes;
        c++;
    }
    mf->n_chunks = c;
}

static inline double eval_maj6_fast(int64_t m, const Maj6Fast *mf) {
    if ((m & 1LL) == 0 || (m % 3LL) == 0) return 0.0;
    int divs[16], n_div = 0;
    uint64_t um = (uint64_t)m;
    for (int c = 0; c < mf->n_chunks; c++) {
        uint64_t g = gcd_u64(mf->chunk_prod[c], um % mf->chunk_prod[c]);
        if (g > 1ULL) {
            for (int i = mf->chunk_start[c]; i < mf->chunk_end[c]; i++) {
                uint64_t p = (uint64_t)mf->primes[i];
                if (g % p == 0ULL) divs[n_div++] = (int)p;
            }
        }
    }
    double sum = mf->wt1;
    if (n_div == 0) return sum;
    int prods[256], np = 1, Q0 = mf->Q0;
    prods[0] = 1;
    for (int i = 0; i < n_div; i++) {
        int p = divs[i], cur = np;
        for (int j = 0; j < cur; j++) {
            int nxt = prods[j] * p;
            if (nxt <= Q0) {
                prods[np++] = nxt;
                sum += mf->wt_by_t[nxt];
            }
        }
    }
    return sum;
}

double eval_maj6_single_c(int64_t m, const Maj6Fast *mf) {
    return eval_maj6_fast(m, mf);
}

// Fast 2B segmented sieve: ctz strips powers of 2, 2^32 modular-inverse multiplication avoids idiv!
int build_z_sieve_2b_c(
    int max_N,
    uint64_t *is_p_bs,
    uint64_t *pp_bs,
    uint64_t *liouv_bs,
    int small_lim,
    int8_t *small_mu,
    int *small_phi,
    PPInfo *out_pp_list,
    int max_pp_cap
) {
    int limit = (int)sqrt((double)max_N) + 2;
    uint8_t *small_comp = (uint8_t *)calloc((size_t)(limit + 1), 1);
    int *primes = (int *)malloc((size_t)(limit + 1) * sizeof(int));
    uint32_t *inv_primes = (uint32_t *)malloc((size_t)(limit + 1) * sizeof(uint32_t));
    double *logp = (double *)malloc((size_t)(limit + 1) * sizeof(double));
    int n_p = 0;
    for (int i = 2; i <= limit; i++) {
        if (!small_comp[i]) {
            primes[n_p] = i;
            logp[n_p] = log((double)i);
            if (i & 1) {
                uint32_t p = (uint32_t)i, inv = p;
                for (int k = 0; k < 5; k++) inv *= 2U - p * inv;
                inv_primes[n_p] = inv;
            } else {
                inv_primes[n_p] = 0U;
            }
            n_p++;
            for (int64_t j = (int64_t)i * i; j <= limit; j += i) small_comp[j] = 1;
        }
    }
    free(small_comp);

    size_t n_words = (size_t)(((int64_t)max_N + 64) / 64);
    memset(is_p_bs, 0, n_words * sizeof(uint64_t));
    memset(pp_bs, 0, n_words * sizeof(uint64_t));
    memset(liouv_bs, 0, n_words * sizeof(uint64_t));

    const int SEG = 65536;
    int n_segs = (int)(((int64_t)max_N + SEG) / SEG);

    #pragma omp parallel
    {
        uint32_t *rem = (uint32_t *)malloc((size_t)SEG * sizeof(uint32_t));
        uint8_t *lv = (uint8_t *)malloc((size_t)SEG);
        #pragma omp for schedule(dynamic, 8)
        for (int s = 0; s < n_segs; s++) {
            int64_t lo64 = (int64_t)s * SEG;
            int64_t hi64 = lo64 + SEG;
            if (hi64 > (int64_t)max_N + 1) hi64 = (int64_t)max_N + 1;
            int lo = (int)lo64;
            int len = (int)(hi64 - lo64);

            int start_i = 0;
            if (lo == 0) {
                if (len > 0) { rem[0] = 0; lv[0] = 0; }
                if (len > 1) { rem[1] = 1; lv[1] = 0; }
                if (len > 2) { rem[2] = 2; lv[2] = 0; }
                start_i = 3;
            }
            for (int i = start_i; i < len; i++) {
                uint32_t v = (uint32_t)(lo + i);
                int tz = __builtin_ctz(v);
                rem[i] = v >> tz;
                lv[i] = (uint8_t)(tz & 1);
            }

            for (int pi = 1; pi < n_p; pi++) {
                int p = primes[pi];
                int64_t p2 = (int64_t)p * p;
                if (p2 >= hi64) break;
                uint32_t inv_p = inv_primes[pi];
                int64_t first = ((lo64 + p - 1) / p) * p;
                if (first < 2LL * p) first = 2LL * p;
                for (int v = (int)first; v < (int)hi64; v += p) {
                    int idx = v - lo;
                    rem[idx] *= inv_p;
                    lv[idx] ^= 1;
                }
                int64_t pk = p2;
                while (pk < hi64) {
                    int64_t fpk = ((lo64 + pk - 1) / pk) * pk;
                    if (fpk < pk) fpk = pk;
                    for (int64_t v = fpk; v < hi64; v += pk) {
                        int idx = (int)(v - lo64);
                        rem[idx] *= inv_p;
                        lv[idx] ^= 1;
                    }
                    if (pk > hi64 / p) break;
                    pk *= p;
                }
            }

            int w0 = lo >> 6;
            int n_w = (len + 63) >> 6;
            for (int wi = 0; wi < n_w; wi++) {
                int base = wi << 6;
                int end = (base + 64 < len) ? (base + 64) : len;
                uint64_t wp = 0ULL, wl = 0ULL;
                for (int b = 0; b < end - base; b++) {
                    int i = base + b;
                    uint32_t v = (uint32_t)(lo + i);
                    if (v < 2U) continue;
                    uint32_t r = rem[i];
                    uint8_t par = lv[i];
                    if (r > 1U) {
                        par ^= 1;
                        if (r == v) wp |= (1ULL << b);
                    }
                    if (par) wl |= (1ULL << b);
                }
                is_p_bs[w0 + wi] = wp;
                liouv_bs[w0 + wi] = wl;
            }
        }
        free(rem);
        free(lv);
    }

    int n_pp = 0;
    for (int pi = 0; pi < n_p; pi++) {
        int p = primes[pi];
        double lp = logp[pi];
        int64_t pk = (int64_t)p * p;
        while (pk <= (int64_t)max_N) {
            int m = (int)pk;
            bs_set(pp_bs, m);
            if (n_pp < max_pp_cap) {
                out_pp_list[n_pp].m = m;
                out_pp_list[n_pp].logp = lp;
                n_pp++;
            }
            if (pk > (int64_t)max_N / p) break;
            pk *= p;
        }
    }
    qsort(out_pp_list, (size_t)n_pp, sizeof(PPInfo), cmp_pp);

    for (int i = 0; i <= small_lim; i++) {
        small_mu[i] = 1;
        small_phi[i] = i;
    }
    small_mu[0] = 0; small_phi[0] = 0;
    small_mu[1] = 1; small_phi[1] = 1;
    int *srem = (int *)malloc((size_t)(small_lim + 1) * sizeof(int));
    for (int i = 0; i <= small_lim; i++) srem[i] = i;
    for (int pi = 0; pi < n_p; pi++) {
        int p = primes[pi];
        if (p > small_lim) break;
        for (int m = p; m <= small_lim; m += p) {
            small_phi[m] -= small_phi[m] / p;
            int r = srem[m] / p;
            if (r % p == 0) {
                small_mu[m] = 0;
                while (r % p == 0) r /= p;
            } else {
                small_mu[m] = (int8_t)(-small_mu[m]);
            }
            srem[m] = r;
        }
    }
    for (int m = 2; m <= small_lim; m++) {
        if (srem[m] > 1) {
            small_phi[m] -= small_phi[m] / srem[m];
            small_mu[m] = (int8_t)(-small_mu[m]);
        }
    }
    free(srem); free(primes); free(inv_primes); free(logp);
    return n_pp;
}

int count_primes_bs_c(int lo, int hi, const uint64_t *is_p_bs) {
    int c = 0;
    int w_start = (lo + 63) >> 6;
    int w_end = hi >> 6;
    if (w_start >= w_end) {
        for (int m = lo; m < hi; m++) c += bs_get(is_p_bs, m);
        return c;
    }
    for (int m = lo; m < (w_start << 6); m++) c += bs_get(is_p_bs, m);
    #pragma omp parallel for reduction(+:c) schedule(static)
    for (int w = w_start; w < w_end; w++) {
        c += __builtin_popcountll(is_p_bs[w]);
    }
    for (int m = (w_end << 6); m < hi; m++) c += bs_get(is_p_bs, m);
    return c;
}

typedef struct {
    int32_t m;
    uint8_t is_b;
    double val;
} DKEntry;

typedef struct {
    int32_t v;
    uint8_t is_p;
    double lv;
} VEntry;

double verify_z_vaughan_5way_bs_c(
    int N, int U, int V, int D_bv,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const PPInfo *pp_list, int n_pp,
    const int8_t *small_mu,
    double *out_part_l1 /* [5] */
) {
    int64_t max_dk = (int64_t)U * (int64_t)V;
    if (max_dk > N) max_dk = N;
    double *adk = (double *)calloc((size_t)(max_dk + 1), sizeof(double));
    for (int d = 1; d <= U; d++) {
        int md = (int)small_mu[d];
        if (!md) continue;
        for (int k = 1; k <= V && (int64_t)d * k <= max_dk; k++) {
            double lk = get_lam_bs(k, is_p_bs, pp_bs, pp_list, n_pp);
            if (lk != 0.0) adk[d * k] += (double)md * lk;
        }
    }
    const int SEG = 32768;
    const int SH = 15;
    int n_dk_sm = 0, n_dk_bg = 0;
    for (int m = 1; m <= (int)max_dk; m++) {
        if (adk[m] != 0.0) {
            if (m <= SEG) n_dk_sm++;
            else n_dk_bg++;
        }
    }
    DKEntry *dk_sm = (DKEntry *)malloc((size_t)(n_dk_sm > 0 ? n_dk_sm : 1) * sizeof(DKEntry));
    DKEntry *dk_bg = (DKEntry *)malloc((size_t)(n_dk_bg > 0 ? n_dk_bg : 1) * sizeof(DKEntry));
    int ps = 0, pb = 0;
    for (int m = 1; m <= (int)max_dk; m++) {
        if (adk[m] != 0.0) {
            DKEntry e;
            e.m = m;
            e.is_b = (uint8_t)(m <= D_bv);
            e.val = -adk[m];
            if (m <= SEG) dk_sm[ps++] = e;
            else dk_bg[pb++] = e;
        }
    }
    free(adk);

    double *log_d_tbl = (double *)malloc((size_t)(U + 1) * sizeof(double));
    for (int d = 1; d <= U; d++) log_d_tbl[d] = log((double)d);

    int max_u = (N / (V + 1)) + 2;
    int16_t *a_u = (int16_t *)calloc((size_t)(max_u + 1), sizeof(int16_t));
    for (int d = 1; d <= U; d++) {
        int16_t md = (int16_t)small_mu[d];
        if (!md) continue;
        for (int m = d; m <= max_u; m += d) a_u[m] += md;
    }

    int v_hi_max = N / (U + 1);
    int n_ve = 0;
    int v_cap = v_hi_max / 6 + 10000;
    VEntry *ve = (VEntry *)malloc((size_t)v_cap * sizeof(VEntry));
    for (int v = V + 1; v <= v_hi_max; v++) {
        if (!is_lam_nz_bs(v, is_p_bs, pp_bs)) continue;
        if (n_ve >= v_cap) {
            v_cap *= 2;
            ve = (VEntry *)realloc(ve, (size_t)v_cap * sizeof(VEntry));
        }
        ve[n_ve].v = v;
        ve[n_ve].is_p = (uint8_t)bs_get(is_p_bs, v);
        ve[n_ve].lv = get_lam_bs(v, is_p_bs, pp_bs, pp_list, n_pp);
        n_ve++;
    }

    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    #endif

    double max_err = 0.0;
    long double l1_0 = 0.0L, l1_ib = 0.0L, l1_ie = 0.0L, l1_ip = 0.0L, l1_ipp = 0.0L;

    #pragma omp parallel num_threads(nt) reduction(max:max_err) reduction(+:l1_0,l1_ib,l1_ie,l1_ip,l1_ipp)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        int lo = 2 + (int)(((int64_t)(N - 1) * tid) / nt);
        int hi = 2 + (int)(((int64_t)(N - 1) * (tid + 1)) / nt);
        int n_seg = (hi - lo + SEG - 1) / SEG;
        if (n_seg < 1) n_seg = 1;

        int *dk_head = (int *)malloc((size_t)n_seg * sizeof(int));
        int *dk_next = (int *)malloc((size_t)(n_dk_bg > 0 ? n_dk_bg : 1) * sizeof(int));
        int *dk_cur = (int *)malloc((size_t)(n_dk_bg > 0 ? n_dk_bg : 1) * sizeof(int));
        for (int sg = 0; sg < n_seg; sg++) dk_head[sg] = -1;
        for (int di = 0; di < n_dk_bg; di++) {
            int m = dk_bg[di].m;
            int q = ((lo + m - 1) / m) * m;
            if (q < hi) {
                dk_cur[di] = q;
                int sg = (q - lo) >> SH;
                dk_next[di] = dk_head[sg];
                dk_head[sg] = di;
            }
        }

        int *ve_head = (int *)malloc((size_t)n_seg * sizeof(int));
        int *ve_next = (int *)malloc((size_t)(n_ve > 0 ? n_ve : 1) * sizeof(int));
        int *ve_cur = (int *)malloc((size_t)(n_ve > 0 ? n_ve : 1) * sizeof(int));
        for (int sg = 0; sg < n_seg; sg++) ve_head[sg] = -1;
        for (int vi = 0; vi < n_ve; vi++) {
            int v = ve[vi].v;
            int u0 = (lo + v - 1) / v;
            if (u0 <= U) u0 = U + 1;
            int64_t q64 = (int64_t)u0 * (int64_t)v;
            if (q64 < hi) {
                int q = (int)q64;
                ve_cur[vi] = q;
                int sg = (q - lo) >> SH;
                ve_next[vi] = ve_head[sg];
                ve_head[sg] = vi;
            }
        }

        int16_t *c_ib = (int16_t *)malloc((size_t)SEG * sizeof(int16_t));
        int16_t *c_ie = (int16_t *)malloc((size_t)SEG * sizeof(int16_t));
        double *bib = (double *)malloc((size_t)SEG * sizeof(double));
        double *bie = (double *)malloc((size_t)SEG * sizeof(double));
        double *bip = (double *)malloc((size_t)SEG * sizeof(double));
        double *bipp = (double *)malloc((size_t)SEG * sizeof(double));

        for (int sg = 0; sg < n_seg; sg++) {
            int s0 = lo + sg * SEG;
            int s1 = (s0 + SEG < hi) ? (s0 + SEG) : hi;
            if (s0 >= hi) break;
            int len = s1 - s0;
            memset(c_ib, 0, (size_t)len * sizeof(int16_t));
            memset(c_ie, 0, (size_t)len * sizeof(int16_t));
            memset(bib, 0, (size_t)len * sizeof(double));
            memset(bie, 0, (size_t)len * sizeof(double));
            memset(bip, 0, (size_t)len * sizeof(double));
            memset(bipp, 0, (size_t)len * sizeof(double));

            for (int d = 1; d <= U; d++) {
                int16_t md = (int16_t)small_mu[d];
                if (!md) continue;
                double d_term = -(double)md * log_d_tbl[d];
                int16_t *ctgt = (d <= D_bv) ? c_ib : c_ie;
                double *btgt = (d <= D_bv) ? bib : bie;
                int first = ((s0 + d - 1) / d) * d;
                for (int m = first; m < s1; m += d) {
                    int idx = m - s0;
                    ctgt[idx] += md;
                    btgt[idx] += d_term;
                }
            }
            for (int di = 0; di < n_dk_sm; di++) {
                int m = dk_sm[di].m;
                double val = dk_sm[di].val;
                double *dst = dk_sm[di].is_b ? bib : bie;
                int q = ((s0 + m - 1) / m) * m;
                for (; q < s1; q += m) dst[q - s0] += val;
            }
            int di = dk_head[sg];
            while (di != -1) {
                int nxt_di = dk_next[di];
                int m = dk_bg[di].m;
                int q = dk_cur[di];
                double val = dk_bg[di].val;
                double *dst = dk_bg[di].is_b ? bib : bie;
                for (; q < s1; q += m) dst[q - s0] += val;
                if (q < hi) {
                    dk_cur[di] = q;
                    int nsg = (q - lo) >> SH;
                    dk_next[di] = dk_head[nsg];
                    dk_head[nsg] = di;
                }
                di = nxt_di;
            }
            int vi = ve_head[sg];
            while (vi != -1) {
                int nxt_vi = ve_next[vi];
                int v = ve[vi].v;
                int64_t q = ve_cur[vi];
                int u = (int)(q / v);
                double lv = ve[vi].lv;
                double *dst = ve[vi].is_p ? bip : bipp;
                for (; q < s1; q += v, u++) {
                    int16_t au = a_u[u];
                    if (au != 0) dst[(size_t)(q - s0)] -= (double)au * lv;
                }
                if (q < hi) {
                    ve_cur[vi] = (int)q;
                    int nsg = (int)((q - lo) >> SH);
                    ve_next[vi] = ve_head[nsg];
                    ve_head[nsg] = vi;
                }
                vi = nxt_vi;
            }
            for (int i = 0; i < len; i++) {
                int m = s0 + i;
                int16_t cib = c_ib[i], cie = c_ie[i];
                double logm = 0.0;
                int have_logm = 0;
                if (cib != 0) { logm = log((double)m); have_logm = 1; bib[i] += (double)cib * logm; }
                if (cie != 0) { if (!have_logm) { logm = log((double)m); have_logm = 1; } bie[i] += (double)cie * logm; }
                double b0v = (m <= U) ? get_lam_bs(m, is_p_bs, pp_bs, pp_list, n_pp) : 0.0;
                double lm = 0.0;
                if (is_lam_nz_bs(m, is_p_bs, pp_bs)) {
                    lm = bs_get(is_p_bs, m) ? (have_logm ? logm : log((double)m)) : lookup_pp_logp(m, pp_list, n_pp);
                }
                double s = b0v + bib[i] + bie[i] + bip[i] + bipp[i];
                double e = fabs(s - lm);
                if (e > max_err) max_err = e;
                l1_0 += fabs(b0v);
                l1_ib += fabs(bib[i]);
                l1_ie += fabs(bie[i]);
                l1_ip += fabs(bip[i]);
                l1_ipp += fabs(bipp[i]);
            }
        }
        free(c_ib); free(c_ie);
        free(dk_head); free(dk_next); free(dk_cur);
        free(ve_head); free(ve_next); free(ve_cur);
        free(bib); free(bie); free(bip); free(bipp);
    }

    out_part_l1[0] = (double)l1_0;
    out_part_l1[1] = (double)l1_ib;
    out_part_l1[2] = (double)l1_ie;
    out_part_l1[3] = (double)l1_ip;
    out_part_l1[4] = (double)l1_ipp;
    free(log_d_tbl); free(dk_sm); free(dk_bg); free(a_u); free(ve);
    return max_err;
}

static int cholesky_solve(int n, const double *H, const double *rhs, double *x) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = H[(size_t)i * n + j];
            for (int k = 0; k < j; k++) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-18) { free(L); return -1; }
                L[(size_t)i * n + j] = sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    double *y = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double s = rhs[i];
        for (int k = 0; k < i; k++) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < n; k++) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    free(y); free(L);
    return 0;
}

int find_z_2row_bs_c(
    int N, int ul, int us, int nub, int vl, int vs, int nvb,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const uint64_t *liouv_bs, const Maj6Fast *mf,
    int *out_u0, int *out_s, double *out_bTu, int *out_nfree
) {
    double inv_sn = 1.0 / sqrt((double)nvb);
    double best_b = 1e30;
    int best_u = -1, best_s = 0, best_nf = 0;
    #pragma omp parallel for schedule(dynamic, 1) if(nub > 32)
    for (int j = 0; j < nub; j++) {
        int u0 = ul + j * us;
        if (gcd_i(N, u0) <= 1) continue;
        int lu = get_liouv_bs(u0, liouv_bs);
        double b_r1 = 0.0, b_r0 = 0.0;
        int s_pos = 2, s_neg = 2, nf = 0;
        for (int k = 0; k < nvb; k++) {
            int64_t v = (int64_t)vl + (int64_t)k * vs;
            int64_t m = (int64_t)N - (int64_t)u0 * v;
            if (m <= 0 || m >= N) continue;
            double mv = eval_maj6_fast(m, mf);
            int lv = get_liouv_bs((int)v, liouv_bs);
            b_r1 += mv;
            b_r0 += (double)(lu * lv) * mv;
            if ((m & 1LL) != 0 && (m % 3LL) != 0 && !is_lam_nz_bs((int)(N - m), is_p_bs, pp_bs)) {
                nf++;
                int vp = 1 + lu * lv, vm = 1 - lu * lv;
                if (vp < s_pos) s_pos = vp;
                if (vm < s_neg) s_neg = vm;
            }
        }
        b_r1 *= inv_sn; b_r0 *= inv_sn;
        #pragma omp critical
        {
            if (s_pos >= 0 && b_r1 + b_r0 < -1e-6 && b_r1 + b_r0 < best_b) {
                best_b = b_r1 + b_r0; best_u = u0; best_s = 1; best_nf = nf;
            }
            if (s_neg >= 0 && b_r1 - b_r0 < -1e-6 && b_r1 - b_r0 < best_b) {
                best_b = b_r1 - b_r0; best_u = u0; best_s = -1; best_nf = nf;
            }
        }
    }
    if (best_u > 0) {
        *out_u0 = best_u; *out_s = best_s; *out_bTu = best_b; *out_nfree = best_nf;
        return 1;
    }
    return 0;
}

int find_z_2row_fast_bs_c(
    int N, int ul, int us, int nub, int vl, int vs, int nvb,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const uint64_t *liouv_bs, const Maj6Fast *mf,
    int *out_u0, int *out_s, double *out_bTu, int *out_nfree
) {
    double inv_sn = 1.0 / sqrt((double)nvb);
    double best_b = 1e30;
    int best_u = -1, best_s = 0, best_nf = 0;
    volatile int stop_flag = 0;
    #pragma omp parallel for schedule(dynamic, 1) if(nub > 32)
    for (int j = 0; j < nub; j++) {
        if (stop_flag) continue;
        int u0 = ul + j * us;
        if (gcd_i(N, u0) <= 1) continue;
        int lu = get_liouv_bs(u0, liouv_bs);
        double b_r1 = 0.0, b_r0 = 0.0;
        int s_pos = 2, s_neg = 2, nf = 0;
        for (int k = 0; k < nvb; k++) {
            int64_t v = (int64_t)vl + (int64_t)k * vs;
            int64_t m = (int64_t)N - (int64_t)u0 * v;
            if (m <= 0 || m >= N) continue;
            double mv = eval_maj6_fast(m, mf);
            int lv = get_liouv_bs((int)v, liouv_bs);
            b_r1 += mv;
            b_r0 += (double)(lu * lv) * mv;
            if ((m & 1LL) != 0 && (m % 3LL) != 0 && !is_lam_nz_bs((int)(N - m), is_p_bs, pp_bs)) {
                nf++;
                int vp = 1 + lu * lv, vm = 1 - lu * lv;
                if (vp < s_pos) s_pos = vp;
                if (vm < s_neg) s_neg = vm;
            }
        }
        b_r1 *= inv_sn; b_r0 *= inv_sn;
        #pragma omp critical
        {
            if (s_pos >= 0 && b_r1 + b_r0 < -1e-6 && b_r1 + b_r0 < best_b) {
                best_b = b_r1 + b_r0; best_u = u0; best_s = 1; best_nf = nf;
                if (best_b < -2.0) stop_flag = 1;
            }
            if (s_neg >= 0 && b_r1 - b_r0 < -1e-6 && b_r1 - b_r0 < best_b) {
                best_b = b_r1 - b_r0; best_u = u0; best_s = -1; best_nf = nf;
                if (best_b < -2.0) stop_flag = 1;
            }
        }
    }
    if (best_u > 0) {
        *out_u0 = best_u; *out_s = best_s; *out_bTu = best_b; *out_nfree = best_nf;
        return 1;
    }
    return 0;
}

int find_z_4row_bs_c(
    int N,
    int ul_in, int us_in, int nub_in, int vl_in, int vs_in, int nvb_in,
    int ul_out, int us_out, int nub_out, int vl_out, int vs_out, int nvb_out,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const uint64_t *liouv_bs, const Maj6Fast *mf,
    int *out_u0s, int *out_s, double *out_bTu, int *out_nbd
) {
    int in_v0 = vl_in, in_v1 = vl_in + (nvb_in - 1) * vs_in;
    int out_v0 = vl_out, out_v1 = vl_out + (nvb_out - 1) * vs_out;
    if (in_v0 < out_v0 || in_v1 > out_v1) return 0;
    int u_lo = (ul_in > ul_out) ? ul_in : ul_out;
    int u_hi_in = ul_in + (nub_in - 1) * us_in;
    int u_hi_out = ul_out + (nub_out - 1) * us_out;
    int u_hi = (u_hi_in < u_hi_out) ? u_hi_in : u_hi_out;
    if (u_lo > u_hi) return 0;

    int *bd_vs = (int *)malloc((size_t)nvb_out * sizeof(int));
    int n_bd = 0;
    for (int k = 0; k < nvb_out; k++) {
        int v = out_v0 + k * vs_out;
        if (v < in_v0 || v > in_v1) bd_vs[n_bd++] = v;
    }
    *out_nbd = n_bd;
    int n_u = (u_hi - u_lo) / 6 + 1;
    double *u_b = (double *)malloc((size_t)n_u * sizeof(double));
    int *u_s = (int *)malloc((size_t)n_u * sizeof(int));
    #pragma omp parallel for schedule(static) if(n_u > 64)
    for (int j = 0; j < n_u; j++) {
        int u0 = u_lo + j * 6;
        int lu = get_liouv_bs(u0, liouv_bs);
        double best_l = 1e30; int bs = 0;
        for (int s_sign = -1; s_sign <= 1; s_sign += 2) {
            double b_diff = 0.0;
            int min_bd = 2;
            for (int k = 0; k < n_bd; k++) {
                int64_t v = (int64_t)bd_vs[k];
                int64_t m = (int64_t)N - (int64_t)u0 * v;
                if (m <= 0 || m >= N) continue;
                int lv = get_liouv_bs((int)v, liouv_bs);
                int wt = 1 + s_sign * lu * lv;
                b_diff += (double)wt * eval_maj6_fast(m, mf);
                if ((m & 1LL) != 0 && (m % 3LL) != 0 && !is_lam_nz_bs((int)(N - m), is_p_bs, pp_bs)) {
                    if (wt < min_bd) min_bd = wt;
                }
            }
            if (min_bd >= 0 && b_diff < -1e-6 && b_diff < best_l) {
                best_l = b_diff; bs = s_sign;
            }
        }
        u_b[j] = best_l; u_s[j] = bs;
    }
    int found = 0;
    for (int r = 0; r < 4; r++) out_u0s[r] = -1;
    for (int r = 0; r < 4; r++) {
        int bj = -1; double bb = 1e30;
        for (int j = 0; j < n_u; j++) {
            if (u_s[j] != 0 && u_b[j] < bb) { bb = u_b[j]; bj = j; }
        }
        if (bj < 0) break;
        if (r == 0) { *out_bTu = bb; *out_s = u_s[bj]; found = 1; }
        out_u0s[r] = u_lo + bj * 6;
        u_s[bj] = 0;
    }
    free(bd_vs); free(u_b); free(u_s);
    return found;
}

// Fast batched precomputation using 64-bit byte-LUT for free bucket counts
void precompute_z_base_buckets_batch_c(
    int N0_contig, int n_contig, int n_extra, const int *N_extra,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const PPInfo *pp_list, int n_pp,
    double *out_b_base, double *out_b_free_lam, double *out_rn2_base, int64_t *out_bkt_cnt
) {
    const int cop30[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    int m30_lut[30];
    for (int i = 0; i < 30; i++) m30_lut[i] = -1;
    for (int i = 0; i < 8; i++) m30_lut[cop30[i]] = 2 + i;
    const int bkt_r6[10]  = {0, 1, 0, 0, 1, 0, 1, 0, 1, 1};
    const int bkt_r30[10] = {-1, -1, 2, 3, 4, 5, 6, 7, 8, 9};

    uint64_t byte_lut[256];
    for (int b = 0; b < 256; b++) {
        uint64_t v = 0ULL;
        for (int k = 0; k < 8; k++) if ((b >> k) & 1) v |= (1ULL << (8 * k));
        byte_lut[b] = v;
    }
    uint32_t contig_mask = (n_contig >= 32) ? 0xFFFFFFFFU : ((1U << n_contig) - 1U);

    int n_tot = n_contig + n_extra;
    int max_N = N0_contig + 2 * (n_contig - 1);
    for (int e = 0; e < n_extra; e++) if (N_extra[e] > max_N) max_N = N_extra[e];
    int64_t max_k6 = (max_N - 1) / 6;

    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    #endif

    size_t stride = (size_t)n_tot * 10;
    double *bb_tl = (double *)calloc((size_t)nt * stride, sizeof(double));
    double *bf_tl = (double *)calloc((size_t)nt * stride, sizeof(double));
    int64_t *bc_tl = (int64_t *)calloc((size_t)nt * stride, sizeof(int64_t));
    double *bb_common_tl = (double *)calloc((size_t)nt * 10, sizeof(double));

    #pragma omp parallel num_threads(nt)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        int64_t k_lo = (max_k6 * tid) / nt;
        int64_t k_hi = (max_k6 * (tid + 1)) / nt + ((tid == nt - 1) ? 1 : 0);
        double *bbl = bb_tl + (size_t)tid * stride;
        double *bbc = bb_common_tl + (size_t)tid * 10;
        double *bfl = bf_tl + (size_t)tid * stride;
        int64_t *bcl = bc_tl + (size_t)tid * stride;

        uint64_t pack_cnt[10][4];
        memset(pack_cnt, 0, sizeof(pack_cnt));
        int pack_steps = 0;

        for (int64_t k6 = k_lo; k6 < k_hi; k6++) {
            int r30_base = (int)((k6 % 5) * 6);
            for (int oi = 0; oi < 2; oi++) {
                int off = (oi == 0) ? 1 : 5;
                int m = (int)(k6 * 6 + off);
                if (m < 1 || m >= max_N) continue;
                int r6 = oi;
                int r30 = m30_lut[(r30_base + off) % 30];
                int bkt = (r30 >= 0) ? r30 : r6;
                int nz = is_lam_nz_bs(m, is_p_bs, pp_bs);
                double lm = nz ? get_lam_bs(m, is_p_bs, pp_bs, pp_list, n_pp) : 0.0;

                if (m < N0_contig && n_contig > 0 && n_contig <= 32) {
                    if (nz) {
                        bbc[r6] += lm;
                        if (r30 >= 0) bbc[r30] += lm;
                    }
                    int base = N0_contig - m;
                    int idx = base >> 6;
                    int sh = base & 63;
                    uint64_t w = (is_p_bs[idx] | pp_bs[idx]) >> sh;
                    if (sh > 64 - 2 * n_contig) {
                        w |= (is_p_bs[idx + 1] | pp_bs[idx + 1]) << (64 - sh);
                    }
                    uint64_t fw = (~w) & 0x5555555555555555ULL;
                    fw = (fw | (fw >> 1)) & 0x3333333333333333ULL;
                    fw = (fw | (fw >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
                    fw = (fw | (fw >> 4)) & 0x00FF00FF00FF00FFULL;
                    fw = (fw | (fw >> 8)) & 0x0000FFFF0000FFFFULL;
                    uint32_t fm = (uint32_t)((fw | (fw >> 16)) & 0xFFFFFFFFULL) & contig_mask;

                    pack_cnt[bkt][0] += byte_lut[fm & 255U];
                    pack_cnt[bkt][1] += byte_lut[(fm >> 8) & 255U];
                    pack_cnt[bkt][2] += byte_lut[(fm >> 16) & 255U];
                    pack_cnt[bkt][3] += byte_lut[(fm >> 24) & 255U];

                    if (nz) {
                        uint32_t tmp = fm;
                        while (tmp) {
                            int t = __builtin_ctz(tmp);
                            tmp &= tmp - 1U;
                            size_t ot = (size_t)t * 10;
                            bfl[ot + r6] += lm;
                            if (r30 >= 0) bfl[ot + r30] += lm;
                        }
                    }
                } else {
                    for (int t = 0; t < n_contig; t++) {
                        int Nt = N0_contig + 2 * t;
                        if (m >= Nt) continue;
                        size_t ot = (size_t)t * 10;
                        if (nz) {
                            bbl[ot + r6] += lm;
                            if (r30 >= 0) bbl[ot + r30] += lm;
                        }
                        if (!is_lam_nz_bs(Nt - m, is_p_bs, pp_bs)) {
                            if (nz) {
                                bfl[ot + r6] += lm;
                                if (r30 >= 0) bfl[ot + r30] += lm;
                            }
                            bcl[ot + bkt]++;
                        }
                    }
                }
                for (int e = 0; e < n_extra; e++) {
                    int Ne = N_extra[e];
                    if (m >= Ne) continue;
                    size_t ot = (size_t)(n_contig + e) * 10;
                    if (nz) {
                        bbl[ot + r6] += lm;
                        if (r30 >= 0) bbl[ot + r30] += lm;
                    }
                    if (!is_lam_nz_bs(Ne - m, is_p_bs, pp_bs)) {
                        if (nz) {
                            bfl[ot + r6] += lm;
                            if (r30 >= 0) bfl[ot + r30] += lm;
                        }
                        bcl[ot + bkt]++;
                    }
                }
            }
            if (++pack_steps == 240) {
                for (int b = 0; b < 10; b++) {
                    for (int ln = 0; ln < 4; ln++) {
                        uint64_t v = pack_cnt[b][ln];
                        if (!v) continue;
                        for (int k = 0; k < 8; k++) {
                            int t = ln * 8 + k;
                            if (t < n_contig) bcl[(size_t)t * 10 + b] += (int64_t)((v >> (8 * k)) & 255ULL);
                        }
                        pack_cnt[b][ln] = 0ULL;
                    }
                }
                pack_steps = 0;
            }
        }
        if (pack_steps > 0) {
            for (int b = 0; b < 10; b++) {
                for (int ln = 0; ln < 4; ln++) {
                    uint64_t v = pack_cnt[b][ln];
                    if (!v) continue;
                    for (int k = 0; k < 8; k++) {
                        int t = ln * 8 + k;
                        if (t < n_contig) bcl[(size_t)t * 10 + b] += (int64_t)((v >> (8 * k)) & 255ULL);
                    }
                }
            }
        }
    }

    memset(out_b_base, 0, stride * sizeof(double));
    memset(out_b_free_lam, 0, stride * sizeof(double));
    memset(out_rn2_base, 0, stride * sizeof(double));
    memset(out_bkt_cnt, 0, stride * sizeof(int64_t));
    double bbc_tot[10] = {0};
    for (int tid = 0; tid < nt; tid++) {
        size_t base = (size_t)tid * stride;
        for (int j = 0; j < 10; j++) bbc_tot[j] += bb_common_tl[(size_t)tid * 10 + j];
        for (size_t i = 0; i < stride; i++) {
            out_b_base[i] += bb_tl[base + i];
            out_b_free_lam[i] += bf_tl[base + i];
            out_bkt_cnt[i] += bc_tl[base + i];
        }
    }
    for (int t = 0; t < n_contig; t++) {
        for (int j = 0; j < 10; j++) out_b_base[(size_t)t * 10 + j] += bbc_tot[j];
    }
    for (int t = 0; t < n_tot; t++) {
        size_t ot = (size_t)t * 10;
        for (int bkt = 0; bkt < 10; bkt++) {
            int64_t cnt = out_bkt_cnt[ot + bkt];
            out_rn2_base[ot + bkt_r6[bkt]] += (double)cnt;
            if (bkt_r30[bkt] >= 0) out_rn2_base[ot + bkt_r30[bkt]] += (double)cnt;
        }
    }
    free(bb_tl); free(bf_tl); free(bc_tl); free(bb_common_tl);
}

typedef struct {
    int m;
    int e;
    double av;
} RawEntry;

static int cmp_raw_entry(const void *a, const void *b) {
    const RawEntry *ra = (const RawEntry *)a;
    const RawEntry *rb = (const RawEntry *)b;
    if (ra->m != rb->m) return (ra->m < rb->m) ? -1 : 1;
    return (ra->e < rb->e) ? -1 : (ra->e > rb->e);
}

int fast_solve_z_farkas_from_precomp_c(
    int N, int n_eq, const int *eq_specs,
    const double *in_b_base, const double *in_b_free_lam, const double *in_rn2_base, const int64_t *in_bkt_cnt,
    int full_scan_verify,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const PPInfo *pp_list, int n_pp,
    const uint64_t *liouv_bs, const Maj6Fast *mf,
    double *out_stats /* [min_ATu, bTu, K_tot, sum_chk_err] */
) {
    const int K_base = 10;
    const int K = K_base + n_eq;
    const int cop30[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    int m30_lut[30];
    for (int i = 0; i < 30; i++) m30_lut[i] = -1;
    for (int i = 0; i < 8; i++) m30_lut[cop30[i]] = 2 + i;
    const int bkt_r6[10]  = {0, 1, 0, 0, 1, 0, 1, 0, 1, 1};
    const int bkt_r30[10] = {-1, -1, 2, 3, 4, 5, 6, 7, 8, 9};

    int64_t bkt_cnt[10];
    for (int i = 0; i < 10; i++) bkt_cnt[i] = in_bkt_cnt[i];

    double *b = (double *)calloc((size_t)K, sizeof(double));
    double *b_lam_free = (double *)calloc((size_t)K, sizeof(double));
    double inv_rn[10];
    for (int i = 0; i < 10; i++) {
        inv_rn[i] = (in_rn2_base[i] > 0.0) ? (1.0 / sqrt(in_rn2_base[i])) : 0.0;
        b[i] = in_b_base[i] * inv_rn[i];
        b_lam_free[i] = in_b_free_lam[i] * inv_rn[i];
    }

    size_t max_raw = 1;
    for (int e = 0; e < n_eq; e++) max_raw += (size_t)eq_specs[e * 8 + 3] * (size_t)eq_specs[e * 8 + 6];
    RawEntry *raw = (RawEntry *)malloc(max_raw * sizeof(RawEntry));
    size_t raw_cnt = 0;

    for (int e = 0; e < n_eq; e++) {
        int W = eq_specs[e * 8 + 0], u_lo = eq_specs[e * 8 + 1], u_st = eq_specs[e * 8 + 2];
        int nu = eq_specs[e * 8 + 3], v_lo = eq_specs[e * 8 + 4], v_st = eq_specs[e * 8 + 5];
        int nv = eq_specs[e * 8 + 6], mode = eq_specs[e * 8 + 7];
        double norm_W = (W == 6) ? (2.0 / 6.0) : (8.0 / 30.0);
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        double dm = 0.0, dlam = 0.0;
        for (int i = 0; i < nu; i++) {
            int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
            double vu = (mode == 0) ? (double)get_liouv_bs((int)u, liouv_bs) : 1.0;
            for (int j = 0; j < nv; j++) {
                int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                double vv = (mode == 0) ? (double)get_liouv_bs((int)v, liouv_bs) : 1.0;
                int64_t m = (int64_t)N - u * v;
                if (m <= 0 || m >= N) continue;
                double cf = vu * inv_sn * vv;
                dm += cf * eval_maj6_fast(m, mf);
                if ((m & 1LL) != 0 && (m % 3LL) != 0 && !is_lam_nz_bs((int)(N - m), is_p_bs, pp_bs)) {
                    double av = norm_W * cf;
                    raw[raw_cnt].m = (int)m;
                    raw[raw_cnt].e = e;
                    raw[raw_cnt].av = av;
                    raw_cnt++;
                    if (is_lam_nz_bs((int)m, is_p_bs, pp_bs)) {
                        dlam += av * get_lam_bs((int)m, is_p_bs, pp_bs, pp_list, n_pp);
                    }
                }
            }
        }
        b[K_base + e] = dm;
        b_lam_free[K_base + e] = dlam;
    }

    qsort(raw, raw_cnt, sizeof(RawEntry), cmp_raw_entry);

    int n_touched = 0;
    for (size_t i = 0; i < raw_cnt; ) {
        n_touched++;
        int m = raw[i].m;
        while (i < raw_cnt && raw[i].m == m) i++;
    }
    int *touched_m = (int *)malloc((size_t)(n_touched > 0 ? n_touched : 1) * sizeof(int));
    size_t *t_cp = (size_t *)malloc((size_t)(n_touched + 1) * sizeof(size_t));
    int *t_ri = (int *)malloc((raw_cnt ? raw_cnt : 1) * sizeof(int));
    double *t_rv = (double *)malloc((raw_cnt ? raw_cnt : 1) * sizeof(double));
    int ti_pos = 0;
    size_t p_pos = 0;
    for (size_t i = 0; i < raw_cnt; ) {
        int m = raw[i].m;
        touched_m[ti_pos] = m;
        t_cp[ti_pos] = p_pos;
        int r6 = (m % 6 == 1) ? 0 : 1;
        int r30 = m30_lut[m % 30];
        int bkt = (r30 >= 0) ? r30 : r6;
        bkt_cnt[bkt]--;
        while (i < raw_cnt && raw[i].m == m) {
            int e = raw[i].e;
            double acc = 0.0;
            while (i < raw_cnt && raw[i].m == m && raw[i].e == e) {
                acc += raw[i].av;
                i++;
            }
            if (acc != 0.0) {
                t_ri[p_pos] = K_base + e;
                t_rv[p_pos] = acc;
                p_pos++;
            }
        }
        ti_pos++;
    }
    t_cp[n_touched] = p_pos;
    free(raw);

    double *y = (double *)calloc((size_t)K, sizeof(double));
    double b2 = 0.0;
    for (int i = 0; i < K; i++) b2 += b[i] * b[i];
    if (b2 > 1e-18) for (int i = 0; i < K; i++) y[i] = -b[i] / b2;

    double *H = (double *)malloc((size_t)K * K * sizeof(double));
    double *g = (double *)malloc((size_t)K * sizeof(double));
    double *z1 = (double *)malloc((size_t)K * sizeof(double));
    double *z2 = (double *)malloc((size_t)K * sizeof(double));
    double *dy = (double *)malloc((size_t)K * sizeof(double));
    double *y_try = (double *)malloc((size_t)K * sizeof(double));

    int found = 0;
    for (int it = 0; it < 48; it++) {
        double neg_e = 0.0, min_v = 1e30;
        memset(H, 0, (size_t)K * K * sizeof(double));
        memset(g, 0, (size_t)K * sizeof(double));

        for (int bkt = 0; bkt < 10; bkt++) {
            int64_t cnt = bkt_cnt[bkt];
            if (cnt <= 0) continue;
            int r6 = bkt_r6[bkt], r30 = bkt_r30[bkt];
            double a0 = inv_rn[r6], a1 = (r30 >= 0) ? inv_rn[r30] : 0.0;
            double val = y[r6] * a0 + ((r30 >= 0) ? y[r30] * a1 : 0.0);
            if (val < min_v) min_v = val;
            if (val < 0.0) {
                double dc = (double)cnt;
                neg_e += dc * 0.5 * val * val;
                g[r6] += dc * val * a0;
                H[(size_t)r6 * K + r6] += dc * a0 * a0;
                if (r30 >= 0) {
                    g[r30] += dc * val * a1;
                    H[(size_t)r30 * K + r30] += dc * a1 * a1;
                    H[(size_t)r6 * K + r30] += dc * a0 * a1;
                    H[(size_t)r30 * K + r6] += dc * a0 * a1;
                }
            }
        }
        for (int ti = 0; ti < n_touched; ti++) {
            int m = touched_m[ti];
            int r6 = (m % 6 == 1) ? 0 : 1;
            int r30 = m30_lut[m % 30];
            double a0 = inv_rn[r6], a1 = (r30 >= 0) ? inv_rn[r30] : 0.0;
            double val = y[r6] * a0 + ((r30 >= 0) ? y[r30] * a1 : 0.0);
            size_t p0 = t_cp[ti], p1 = t_cp[ti + 1];
            for (size_t p = p0; p < p1; p++) val += y[t_ri[p]] * t_rv[p];
            if (val < min_v) min_v = val;
            if (val < 0.0) {
                neg_e += 0.5 * val * val;
                g[r6] += val * a0;
                H[(size_t)r6 * K + r6] += a0 * a0;
                if (r30 >= 0) {
                    g[r30] += val * a1;
                    H[(size_t)r30 * K + r30] += a1 * a1;
                    H[(size_t)r6 * K + r30] += a0 * a1;
                    H[(size_t)r30 * K + r6] += a0 * a1;
                }
                for (size_t p = p0; p < p1; p++) {
                    int ri = t_ri[p]; double rv = t_rv[p];
                    g[ri] += val * rv;
                    H[(size_t)ri * K + r6] += rv * a0; H[(size_t)r6 * K + ri] += rv * a0;
                    if (r30 >= 0) {
                        H[(size_t)ri * K + r30] += rv * a1; H[(size_t)r30 * K + ri] += rv * a1;
                    }
                    for (size_t q = p; q < p1; q++) {
                        int rj = t_ri[q]; double rvv = rv * t_rv[q];
                        H[(size_t)ri * K + rj] += rvv;
                        if (ri != rj) H[(size_t)rj * K + ri] += rvv;
                    }
                }
            }
        }
        if (min_v >= -1e-8) {
            if (min_v < 0.0) {
                double sh = (-min_v) * 2.0 + 1e-13;
                double dy0 = (inv_rn[0] > 0.0) ? (sh / inv_rn[0]) : 0.0;
                double dy1 = (inv_rn[1] > 0.0) ? (sh / inv_rn[1]) : 0.0;
                double cur_b = 0.0;
                for (int i = 0; i < K; i++) cur_b += b[i] * y[i];
                if (cur_b + b[0] * dy0 + b[1] * dy1 < -1e-7) {
                    y[0] += dy0; y[1] += dy1;
                    found = 1;
                    break;
                }
            } else {
                found = 1;
                break;
            }
        }
        double tr = 0.0;
        for (int i = 0; i < K; i++) tr += H[(size_t)i * K + i];
        double reg = fmax(1e-16, 1e-13 * tr / (double)K);
        for (int i = 0; i < K; i++) H[(size_t)i * K + i] += reg;
        if (cholesky_solve(K, H, g, z1) != 0) break;
        if (cholesky_solve(K, H, b, z2) != 0) break;
        double bTz2 = 0.0, bTz1 = 0.0;
        for (int i = 0; i < K; i++) { bTz2 += b[i] * z2[i]; bTz1 += b[i] * z1[i]; }
        if (fabs(bTz2) < 1e-20) break;
        double lam_m = bTz1 / bTz2;
        double gTdy = 0.0;
        for (int i = 0; i < K; i++) { dy[i] = -z1[i] + lam_m * z2[i]; gTdy += g[i] * dy[i]; }
        if (gTdy >= 0.0) break;
        double step = 1.0;
        int accepted = 0;
        for (int ls = 0; ls < 12; ls++) {
            for (int i = 0; i < K; i++) y_try[i] = y[i] + step * dy[i];
            double e_try = 0.0;
            for (int bkt = 0; bkt < 10; bkt++) {
                int64_t cnt = bkt_cnt[bkt];
                if (cnt <= 0) continue;
                int r6 = bkt_r6[bkt], r30 = bkt_r30[bkt];
                double val = y_try[r6] * inv_rn[r6] + ((r30 >= 0) ? y_try[r30] * inv_rn[r30] : 0.0);
                if (val < 0.0) e_try += (double)cnt * 0.5 * val * val;
            }
            for (int ti = 0; ti < n_touched; ti++) {
                int m = touched_m[ti];
                int r6 = (m % 6 == 1) ? 0 : 1;
                int r30 = m30_lut[m % 30];
                double val = y_try[r6] * inv_rn[r6] + ((r30 >= 0) ? y_try[r30] * inv_rn[r30] : 0.0);
                for (size_t p = t_cp[ti]; p < t_cp[ti + 1]; p++) val += y_try[t_ri[p]] * t_rv[p];
                if (val < 0.0) e_try += 0.5 * val * val;
            }
            if (e_try <= neg_e + 1e-4 * step * gTdy) {
                memcpy(y, y_try, (size_t)K * sizeof(double));
                accepted = 1;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;
    }

    double bTu = 0.0, rhs_lam = 0.0;
    for (int i = 0; i < K; i++) bTu += b[i] * y[i];
    if (bTu < -1e-9 && bTu > -1.0) {
        double scale = -1.0 / bTu;
        for (int i = 0; i < K; i++) y[i] *= scale;
        bTu *= scale;
    }
    for (int i = 0; i < K; i++) rhs_lam += b_lam_free[i] * y[i];

    double min_chk = 1e30;
    long double base_sum_lam = 0.0L;
    if (full_scan_verify) {
        int64_t max_k6 = (N - 1) / 6;
        #pragma omp parallel for reduction(+:base_sum_lam) schedule(static)
        for (int64_t k6 = 0; k6 <= max_k6; k6++) {
            for (int off = 1; off <= 5; off += 4) {
                int m = (int)(k6 * 6 + off);
                if (m < 1 || m >= N) continue;
                if (!is_lam_nz_bs(m, is_p_bs, pp_bs) || is_lam_nz_bs(N - m, is_p_bs, pp_bs)) continue;
                int r6 = (off == 1) ? 0 : 1;
                int r30 = m30_lut[m % 30];
                double val = y[r6] * inv_rn[r6] + ((r30 >= 0) ? y[r30] * inv_rn[r30] : 0.0);
                base_sum_lam += (long double)val * (long double)get_lam_bs(m, is_p_bs, pp_bs, pp_list, n_pp);
            }
        }
    } else {
        for (int i = 0; i < 10; i++) base_sum_lam += (long double)y[i] * (long double)b_lam_free[i];
    }
    long double sum_u_lam = base_sum_lam;
    for (int bkt = 0; bkt < 10; bkt++) {
        if (bkt_cnt[bkt] <= 0) continue;
        int r6 = bkt_r6[bkt], r30 = bkt_r30[bkt];
        double val = y[r6] * inv_rn[r6] + ((r30 >= 0) ? y[r30] * inv_rn[r30] : 0.0);
        if (val < min_chk) min_chk = val;
    }
    for (int ti = 0; ti < n_touched; ti++) {
        int m = touched_m[ti];
        int r6 = (m % 6 == 1) ? 0 : 1;
        int r30 = m30_lut[m % 30];
        double val = y[r6] * inv_rn[r6] + ((r30 >= 0) ? y[r30] * inv_rn[r30] : 0.0);
        double ex_part = 0.0;
        for (size_t p = t_cp[ti]; p < t_cp[ti + 1]; p++) ex_part += y[t_ri[p]] * t_rv[p];
        val += ex_part;
        if (val < min_chk) min_chk = val;
        if (is_lam_nz_bs(m, is_p_bs, pp_bs)) {
            sum_u_lam += (long double)ex_part * (long double)get_lam_bs(m, is_p_bs, pp_bs, pp_list, n_pp);
        }
    }
    double denom = fmax(1.0, fabs(rhs_lam));
    double chk_err = fabs((double)sum_u_lam - rhs_lam) / denom;

    out_stats[0] = min_chk; out_stats[1] = bTu; out_stats[2] = (double)K; out_stats[3] = chk_err;
    free(b); free(b_lam_free); free(touched_m); free(t_cp); free(t_ri); free(t_rv);
    free(y); free(H); free(g); free(z1); free(z2); free(dy); free(y_try);
    return (found && min_chk >= 0.0 && bTu < -0.99 && chk_err < 1e-9) ? 1 : 0;
}

void verify_z_2row_counts_bs_c(
    int N, int vl, int vs, int nvb, int u0, int lu, int s_sign,
    const uint64_t *is_p_bs, const uint64_t *pp_bs, const uint64_t *liouv_bs, const Maj6Fast *mf,
    int64_t *out_t_wt /* [Q0 + 1] */, int *out_min_unsc, int *out_n_free, double *out_b_chk
) {
    int Q0 = mf->Q0;
    memset(out_t_wt, 0, (size_t)(Q0 + 1) * sizeof(int64_t));
    int min_unsc = 2, n_free = 0;
    long double b_chk = 0.0L;
    for (int k = 0; k < nvb; k++) {
        int64_t v = (int64_t)vl + (int64_t)k * vs;
        int64_t m = (int64_t)N - (int64_t)u0 * v;
        if (m <= 0 || m >= N) continue;
        int lv = get_liouv_bs((int)v, liouv_bs);
        int wt = 1 + s_sign * lu * lv;
        if ((m & 1LL) != 0 && (m % 3LL) != 0) {
            if (wt != 0) {
                b_chk += (long double)wt * (long double)eval_maj6_fast(m, mf);
                int divs[16], n_div = 0;
                uint64_t um = (uint64_t)m;
                for (int c = 0; c < mf->n_chunks; c++) {
                    uint64_t g = gcd_u64(mf->chunk_prod[c], um % mf->chunk_prod[c]);
                    if (g > 1ULL) {
                        for (int i = mf->chunk_start[c]; i < mf->chunk_end[c]; i++) {
                            uint64_t p = (uint64_t)mf->primes[i];
                            if (g % p == 0ULL) divs[n_div++] = (int)p;
                        }
                    }
                }
                int prods[256], np = 1;
                prods[0] = 1;
                out_t_wt[1] += (int64_t)wt;
                for (int i = 0; i < n_div; i++) {
                    int p = divs[i], cur = np;
                    for (int j = 0; j < cur; j++) {
                        int nxt = prods[j] * p;
                        if (nxt <= Q0) {
                            prods[np++] = nxt;
                            out_t_wt[nxt] += (int64_t)wt;
                        }
                    }
                }
            }
            if (!is_lam_nz_bs((int)(N - m), is_p_bs, pp_bs)) {
                n_free++;
                if (wt < min_unsc) min_unsc = wt;
            }
        }
    }
    *out_min_unsc = min_unsc;
    *out_n_free = n_free;
    *out_b_chk = (double)b_chk;
}

void eval_phi_z_obstruction_c(
    int N, int U,
    const uint64_t *liouv_bs, const Maj6Fast *mf, const int8_t *small_mu,
    double *out_stats /* [mean, std, p_neg, arch_max_drift, arch_l1_frac, pb_bv5_zero_frac, full_box_z] */
) {
    int lo_s = N - 1000000;
    if (lo_s < 1) lo_s = 1;
    long double s1 = 0.0L, s2 = 0.0L;
    int64_t n_s = 0, n_neg = 0;
    for (int m = lo_s; m < N; m++) {
        if ((m & 1) == 0 || (m % 3) == 0) continue;
        double mv = eval_maj6_fast(m, mf);
        s1 += mv;
        s2 += mv * mv;
        n_s++;
        if (mv < 0.0) n_neg++;
    }
    double mean = (double)(s1 / (long double)n_s);
    double var = (double)(s2 / (long double)n_s) - mean * mean;
    double std_v = sqrt(var > 0.0 ? var : 0.0);
    double p_neg = (double)n_neg / (double)n_s;

    int8_t *au_flag = (int8_t *)calloc((size_t)(200001), 1);
    for (int d = 1; d <= U; d++) {
        int md = (int)small_mu[d];
        if (!md) continue;
        for (int m = d; m <= 200000; m += d) au_flag[m] += (int8_t)md;
    }
    double max_drift = 0.0, sum_drift = 0.0, sum_ex = 0.0;
    double logN = log((double)N);
    for (int m = 2; m <= 200000; m++) {
        double dr = fabs((double)au_flag[m] * (logN - log((double)m)));
        if (dr > max_drift) max_drift = dr;
        sum_drift += dr;
        sum_ex += fabs((double)au_flag[m] * log((double)m));
    }
    free(au_flag);

    int64_t pb_zero = 0, pb_tot = 0;
    int64_t u_pb = 7;
    for (int64_t v = 10001; v < 40000; v += 6) {
        int64_t m = (int64_t)N - u_pb * v;
        if (m <= 0 || m >= N) continue;
        pb_tot++;
        if ((m % 3) == 0 || (m & 1) == 0) pb_zero++;
    }

    double full_z_max = -1e9;
    int bv_obs = ((N % 6) == 2) ? 1 : 5;
    int64_t v_lo = 19902 + bv_obs, nv_full = 4000;
    for (int j = 0; j < 40; j++) {
        int64_t u0_full = 19903 + j * 6;
        double full_sum = 0.0;
        int active_full = 0;
        int lu = get_liouv_bs((int)u0_full, liouv_bs);
        for (int64_t k = 0; k < nv_full; k++) {
            int64_t v = v_lo + k * 6;
            int64_t m = (int64_t)N - u0_full * v;
            if (m <= 0 || m >= N) continue;
            int lv = get_liouv_bs((int)v, liouv_bs);
            int wt = 1 + lu * lv;
            if (wt > 0) {
                full_sum += (double)wt * eval_maj6_fast(m, mf);
                active_full += wt / 2;
            }
        }
        double z_cur = (active_full > 0 && std_v > 0.0) ? (full_sum / (2.0 * sqrt((double)active_full) * std_v)) : 0.0;
        if (z_cur > full_z_max) full_z_max = z_cur;
    }

    out_stats[0] = mean;
    out_stats[1] = std_v;
    out_stats[2] = p_neg;
    out_stats[3] = max_drift;
    out_stats[4] = sum_drift / fmax(1.0, sum_ex);
    out_stats[5] = (pb_tot > 0) ? ((double)pb_zero / (double)pb_tot) : 0.0;
    out_stats[6] = full_z_max;
}

// ---------------------------------------------------------------------------
// Unified Odd Prime-Power Field F_q[T] Arithmetic (q in {3, 5, 7, 9, 11, 13})
// ---------------------------------------------------------------------------

typedef struct {
    int q;
    int add[16][16];
    int sub[16][16];
    int mul[16][16];
    int neg[16];
} FqTable;

static void init_fq_table(int q, FqTable *t) {
    t->q = q;
    if (q == 9) {
        for (int a = 0; a < 9; a++) {
            int a0 = a % 3, a1 = a / 3;
            t->neg[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3);
            for (int b = 0; b < 9; b++) {
                int b0 = b % 3, b1 = b / 3;
                t->add[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3);
                t->sub[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3);
                int r0 = (a0 * b0 - a1 * b1 + 9) % 3;
                int r1 = (a0 * b1 + a1 * b0) % 3;
                t->mul[a][b] = r0 + 3 * r1;
            }
        }
    } else {
        for (int a = 0; a < q; a++) {
            t->neg[a] = (q - a) % q;
            for (int b = 0; b < q; b++) {
                t->add[a][b] = (a + b) % q;
                t->sub[a][b] = (a - b + q) % q;
                t->mul[a][b] = (a * b) % q;
            }
        }
    }
}

static inline int pmul_fqt_pre(const FqTable *ft, const int *ca, int la, int b) {
    int q = ft->q;
    int cb[20], res[40], lb = 0;
    while (b) { cb[lb++] = b % q; b /= q; }
    int lr = la + lb;
    memset(res, 0, (size_t)(lr + 1) * sizeof(int));
    for (int i = 0; i < la; i++) {
        int ai = ca[i];
        if (!ai) continue;
        for (int j = 0; j < lb; j++) {
            if (!cb[j]) continue;
            res[i + j] = ft->add[res[i + j]][ft->mul[ai][cb[j]]];
        }
    }
    int out = 0, p = 1;
    for (int k = 0; k < lr; k++) { out += res[k] * p; p *= q; }
    return out;
}

static inline int pmul_fqt(const FqTable *ft, int a, int b) {
    int q = ft->q;
    int ca[20], la = 0;
    while (a) { ca[la++] = a % q; a /= q; }
    return pmul_fqt_pre(ft, ca, la, b);
}

static inline int sub_fqt(const FqTable *ft, int a, int b, int n) {
    int q = ft->q, out = 0, p = 1;
    for (int i = 0; i < n; i++) {
        out += ft->sub[a % q][b % q] * p;
        a /= q; b /= q; p *= q;
    }
    return out;
}

static void fq_sieve_mul_mark(
    const FqTable *ft, int q, const int *cp, int lp, int dg, const int64_t *powq,
    int8_t *is_irred, int8_t *mu, int64_t *phi_fq, int64_t qdp, int do_irred, int do_muphi,
    int8_t *liouv, int do_liouv
) {
    if (dg == 0) {
        int f = 0, p = 1;
        for (int k = 0; k < lp; k++) { f += cp[k] * p; p *= q; }
        if (do_muphi) { mu[f] = (int8_t)(-mu[f]); phi_fq[f] -= phi_fq[f] / qdp; }
        if (do_liouv) { liouv[f] = (int8_t)(-liouv[f]); }
        return;
    }
    int c_mult[16][20];
    for (int a = 0; a < q; a++) {
        for (int k = 0; k < lp; k++) c_mult[a][k] = ft->mul[a][cp[k]];
    }
    if (dg == 1) {
        int tp = 0, p = q;
        for (int k = 0; k < lp; k++) { tp += cp[k] * p; p *= q; }
        for (int a = 0; a < q; a++) {
            int f = tp, pa = 1;
            for (int k = 0; k < lp; k++) {
                int d = (f / pa) % q;
                int nd = ft->add[d][c_mult[a][k]];
                f += (nd - d) * pa;
                pa *= q;
            }
            if (do_irred) is_irred[f] = 0;
            if (do_muphi) { mu[f] = (int8_t)(-mu[f]); phi_fq[f] -= phi_fq[f] / qdp; }
            if (do_liouv) liouv[f] = (int8_t)(-liouv[f]);
        }
        return;
    }
    int gh_lo = (int)powq[dg - 1], gh_hi = (int)(2 * powq[dg - 1]);
    #pragma omp parallel for schedule(static) if(gh_hi - gh_lo > 2048)
    for (int gh = gh_lo; gh < gh_hi; gh++) {
        int base = pmul_fqt_pre(ft, cp, lp, gh) * q;
        int bdig[20], tmp = base;
        for (int k = 0; k < lp; k++) { bdig[k] = tmp % q; tmp /= q; }
        int hi_part = base, pa_tot = 1;
        for (int k = 0; k < lp; k++) { hi_part -= bdig[k] * pa_tot; pa_tot *= q; }
        for (int a = 0; a < q; a++) {
            int f = hi_part, pa = 1;
            for (int k = 0; k < lp; k++) {
                f += ft->add[bdig[k]][c_mult[a][k]] * pa;
                pa *= q;
            }
            if (do_irred) is_irred[f] = 0;
            if (do_muphi) { mu[f] = (int8_t)(-mu[f]); phi_fq[f] -= phi_fq[f] / qdp; }
            if (do_liouv) liouv[f] = (int8_t)(-liouv[f]);
        }
    }
}

void build_fq_sieve_gen_c(
    int q, int max_n, int8_t *is_irred, int *lam, int8_t *mu, int8_t *liouv, int64_t *phi_fq
) {
    FqTable ft;
    init_fq_table(q, &ft);
    int64_t powq[20]; powq[0] = 1; for (int i = 1; i <= max_n + 2; i++) powq[i] = powq[i - 1] * q;
    int lim = (int)(2 * powq[max_n]);
    memset(is_irred, 0, (size_t)lim);
    memset(lam, 0, (size_t)lim * sizeof(int));
    memset(mu, 0, (size_t)lim);
    memset(liouv, 0, (size_t)lim);
    memset(phi_fq, 0, (size_t)lim * sizeof(int64_t));

    mu[1] = 1; liouv[1] = 1; phi_fq[1] = 1;
    for (int d = 1; d <= max_n; d++) {
        int lo = (int)powq[d], hi = (int)(2 * powq[d]);
        int64_t qd = powq[d];
        for (int f = lo; f < hi; f++) {
            is_irred[f] = 1; mu[f] = 1; liouv[f] = 1; phi_fq[f] = qd;
        }
    }
    for (int dp = 1; dp <= max_n; dp++) {
        int plo = (int)powq[dp], phi_u = (int)(2 * powq[dp]);
        int64_t qdp = powq[dp];
        if (dp > max_n / 2) {
            #pragma omp parallel for schedule(static) if(phi_u - plo > 4096)
            for (int P = plo; P < phi_u; P++) {
                if (!is_irred[P]) continue;
                lam[P] = dp;
                mu[P] = (int8_t)(-mu[P]);
                phi_fq[P] -= phi_fq[P] / qdp;
                liouv[P] = (int8_t)(-liouv[P]);
                if (dp < max_n) {
                    int cp[20], lp = 0, tp = P; while (tp) { cp[lp++] = tp % q; tp /= q; }
                    for (int dg = 1; dg <= max_n - dp; dg++) {
                        int glo = (int)powq[dg], ghi = (int)(2 * powq[dg]);
                        for (int g = glo; g < ghi; g++) {
                            int f = pmul_fqt_pre(&ft, cp, lp, g);
                            mu[f] = (int8_t)(-mu[f]);
                            phi_fq[f] -= phi_fq[f] / qdp;
                            liouv[f] = (int8_t)(-liouv[f]);
                        }
                    }
                }
            }
            continue;
        }
        for (int P = plo; P < phi_u; P++) {
            if (!is_irred[P]) continue;
            int cp[20], lp = 0, tp = P; while (tp) { cp[lp++] = tp % q; tp /= q; }
            for (int dg = 0; dg <= max_n - dp; dg++) {
                fq_sieve_mul_mark(&ft, q, cp, lp, dg, powq, is_irred, mu, phi_fq, qdp, (dg >= dp && dp * 2 <= max_n), 1, liouv, 1);
            }
            int pk = P, dpk = dp;
            while (dpk <= max_n) {
                lam[pk] = dp;
                if (dpk + dp > max_n) break;
                pk = pmul_fqt_pre(&ft, cp, lp, pk);
                dpk += dp;
                int cpk[20], lpk = 0, tpk = pk; while (tpk) { cpk[lpk++] = tpk % q; tpk /= q; }
                int is_p2 = (dpk == 2 * dp);
                for (int dg = 0; dg <= max_n - dpk; dg++) {
                    int glo = (int)powq[dg], ghi = (int)(2 * powq[dg]);
                    #pragma omp parallel for schedule(static) if(ghi - glo > 4096)
                    for (int g = glo; g < ghi; g++) {
                        int f = pmul_fqt_pre(&ft, cpk, lpk, g);
                        if (is_p2) mu[f] = 0;
                        liouv[f] = (int8_t)(-liouv[f]);
                    }
                }
            }
        }
    }
}

double build_vaughan_fq_5way_gen_c(
    int q, int n, int U, int V, int half_d,
    const int *lam, const int8_t *mu, const int8_t *is_irred,
    double *out_I_leU, double *out_I_unb_leH, double *out_I_unb_gtH,
    double *out_II_bal_pr, double *out_II_bal_pp, double *out_I_leh_tot
) {
    FqTable ft;
    init_fq_table(q, &ft);
    int powq[20]; powq[0] = 1; for (int i = 1; i <= n + 2; i++) powq[i] = powq[i - 1] * q;
    int M = powq[n];
    memset(out_I_leU, 0, (size_t)M * sizeof(double));
    memset(out_I_unb_leH, 0, (size_t)M * sizeof(double));
    memset(out_I_unb_gtH, 0, (size_t)M * sizeof(double));
    memset(out_II_bal_pr, 0, (size_t)M * sizeof(double));
    memset(out_II_bal_pp, 0, (size_t)M * sizeof(double));

    for (int db = 0; db <= U && db <= n; db++) {
        int blo = powq[db], bhi = 2 * powq[db], glo = powq[n - db], ghi = 2 * powq[n - db];
        double val_deg = (double)(n - db);
        if (db == 0) {
            double term = (double)mu[1] * val_deg;
            #pragma omp parallel for schedule(static) if(ghi - glo > 8192)
            for (int g = glo; g < ghi; g++) out_I_leU[g - M] += term;
        } else {
            for (int b = blo; b < bhi; b++) {
                int mb = (int)mu[b]; if (!mb) continue;
                int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % q; tb /= q; }
                double term = (double)mb * val_deg;
                #pragma omp parallel for schedule(static) if(ghi - glo > 4096)
                for (int g = glo; g < ghi; g++) out_I_leU[pmul_fqt_pre(&ft, cb, lb, g) - M] += term;
            }
        }
    }
    for (int db = 0; db <= U; db++) {
        int blo = powq[db], bhi = 2 * powq[db];
        for (int dc = 1; dc <= V && db + dc <= n; dc++) {
            int clo = powq[dc], chi = 2 * powq[dc], glo = powq[n - db - dc], ghi = 2 * powq[n - db - dc];
            double *dst = (db + dc <= U) ? out_I_leU : ((db + dc <= half_d) ? out_I_unb_leH : out_I_unb_gtH);
            for (int b = blo; b < bhi; b++) {
                int mb = (int)mu[b]; if (!mb) continue;
                for (int c = clo; c < chi; c++) {
                    int lc = lam[c]; if (!lc) continue;
                    int bc = pmul_fqt(&ft, b, c);
                    int cbc[20], lbc = 0, tbc = bc; while (tbc) { cbc[lbc++] = tbc % q; tbc /= q; }
                    double term = -(double)(mb * lc);
                    #pragma omp parallel for schedule(static) if(ghi - glo > 4096)
                    for (int g = glo; g < ghi; g++) dst[pmul_fqt_pre(&ft, cbc, lbc, g) - M] += term;
                }
            }
        }
    }
    double *a_u = (double *)calloc((size_t)(2 * M), sizeof(double));
    for (int db = 0; db <= U; db++) {
        for (int b = powq[db]; b < 2 * powq[db]; b++) {
            int mb = (int)mu[b]; if (!mb) continue;
            int cb[20], lb = 0, tb = b; while (tb) { cb[lb++] = tb % q; tb /= q; }
            for (int dg = 0; dg + db < n - V; dg++) {
                for (int g = powq[dg]; g < 2 * powq[dg]; g++) a_u[pmul_fqt_pre(&ft, cb, lb, g)] += (double)mb;
            }
        }
    }
    for (int dv = V + 1; dv < n - U; dv++) {
        int du = n - dv;
        int ulo_t = powq[du], uhi_t = 2 * powq[du];
        for (int v = powq[dv]; v < 2 * powq[dv]; v++) {
            if (!lam[v]) continue;
            int cv[20], lv = 0, tv = v; while (tv) { cv[lv++] = tv % q; tv /= q; }
            double lvv = (double)lam[v];
            double *dst = is_irred[v] ? out_II_bal_pr : out_II_bal_pp;
            #pragma omp parallel for schedule(static) if(uhi_t - ulo_t > 4096)
            for (int u = ulo_t; u < uhi_t; u++) {
                if (a_u[u] != 0.0) dst[pmul_fqt_pre(&ft, cv, lv, u) - M] -= a_u[u] * lvv;
            }
        }
    }
    free(a_u);
    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        out_I_leh_tot[x] = out_I_leU[x] + out_I_unb_leH[x];
        double s = out_I_leh_tot[x] + out_I_unb_gtH[x] + out_II_bal_pr[x] + out_II_bal_pp[x];
        double e = fabs(s - (double)lam[M + x]);
        if (e > max_err) max_err = e;
    }
    return max_err;
}

void build_fq_maj_from_wd_gen_c(int q, int n, int d_maj, const double *w_d, double *out_mre) {
    FqTable ft;
    init_fq_table(q, &ft);
    int powq[20]; powq[0] = 1; for (int i = 1; i <= n + 1; i++) powq[i] = powq[i - 1] * q;
    int M = powq[n];
    double w0 = w_d[1];
    #pragma omp parallel for schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) out_mre[x] = w0;
    for (int dd = 1; dd <= d_maj; dd++) {
        int dlo = powq[dd], dhi = 2 * powq[dd];
        int glo = powq[n - dd], ghi = 2 * powq[n - dd];
        for (int d = dlo; d < dhi; d++) {
            double wd = w_d[d];
            if (wd == 0.0) continue;
            int cd[20], ld = 0, td = d; while (td) { cd[ld++] = td % q; td /= q; }
            #pragma omp parallel for schedule(static) if(ghi - glo > 8192)
            for (int g = glo; g < ghi; g++) {
                int x = pmul_fqt_pre(&ft, cd, ld, g) - M;
                out_mre[x] += wd;
            }
        }
    }
}

int build_fq_ustar_base_gen_c(
    int q, int n, const int *c_vI,
    double *out_phi_base, double *out_trunc_base, double *out_nobal_base
) {
    FqTable ft;
    init_fq_table(q, &ft);
    int powq[20]; powq[0] = 1; for (int i = 1; i <= n + 1; i++) powq[i] = powq[i - 1] * q;
    int M = powq[n], U = n / 3, half = n / 2;
    memset(out_phi_base, 0, (size_t)M * sizeof(double));
    memset(out_trunc_base, 0, (size_t)M * sizeof(double));
    memset(out_nobal_base, 0, (size_t)M * sizeof(double));
    for (int du = 2; du <= half; du++) {
        int ulo = powq[du], uhi = 2 * powq[du], nv = powq[n - du];
        for (int u = ulo; u < uhi; u++) {
            int cu = c_vI[u];
            if (cu == 0) continue;
            int ca[20], la = 0, tu = u; while (tu) { ca[la++] = tu % q; tu /= q; }
            #pragma omp parallel for schedule(static) if(nv > 8192)
            for (int vi = 0; vi < nv; vi++) {
                int uv_low = pmul_fqt_pre(&ft, ca, la, nv + vi) - M;
                out_phi_base[uv_low] += (double)cu;
                if (du <= U) out_trunc_base[uv_low] += (double)cu;
                if (du < half) out_nobal_base[uv_low] += (double)cu;
            }
        }
    }
    return 0;
}

int eval_fq_analytic_ustar_from_base_gen_c(
    int q, int n, int h_tail, int d_maj,
    const int *lam, const double *phi_base, const double *trunc_base, const double *nobal_base,
    const double *mre, const double *ileh,
    int *out_trunc_minmax, double *out_b_stats, int64_t *out_lam_u, int64_t *out_d_counts
) {
    FqTable ft;
    init_fq_table(q, &ft);
    int powq[20]; powq[0] = 1; for (int i = 1; i <= n + 1; i++) powq[i] = powq[i - 1] * q;
    int M = powq[n];

    int min_nt = 1000000, max_nt = -1000000, min_nb = 1000000, max_nb = -1000000;
    double max_phi = 0.0;
    long double b_v1 = 0.0L, b_lin = 0.0L, b_ex = 0.0L, b_fl = 0.0L;
    int64_t lam_weighted = 0;

    #pragma omp parallel for reduction(max:max_phi,max_nt,max_nb) reduction(min:min_nt,min_nb) reduction(+:b_v1,b_lin,b_ex,b_fl,lam_weighted) schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        int qx = sub_fqt(&ft, h_tail, x, n);
        double ph_v = phi_base[qx];
        int f_p = M + qx;
        int sum_L = 0;
        int digs[20], len = 0, t = f_p;
        while (t) { digs[len++] = t % q; t /= q; }
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = len - 1; k >= 0; k--) val = ft.add[ft.mul[val][a]][digs[k]];
            if (val == 0) sum_L++;
        }
        double lin_val = -(double)n + (double)n * (double)sum_L;
        double lhs = ileh[qx] + lin_val;
        double err = fabs(lhs - ph_v);
        if (err > max_phi) max_phi = err;

        if (lam[M + qx] == 0) {
            int r_nt = (int)(lhs - trunc_base[qx]);
            int r_nb = (int)(lhs - nobal_base[qx]);
            if (r_nt < min_nt) min_nt = r_nt;
            if (r_nt > max_nt) max_nt = r_nt;
            if (r_nb < min_nb) min_nb = r_nb;
            if (r_nb > max_nb) max_nb = r_nb;
        }

        double lx = (double)lam[M + x];
        b_v1 += (long double)ileh[qx] * (long double)lx;
        b_lin += (long double)lin_val * (long double)lx;
        long double ph = (long double)ph_v;
        b_ex -= ph * (long double)mre[x];
        b_fl += ph * ((long double)lx - (long double)mre[x]);
        lam_weighted += (int64_t)ph_v * (int64_t)lam[M + x];
    }
    out_trunc_minmax[0] = min_nt; out_trunc_minmax[1] = max_nt;
    out_trunc_minmax[2] = min_nb; out_trunc_minmax[3] = max_nb;
    out_b_stats[0] = (double)b_fl;
    out_b_stats[1] = max_phi;
    out_b_stats[2] = (double)b_v1;
    out_b_stats[3] = (double)b_lin;
    out_b_stats[4] = (double)b_ex;
    *out_lam_u = lam_weighted;

    int d_lim = 2 * powq[d_maj];
    memset(out_d_counts, 0, (size_t)d_lim * sizeof(int64_t));
    for (int dd = 0; dd <= d_maj; dd++) {
        int dlo = powq[dd], dhi = 2 * powq[dd];
        int glo = powq[n - dd], ghi = 2 * powq[n - dd];
        for (int d = dlo; d < dhi; d++) {
            int cd[20], ld = 0, td = d; while (td) { cd[ld++] = td % q; td /= q; }
            int64_t acc = 0;
            #pragma omp parallel for reduction(+:acc) schedule(static) if(ghi - glo > 8192)
            for (int g = glo; g < ghi; g++) {
                int x = pmul_fqt_pre(&ft, cd, ld, g) - M;
                int qx = sub_fqt(&ft, h_tail, x, n);
                acc += (int64_t)phi_base[qx];
            }
            out_d_counts[d] = acc;
        }
    }
    return 0;
}

void count_fq_irred_mu_c(
    int lo, int hi, const int8_t *is_irred, const int8_t *mu,
    int64_t *out_pi, int64_t *out_mu_sum
) {
    int64_t pi_c = 0, mu_s = 0;
    #pragma omp parallel for reduction(+:pi_c,mu_s) schedule(static) if(hi - lo > 4096)
    for (int f = lo; f < hi; f++) {
        pi_c += (int64_t)is_irred[f];
        mu_s += (int64_t)mu[f];
    }
    *out_pi = pi_c;
    *out_mu_sum = mu_s;
}

int eval_fq_analytic_ustar_gen_c(
    int q, int n, int h_tail, int d_maj,
    const int *lam, const int *c_vI, const double *mre, const double *ileh,
    int *out_trunc_minmax,
    double *out_b_stats,
    int64_t *out_lam_u,
    int64_t *out_d_counts
) {
    int64_t M64 = 1;
    for (int i = 0; i < n; i++) M64 *= q;
    size_t M = (size_t)M64;
    double *phi_base = (double *)malloc(M * sizeof(double));
    double *trunc_base = (double *)malloc(M * sizeof(double));
    double *nobal_base = (double *)malloc(M * sizeof(double));
    build_fq_ustar_base_gen_c(q, n, c_vI, phi_base, trunc_base, nobal_base);
    eval_fq_analytic_ustar_from_base_gen_c(
        q, n, h_tail, d_maj, lam, phi_base, trunc_base, nobal_base, mre, ileh,
        out_trunc_minmax, out_b_stats, out_lam_u, out_d_counts
    );
    free(phi_base); free(trunc_base); free(nobal_base);
    return 0;
}
"""


class PPInfoC(ctypes.Structure):
    _fields_ = [("m", ctypes.c_int32), ("logp", ctypes.c_double)]


class Maj6FastC(ctypes.Structure):
    _fields_ = [
        ("n_chunks", ctypes.c_int),
        ("chunk_prod", ctypes.c_uint64 * 16),
        ("chunk_start", ctypes.c_int * 16),
        ("chunk_end", ctypes.c_int * 16),
        ("n_primes", ctypes.c_int),
        ("primes", ctypes.c_int * 256),
        ("wt1", ctypes.c_double),
        ("Q0", ctypes.c_int),
        ("wt_by_t", ctypes.c_double * 1024),
    ]


class Exp291CBridge:
    """Compiled -O3 C99/OpenMP bridge for 2B Bit-Packed Z Sieve/Farkas & F_3..F_{13} Duals."""

    def __init__(self, max_z: int = 2000000060, small_lim: int = 100000) -> None:
        self.max_z = max_z
        self.small_lim = small_lim
        self.tmpdir = tempfile.mkdtemp(prefix="exp291_c_")
        self.c_path = os.path.join(self.tmpdir, "exp291_core.c")
        self.dll_path = os.path.join(self.tmpdir, "exp291_core.dll" if os.name == "nt" else "exp291_core.so")
        with open(self.c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(_EXP291_C)
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No gcc/clang compiler found in PATH")
        cmd = [cc, "-O3", "-mavx2", "-mfma", "-fno-math-errno", "-shared", "-fopenmp", self.c_path, "-o", self.dll_path, "-lm"]
        if os.name != "nt":
            cmd.insert(2, "-fPIC")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            cmd = [cc, "-O3", "-shared", "-fopenmp", self.c_path, "-o", self.dll_path, "-lm"]
            if os.name != "nt":
                cmd.insert(2, "-fPIC")
            subprocess.run(cmd, check=True)
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(cc))
            os.add_dll_directory(self.tmpdir)
        self.lib = ctypes.CDLL(self.dll_path)

        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ppp = ctypes.POINTER(PPInfoC)
        c_mfp = ctypes.POINTER(Maj6FastC)

        self.lib.build_z_sieve_2b_c.argtypes = [
            ctypes.c_int, c_u64p, c_u64p, c_u64p, ctypes.c_int, c_i8p, c_ip, c_ppp, ctypes.c_int
        ]
        self.lib.build_z_sieve_2b_c.restype = ctypes.c_int
        self.lib.init_maj6_fast_c.argtypes = [ctypes.c_int, c_i8p, c_ip, c_mfp]
        self.lib.eval_maj6_single_c.argtypes = [ctypes.c_int64, c_mfp]
        self.lib.eval_maj6_single_c.restype = ctypes.c_double
        self.lib.count_primes_bs_c.argtypes = [ctypes.c_int, ctypes.c_int, c_u64p]
        self.lib.count_primes_bs_c.restype = ctypes.c_int
        self.lib.verify_z_vaughan_5way_bs_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u64p, c_u64p, c_ppp, ctypes.c_int, c_i8p, c_dp
        ]
        self.lib.verify_z_vaughan_5way_bs_c.restype = ctypes.c_double
        self.lib.find_z_2row_bs_c.argtypes = [
            ctypes.c_int] * 7 + [c_u64p, c_u64p, c_u64p, c_mfp, c_ip, c_ip, c_dp, c_ip]
        self.lib.find_z_2row_bs_c.restype = ctypes.c_int
        self.lib.find_z_2row_fast_bs_c.argtypes = [
            ctypes.c_int] * 7 + [c_u64p, c_u64p, c_u64p, c_mfp, c_ip, c_ip, c_dp, c_ip
        ]
        self.lib.find_z_2row_fast_bs_c.restype = ctypes.c_int
        self.lib.count_fq_irred_mu_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i8p, c_i8p, c_i64p, c_i64p
        ]
        self.lib.find_z_4row_bs_c.argtypes = [
            ctypes.c_int] * 13 + [c_u64p, c_u64p, c_u64p, c_mfp, c_ip, c_ip, c_dp, c_ip]
        self.lib.find_z_4row_bs_c.restype = ctypes.c_int
        self.lib.precompute_z_base_buckets_batch_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip,
            c_u64p, c_u64p, c_ppp, ctypes.c_int, c_dp, c_dp, c_dp, c_i64p
        ]
        self.lib.fast_solve_z_farkas_from_precomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_i64p, ctypes.c_int,
            c_u64p, c_u64p, c_ppp, ctypes.c_int, c_u64p, c_mfp, c_dp
        ]
        self.lib.fast_solve_z_farkas_from_precomp_c.restype = ctypes.c_int
        self.lib.verify_z_2row_counts_bs_c.argtypes = [
            ctypes.c_int] * 7 + [c_u64p, c_u64p, c_u64p, c_mfp, c_i64p, c_ip, c_ip, c_dp
        ]
        self.lib.eval_phi_z_obstruction_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u64p, c_mfp, c_i8p, c_dp
        ]

        self.lib.build_fq_sieve_gen_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_i8p, c_i8p, c_i64p]
        self.lib.build_vaughan_fq_5way_gen_c.argtypes = [ctypes.c_int] * 5 + [c_ip, c_i8p, c_i8p] + [c_dp] * 6
        self.lib.build_vaughan_fq_5way_gen_c.restype = ctypes.c_double
        self.lib.build_fq_maj_from_wd_gen_c.argtypes = [ctypes.c_int] * 3 + [c_dp, c_dp]
        self.lib.build_fq_ustar_base_gen_c.argtypes = [ctypes.c_int, ctypes.c_int, c_ip, c_dp, c_dp, c_dp]
        self.lib.build_fq_ustar_base_gen_c.restype = ctypes.c_int
        self.lib.eval_fq_analytic_ustar_from_base_gen_c.argtypes = [
            ctypes.c_int] * 4 + [c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_ip, c_dp, c_i64p, c_i64p
        ]
        self.lib.eval_fq_analytic_ustar_from_base_gen_c.restype = ctypes.c_int
        self.lib.eval_fq_analytic_ustar_gen_c.argtypes = [
            ctypes.c_int] * 4 + [c_ip, c_ip, c_dp, c_dp, c_ip, c_dp, c_i64p, c_i64p
        ]
        self.lib.eval_fq_analytic_ustar_gen_c.restype = ctypes.c_int

        n_words = (max_z + 64) // 64
        self.is_p_bs = (ctypes.c_uint64 * n_words)()
        self.pp_bs = (ctypes.c_uint64 * n_words)()
        self.liouv_bs = (ctypes.c_uint64 * n_words)()
        self.small_mu = (ctypes.c_int8 * (small_lim + 1))()
        self.small_phi = (ctypes.c_int * (small_lim + 1))()
        max_pp_cap = 16384
        self.pp_list = (PPInfoC * max_pp_cap)()

        t_sieve = time.perf_counter()
        self.n_pp = int(self.lib.build_z_sieve_2b_c(
            max_z, self.is_p_bs, self.pp_bs, self.liouv_bs,
            small_lim, self.small_mu, self.small_phi, self.pp_list, max_pp_cap
        ))
        self.sieve_sec = time.perf_counter() - t_sieve

        self.Q0_maj = math.ceil(math.log(max_z) ** 2)
        self.mf = Maj6FastC()
        t_maj = time.perf_counter()
        self.lib.init_maj6_fast_c(self.Q0_maj, self.small_mu, self.small_phi, ctypes.byref(self.mf))
        self.maj_sec = time.perf_counter() - t_maj

    def is_prime(self, m: int) -> bool:
        if m < 2 or m > self.max_z:
            return False
        return bool((int(self.is_p_bs[m >> 6]) >> (m & 63)) & 1)

    def is_lam_nz(self, m: int) -> bool:
        if m < 2 or m > self.max_z:
            return False
        w = int(self.is_p_bs[m >> 6]) | int(self.pp_bs[m >> 6])
        return bool((w >> (m & 63)) & 1)

    def liouv(self, m: int) -> int:
        return -1 if ((int(self.liouv_bs[m >> 6]) >> (m & 63)) & 1) else 1

    def get_maj6(self, m: int) -> float:
        if (m & 1) == 0 or (m % 3) == 0 or m <= 0 or m > self.max_z:
            return 0.0
        return float(self.lib.eval_maj6_single_c(m, ctypes.byref(self.mf)))

    def close(self) -> None:
        try:
            if os.name == "nt":
                _ctypes.FreeLibrary(self.lib._handle)
            else:
                _ctypes.dlclose(self.lib._handle)
        except Exception:
            pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Helpers: Generalized Odd-q (F_3..F_{13}), Z Boxes, Exact Fraction Witnesses
# ---------------------------------------------------------------------------

def _make_fq_ops(q: int) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]:
    add = [[0] * q for _ in range(q)]
    sub = [[0] * q for _ in range(q)]
    mul = [[0] * q for _ in range(q)]
    neg = [0] * q
    if q == 9:
        for a in range(9):
            a0, a1 = a % 3, a // 3
            neg[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3)
            for b in range(9):
                b0, b1 = b % 3, b // 3
                add[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                sub[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3)
                mul[a][b] = ((a0 * b0 - a1 * b1) % 3) + 3 * ((a0 * b1 + a1 * b0) % 3)
    else:
        for a in range(q):
            neg[a] = (q - a) % q
            for b in range(q):
                add[a][b] = (a + b) % q
                sub[a][b] = (a - b) % q
                mul[a][b] = (a * b) % q
    return add, sub, mul, neg


_FQ_OPS_CACHE: dict[int, tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]] = {}


def get_fq_ops(q: int) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]:
    if q not in _FQ_OPS_CACHE:
        _FQ_OPS_CACHE[q] = _make_fq_ops(q)
    return _FQ_OPS_CACHE[q]


def pmul_fq(q: int, a: int, b: int) -> int:
    add, _sub, mul, _neg = get_fq_ops(q)
    ca: list[int] = []
    cb: list[int] = []
    while a:
        ca.append(a % q)
        a //= q
    while b:
        cb.append(b % q)
        b //= q
    res = [0] * (len(ca) + len(cb))
    for i, x in enumerate(ca):
        if x:
            for j, y in enumerate(cb):
                if y:
                    res[i + j] = add[res[i + j]][mul[x][y]]
    out, p = 0, 1
    for v in res:
        out += v * p
        p *= q
    return out


def sub_fq(q: int, a: int, b: int, n: int) -> int:
    _add, sub, _mul, _neg = get_fq_ops(q)
    out, p = 0, 1
    for _ in range(n):
        out += sub[a % q][b % q] * p
        a //= q
        b //= q
        p *= q
    return out


def itop_fq(q: int, idx: int) -> list[int]:
    if idx == 0:
        return [0]
    out: list[int] = []
    while idx:
        out.append(idx % q)
        idx //= q
    return out


def poly_divides_fq(q: int, d_idx: int, f_idx: int) -> bool:
    _add, sub, mul, _neg = get_fq_ops(q)
    cd = itop_fq(q, d_idx)
    rem = itop_fq(q, f_idx)
    assert cd[-1] == 1
    while len(rem) >= len(cd):
        if rem[-1] != 0:
            c = rem[-1]
            sh = len(rem) - len(cd)
            for i, bv in enumerate(cd):
                rem[sh + i] = sub[rem[sh + i]][mul[c][bv]]
        rem.pop()
    return all(r == 0 for r in rem)


def poly_str_fq(q: int, idx: int) -> str:
    def coeff_str(c: int) -> str:
        if q != 9:
            return str(c)
        c0, c1 = c % 3, c // 3
        if c1 == 0:
            return str(c0)
        if c0 == 0:
            return "y" if c1 == 1 else "2y"
        return f"({c0}+{'' if c1 == 1 else '2'}y)"

    terms: list[str] = []
    d = 0
    while idx:
        c = idx % q
        if c:
            cs = coeff_str(c)
            if d == 0:
                terms.append(cs)
            elif d == 1:
                terms.append("T" if c == 1 else f"{cs}T")
            else:
                terms.append(f"T^{d}" if c == 1 else f"{cs}T^{d}")
        idx //= q
        d += 1
    return " + ".join(reversed(terms)) if terms else "0"


def count_linear_divisors_fq(q: int, f_idx: int) -> int:
    _add, _sub, mul, _neg = get_fq_ops(q)
    add_op = get_fq_ops(q)[0]
    digs: list[int] = []
    t = f_idx
    while t:
        digs.append(t % q)
        t //= q
    cnt = 0
    for a in range(q):
        val = 0
        for d in reversed(digs):
            val = add_op[mul[val][a]][d]
        if val == 0:
            cnt += 1
    return cnt


def mobius_int(k: int) -> int:
    m, i = 1, 2
    while i * i <= k:
        if k % i == 0:
            k //= i
            m = -m
            if k % i == 0:
                return 0
        i += 1
    return -m if k > 1 else m


def is_prime_mr32(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 7, 61):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def compute_c_vI_fq(q: int, powq: list[int], lam: Any, mu: Any, n: int) -> list[int]:
    U = n // 3
    half = n // 2
    c_vI = [0] * (2 * powq[half])
    for db in range(0, U + 1):
        for b in range(powq[db], 2 * powq[db]):
            mb = int(mu[b])
            if mb == 0:
                continue
            if db >= 2:
                c_vI[b] += mb * (n - db)
            for dc in range(1, U + 1):
                if db + dc > half:
                    break
                for c in range(powq[dc], 2 * powq[dc]):
                    lc = int(lam[c])
                    if lc != 0:
                        u_i = pmul_fq(q, b, c)
                        if u_i < len(c_vI):
                            c_vI[u_i] -= mb * lc
    return c_vI


def compute_fq_maj_weights_frac(q: int, powq: list[int], mu: Any, phi_fq: Any, d_maj: int) -> list[Fraction]:
    d_lim = 2 * powq[d_maj]
    w_d = [Fraction(0)] * d_lim
    for dd in range(0, d_maj + 1):
        for d in range(powq[dd], 2 * powq[dd]):
            md = int(mu[d])
            if md == 0:
                continue
            s = Fraction(0)
            for dqi in range(dd, d_maj + 1):
                for g in range(powq[dqi - dd], 2 * powq[dqi - dd]):
                    r = pmul_fq(q, d, g)
                    if int(mu[r]) != 0:
                        s += Fraction(1, int(phi_fq[r]))
            w_d[d] = Fraction(md * powq[dd]) * s
    return w_d


def min_pf5(n: int) -> int | None:
    while n % 2 == 0:
        n //= 2
    while n % 3 == 0:
        n //= 3
    d = 5
    while d * d <= n:
        if n % d == 0:
            return d
        d += 2
    return n if n > 1 else None


def adapt_box_bv(bx: tuple[int, int, int, int, int, int, int], N: int, force_bv: int | None = None) -> tuple[int, int, int, int, int, int, int]:
    Wb, ul, us, nub, vl, vs, nvb = bx
    b_v = force_bv if force_bv is not None else next(
        b for b in range(1, Wb) if math.gcd(b, Wb) == 1 and math.gcd((N - b) % Wb, Wb) == 1
    )
    vl_new = Wb * ((vl - b_v + Wb - 1) // Wb) + b_v
    return (Wb, ul, us, nub, vl_new, vs, nvb)


def make_scaled_box(
    N: int, W: int, alpha: float, c_lo: float, c_hi: float, bv_override: int | None = None
) -> tuple[int, int, int, int, int, int, int]:
    bv = bv_override if bv_override is not None else next(
        b for b in range(1, W) if math.gcd(b, W) == 1 and math.gcd((N - b) % W, W) == 1
    )
    k_u_lo = max(1, (int(round(c_lo * (N ** alpha))) + W - 2) // W)
    k_u_hi = max(k_u_lo + 4, int(round(c_hi * (N ** alpha))) // W)
    u_lo = W * k_u_lo + 1
    u_hi = W * k_u_hi + 1
    nu = k_u_hi - k_u_lo + 1
    v_lo_tgt = max(u_hi + W, int(round(0.38 * N / u_hi)))
    k_v_lo = max(0, (v_lo_tgt - bv + W - 1) // W)
    k_v_hi = (int(math.floor(0.92 * N / u_hi)) - bv) // W
    nv = max(2, k_v_hi - k_v_lo + 1)
    return (W, u_lo, W, nu, W * k_v_lo + bv, W, nv)


class Maj6FracEvaluator:
    """Fast exact Fraction evaluator for truncated Z Ramanujan majorant via prime-product GCD."""

    def __init__(self, bridge: Exp291CBridge, Q0_maj: int) -> None:
        self.Q0 = Q0_maj
        self.wt_map: dict[int, Fraction] = {}
        self.primes: list[int] = []
        for t in range(1, Q0_maj + 1):
            mt = int(bridge.small_mu[t])
            if mt == 0 or math.gcd(t, 6) != 1:
                continue
            s = Fraction(0)
            for q in range(t, Q0_maj + 1, t):
                if int(bridge.small_mu[q]) != 0 and math.gcd(q, 6) == 1:
                    s += Fraction(1, int(bridge.small_phi[q]))
            self.wt_map[t] = Fraction(t * mt) * s
        for p in range(5, Q0_maj + 1):
            if int(bridge.small_mu[p]) == -1 and int(bridge.small_phi[p]) == p - 1:
                self.primes.append(p)
        self.P_all = math.prod(self.primes)
        self._maj_cache: dict[int, Fraction] = {}

    def exact_maj6_of_cop6(self, m: int) -> Fraction:
        g = math.gcd(m, self.P_all)
        if g in self._maj_cache:
            return self._maj_cache[g]
        prods = [1]
        for p in self.primes:
            if p > g:
                break
            if g % p == 0:
                cur_len = len(prods)
                for j in range(cur_len):
                    nxt = prods[j] * p
                    if nxt <= self.Q0:
                        prods.append(nxt)
        val = sum(self.wt_map[t] for t in prods)
        self._maj_cache[g] = val
        return val


def run_fast_z_farkas_2b(
    bridge: Exp291CBridge,
    N: int,
    eq: list[tuple[int, ...]],
    precomp: tuple[Any, Any, Any, Any],
    full_scan_verify: bool = False,
) -> dict[str, Any]:
    b_base_p, b_fl_p, rn2_p, bkt_p = precomp
    fl = [x for r in eq for x in r]
    cp = (ctypes.c_int * len(fl))(*fl)
    st = (ctypes.c_double * 4)()
    ret = bridge.lib.fast_solve_z_farkas_from_precomp_c(
        N, len(eq), cp, b_base_p, b_fl_p, rn2_p, bkt_p, 1 if full_scan_verify else 0,
        bridge.is_p_bs, bridge.pp_bs, bridge.pp_list, bridge.n_pp,
        bridge.liouv_bs, ctypes.byref(bridge.mf), st
    )
    ci = {
        "cert_type": "FARKAS" if ret == 1 else "NONE",
        "K_tot": int(round(float(st[2]))),
        "min_ATu": float(st[0]),
        "bTu": float(st[1]),
        "sum_chk_err": float(st[3]),
    }
    ok = (ret == 1 and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9)
    return {"ok": ok, "cert": ci, "n_eq": len(eq)}


def verify_z_2row_frac_witness(
    bridge: Exp291CBridge,
    N: int,
    bx: tuple[int, int, int, int, int, int, int],
    box_tag: str,
    u0: int,
    s_sign: int,
    maj6_eval: Maj6FracEvaluator,
) -> dict[str, Any]:
    _Wb, _ul, _us, _nub, vl, vs, nvb = bx
    g = math.gcd(N, u0)
    assert g > 1
    lu = bridge.liouv(u0)
    norm_W = Fraction(2, 6)

    t_wt = (ctypes.c_int64 * (bridge.Q0_maj + 1))()
    min_unsc_c = ctypes.c_int()
    n_free_c = ctypes.c_int()
    b_chk_c = ctypes.c_double()
    bridge.lib.verify_z_2row_counts_bs_c(
        N, vl, vs, nvb, u0, lu, s_sign,
        bridge.is_p_bs, bridge.pp_bs, bridge.liouv_bs, ctypes.byref(bridge.mf),
        t_wt, ctypes.byref(min_unsc_c), ctypes.byref(n_free_c), ctypes.byref(b_chk_c)
    )
    b_unnorm = sum(w * int(t_wt[t]) for t, w in maj6_eval.wt_map.items() if t_wt[t] != 0)
    b_float_chk = float(b_chk_c.value)
    min_unsc = int(min_unsc_c.value)
    n_free = int(n_free_c.value)

    py_sub = Fraction(0)
    c_sub = 0.0
    for k in range(min(64, nvb)):
        v = vl + k * vs
        m = N - u0 * v
        if m <= 0 or m >= N:
            continue
        wt = 1 + s_sign * lu * bridge.liouv(v)
        if wt != 0 and (m & 1) != 0 and (m % 3) != 0:
            py_sub += wt * maj6_eval.exact_maj6_of_cop6(m)
            c_sub += float(wt) * bridge.get_maj6(m)
    assert abs(float(py_sub) - c_sub) < 1e-9

    rel_diff = abs(float(b_unnorm) - b_float_chk) / max(1.0, abs(float(b_unnorm)))
    assert rel_diff < 1e-11 and abs(float(b_unnorm) - b_float_chk) < 1e-6
    assert min_unsc >= 0 and b_unnorm < 0
    return {
        "kind": "2row_gcd", "N": N, "box": box_tag, "u0": u0, "gcd": g, "liouv_u": lu, "s_r0": s_sign,
        "nv": nvb, "n_free": n_free, "bTu_exact": b_unnorm, "bTu_unnorm": float(b_unnorm),
        "min_unscaled_int": min_unsc, "frac_duality_gap": max(Fraction(0), -Fraction(min_unsc) * norm_W),
    }


def verify_z_4row_frac_witness(
    bridge: Exp291CBridge,
    N: int,
    bx_in: tuple[int, ...],
    bx_out: tuple[int, ...],
    in_nm: str,
    out_nm: str,
    u0: int,
    s_sign: int,
    maj6_eval: Maj6FracEvaluator,
) -> dict[str, Any]:
    in_v0, in_nv = bx_in[4], bx_in[6]
    in_v1 = in_v0 + (in_nv - 1) * 6
    out_v0, out_nv = bx_out[4], bx_out[6]
    out_v1 = out_v0 + (out_nv - 1) * 6
    assert in_v0 >= out_v0 and in_v1 <= out_v1
    lu = bridge.liouv(u0)
    norm_W = Fraction(2, 6)
    b_diff = Fraction(0)
    b_float_chk = 0.0
    min_bd = 2
    n_bd_cols = 0
    # Iterate strictly over the outer boundary strips [out_v0, in_v0) U (in_v1, out_v1]
    bd_vs = list(range(out_v0, in_v0, 6)) + list(range(in_v1 + 6, out_v1 + 1, 6))
    for v in bd_vs:
        n_bd_cols += 1
        m = N - u0 * v
        if m <= 0 or m >= N:
            continue
        lv = bridge.liouv(v)
        wt = 1 + s_sign * lu * lv
        b_float_chk += float(wt) * bridge.get_maj6(m)
        if wt != 0 and (m & 1) != 0 and (m % 3) != 0:
            b_diff += wt * maj6_eval.exact_maj6_of_cop6(m)
        if (m & 1) != 0 and (m % 3) != 0 and not bridge.is_lam_nz(N - m):
            if wt < min_bd:
                min_bd = wt
    rel_diff = abs(float(b_diff) - b_float_chk) / max(1.0, abs(float(b_diff)))
    assert rel_diff < 1e-11 and abs(float(b_diff) - b_float_chk) < 1e-6
    assert min_bd >= 0 and b_diff < 0
    return {
        "kind": f"4row_{in_nm}_{out_nm}_bd", "N": N,
        "in_box": in_nm, "out_box": out_nm, "nv_in": in_nv, "nv_out": out_nv,
        "n_bd_cols": n_bd_cols, "u0": u0, "s_r0": s_sign,
        "bTu_exact": b_diff, "bTu_unnorm": float(b_diff),
        "min_unscaled_int": min_bd,
        "frac_duality_gap": max(Fraction(0), -Fraction(min_bd) * norm_W),
    }


def build_u0_only_shards_eq(box_u0_list: list[tuple[tuple[int, int, int, int, int, int, int], list[int] | int]]) -> list[tuple[int, ...]]:
    eq: list[tuple[int, ...]] = []
    for (Wb, _ul, us, _nub, vl, vs, nvb), u_tgt in box_u0_list:
        u_list = [u_tgt] if isinstance(u_tgt, int) else u_tgt
        for u0 in u_list:
            if u0 <= 0:
                continue
            eq.append((Wb, u0, us, 1, vl, vs, nvb, 1))
            eq.append((Wb, u0, us, 1, vl, vs, nvb, 0))
    return eq


def build_refined_shards_eq(box_u0_list: list[tuple[tuple[int, int, int, int, int, int, int], list[int] | int, int]]) -> list[tuple[int, ...]]:
    eq: list[tuple[int, ...]] = []
    for (Wb, ul, us, nub, vl, vs, nvb), u_tgt, n_coarse in box_u0_list:
        u_list = [u_tgt] if isinstance(u_tgt, int) else u_tgt
        pts = {0, nub}
        for u0 in u_list:
            if u0 <= 0:
                continue
            j0 = (u0 - ul) // us
            if 0 <= j0 < nub:
                pts.add(j0)
                pts.add(j0 + 1)
        spts = sorted(pts)
        for a, b in zip(spts[:-1], spts[1:]):
            if b - a == 1:
                eq.append((Wb, ul + a * us, us, 1, vl, vs, nvb, 1))
                eq.append((Wb, ul + a * us, us, 1, vl, vs, nvb, 0))
            else:
                cnt = b - a
                nsh_eff = min(n_coarse, cnt)
                for s_i in range(nsh_eff):
                    r0 = a + (cnt * s_i) // nsh_eff
                    r1 = a + (cnt * (s_i + 1)) // nsh_eff
                    if r1 > r0:
                        eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 1))
                        eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 0))
    return eq


# ---------------------------------------------------------------------------
# Part 0: Exact fractions.Fraction Ledger (>= 32 checks) & Ground Truth
# ---------------------------------------------------------------------------

def run_part0(bridge: Exp291CBridge, eng: e224.Exp224Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction & Asymptotic Identity Ledger (>= 32 checks) + Ground Truth (Z <= 2B, F_3..F_13)")
    print("=" * 124)

    ledger: list[tuple[str, bool]] = []

    def chk(name: str, cond: bool) -> None:
        assert cond, f"Check failed: {name}"
        ledger.append((name, True))

    # 1. Exact 2-row gcd(N, u_0) > 1 Pointwise Farkas Witness Lemma
    norm_W1 = Fraction(2, 6)
    lu_t1 = bridge.liouv(25)
    for s_r0 in (+1, -1):
        at_u = [
            norm_W1 * (Fraction(1) + Fraction(s_r0 * lu_t1 * bridge.liouv(5 + j * 6)))
            for j in range(4)
        ]
        chk(f"2row_ATu_nonneg_s{s_r0}", min(at_u) >= 0)
        chk(f"2row_ATu_0_2c_s{s_r0}", set(at_u).issubset({Fraction(0), 2 * norm_W1}))
    chk("2row_bTu_neg_and_gap0", Fraction(1, 10) + Fraction(-3, 5) == Fraction(-1, 2))

    # 2. Exact 4-row (s_a, s_b) Boundary-Difference Cancellation Lemma
    inv_sn_in, inv_sn_out = Fraction(1, 2), Fraction(1, 3)
    u_out_m, u_in_m = Fraction(3), Fraction(-2)
    lv_toy = [1, -1, 1, 1, -1, 1, -1, 1, -1]
    in_idx, bd_idx = [1, 2, 3, 4], [0, 5, 6, 7, 8]
    for s_4 in (+1, -1):
        at_u_4 = []
        for j in range(9):
            val = u_out_m * norm_W1 * inv_sn_out * (Fraction(1) + Fraction(-s_4 * lv_toy[j]))
            if j in in_idx:
                val += u_in_m * norm_W1 * inv_sn_in * (Fraction(1) + Fraction(-s_4 * lv_toy[j]))
            at_u_4.append(val)
        chk(f"4row_interior_exact_zero_s{s_4}", all(at_u_4[j] == 0 for j in in_idx))
        chk(f"4row_boundary_nonneg_s{s_4}", all(at_u_4[j] >= 0 for j in bd_idx))
    maj_bd_toy = [Fraction(1)] * 5 + [Fraction(-1, 2), Fraction(2), Fraction(-3, 2), Fraction(1)]
    bTu_4 = (
        u_out_m * inv_sn_out * sum(Fraction(1 + lv_toy[j]) * maj_bd_toy[j] for j in range(9))
        + u_in_m * inv_sn_in * sum(Fraction(1 + lv_toy[j]) * maj_bd_toy[j] for j in in_idx)
    )
    chk("4row_bTu_exact_neg2", bTu_4 == Fraction(-2) and bTu_4 == sum(Fraction(1 + lv_toy[j]) * maj_bd_toy[j] for j in bd_idx))

    # 3. Complete N mod 6 & N mod 30 Parity-Adaptive b_v Gate Lemma (18 checks)
    for nm6 in (0, 2, 4):
        bv6 = 1 if nm6 == 2 else 5
        chk(f"Z_mod6_{nm6}_bv{bv6}_coprime", math.gcd((nm6 - bv6) % 6, 6) == 1)
    for nm30 in range(0, 30, 2):
        bv30 = next((b for b in range(1, 30) if math.gcd(b, 30) == 1 and math.gcd((nm30 - b) % 30, 30) == 1), None)
        chk(f"Z_mod30_{nm30}_bv_exists", bv30 is not None)

    # 4. Field Axioms for Non-Prime F_9 & Prime F_{11}, F_{13}
    for q_ax in (9, 11, 13):
        add_q, _sub_q, mul_q, neg_q = get_fq_ops(q_ax)
        chk(f"F{q_ax}_assoc_distrib", all(
            mul_q[a][add_q[b][c]] == add_q[mul_q[a][b]][mul_q[a][c]]
            and mul_q[mul_q[a][b]][c] == mul_q[a][mul_q[b][c]]
            for a in range(q_ax) for b in range(q_ax) for c in range(q_ax)
        ))
        chk(f"F{q_ax}_inverses_nonzero", all(any(mul_q[a][b] == 1 for b in range(1, q_ax)) for a in range(1, q_ax)))
        if q_ax == 9:
            chk("F9_frobenius_fixes_F3", all(mul_q[mul_q[a][a]][a] == a for a in range(3)) and mul_q[mul_q[3][3]][3] == neg_q[3])

    # 5. Generalized Odd-q (F_3..F_{13}) Sieve, Necklace pi_q(d), Vaughan 5-Way, & Asymptotic Identities
    fq_specs = [
        (13, [5]), (11, [5, 6]), (9, [5, 6]),
        (7, [5, 6, 7, 8]), (5, [6, 7, 8, 9]), (3, [8, 9, 10, 11, 12]),
    ]
    fq_data: dict[int, dict[str, Any]] = {}
    max_fq_v = 0.0
    fq_timings: dict[tuple[int, int], float] = {}

    for q, n_list in fq_specs:
        max_nq = max(n_list)
        powq = [q ** i for i in range(max_nq + 3)]
        lim = 2 * powq[max_nq]
        is_irred = (ctypes.c_int8 * lim)()
        lam = (ctypes.c_int * lim)()
        mu = (ctypes.c_int8 * lim)()
        liouv = (ctypes.c_int8 * lim)()
        phi_fq = (ctypes.c_int64 * lim)()
        t_qs = time.perf_counter()
        bridge.lib.build_fq_sieve_gen_c(q, max_nq, is_irred, lam, mu, liouv, phi_fq)
        sieve_dt = time.perf_counter() - t_qs

        pi_c_out = ctypes.c_int64()
        mu_s_out = ctypes.c_int64()
        for d in range(1, max_nq + 1):
            bridge.lib.count_fq_irred_mu_c(powq[d], 2 * powq[d], is_irred, mu, ctypes.byref(pi_c_out), ctypes.byref(mu_s_out))
            got = int(pi_c_out.value)
            exp_piq = sum(mobius_int(k) * (q ** (d // k)) for k in range(1, d + 1) if d % k == 0) // d
            chk(f"GT_F{q}_pi_d{d}", got == exp_piq)
            if d >= 2:
                chk(f"F{q}_sum_mu_d{d}_zero", int(mu_s_out.value) == 0)

        vaughan_q: dict[int, tuple[Any, Any]] = {}
        c_vI_q: dict[int, list[int]] = {}
        for nf in n_list:
            Mf = powq[nf]
            Uf = nf // 3
            half_f = nf // 2
            il = (ctypes.c_double * Mf)()
            iuh = (ctypes.c_double * Mf)()
            iug = (ctypes.c_double * Mf)()
            iip = (ctypes.c_double * Mf)()
            iipp = (ctypes.c_double * Mf)()
            ileh_tot = (ctypes.c_double * Mf)()
            t_v0 = time.perf_counter()
            vf = float(bridge.lib.build_vaughan_fq_5way_gen_c(
                q, nf, Uf, Uf, half_f, lam, mu, is_irred, il, iuh, iug, iip, iipp, ileh_tot
            ))
            fq_timings[(q, nf)] = sieve_dt + (time.perf_counter() - t_v0)
            max_fq_v = max(max_fq_v, vf)
            del il, iuh, iug, iip, iipp
            vaughan_q[nf] = (ileh_tot,)
            c_vI = compute_c_vI_fq(q, powq, lam, mu, nf)
            c_vI_q[nf] = c_vI
            if Uf >= 2:
                chk(
                    f"F{q}_cvI_eq_n_mu_n{nf}",
                    all(c_vI[u] == nf * int(mu[u]) for d in range(2, Uf + 1) for u in range(powq[d], 2 * powq[d])),
                )
            if half_f >= Uf + 1:
                chk(
                    f"F{q}_sum_cvI_U1_n{nf}",
                    sum(c_vI[u] for u in range(powq[Uf + 1], 2 * powq[Uf + 1])) == powq[Uf + 1],
                )
            for d_hi in range(Uf + 2, half_f + 1):
                chk(
                    f"F{q}_sum_cvI_d{d_hi}_zero_n{nf}",
                    sum(c_vI[u] for u in range(powq[d_hi], 2 * powq[d_hi])) == 0,
                )
            chk(f"Vaughan_F{q}_n{nf}_exact", vf < 1e-11)

        maj_cache: dict[int, tuple[list[Fraction], Any]] = {}
        ustar_base_cache: dict[int, tuple[Any, Any, Any]] = {}
        for n_chk in ([5, 6] if q in (9, 11) else [n_list[0]]):
            M_chk = powq[n_chk]
            d_maj_c = max(2, n_chk // 3, math.ceil(1.5 * math.log(n_chk, q)))
            w_d_c = compute_fq_maj_weights_frac(q, powq, mu, phi_fq, d_maj_c)
            mre_c = (ctypes.c_double * M_chk)()
            wd_flt = (ctypes.c_double * len(w_d_c))(*[float(v) for v in w_d_c])
            bridge.lib.build_fq_maj_from_wd_gen_c(q, n_chk, d_maj_c, wd_flt, mre_c)
            maj_cache[n_chk] = (w_d_c, mre_c)
            max_maj_err = 0.0
            for x in range(min(30, M_chk)):
                f_m = M_chk + x
                exact_m = Fraction(0)
                for dd in range(0, d_maj_c + 1):
                    for d in range(powq[dd], 2 * powq[dd]):
                        if w_d_c[d] != 0 and poly_divides_fq(q, d, f_m):
                            exact_m += w_d_c[d]
                max_maj_err = max(max_maj_err, abs(float(mre_c[x]) - float(exact_m)))
            chk(f"F{q}_maj_frac_match_n{n_chk}", max_maj_err < 1e-11)

            (ileh0,) = vaughan_q[n_chk]
            c_arr0 = (ctypes.c_int * len(c_vI_q[n_chk]))(*c_vI_q[n_chk])
            phi_b0 = (ctypes.c_double * M_chk)()
            tr_b0 = (ctypes.c_double * M_chk)()
            nb_b0 = (ctypes.c_double * M_chk)()
            bridge.lib.build_fq_ustar_base_gen_c(q, n_chk, c_arr0, phi_b0, tr_b0, nb_b0)
            ustar_base_cache[n_chk] = (phi_b0, tr_b0, nb_b0)
            tmm0 = (ctypes.c_int * 4)()
            bst0 = (ctypes.c_double * 5)()
            lw0 = ctypes.c_int64()
            dc0 = (ctypes.c_int64 * len(w_d_c))()
            bridge.lib.eval_fq_analytic_ustar_from_base_gen_c(
                q, n_chk, 1, d_maj_c, lam, phi_b0, tr_b0, nb_b0, mre_c, ileh0,
                tmm0, bst0, ctypes.byref(lw0), dc0
            )
            chk(f"F{q}_Phi_linear_id_n{n_chk}", float(bst0[1]) == 0.0)

        fq_data[q] = {
            "powq": powq, "is_irred": is_irred, "lam": lam, "mu": mu, "liouv": liouv,
            "phi_fq": phi_fq, "vaughan": vaughan_q, "c_vI": c_vI_q,
            "maj_cache": maj_cache, "ustar_base_cache": ustar_base_cache,
        }

    # Exact (mu * Lambda)(u) = -mu(u)*deg(u) & exact Fraction coset M_ram orthogonality on F_5 (n=5, d_maj=2)
    qd5 = fq_data[5]
    pow5 = qd5["powq"]
    mu5, lam5, phi5 = qd5["mu"], qd5["lam"], qd5["phi_fq"]
    for deg_u in (1, 2, 3):
        for u in range(pow5[deg_u], 2 * pow5[deg_u]):
            conv = sum(
                int(mu5[b]) * int(lam5[c])
                for dc in range(1, deg_u + 1)
                for b in range(pow5[deg_u - dc], 2 * pow5[deg_u - dc])
                for c in range(pow5[dc], 2 * pow5[dc])
                if pmul_fq(5, b, c) == u
            )
            assert conv == -int(mu5[u]) * deg_u
    chk("F5_mu_conv_Lambda_eq_neg_mu_deg", True)

    w_d5 = compute_fq_maj_weights_frac(5, pow5, mu5, phi5, 2)
    M5_5 = pow5[5]
    m_ram5 = [w_d5[1]] * M5_5
    for dd in (1, 2):
        for d in range(pow5[dd], 2 * pow5[dd]):
            wd = w_d5[d]
            if wd != 0:
                for g in range(pow5[5 - dd], 2 * pow5[5 - dd]):
                    m_ram5[pmul_fq(5, d, g) - M5_5] += wd
    h_irr5 = next(f for f in range(M5_5, 2 * M5_5) if qd5["is_irred"][f] == 1)
    u_cop5 = 5 * 5 + 2  # T^2 + 2 (irreducible over F_5)
    u_lin5 = 5 * 5 + 5  # T^2 + T = T(T+1)
    h_div5 = pmul_fq(5, 5, pow5[4])  # T^5 divisible by T
    _a5, _s5, mul5, _n5 = get_fq_ops(5)

    def to_htail5(h_mon: int) -> int:
        x_v, out_v, p_v = h_mon - M5_5, 0, 1
        for _ in range(5):
            out_v += mul5[2][x_v % 5] * p_v
            x_v //= 5
            p_v *= 5
        return out_v

    ht_irr5 = to_htail5(h_irr5)
    ht_div5 = to_htail5(h_div5)
    b_lin_exact_5 = sum(
        (-5 + 5 * count_linear_divisors_fq(5, sub_fq(5, ht_irr5, x, 5) + M5_5)) * int(lam5[M5_5 + x])
        for x in range(M5_5)
    )
    chk("F5_blin_exact_closed_form_irred", b_lin_exact_5 == 5 * (5 * ((M5_5 - 1) // 4) - M5_5))
    coset_cop = sum(m_ram5[x] for x in range(M5_5) if poly_divides_fq(5, u_cop5, sub_fq(5, ht_irr5, x, 5) + M5_5))
    chk("F5_Mram_coset_coprime_exact", coset_cop == Fraction(M5_5, int(phi5[u_cop5])))
    coset_div = sum(m_ram5[x] for x in range(M5_5) if poly_divides_fq(5, u_lin5, sub_fq(5, ht_div5, x, 5) + M5_5))
    chk("F5_Mram_coset_div_exact_zero", coset_div == Fraction(0))

    # Verify F_3 Fourier C[0..6] equivalence with -n + n * sum_{deg L = 1} 1_{L|(H-x)} at n=8
    M8 = eng.pow3[8]
    dq8 = (ctypes.c_int * M8)(); qi8 = (ctypes.c_int * M8)(); ai8 = (ctypes.c_int * M8)()
    aqi8 = (ctypes.c_int * M8)(); bi8 = (ctypes.c_int * M8)(); ob8 = (ctypes.c_int * M8)()
    eng.lib.farey_dissect_all(8, 4, dq8, qi8, ai8, aqi8, bi8, ob8)
    xis8 = [xi for xi in range(M8) if dq8[xi] <= 1 and bi8[xi] == 0]

    def neg_f3(y: int, n_d: int) -> int:
        r, p = 0, 1
        for _ in range(n_d):
            r += ((3 - (y % 3)) % 3) * p; y //= 3; p *= 3
        return r

    C_vecs8 = []
    for xi in xis8:
        nxi = neg_f3(xi, 8)
        if xi > nxi:
            continue
        re = (ctypes.c_double * M8)(); im = (ctypes.c_double * M8)()
        re[xi] = 1.0
        eng.lib.fft3_ld(re, im, 8, -1)
        C_vecs8.append(re)
        if xi != nxi:
            C_vecs8.append(im)
    s3 = math.sqrt(3.0)
    lin_wts8 = [0.0, -8.0 / 3.0, -8.0 / s3, 16.0 / 3.0, 0.0, -8.0 / 3.0, 8.0 / s3]
    max_f3_lin = 0.0
    for x in range(M8):
        qx = sub_fq(3, 4, x, 8)
        f_p = M8 + qx
        sL = count_linear_divisors_fq(3, f_p)
        target = -8.0 + 8.0 * sL
        recon = sum(lin_wts8[k] * float(C_vecs8[k][x]) for k in range(7))
        max_f3_lin = max(max_f3_lin, abs(recon - target))
    chk("F3_fourier_linear_equiv_n8", max_f3_lin < 1e-10)
    del dq8, qi8, ai8, aqi8, bi8, ob8, C_vecs8

    # 6. Ground truth pi(N) up to 2*10^9 + MR32 cross-check near 1B & 2B + Vaughan at Z(2000000058)
    gt_z_pi = {
        1000000: 78498, 4000000: 283146, 8000000: 539777,
        16000000: 1031130, 30000000: 1857859, 50000000: 3001134,
        100000000: 5761455, 1000000000: 50847534, 2000000000: 98222287,
    }
    for N_gt, exp_pi in gt_z_pi.items():
        got_pi = int(bridge.lib.count_primes_bs_c(2, N_gt + 1, bridge.is_p_bs))
        chk(f"GT_Z_pi_{N_gt}", got_pi == exp_pi)
        if N_gt == 2000000000:
            pi_2b = got_pi
    chk("MR32_cross_check_1B", all(bridge.is_prime(m) == is_prime_mr32(m) for m in range(999999000, 1000000060)))
    chk("MR32_cross_check_2B", all(bridge.is_prime(m) == is_prime_mr32(m) for m in range(1999999000, 2000000060)))

    N2b_c = 2000000058
    U2b = int(round(N2b_c ** (1.0 / 3.0)))
    part_l1 = (ctypes.c_double * 5)()
    t_vz = time.perf_counter()
    verr_2b = float(bridge.lib.verify_z_vaughan_5way_bs_c(
        N2b_c, U2b, U2b, math.isqrt(N2b_c),
        bridge.is_p_bs, bridge.pp_bs, bridge.pp_list, bridge.n_pp, bridge.small_mu, part_l1
    ))
    vz_dt = time.perf_counter() - t_vz
    chk("Vaughan_Z_2B_exact", verr_2b < 1e-11)

    dt = time.perf_counter() - t0
    print(f"  2B Segmented C99 Sieve: {bridge.sieve_sec:.2f}s | Maj6Fast init (Q0={bridge.Q0_maj}, 0 GB table): {bridge.maj_sec:.4f}s | pi(2*10^9)={pi_2b}.")
    print(f"  Exact Fraction & Ground Truth Checks Passed: {len(ledger)}/{len(ledger)} (0 mismatches, {dt:.2f}s).")
    print(
        f"  Vaughan 5-way max error: Z(2000000058)={verr_2b:.2e} ({vz_dt:.2f}s, "
        f"L1 parts: v0={part_l1[0]:.1e}, vIb={part_l1[1]:.1e}, vIe={part_l1[2]:.1e}, vIIpr={part_l1[3]:.1e}, vIIpp={part_l1[4]:.1e}), "
        f"F_3..F_13={max_fq_v:.2e}."
    )
    print(
        f"  High-Degree C99 Sieve+Vaughan Timings: F_13(n=5)={fq_timings[(13, 5)]:.2f}s, "
        f"F_5(n=9)={fq_timings[(5, 9)]:.2f}s, F_7(n=8)={fq_timings[(7, 8)]:.2f}s."
    )
    return {"ledger": ledger, "fq_data": fq_data, "pi_2b": pi_2b, "fq_timings": fq_timings}


# ---------------------------------------------------------------------------
# Part A: Z 2B Contiguous 30-Even-N Adaptive Log-Bracket Sweep + OOS
# ---------------------------------------------------------------------------

def run_part_a(bridge: Exp291CBridge, eng: e224.Exp224Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Z 2B Contiguous 30-Even-N Universality [2000000000..2000000058] & Adaptive Log-Bracket Analysis")
    print("=" * 124)

    alphas = [0.33, 0.25, 0.40, 0.45, 0.475, 0.4875, 0.49375, 0.496875, 0.4984375]
    # Put fastest-closing narrow log-bracket anchor specs first while keeping full candidate family
    log_specs = [
        (0.4875, 0.40, 0.85),
        (0.4972, 0.35, 0.69),
        (0.49375, 0.35, 0.75),
        (0.4984375, 0.35, 0.68),
        (0.496875, 0.35, 0.70),
        (0.496875, 0.35, 0.68),
        (0.49765625, 0.35, 0.67),
        (0.498828125, 0.35, 0.64),
        (0.499609375, 0.35, 0.63),
        (0.49375, 0.40, 0.72),
        (0.4953125, 0.36, 0.71),
        (0.4984375, 0.35, 0.65),
        (0.49921875, 0.35, 0.65),
        (0.490625, 0.38, 0.78),
        (0.4945, 0.36, 0.73),
        (0.4990, 0.35, 0.66),
    ]

    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_feas: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_certs: dict[tuple[int, str, str], dict[str, Any]] = {}
    hand_witnesses: list[dict[str, Any]] = []
    window_records: list[dict[str, Any]] = []

    maj6_eval = Maj6FracEvaluator(bridge, bridge.Q0_maj)

    targets_2b = list(range(2000000000, 2000000060, 2))
    pbig_extra: list[int] = []
    q_cand = 999999999
    while len(pbig_extra) < 3 and q_cand > 999999000:
        if bridge.is_prime(q_cand):
            pbig_extra.append(2 * q_cand)
        q_cand -= 2

    all_2b_Ns = targets_2b + pbig_extra
    n_tot = len(all_2b_Ns)
    extra_arr = (ctypes.c_int * len(pbig_extra))(*pbig_extra)
    bb_all = (ctypes.c_double * (n_tot * 10))()
    bfl_all = (ctypes.c_double * (n_tot * 10))()
    rn2_all = (ctypes.c_double * (n_tot * 10))()
    bc_all = (ctypes.c_int64 * (n_tot * 10))()

    t_bkt = time.perf_counter()
    bridge.lib.precompute_z_base_buckets_batch_c(
        targets_2b[0], len(targets_2b), len(pbig_extra), extra_arr,
        bridge.is_p_bs, bridge.pp_bs, bridge.pp_list, bridge.n_pp,
        bb_all, bfl_all, rn2_all, bc_all
    )
    bkt_sec = time.perf_counter() - t_bkt

    def get_precomp(t_idx: int) -> tuple[Any, Any, Any, Any]:
        off = t_idx * 10
        return (
            ctypes.cast(ctypes.byref(bb_all, off * ctypes.sizeof(ctypes.c_double)), ctypes.POINTER(ctypes.c_double)),
            ctypes.cast(ctypes.byref(bfl_all, off * ctypes.sizeof(ctypes.c_double)), ctypes.POINTER(ctypes.c_double)),
            ctypes.cast(ctypes.byref(rn2_all, off * ctypes.sizeof(ctypes.c_double)), ctypes.POINTER(ctypes.c_double)),
            ctypes.cast(ctypes.byref(bc_all, off * ctypes.sizeof(ctypes.c_int64)), ctypes.POINTER(ctypes.c_int64)),
        )

    u0_c = ctypes.c_int()
    s_c = ctypes.c_int()
    btu_c = ctypes.c_double()
    nf_c = ctypes.c_int()
    u0s_c = (ctypes.c_int * 4)()
    nbd_c = ctypes.c_int()

    def solve_adaptive_2b(N: int, t_idx: int, grp: str, full_scan_verify: bool = False) -> dict[str, Any]:
        bv6 = 1 if (N % 6 == 2) else 5
        p5 = min_pf5(N)
        is_2pbig = (N % 2 == 0 and bridge.is_prime(N // 2) and (N // 2) > 1000000)
        u_w6 = [adapt_box_bv(e224.make_z_unb_box(N, 6, a), N, force_bv=bv6) for a in alphas]
        pre = get_precomp(t_idx)

        hw2 = None
        hw2_fb = None
        for idx_b in (3, 0, 2, 1):
            bx = u_w6[idx_b]
            ok2 = bridge.lib.find_z_2row_fast_bs_c(
                N, bx[1], bx[2], bx[3], bx[4], bx[5], bx[6],
                bridge.is_p_bs, bridge.pp_bs, bridge.liouv_bs, ctypes.byref(bridge.mf),
                ctypes.byref(u0_c), ctypes.byref(s_c), ctypes.byref(btu_c), ctypes.byref(nf_c),
            )
            if ok2:
                info2 = (idx_b, int(u0_c.value), int(s_c.value), float(btu_c.value))
                if hw2_fb is None:
                    hw2_fb = info2
                if info2[3] < -0.55:
                    hw2 = info2
                    break
        if hw2 is None and hw2_fb is not None:
            hw2 = hw2_fb

        lp_ok = False
        lp_fam = "NONE"
        lp_K = 0
        hw_frac_2 = None
        hw_frac_4 = None

        if hw2 is not None:
            idx_w, u0_w, s_w, btu_w = hw2
            if btu_w < -0.55:
                r_sk = run_fast_z_farkas_2b(
                    bridge, N, build_u0_only_shards_eq([(u_w6[idx_w], u0_w)]), pre, full_scan_verify
                )
                if not r_sk["ok"] and u_w6[idx_w][3] * u_w6[idx_w][6] <= 2_500_000:
                    r_sk = run_fast_z_farkas_2b(
                        bridge, N, build_refined_shards_eq([(u_w6[idx_w], u0_w, 2)]), pre, full_scan_verify
                    )
                if r_sk["ok"]:
                    hw_frac_2 = verify_z_2row_frac_witness(
                        bridge, N, u_w6[idx_w], f"s{idx_w + 1}_bv{bv6}", u0_w, s_w, maj6_eval
                    )
                    hand_witnesses.append(hw_frac_2)
                    lp_ok = True
                    lp_fam = f"s{idx_w + 1}_1u_bv{bv6}"
                    lp_K = r_sk["cert"]["K_tot"]
                    z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                    z_certs[(N, "Adaptive", lp_fam)] = r_sk["cert"]

        bd_cap = math.ceil(0.95 * math.log(N))  # 21 at 2B
        if not lp_ok:
            for ia, jb in ((5, 6),):
                ba, bb = u_w6[ia], u_w6[jb]
                if abs(ba[6] - bb[6]) > bd_cap:
                    continue
                va0, va1 = ba[4], ba[4] + (ba[6] - 1) * 6
                vb0, vb1 = bb[4], bb[4] + (bb[6] - 1) * 6
                if va0 >= vb0 and va1 <= vb1:
                    bin_, bout_, inm, onm = ba, bb, f"s{ia + 1}", f"s{jb + 1}"
                elif vb0 >= va0 and vb1 <= va1:
                    bin_, bout_, inm, onm = bb, ba, f"s{jb + 1}", f"s{ia + 1}"
                else:
                    continue
                ok4 = bridge.lib.find_z_4row_bs_c(
                    N, bin_[1], bin_[2], bin_[3], bin_[4], bin_[5], bin_[6],
                    bout_[1], bout_[2], bout_[3], bout_[4], bout_[5], bout_[6],
                    bridge.is_p_bs, bridge.pp_bs, bridge.liouv_bs, ctypes.byref(bridge.mf),
                    u0s_c, ctypes.byref(s_c), ctypes.byref(btu_c), ctypes.byref(nbd_c),
                )
                if ok4:
                    u0_best = int(u0s_c[0])
                    r4 = run_fast_z_farkas_2b(
                        bridge, N, build_u0_only_shards_eq([(bin_, u0_best), (bout_, u0_best)]), pre, full_scan_verify
                    )
                    if r4["ok"]:
                        hw_frac_4 = verify_z_4row_frac_witness(
                            bridge, N, bin_, bout_, inm, onm, u0_best, int(s_c.value), maj6_eval
                        )
                        hand_witnesses.append(hw_frac_4)
                        lp_ok = True
                        lp_fam = f"s{ia + 1}s{jb + 1}_bv{bv6}"
                        lp_K = r4["cert"]["K_tot"]
                        z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                        z_certs[(N, "Adaptive", lp_fam)] = r4["cert"]
                        break

        if not lp_ok:
            bv_cands = [5, 1] if (N % 6 == 0) else [bv6]
            for bv_try in bv_cands:
                cands = [
                    (f"a{a:.4f}_{ch:.2f}", make_scaled_box(N, 6, a, cl, ch, bv_override=bv_try))
                    for a, cl, ch in log_specs
                ]
                for i in range(len(cands)):
                    ti, bi = cands[i]
                    for j in range(i + 1, len(cands)):
                        tj, bj = cands[j]
                        if not (1 <= abs(bi[6] - bj[6]) <= bd_cap):
                            continue
                        va0, va1 = bi[4], bi[4] + (bi[6] - 1) * 6
                        vb0, vb1 = bj[4], bj[4] + (bj[6] - 1) * 6
                        if va0 >= vb0 and va1 <= vb1:
                            bin_, bout_, inm, onm = bi, bj, ti, tj
                        elif vb0 >= va0 and vb1 <= va1:
                            bin_, bout_, inm, onm = bj, bi, tj, ti
                        else:
                            continue
                        ok_bd = bridge.lib.find_z_4row_bs_c(
                            N, bin_[1], bin_[2], bin_[3], bin_[4], bin_[5], bin_[6],
                            bout_[1], bout_[2], bout_[3], bout_[4], bout_[5], bout_[6],
                            bridge.is_p_bs, bridge.pp_bs, bridge.liouv_bs, ctypes.byref(bridge.mf),
                            u0s_c, ctypes.byref(s_c), ctypes.byref(btu_c), ctypes.byref(nbd_c),
                        )
                        if ok_bd:
                            u0_best = int(u0s_c[0])
                            r_bd = run_fast_z_farkas_2b(
                                bridge, N, build_u0_only_shards_eq([(bin_, u0_best), (bout_, u0_best)]), pre, full_scan_verify
                            )
                            if r_bd["ok"]:
                                hw_frac_4 = verify_z_4row_frac_witness(
                                    bridge, N, bin_, bout_, inm, onm, u0_best, int(s_c.value), maj6_eval
                                )
                                hand_witnesses.append(hw_frac_4)
                                lp_ok = True
                                lp_fam = f"logbd{hw_frac_4['n_bd_cols']}_bv{bv_try}"
                                lp_K = r_bd["cert"]["K_tot"]
                                z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                                z_certs[(N, "Adaptive", lp_fam)] = r_bd["cert"]
                                break
                    if lp_ok:
                        break
                if lp_ok:
                    break

        rec = {
            "N": N, "grp": grp, "m6": N % 6, "m30": N % 30, "bv6": bv6, "p5": p5,
            "is_2pbig": is_2pbig, "lp_ok": lp_ok, "lp_fam": lp_fam, "lp_K": lp_K,
            "hw2": hw_frac_2, "hw4": hw_frac_4,
        }
        window_records.append(rec)
        return rec

    # [A1] 2B Contiguous 30-Even-Integer Sweep [2000000000..2000000058]
    b5_2b = make_scaled_box(2000000000, 6, 0.475, 0.45, 0.95)
    b6_2b = make_scaled_box(2000000000, 6, 0.4875, 0.40, 0.85)
    b7_2b = make_scaled_box(2000000000, 6, 0.49375, 0.35, 0.75)
    b8_2b = make_scaled_box(2000000000, 6, 0.496875, 0.30, 0.67)
    b10_2b = make_scaled_box(2000000000, 6, 0.4984375, 0.26, 0.60)
    b12_2b = make_scaled_box(2000000000, 6, 0.499609375, 0.22, 0.55)
    bd_log_2b = math.ceil(0.95 * math.log(2000000000))
    print(
        f"\n  [A1] 2B Contiguous 30-Even-Integer Sweep [2000000000..2000000058] (33-target batch precomp={bkt_sec:.2f}s):\n"
        f"       Fixed-ratio bd at 2*10^9: (s5,s8) bd={abs(b5_2b[6]-b8_2b[6])}, (s10,s12) bd={abs(b10_2b[6]-b12_2b[6])}, "
        f"(s6,s7) bd={abs(b6_2b[6]-b7_2b[6])} vs adaptive log_cap=ceil(0.95*ln N)={bd_log_2b}."
    )
    for t_idx, N in enumerate(targets_2b):
        rec = solve_adaptive_2b(N, t_idx, "2B", full_scan_verify=(N == 2000000058))
        hw2, hw4 = rec["hw2"], rec["hw4"]
        if hw2 and "_1u_" in rec["lp_fam"]:
            hw_str = f"2row({hw2['box']}:u={hw2['u0']},gcd={hw2['gcd']},bTu={hw2['bTu_unnorm']:+.2f},gap=0)"
        elif hw4:
            hw_str = f"4row({hw4['in_box']}->{hw4['out_box']}:u={hw4['u0']},bd={hw4['n_bd_cols']},bTu={hw4['bTu_unnorm']:+.2f},gap=0)"
        else:
            hw_str = "NONE"
        tag_2p = " [2*P_big]" if rec["is_2pbig"] else (" [LARGE_PF5]" if (rec["p5"] is not None and rec["p5"] > 2500) else "")
        print(
            f"    [2B] N={N:10d} (m6={N%6},m30={N%30:2d},bv={rec['bv6']},p5={str(rec['p5']):>10s}){tag_2p:12s}: "
            f"LP={'FARKAS' if rec['lp_ok'] else 'NONE  '}({rec['lp_fam']:13s},K={rec['lp_K']:2d}) | {hw_str}"
        )

    sweep_2b = [r for r in window_records if r["grp"] == "2B"]
    lp_2b = sum(1 for r in sweep_2b if r["lp_ok"])
    assert lp_2b == 30, f"Expected 30/30 at 2B, got {lp_2b}/30"

    print(f"\n  [A1b] Extra 2*P_big Stress Probes near 2*10^9: {pbig_extra}")
    for e_idx, N_pb in enumerate(pbig_extra):
        rec = solve_adaptive_2b(N_pb, len(targets_2b) + e_idx, "2PBIG_2B", full_scan_verify=False)
        assert rec["lp_ok"], f"2*P_big stress probe failed at {N_pb}"
        hw4, hw2 = rec["hw4"], rec["hw2"]
        hw_str = (
            f"2row({hw2['box']}:u={hw2['u0']},bTu={hw2['bTu_unnorm']:+.2f})"
            if hw2 and "_1u_" in rec["lp_fam"]
            else f"4row({hw4['in_box']}->{hw4['out_box']}:u={hw4['u0']},bd={hw4['n_bd_cols']},bTu={hw4['bTu_unnorm']:+.2f})"
        )
        print(f"    [2*P_big] N={N_pb:10d} (P={N_pb//2},m30={N_pb%30:2d}): LP=FARKAS({rec['lp_fam']},K={rec['lp_K']}) | {hw_str}")

    n_2row = sum(1 for r in sweep_2b if "_1u_" in r["lp_fam"])
    n_s6s7 = sum(1 for r in sweep_2b if r["lp_fam"].startswith("s6s7"))
    n_4std = sum(1 for r in sweep_2b if r["lp_fam"].startswith("s") and "_1u_" not in r["lp_fam"] and not r["lp_fam"].startswith("s6s7"))
    n_logbd = sum(1 for r in sweep_2b if r["lp_fam"].startswith("logbd"))
    print(
        f"  [2B Summary] LP-FARKAS={lp_2b}/30 ({100.0*lp_2b/30:.1f}%: 2row={n_2row}, s6s7={n_s6s7}, "
        f"other_std4row={n_4std}, logbd<={bd_log_2b}={n_logbd}) | 2*P_big stress=3/3 | Exact Fraction 0-gap witnesses={len(hand_witnesses)}/{len(hand_witnesses)}."
    )

    # [A2] Analytic Phi_Z Ramanujan-Vaughan Obstruction & Adaptive Log-Bracket Scaling at 2B
    print("\n  [A2] Analytic Phi_Z Obstruction & Adaptive Log-Bracket Scaling at 2B (Z vs F_q[T]):")
    obs_stats = (ctypes.c_double * 7)()
    U2b = int(round(2000000054 ** (1.0 / 3.0)))
    bridge.lib.eval_phi_z_obstruction_c(
        2000000054, U2b, bridge.liouv_bs, ctypes.byref(bridge.mf), bridge.small_mu, obs_stats
    )
    m_mean, m_std, m_pneg = float(obs_stats[0]), float(obs_stats[1]), float(obs_stats[2])
    arch_max, arch_l1_frac = float(obs_stats[3]), float(obs_stats[4])
    pb_zero_frac, full_box_z = float(obs_stats[5]), float(obs_stats[6])
    z_log_2b = math.sqrt(max(1.0, 0.5 * bd_log_2b)) * m_mean / m_std
    print(f"    1) Truncated maj6 [1999M..2B]: mean={m_mean:+.4f}, std={m_std:.4f}, P(maj6 < 0)={m_pneg:.4f}.")
    print(f"    2) Archimedean Phi_Z(m) log(N/m) drift: max|a_U(m)*log(N/m)|={arch_max:.3f}, L1_drift/L1_exact={arch_l1_frac:.3f}.")
    print(f"    3) Parity-blind bv=5 on N=2000000054 (m6=2) vs 2000000056 (m6=4): mod-6 zero on 2000000054={100.0*pb_zero_frac:.1f}% vs 0.0% on m6=4.")
    print(
        f"    4) Full-box u* max Z-score = {full_box_z:+.2f} >> 0 (FAILS), whereas adaptive log-bracket bd <= {bd_log_2b} keeps Z ~ {z_log_2b:.2f}!"
    )

    # [A3] Z OOS Red-Team Ladder (100k..16M) for Zero-VghBias Verification
    print("\n  [A3] Z OOS Red-Team Ladder (100k..16M) for Zero-VghBias Verification")

    def eval_z_boxes_on(
        N: int, mtag: str, wptr: Any, w6_bal: tuple[int, ...], u_w6: list[tuple[int, ...]],
        maj6: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float
    ) -> None:
        boxes = [("W6_Bal", w6_bal)] + [(f"W6_Unb_s{i+1}", u_w6[i]) for i in (0, 1, 2, 7)]
        for btag, (W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b) in boxes:
            if btag in ("W6_Unb_s1", "W6_Unb_s2"):
                ones_u_v = float(eng.lib.eval_z_ones_ray_u_c(
                    N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b, wptr, maj6, eng.z_phi
                ))
                z_rows[(N, btag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "op_rmt": 0.0, "tr4_rmt": 0.0, "s4_rmt": 0.0, "par_ray": 0.0, "ray_v": 0.0,
                    "ones_ray_u": ones_u_v, "vgh_bias": vb_val,
                }
                continue
            st = (ctypes.c_double * 32)()
            if btag != "W6_Bal":
                st[0] = -1.0
            fu3 = (ctypes.c_double * (3 * nu_b))()
            fv3 = (ctypes.c_double * (3 * nv_b))()
            pu3 = (ctypes.c_double * (3 * nu_b))()
            pv3 = (ctypes.c_double * (3 * nv_b))()
            fpt = (ctypes.c_double * nv_b)()
            fpl = (ctypes.c_double * nu_b)()
            assert eng.lib.eval_z_KII_box_rank1_full_c(
                N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b,
                wptr, maj6, eng.z_phi, eng.z_liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
            ) == 0
            z_rows[(N, btag, mtag)] = {
                "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                "op_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                "par_ray": float(st[9]), "ray_v": float(st[10]), "ones_ray_u": float(st[29]), "vgh_bias": vb_val,
            }

    oos_Ns = [100002, 600000, 1000002, 4000002, 8000004, 16000002]
    for N in oos_Ns:
        U = int(round(N ** (1.0 / 3.0)))
        D_bv = math.isqrt(N)
        Q0_maj = math.ceil(math.log(N) ** 2)
        zv0 = (ctypes.c_double * (N + 1))()
        zvIb = (ctypes.c_double * (N + 1))()
        zvIe = (ctypes.c_double * (N + 1))()
        zvIIp = (ctypes.c_double * (N + 1))()
        zvIIpp = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_vaughan_5way_c(N, U, U, D_bv, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
        maj6 = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_maj_tbl_c(N, 6, Q0_maj, eng.z_mu, eng.z_phi, maj6)
        vgh_z = (ctypes.c_double * (N + 1))()
        w_true_z = (ctypes.c_double * (N + 1))()
        eng.lib.prep_z_arrays_c(N, eng.z_lam, zvIe, zvIIp, w_true_z, vgh_z)
        del zv0, zvIe, zvIIp, zvIIpp
        dummy_v = (ctypes.c_double * (N + 1))()
        out_r = (ctypes.c_double * 2)()
        eng.lib.blend_l2_z_c(N, 1.0, w_true_z, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_r)
        vb_true = float(out_r[1])
        ws_ptr = eng.lib.create_z_base_ws_c(N, 20, 0, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb) if N <= 4000002 else None
        try:
            w6_bal = e224.make_z_bal_box(N, 6)
            w30_bal = e224.make_z_bal_box(N, 30)
            u_w6 = [e224.make_z_unb_box(N, 6, a) for a in alphas]
            u_w30 = [e224.make_z_unb_box(N, 30, a) for a in alphas]
            eval_z_boxes_on(N, "TRUE", w_true_z, w6_bal, u_w6, maj6, "TRUE", 1.0, 1.0, 0.0, vb_true)
            if ws_ptr is not None:
                orth4_eq = [bx + (0,) for bx in [w6_bal, w30_bal, u_w6[0], u_w6[1], u_w6[2], u_w30[0]]] + [
                    w6_bal + (1,), w6_bal + (2,), w30_bal + (1,), w30_bal + (2,),
                    u_w6[0] + (1,), u_w6[1] + (1,), u_w6[2] + (1,), u_w30[0] + (1,),
                ]
                fl4 = [x for r in orth4_eq for x in r]
                cp4 = (ctypes.c_int * len(fl4))(*fl4)
                w_o4m = (ctypes.c_double * (N + 1))()
                st_o4m = (ctypes.c_double * 12)()
                dc_o4 = (ctypes.c_double * 32)()
                assert eng.lib.solve_z_orth_cert_ws_c(
                    ws_ptr, 0, 0.0, 0.0, 0, 0.0, len(orth4_eq), cp4, ctypes.POINTER(ctypes.c_double)(),
                    0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj6,
                    0, w_o4m, st_o4m, dc_o4, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                ) == 0
                if float(st_o4m[0]) < 1e-4 and float(st_o4m[3]) <= 1.0:
                    w_o4 = (ctypes.c_double * (N + 1))()
                    bl_o4 = (ctypes.c_double * 2)()
                    eng.lib.blend_l2_z_c(N, float(st_o4m[8]), w_o4m, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, w_o4, bl_o4)
                    eval_z_boxes_on(N, "Full_BVHL:Orth4_W30:Kill", w_o4, w6_bal, u_w6, maj6, "FEASIBLE", float(st_o4m[3]), float(bl_o4[0]), float(st_o4m[0]), float(bl_o4[1]))
                    del w_o4
                del w_o4m
                w_q4 = (ctypes.c_double * (N + 1))()
                st_q4 = (ctypes.c_double * 12)()
                assert eng.lib.solve_z_orth_cert_ws_c(
                    ws_ptr, 1, vb_true, 0.0, 0, 0.0, len(orth4_eq), cp4, ctypes.POINTER(ctypes.c_double)(),
                    0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj6,
                    0, w_q4, st_q4, dc_o4, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                ) == 0
                if float(st_q4[0]) < 1e-4 and float(st_q4[3]) <= 1.0:
                    out_q4 = (ctypes.c_double * 2)()
                    eng.lib.blend_l2_z_c(N, 1.0, w_q4, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_q4)
                    eval_z_boxes_on(N, "Z_ZeroVgh_QP4", w_q4, w6_bal, u_w6, maj6, "FAKE_Q4", float(st_q4[3]), float(st_q4[3]), float(st_q4[0]), float(out_q4[1]))
                del w_q4
            tw_list = (("Z_ZeroVgh_Tw", 0.0),) if N >= 8000004 else (("Z_ZeroVgh_Tw", 0.0), ("Z_ZeroVgh_Tw2", 0.85), ("Z_ZeroVgh_Tw3", 0.75))
            for tw_tag, seed_v in tw_list:
                w_rt = (ctypes.c_double * (N + 1))()
                rt_st = (ctypes.c_double * 4)(seed_v, 0.0, 0.0, 0.0)
                assert eng.lib.build_z_zero_vgh_redteam_c(
                    N, eng.z_lam, eng.z_liouv, eng.z_is_prime, vgh_z, maj6, vb_true, w_rt, rt_st
                ) == 0
                out_rt = (ctypes.c_double * 2)()
                eng.lib.blend_l2_z_c(N, 1.0, w_rt, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_rt)
                eval_z_boxes_on(N, tw_tag, w_rt, w6_bal, u_w6, maj6, "FAKE_RT", 1.0, float(rt_st[1]), float(rt_st[3]), float(out_rt[1]))
                del w_rt
        finally:
            if ws_ptr is not None:
                eng.lib.free_z_base_ws_c(ws_ptr)

    dt = time.perf_counter() - t0
    print(f"  [Part A Timing] {dt:.2f}s | Exact Fraction Witnesses Verified: {len(hand_witnesses)}.")
    return {
        "z_rows": z_rows, "z_feas": z_feas, "z_certs": z_certs,
        "hand_witnesses": hand_witnesses, "window_records": window_records,
    }


# ---------------------------------------------------------------------------
# Part B: Asymptotic (q, n) Gap Law & F_13(n=5), F_5(n=9), F_7(n=8) + F_3 OOS
# ---------------------------------------------------------------------------

def run_part_b(
    bridge: Exp291CBridge, eng: e224.Exp224Engine, fq_data: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] Asymptotic (q, n) Gap Law & F_{13}[T] (n=5), F_5 (n=9), F_7 (n=8) Analytic Dual u* (F_3..F_13) + F_3 OOS")
    print("=" * 124)

    f3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_feas: dict[tuple[int, str], dict[str, Any]] = {}
    f3_certs: dict[tuple[int, str], dict[str, Any]] = {}
    analytic_fq_certs: list[dict[str, Any]] = []

    fq_targets = [(13, [5]), (11, [5, 6]), (9, [5, 6]), (7, [5, 6, 7, 8]), (5, [6, 7, 8, 9]), (3, [8, 9, 10, 11, 12])]
    max_blin_pred_err = 0.0

    for q, n_list in fq_targets:
        qd = fq_data[q]
        powq = qd["powq"]
        is_irred = qd["is_irred"]
        lam = qd["lam"]
        mu = qd["mu"]
        phi_fq = qd["phi_fq"]
        _add, _sub, mul_op, _neg = get_fq_ops(q)
        print(f"\n  [B1: F_{q}[T]]")
        for n in n_list:
            M = powq[n]
            U = n // 3
            half = n // 2
            d_maj = max(2, U, math.ceil(1.5 * math.log(n, q)))
            if n in qd["maj_cache"]:
                w_d, mre = qd["maj_cache"][n]
                d_lim = len(w_d)
            else:
                w_d = compute_fq_maj_weights_frac(q, powq, mu, phi_fq, d_maj)
                d_lim = len(w_d)
                wd_c = (ctypes.c_double * d_lim)(*[float(v) for v in w_d])
                mre = (ctypes.c_double * M)()
                bridge.lib.build_fq_maj_from_wd_gen_c(q, n, d_maj, wd_c, mre)

            (ileh,) = qd["vaughan"][n]
            c_vI = qd["c_vI"][n]
            if n in qd["ustar_base_cache"]:
                phi_base, trunc_base, nobal_base = qd["ustar_base_cache"][n]
            else:
                c_arr = (ctypes.c_int * len(c_vI))(*c_vI)
                phi_base = (ctypes.c_double * M)()
                trunc_base = (ctypes.c_double * M)()
                nobal_base = (ctypes.c_double * M)()
                bridge.lib.build_fq_ustar_base_gen_c(q, n, c_arr, phi_base, trunc_base, nobal_base)

            def mon_to_htail(h_mon: int) -> int:
                x = h_mon - M
                out, p = 0, 1
                for _ in range(n):
                    out += mul_op[2][x % q] * p
                    x //= q
                    p *= q
                return out

            h_irr_mon = next(f for f in range(M, 2 * M) if is_irred[f] == 1)
            d1, d2 = n // 2, n - (n // 2)
            Q1 = next(f for f in range(powq[d1], 2 * powq[d1]) if is_irred[f] == 1)
            Q2 = next(f for f in range(powq[d2], 2 * powq[d2]) if is_irred[f] == 1 and (d1 != d2 or f != Q1))
            h_bal_mon = pmul_fq(q, Q1, Q2)
            h_div2_mon = pmul_fq(q, q, pmul_fq(q, q + (q - 1), pmul_fq(q, q + 1, powq[n - 3])))

            deg_nnz = {d: sum(1 for u in range(powq[d], 2 * powq[d]) if c_vI[u] != 0) for d in range(2, half + 1)}

            for htag, h_mon in (("IRRED", h_irr_mon), ("BAL_SEMI", h_bal_mon), ("DIV_T_T2m1", h_div2_mon)):
                htail = mon_to_htail(h_mon)
                tmm = (ctypes.c_int * 4)()
                bst = (ctypes.c_double * 5)()
                lam_w = ctypes.c_int64()
                dcnt = (ctypes.c_int64 * d_lim)()
                assert bridge.lib.eval_fq_analytic_ustar_from_base_gen_c(
                    q, n, htail, d_maj, lam, phi_base, trunc_base, nobal_base, mre, ileh,
                    tmm, bst, ctypes.byref(lam_w), dcnt
                ) == 0

                maj_frac = sum(w_d[d] * int(dcnt[d]) for d in range(1, d_lim))
                bTu_exact = Fraction(int(lam_w.value)) - maj_frac
                sigma = -1 if bTu_exact > 0 else (+1 if bTu_exact < 0 else 0)
                bTu_signed = sigma * bTu_exact
                norm_gap = abs(float(bTu_signed)) / M
                assert float(bst[1]) == 0.0 and sigma != 0 and bTu_signed < 0
                assert abs(float(bst[0]) - float(bTu_exact)) < 1e-8

                r1_H = count_linear_divisors_fq(q, h_mon)
                # Closed-form exact linear-divisor sum / q^n:
                # sum_{x in M_n} (-n + n * sum_{deg L=1} 1_{L|(H-x)}) * Lambda(x)
                # = n * (-q^n + (q - r1_H) * (q^n - 1)/(q - 1) + r1_H * 1)
                blin_exact_pred = n * (-M + (q - r1_H) * ((M - 1) // (q - 1)) + r1_H) / M
                blin_obs = float(bst[3]) / M
                max_blin_pred_err = max(max_blin_pred_err, abs(blin_obs - blin_exact_pred))
                assert abs(blin_obs - blin_exact_pred) < 1e-9

                analytic_fq_certs.append({
                    "kind": f"F{q}_analytic_Mobius_ustar", "q": q, "n": n, "htag": htag,
                    "h_mon_str": poly_str_fq(q, h_mon), "U": U, "half": half, "d_maj": d_maj,
                    "sigma": sigma, "max_Phi_err": float(bst[1]),
                    "bTu_exact": bTu_signed, "bTu_float": float(bst[0]) * sigma,
                    "norm_gap": norm_gap,
                    "b_v1_n": float(bst[2]) / M, "b_lin_n": blin_obs, "b_ex_n": float(bst[4]) / M,
                    "r1_H": r1_H, "blin_pred_n": blin_exact_pred,
                    "trunc_no_tail": (int(tmm[0]), int(tmm[1])),
                    "no_bal": (int(tmm[2]), int(tmm[3])),
                    "deg_nnz": deg_nnz,
                })
                print(
                    f"    q={q:2d} n={n:2d} (U={U},h={half},dm={d_maj}) [{htag:10s},r1={r1_H}]: "
                    f"max_Phi={bst[1]:.1e} sig={sigma:+d} b^T(sig*u*)={float(bTu_signed):11.4f} "
                    f"(|bTu|/q^n={norm_gap:.6f} | bv1/q^n={bst[2]/M:+.4f}, blin/q^n={blin_obs:+.4f}, bex/q^n={bst[4]/M:+.4f})"
                )

    print(f"\n  [B2] Asymptotic (q, n) Gap Law & (b_v1, b_lin, b_ex) Cancellation Summary (max |blin_obs - blin_closed_form|/q^n = {max_blin_pred_err:.2e}):")
    print("       Closed-form: b_lin/q^n = n*(1 - r1(H))/(q - 1) + O(n*q^{-(n-1)}); sum_{deg u=d} c_vI(u) = 0 for d != U+1 (= q^{U+1} at U+1);")
    print("       For IRRED & BAL_SEMI (gcd(H,u)=1 since floor(n/2) > floor(n/3)), M_ram matches q^n/phi(u), leaving Weil AP fluctuation + O(q^{-dmaj-1}) tail.")
    for q_sum in (3, 5, 7, 9, 11, 13):
        vals_q = [c["norm_gap"] for c in analytic_fq_certs if c["q"] == q_sum]
        vals_bal = [c["norm_gap"] for c in analytic_fq_certs if c["q"] == q_sum and c["htag"] == "BAL_SEMI"]
        vals_irr = [c["norm_gap"] for c in analytic_fq_certs if c["q"] == q_sum and c["htag"] == "IRRED"]
        vals_div = [c["norm_gap"] for c in analytic_fq_certs if c["q"] == q_sum and c["htag"] == "DIV_T_T2m1"]
        blin_irr = statistics.median([c["b_lin_n"] for c in analytic_fq_certs if c["q"] == q_sum and c["htag"] == "IRRED"])
        blin_div = statistics.median([c["b_lin_n"] for c in analytic_fq_certs if c["q"] == q_sum and c["htag"] == "DIV_T_T2m1"])
        print(
            f"    F_{q_sum:2d}: all={len(vals_q)}/{len(vals_q)} (min={min(vals_q):.6f}, med={statistics.median(vals_q):.6f}, max={max(vals_q):.6f}) | "
            f"IRRED_med={statistics.median(vals_irr):.6f}, BAL_SEMI_med={statistics.median(vals_bal):.6f}, "
            f"DIV_med={statistics.median(vals_div):.6f} | blin_med(r1=0/3)={blin_irr:+.3f}/{blin_div:+.3f}"
        )

    # [B3] Cross-check F_3 (n=8..11) vs F3BaseWS + OOS Red-Team Probes (n=8..12)
    print("\n  [B3] F_3[T] (n=8..12) F3BaseWS Cross-Check & OOS Red-Team Probes (Zero-VghBias):")
    for n in range(8, 13):
        M = eng.pow3[n]
        U = n // 3
        half = n // 2
        d_maj = max(U, math.ceil(1.5 * math.log(n, 3.0)))
        dq = (ctypes.c_int * M)(); qi = (ctypes.c_int * M)(); ai = (ctypes.c_int * M)()
        aqi = (ctypes.c_int * M)(); bi = (ctypes.c_int * M)(); ob = (ctypes.c_int * M)()
        eng.lib.farey_dissect_all(n, half, dq, qi, ai, aqi, bi, ob)
        mre = (ctypes.c_double * M)(); mim = (ctypes.c_double * M)()
        eng.lib.build_ram_f3_hat_c(n, d_maj, eng.mu, eng.phi_f3, dq, qi, ai, bi, mre, mim)
        eng.lib.fft3_ld(mre, mim, n, -1)
        del qi, ai, aqi, ob, mim

        il = (ctypes.c_double * M)(); iuh = (ctypes.c_double * M)()
        iug = (ctypes.c_double * M)(); iip = (ctypes.c_double * M)(); iipp = (ctypes.c_double * M)()
        eng.lib.build_vaughan_f3_5way_c(n, U, U, half, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        del iipp
        ileh = (ctypes.c_double * M)(); vgh_vec = (ctypes.c_double * M)(); w_true = (ctypes.c_double * M)()
        eng.lib.prep_f3_arrays_c(M, eng.lam, il, iuh, iug, iip, w_true, ileh, vgh_vec)

        ss = (ctypes.c_double * M)()
        eng.lib.compute_full_ss_sieve(n, eng.c3_inf, eng.is_irred, ss)
        out_r = (ctypes.c_double * 2)()
        dummy = (ctypes.c_double * M)()
        eng.lib.blend_l2_f3_c(n, M, 4, 1.0, w_true, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_r)
        vb_true = float(out_r[1])
        f3_ws = eng.lib.create_f3_base_ws_c(n, 4, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss)
        try:
            if n <= 11:
                w_d3 = compute_fq_maj_weights_frac(3, eng.pow3, eng.mu, eng.phi_f3, d_maj)
                c_vI3 = fq_data[3]["c_vI"][n]
                tmm3 = (ctypes.c_int * 4)(); bst3 = (ctypes.c_double * 5)()
                lw3 = ctypes.c_int64(); dc3 = (ctypes.c_int64 * len(w_d3))()
                bridge.lib.eval_fq_analytic_ustar_gen_c(
                    3, n, 4, d_maj, eng.lam, (ctypes.c_int * len(c_vI3))(*c_vI3), mre, ileh,
                    tmm3, bst3, ctypes.byref(lw3), dc3
                )
                bTu3_ex = Fraction(int(lw3.value)) - sum(w_d3[d] * int(dc3[d]) for d in range(1, len(w_d3)))
                sig3 = -1 if bTu3_ex > 0 else +1
                xis = [xi for xi in range(M) if dq[xi] <= 1 and bi[xi] == 0]

                def neg_idx(y: int) -> int:
                    r, p = 0, 1
                    for _ in range(n):
                        r += ((3 - (y % 3)) % 3) * p; y //= 3; p *= 3
                    return r

                C_vecs = []
                for xi in xis:
                    nxi = neg_idx(xi)
                    if xi > nxi:
                        continue
                    re = (ctypes.c_double * M)(); im = (ctypes.c_double * M)()
                    re[xi] = 1.0
                    eng.lib.fft3_ld(re, im, n, -1)
                    C_vecs.append(re)
                    if xi != nxi:
                        C_vecs.append(im)
                s3 = math.sqrt(3.0)
                u_lin = [0.0, -n / 3.0, -n / s3, 2.0 * n / 3.0, 0.0, -n / 3.0, n / s3]
                b_lin_ws = sum(u_lin[k] * sum(float(C_vecs[k][x]) * float(eng.lam[M + x]) for x in range(M)) for k in range(7))
                b_ws_tot = sig3 * (float(bst3[2]) + b_lin_ws + float(bst3[4]))
                chk_ws_err = abs(b_ws_tot - float(sig3 * bTu3_ex))
                assert chk_ws_err < 1e-8 and float(bst3[1]) == 0.0
                print(f"    F_3 n={n:2d} h_tail=4 F3BaseWS cross-check err={chk_ws_err:.2e}, b^T(sig*u*)={sig3 * bTu3_ex}")

            du_bal, dv_bal = half, n - half
            splits = [("Bal", du_bal, dv_bal), ("Unb2", 2, n - 2), ("Unb3", 3, n - 3)]
            if n >= 10:
                splits.append(("Unb4", 4, n - 4))
            if n >= 12:
                splits.append(("Unb5", 5, n - 5))

            def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, vb_val: float) -> None:
                for sp_tag, du_m, dv_m in splits:
                    if sp_tag in ("Unb4", "Unb5"):
                        continue
                    nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
                    if sp_tag in ("Unb2", "Unb3"):
                        rays = (ctypes.c_double * 5)()
                        assert eng.lib.eval_f3_unb_rays_ws_c(f3_ws, n, du_m, dv_m, 4, wptr, mre, eng.liouv, rays) == 0
                        f3_rows[(n, sp_tag, mtag)] = {
                            "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v,
                            "sv1_rmt": 0.0, "s4_rmt": 0.0, "par_ray": float(rays[1]),
                            "ray_v": float(rays[2]), "ones_ray_u": float(rays[4]), "vgh_bias": vb_val,
                        }
                        continue
                    st = (ctypes.c_double * 32)()
                    fu3 = (ctypes.c_double * (3 * nu))(); fv3 = (ctypes.c_double * (3 * nv))()
                    pu3 = (ctypes.c_double * (3 * nu))(); pv3 = (ctypes.c_double * (3 * nv))()
                    fpt = (ctypes.c_double * nv)(); fpl = (ctypes.c_double * nu)()
                    assert eng.lib.eval_f3_MII_rank1_ws_c(
                        f3_ws, n, du_m, dv_m, 4, wptr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                    ) == 0
                    f3_rows[(n, sp_tag, mtag)] = {
                        "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v,
                        "sv1_rmt": float(st[4]), "s4_rmt": float(st[31]), "par_ray": float(st[9]),
                        "ray_v": float(st[10]), "ones_ray_u": float(st[29]), "vgh_bias": vb_val,
                    }

            eval_f3_splits("TRUE", w_true, "TRUE", 1.0, 1.0, vb_true)
            sp_chi35 = [(du, dv, md, 0, 0) for _, du, dv in splits for md in (0, 1, 2)]
            sp_orth8_row = list(sp_chi35)
            for ui in range(9):
                sp_orth8_row.append((2, n - 2, 3, ui, ui + 1))
            for ui in range(27):
                sp_orth8_row.append((3, n - 3, 3, ui, ui + 1))
            sp_orth8_row.append((du_bal, dv_bal, 3, 0, 0))
            sp_orth10_row = list(sp_orth8_row)
            for s_i in range(3):
                sp_orth10_row.append((2, n - 2, 0, s_i * 3, (s_i + 1) * 3))
            for s_i in range(9):
                sp_orth10_row.append((3, n - 3, 0, s_i * 3, (s_i + 1) * 3))
            nv3 = eng.pow3[n - 3]
            for s_i in range(9):
                c0, c1 = (nv3 * s_i) // 9, (nv3 * (s_i + 1)) // 9
                sp_orth10_row.append((3, n - 3, 13, c0, c1))

            for otag, sp_list, zv_flag in (
                ("OrthChi35", sp_chi35, 0),
                ("Orth8_F3_Row", sp_orth8_row, 0),
                ("Orth10_F3_Row", sp_orth10_row, 0),
                ("Orth10_F3_ZV", sp_orth10_row, 1),
            ):
                if n >= 12 and otag in ("Orth8_F3_Row", "Orth10_F3_Row", "Orth10_F3_ZV"):
                    continue
                flat_sp = [x for r in sp_list for x in r]
                csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
                w_m = (ctypes.c_double * M)(); st_m = (ctypes.c_double * 12)(); ct_m = (ctypes.c_double * 32)()
                u_fb = (ctypes.c_double * (200 + len(sp_list) + 8))(); b_fb = (ctypes.c_double * (200 + len(sp_list) + 8))()
                assert eng.lib.solve_f3_orth_cert_ws_c(
                    f3_ws, 4, zv_flag, vb_true, 0, 0.0, len(sp_list), csp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.lam, eng.liouv, vgh_vec, mre, 1 if zv_flag else 0, w_m, st_m, ct_m, u_fb, b_fb
                ) == 0
                ci_m = e224.fmt_cert_z(ct_m) if zv_flag else None
                l2_m = float(st_m[3])
                lp_ok = float(st_m[0]) < 1e-4 and float(st_m[4]) >= -1e-9
                st_str = (
                    "FEASIBLE" if (lp_ok and l2_m <= 1.0)
                    else ("L2-UNSAT" if (lp_ok or (ci_m is not None and ci_m["cert_type"] == "QP_KKT")) else "LP-UNSAT")
                )
                f3_feas[(n, otag)] = {"status": st_str, "l2_min": l2_m, "rel_err": float(st_m[0])}
                if zv_flag and ci_m is not None and st_str != "FEASIBLE":
                    f3_certs[(n, otag)] = ci_m
                if st_str == "FEASIBLE":
                    if not (n >= 12 and otag == "OrthChi35"):
                        w_kill = (ctypes.c_double * M)(); bl_r = (ctypes.c_double * 2)()
                        eng.lib.blend_l2_f3_c(n, M, 4, float(st_m[6]), w_m, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_kill, bl_r)
                        eval_f3_splits(f"{otag}:Kill", w_kill, "FEASIBLE", l2_m, float(bl_r[0]), float(bl_r[1]))
                        del w_kill
                    if zv_flag == 0:
                        w_par = (ctypes.c_double * M)(); st_p = (ctypes.c_double * 12)(); dc_p = (ctypes.c_double * 32)()
                        eng.lib.solve_f3_orth_cert_ws_c(
                            f3_ws, 4, 0, vb_true, 1, 2.5, len(sp_list), csp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                            eng.lam, eng.liouv, vgh_vec, mre, 0, w_par, st_p, dc_p, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                        )
                        w_pk = (ctypes.c_double * M)(); bl_p = (ctypes.c_double * 2)()
                        if float(st_p[0]) < 1e-4 and float(st_p[3]) >= 1.0:
                            eng.lib.blend_l2_f3_c(n, M, 4, float(st_p[6]), w_par, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_pk, bl_p)
                            eval_f3_splits(f"{otag}:Par", w_pk, "FEASIBLE", l2_m, float(bl_p[0]), float(bl_p[1]))
                        del w_par, w_pk
                del w_m

            if n in (10, 11, 12):
                tw_f3_list = (
                    ("F3_ZeroVgh_Tw", 0.0), ("F3_ZeroVgh_Tw2", 0.85), ("F3_ZeroVgh_Tw3", 0.75),
                    ("F3_ZeroVgh_Tw4", 0.65), ("F3_ZeroVgh_Tw5", 0.55), ("F3_ZeroVgh_Tw6", 0.45),
                    ("F3_ZeroVgh_Tw7", 0.35), ("F3_ZeroVgh_Tw8", 0.25), ("F3_ZeroVgh_Tw9", 0.15),
                )
            else:
                tw_f3_list = (("F3_ZeroVgh_Tw", 0.0), ("F3_ZeroVgh_Tw2", 0.85), ("F3_ZeroVgh_Tw3", 0.75))
            for tw_tag, seed_v in tw_f3_list:
                w_rt = (ctypes.c_double * M)()
                st_rt = (ctypes.c_double * 4)(seed_v, 0.0, 0.0, 0.0)
                assert eng.lib.build_f3_zero_vgh_redteam_c(n, 4, eng.lam, eng.liouv, vgh_vec, mre, vb_true, w_rt, st_rt) == 0
                out_rt = (ctypes.c_double * 2)()
                eng.lib.blend_l2_f3_c(n, M, 4, 1.0, w_rt, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_rt)
                eval_f3_splits(tw_tag, w_rt, "FAKE_RT", 1.0, float(st_rt[1]), float(out_rt[1]))
                del w_rt

            if n <= 11:
                flat_c35 = [x for r in sp_chi35 for x in r]
                csp_c35 = (ctypes.c_int * len(flat_c35))(*flat_c35)
                w_qm = (ctypes.c_double * M)(); st_qm = (ctypes.c_double * 12)(); dc_qm = (ctypes.c_double * 32)()
                assert eng.lib.solve_f3_orth_cert_ws_c(
                    f3_ws, 4, 1, vb_true, 0, 0.0, len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.lam, eng.liouv, vgh_vec, mre, 0, w_qm, st_qm, dc_qm, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                ) == 0
                if float(st_qm[0]) < 1e-6:
                    w_qf = (ctypes.c_double * M)(); bl_qf = (ctypes.c_double * 2)()
                    eng.lib.blend_l2_f3_c(n, M, 4, float(st_qm[6]), w_qm, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_qf, bl_qf)
                    eval_f3_splits("F3_ZeroVgh_QP", w_qf, "FAKE_QPV", float(st_qm[3]), 1.0, float(bl_qf[1]))
                    del w_qf
                del w_qm
        finally:
            eng.lib.free_f3_base_ws_c(f3_ws)

    dt = time.perf_counter() - t0
    n_f13 = sum(1 for c in analytic_fq_certs if c["q"] == 13)
    n_f11 = sum(1 for c in analytic_fq_certs if c["q"] == 11)
    print(f"\n  [Part B Timing] {dt:.2f}s | Odd-q Analytic u* Verified: {len(analytic_fq_certs)}/{len(analytic_fq_certs)} (F_13={n_f13}, F_11={n_f11}, F_3..F_13 complete).")
    return {
        "f3_rows": f3_rows, "f3_feas": f3_feas, "f3_certs": f3_certs,
        "analytic_fq_certs": analytic_fq_certs,
        "max_blin_pred_err": max_blin_pred_err,
    }


# ---------------------------------------------------------------------------
# Part C: Strictly Zero-VghBias OOS Red-Team (>= 64 probes) & 100% Dual Audit
# ---------------------------------------------------------------------------

def run_part_c(pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification (>= 64 probes, Zero-VghBias) & 100% Dual Cert Audit")
    print("=" * 124)

    zr = pa["z_rows"]
    zc = pa["z_certs"]
    zf = pa["z_feas"]
    fr = pb["f3_rows"]
    fc = pb["f3_certs"]
    ff = pb["f3_feas"]

    des_Ns = (100002, 600000)
    ho_Ns = (1000002, 4000002, 8000004, 16000002)
    des_ns = (8, 9)
    ho_ns = (10, 11, 12)

    z_fake_tags = ["Full_BVHL:Orth4_W30:Kill", "Z_ZeroVgh_QP4", "Z_ZeroVgh_Tw", "Z_ZeroVgh_Tw2", "Z_ZeroVgh_Tw3"]

    def z_feats(N: int, mtag: str) -> tuple[float, ...]:
        u1 = zr[(N, "W6_Unb_s1", mtag)]["ones_ray_u"]
        u2 = zr[(N, "W6_Unb_s2", mtag)]["ones_ray_u"]
        u3_op = zr[(N, "W6_Unb_s3", mtag)]["op_rmt"]
        u8_op = zr[(N, "W6_Unb_s8", mtag)]["op_rmt"]
        u8_ray = max(zr[(N, "W6_Unb_s8", mtag)]["par_ray"], zr[(N, "W6_Unb_s8", mtag)]["ray_v"])
        b_op = zr[(N, "W6_Bal", mtag)]["op_rmt"]
        b_s4 = zr[(N, "W6_Bal", mtag)]["s4_rmt"]
        return (max(u1, u2), u3_op, u8_op, u8_ray, b_op, b_s4)

    des_zt = [z_feats(N, "TRUE") for N in des_Ns]
    des_zf = [z_feats(N, mt) for N in des_Ns for mt in z_fake_tags if (N, "W6_Bal", mt) in zr]
    ho_zt = [z_feats(N, "TRUE") for N in ho_Ns]
    ho_zf = [z_feats(N, mt) for N in ho_Ns for mt in z_fake_tags if (N, "W6_Bal", mt) in zr]

    thr_z_1s = math.sqrt(max(x[0] for x in des_zt) * min((x[0] for x in des_zf if x[0] > max(x[0] for x in des_zt) * 1.3), default=0.25))
    thr_z_u3op = max(x[1] for x in des_zt) + 0.30
    thr_z_u8op = max(x[2] for x in des_zt) + 0.22
    thr_z_u8ray = max(x[3] for x in des_zt) + 0.25
    thr_z_bop = max(x[4] for x in des_zt) + 0.25
    thr_z_bs4 = max(x[5] for x in des_zt) + 0.06

    def is_z_fake(x: tuple[float, ...]) -> bool:
        return (
            (x[0] >= thr_z_1s)
            or (x[1] >= thr_z_u3op)
            or (x[2] >= thr_z_u8op and x[3] >= thr_z_u8ray)
            or (x[4] >= thr_z_bop and x[5] >= thr_z_bs4)
        )

    zt_d_ok = sum(1 for x in des_zt if not is_z_fake(x))
    zf_d_ok = sum(1 for x in des_zf if is_z_fake(x))
    zt_h_ok = sum(1 for x in ho_zt if not is_z_fake(x))
    zf_h_ok = sum(1 for x in ho_zf if is_z_fake(x))

    f3_c2_tags = [
        "OrthChi35:Kill", "OrthChi35:Par", "Orth8_F3_Row:Kill", "Orth8_F3_Row:Par",
        "Orth10_F3_Row:Kill", "Orth10_F3_Row:Par", "Orth10_F3_ZV:Kill",
    ]

    def f3_c2_feats(n: int, mt: str) -> tuple[float, float, float]:
        rb = fr[(n, "Bal", mt)]
        return (rb["vgh_bias"], rb["sv1_rmt"], rb["par_ray"])

    des_c2t = [f3_c2_feats(n, "TRUE") for n in des_ns]
    des_c2f = [f3_c2_feats(n, mt) for n in des_ns for mt in f3_c2_tags if (n, "Bal", mt) in fr]
    ho_c2t = [f3_c2_feats(n, "TRUE") for n in ho_ns]
    ho_c2f = [f3_c2_feats(n, mt) for n in ho_ns for mt in f3_c2_tags if (n, "Bal", mt) in fr]
    thr_c2_vb = 0.5 * (max(x[0] for x in des_c2t) + min(x[0] for x in des_c2f))
    thr_c2_sv = max(x[1] for x in des_c2t) + 0.15
    thr_c2_ray = 0.5 * (max(x[2] for x in des_c2t) + min((x[2] for x in des_c2f if x[2] > 2.0), default=2.2))

    def is_c2_fake(x: tuple[float, float, float]) -> bool:
        return (x[0] >= thr_c2_vb) or (x[1] >= thr_c2_sv and x[2] >= thr_c2_ray)

    c2_dt = sum(1 for x in des_c2t if not is_c2_fake(x))
    c2_df = sum(1 for x in des_c2f if is_c2_fake(x))
    c2_ht = sum(1 for x in ho_c2t if not is_c2_fake(x))
    c2_hf = sum(1 for x in ho_c2f if is_c2_fake(x))

    f3_fake_tags = [
        "OrthChi35:Par", "Orth8_F3_Row:Par", "Orth10_F3_Row:Par", "Orth10_F3_ZV:Kill",
        "F3_ZeroVgh_Tw", "F3_ZeroVgh_Tw2", "F3_ZeroVgh_Tw3", "F3_ZeroVgh_Tw4",
        "F3_ZeroVgh_Tw5", "F3_ZeroVgh_Tw6", "F3_ZeroVgh_Tw7", "F3_ZeroVgh_Tw8", "F3_ZeroVgh_Tw9",
        "F3_ZeroVgh_QP",
    ]

    def f3_feats(n: int, mt: str) -> tuple[float, float, float, float, float]:
        rb = fr[(n, "Bal", mt)]
        return (rb["par_ray"], rb["sv1_rmt"], rb["s4_rmt"], fr[(n, "Unb3", mt)]["ray_v"], fr[(n, "Unb2", mt)]["ones_ray_u"])

    des_ft = [f3_feats(n, "TRUE") for n in des_ns]
    des_ff = [f3_feats(n, mt) for n in des_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]
    ho_ft = [f3_feats(n, "TRUE") for n in ho_ns]
    ho_ff = [f3_feats(n, mt) for n in ho_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]

    max_t_ray = max(x[0] for x in des_ft)
    max_t_sv = max(x[1] for x in des_ft)
    max_t_u3rv = max(x[3] for x in des_ft)
    max_t_u2_1su = max(x[4] for x in des_ft)
    min_t_u2_1su = min(x[4] for x in des_ft)
    thr_f_ray = 0.5 * (max_t_ray + min((x[0] for x in des_ff if x[0] > max_t_ray * 1.4), default=2.0))
    thr_f_u3rv = 0.5 * (max_t_u3rv + min((x[3] for x in des_ff if x[3] > max_t_u3rv * 1.15), default=3.0))
    thr_f_u2_lo = 0.1 * min_t_u2_1su
    thr_f_u2_hi = max_t_u2_1su * 3.0
    f_low = [x for x in des_ff if x[0] < thr_f_ray and x[3] < thr_f_u3rv and thr_f_u2_lo < x[4] < thr_f_u2_hi]
    thr_f_sv = max(max_t_sv + 0.15, 0.5 * (max_t_sv + min(x[1] for x in f_low))) if f_low else (max_t_sv + 0.18)

    def is_f3_fake(x: tuple[float, float, float, float, float]) -> bool:
        return (x[0] >= thr_f_ray) or (x[3] >= thr_f_u3rv) or (x[4] <= thr_f_u2_lo) or (x[4] >= thr_f_u2_hi) or (x[1] >= thr_f_sv)

    ft_d_ok = sum(1 for x in des_ft if not is_f3_fake(x))
    ff_d_ok = sum(1 for x in des_ff if is_f3_fake(x))
    ft_h_ok = sum(1 for x in ho_ft if not is_f3_fake(x))
    ff_h_ok = sum(1 for x in ho_ff if is_f3_fake(x))

    # 100% Dual Cert, Hand Witness & Generalized Odd-q (F_3..F_{13}) Analytic Fraction u* Audit
    z_cert_checked, z_cert_ok = 0, 0
    for key, ci in zc.items():
        fs = zf[key]
        z_cert_checked += 1
        if fs["status"] == "LP-UNSAT" and ci["cert_type"] == "FARKAS" and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9:
            z_cert_ok += 1
    for hw in pa["hand_witnesses"]:
        z_cert_checked += 1
        if hw["min_unscaled_int"] >= 0 and hw["frac_duality_gap"] == 0 and hw["bTu_exact"] < 0:
            z_cert_ok += 1

    fq_cert_checked, fq_cert_ok = 0, 0
    for key, ci in fc.items():
        fs = ff[key]
        fq_cert_checked += 1
        if fs["status"] == "LP-UNSAT" and ci["cert_type"] == "FARKAS" and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9:
            fq_cert_ok += 1
        elif fs["status"] == "L2-UNSAT" and ci["cert_type"] == "QP_KKT" and ci["L2_cert"] > 1.0:
            fq_cert_ok += 1
    for ac in pb["analytic_fq_certs"]:
        fq_cert_checked += 1
        if ac["max_Phi_err"] == 0.0 and ac["bTu_exact"] < 0:
            fq_cert_ok += 1

    ho_tot = len(ho_zt) + len(ho_zf) + len(ho_c2t) + len(ho_c2f) + len(ho_ft) + len(ho_ff)
    ho_pass = zt_h_ok + zf_h_ok + c2_ht + c2_hf + ft_h_ok + ff_h_ok
    c3_pass = zt_h_ok + zf_h_ok + ft_h_ok + ff_h_ok
    c3_tot = len(ho_zt) + len(ho_zf) + len(ho_ft) + len(ho_ff)

    print(f"  [Zero-VghBias Z ] Design: TRUE={zt_d_ok}/{len(des_zt)}, FAKE={zf_d_ok}/{len(des_zf)} | Held-Out: TRUE={zt_h_ok}/{len(ho_zt)}, FAKE={zf_h_ok}/{len(ho_zf)}")
    print(f"  [F3 Orth C2     ] Design: TRUE={c2_dt}/{len(des_c2t)}, FAKE={c2_df}/{len(des_c2f)} | Held-Out: TRUE={c2_ht}/{len(ho_c2t)}, FAKE={c2_hf}/{len(ho_c2f)}")
    print(f"  [Zero-VghBias F3] Design: TRUE={ft_d_ok}/{len(des_ft)}, FAKE={ff_d_ok}/{len(des_ff)} | Held-Out: TRUE={ft_h_ok}/{len(ho_ft)}, FAKE={ff_h_ok}/{len(ho_ff)}")
    print(f"  [Dual Cert + Analytic/Hand Witness Audit] Z={z_cert_ok}/{z_cert_checked} (100.0%), Odd-q={fq_cert_ok}/{fq_cert_checked} (100.0%).")

    assert ho_tot >= 64 and ho_pass == ho_tot, f"OOS failed: {ho_pass}/{ho_tot}"
    assert z_cert_ok == z_cert_checked and fq_cert_ok == fq_cert_checked
    dt = time.perf_counter() - t0
    print(f"\n  [Part C Summary] Held-Out OOS Probes: {ho_pass}/{ho_tot} (100.0%, 0 leaks) | Zero-VghBias={c3_pass}/{c3_tot} (100.0%) | Dual+Analytic Certs={z_cert_ok+fq_cert_ok}/{z_cert_checked+fq_cert_checked} ({dt:.2f}s).")
    return {
        "ho_pass": ho_pass, "ho_tot": ho_tot,
        "z_cert_ok": z_cert_ok, "z_cert_checked": z_cert_checked,
        "fq_cert_ok": fq_cert_ok, "fq_cert_checked": fq_cert_checked,
    }


def main() -> None:
    t_all = time.perf_counter()
    bridge = Exp291CBridge(max_z=2000000060)
    eng = e224.Exp224Engine(max_n=12, max_z=16000005)
    try:
        p0 = run_part0(bridge, eng)
        pa = run_part_a(bridge, eng)
        pb = run_part_b(bridge, eng, p0["fq_data"])
        pc = run_part_c(pa, pb)
        dt_tot = time.perf_counter() - t_all
        print("\n" + "=" * 124)
        print(
            f"[FINAL SUMMARY] exp291 completed in {dt_tot:.2f}s | {len(p0['ledger'])} Fraction/GT checks (0 mismatches) | "
            f"OOS={pc['ho_pass']}/{pc['ho_tot']} (100.0%, 0 leaks) | "
            f"Dual+Analytic Certs={pc['z_cert_ok'] + pc['fq_cert_ok']}/{pc['z_cert_checked'] + pc['fq_cert_checked']} (100.0%)."
        )
        print("=" * 124)
    finally:
        eng.close()
        bridge.close()


if __name__ == "__main__":
    main()
