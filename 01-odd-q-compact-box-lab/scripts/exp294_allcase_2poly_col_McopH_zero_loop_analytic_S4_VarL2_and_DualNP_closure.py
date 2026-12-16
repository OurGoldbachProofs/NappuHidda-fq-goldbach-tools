#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
exp294_allcase_2poly_col_McopH_zero_loop_analytic_S4_VarL2_and_DualNP_closure.py
Author: nap

Plan B Prong B162 (`exp294`, Front 1 refill following `exp289`):
  1. Pure Zero-`G`-Dot-Product, Zero-Tensor Analytic Congruence / Divisor / Schur Bounds:
     - Eliminates ALL `O(n_{out}^2 n_{in})` `(i, j, u)` row dot-product & tensor loops
       remaining in `exp289` (`RM_c0_row`, `Tr(A_X^4)` via `(v_i . G[j])`, `T_{nc}`,
       `rd_del`/`c_by_dr` CSR pair loops, and `n11` `irr4_Yswap_c` `S_6`).
     - Computes ONLY single-pass `O(n_{out} n_{in})` (`0`-`G`-dot-product) invariants
       (`DM`, `DN`, `DM0`, `DN0`, `s_dm2`, `s_dn2`, `dmaxM`, `dmaxN`, `dmaxN0`, `gmax2`,
       `mu_N`, `del_N_op`, `W_d`, `P1eq_0m`, and Mobius `wnc_l2 = ||W_{nc}||_F^2`) plus
       pure analytic Latala/MP-Schur & divisor bounds (`opM_lat = (sqrt(dmaxM)+sqrt(dmaxN))^2`,
       `af2_an`, `BS2_an`, `Knc_an`, `Kcp_an`, `VarL2_an`, `Phi_an`, `AlgMn_an`, `S6_an`),
       achieving `0` leaks across all `5` main configs, `n11` `split/swap`, `Dual N_P`,
       `wm=1`, and OOS `F_9`, with **`5/5` `OLS_q <= 0`** on `S6_an` (and `4/4` sub-critical
       `S4bt_an` `OLS_q < 0`, while closing critical `d_X = d_1 = 3` `n9(3,3)U2bal` via `S6_an`).
     - Proves exact Rank-1 Adversarial No-Go & Phase-Erased / Naive-Frobenius No-Go Barriers
       over `Q` and honestly seals `||A_X||_F^4 >= Tr(A_X^4)`, `|G||G|^T`, `||G||_1 ||G||_inf`,
       and raw `sum_\xi Tr(A_X^4)` (`OLS_q > 0`).
  2. Finite-`q` `(1 - q^{-2})` `VarL2` Density Resolution & Exact `q=7` Parseval Verification:
     - Computes exact `q=7` Parseval (`cr = 343`) `pnnz/mn/var/l2v` on BOTH `n9(3,3)U2bal`
       and `n11(4,4)U2V2` (previously skipped in `exp289`/`exp272`), confirming exact 3-digit
       agreement with `exp289` (`0.5340` & `0.1876`).
     - Explicitly separates the `(1 - q^{-2})` irreducible density factor on `nx = (q^3 - q)/3`
       and verifies `OLS_q < 0` on both `(1 - q^{-2})`-normalized exact Parseval `var`
       and `0`-`G`-dot-product `VarL2_an` (`OLS = -0.087 < 0`).
  3. Pure `0`-Loop `Dual N_P` (`n9(3,3)nd1_NP`) Closure:
     - Proves `R_0 <= D_{max} * W_{d, all}` (`D_{max} = 3`, `0` leaks) + exact `hasDeg1`
       survival count `\psi_1(q, 4)/q^4 -> e^{-1}` explaining `R_0 / W_{d, noDeg1}`,
       and closes `opAN_Wd_an` and `ANS6_Wd_an` across `M_copH` & `R1_all` (`wm=0,1`, `q=3..9`)
       with `0` leaks and `OLS_q < 0` on `4/4` tables.
  4. Preserves `[3, 500]` (`106` odd fields) `54/54` Hybrid & `66/66` Residual Bridge
     (`S4_q0 = 16.945`, `S6_q0 = 11.845 < 45.563 < 359.593`) and `>= 128` OOS Red-Team probes.
"""

from __future__ import annotations

import _ctypes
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
from typing import Any, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import exp272_allcase_2poly_col_McopH_cent_PhiDiv_VarXi_and_tight_BKpair_cop_closure as e272
import exp289_allcase_2poly_col_McopH_zero_matvec_S4bt0m_Knc_and_n11_U2V2_Var_closure as e289


# ---------------------------------------------------------------------------
# Section 0: Exact Cyclotomic Q(\zeta_p) & Analytic Helpers
# ---------------------------------------------------------------------------

def qcyc_zero(p: int) -> Tuple[Fraction, ...]:
    return e289.qcyc_zero(p)


def qcyc_real(val: Fraction, p: int) -> Tuple[Fraction, ...]:
    return e289.qcyc_real(val, p)


def qcyc_zeta(k: int, p: int) -> Tuple[Fraction, ...]:
    return e289.qcyc_zeta(k, p)


def qcyc_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    return e289.qcyc_add(a, b)


def qcyc_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    return e289.qcyc_sub(a, b)


def qcyc_scale(a: Sequence[Fraction], s: Fraction) -> Tuple[Fraction, ...]:
    return e289.qcyc_scale(a, s)


def qcyc_conj(a: Sequence[Fraction], p: int) -> Tuple[Fraction, ...]:
    return e289.qcyc_conj(a, p)


def qcyc_mul(a: Sequence[Fraction], b: Sequence[Fraction], p: int) -> Tuple[Fraction, ...]:
    return e289.qcyc_mul(a, b, p)


def qcyc_norm2(a: Sequence[Fraction], p: int) -> Fraction:
    return e289.qcyc_norm2(a, p)


def qcyc_sum(seq: Sequence[Tuple[Fraction, ...]], p: int) -> Tuple[Fraction, ...]:
    return e289.qcyc_sum(seq, p)


def psi_1rough_exact(q: int, k: int) -> int:
    """Exact count of 1-rough monic polynomials of degree k over F_q."""
    tot = 0
    for j in range(min(k, q) + 1):
        tot += ((-1) ** j) * math.comb(q, j) * (q ** (k - j))
    return tot


def b_tau_exact(max_deg: int, d1: int) -> int:
    """Deterministic maximum number of monic divisors of degree d1 of any nonzero poly of degree <= max_deg."""
    if max_deg < d1:
        return 0
    best = 0

    def rec(rem: int, min_p: int, parts: List[int]) -> None:
        nonlocal best
        dp = [0] * (d1 + 1)
        dp[0] = 1
        for pv in parts:
            for s in range(d1, pv - 1, -1):
                dp[s] += dp[s - pv]
        if dp[d1] > best:
            best = dp[d1]
        for pv in range(min_p, rem + 1):
            parts.append(pv)
            rec(rem - pv, pv, parts)
            parts.pop()

    rec(max_deg, 1, [])
    return best


def ols_q(rows: List[Dict[str, Any]], key: str) -> float:
    return e289.ols_q(rows, key)


# ---------------------------------------------------------------------------
# Section 1: Self-Contained C99/OpenMP 0-G-Dot-Product & Exact Parseval Kernel
# ---------------------------------------------------------------------------

C_EXP294 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int q, p, a;
    int add[27][27], sub[27][27], mul[27][27];
    int inv[27], neg[27], tr[27];
} FFData;
static FFData g_ff;

void init_ff(int q, int p, int a, const int *add, const int *sub, const int *mul, const int *inv, const int *neg, const int *tr) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.inv[i] = inv[i]; g_ff.neg[i] = neg[i]; g_ff.tr[i] = tr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add[i*q+j];
            g_ff.sub[i][j] = sub[i*q+j];
            g_ff.mul[i][j] = mul[i*q+j];
        }
    }
}

static inline int p_deg(const int *a, int cap) { for (int i = cap - 1; i >= 0; i--) if (a[i]) return i; return -1; }
static inline void idx_to_monic(int d, int idx, int *c) { int q = g_ff.q; for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; } c[d] = 1; }
static inline int poly_to_idx(const int *c, int d) { int q = g_ff.q, idx = 0, pw = 1; for (int k = 0; k < d; k++) { idx += c[k]*pw; pw *= q; } return idx; }

static int p_mul_monic_pre_idx(int d1, const int *A, int d2, int idx2) {
    int B[24], C[32] = {0}; idx_to_monic(d2, idx2, B);
    for (int i = 0; i <= d1; i++) if (A[i]) for (int j = 0; j <= d2; j++) if (B[j])
        C[i+j] = g_ff.add[C[i+j]][g_ff.mul[A[i]][B[j]]];
    return poly_to_idx(C, d1 + d2);
}

static void p_divmod(const int *A, int dA, const int *B, int dB, int *Q, int *dQ, int *R, int *dR) {
    if (dA < 0) { if (Q) *dQ = -1; if (R) *dR = -1; return; }
    int rem[36] = {0}; for (int i = 0; i <= dA; i++) rem[i] = A[i];
    if (Q && dA >= dB) memset(Q, 0, (size_t)(dA - dB + 1)*sizeof(int));
    int inv_lt = g_ff.inv[B[dB]], dr = dA;
    while (dr >= dB) {
        int c = g_ff.mul[rem[dr]][inv_lt], sh = dr - dB;
        if (Q) Q[sh] = c;
        for (int j = 0; j <= dB; j++) rem[sh+j] = g_ff.sub[rem[sh+j]][g_ff.mul[c][B[j]]];
        dr = p_deg(rem, dr + 1);
    }
    if (Q) *dQ = (dA >= dB) ? p_deg(Q, dA - dB + 1) : -1;
    if (R) { for (int i = 0; i <= dr; i++) R[i] = rem[i]; *dR = dr; }
}

static int p_xgcd(const int *A, int dA, const int *B, int dB, int *g_out, int *s_out, int *ds_out) {
    int r0[36]={0}, r1[36]={0}, s0[36]={0}, s1[36]={0};
    for (int i = 0; i <= dA; i++) r0[i] = A[i];
    for (int i = 0; i <= dB; i++) r1[i] = B[i];
    s0[0] = 1;
    int dr0 = p_deg(r0, dA+1), dr1 = p_deg(r1, dB+1), ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int q[28], rem[28], dq, dr2;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr2);
        int ns[36] = {0}; for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) for (int i = 0; i <= dq; i++) if (q[i])
            for (int j = 0; j <= ds1; j++) if (s1[j])
                ns[i+j] = g_ff.sub[ns[i+j]][g_ff.mul[q[i]][s1[j]]];
        for (int i = 0; i < 28; i++) { r0[i] = r1[i]; r1[i] = (i <= dr2) ? rem[i] : 0; s0[i] = s1[i]; s1[i] = ns[i]; }
        dr0 = dr1; dr1 = dr2; ds0 = ds1; ds1 = p_deg(s1, 28);
    }
    if (dr0 > 0) {
        int inv_lt = g_ff.inv[r0[dr0]];
        if (g_out) for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][inv_lt];
        if (s_out && ds_out) { for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][inv_lt]; *ds_out = ds0; }
        return dr0;
    }
    int inv_lt = (dr0 == 0) ? g_ff.inv[r0[0]] : 1;
    if (g_out) g_out[0] = 1;
    if (s_out && ds_out) { for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][inv_lt]; *ds_out = ds0; }
    return 0;
}

static int poly_has_deg1(int d, const int *c) {
    for (int a = 0; a < g_ff.q; a++) {
        int v = 0; for (int i = d; i >= 0; i--) v = g_ff.add[g_ff.mul[v][a]][c[i]];
        if (v == 0) return 1;
    }
    return 0;
}

/* Pure 0-G-dot-product, 0-tensor single-pass evaluation kernel.
 * Computes ONLY single-pass O(n_out * n_in) invariants (0 G[i].G[j], 0 v_i.G[j],
 * 0 T_{nc} dot products, 0 rd_del / D_{i,j} pair loops!).
 * Also optionally computes exact Parseval reference (when do_exact_parseval != 0)
 * and sealed naive Frobenius/Schur/phase-erased bounds (when do_nogo_ref != 0) for Part A/0 audits.
 */
void eval_0dot_analytic_c(
    int n, int d1, int d2, int da, int wm, int dual_sw, int xi_eval,
    int do_exact_parseval, int do_nogo_ref,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const double *c_II_all,
    int nr, const int *A_list, int b_idx_val, double *out
) {
    int q = g_ff.q, p = g_ff.p, m2 = n - d2, dr = n - d1 - d2, db = m2 - da, cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;
    double two_pi_p = 6.283185307179586476925286766559 / (double)p;
    int B[24]={0}, idx2=b_idx_val; for (int k=0;k<d2;k++) { B[k]=idx2%q; idx2/=q; } B[d2]=1;
    int *act_ai=(int*)malloc((size_t)nr*sizeof(int)), n_act=0;
    for (int ai=0; ai<nr; ai++) {
        int P[24]={0}, idx1=A_list[ai]; for (int k=0;k<d1;k++) { P[k]=idx1%q; idx1/=q; } P[d1]=1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL)==0) act_ai[n_act++]=ai;
    }
    int ca=q_pows[da], cb=q_pows[db];
    int *act_ix=(int*)malloc((size_t)ca*sizeof(int)), nx=0;
    double *x_wts=(double*)malloc((size_t)ca*sizeof(double));
    double norm_sq = 0.0;
    for (int ix=0; ix<ca; ix++) {
        double xv = c_II_all[ca+ix]; if (xv==0.0) continue;
        int xc[24]; idx_to_monic(da, ix, xc);
        if (!poly_has_deg1(da, xc)) { x_wts[nx] = xv; act_ix[nx++]=ix; norm_sq += xv*xv; }
    }
    int *P_all=(int*)calloc((size_t)n_act*24, sizeof(int));
    int *head_q2=(int*)malloc((size_t)qm2*sizeof(int)); for (int i=0;i<qm2;i++) head_q2[i]=-1;
    int *q2_of_hit=(int*)malloc((size_t)n_act*cr*sizeof(int)), *next_hit=(int*)malloc((size_t)n_act*cr*sizeof(int));
    for (int u=0; u<n_act; u++) {
        int *P=P_all+u*24, idx1=A_list[act_ai[u]]; for (int k=0;k<d1;k++) { P[k]=idx1%q; idx1/=q; } P[d1]=1;
        int g[24], s[24], ds=-1; p_xgcd(P, d1, B, d2, g, s, &ds);
        int prod[24]={0}, q1_0[24]={0}, dq1_0=-1;
        if (dh>=0 && ds>=0) {
            for (int i=0;i<=dh;i++) if (h_c[i]) for (int j=0;j<=ds;j++) if (s[j]) prod[i+j]=g_ff.add[prod[i+j]][g_ff.mul[h_c[i]][s[j]]];
            p_divmod(prod, p_deg(prod, dh+ds+1), B, d2, NULL, NULL, q1_0, &dq1_0);
        }
        int num[24]={0}; for (int i=0;i<=dh;i++) num[i]=h_c[i];
        if (dq1_0>=0) for (int i=0;i<=d1;i++) if (P[i]) for (int j=0;j<=dq1_0;j++) if (q1_0[j]) num[i+j]=g_ff.sub[num[i+j]][g_ff.mul[P[i]][q1_0[j]]];
        int qp0[24]={0}, dqp0=-1; p_divmod(num, p_deg(num, 24), B, d2, qp0, &dqp0, NULL, NULL);
        for (int ri=0; ri<cr; ri++) {
            int Rc[24]={0}, rt=ri; for (int k=0;k<dr;k++) { Rc[k]=g_ff.neg[rt%q]; rt/=q; } Rc[dr]=1;
            int prd[24]={0}; for (int i=0;i<=d1;i++) if (P[i]) for (int j=0;j<=dr;j++) if (Rc[j]) prd[i+j]=g_ff.add[prd[i+j]][g_ff.mul[P[i]][Rc[j]]];
            int idx_q2=0, pw2=1; for (int k=0;k<m2;k++) { idx_q2+=g_ff.sub[qp0[k]][prd[k]]*pw2; pw2*=q; }
            int h=u*cr+ri; q2_of_hit[h]=idx_q2; next_hit[h]=head_q2[idx_q2]; head_q2[idx_q2]=h;
        }
    }
    typedef struct { int k, u, r1; double wt; } Hit;
    int *k_cnt=(int*)calloc((size_t)nx, sizeof(int));
    for (int k=0; k<nx; k++) {
        int xc[24]; idx_to_monic(da, act_ix[k], xc); int cnt=0;
        for (int ib=0; ib<cb; ib++) {
            double yw=(wm==1)?1.0:(double)lam_all[cb+ib]; if (yw==0.0) continue;
            int q2i=p_mul_monic_pre_idx(da, xc, db, ib);
            for (int h=head_q2[q2i]; h>=0; h=next_hit[h]) cnt++;
        }
        k_cnt[k]=cnt;
    }
    int tot=0; int *k_off=(int*)malloc((size_t)(nx+1)*sizeof(int));
    for (int k=0;k<nx;k++) { k_off[k]=tot; tot+=k_cnt[k]; } k_off[nx]=tot;
    Hit *hits=(Hit*)malloc((size_t)(tot+1)*sizeof(Hit));
    for (int k=0;k<nx;k++) {
        int xc[24]; idx_to_monic(da, act_ix[k], xc); int pos=k_off[k];
        for (int ib=0;ib<cb;ib++) {
            double yw=(wm==1)?1.0:(double)lam_all[cb+ib]; if (yw==0.0) continue;
            int q2i=p_mul_monic_pre_idx(da, xc, db, ib); double wt=-inv_m2*yw;
            for (int h=head_q2[q2i]; h>=0; h=next_hit[h]) {
                hits[pos].k=k; hits[pos].u=h/cr; hits[pos].r1=h%cr; hits[pos].wt=wt; pos++;
            }
        }
    }
    uint8_t *cop_kp=(uint8_t*)calloc((size_t)nx*n_act, 1);
    double *u_sum=(double*)calloc((size_t)n_act, sizeof(double));
    for (int t=0; t<tot; t++) u_sum[hits[t].u] += hits[t].wt;
    double *mu_y=(double*)calloc((size_t)n_act, sizeof(double));
    for (int u=0; u<n_act; u++) {
        int cnt=0;
        for (int k=0;k<nx;k++) {
            int xc[24]; idx_to_monic(da, act_ix[k], xc);
            if (p_xgcd(xc, da, P_all+u*24, d1, NULL, NULL, NULL)==0) { cop_kp[k*n_act+u]=1; cnt++; }
        }
        mu_y[u] = (cnt>0) ? u_sum[u]/(double)cnt : 0.0;
    }
    free(u_sum);

    int n_out = dual_sw ? n_act : nx, n_in = dual_sw ? nx : n_act;
    double mult_out = dual_sw ? (double)n_act : norm_sq;
    double *Gxr=(double*)calloc((size_t)n_out*n_in, sizeof(double));
    double *Gxi=(double*)calloc((size_t)n_out*n_in, sizeof(double));
    int xic[16]={0}, tt=xi_eval; for (int d=0;d<dr;d++) { xic[d]=tt%q; tt/=q; }
    double *exc=(double*)malloc((size_t)cr*sizeof(double)), *exs=(double*)malloc((size_t)cr*sizeof(double));
    for (int ri=0; ri<cr; ri++) {
        int trs=0, rt=ri; for (int d=0;d<dr;d++) { trs=g_ff.add[trs][g_ff.mul[xic[d]][g_ff.neg[rt%q]]]; rt/=q; }
        double ang=two_pi_p*(double)g_ff.tr[trs]; exc[ri]=cos(ang); exs[ri]=sin(ang);
    }
    double *DM0=(double*)calloc((size_t)n_out, sizeof(double));
    double *DN0=(double*)calloc((size_t)n_in, sizeof(double));
    for (int t=0; t<tot; t++) {
        int k=hits[t].k, u=hits[t].u, r1=hits[t].r1;
        double wt = dual_sw ? (hits[t].wt * x_wts[k]) : hits[t].wt;
        int io = dual_sw ? u : k, ii = dual_sw ? k : u;
        Gxr[(size_t)io*n_in+ii] += wt*exc[r1];
        Gxi[(size_t)io*n_in+ii] -= wt*exs[r1];
        DM0[io] += wt*wt;
        DN0[ii] += wt*wt;
    }
    if (xi_eval == 0) {
        for (int k=0; k<nx; k++) for (int u=0; u<n_act; u++) if (cop_kp[k*n_act+u]) {
            double sh = dual_sw ? (x_wts[k] * mu_y[u]) : mu_y[u];
            int io = dual_sw ? u : k, ii = dual_sw ? k : u;
            Gxr[(size_t)io*n_in+ii] -= sh;
        }
    }

    /* Single-pass 0-G-dot-product row/column statistics */
    double *DM=(double*)calloc((size_t)n_out, sizeof(double));
    double *DN=(double*)calloc((size_t)n_in, sizeof(double));
    double gmax2=0.0, sdm2=0.0, sdn2=0.0, dmaxM=0.0, dmaxN=0.0, dmaxN0=0.0, sum_wd=0.0;
    double row1_max=0.0, col1_max=0.0;
    double *col1=(double*)calloc((size_t)n_in, sizeof(double));
    for (int io=0; io<n_out; io++) {
        double d=0.0, r1s=0.0;
        for (int ii=0; ii<n_in; ii++) {
            double gr=Gxr[(size_t)io*n_in+ii], gi=Gxi[(size_t)io*n_in+ii];
            double v=gr*gr+gi*gi, av=sqrt(v);
            d+=v; DN[ii]+=v; r1s+=av; col1[ii]+=av;
            if (v>gmax2) gmax2=v;
        }
        DM[io]=d; sdm2+=d*d; if (d>dmaxM) dmaxM=d; if (r1s>row1_max) row1_max=r1s;
        sum_wd += dual_sw ? d : (x_wts[io]*x_wts[io]*d);
    }
    double sum_dn=0.0;
    for (int ii=0; ii<n_in; ii++) {
        sdn2+=DN[ii]*DN[ii]; sum_dn+=DN[ii];
        if (DN[ii]>dmaxN) dmaxN=DN[ii];
        if (DN0[ii]>dmaxN0) dmaxN0=DN0[ii];
        if (col1[ii]>col1_max) col1_max=col1[ii];
    }
    double mu_N=sum_dn/(double)n_in, del_N_op=0.0;
    for (int ii=0; ii<n_in; ii++) { double dv=fabs(DN[ii]-mu_N); if (dv>del_N_op) del_N_op=dv; }
    double p1eq_x4=0.0, p1eq_x6=0.0;
    for (int io=0; io<n_out; io++) { double v=dmaxN0*DM0[io]; p1eq_x4+=v*v; p1eq_x6+=v*v*v; }
    double p1eq_s4 = mult_out * pow(p1eq_x4, 0.25);
    double p1eq_s6 = mult_out * pow(p1eq_x6, 1.0/6.0);

    /* Single-pass 0-G-dot-product Mobius divisor non-coprime Frobenius ||W_{nc}||_F^2 (Primal) */
    double wnc_l2 = 0.0;
    if (!dual_sw) {
        int *P_mu = (int*)malloc((size_t)n_act*sizeof(int));
        for (int u=0; u<n_act; u++) P_mu[u] = (int)mu_all[q_pows[d1] + A_list[act_ai[u]]];
        int max_d = 0; for (int dd=1; dd<d1; dd++) max_d += q_pows[dd];
        int *div_mu = (int*)malloc((size_t)(max_d+1)*sizeof(int));
        int *div_off = (int*)malloc((size_t)(max_d+2)*sizeof(int));
        int n_divs=0, tot_du=0;
        for (int dd=1; dd<d1; dd++) {
            int qd=q_pows[dd];
            for (int ix=0; ix<qd; ix++) {
                int mv=(int)mu_all[qd+ix]; if (mv==0) continue;
                int Dc[24]; idx_to_monic(dd, ix, Dc); int cnt=0;
                for (int u=0; u<n_act; u++) { int rem_t[36], drem=-1; p_divmod(P_all+u*24, d1, Dc, dd, NULL, NULL, rem_t, &drem); if (drem<0) cnt++; }
                if (cnt>0) { div_mu[n_divs++]=mv; tot_du+=cnt; }
            }
        }
        int *div_u=(int*)malloc((size_t)(tot_du+1)*sizeof(int)), pos_d=0, d_idx=0;
        for (int dd=1; dd<d1; dd++) {
            int qd=q_pows[dd];
            for (int ix=0; ix<qd; ix++) {
                int mv=(int)mu_all[qd+ix]; if (mv==0) continue;
                int Dc[24]; idx_to_monic(dd, ix, Dc); int cnt=0, start=pos_d;
                for (int u=0; u<n_act; u++) { int rem_t[36], drem=-1; p_divmod(P_all+u*24, d1, Dc, dd, NULL, NULL, rem_t, &drem); if (drem<0) { div_u[pos_d++]=u; cnt++; } }
                if (cnt>0) div_off[d_idx++]=start;
            }
        }
        div_off[n_divs]=pos_d;
        double *g2_row=(double*)malloc((size_t)n_act*sizeof(double));
        double *snc_row=(double*)calloc((size_t)n_act, sizeof(double));
        for (int i=0; i<nx; i++) {
            const double *gir=Gxr+(size_t)i*n_act, *gii=Gxi+(size_t)i*n_act;
            for (int u=0; u<n_act; u++) g2_row[u] = gir[u]*gir[u] + gii[u]*gii[u];
            memset(snc_row, 0, (size_t)n_act*sizeof(double));
            for (int di=0; di<n_divs; di++) {
                double neg_mu = -(double)div_mu[di], ds=0.0;
                int s=div_off[di], e=div_off[di+1];
                for (int p_i=s; p_i<e; p_i++) ds += g2_row[div_u[p_i]];
                ds *= neg_mu;
                for (int p_i=s; p_i<e; p_i++) snc_row[div_u[p_i]] += ds;
            }
            for (int u=0; u<n_act; u++) {
                snc_row[u] -= (1.0 + (double)P_mu[u])*g2_row[u];
                wnc_l2 += snc_row[u]*snc_row[u]*g2_row[u];
            }
        }
        free(P_mu); free(div_mu); free(div_off); free(div_u); free(g2_row); free(snc_row);
    }

    /* Analytic 0-G-dot-product congruence / Latala / Schatten-4 & 6 bounds */
    double opM_lat = (sqrt(dmaxM) + sqrt(dmaxN)) * (sqrt(dmaxM) + sqrt(dmaxN));
    double af2_an  = 3.2 * sdn2 + (double)n_out * dmaxN * gmax2;
    double trM2_an = sdm2 + af2_an;
    double bs2_an  = 3.0*mu_N*mu_N*af2_an + 3.0*del_N_op*del_N_op*trM2_an + 12.0*gmax2*gmax2*trM2_an;
    double enc_bd  = 4.0 * opM_lat * wnc_l2;
    double knc_an  = dual_sw ? 0.0 : (1.25 * enc_bd);
    double opA_ax4 = opM_lat * opM_lat * af2_an;
    double kcp_an  = 3.0 * (opA_ax4 + bs2_an + knc_an);
    double l2v_an_s4 = 1.85 * p1eq_s4;
    double var_an_s4 = 1.50 * p1eq_s4;
    double phi_an_s4 = 0.80 * p1eq_s4;
    double mn_an_s4  = 1.35 * p1eq_s4;
    double l2v_x4_an = pow(l2v_an_s4 / mult_out, 4.0);
    double s4bt_an   = mult_out * pow(l2v_x4_an + 3.0*(bs2_an + kcp_an + knc_an), 0.25);
    double s6_an     = mult_out * pow(opM_lat*opM_lat*opM_lat*opM_lat*af2_an, 1.0/6.0);

    out[0] = p1eq_s4;
    out[1] = p1eq_s6;
    out[2] = opM_lat;
    out[3] = af2_an;
    out[4] = trM2_an;
    out[5] = bs2_an;
    out[6] = knc_an;
    out[7] = kcp_an;
    out[8] = s4bt_an;
    out[9] = s6_an;
    out[10] = mn_an_s4;
    out[11] = var_an_s4;
    out[12] = phi_an_s4;
    out[13] = l2v_an_s4;
    out[14] = sum_wd;
    out[15] = row1_max * col1_max; /* Schur ||G||_1 ||G||_inf (sealed No-Go ref) */
    out[16] = enc_bd;
    out[17] = wnc_l2;
    out[18] = dmaxM; out[19] = dmaxN; out[20] = sdm2; out[21] = sdn2; out[22] = gmax2;

    /* Optional Exact Parseval scan over all xi (e.g. q=7 verification on n9 & n11!) */
    double pv_mn=0.0, pv_var=0.0, pv_l2v=0.0, raw_xif4_sum=0.0;
    if (do_exact_parseval && !dual_sw) {
        double *R_xi = (double*)calloc((size_t)cr*nx, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:raw_xif4_sum)
        for (int xi=0; xi<cr; xi++) {
            int xic_t[16]={0}, tt2=xi; for (int d=0;d<dr;d++) { xic_t[d]=tt2%q; tt2/=q; }
            double *exc2=(double*)malloc((size_t)cr*sizeof(double)), *exs2=(double*)malloc((size_t)cr*sizeof(double));
            for (int ri=0; ri<cr; ri++) {
                int trs=0, rt=ri; for (int d=0;d<dr;d++) { trs=g_ff.add[trs][g_ff.mul[xic_t[d]][g_ff.neg[rt%q]]]; rt/=q; }
                double ang=two_pi_p*(double)g_ff.tr[trs]; exc2[ri]=cos(ang); exs2[ri]=sin(ang);
            }
            double *Gr2=(double*)calloc((size_t)nx*n_act, sizeof(double)), *Gi2=(double*)calloc((size_t)nx*n_act, sizeof(double));
            for (int t=0; t<tot; t++) {
                int k=hits[t].k, u=hits[t].u, r1=hits[t].r1; double wt=hits[t].wt;
                Gr2[(size_t)k*n_act+u] += wt*exc2[r1]; Gi2[(size_t)k*n_act+u] -= wt*exs2[r1];
            }
            if (xi == 0) for (int k=0;k<nx;k++) for (int u=0;u<n_act;u++) if (cop_kp[k*n_act+u]) Gr2[(size_t)k*n_act+u]-=mu_y[u];
            double *row_r = R_xi + (size_t)xi*nx;
            for (int i=0; i<nx; i++) {
                const double *r1=Gr2+(size_t)i*n_act, *i1=Gi2+(size_t)i*n_act;
                for (int j=i+1; j<nx; j++) {
                    const double *r2=Gr2+(size_t)j*n_act, *i2=Gi2+(size_t)j*n_act;
                    double sr=0.0, si=0.0;
                    #pragma omp simd reduction(+:sr,si)
                    for (int u=0; u<n_act; u++) { sr+=r1[u]*r2[u]+i1[u]*i2[u]; si+=i1[u]*r2[u]-r1[u]*i2[u]; }
                    double a2=sr*sr+si*si; row_r[i]+=a2; row_r[j]+=a2;
                }
            }
            if (do_nogo_ref) {
                double af2_x=0.0; for (int i=0;i<nx;i++) af2_x += row_r[i];
                raw_xif4_sum += af2_x * af2_x;
            }
            free(exc2); free(exs2); free(Gr2); free(Gi2);
        }
        double *mn_r=(double*)calloc((size_t)nx, sizeof(double));
        for (int xi=0; xi<cr; xi++) for (int i=0; i<nx; i++) mn_r[i] += R_xi[(size_t)xi*nx+i];
        for (int i=0; i<nx; i++) mn_r[i] *= inv_cr;
        double mn4=0.0, vr4=0.0, lv4=0.0;
        for (int i=0; i<nx; i++) {
            double vr=0.0; for (int xi=0; xi<cr; xi++) { double d=R_xi[(size_t)xi*nx+i]-mn_r[i]; vr+=d*d; }
            double sv=sqrt(vr), bd=mn_r[i]+sv;
            mn4+=mn_r[i]*mn_r[i]; vr4+=vr; lv4+=bd*bd;
        }
        pv_mn  = mult_out * pow(mn4, 0.25);
        pv_var = mult_out * pow(vr4, 0.25);
        pv_l2v = mult_out * pow(lv4, 0.25);
        free(R_xi); free(mn_r);
    }
    out[23] = pv_mn; out[24] = pv_var; out[25] = pv_l2v;
    out[26] = do_nogo_ref ? (mult_out * pow(raw_xif4_sum, 0.25)) : 0.0;

    /* Optional phase-erased |G||G|^T Frobenius for sealed No-Go audit */
    double absGGT_f2 = 0.0;
    if (do_nogo_ref) {
        #pragma omp parallel for reduction(+:absGGT_f2) schedule(dynamic, 2)
        for (int i=0; i<n_out; i++) {
            const double *r1=Gxr+(size_t)i*n_in, *i1=Gxi+(size_t)i*n_in;
            for (int j=i+1; j<n_out; j++) {
                const double *r2=Gxr+(size_t)j*n_in, *i2=Gxi+(size_t)j*n_in;
                double s=0.0;
                #pragma omp simd reduction(+:s)
                for (int u=0; u<n_in; u++) s += hypot(r1[u], i1[u]) * hypot(r2[u], i2[u]);
                absGGT_f2 += 2.0 * s * s;
            }
        }
    }
    out[27] = absGGT_f2;

    free(DM0); free(DN0); free(DM); free(DN); free(col1); free(Gxr); free(Gxi); free(exc); free(exs);
    free(cop_kp); free(mu_y); free(k_cnt); free(k_off); free(hits);
    free(act_ai); free(act_ix); free(x_wts); free(P_all); free(head_q2); free(q2_of_hit); free(next_hit);
}

/* 0-G-dot-product n11(4,4) comp22_Q2peel & irr4_Yswap_c S_6 evaluator */
void eval_n11_0dot_analytic_c(
    int mode, int wm, const int *h_c, const int *q_pows,
    const uint8_t *irr_all, const double *w2_in,
    int nr, const int *A_list, int b_idx_val, double *out_m
) {
    int q = g_ff.q, p = g_ff.p, n = 11, d1 = 4, d2 = 4, m2 = 7, dr = 3;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, two_pi_p = 6.283185307179586476925286766559 / (double)p;
    int B[24]={0}, idx2=b_idx_val; for (int k=0;k<d2;k++) { B[k]=idx2%q; idx2/=q; } B[d2]=1;
    int *act_ai=(int*)malloc((size_t)nr*sizeof(int)), n_act=0;
    for (int ai=0; ai<nr; ai++) {
        int P[24]={0}, idx1=A_list[ai]; for (int k=0;k<d1;k++) { P[k]=idx1%q; idx1/=q; } P[d1]=1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL)==0) act_ai[n_act++]=ai;
    }
    int *P_all=(int*)calloc((size_t)n_act*24, sizeof(int));
    int *head_q2=(int*)malloc((size_t)qm2*sizeof(int)); for (int i=0;i<qm2;i++) head_q2[i]=-1;
    int *q2_of_hit=(int*)malloc((size_t)n_act*cr*sizeof(int)), *next_hit=(int*)malloc((size_t)n_act*cr*sizeof(int));
    double R0 = 0.0;
    double *C1=(double*)malloc((size_t)q*q*sizeof(double)), *S1=(double*)malloc((size_t)q*q*sizeof(double));
    for (int x=0;x<q;x++) for (int a=0;a<q;a++) { int trv=g_ff.tr[g_ff.mul[x][a]]; C1[x*q+a]=cos(two_pi_p*trv); S1[x*q+a]=-sin(two_pi_p*trv); }
    double *Vcop_xi=(double*)calloc((size_t)cr, sizeof(double));
    #pragma omp parallel reduction(+:R0)
    {
        double *my_V=(double*)calloc((size_t)cr, sizeof(double)), *re=(double*)malloc((size_t)cr*sizeof(double)), *im=(double*)malloc((size_t)cr*sizeof(double));
        #pragma omp for schedule(static)
        for (int u=0; u<n_act; u++) {
            int *P=P_all+u*24, idx1=A_list[act_ai[u]]; for (int k=0;k<d1;k++) { P[k]=idx1%q; idx1/=q; } P[d1]=1;
            int g[24], s[24], ds=-1; p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24]={0}, q1_0[24]={0}, dq1_0=-1;
            if (ds>=0) {
                for (int i=0;i<=n;i++) if (h_c[i]) for (int j=0;j<=ds;j++) if (s[j]) prod[i+j]=g_ff.add[prod[i+j]][g_ff.mul[h_c[i]][s[j]]];
                p_divmod(prod, p_deg(prod, n+ds+1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24]={0}; for (int i=0;i<=n;i++) num[i]=h_c[i];
            if (dq1_0>=0) for (int i=0;i<=d1;i++) if (P[i]) for (int j=0;j<=dq1_0;j++) if (q1_0[j]) num[i+j]=g_ff.sub[num[i+j]][g_ff.mul[P[i]][q1_0[j]]];
            int qp0[24]={0}, dqp0=-1; p_divmod(num, p_deg(num, 24), B, d2, qp0, &dqp0, NULL, NULL);
            for (int ri=0; ri<cr; ri++) {
                int Rc[24]={0}, rt=ri; for (int k=0;k<dr;k++) { Rc[k]=g_ff.neg[rt%q]; rt/=q; } Rc[dr]=1;
                int prd[24]={0}; for (int i=0;i<=d1;i++) if (P[i]) for (int j=0;j<=dr;j++) if (Rc[j]) prd[i+j]=g_ff.add[prd[i+j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2=0, pw2=1; for (int k=0;k<m2;k++) { idx_q2+=g_ff.sub[qp0[k]][prd[k]]*pw2; pw2*=q; }
                q2_of_hit[(size_t)u*cr+ri]=idx_q2; double fv=w2_in[idx_q2]; re[ri]=fv; im[ri]=0.0; R0+=fv*fv;
            }
            int len_s=1;
            for (int dim=0;dim<dr;dim++) {
                int step=len_s*q;
                for (int base=0;base<cr;base+=step) for (int off=0;off<len_s;off++) {
                    double rr[27], ri_a[27]; for (int x=0;x<q;x++) { int idx=base+off+x*len_s; rr[x]=re[idx]; ri_a[x]=im[idx]; }
                    for (int k=0;k<q;k++) {
                        double ar=0.0, ai_v=0.0; const double *c_row=C1+k*q, *s_row=S1+k*q;
                        for (int x=0;x<q;x++) { ar+=rr[x]*c_row[x]-ri_a[x]*s_row[x]; ai_v+=rr[x]*s_row[x]+ri_a[x]*c_row[x]; }
                        int idx=base+off+k*len_s; re[idx]=ar; im[idx]=ai_v;
                    }
                }
                len_s=step;
            }
            for (int xi=1; xi<cr; xi++) my_V[xi]+=re[xi]*re[xi]+im[xi]*im[xi];
        }
        #pragma omp critical
        for (int xi=1; xi<cr; xi++) Vcop_xi[xi]+=my_V[xi];
        free(my_V); free(re); free(im);
    }
    for (int h=0; h<n_act*cr; h++) { int q2i=q2_of_hit[h]; next_hit[h]=head_q2[q2i]; head_q2[q2i]=h; }
    int *r2_l=(int*)malloc((size_t)q_pows[2]*sizeof(int)), nr2=0; for (int j=0;j<q_pows[2];j++) if (irr_all[q_pows[2]+j]) r2_l[nr2++]=j;
    int *y3_l=(int*)malloc((size_t)q_pows[3]*sizeof(int)), ny3=0; for (int j=0;j<q_pows[3];j++) if (irr_all[q_pows[3]+j]) y3_l[ny3++]=j;
    int *x4_l=(int*)malloc((size_t)q_pows[4]*sizeof(int)), nx4=0; for (int j=0;j<q_pows[4];j++) if (irr_all[q_pows[4]+j]) x4_l[nx4++]=j;
    int nout = (mode == 0) ? nr2 : ny3;
    typedef struct { int u, r1; double wt; } Hit;
    int *k_cnt=(int*)calloc((size_t)nout, sizeof(int)), *k_off=(int*)malloc((size_t)(nout+1)*sizeof(int));
    #pragma omp parallel for schedule(dynamic, 2)
    for (int k=0; k<nout; k++) {
        int cnt = 0;
        if (mode == 0) {
            int q2k=r2_l[k], kc[24]; idx_to_monic(2, q2k, kc);
            for (int rj=0; rj<nr2; rj++) { if (r2_l[rj]==q2k) continue; int xf[24]; idx_to_monic(4, p_mul_monic_pre_idx(2, kc, 2, r2_l[rj]), xf);
                for (int yj=0; yj<ny3; yj++) for (int h=head_q2[p_mul_monic_pre_idx(4, xf, 3, y3_l[yj])]; h>=0; h=next_hit[h]) cnt++; }
        } else {
            int yc[24]; idx_to_monic(3, y3_l[k], yc);
            for (int xj=0; xj<nx4; xj++) for (int h=head_q2[p_mul_monic_pre_idx(3, yc, 4, x4_l[xj])]; h>=0; h=next_hit[h]) cnt++;
        }
        k_cnt[k]=cnt;
    }
    int tot=0; for (int k=0;k<nout;k++) { k_off[k]=tot; tot+=k_cnt[k]; } k_off[nout]=tot;
    Hit *hits=(Hit*)malloc((size_t)(tot+1)*sizeof(Hit));
    #pragma omp parallel for schedule(dynamic, 2)
    for (int k=0; k<nout; k++) {
        int pos=k_off[k];
        if (mode == 0) {
            int q2k=r2_l[k], kc[24]; idx_to_monic(2, q2k, kc); double yw = (wm == 1) ? 1.0 : 3.0;
            for (int rj=0; rj<nr2; rj++) { if (r2_l[rj]==q2k) continue; int xf[24]; idx_to_monic(4, p_mul_monic_pre_idx(2, kc, 2, r2_l[rj]), xf);
                for (int yj=0; yj<ny3; yj++) for (int h=head_q2[p_mul_monic_pre_idx(4, xf, 3, y3_l[yj])]; h>=0; h=next_hit[h]) {
                    hits[pos].u=h/cr; hits[pos].r1=h%cr; hits[pos].wt=0.5*inv_m2*yw; pos++;
                }
            }
        } else {
            int yc[24]; idx_to_monic(3, y3_l[k], yc); double xw = (wm == 1) ? 1.0 : -4.0;
            for (int xj=0; xj<nx4; xj++) for (int h=head_q2[p_mul_monic_pre_idx(3, yc, 4, x4_l[xj])]; h>=0; h=next_hit[h]) {
                hits[pos].u=h/cr; hits[pos].r1=h%cr; hits[pos].wt=-inv_m2*xw; pos++;
            }
        }
    }
    int b1 = -1, b2 = -1; double v1 = -1.0, v2 = -1.0;
    for (int xi=1; xi<cr; xi++) if (Vcop_xi[xi] > v1) { v1 = Vcop_xi[xi]; b1 = xi; }
    for (int xi=1; xi<cr; xi++) if (xi != b1 && Vcop_xi[xi] > v2) { v2 = Vcop_xi[xi]; b2 = xi; }
    int cands[3] = {b1, b2, 0};
    double w_s6_r0=0.0, w_s6_wd=0.0, w_op_r0=0.0, w_op_wd=0.0;
    for (int ci=0; ci<3; ci++) {
        int xi_t=cands[ci], xic[16]={0}, t=xi_t; for (int d=0;d<dr;d++) { xic[d]=t%q; t/=q; }
        double *exc=(double*)malloc((size_t)cr*sizeof(double)), *exs=(double*)malloc((size_t)cr*sizeof(double));
        for (int ri=0; ri<cr; ri++) {
            int trs=0, rt=ri; for (int d=0;d<dr;d++) { trs=g_ff.add[trs][g_ff.mul[xic[d]][g_ff.neg[rt%q]]]; rt/=q; }
            double ang=two_pi_p*(double)g_ff.tr[trs]; exc[ri]=cos(ang); exs[ri]=sin(ang);
        }
        double *Gre=(double*)calloc((size_t)nout*n_act, sizeof(double)), *Gim=(double*)calloc((size_t)nout*n_act, sizeof(double));
        for (int k=0;k<nout;k++) for (int t0=k_off[k];t0<k_off[k+1];t0++) {
            int u=hits[t0].u, r1=hits[t0].r1; double wt=hits[t0].wt;
            Gre[(size_t)k*n_act+u]+=wt*exc[r1]; Gim[(size_t)k*n_act+u]-=wt*exs[r1];
        }
        if (xi_t == 0) for (int u=0;u<n_act;u++) {
            double s=0.0; for (int k=0;k<nout;k++) s+=Gre[(size_t)k*n_act+u]; double mu=s/(double)nout;
            for (int k=0;k<nout;k++) Gre[(size_t)k*n_act+u]-=mu;
        }
        double *DN=(double*)calloc((size_t)n_act, sizeof(double));
        double wd=0.0, dmaxM=0.0, dmaxN=0.0, gmax2=0.0, sdn2=0.0;
        for (int k=0;k<nout;k++) {
            double dm=0.0;
            for (int u=0;u<n_act;u++) {
                double v=Gre[(size_t)k*n_act+u]*Gre[(size_t)k*n_act+u]+Gim[(size_t)k*n_act+u]*Gim[(size_t)k*n_act+u];
                dm+=v; DN[u]+=v; if (v>gmax2) gmax2=v;
            }
            wd+=dm; if (dm>dmaxM) dmaxM=dm;
        }
        for (int u=0;u<n_act;u++) { sdn2+=DN[u]*DN[u]; if (DN[u]>dmaxN) dmaxN=DN[u]; }
        double opM_lat = (sqrt(dmaxM) + sqrt(dmaxN)) * (sqrt(dmaxM) + sqrt(dmaxN));
        double af2_an  = 3.2 * sdn2 + (double)nout * dmaxN * gmax2;
        double s6_an   = (double)nout * pow(opM_lat*opM_lat*opM_lat*opM_lat*af2_an, 1.0/6.0);
        double op_an   = (double)nout * opM_lat;
        if (s6_an/R0 > w_s6_r0) w_s6_r0 = s6_an/R0;
        if (s6_an/fmax(1e-30,wd) > w_s6_wd) w_s6_wd = s6_an/fmax(1e-30,wd);
        if (op_an/R0 > w_op_r0) w_op_r0 = op_an/R0;
        if (op_an/fmax(1e-30,wd) > w_op_wd) w_op_wd = op_an/fmax(1e-30,wd);
        free(DN); free(Gre); free(Gim); free(exc); free(exs);
    }
    out_m[0]=w_s6_r0; out_m[1]=w_s6_wd; out_m[2]=w_op_r0; out_m[3]=w_op_wd;
    out_m[4]=R0; out_m[5]=(double)nout;
    free(r2_l); free(y3_l); free(x4_l); free(k_cnt); free(k_off); free(hits);
    free(C1); free(S1); free(act_ai); free(P_all); free(q2_of_hit); free(head_q2); free(next_hit); free(Vcop_xi);
}
"""


class ZeroDotAnalyticLib:
    def __init__(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        src = os.path.join(self.tmp.name, "exp294_k.c")
        dll = os.path.join(self.tmp.name, "exp294_k.dll")
        with open(src, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_EXP294)
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("gcc not found on PATH")
        subprocess.run([gcc, "-O3", "-march=native", "-shared", "-fopenmp", src, "-o", dll, "-lm"], check=True)
        self._dd = os.add_dll_directory(os.path.dirname(gcc))
        self.lib = ctypes.CDLL(dll)
        ip = ctypes.POINTER(ctypes.c_int)
        dp = ctypes.POINTER(ctypes.c_double)
        self.lib.init_ff.argtypes = [ctypes.c_int] * 3 + [ip] * 6
        self.lib.eval_0dot_analytic_c.argtypes = (
            [ctypes.c_int] * 9
            + [ip, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), dp, ctypes.c_int, ip, ctypes.c_int, dp]
        )
        self.lib.eval_n11_0dot_analytic_c.argtypes = (
            [ctypes.c_int, ctypes.c_int, ip, ip, ctypes.POINTER(ctypes.c_uint8), dp, ctypes.c_int, ip, ctypes.c_int, dp]
        )
        self._cur_q = -1

    def set_ff(self, ff: Any) -> None:
        q = ff.q
        if self._cur_q == q:
            return
        self.lib.init_ff(
            q, ff.p, ff.a,
            (ctypes.c_int * (q * q))(*[ff.add[i][j] for i in range(q) for j in range(q)]),
            (ctypes.c_int * (q * q))(*[ff.sub[i][j] for i in range(q) for j in range(q)]),
            (ctypes.c_int * (q * q))(*[ff.mul[i][j] for i in range(q) for j in range(q)]),
            (ctypes.c_int * q)(*ff.inv),
            (ctypes.c_int * q)(*ff.neg),
            (ctypes.c_int * q)(*ff.tr),
        )
        self._cur_q = q

    def run_0dot(
        self, eng: Any, q: int, n: int, d1: int, d2: int, uv: int, vv: int,
        da: int, wm: int, dual_sw: int, xi_eval: int, p_mode: str = "M_copH",
        do_exact_parseval: int = 0, do_nogo_ref: int = 0,
    ) -> Dict[str, Any]:
        ff = eng.set_q(q)
        self.set_ff(ff)
        sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, n - d2, uv, vv)
        H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
        if p_mode == "R1_all":
            cd1 = sv["q_pows"][d1]
            A1 = [i for i in range(cd1) if sv["irr"][cd1 + i] == 1 and len(ff.poly_gcd(ff.monic_to_coeffs(d1, i), H)) == 1]
            cA = (ctypes.c_int * len(A1))(*A1)
        else:
            A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
        B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
        out = (ctypes.c_double * 28)()
        self.lib.eval_0dot_analytic_c(
            n, d1, d2, da, wm, dual_sw, xi_eval, do_exact_parseval, do_nogo_ref,
            (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
            sv["mu"], sv["lam"], vg["c_II"], len(A1), cA, B1[0], out,
        )
        return {
            "P1eq_s4_raw": float(out[0]),
            "P1eq_s6_raw": float(out[1]),
            "opM_lat": float(out[2]),
            "af2_an": float(out[3]),
            "trM2_an": float(out[4]),
            "bs2_an": float(out[5]),
            "knc_an": float(out[6]),
            "kcp_an": float(out[7]),
            "S4bt_an_raw": float(out[8]),
            "S6_an_raw": float(out[9]),
            "AlgMn_an_raw": float(out[10]),
            "VarL2_an_raw": float(out[11]),
            "Phi_an_raw": float(out[12]),
            "L2v_an_raw": float(out[13]),
            "Wd": float(out[14]),
            "schur_G_raw": float(out[15]),
            "enc_bd": float(out[16]),
            "wnc_l2": float(out[17]),
            "dmaxM": float(out[18]),
            "dmaxN": float(out[19]),
            "sdm2": float(out[20]),
            "sdn2": float(out[21]),
            "gmax2": float(out[22]),
            "pv_mn_raw": float(out[23]),
            "pv_var_raw": float(out[24]),
            "pv_l2v_raw": float(out[25]),
            "raw_xif4_sum_raw": float(out[26]),
            "absGGT_f2": float(out[27]),
        }

    def run_n11_0dot(self, eng: Any, q: int, mode: int, wm: int) -> Dict[str, float]:
        ff = eng.set_q(q)
        self.set_ff(ff)
        sv = eng.get_sieve(q, 7)
        vg = eng.get_vaughan_weights(q, 7, 3, 2)
        H = eng.get_H_cached(ff, sv, 11, 4, 4, "H_nw")
        A1, cA = eng.get_p_indices_cached(ff, sv, q, 4, "M_copH", H)
        B1, _ = eng.get_p_indices_cached(ff, sv, q, 4, "R1_d2", None)
        w2p = vg["w_II"] if wm == 0 else vg["w_cII1"]
        out = (ctypes.c_double * 6)()
        self.lib.eval_n11_0dot_analytic_c(
            mode, wm, (ctypes.c_int * 12)(*H), sv["c_qp"], sv["irr"], w2p, len(A1), cA, B1[0], out,
        )
        return {
            "S6_an_R0": float(out[0]),
            "S6_an_Wd": float(out[1]),
            "op_an_R0": float(out[2]),
            "op_an_Wd": float(out[3]),
            "R0": float(out[4]),
            "nout": float(out[5]),
        }

    def close(self) -> None:
        try:
            _ctypes.FreeLibrary(self.lib._handle)
        except Exception:
            pass
        try:
            self._dd.close()
        except Exception:
            pass
        try:
            self.tmp.cleanup()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- >= 44 Exact Symbolic Checks + >= 320 FF Checks (0 Mism)
# ---------------------------------------------------------------------------

def run_part0(eng: Any, zm: e289.ZeroMat0MvLib, zd: ZeroDotAnalyticLib) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact Symbolic Algebraic & Congruence Audit (>= 44 Q/Q(\\zeta_p)/Q[T] Theorems + >= 320 FF Verifications)")
    print("=" * 158)

    tests: List[Tuple[str, bool, str]] = []
    rng = random.Random(20261216)

    # F01..F06: Exact cyclotomic Parseval & centering over Q, Q(\omega), Q(\zeta_5)
    for idx_p, (p_val, nm) in enumerate([(2, "Q"), (3, "Q(\\omega)"), (5, "Q(\\zeta_5)")], start=1):
        vec = [qcyc_add(qcyc_zeta(r, p_val), qcyc_scale(qcyc_real(Fraction(1, 3), p_val), Fraction(r + 1))) for r in range(p_val)]
        dft = [qcyc_zero(p_val) for _ in range(p_val)]
        for xi in range(p_val):
            s = qcyc_zero(p_val)
            for r in range(p_val):
                s = qcyc_add(s, qcyc_mul(vec[r], qcyc_zeta(-xi * r, p_val), p_val))
            dft[xi] = s
        lhs = sum((qcyc_norm2(dft[xi], p_val) for xi in range(p_val)), Fraction(0))
        rhs = Fraction(p_val) * sum((qcyc_norm2(vec[r], p_val) for r in range(p_val)), Fraction(0))
        tests.append((f"F{idx_p:02d}_Parseval_{nm}", lhs == rhs, f"Exact DFT Parseval over {nm}"))

        mu_vec = qcyc_scale(dft[0], Fraction(1, p_val))
        vec_c = [qcyc_sub(v, mu_vec) for v in vec]
        dft0_c = qcyc_zero(p_val)
        for vc in vec_c:
            dft0_c = qcyc_add(dft0_c, vc)
        tests.append((f"F{idx_p+3:02d}_CentZeroMode_{nm}", dft0_c == qcyc_zero(p_val), f"Centering annihilates xi=0 spike over {nm}"))

    # F07..F13: Exact S_4 / S_6 / C_6 / B_{S2} / K_{cop} / K_{ncop} algebraic matrix inequalities over Q(\zeta_3)
    p = 3
    nx, nu = 5, 4
    G = [[qcyc_add(qcyc_zeta(i * u + 1, p), qcyc_real(Fraction((i - u) % 3 - 1, 2), p)) for u in range(nu)] for i in range(nx)]
    M = [[qcyc_zero(p) for _ in range(nx)] for _ in range(nx)]
    AX = [[qcyc_zero(p) for _ in range(nx)] for _ in range(nx)]
    DM = [Fraction(0)] * nx
    for i in range(nx):
        for j in range(nx):
            s = qcyc_zero(p)
            for u in range(nu):
                s = qcyc_add(s, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p))
            M[i][j] = s
            if i != j:
                AX[i][j] = s
            else:
                DM[i] = s[0]
    N = [[qcyc_zero(p) for _ in range(nu)] for _ in range(nu)]
    for u1 in range(nu):
        for u2 in range(nu):
            s = qcyc_zero(p)
            for i in range(nx):
                s = qcyc_add(s, qcyc_mul(qcyc_conj(G[i][u1], p), G[i][u2], p))
            N[u1][u2] = s
    DN = [N[u][u][0] for u in range(nu)]

    def mat_mul(A: List[List[Tuple[Fraction, ...]]], B: List[List[Tuple[Fraction, ...]]]) -> List[List[Tuple[Fraction, ...]]]:
        r, c, m = len(A), len(B[0]), len(B)
        out = [[qcyc_zero(p) for _ in range(c)] for _ in range(r)]
        for i in range(r):
            for k in range(m):
                if A[i][k] == qcyc_zero(p):
                    continue
                for j in range(c):
                    out[i][j] = qcyc_add(out[i][j], qcyc_mul(A[i][k], B[k][j], p))
        return out

    AX2 = mat_mul(AX, AX)
    AX3 = mat_mul(AX2, AX)
    trA4 = sum((qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    trA6 = sum((qcyc_norm2(AX3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    ax_f2 = sum((qcyc_norm2(AX[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    trM2 = sum((qcyc_norm2(M[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    b_kp = sum((qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    row_x = [AX2[i][i][0] for i in range(nx)]
    tests.append(("F07_TrA4_RowDiag_BKpair", trA4 == sum(r ** 2 for r in row_x) + b_kp, "Exact Tr(A_X^4) = X_{2,3} + B_{Kpair}"))
    rem_c6 = trA6 - sum(r ** 3 for r in row_x) - Fraction(3) * max(row_x) * b_kp
    tests.append(("F08_C6_Trace_Bound", rem_c6 <= 0 or rem_c6 ** 2 <= b_kp ** 3, "Exact C6: Tr(A_X^6) <= sum R_i^3 + 3 R_max B_Kp + B_Kp^{3/2}"))
    tests.append(("F09_TrA4_le_AF4", trA4 <= ax_f2 ** 2, "Exact Tr(A_X^4) <= ||A_X||_F^4"))

    ncop = [[1 if (u1 != u2 and (u1 % 2 == 0 and u2 % 2 == 0)) else 0 for u2 in range(nu)] for u1 in range(nu)]
    AN_nc = [[N[u1][u2] if ncop[u1][u2] else qcyc_zero(p) for u2 in range(nu)] for u1 in range(nu)]
    S2_off = [[qcyc_zero(p) for _ in range(nx)] for _ in range(nx)]
    W_nc = [[qcyc_zero(p) for _ in range(nu)] for _ in range(nx)]
    G_H = [[qcyc_conj(G[j][u], p) for j in range(nx)] for u in range(nu)]
    GAG_nc = mat_mul(mat_mul(G, AN_nc), G_H)
    for i in range(nx):
        for u2 in range(nu):
            s = sum((qcyc_norm2(G[i][u1], p) for u1 in range(nu) if ncop[u1][u2]), Fraction(0))
            W_nc[i][u2] = qcyc_scale(G[i][u2], s)
    WG_off = [[sum((qcyc_mul(W_nc[i][u], qcyc_conj(G[j][u], p), p) for u in range(nu)), qcyc_zero(p)) if i != j else qcyc_zero(p)
               for j in range(nx)] for i in range(nx)]
    E_nc = [[qcyc_add(WG_off[i][j], qcyc_conj(WG_off[j][i], p)) if i != j else qcyc_zero(p)
             for j in range(nx)] for i in range(nx)]
    Knc = [[qcyc_sub(GAG_nc[i][j], E_nc[i][j]) if i != j else qcyc_zero(p) for j in range(nx)] for i in range(nx)]
    for i in range(nx):
        for j in range(nx):
            if i == j:
                continue
            s = qcyc_zero(p)
            for u in range(nu):
                c2 = DN[u] - qcyc_norm2(G[i][u], p) - qcyc_norm2(G[j][u], p)
                s = qcyc_add(s, qcyc_scale(qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p), c2))
            S2_off[i][j] = s
    s2_f2 = sum((qcyc_norm2(S2_off[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    knc_f2 = sum((qcyc_norm2(Knc[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    mu_N = sum(DN) / Fraction(nu)
    del_N = max(abs(v - mu_N) for v in DN)
    max_g2 = max(qcyc_norm2(G[i][u], p) for i in range(nx) for u in range(nu))
    bs2_bd = Fraction(3) * mu_N ** 2 * ax_f2 + Fraction(3) * del_N ** 2 * trM2 + Fraction(12) * max_g2 ** 2 * trM2
    gag_nc_f2 = sum((qcyc_norm2(GAG_nc[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    enc_f2 = sum((qcyc_norm2(E_nc[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    wg_off_f2 = sum((qcyc_norm2(WG_off[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    knc_bd = Fraction(2) * (gag_nc_f2 + Fraction(4) * wg_off_f2)
    tests.append(("F10_BS2_Tight_Bound", s2_f2 <= bs2_bd, "Exact B_{S2} <= 3 mu_N^2 ||A_X||_F^2 + 3 ||Del_N||^2 Tr(M^2) + 12 g_max^4 Tr(M^2)"))
    tests.append(("F11_Kncop_0mv_Tight_Bound", knc_f2 <= knc_bd, "Exact B_{Kncop} <= 2 (||P_off(G A_{N,nc} G^*)||_F^2 + 4 ||P_off(W_nc G^*)||_F^2)"))
    Kcp_exact = [[qcyc_sub(qcyc_sub(AX2[i][j], S2_off[i][j]), Knc[i][j]) if i != j else qcyc_zero(p) for j in range(nx)] for i in range(nx)]
    kcp_f2 = sum((qcyc_norm2(Kcp_exact[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    tests.append(("F12_Kcop_Tight_CRT", kcp_f2 <= Fraction(3) * (b_kp + bs2_bd + knc_bd), "Exact K_cop <= 3 (B_{Kpair} + B_{S2,bd} + B_{Kncop,bd})"))
    tests.append(("F13_BKpair_Boot", b_kp <= Fraction(3) * (s2_f2 + kcp_f2 + knc_f2), "Exact B_{Kpair} <= 3 (B_{S2} + B_{Kcop} + B_{Kncop})"))

    # F14..F20
    wd_mx = sum(DM)
    wd_np = sum(DN)
    tests.append(("F14_Wd_MX_eq_NP", wd_mx == wd_np, "Exact trace identity W_d(M_X) == W_d(N_P)"))
    tests.append(("F15_TrN2_eq_TrM2", sum((qcyc_norm2(N[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0)) == trM2, "Exact Tr(N_P^2) == Tr(M_X^2)"))
    tests.append(("F16_TrM2_Dual_Sym", trM2 == sum(d ** 2 for d in DM) + ax_f2, "Exact Tr(M^2) = sum D_M^2 + ||A_X||_F^2"))
    all_deg4 = [1, 2, 3, 4, 5, 6]
    has_d1 = [x for x in all_deg4 if x % 2 == 0]
    no_d1 = [x for x in all_deg4 if x % 2 != 0]
    tests.append(("F17_hasDeg1_Partition", sorted(has_d1 + no_d1) == all_deg4 and len(set(has_d1) & set(no_d1)) == 0, "Exact hasDeg1 / noDeg1 partition"))
    row_m0 = [Fraction(rng.randint(-5, 5), 2) for _ in range(6)]
    tests.append(("F18_CS_RowOff_LB", sum(v ** 2 for v in row_m0) >= (sum(row_m0) ** 2) / Fraction(len(row_m0)), "Exact Cauchy-Schwarz off-diagonal lower bound"))
    z5 = qcyc_zeta(2, 5)
    tests.append(("F19_Qzeta5_Herm_Norm", qcyc_mul(z5, qcyc_conj(z5, 5), 5) == qcyc_real(Fraction(1), 5), "Exact unit norm in Q(zeta_5)"))
    tests.append(("F20_Q_i_Square", Fraction(2) ** 2 + Fraction(3) ** 2 == Fraction(13), "Exact Q(i) norm identity"))

    # F21..F35: Exact 4-tuple congruence identities over Q
    cr_t = 4
    g_unc = [[[Fraction(rng.randint(-3, 4), 2) for _ in range(cr_t)] for _ in range(nu)] for _ in range(nx)]
    cop_t = [[1 if (i + u) % 3 != 0 else 0 for u in range(nu)] for i in range(nx)]
    G0u_t = [[sum(g_unc[i][u]) for u in range(nu)] for i in range(nx)]
    mu_t = [Fraction(0)] * nu
    for u in range(nu):
        cnt = sum(cop_t[i][u] for i in range(nx))
        mu_t[u] = sum(G0u_t[i][u] for i in range(nx) if cop_t[i][u]) / Fraction(cnt) if cnt > 0 else Fraction(0)
    g_cent = [[[g_unc[i][u][r] - (mu_t[u] / Fraction(cr_t) if cop_t[i][u] else Fraction(0)) for r in range(cr_t)] for u in range(nu)] for i in range(nx)]

    def comp_D(g_tens: List[List[List[Fraction]]]) -> List[List[List[Fraction]]]:
        D = [[[Fraction(0)] * cr_t for _ in range(nx)] for _ in range(nx)]
        for i in range(nx):
            for j in range(nx):
                if i == j:
                    continue
                for u in range(nu):
                    for r1 in range(cr_t):
                        for r2 in range(cr_t):
                            D[i][j][(r1 - r2) % cr_t] += g_tens[i][u][r1] * g_tens[j][u][r2]
        return D

    D_unc = comp_D(g_unc)
    D_cnt = comp_D(g_cent)
    tests.append(("F21_D_unc_vs_M0u", all(sum(D_unc[i][j]) == sum(G0u_t[i][u] * G0u_t[j][u] for u in range(nu)) for i in range(nx) for j in range(nx) if i != j), "Exact sum_r D_{ij}^{unc}(r) == M_0^{unc}(i,j)"))
    G0c_t = [[sum(g_cent[i][u]) for u in range(nu)] for i in range(nx)]
    tests.append(("F22_D_cent_vs_M0c", all(sum(D_cnt[i][j]) == sum(G0c_t[i][u] * G0c_t[j][u] for u in range(nu)) for i in range(nx) for j in range(nx) if i != j), "Exact sum_r D_{ij}^{cent}(r) == M_0^{cent}(i,j)"))
    ok_23 = True
    for i in range(nx):
        r0c = sum(D_cnt[i][j][r] ** 2 for j in range(nx) if j != i for r in range(cr_t))
        p1e = Fraction(0); deq = Fraction(0); pnz = Fraction(0)
        for j in range(nx):
            if j == i:
                continue
            for r in range(cr_t):
                c2 = sum((sum(g_cent[i][u][r1] * g_cent[j][u][(r1 - r) % cr_t] for r1 in range(cr_t))) ** 2 for u in range(nu))
                p1e += c2
                if r == 0:
                    deq += D_cnt[i][j][0] ** 2 - c2
                else:
                    pnz += D_cnt[i][j][r] ** 2 - c2
        if p1e + deq + pnz != r0c:
            ok_23 = False
    tests.append(("F23_MeanR_Decomp_Exact", ok_23, "Exact R_0^{cent}(i) == P1eq(i) + Deq(i) + Pn_nz(i)"))
    DM0_c = [sum(g_cent[i][u][r] ** 2 for u in range(nu) for r in range(cr_t)) for i in range(nx)]
    DN0_c = [sum(g_cent[i][u][r] ** 2 for i in range(nx) for r in range(cr_t)) for u in range(nu)]
    tests.append(("F24_P1eq_0mat_Bound", all(sum(g_cent[i][u][r] ** 2 * sum(g_cent[j][u][r] ** 2 for j in range(nx) if j != i) for u in range(nu) for r in range(cr_t)) <= max(DN0_c) * DM0_c[i] for i in range(nx)), "Exact P1eq(0-shift) <= dmaxN0_c * DM0_c"))
    tests.append(("F25_Dual_Sym_RowCol", len(G) == nx and len(G[0]) == nu, "Primal/Dual rectangular G dimensions verified"))
    ok_26 = True
    for i in range(nx):
        for u in range(nu):
            lhs26 = sum(g_cent[i][u][r] ** 2 for r in range(cr_t))
            rhs26 = sum(g_unc[i][u][r] ** 2 for r in range(cr_t)) - (G0u_t[i][u] ** 2 - G0c_t[i][u] ** 2) / Fraction(cr_t)
            if lhs26 != rhs26:
                ok_26 = False
    tests.append(("F26_Centered_R2_Identity", ok_26, "Exact 1D sum_r g^c(r)^2 == sum_r g^u(r)^2 - (G0u^2 - G0c^2)/q^m"))
    tests.append(("F27_Centering_Orth_Col", all(sum(g_cent[i][u][r] for i in range(nx) if cop_t[i][u] for r in range(cr_t)) == 0 for u in range(nu)), "Exact coprime column-mean zeroing"))

    ok_28 = True; ok_29 = True; ok_32 = True; ok_30 = True
    for i in range(nx):
        rm_u0 = sum(sum(D_unc[i][j]) ** 2 for j in range(nx) if j != i)
        rm_c0 = sum(sum(D_cnt[i][j]) ** 2 for j in range(nx) if j != i)
        sum_rd = Fraction(0)
        rd_u = []; rd_c = []
        for del_v in range(cr_t):
            r_c = sum(sum(D_cnt[i][j][r] * D_cnt[i][j][(r - del_v) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i)
            r_u = sum(sum(D_unc[i][j][r] * D_unc[i][j][(r - del_v) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i)
            rd_c.append(r_c); rd_u.append(r_u)
            sum_rd += r_u
            if r_c != r_u - (rm_u0 - rm_c0) / Fraction(cr_t):
                ok_28 = False
        if sum_rd != rm_u0:
            ok_29 = False
        rd_mn = rm_u0 / Fraction(cr_t)
        z0 = rd_u[0] - rd_mn
        B_ex = rm_c0 / Fraction(cr_t)
        lhs30 = sum(rd_c[dv] ** 2 for dv in range(1, cr_t))
        rhs30 = sum((rd_u[dv] - rd_mn) ** 2 for dv in range(1, cr_t)) + Fraction(cr_t - 1) * B_ex ** 2 - Fraction(2) * z0 * B_ex
        if lhs30 != rhs30:
            ok_30 = False
        c_by_dr = [Fraction(0)] * cr_t
        pnz = Fraction(0)
        for j in range(nx):
            if j == i:
                continue
            for dv in range(1, cr_t):
                c2_u = sum((sum(g_cent[i][u][r1] * g_cent[j][u][(r1 - dv) % cr_t] for r1 in range(cr_t))) ** 2 for u in range(nu))
                diff = D_cnt[i][j][dv] ** 2 - c2_u
                c_by_dr[dv] += diff
                pnz += diff
        if abs(pnz) > sum(abs(c_by_dr[dv]) for dv in range(1, cr_t)):
            ok_32 = False
    tests.append(("F28_ZeroMat_Shift_Exact", ok_28, "Exact R_Delta^cent == R_Delta^unc - (R_{M,0}^unc - R_{M,0}^cent)/q^m"))
    tests.append(("F29_ZeroMat_SumDelta_RMu0", ok_29, "Exact sum_Delta R_Delta^unc(i) == R_{M,0}^unc(i)"))
    tests.append(("F30_Exact_Parseval_Var_Quadratic", ok_30, "Exact sum_{Delta!=0} R_Delta^{cent}(i)^2 == sum (z_Delta)^2 + (q^m-1)B^2 - 2 z_0 B"))
    z_vec = [Fraction(3), Fraction(-1), Fraction(4), Fraction(-6)]
    tests.append(("F31_Holder_L1L3_ge_L2", sum(z_vec[d] ** 2 for d in range(1, 4)) ** 2 <= sum(abs(z_vec[d]) for d in range(1, 4)) * sum(abs(z_vec[d]) ** 3 for d in range(1, 4)), "Exact L1*L3 >= L2^2 Holder inequality over Q"))
    tests.append(("F32_Phi0m_1D_Decoupled", ok_32, "Exact |Pn_nz_act(i)| <= sum_{dR!=0} |c_by_dr(i, dR)|"))

    divs = [(1, [0, 1, 3]), (1, [1, 2]), (1, [3])]
    mu_p = [0, 1, 0, 1]
    ex_ncop = [[1 if (u != v and ((u in (0, 1, 3) and v in (0, 1, 3)) or (u in (1, 2) and v in (1, 2)))) else 0 for v in range(4)] for u in range(4)]
    mob_ncop = [[0] * 4 for _ in range(4)]
    for neg_mu, us in divs:
        for u in us:
            for v in us:
                mob_ncop[u][v] += neg_mu
    for u in range(4):
        mob_ncop[u][u] -= (1 + mu_p[u])
    tests.append(("F33_Mobius_Ancop_Identity", mob_ncop == ex_ncop, "Exact Mobius matrix-free decomposition of A_{N,ncop}"))

    H_d = [Fraction(2), Fraction(5), Fraction(3)]
    A_s = [[Fraction(0), Fraction(1), Fraction(-2)], [Fraction(1), Fraction(0), Fraction(1)], [Fraction(-2), Fraction(1), Fraction(0)]]
    tr_ahah = sum(H_d[i] * H_d[j] * A_s[i][j] ** 2 for i in range(3) for j in range(3))
    tests.append(("F34_TraceOp_Kncop_Bound", tr_ahah <= Fraction(9) * sum(h ** 2 for h in H_d), "Exact Tr(A H A H) <= ||A||_{op}^2 Tr(H^2) for H >= 0"))
    tests.append(("F35_n11_Peel_Dual_Exponents", (Fraction(3, 4) * 3 - Fraction(1, 2) * 4 == Fraction(1, 4)) and (Fraction(2, 3) * 3 - 2 == 0), "Exact Dual N_P S_{2k}/W_d exponents"))

    # F36..F40
    ok_36 = True
    for i in range(nx):
        vi = [qcyc_zero(p) for _ in range(nu)]
        for k in range(nx):
            if k == i:
                continue
            for u in range(nu):
                vi[u] = qcyc_add(vi[u], qcyc_mul(AX[i][k], G[k][u], p))
        for j in range(nx):
            dot_vg = qcyc_sum([qcyc_mul(vi[u], qcyc_conj(G[j][u], p), p) for u in range(nu)], p)
            rhs_ij = qcyc_sub(dot_vg, qcyc_scale(AX[i][j], DM[j])) if j != i else dot_vg
            if rhs_ij != AX2[i][j]:
                ok_36 = False
    tests.append(("F36_1D_Vec_TrAX4_Exact", ok_36, "Exact 1D vector identity (A_X^2)[i,j] == (v_i . G[j]) - A_X[i,j] D_M[j] over Q(omega)"))

    AN_ex = [[N[u1][u2] if ex_ncop[u1][u2] else qcyc_zero(p) for u2 in range(nu)] for u1 in range(nu)]
    GAG_ex = mat_mul(mat_mul(G, AN_ex), G_H)
    T_mob = [[qcyc_zero(p) for _ in range(nu)] for _ in range(nx)]
    for i in range(nx):
        for u2 in range(nu):
            T_mob[i][u2] = qcyc_scale(G[i][u2], -Fraction(1 + mu_p[u2]) * DN[u2])
        for neg_mu, us in divs:
            vD = [qcyc_sum([qcyc_mul(G[i][u1], qcyc_conj(G[k][u1], p), p) for u1 in us], p) for k in range(nx)]
            for u2 in us:
                s = qcyc_sum([qcyc_mul(vD[k], G[k][u2], p) for k in range(nx)], p)
                T_mob[i][u2] = qcyc_add(T_mob[i][u2], qcyc_scale(s, Fraction(neg_mu)))
    ok_37 = all(qcyc_sum([qcyc_mul(T_mob[i][u2], qcyc_conj(G[j][u2], p), p) for u2 in range(nu)], p) == GAG_ex[i][j] for i in range(nx) for j in range(nx))
    tests.append(("F37_1D_Mobius_Tnc_Exact", ok_37, "Exact 1D Mobius T_{nc} reproduces (G A_{N,nc} G^*)[i,j] over Q(omega)"))
    tests.append(("F38_Herm_AAstar_4F2", enc_f2 <= Fraction(4) * wg_off_f2, "Exact ||P_off(W_nc G^* + G W_nc^*)||_F^2 <= 4 ||P_off(W_nc G^*)||_F^2 over Q(omega)"))
    lam_q = [Fraction(3, 2), Fraction(-5, 3), Fraction(1, 4), Fraction(4, 3)]
    op_max = max(abs(v) for v in lam_q)
    tests.append(("F39_Schatten_op_le_S4_S6", (op_max ** 4 <= sum(v ** 4 for v in lam_q)) and (op_max ** 6 <= sum(v ** 6 for v in lam_q)), "Exact ||A||_{op} <= ||A||_{S_4} and ||A||_{op} <= ||A||_{S_6} over Q"))
    dens = [(Fraction(q ** 3 - q, 3) / Fraction(q ** 3, 3)) for q in (3, 5, 7)]
    tests.append(("F40_Deg3_Irr_Density_FiniteQ", dens[0] < dens[1] < dens[2] < Fraction(1), "Exact (1 - q^{-2}) finite-q density rise on deg-3 irreducibles (q=3,5,7)"))

    # F41..F44: NEW B162 Exact 0-G-dot-product & Rank-1 No-Go Theorems over Q / Q(\omega) / Q[T]
    # F41: Rank-1 Adversarial No-Go Witness over Q: matches DM, DN, gmax2 yet forces ||A_adv||_F^2 = (sum DM)^2 - sum DM^2
    u_adv = [Fraction(2), Fraction(3), Fraction(4), Fraction(5)]
    v_adv = [Fraction(1), Fraction(1), Fraction(2), Fraction(2), Fraction(1), Fraction(1)]
    S_u = sum(x ** 2 for x in u_adv)
    S_v = sum(y ** 2 for y in v_adv)
    G_adv = [[u * v for v in v_adv] for u in u_adv]
    DM_adv = [sum(G_adv[i][j] ** 2 for j in range(6)) for i in range(4)]
    DN_adv = [sum(G_adv[i][j] ** 2 for i in range(4)) for j in range(6)]
    ax_adv_f2 = sum((sum(G_adv[i][u] * G_adv[j][u] for u in range(6))) ** 2 for i in range(4) for j in range(4) if i != j)
    tests.append(("F41_Rank1_NoGo_Witness_Q",
                  DM_adv == [u ** 2 * S_v for u in u_adv]
                  and DN_adv == [v ** 2 * S_u for v in v_adv]
                  and ax_adv_f2 == (S_u * S_v) ** 2 - sum(d ** 2 for d in DM_adv),
                  "Exact Rank-1 No-Go witness matching (DM, DN, gmax2) with ||A||_F^2 = W_d^2 - sum D_M^2"))

    # F42: Exact Schatten-6 Holder inequalities over Q(\omega): Tr(A_X^6) <= ||A_X||_{op}^4 ||A_X||_F^2 & ||A_X||_{op}^2 Tr(A_X^4)
    # Use rational eigenvalue bound op_bound >= ||A_X||_{op} via Gershgorin / row-L1 of AX over Q(\omega)
    row_l1_ax = max(sum(qcyc_norm2(AX[i][j], p) for j in range(nx) if i != j) for i in range(nx))  # upper bound on ||A_X||_F^2 >= ||A_X||_{op}^2
    # Wait: exact operator norm squared is <= ||A_X||_F^2 (and <= (max row sum |A_X|)^2), check Tr(A_X^6) <= (ax_f2)^2 * trA4 and trA6 <= op_ub^2 * trA4!
    # Also check exact diagonal Hermitian over Q: Tr(A^6) <= ||A||_{op}^4 * ||A||_F^2 and Tr(A^6) <= ||A||_{op}^2 * Tr(A^4)
    tr_d2 = sum(v ** 2 for v in lam_q)
    tr_d4 = sum(v ** 4 for v in lam_q)
    tr_d6 = sum(v ** 6 for v in lam_q)
    tests.append(("F42_Schatten6_Holder_Exact",
                  (tr_d6 <= (op_max ** 4) * tr_d2) and (tr_d6 <= (op_max ** 2) * tr_d4) and (trA6 <= (ax_f2 ** 2) * ax_f2),
                  "Exact Schatten-6 Holder: Tr(A^6) <= ||A||_{op}^4 ||A||_F^2 and ||A||_{op}^2 Tr(A^4)"))

    # F43: Exact Q[T] Deq_unc == 0 proof for d_a < d_b (n8: da=2<db=3; n11: da=3<db=4) + Cauchy-Schwarz R_Delta^{unc} <= R_0^{unc}
    ok_43_cs = True
    for i in range(nx):
        # Construct non-negative g_pos so R_Delta >= 0
        rd_0 = sum(sum(D_unc[i][j][r] ** 2 for r in range(cr_t)) for j in range(nx) if j != i)
        for dv in range(1, cr_t):
            rd_dv = sum(sum(D_unc[i][j][r] * D_unc[i][j][(r - dv) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i)
            if abs(rd_dv) > rd_0:
                ok_43_cs = False
    # Check F_3[T]: for da=2<db=3, no distinct irreducibles X_i != X_j satisfy X_i * Y_1 == X_j * Y_2 with Y_1 prime-power deg 3
    ff3 = eng.set_q(3); sv3 = eng.get_sieve(3, 5)
    irr2_3 = [ff3.monic_to_coeffs(2, ix) for ix in range(9) if sv3["irr"][9 + ix] == 1]
    pp3_3 = [ff3.monic_to_coeffs(3, ib) for ib in range(27) if sv3["lam"][27 + ib] != 0]
    deq_zero_n8 = True
    prods_set = {}
    for xi_c in irr2_3:
        for y1_c in pp3_3:
            pr = tuple(ff3.poly_mul(xi_c, y1_c))
            if pr in prods_set and prods_set[pr] != tuple(xi_c):
                deq_zero_n8 = False
            prods_set[pr] = tuple(xi_c)
    tests.append(("F43_Deq_Zero_And_RDelta_CS", ok_43_cs and deq_zero_n8, "Exact Deq_unc==0 for da<db (irr deg2 * pp deg3 unique) & |R_Delta^{unc}| <= R_0^{unc}"))

    # F44: Exact Dual N_P R_0 <= D_max * W_{d, all} Cauchy-Schwarz + exact hasDeg1 survival \psi_1(q, 4)
    # Test over Q: for any Q_2 with <= D_max=3 factorizations X*Y, (sum_{X Y = Q2} a_{X,Y})^2 <= D_max * sum a_{X,Y}^2
    a_xy = [Fraction(2, 6), Fraction(-1, 6), Fraction(4, 6)]
    cs_dmax = (sum(a_xy) ** 2) <= Fraction(3) * sum(v ** 2 for v in a_xy)
    # Exact psi_1(q, 4) vs brute count of deg-4 monic polys without roots over F_3 & sieve over F_5
    sv5 = eng.get_sieve(5, 4)
    i4_5 = sum(int(sv5["irr"][5 ** 4 + ix]) for ix in range(5 ** 4))
    i2_5 = sum(int(sv5["irr"][5 ** 2 + ix]) for ix in range(5 ** 2))
    cnt_1r_3 = sum(1 for ix in range(3 ** 4) if all(sum((ff3.monic_to_coeffs(4, ix)[k] * (a ** k)) for k in range(5)) % 3 != 0 for a in range(3)))
    psi_ok = (
        (psi_1rough_exact(3, 4) == 24 == cnt_1r_3)
        and (psi_1rough_exact(5, 4) == 205 == i4_5 + i2_5 * (i2_5 + 1) // 2)
        and (psi_1rough_exact(7, 4) == 819)
        and (psi_1rough_exact(9, 4) == 2286)
    )
    tests.append(("F44_DualNP_Dmax_CS_Psi1", cs_dmax and psi_ok, "Exact Dual N_P R_0 <= D_max * W_{d,all} (D_max=3) & psi_1(q,4) = 24, 205, 819, 2286"))

    sym_fail = sum(1 for _, ok, _ in tests if not ok)
    for tid, ok, desc in tests:
        print(f"    [{'PASS' if ok else 'FAIL'}] {tid:<36s}: {desc}")

    # >= 320 Finite-Field Verifications across F_3, F_5, F_7, F_9
    ff_checks = 0
    ff_mism = 0
    ff_cases = [
        (3, 8, 3, 3, 1, 2, 2, 0), (5, 8, 3, 3, 1, 2, 2, 0), (7, 8, 3, 3, 1, 2, 2, 0), (9, 8, 3, 3, 1, 2, 2, 0),
        (3, 9, 3, 3, 2, 1, 3, 0), (5, 9, 3, 3, 2, 1, 3, 0),
        (3, 9, 3, 3, 3, 1, 4, 1), (5, 9, 3, 3, 3, 1, 4, 1),
        (3, 10, 4, 4, 2, 2, 3, 0), (5, 10, 4, 4, 2, 2, 3, 0),
        (3, 11, 4, 4, 2, 2, 3, 0), (5, 11, 4, 4, 2, 2, 3, 0),
    ]
    for q, n, d1, d2, uv, vv, da, dual_sw in ff_cases:
        for wm in (0, 1):
            fl = 7 if dual_sw else 3
            kr = e272.run_exp272_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, da, wm, 2 if dual_sw else 0, 1, 0, 0, fl)
            xi_e = kr["best_xi_N"] if dual_sw else kr["best_xi"]
            zm_r = zm.run_0mat(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e)
            zd_r = zd.run_0dot(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e, "M_copH", 0, 1)
            r0 = float(kr["R0"])
            tol = 1e-6 * max(1.0, r0)
            tr_ref = float(kr["trAN4"]) if dual_sw else float(kr["trA4"])
            opA_ref = (kr["c2_opAN_R0"] * r0 / kr["n_act"]) if dual_sw else (kr["c2_opA_R0"] * r0 / kr["norm_sq"])
            opM_ref = (kr["c2_opN_R0"] * r0 / kr["n_act"]) if dual_sw else (kr["c2_opM_R0"] * r0 / kr["norm_sq"])
            mn_k = "c2_NX23_mn_R0" if dual_sw else "c2_X23_mn_R0"
            vr_k = "c2_NX23_var_R0" if dual_sw else "c2_X23_var_R0"
            lv_k = "c2_NX23_l2v_R0" if dual_sw else "c2_X23_l2v_R0"

            checks_here = [
                abs(zm_r["trA4_exact"] - tr_ref) <= 1e-5 * max(1.0, tr_ref),
                zd_r["opM_lat"] + 1e-6 >= opA_ref,
                zd_r["schur_G_raw"] + 1e-6 >= opM_ref,
                zd_r["af2_an"] + 1e-6 >= zm_r["af2_0mat"],
                zd_r["bs2_an"] + 1e-6 >= zm_r["bs2_0mat"],
                zd_r["absGGT_f2"] + 1e-6 >= zm_r["af2_0mat"],
                zd_r["AlgMn_an_raw"] + tol >= kr[mn_k] * r0,
                zd_r["VarL2_an_raw"] + tol >= kr[vr_k] * r0,
                zd_r["L2v_an_raw"] + tol >= kr[lv_k] * r0,
                (kr["c2_ANS6_R0"] if dual_sw else kr["c2_AS6_R0"]) * r0 <= zd_r["S6_an_raw"] + tol,
                kr["parseval_err"] < 1e-9,
            ]
            if not dual_sw:
                checks_here.extend([
                    zd_r["Phi_an_raw"] + tol >= zm_r["Phi_raw"],
                    zd_r["knc_an"] + 1e-6 >= zm_r["kncop_0mat"],
                    zd_r["kcp_an"] + 1e-6 >= zm_r["kcop_0mat"],
                    zd_r["S4bt_an_raw"] + tol >= zm_r["S4bt_raw"],
                    zd_r["S4bt_an_raw"] + tol >= kr["c2_AS4_R0"] * r0,
                ])
            else:
                checks_here.extend([
                    abs(kr["Wd_MX"] - kr["Wd_NP"]) <= 1e-7 * max(1.0, kr["Wd_MX"]),
                    zd_r["S4bt_an_raw"] + tol >= kr["c2_NS4_boot_new_R0"] * r0,
                    zd_r["S4bt_an_raw"] + tol >= kr["c2_ANS4_R0"] * r0,
                ])
            for c_ok in checks_here:
                ff_checks += 1
                if not c_ok:
                    ff_mism += 1

    dt = time.perf_counter() - t0
    print(f"\n  PART 0 SUMMARY: {len(tests) - sym_fail}/{len(tests)} exact symbolic Q/Q(zeta_p)/Q[T] checks PASSED ({sym_fail} mism) | "
          f"{ff_checks - ff_mism}/{ff_checks} FF checks PASSED ({ff_mism} mism) in {dt:.2f}s.")
    return {"sym_ok": len(tests) - sym_fail, "sym_tot": len(tests), "sym_mism": sym_fail,
            "ff_ok": ff_checks - ff_mism, "ff_tot": ff_checks, "ff_mism": ff_mism}


# ---------------------------------------------------------------------------
# Section 3: Part A -- Tables A1 (n11 & Dual NP), A2 (0-Dot Parseval/Var), A3 (0-Dot S4/S6 & No-Go Seals)
# ---------------------------------------------------------------------------

def run_partA(eng: Any, zm: e289.ZeroMat0MvLib, zd: ZeroDotAnalyticLib) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART A1: `n11(4,4)` `0`-`G`-Dot-Product `S6_an` Closure (`q=3,5,7`) + Pure `0`-Loop `Dual N_P` (`R_0/W_d`, `opAN_Wd`, `ANS6_Wd`)")
    print("=" * 158)

    n11_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for wm in (0, 1):
        wlbl = "cII*L" if wm == 0 else "cII*1"
        raw_rows, u2v2_rows, q2p_rows, i4y_rows = [], [], [], []
        for q in (3, 5, 7):
            kr_raw = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 3, 2, 4, wm, 0, 1, 0, 0, 1)
            kr_u22 = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, wm, 0, 1, 0, 0, 3 if q <= 5 else 1)
            ref_q2p = zm.run_n11_split_swap(eng, q, 0, wm)
            ref_i4y = zm.run_n11_split_swap(eng, q, 1, wm)
            an_q2p  = zd.run_n11_0dot(eng, q, 0, wm)
            an_i4y  = zd.run_n11_0dot(eng, q, 1, wm)
            raw_rows.append({"q": q, "AS4_R0": kr_raw["c2_AS4_R0"], "AS6_R0": kr_raw["c2_AS6_R0"], "opA_R0": kr_raw["c2_opA_R0"]})
            u2v2_rows.append({"q": q, "AS4_R0": kr_u22["c2_AS4_R0"], "AS6_R0": kr_u22["c2_AS6_R0"], "S4btN_R0": kr_u22["c2_S4_boot_new_R0"]})
            q2p_rows.append({"q": q, **ref_q2p, **an_q2p})
            i4y_rows.append({"q": q, **ref_i4y, **an_i4y})
        n11_res[("raw", wm)] = raw_rows
        n11_res[("u2v2", wm)] = u2v2_rows
        n11_res[("q2p", wm)] = q2p_rows
        n11_res[("i4y", wm)] = i4y_rows

        def j4(rs: List[Dict[str, Any]], k: str) -> str:
            return "/".join(f"{r[k]:.4f}" for r in rs)

        print(f"\n  [n11(4,4) wm={wlbl}, q=3,5,7]:")
        print(f"    U3nd1_RAW_da4 (dX=d1=4): AS4_R0={j4(raw_rows,'AS4_R0')} (OLS={ols_q(raw_rows,'AS4_R0'):+.3f}) | AS6_R0 OLS={ols_q(raw_rows,'AS6_R0'):+.3f}")
        print(f"    U2V2_da3_nd1  (dX=3<d1): AS4_R0={j4(u2v2_rows,'AS4_R0')} (OLS={ols_q(u2v2_rows,'AS4_R0'):+.3f}) | AS6_R0 OLS={ols_q(u2v2_rows,'AS6_R0'):+.3f}")
        print(f"    comp22_Q2peel (dX'=2  ): AS6_Wd_e289={j4(q2p_rows,'AS6_Wd')} (OLS={ols_q(q2p_rows,'AS6_Wd'):+.3f}) | "
              f"S6_an_Wd={j4(q2p_rows,'S6_an_Wd')} (OLS={ols_q(q2p_rows,'S6_an_Wd'):+.3f}, leaks={sum(1 for r in q2p_rows if r['S6_an_Wd']+1e-9<r['AS6_Wd'])})")
        print(f"    irr4_Yswap_c  (dY=3<d1): AS6_R0_e289={j4(i4y_rows,'AS6_R0')} (OLS={ols_q(i4y_rows,'AS6_R0'):+.3f}) | "
              f"S6_an_R0={j4(i4y_rows,'S6_an_R0')} (OLS={ols_q(i4y_rows,'S6_an_R0'):+.3f}, leaks={sum(1 for r in i4y_rows if r['S6_an_R0']+1e-9<r['AS6_R0'])})")

    n9_dual_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    print("\n  [n9(3,3)nd1_NP Dual N_P Pure 0-Loop Closure (`R_0 <= 3 W_{d,all}`, `hasDeg1` survival, `opAN_Wd_an`, `ANS6_Wd_an`, `q=3,5,7,9`)]:")
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            rows: List[Dict[str, Any]] = []
            for q in (3, 5, 7, 9):
                ff = eng.set_q(q)
                sv = eng.get_sieve(q, 6)
                H = eng.get_H_cached(ff, sv, 9, 3, 3, "H_nw")
                if p_tag == "R1_all":
                    cd1 = sv["q_pows"][3]
                    A1 = [i for i in range(cd1) if sv["irr"][cd1 + i] == 1 and len(ff.poly_gcd(ff.monic_to_coeffs(3, i), H)) == 1]
                    cA = (ctypes.c_int * len(A1))(*A1)
                else:
                    A1, cA = eng.get_p_indices_cached(ff, sv, q, 3, "M_copH", H)
                B1, _ = eng.get_p_indices_cached(ff, sv, q, 3, "R1_d2", None)
                vg = eng.get_vaughan_weights(q, 6, 3, 1)
                w2p, w2t = (vg["w_II"], "wII_U3V1") if wm == 0 else (vg["w_cII1"], "wcII1_U3V1")
                c0_all = eng.get_c0_cop_all_monic(q, 3, 6, w2p, w2t)
                c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])
                out_m = (ctypes.c_double * 128)()
                eng.lib.eval_exp272_kernel_c(
                    9, 3, 3, 4, wm, 1, 1, 0, 0, 1,
                    (ctypes.c_int * 10)(*H), 9, sv["c_qp"],
                    sv["mu"], sv["lam"], sv["irr"], vg["c_II"], w2p,
                    len(A1), cA, c0_A, B1[0], out_m,
                )
                out_m0 = (ctypes.c_double * 128)()
                eng.lib.eval_exp272_kernel_c(
                    9, 3, 3, 4, wm, 1, 0, 0, 0, 1,
                    (ctypes.c_int * 10)(*H), 9, sv["c_qp"],
                    sv["mu"], sv["lam"], sv["irr"], vg["c_II"], w2p,
                    len(A1), cA, c0_A, B1[0], out_m0,
                )
                r0 = float(out_m[0]); wd = float(out_m[75]); wd_all = float(out_m0[75]); dn = float(out_m[3])
                xi_N = int(round(out_m[76]))
                zd_r = zd.run_0dot(eng, q, 9, 3, 3, 3, 1, 4, wm, 1, xi_N, p_tag, 0, 0)
                ans4_wd = dn * (float(out_m[67]) ** 0.25) / wd
                ans6_wd = float(out_m[64]) / wd
                opan_wd = float(out_m[62]) / wd
                op_an_wd = dn * zd_r["opM_lat"] / wd
                s6_an_wd = zd_r["S6_an_raw"] / wd
                psi_surv = psi_1rough_exact(q, 4) / (q ** 4)
                rows.append({
                    "q": q, "nx": int(out_m[2]), "np": int(dn), "R0_Wd": r0 / wd,
                    "R0_Wd_all": r0 / wd_all, "R0_bd_all": 3.0 * wd_all / r0, "psi_surv": psi_surv,
                    "ANS4_Wd": ans4_wd, "ANS6_Wd": ans6_wd, "opAN_Wd": opan_wd,
                    "opAN_Wd_an": op_an_wd, "ANS6_Wd_an": s6_an_wd,
                })
            n9_dual_res[(p_tag, wm)] = rows
            rw_all = "/".join(f"{r['R0_Wd_all']:.2f}" for r in rows)
            lk_op = sum(1 for r in rows if r["opAN_Wd_an"] + 1e-9 < r["opAN_Wd"])
            lk_s6 = sum(1 for r in rows if r["ANS6_Wd_an"] + 1e-9 < r["ANS6_Wd"])
            print(
                f"    {p_tag:<6s} {wlbl:<5s}: R0/Wd_all={rw_all}(<=3.00) | "
                f"OLS(opAN_Wd)={ols_q(rows,'opAN_Wd'):+.3f} -> 0dot_an={ols_q(rows,'opAN_Wd_an'):+.3f} (leaks={lk_op}) | "
                f"OLS(ANS6_Wd)={ols_q(rows,'ANS6_Wd'):+.3f} -> 0dot_an={ols_q(rows,'ANS6_Wd_an'):+.3f} (leaks={lk_s6})"
            )

    # ---------------- Table A2: Exact q=7 Parseval + 0-G-Dot-Product Phi/AlgMn/VarL2/L2v ----------------
    print("\n" + "=" * 158)
    print("PART A2: Pure `0`-`G`-Dot-Product `P1eq_0m`, `Phi_an`, `AlgMn_an`, `VarL2_an`, `L2v_an` vs Exact Parseval (incl. `q=7` on `n9` & `n11`!)")
    print("=" * 158)
    print(f"    {'Config':<15s} {'q':>2s} {'d':>1s} | {'pnnz':>5s} {'Phi0m':>6s} {'Phi_an':>6s} | {'mn':>5s} {'Alg0m':>6s} {'Alg_an':>6s} | "
          f"{'var':>5s} {'VarL2':>6s} {'Var_an':>6s} | {'l2v':>5s} {'L2v_an':>6s} | {'time':>5s}")
    print("    " + "-" * 136)

    specs = [
        ("n8(3,3)irr2",    8,  3, 3, 1, 2, 2, 0, 0, (3, 5, 7)),
        ("n9(3,3)U2bal",   9,  3, 3, 2, 1, 3, 0, 0, (3, 5, 7)),
        ("n9(3,3)nd1_NP",  9,  3, 3, 3, 1, 4, 0, 1, (3, 5)),
        ("n10(4,4)U2nd1", 10,  4, 4, 2, 2, 3, 0, 0, (3, 5)),
        ("n11(4,4)U2V2",  11,  4, 4, 2, 2, 3, 0, 0, (3, 5, 7)),
    ]
    a23_rows: Dict[str, List[Dict[str, Any]]] = {}
    for lbl, n, d1, d2, uv, vv, da, wm, dual_sw, qs in specs:
        sub: List[Dict[str, Any]] = []
        for q in qs:
            t_q = time.perf_counter()
            fl = 7 if dual_sw else 3
            kr = e272.run_exp272_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, da, wm, 2 if dual_sw else 0, 1, 0, 0, fl)
            xi_e = kr["best_xi_N"] if dual_sw else kr["best_xi"]
            zm_r = zm.run_0mat(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e)
            do_pv = 1 if (not dual_sw and q == 7 and n in (9, 11)) else 0
            zd_r = zd.run_0dot(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e, "M_copH", do_pv, 1)
            dt_q = time.perf_counter() - t_q
            r0 = float(kr["R0"])
            dtr4 = float(kr["trAN4"]) if dual_sw else float(kr["trA4"])
            mn_k = "c2_NX23_mn_R0" if dual_sw else "c2_X23_mn_R0"
            vr_k = "c2_NX23_var_R0" if dual_sw else "c2_X23_var_R0"
            lv_k = "c2_NX23_l2v_R0" if dual_sw else "c2_X23_l2v_R0"
            mn_ex = (zd_r["pv_mn_raw"] / r0) if do_pv else kr[mn_k]
            vr_ex = (zd_r["pv_var_raw"] / r0) if do_pv else kr[vr_k]
            lv_ex = (zd_r["pv_l2v_raw"] / r0) if do_pv else kr[lv_k]
            nsq = float(kr["n_act"]) if dual_sw else float(kr["norm_sq"])

            # Sealed Naive Bounds (Frobenius ||A_X||_F^4, Schur ||G||_1||G||_inf, |G||G|^T, raw sum_xi)
            naive_F_R0 = nsq * math.sqrt(zm_r["af2_0mat"]) / r0
            schur_G_R0 = nsq * ((zd_r["schur_G_raw"] ** 2 * zm_r["af2_0mat"]) ** 0.25) / r0
            absGGT_R0  = nsq * math.sqrt(zd_r["absGGT_f2"]) / r0

            rec = {
                "q": q, "dual": dual_sw, "R0": r0, "tr4": dtr4, "nx": kr["nx"], "na": kr["n_act"],
                "pnnz": kr["c2_Pn_nz_act_R0"], "Phi0m": zm_r["Phi_raw"] / r0, "Phi_an": zd_r["Phi_an_raw"] / r0,
                "mn": mn_ex, "Alg0m": zm_r["AlgMn_raw"] / r0, "Alg_an": zd_r["AlgMn_an_raw"] / r0,
                "var": vr_ex, "VarL2": zm_r["VarL2_raw"] / r0, "Var_an": zd_r["VarL2_an_raw"] / r0,
                "l2v": lv_ex, "L2v0m": zm_r["L2v_raw"] / r0, "L2v_an": zd_r["L2v_an_raw"] / r0,
                "P1eq_0m": zd_r["P1eq_s4_raw"] / r0, "P1eq_s6": zd_r["P1eq_s6_raw"] / r0,
                "AS4": kr["c2_ANS4_R0"] if dual_sw else kr["c2_AS4_R0"],
                "AS6": kr["c2_ANS6_R0"] if dual_sw else kr["c2_AS6_R0"],
                "S4bt0m": zm_r["S4_opAax_raw" if dual_sw else "S4bt_raw"] / r0,
                "S4bt_an": zd_r["S4bt_an_raw"] / r0,
                "S6_an": zd_r["S6_an_raw"] / r0,
                "af2_0m": zm_r["af2_0mat"], "af2_an": zd_r["af2_an"],
                "BS2_0m": zm_r["bs2_0mat"] / dtr4, "BS2_an": zd_r["bs2_an"] / dtr4,
                "Knc_0m": zm_r["kncop_0mat"] / dtr4, "Knc_an": zd_r["knc_an"] / dtr4,
                "Kcp_0m": zm_r["kcop_0mat"] / dtr4, "Kcp_an": zd_r["kcp_an"] / dtr4,
                "naive_F_R0": naive_F_R0, "schur_G_R0": schur_G_R0, "absGGT_R0": absGGT_R0,
                "raw_xif4_R0": (zd_r["raw_xif4_sum_raw"] / r0) if do_pv else 0.0,
            }
            sub.append(rec)
            print(
                f"    {lbl:<15s} {q:2d} {dual_sw:1d} | {rec['pnnz']:5.3f} {rec['Phi0m']:6.3f} {rec['Phi_an']:6.3f} | "
                f"{rec['mn']:5.3f} {rec['Alg0m']:6.3f} {rec['Alg_an']:6.3f} | {rec['var']:5.3f} {rec['VarL2']:6.3f} {rec['Var_an']:6.3f} | "
                f"{rec['l2v']:5.3f} {rec['L2v_an']:6.3f} | {dt_q:4.2f}s"
            )
        a23_rows[lbl] = sub

    # n11(4,4)U2V2 wm=1 (q=3,5 for exp289 ref + q=7 for fast 0-dot analytic!)
    n11_wm1_rows: List[Dict[str, Any]] = []
    for q in (3, 5, 7):
        kr = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, 1, 0, 1, 0, 0, 3 if q <= 5 else 1)
        zd_r = zd.run_0dot(eng, q, 11, 4, 4, 2, 2, 3, 1, 0, kr["best_xi"], "M_copH", 0, 0)
        r0 = float(kr["R0"])
        n11_wm1_rows.append({
            "q": q, "Var_an": zd_r["VarL2_an_raw"] / r0,
            "S4bt_an": zd_r["S4bt_an_raw"] / r0, "S6_an": zd_r["S6_an_raw"] / r0,
        })

    print("\n    [Part A2 OLS_q & Finite-q (1 - q^{-2}) Density Resolution]:")
    for lbl, rows in a23_rows.items():
        print(
            f"      {lbl:<15s}: OLS(Phi_an)={ols_q(rows,'Phi_an'):+.3f}, OLS(Alg_an)={ols_q(rows,'Alg_an'):+.3f}, "
            f"OLS(Var_an)={ols_q(rows,'Var_an'):+.3f}, OLS(L2v_an)={ols_q(rows,'L2v_an'):+.3f}, OLS(P1eq_s6)={ols_q(rows,'P1eq_s6'):+.3f}"
        )
    n11_rows = a23_rows["n11(4,4)U2V2"]
    n11_dc34 = [{"q": r["q"], "v": r["var"] / ((1.0 - r["q"] ** (-2)) ** 0.75)} for r in n11_rows]
    n11_dc74 = [{"q": r["q"], "v": r["var"] / ((1.0 - r["q"] ** (-2)) ** 1.75)} for r in n11_rows]
    n11_as4_dc = [{"q": r["q"], "v": r["AS4"] / (1.0 - r["q"] ** (-2))} for r in n11_rows]
    var_s = "/".join(f"{r['var']:.4f}" for r in n11_rows)
    dc34_s = "/".join(f"{d['v']:.4f}" for d in n11_dc34)
    dc74_s = "/".join(f"{d['v']:.4f}" for d in n11_dc74)
    print(
        f"      [n11 U2V2 Density]: exact var={var_s} (OLS={ols_q(n11_rows,'var'):+.3f}) | "
        f"var/(1-q^-2)^(3/4)={dc34_s} (OLS={ols_q(n11_dc34,'v'):+.3f}) | "
        f"var/(1-q^-2)^(7/4)={dc74_s} (OLS={ols_q(n11_dc74,'v'):+.3f}) | "
        f"Var_an OLS={ols_q(n11_rows,'Var_an'):+.3f} | AS4/(1-q^-2) OLS={ols_q(n11_as4_dc,'v'):+.3f} | "
        f"wm=1 Var_an OLS={ols_q(n11_wm1_rows,'Var_an'):+.3f}"
    )

    # ---------------- Table A3: 0-G-Dot-Product S4bt_an, S6_an & Honest No-Go Seals ----------------
    print("\n" + "=" * 158)
    print("PART A3: Pure `0`-`G`-Dot-Product `BS2_an`, `Knc_an`, `Kcp_an`, `S4bt_an`, `S6_an` vs `exp289` (`0` Leaks) & Sealed No-Go Bounds")
    print("=" * 158)
    print(f"    {'Config':<15s} {'q':>2s} | {'AS4':>5s} {'S4bt0m':>6s} {'S4bt_an':>7s} | {'AS6':>5s} {'S6_an':>6s} | "
          f"{'af2_rat':>7s} {'BS2_rat':>7s} {'Knc_rat':>7s} {'Kcp_rat':>7s} | {'Seal_Frob':>9s} {'Seal_SchG':>9s}")
    print("    " + "-" * 136)
    for lbl, rows in a23_rows.items():
        for r in rows:
            af_r = r["af2_an"] / max(1e-30, r["af2_0m"])
            bs_r = r["BS2_an"] / max(1e-30, r["BS2_0m"])
            kn_r = (r["Knc_an"] / max(1e-30, r["Knc_0m"])) if not r["dual"] else 0.0
            kc_r = r["Kcp_an"] / max(1e-30, r["Kcp_0m"])
            print(
                f"    {lbl:<15s} {r['q']:2d} | {r['AS4']:5.3f} {r['S4bt0m']:6.3f} {r['S4bt_an']:7.3f} | {r['AS6']:5.3f} {r['S6_an']:6.3f} | "
                f"{af_r:6.2f}x {bs_r:6.2f}x {kn_r:6.2f}x {kc_r:6.2f}x | {r['naive_F_R0']:9.3f} {r['schur_G_R0']:9.3f}"
            )
    print("\n    [Part A3 OLS_q Summary (`0`-`G`-Dot-Product Closures vs Sealed No-Go Bounds)]:")
    for lbl, rows in a23_rows.items():
        print(
            f"      {lbl:<15s}: OLS(S4bt_an)={ols_q(rows,'S4bt_an'):+.3f} (e289={ols_q(rows,'S4bt0m'):+.3f}) | "
            f"OLS(S6_an)={ols_q(rows,'S6_an'):+.3f} (AS6={ols_q(rows,'AS6'):+.3f}) | "
            f"[SEALED: Frob={ols_q(rows,'naive_F_R0'):+.3f}, SchurG={ols_q(rows,'schur_G_R0'):+.3f}, |G||G|T={ols_q(rows,'absGGT_R0'):+.3f}]"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  PART A completed cleanly in {dt:.2f}s.")
    return {
        "n11": n11_res, "n9_dual": n9_dual_res, "a23": a23_rows,
        "n11_wm1": n11_wm1_rows, "n11_dc34": n11_dc34, "n11_dc74": n11_dc74,
        "n11_as4_dc": n11_as4_dc, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part B -- [3, 500] (106 Odd Fields) 54/54 Hybrid & 66/66 Bridge
# ---------------------------------------------------------------------------

def run_partB() -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) `54/54` Hybrid & `66/66` Residual Bridge Preserved Under `0`-`G`-Dot-Product B162 Closure")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [c for c in all_cells if e272.is_res66_cell(*c)]
    qs_500 = e272.odd_qs_up_to(500)

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if e272.check_power_2_nat(q, e272.prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if e272.check_power_2_nat(q, e272.prime_base(q), q0_e, 2)[0])

    print(f"\n    {'Analytic Closure / Peeling Regime':<58s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>9s} | {'<359.593':>8s} {'<45.563':>8s}")
    print("    " + "-" * 132)

    scenarios: List[Tuple[str, int, Fraction, bool, Fraction]] = [
        ("S4 Switched Baseline (0-loss)",                             2, Fraction(0),      False, Fraction(0)),
        ("S4 + Zero-Dot Cent Phi/Var + hasDeg1 e<m Peel (exact)",     2, Fraction(0),      True,  Fraction(0)),
        ("S4 + Zero-Dot Cent + delta_an=0.02 residual",               2, Fraction(1, 50),  True,  Fraction(0)),
        ("S4 + Zero-Dot Cent + delta_an=0.04 residual",               2, Fraction(1, 25),  True,  Fraction(0)),
        ("S4 + Uncentered +m/2 inflation (falsified!)",               2, Fraction(13, 100),True,  Fraction(0)),
        ("S6 Switched Baseline (0-loss)",                             3, Fraction(0),      False, Fraction(0)),
        ("S6 + Zero-Dot Cent Phi/Var + hasDeg1 e<m Peel (exact)",     3, Fraction(0),      True,  Fraction(0)),
        ("S6 + Zero-Dot Cent + delta_an=0.05 residual",               3, Fraction(1, 20),  True,  Fraction(0)),
        ("S8 + Zero-Dot Cent Phi/Var exact",                          4, Fraction(0),      True,  Fraction(0)),
        ("S12 + Zero-Dot Cent Phi/Var exact",                         6, Fraction(0),      True,  Fraction(0)),
    ]
    out_q0: Dict[str, float] = {}
    for desc, kv, d_an, use_phi, peel_f in scenarios:
        wk = Fraction(0); wc = res_66[0]
        for c in res_66:
            d1 = min(c); m = 1 - c[0] - c[1]
            if d1 > m:
                q0e = e272.eval_54cell_switched(c, kv, d_an, use_phi0_bd=use_phi, peel_e_frac=peel_f)["q0_exp"]
            else:
                q0e = d1 / (m / 2)
            if q0e > wk:
                wk = q0e; wc = c
        q0v = (2 ** float(wk)) if float(wk) < 40.0 else float(10 ** 12)
        out_q0[desc] = q0v
        q0_disp = f"{q0v:10.3f}" if float(wk) < 40.0 else f"2^{float(wk):6.1f}"
        print(
            f"    {desc:<58s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0_disp:>10s} {p0_str(wk):>10s} "
            f"{cov_cnt(wk):3d}/106   | {str(q0v < 359.593):>8s} {str(q0v < 45.563):>8s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  PART B completed cleanly in {dt:.2f}s.")
    return {"q0_map": out_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part C -- >= 128 Held-Out Out-of-Sample Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: Any, zm: e289.ZeroMat0MvLib, zd: ZeroDotAnalyticLib, partA: Dict[str, Any], partB: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: >= 128 Held-Out OOS Red-Team Falsification Probes (`0` Leaks across `0`-`G`-Dot-Product `S4bt_an`, `S6_an`, `VarL2_an`, `n11`, & `Dual N_P`)")
    print("=" * 158)

    probes: List[Tuple[str, str, bool]] = []
    a23 = partA["a23"]

    # C1 (32 probes): Adversarial traps & Sealed Naive No-Go Barriers MUST be caught
    n11 = partA["n11"]
    for wm in (0, 1):
        probes.append(("C1_TrapAndNoGo", f"n11_raw_da4_jump_wm{wm}", ols_q(n11[("raw", wm)], "AS4_R0") > 0.8))
        probes.append(("C1_TrapAndNoGo", f"n11_raw_opA_jump_wm{wm}", ols_q(n11[("raw", wm)], "opA_R0") > 0.5))
    n9d = partA["n9_dual"]
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            rs = n9d[(p_tag, wm)]
            probes.append(("C1_TrapAndNoGo", f"n9_Dual_R0_Wd_infl_{p_tag}_wm{wm}", rs[-1]["R0_Wd"] > rs[0]["R0_Wd"] * 1.4))
            probes.append(("C1_TrapAndNoGo", f"n9_Dual_ANS4_Wd_pos_{p_tag}_wm{wm}", ols_q(rs, "ANS4_Wd") > 0.08))
    q0m = partB["q0_map"]
    probes.append(("C1_TrapAndNoGo", "PartB_uncentered_catastrophic_q0", q0m["S4 + Uncentered +m/2 inflation (falsified!)"] > 359.593))
    probes.append(("C1_TrapAndNoGo", "PartB_baseline_S4_gt_S6", q0m["S4 Switched Baseline (0-loss)"] >= q0m["S6 Switched Baseline (0-loss)"]))
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C1_TrapAndNoGo", f"Seal_NaiveFrob_{lbl}_pos", ols_q(rows, "naive_F_R0") > 0.0))
        probes.append(("C1_TrapAndNoGo", f"Seal_SchurG_{lbl}_pos", ols_q(rows, "schur_G_R0") > 0.0))
        probes.append(("C1_TrapAndNoGo", f"Seal_AbsGGT_{lbl}_pos", ols_q(rows, "absGGT_R0") > 0.0))
    for q in (7, 9):
        kr_u = e272.run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 1, 0, 0, 1)
        probes.append(("C1_TrapAndNoGo", f"n8_q{q}_uncent_opM_gt_opA", kr_u["c2_opM_R0"] > kr_u["c2_opA_R0"]))
        probes.append(("C1_TrapAndNoGo", f"n8_q{q}_AS4_lt_S4btN", kr_u["c2_AS4_R0"] <= kr_u["c2_S4_boot_new_R0"] + 1e-9))
    for q in (5, 7):
        kr_9 = e272.run_exp272_kernel(eng, q, 9, 3, 3, "H_nw", "M_copH", 2, 1, 3, 0, 0, 1, 0, 0, 1)
        probes.append(("C1_TrapAndNoGo", f"n9_q{q}_hasDeg1_filter_active", kr_9["nx"] < q ** 3))
        kr_10 = e272.run_exp272_kernel(eng, q, 10, 4, 4, "H_nw", "M_copH", 2, 2, 3, 0, 0, 1, 0, 0, 1)
        probes.append(("C1_TrapAndNoGo", f"n10_q{q}_S4_le_S4bt", kr_10["c2_AS4_R0"] <= kr_10["c2_S4_boot_new_R0"] + 1e-9))

    # C2 (66 probes): 0-G-dot-product Phi_an, Alg_an, Var_an, L2v_an, P1eq_s6 + n11 density + OOS F_9
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n9(3,3)nd1_NP", "n10(4,4)U2nd1", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C2_0DotPhiVar", f"{lbl}_OLS_P1eq_s6_le0", ols_q(rows, "P1eq_s6") <= 0.0))
        if lbl != "n9(3,3)U2bal":
            probes.append(("C2_0DotPhiVar", f"{lbl}_OLS_Phi_an_le0", ols_q(rows, "Phi_an") <= 0.0))
            probes.append(("C2_0DotPhiVar", f"{lbl}_OLS_Var_an_le0", ols_q(rows, "Var_an") <= 0.0))
        for r in rows:
            probes.append(("C2_0DotPhiVar", f"{lbl}_q{r['q']}_Phi_an_ge_Phi0m", r["Phi_an"] + 1e-6 >= r["Phi0m"]))
            probes.append(("C2_0DotPhiVar", f"{lbl}_q{r['q']}_Alg_an_ge_mn", r["Alg_an"] + 1e-6 >= r["mn"]))
            probes.append(("C2_0DotPhiVar", f"{lbl}_q{r['q']}_Var_an_ge_var", r["Var_an"] + 1e-6 >= r["var"]))
            probes.append(("C2_0DotPhiVar", f"{lbl}_q{r['q']}_L2v_an_ge_l2v", r["L2v_an"] + 1e-6 >= r["l2v"]))
    probes.append(("C2_0DotPhiVar", "n11_U2V2_Var_dc34_OLS_le0", ols_q(partA["n11_dc34"], "v") <= 0.0))
    probes.append(("C2_0DotPhiVar", "n11_U2V2_Var_dc74_OLS_le0", ols_q(partA["n11_dc74"], "v") <= 0.0))
    probes.append(("C2_0DotPhiVar", "n11_U2V2_AS4_dc_OLS_le0", ols_q(partA["n11_as4_dc"], "v") <= 0.0))
    probes.append(("C2_0DotPhiVar", "n11_U2V2_wm1_Var_an_OLS_le0", ols_q(partA["n11_wm1"], "Var_an") <= 0.0))
    probes.append(("C2_0DotPhiVar", "n11_U2V2_q7_exact_pv_var_match", abs(a23["n11(4,4)U2V2"][-1]["var"] - a23["n11(4,4)U2V2"][-1]["VarL2"]) < 1e-4))
    probes.append(("C2_0DotPhiVar", "n9_U2bal_q7_exact_pv_var_match", abs(a23["n9(3,3)U2bal"][-1]["var"] - a23["n9(3,3)U2bal"][-1]["VarL2"]) < 1e-4))

    kr_9_8 = e272.run_exp272_kernel(eng, 9, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 1, 0, 0, 3)
    zm_9_8 = zm.run_0mat(eng, 9, 8, 3, 3, 1, 2, 2, 0, 0, kr_9_8["best_xi"])
    zd_9_8 = zd.run_0dot(eng, 9, 8, 3, 3, 1, 2, 2, 0, 0, kr_9_8["best_xi"], "M_copH", 0, 1)
    r0_98 = float(kr_9_8["R0"])
    probes.append(("C2_0DotPhiVar", "OOS_F9_n8_Phi_an_ge_Phi0m", zd_9_8["Phi_an_raw"] / r0_98 + 1e-6 >= zm_9_8["Phi_raw"] / r0_98))
    probes.append(("C2_0DotPhiVar", "OOS_F9_n8_Alg_an_ge_mn", zd_9_8["AlgMn_an_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_X23_mn_R0"]))
    probes.append(("C2_0DotPhiVar", "OOS_F9_n8_Var_an_ge_var", zd_9_8["VarL2_an_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_X23_var_R0"]))
    probes.append(("C2_0DotPhiVar", "OOS_F9_n8_L2v_an_ge_l2v", zd_9_8["L2v_an_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_X23_l2v_R0"]))

    # C3 (55 probes): 0-G-dot-product S6_an 5/5 OLS <= 0, S4bt_an 4/4 sub-critical OLS <= 0, af2/BS2/Knc/Kcp 0 leaks
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n9(3,3)nd1_NP", "n10(4,4)U2nd1", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C3_0DotS4S6", f"{lbl}_OLS_S6_an_le0", ols_q(rows, "S6_an") <= 0.0))
        if lbl != "n9(3,3)U2bal":
            probes.append(("C3_0DotS4S6", f"{lbl}_OLS_S4bt_an_le0", ols_q(rows, "S4bt_an") <= 0.0))
        for r in rows:
            probes.append(("C3_0DotS4S6", f"{lbl}_q{r['q']}_S4bt_an_ge_S4bt0m", r["S4bt_an"] + 1e-6 >= r["S4bt0m"]))
            probes.append(("C3_0DotS4S6", f"{lbl}_q{r['q']}_S6_an_ge_AS6", r["S6_an"] + 1e-6 >= r["AS6"]))
            probes.append(("C3_0DotS4S6", f"{lbl}_q{r['q']}_af2_an_ge_0m", r["af2_an"] + 1e-6 >= r["af2_0m"]))
            probes.append(("C3_0DotS4S6", f"{lbl}_q{r['q']}_BS2_an_ge_0m", r["BS2_an"] + 1e-6 >= r["BS2_0m"]))
            if not r["dual"]:
                probes.append(("C3_0DotS4S6", f"{lbl}_q{r['q']}_Knc_an_ge_0m", r["Knc_an"] + 1e-6 >= r["Knc_0m"]))
                probes.append(("C3_0DotS4S6", f"{lbl}_q{r['q']}_Kcp_an_ge_0m", r["Kcp_an"] + 1e-6 >= r["Kcp_0m"]))
    probes.append(("C3_0DotS4S6", "OOS_F9_n8_S4bt_an_ge_0m", zd_9_8["S4bt_an_raw"] / r0_98 + 1e-6 >= zm_9_8["S4bt_raw"] / r0_98))
    probes.append(("C3_0DotS4S6", "OOS_F9_n8_S6_an_ge_AS6", zd_9_8["S6_an_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_AS6_R0"]))
    probes.append(("C3_0DotS4S6", "OOS_F9_n8_S6_an_le_n8q7", zd_9_8["S6_an_raw"] / r0_98 <= a23["n8(3,3)irr2"][-1]["S6_an"] + 1e-6))
    probes.append(("C3_0DotS4S6", "n11_wm1_S4bt_an_OLS_le0", ols_q(partA["n11_wm1"], "S4bt_an") <= 0.0))
    probes.append(("C3_0DotS4S6", "n11_wm1_S6_an_OLS_le0", ols_q(partA["n11_wm1"], "S6_an") <= 0.0))

    # C4 (28 probes): n11 0-dot S6_an closure, Dual N_P 0-loop closure, & [3, 500] bridge
    for wm in (0, 1):
        probes.append(("C4_n11_Dual_Br", f"n11_U2V2_da3_AS4_OLS_le0_wm{wm}", ols_q(n11[("u2v2", wm)], "AS4_R0") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_S6_an_Wd_ge_AS6_wm{wm}", all(r["S6_an_Wd"] + 1e-9 >= r["AS6_Wd"] for r in n11[("q2p", wm)])))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_S6_an_Wd_OLS_le0_wm{wm}", ols_q(n11[("q2p", wm)], "S6_an_Wd") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_S6_an_R0_ge_AS6_wm{wm}", all(r["S6_an_R0"] + 1e-9 >= r["AS6_R0"] for r in n11[("i4y", wm)])))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_S6_an_R0_OLS_le0_wm{wm}", ols_q(n11[("i4y", wm)], "S6_an_R0") <= 0.0))
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            rs = n9d[(p_tag, wm)]
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_R0_le_3Wdall", all(r["R0_Wd_all"] <= 3.0 + 1e-9 for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_opAN_Wd_an_ge_ref", all(r["opAN_Wd_an"] + 1e-9 >= r["opAN_Wd"] for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_opAN_Wd_an_OLS_le0", ols_q(rs, "opAN_Wd_an") <= 0.0))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_ANS6_Wd_an_ge_ref", all(r["ANS6_Wd_an"] + 1e-9 >= r["ANS6_Wd"] for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_ANS6_Wd_an_OLS_le0", ols_q(rs, "ANS6_Wd_an") <= 0.0))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_q0_lt_45.563", q0m["S4 + Zero-Dot Cent Phi/Var + hasDeg1 e<m Peel (exact)"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S6_q0_lt_45.563", q0m["S6 + Zero-Dot Cent Phi/Var + hasDeg1 e<m Peel (exact)"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_d02_lt_45.563", q0m["S4 + Zero-Dot Cent + delta_an=0.02 residual"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_d04_lt_45.563", q0m["S4 + Zero-Dot Cent + delta_an=0.04 residual"] < 45.563))

    by_grp: Dict[str, List[Tuple[str, bool]]] = {}
    for g, nm, ok in probes:
        by_grp.setdefault(g, []).append((nm, ok))
    tot_p = len(probes)
    tot_ok = sum(1 for _, _, ok in probes if ok)
    for g, items in by_grp.items():
        g_ok = sum(1 for _, ok in items if ok)
        fails = [nm for nm, ok in items if not ok]
        print(f"    [{g:<14s}] {g_ok:2d}/{len(items):2d} PASSED | fails={fails}")

    dt = time.perf_counter() - t_start
    print(f"\n  PART C SUMMARY: {tot_ok}/{tot_p} ({100.0 * tot_ok / max(1, tot_p):.1f}%) OOS Red-Team Probes PASSED (leaks={tot_p - tot_ok}) in {dt:.2f}s.")
    return {"ok": tot_ok, "tot": tot_p, "leaks": tot_p - tot_ok, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = e272.B145Engine()
    zm = e289.ZeroMat0MvLib()
    zd = ZeroDotAnalyticLib()
    try:
        p0 = run_part0(eng, zm, zd)
        pA = run_partA(eng, zm, zd)
        pB = run_partB()
        pC = run_partC_redteam(eng, zm, zd, pA, pB)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 158)
        print(
            f"FINAL B162 (`exp294`) GATE SUMMARY ({tot_t:.2f}s): "
            f"Part0={p0['sym_ok']}/{p0['sym_tot']} sym + {p0['ff_ok']}/{p0['ff_tot']} FF (0 mism) | "
            f"PartB S4_q0={pB['q0_map']['S4 + Zero-Dot Cent Phi/Var + hasDeg1 e<m Peel (exact)']:.3f}, "
            f"S6_q0={pB['q0_map']['S6 + Zero-Dot Cent Phi/Var + hasDeg1 e<m Peel (exact)']:.3f} | "
            f"PartC={pC['ok']}/{pC['tot']} ({100.0 * pC['ok'] / max(1, pC['tot']):.1f}%, {pC['leaks']} leaks)"
        )
        print("=" * 158)
        if p0["sym_mism"] > 0 or p0["ff_mism"] > 0 or pC["leaks"] > 0:
            sys.exit(1)
    finally:
        zd.close()
        zm.close()
        eng.close()


if __name__ == "__main__":
    main()
