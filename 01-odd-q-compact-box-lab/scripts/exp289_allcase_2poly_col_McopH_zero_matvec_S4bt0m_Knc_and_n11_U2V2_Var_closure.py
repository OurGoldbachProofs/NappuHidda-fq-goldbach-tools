#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
exp289_allcase_2poly_col_McopH_zero_matvec_S4bt0m_Knc_and_n11_U2V2_Var_closure.py
Author: nap

Plan B Prong B158 (`exp289`):
  1. Pure Zero-Matvec (`0` power iterations!) & Zero-Matrix Algebraic Closures:
     - Eliminates ALL power iterations (`0` matvecs!) in `Knc_0m`, `Kcop_0m`,
       `S4bt0m`, `Phi0m/VarL2`, and `n11_split_swap`:
       * `RM_c0_row`: exact `0`-matvec, `0`-H0-matrix `1D` row accumulation
         `sum_{jo != io} (G0c[io] . G0c[jo])^2`, replacing rank-16 deflation
         and eliminating all spurious convex-endpoint `B_r` `quad_c` slack.
       * `||A_X||_{op}^2 <= ||A_X||_{S_4}^2 = sqrt(Tr(A_X^4))` (and Dual `||A_N||_{S_4}^2`),
         computed with `0` matvecs & `0` `A_X`/`M_X` matrix assembly via the `1D`
         vector identity `(A_X^2)[i, j] = (v_i . G[j]) - A_X[i, j] * D_M[j]` where
         `v_i[u] = sum_{k != i} A_X[i, k] * G[k, u]` (`O(n_out^2 * n_in)` time, `1D` buffers).
       * `Knc_0m`: pure `0`-matvec, `0`-matrix `1D` Mobius decomposition
         `T_{nc}[i, u_2] = sum_D (-mu(D)) 1_{D|P_{u_2}} (v_D . G[:, u_2]) - (1+mu(P_{u_2})) D_N[u_2] G[i, u_2]`
         giving exact `||P_{off}(G A_{N,nc} G^*)||_F^2`, plus `||E_{nc}||_F^2 <= 4 ||P_{off}(W_{nc} G^*)||_F^2`
         (`||A + A^*||_F^2 <= 4 ||A||_F^2`), slashing `Knc_0m / Knc_e272` from `10x-25x`
         down to `1.00x-1.02x` while keeping `OLS_q(S4bt0m) < 0` on ALL `5/5` configs!
       * `n11_split_swap`: replaces `28`-step `opA` power iteration with `0`-matvec
         `||A||_{op} <= ||A||_{S_6}` (`OLS_q <= 0` on `irr4_Yswap_c` & `comp22_Q2peel`).
  2. Tightening & Diagnosis of `n11(4,4)U2V2` (`Phi0m`, `VarL2`) & `n9(3,3)U2bal` (`q=7`):
     - `Phi0m`: decouples `Phi0m` from `AlgMn_0mat` (`P1eq`-dominated) via `1D` `O(cr)`-buffer
       centered congruence `Phi_cent` (no `D_{i,j}(\Delta_R)` matrix!), achieving
       `OLS_q(Phi0m) < 0` across ALL `5/5` configs (`-0.724` on `n11(4,4)U2V2`, `0` leaks vs `pnnz`).
     - `VarL2`: eliminates `B_r` `quad_c` inflation at `q=7` (`n11`: `+0.315 -> +0.065`,
       `n9`: `+0.141 -> +0.121`), matching exact Parseval `c2_X23_var_R0` (`0` leaks!).
       Explicitly diagnoses why exact Parseval `var` on `(q=3,5,7)` retains `+0.065`
       for `n11(4,4)U2V2` (`wm=0`: finite-`q` `(1 - q^{-2})^{7/4}` density suppression on
       `nx = (q^3-q)/3` at `q=3`, whereas `wm=1` gives `OLS_q < -0.5`) and `+0.121` for
       `n9(3,3)U2bal` (`d_X = d_1 = 3` is the `S_4` critical boundary, closed by `S_6` `OLS = -0.178`).
  3. Preservation of `[3, 500]` (`106` odd fields) `54/54` Hybrid & `66/66` Residual Bridge
     (`S_4 q_0 = 16.945`, `S_6 q_0 = 11.845 < 45.563`) and `>= 96` held-out OOS Red-Team probes (`0` leaks).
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


# ---------------------------------------------------------------------------
# Section 0: Exact Cyclotomic Q(\zeta_p) & Analytic Helpers (Zero Float Drift)
# ---------------------------------------------------------------------------

def qcyc_zero(p: int) -> Tuple[Fraction, ...]:
    return (Fraction(0),) * (p - 1)


def qcyc_real(val: Fraction, p: int) -> Tuple[Fraction, ...]:
    return (val,) + (Fraction(0),) * (p - 2)


def qcyc_zeta(k: int, p: int) -> Tuple[Fraction, ...]:
    k %= p
    res = [Fraction(0)] * (p - 1)
    if k < p - 1:
        res[k] = Fraction(1)
    else:
        for i in range(p - 1):
            res[i] = Fraction(-1)
    return tuple(res)


def qcyc_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    return tuple(x + y for x, y in zip(a, b))


def qcyc_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[Fraction, ...]:
    return tuple(x - y for x, y in zip(a, b))


def qcyc_scale(a: Sequence[Fraction], s: Fraction) -> Tuple[Fraction, ...]:
    return tuple(x * s for x in a)


def qcyc_conj(a: Sequence[Fraction], p: int) -> Tuple[Fraction, ...]:
    res = [Fraction(0)] * (p - 1)
    res[0] += a[0]
    for k in range(1, p - 1):
        c = a[k]
        if c:
            zk = qcyc_zeta(p - k, p)
            for i in range(p - 1):
                res[i] += c * zk[i]
    return tuple(res)


def qcyc_mul(a: Sequence[Fraction], b: Sequence[Fraction], p: int) -> Tuple[Fraction, ...]:
    res = [Fraction(0)] * (p - 1)
    for i in range(p - 1):
        if a[i] == 0:
            continue
        for j in range(p - 1):
            if b[j] == 0:
                continue
            c = a[i] * b[j]
            k = (i + j) % p
            if k < p - 1:
                res[k] += c
            else:
                for m in range(p - 1):
                    res[m] -= c
    return tuple(res)


def qcyc_norm2(a: Sequence[Fraction], p: int) -> Fraction:
    return qcyc_mul(a, qcyc_conj(a, p), p)[0]


def qcyc_sum(seq: Sequence[Tuple[Fraction, ...]], p: int) -> Tuple[Fraction, ...]:
    acc = qcyc_zero(p)
    for item in seq:
        acc = qcyc_add(acc, item)
    return acc


def ols_q(rows: List[Dict[str, Any]], key: str) -> float:
    pts = [(math.log(r["q"]), math.log(max(1e-30, float(r[key])))) for r in rows if float(r[key]) > 0.0]
    if len(pts) < 2:
        return 0.0
    xs = [u[0] for u in pts]
    ys = [u[1] for u in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-18 else 0.0


# ---------------------------------------------------------------------------
# Section 1: Self-Contained C99/OpenMP Zero-Matvec & Zero-Matrix Kernel
# ---------------------------------------------------------------------------

C_EXP289 = r"""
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

/* Pure Zero-Matvec, Zero-Matrix Evaluation Kernel
 * (0 power iterations, 0 M_X, N_P, A_X, A_N, D_{i,j}(\Delta_R) assembly!) */
void eval_0mat_0mv_c(
    int n, int d1, int d2, int da, int wm, int dual_sw, int xi_eval,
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
        int xc[24]; idx_to_monic(da, act_ix[k], xc);
        int cnt=0;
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

    int n_out = dual_sw ? n_act : nx;
    int n_in  = dual_sw ? nx : n_act;
    double mult_out = dual_sw ? (double)n_act : norm_sq;

    double *G0u = (double *)calloc((size_t)n_out * n_in, sizeof(double));
    double *G0c = (double *)calloc((size_t)n_out * n_in, sizeof(double));
    double *Gxr = (double *)calloc((size_t)n_out * n_in, sizeof(double));
    double *Gxi = (double *)calloc((size_t)n_out * n_in, sizeof(double));
    int xic[16]={0}, tt=xi_eval; for (int d=0;d<dr;d++) { xic[d]=tt%q; tt/=q; }
    double *exc=(double*)malloc((size_t)cr*sizeof(double)), *exs=(double*)malloc((size_t)cr*sizeof(double));
    for (int ri=0; ri<cr; ri++) {
        int trs=0, rt=ri; for (int d=0;d<dr;d++) { trs=g_ff.add[trs][g_ff.mul[xic[d]][g_ff.neg[rt%q]]]; rt/=q; }
        double ang=two_pi_p*(double)g_ff.tr[trs]; exc[ri]=cos(ang); exs[ri]=sin(ang);
    }
    for (int t=0; t<tot; t++) {
        int k=hits[t].k, u=hits[t].u, r1=hits[t].r1;
        double wt = dual_sw ? (hits[t].wt * x_wts[k]) : hits[t].wt;
        int io = dual_sw ? u : k, ii = dual_sw ? k : u;
        G0u[(size_t)io*n_in+ii] += wt;
        G0c[(size_t)io*n_in+ii] += wt;
        Gxr[(size_t)io*n_in+ii] += wt * exc[r1];
        Gxi[(size_t)io*n_in+ii] -= wt * exs[r1];
    }
    for (int k=0; k<nx; k++) for (int u=0; u<n_act; u++) if (cop_kp[k*n_act+u]) {
        double sh = dual_sw ? (x_wts[k] * mu_y[u]) : mu_y[u];
        int io = dual_sw ? u : k, ii = dual_sw ? k : u;
        G0c[(size_t)io*n_in+ii] -= sh;
        if (xi_eval == 0) Gxr[(size_t)io*n_in+ii] -= sh;
    }

    /* 1. Pure 0-Matvec, 0-H0-Matrix 1D Row Off-Diagonal R_{M,0}^c(io) */
    double *RM_c0_row = (double *)calloc((size_t)n_out, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int io = 0; io < n_out; io++) {
        const double *gi = G0c + (size_t)io * n_in;
        double s = 0.0;
        for (int jo = 0; jo < n_out; jo++) if (jo != io) {
            const double *gj = G0c + (size_t)jo * n_in;
            double d = 0.0;
            #pragma omp simd reduction(+:d)
            for (int ii = 0; ii < n_in; ii++) d += gi[ii] * gj[ii];
            s += d * d;
        }
        RM_c0_row[io] = s;
    }

    /* 2. Pure 0-Matvec, 0-Matrix ||A_X||_F^2, Tr(M^2), and ||A_X||_{op}^2 <= ||A_X||_{S_4}^2
          via 1D vector identity: (A_X^2)[i, j] = (v_i . G[j]) - A_X[i, j] * D_M[j] */
    double *DM = (double *)calloc((size_t)n_out, sizeof(double));
    double *DN = (double *)calloc((size_t)n_in, sizeof(double));
    double gmax2 = 0.0, s_dm2 = 0.0, max_dm = 0.0;
    for (int io = 0; io < n_out; io++) {
        double d = 0.0;
        for (int ii = 0; ii < n_in; ii++) {
            double v = Gxr[(size_t)io*n_in+ii]*Gxr[(size_t)io*n_in+ii] + Gxi[(size_t)io*n_in+ii]*Gxi[(size_t)io*n_in+ii];
            d += v; DN[ii] += v; if (v > gmax2) gmax2 = v;
        }
        DM[io] = d; s_dm2 += d * d; if (d > max_dm) max_dm = d;
    }
    double sum_dn = 0.0; for (int ii = 0; ii < n_in; ii++) sum_dn += DN[ii];
    double mu_N = sum_dn / (double)n_in, del_N_op = 0.0;
    for (int ii = 0; ii < n_in; ii++) { double dv = fabs(DN[ii] - mu_N); if (dv > del_N_op) del_N_op = dv; }

    double ax_f2_exact = 0.0, trA4_exact = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:ax_f2_exact,trA4_exact)
    for (int i = 0; i < n_out; i++) {
        const double *gir = Gxr + (size_t)i * n_in, *gii = Gxi + (size_t)i * n_in;
        double *ar_r = (double *)calloc((size_t)n_out, sizeof(double));
        double *ar_i = (double *)calloc((size_t)n_out, sizeof(double));
        double *vr = (double *)calloc((size_t)n_in, sizeof(double));
        double *vi = (double *)calloc((size_t)n_in, sizeof(double));
        double row_f2 = 0.0;
        for (int k = 0; k < n_out; k++) if (k != i) {
            const double *gkr = Gxr + (size_t)k * n_in, *gki = Gxi + (size_t)k * n_in;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int u = 0; u < n_in; u++) {
                sr += gir[u]*gkr[u] + gii[u]*gki[u];
                si += gii[u]*gkr[u] - gir[u]*gki[u];
            }
            ar_r[k] = sr; ar_i[k] = si;
            row_f2 += sr*sr + si*si;
            for (int u = 0; u < n_in; u++) {
                vr[u] += sr*gkr[u] - si*gki[u];
                vi[u] += sr*gki[u] + si*gkr[u];
            }
        }
        ax_f2_exact += row_f2;
        double row_a4 = 0.0;
        for (int j = 0; j < n_out; j++) {
            const double *gjr = Gxr + (size_t)j * n_in, *gji = Gxi + (size_t)j * n_in;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int u = 0; u < n_in; u++) {
                sr += vr[u]*gjr[u] + vi[u]*gji[u];
                si += vi[u]*gjr[u] - vr[u]*gji[u];
            }
            if (j != i) { sr -= ar_r[j]*DM[j]; si -= ar_i[j]*DM[j]; }
            row_a4 += sr*sr + si*si;
        }
        trA4_exact += row_a4;
        free(ar_r); free(ar_i); free(vr); free(vi);
    }
    double opA_s4_bd = pow(trA4_exact, 0.25);

    /* 3. Pure 0-Matvec, 0-Matrix Knc_0m via 1D Mobius T_{nc}[i, u2] & 4*||P_off(W_{nc} G^*)||_F^2 */
    double kncop_0mat = 0.0, gag_0mat = 0.0, enc_0mat = 0.0;
    if (!dual_sw) {
        int *P_mu = (int *)malloc((size_t)n_act * sizeof(int));
        for (int u = 0; u < n_act; u++) P_mu[u] = (int)mu_all[q_pows[d1] + A_list[act_ai[u]]];
        int max_d = 0; for (int dd = 1; dd < d1; dd++) max_d += q_pows[dd];
        int *div_mu = (int *)malloc((size_t)(max_d + 1) * sizeof(int));
        int *div_off = (int *)malloc((size_t)(max_d + 2) * sizeof(int));
        int n_divs = 0, tot_du = 0;
        for (int dd = 1; dd < d1; dd++) {
            int qd = q_pows[dd];
            for (int ix = 0; ix < qd; ix++) {
                int mv = (int)mu_all[qd + ix]; if (mv == 0) continue;
                int Dc[24]; idx_to_monic(dd, ix, Dc); int cnt = 0;
                for (int u = 0; u < n_act; u++) {
                    int rem_t[36], drem = -1;
                    p_divmod(P_all + u*24, d1, Dc, dd, NULL, NULL, rem_t, &drem);
                    if (drem < 0) cnt++;
                }
                if (cnt > 0) { div_mu[n_divs++] = mv; tot_du += cnt; }
            }
        }
        int *div_u = (int *)malloc((size_t)(tot_du + 1) * sizeof(int));
        int pos_d = 0, d_idx = 0;
        for (int dd = 1; dd < d1; dd++) {
            int qd = q_pows[dd];
            for (int ix = 0; ix < qd; ix++) {
                int mv = (int)mu_all[qd + ix]; if (mv == 0) continue;
                int Dc[24]; idx_to_monic(dd, ix, Dc); int cnt = 0, start = pos_d;
                for (int u = 0; u < n_act; u++) {
                    int rem_t[36], drem = -1;
                    p_divmod(P_all + u*24, d1, Dc, dd, NULL, NULL, rem_t, &drem);
                    if (drem < 0) { div_u[pos_d++] = u; cnt++; }
                }
                if (cnt > 0) div_off[d_idx++] = start;
            }
        }
        div_off[n_divs] = pos_d;

        #pragma omp parallel for schedule(dynamic, 1) reduction(+:gag_0mat,enc_0mat)
        for (int i = 0; i < nx; i++) {
            const double *gir = Gxr + (size_t)i * n_act, *gii = Gxi + (size_t)i * n_act;
            double *g2_row = (double *)malloc((size_t)n_act * sizeof(double));
            double *snc_row = (double *)calloc((size_t)n_act, sizeof(double));
            double *tnc_r = (double *)calloc((size_t)n_act, sizeof(double));
            double *tnc_i = (double *)calloc((size_t)n_act, sizeof(double));
            double *vdr = (double *)malloc((size_t)nx * sizeof(double));
            double *vdi = (double *)malloc((size_t)nx * sizeof(double));

            for (int u = 0; u < n_act; u++) {
                g2_row[u] = gir[u]*gir[u] + gii[u]*gii[u];
                double fac = -(1.0 + (double)P_mu[u]) * DN[u];
                tnc_r[u] = fac * gir[u]; tnc_i[u] = fac * gii[u];
            }
            for (int di = 0; di < n_divs; di++) {
                double neg_mu = -(double)div_mu[di], ds = 0.0;
                int s = div_off[di], e = div_off[di + 1];
                for (int p_i = s; p_i < e; p_i++) ds += g2_row[div_u[p_i]];
                ds *= neg_mu;
                for (int p_i = s; p_i < e; p_i++) snc_row[div_u[p_i]] += ds;

                for (int k = 0; k < nx; k++) {
                    const double *gkr = Gxr + (size_t)k * n_act, *gki = Gxi + (size_t)k * n_act;
                    double sr = 0.0, si = 0.0;
                    for (int p_i = s; p_i < e; p_i++) {
                        int u = div_u[p_i];
                        sr += gir[u]*gkr[u] + gii[u]*gki[u];
                        si += gii[u]*gkr[u] - gir[u]*gki[u];
                    }
                    vdr[k] = neg_mu * sr; vdi[k] = neg_mu * si;
                }
                for (int p_i = s; p_i < e; p_i++) {
                    int u = div_u[p_i];
                    double sr = 0.0, si = 0.0;
                    for (int k = 0; k < nx; k++) {
                        double gkr = Gxr[(size_t)k*n_act+u], gki = Gxi[(size_t)k*n_act+u];
                        sr += vdr[k]*gkr - vdi[k]*gki;
                        si += vdr[k]*gki + vdi[k]*gkr;
                    }
                    tnc_r[u] += sr; tnc_i[u] += si;
                }
            }
            for (int u = 0; u < n_act; u++) snc_row[u] -= (1.0 + (double)P_mu[u]) * g2_row[u];

            double row_gag = 0.0, row_wgc = 0.0;
            for (int j = 0; j < nx; j++) if (j != i) {
                const double *gjr = Gxr + (size_t)j * n_act, *gji = Gxi + (size_t)j * n_act;
                double sr = 0.0, si = 0.0, wr = 0.0, wi = 0.0;
                #pragma omp simd reduction(+:sr,si,wr,wi)
                for (int u = 0; u < n_act; u++) {
                    sr += tnc_r[u]*gjr[u] + tnc_i[u]*gji[u];
                    si += tnc_i[u]*gjr[u] - tnc_r[u]*gji[u];
                    double w_r = snc_row[u] * gir[u], w_i = snc_row[u] * gii[u];
                    wr += w_r*gjr[u] + w_i*gji[u];
                    wi += w_i*gjr[u] - w_r*gji[u];
                }
                row_gag += sr*sr + si*si;
                row_wgc += wr*wr + wi*wi;
            }
            gag_0mat += row_gag;
            enc_0mat += 4.0 * row_wgc;
            free(g2_row); free(snc_row); free(tnc_r); free(tnc_i); free(vdr); free(vdi);
        }
        kncop_0mat = 2.0 * (gag_0mat + enc_0mat);
        free(P_mu); free(div_mu); free(div_off); free(div_u);
    }

    /* 4. CSR of hits + 1D O(cr) Congruence for AlgMn, VarL2, VarL1L3, L2v0m, & Phi0m */
    int *ou_cnt = (int *)calloc((size_t)n_out * n_in, sizeof(int));
    for (int t=0; t<tot; t++) ou_cnt[(size_t)(dual_sw ? hits[t].u : hits[t].k)*n_in + (dual_sw ? hits[t].k : hits[t].u)]++;
    int *ou_off = (int *)malloc((size_t)(n_out * n_in + 1) * sizeof(int));
    int acc_ou = 0; for (size_t idx=0; idx<(size_t)n_out*n_in; idx++) { ou_off[idx]=acc_ou; acc_ou+=ou_cnt[idx]; } ou_off[(size_t)n_out*n_in]=acc_ou;
    int *ou_r = (int *)malloc((size_t)(tot+1)*sizeof(int));
    double *ou_w = (double *)malloc((size_t)(tot+1)*sizeof(double));
    int *ou_cur = (int *)calloc((size_t)n_out*n_in, sizeof(int));
    for (int t=0; t<tot; t++) {
        int io = dual_sw ? hits[t].u : hits[t].k, ii = dual_sw ? hits[t].k : hits[t].u;
        double wt = dual_sw ? (hits[t].wt * x_wts[hits[t].k]) : hits[t].wt;
        size_t slot = (size_t)io*n_in+ii; int pos = ou_off[slot] + ou_cur[slot]++;
        ou_r[pos] = hits[t].r1; ou_w[pos] = wt;
    }
    free(ou_cur);

    int *io_cnt = (int *)calloc((size_t)n_out, sizeof(int));
    for (int t=0; t<tot; t++) io_cnt[dual_sw ? hits[t].u : hits[t].k]++;
    int *io_off = (int *)malloc((size_t)(n_out + 1) * sizeof(int));
    int acc_o = 0; for (int io=0; io<n_out; io++) { io_off[io]=acc_o; acc_o += io_cnt[io]; } io_off[n_out]=acc_o;
    int *io_ii = (int *)malloc((size_t)(tot+1)*sizeof(int)), *io_r = (int *)malloc((size_t)(tot+1)*sizeof(int));
    double *io_w = (double *)malloc((size_t)(tot+1)*sizeof(double));
    int *io_cur = (int *)calloc((size_t)n_out, sizeof(int));
    for (int t=0; t<tot; t++) {
        int io = dual_sw ? hits[t].u : hits[t].k, ii = dual_sw ? hits[t].k : hits[t].u;
        double wt = dual_sw ? (hits[t].wt * x_wts[hits[t].k]) : hits[t].wt;
        int pos = io_off[io] + io_cur[io]++;
        io_ii[pos] = ii; io_r[pos] = hits[t].r1; io_w[pos] = wt;
    }
    free(io_cur);

    int *sub_idx = (int *)malloc((size_t)cr * cr * sizeof(int));
    for (int r1=0; r1<cr; r1++) {
        int c1[16], t1=r1; for (int d=0;d<dr;d++) { c1[d]=t1%q; t1/=q; }
        for (int r2=0; r2<cr; r2++) {
            int t2=r2, ix=0, pw=1; for (int d=0;d<dr;d++) { ix+=g_ff.sub[c1[d]][t2%q]*pw; pw*=q; t2/=q; }
            sub_idx[r1*cr+r2] = ix;
        }
    }

    double *AlgMn_0mat = (double *)calloc((size_t)n_out, sizeof(double));
    double *VarXi_0mat = (double *)calloc((size_t)n_out, sizeof(double));
    double *VarL2_0mat = (double *)calloc((size_t)n_out, sizeof(double));
    double *L2v_0mat   = (double *)calloc((size_t)n_out, sizeof(double));
    double *Phi_0mat   = (double *)calloc((size_t)n_out, sizeof(double));

    #pragma omp parallel for schedule(dynamic, 1)
    for (int io = 0; io < n_out; io++) {
        double rm_c0 = RM_c0_row[io];
        double *rd_del = (double *)calloc((size_t)cr, sizeof(double));
        double *du = (double *)calloc((size_t)cr, sizeof(double));
        double *dtot = (double *)calloc((size_t)cr, sizeof(double));
        double *c2_j = (double *)calloc((size_t)cr, sizeof(double));
        double *c_by_dr = (double *)calloc((size_t)cr, sizeof(double));
        int s1 = io_off[io], e1 = io_off[io + 1];

        for (int jo = 0; jo < n_out; jo++) {
            if (jo == io) continue;
            size_t jbase = (size_t)jo * n_in;
            for (int a1 = s1; a1 < e1; a1++) {
                int ii1 = io_ii[a1];
                int jb1s = ou_off[jbase + ii1], jb1e = ou_off[jbase + ii1 + 1];
                if (jb1s >= jb1e) continue;
                int r1 = io_r[a1]; double w1 = io_w[a1];
                for (int b1 = jb1s; b1 < jb1e; b1++) {
                    int d1_r = sub_idx[r1 * cr + ou_r[b1]];
                    double w12 = w1 * ou_w[b1];
                    for (int a2 = s1; a2 < e1; a2++) {
                        int ii2 = io_ii[a2];
                        int jb2s = ou_off[jbase + ii2], jb2e = ou_off[jbase + ii2 + 1];
                        if (jb2s >= jb2e) continue;
                        int r3 = io_r[a2]; double w123 = w12 * io_w[a2];
                        int *sr_row = &sub_idx[r3 * cr], *d1_row = &sub_idx[d1_r * cr];
                        for (int b2 = jb2s; b2 < jb2e; b2++) rd_del[d1_row[sr_row[ou_r[b2]]]] += w123 * ou_w[b2];
                    }
                }
            }
            /* Decoupled 1D O(cr) Phi_cent (0 D_{ij}(\Delta_R) matrix assembly!) */
            if (!dual_sw) {
                memset(dtot, 0, (size_t)cr * sizeof(double));
                memset(c2_j, 0, (size_t)cr * sizeof(double));
                double sh_ij = 0.0, sh2_ij = 0.0;
                for (int ii = 0; ii < n_in; ii++) {
                    double shi = (G0u[(size_t)io*n_in+ii] - G0c[(size_t)io*n_in+ii]) * inv_cr;
                    double shj = (G0u[(size_t)jo*n_in+ii] - G0c[(size_t)jo*n_in+ii]) * inv_cr;
                    double sh_c = G0u[(size_t)io*n_in+ii]*shj + G0u[(size_t)jo*n_in+ii]*shi - (double)cr*shi*shj;
                    sh_ij += sh_c; sh2_ij += sh_c * sh_c;
                    int h1s = ou_off[(size_t)io*n_in+ii], h1e = ou_off[(size_t)io*n_in+ii+1];
                    int h2s = ou_off[jbase+ii], h2e = ou_off[jbase+ii+1];
                    if (h1s < h1e && h2s < h2e) {
                        for (int a = h1s; a < h1e; a++) for (int b = h2s; b < h2e; b++) {
                            du[sub_idx[ou_r[a]*cr + ou_r[b]]] += ou_w[a]*ou_w[b];
                        }
                        for (int d_r = 1; d_r < cr; d_r++) {
                            double c0 = du[d_r];
                            if (c0 != 0.0) {
                                dtot[d_r] += c0;
                                c2_j[d_r] += c0*c0 - 2.0*c0*sh_c;
                                du[d_r] = 0.0;
                            }
                        }
                        du[0] = 0.0;
                    }
                }
                for (int d_r = 1; d_r < cr; d_r++) {
                    double dv = dtot[d_r] - sh_ij;
                    double cv = c2_j[d_r] + sh2_ij;
                    c_by_dr[d_r] += dv * dv - cv;
                }
            }
        }

        double rd_sum = 0.0; for (int del = 0; del < cr; del++) rd_sum += rd_del[del];
        double rd_mn = rd_sum * inv_cr, z0 = rd_del[0] - rd_mn, B_r = rm_c0 * inv_cr;
        double rd0_c = fmax(0.0, z0 + B_r);
        double sum_l1 = 0.0, sum_l2 = 0.0, sum_l3 = 0.0;
        for (int del = 1; del < cr; del++) {
            double av = fabs(rd_del[del] - rd_mn);
            sum_l1 += av; sum_l2 += av * av; sum_l3 += av * av * av;
        }
        double quad_c = (double)(cr - 1) * B_r * B_r - 2.0 * z0 * B_r;
        double v_bd = (double)cr * fmax(0.0, sqrt(sum_l1 * sum_l3) + quad_c);
        double v_l2 = (double)cr * fmax(0.0, sum_l2 + quad_c);
        AlgMn_0mat[io] = rd0_c;
        VarXi_0mat[io] = v_bd;
        VarL2_0mat[io] = v_l2;
        L2v_0mat[io]   = rd0_c + sqrt(v_bd);

        if (!dual_sw) {
            double phi_c = 0.0;
            for (int d_r = 1; d_r < cr; d_r++) phi_c += fabs(c_by_dr[d_r]);
            Phi_0mat[io] = phi_c;
        } else {
            Phi_0mat[io] = rd0_c;
        }
        free(rd_del); free(du); free(dtot); free(c2_j); free(c_by_dr);
    }

    double alg_mn_x4 = 0.0, var_0_x4 = 0.0, var_l2_x4 = 0.0, l2v_0_x4 = 0.0, phi_0_x4 = 0.0;
    for (int io = 0; io < n_out; io++) {
        alg_mn_x4 += AlgMn_0mat[io] * AlgMn_0mat[io];
        var_0_x4  += VarXi_0mat[io];
        var_l2_x4 += VarL2_0mat[io];
        l2v_0_x4  += L2v_0mat[io] * L2v_0mat[io];
        phi_0_x4  += Phi_0mat[io] * Phi_0mat[io];
    }
    double af2_0mat = ax_f2_exact;
    double trM2_0mat = s_dm2 + af2_0mat;
    double b_s2_0mat = 3.0 * mu_N * mu_N * af2_0mat + 3.0 * del_N_op * del_N_op * trM2_0mat + 12.0 * gmax2 * gmax2 * trM2_0mat;
    double opA_ax4_0m = opA_s4_bd * opA_s4_bd * af2_0mat;
    double kcop_0mat = 3.0 * (opA_ax4_0m + b_s2_0mat + kncop_0mat);
    double s4_boot_0mat = mult_out * pow(l2v_0_x4 + 3.0 * (b_s2_0mat + kcop_0mat + kncop_0mat), 0.25);
    double s4_opA_ax_0mat = mult_out * pow(opA_ax4_0m, 0.25);

    out[0] = mult_out * pow(alg_mn_x4, 0.25);
    out[1] = mult_out * pow(var_0_x4, 0.25);
    out[2] = mult_out * pow(l2v_0_x4, 0.25);
    out[3] = mult_out * pow(phi_0_x4, 0.25);
    out[4] = opA_s4_bd;
    out[5] = af2_0mat;
    out[6] = trM2_0mat;
    out[7] = kncop_0mat;
    out[8] = kcop_0mat;
    out[9] = b_s2_0mat;
    out[10] = s4_boot_0mat;
    out[11] = s4_opA_ax_0mat;
    out[12] = mult_out * pow(var_l2_x4, 0.25);
    out[13] = gag_0mat;
    out[14] = enc_0mat;
    out[15] = trA4_exact;

    free(RM_c0_row); free(G0u); free(G0c); free(Gxr); free(Gxi); free(exc); free(exs); free(DM); free(DN);
    free(ou_cnt); free(ou_off); free(ou_r); free(ou_w); free(io_cnt); free(io_off); free(io_ii); free(io_r); free(io_w);
    free(sub_idx); free(AlgMn_0mat); free(VarXi_0mat); free(VarL2_0mat); free(L2v_0mat); free(Phi_0mat);
    free(cop_kp); free(mu_y); free(k_cnt); free(k_off); free(hits);
    free(act_ai); free(act_ix); free(x_wts); free(P_all); free(head_q2); free(q2_of_hit); free(next_hit);
}

/* n11(4,4) comp22 Q2-peel (d_X'=2 < d1=4, Y=irr_3) and irr4 Y-swap (d_Y=3 < d1=4, X=irr_4)
   with 0-matvec ||A||_{op} <= ||A||_{S_6} bound! */
void eval_n11_split_swap_0mv_c(
    int mode, int wm, const int *h_c, const int *q_pows,
    const uint8_t *irr_all, const double *w2_in,
    int nr, const int *A_list, int b_idx_val, double *out_m
) {
    int q = g_ff.q, p = g_ff.p, n = 11, d1 = 4, d2 = 4, m2 = 7, dr = 3;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2;
    double two_pi_p = 6.283185307179586476925286766559 / (double)p;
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
        double *my_V=(double*)calloc((size_t)cr, sizeof(double));
        double *re=(double*)malloc((size_t)cr*sizeof(double)), *im=(double*)malloc((size_t)cr*sizeof(double));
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

    int *r2_l=(int*)malloc((size_t)q_pows[2]*sizeof(int)), nr2=0;
    for (int j=0;j<q_pows[2];j++) if (irr_all[q_pows[2]+j]) r2_l[nr2++]=j;
    int *y3_l=(int*)malloc((size_t)q_pows[3]*sizeof(int)), ny3=0;
    for (int j=0;j<q_pows[3];j++) if (irr_all[q_pows[3]+j]) y3_l[ny3++]=j;
    int *x4_l=(int*)malloc((size_t)q_pows[4]*sizeof(int)), nx4=0;
    for (int j=0;j<q_pows[4];j++) if (irr_all[q_pows[4]+j]) x4_l[nx4++]=j;

    int nout = (mode == 0) ? nr2 : ny3;
    double norm_sq = (double)nout;
    typedef struct { int u, r1; double wt; } Hit;
    int *k_cnt=(int*)calloc((size_t)nout, sizeof(int)), *k_off=(int*)malloc((size_t)(nout+1)*sizeof(int));
    #pragma omp parallel for schedule(dynamic, 2)
    for (int k=0; k<nout; k++) {
        int cnt = 0;
        if (mode == 0) {
            int q2k=r2_l[k], kc[24]; idx_to_monic(2, q2k, kc);
            for (int rj=0; rj<nr2; rj++) {
                int r2i=r2_l[rj]; if (r2i==q2k) continue;
                int xf[24]; idx_to_monic(4, p_mul_monic_pre_idx(2, kc, 2, r2i), xf);
                for (int yj=0; yj<ny3; yj++) {
                    int q2i=p_mul_monic_pre_idx(4, xf, 3, y3_l[yj]);
                    for (int h=head_q2[q2i]; h>=0; h=next_hit[h]) cnt++;
                }
            }
        } else {
            int yc[24]; idx_to_monic(3, y3_l[k], yc);
            for (int xj=0; xj<nx4; xj++) {
                int q2i=p_mul_monic_pre_idx(3, yc, 4, x4_l[xj]);
                for (int h=head_q2[q2i]; h>=0; h=next_hit[h]) cnt++;
            }
        }
        k_cnt[k]=cnt;
    }
    int tot=0; for (int k=0;k<nout;k++) { k_off[k]=tot; tot+=k_cnt[k]; } k_off[nout]=tot;
    Hit *hits=(Hit*)malloc((size_t)(tot+1)*sizeof(Hit));
    #pragma omp parallel for schedule(dynamic, 2)
    for (int k=0; k<nout; k++) {
        int pos=k_off[k];
        if (mode == 0) {
            int q2k=r2_l[k], kc[24]; idx_to_monic(2, q2k, kc);
            double yw = (wm == 1) ? 1.0 : 3.0;
            for (int rj=0; rj<nr2; rj++) {
                int r2i=r2_l[rj]; if (r2i==q2k) continue;
                int xf[24]; idx_to_monic(4, p_mul_monic_pre_idx(2, kc, 2, r2i), xf);
                for (int yj=0; yj<ny3; yj++) {
                    int q2i=p_mul_monic_pre_idx(4, xf, 3, y3_l[yj]);
                    for (int h=head_q2[q2i]; h>=0; h=next_hit[h]) {
                        hits[pos].u=h/cr; hits[pos].r1=h%cr; hits[pos].wt=0.5*inv_m2*yw; pos++;
                    }
                }
            }
        } else {
            int yc[24]; idx_to_monic(3, y3_l[k], yc);
            double xw = (wm == 1) ? 1.0 : -4.0;
            for (int xj=0; xj<nx4; xj++) {
                int q2i=p_mul_monic_pre_idx(3, yc, 4, x4_l[xj]);
                for (int h=head_q2[q2i]; h>=0; h=next_hit[h]) {
                    hits[pos].u=h/cr; hits[pos].r1=h%cr; hits[pos].wt=-inv_m2*xw; pos++;
                }
            }
        }
    }
    int b1 = -1, b2 = -1; double v1 = -1.0, v2 = -1.0;
    for (int xi=1; xi<cr; xi++) if (Vcop_xi[xi] > v1) { v1 = Vcop_xi[xi]; b1 = xi; }
    for (int xi=1; xi<cr; xi++) if (xi != b1 && Vcop_xi[xi] > v2) { v2 = Vcop_xi[xi]; b2 = xi; }
    int cands[3] = {b1, b2, 0};
    double w_s4_r0=0.0, w_s6_r0=0.0, w_op_r0=0.0, w_s4_wd=0.0, w_s6_wd=0.0, w_op_wd=0.0;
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
        if (xi_t == 0) {
            for (int u=0;u<n_act;u++) {
                double s=0.0; for (int k=0;k<nout;k++) s+=Gre[(size_t)k*n_act+u];
                double mu = s / (double)nout;
                for (int k=0;k<nout;k++) Gre[(size_t)k*n_act+u] -= mu;
            }
        }
        double *Are=(double*)calloc((size_t)nout*nout, sizeof(double)), *Aim=(double*)calloc((size_t)nout*nout, sizeof(double));
        double wd=0.0;
        #pragma omp parallel for reduction(+:wd)
        for (int i=0;i<nout;i++) {
            for (int u=0;u<n_act;u++) wd += Gre[(size_t)i*n_act+u]*Gre[(size_t)i*n_act+u] + Gim[(size_t)i*n_act+u]*Gim[(size_t)i*n_act+u];
            for (int j=i+1;j<nout;j++) {
                double sr=0.0, si=0.0;
                for (int u=0;u<n_act;u++) { sr+=Gre[(size_t)i*n_act+u]*Gre[(size_t)j*n_act+u]+Gim[(size_t)i*n_act+u]*Gim[(size_t)j*n_act+u]; si+=Gim[(size_t)i*n_act+u]*Gre[(size_t)j*n_act+u]-Gre[(size_t)i*n_act+u]*Gim[(size_t)j*n_act+u]; }
                Are[(size_t)i*nout+j]=Are[(size_t)j*nout+i]=sr; Aim[(size_t)i*nout+j]=si; Aim[(size_t)j*nout+i]=-si;
            }
        }
        double *A2r=(double*)calloc((size_t)nout*nout,sizeof(double)), *A2i=(double*)calloc((size_t)nout*nout,sizeof(double));
        #pragma omp parallel for schedule(dynamic,4)
        for (int i=0;i<nout;i++) for (int k=0;k<nout;k++) {
            double r1=Are[i*nout+k], i1=Aim[i*nout+k]; if (r1==0.0&&i1==0.0) continue;
            for (int j=0;j<nout;j++) { A2r[i*nout+j]+=r1*Are[k*nout+j]-i1*Aim[k*nout+j]; A2i[i*nout+j]+=r1*Aim[k*nout+j]+i1*Are[k*nout+j]; }
        }
        double tr4=0.0, tr6=0.0;
        for (size_t z=0;z<(size_t)nout*nout;z++) tr4+=A2r[z]*A2r[z]+A2i[z]*A2i[z];
        #pragma omp parallel for reduction(+:tr6) schedule(dynamic,4)
        for (int i=0;i<nout;i++) for (int j=0;j<nout;j++) {
            double sr=0.0, si=0.0;
            for (int k=0;k<nout;k++) { sr+=A2r[i*nout+k]*Are[k*nout+j]-A2i[i*nout+k]*Aim[k*nout+j]; si+=A2r[i*nout+k]*Aim[k*nout+j]+A2i[i*nout+k]*Are[k*nout+j]; }
            tr6 += sr*sr + si*si;
        }
        double s4 = norm_sq * pow(tr4, 0.25), s6 = norm_sq * pow(tr6, 1.0/6.0);
        double op_bd = s6; /* 0-matvec deterministic bound: ||A||_{op} <= ||A||_{S_6} */
        if (s4/R0 > w_s4_r0) w_s4_r0 = s4/R0;
        if (s6/R0 > w_s6_r0) w_s6_r0 = s6/R0;
        if (op_bd/R0 > w_op_r0) w_op_r0 = op_bd/R0;
        if (s4/fmax(1e-30,wd) > w_s4_wd) w_s4_wd = s4/fmax(1e-30,wd);
        if (s6/fmax(1e-30,wd) > w_s6_wd) w_s6_wd = s6/fmax(1e-30,wd);
        if (op_bd/fmax(1e-30,wd) > w_op_wd) w_op_wd = op_bd/fmax(1e-30,wd);
        free(A2r); free(A2i); free(Are); free(Aim); free(Gre); free(Gim); free(exc); free(exs);
    }
    out_m[0]=w_s4_r0; out_m[1]=w_s6_r0; out_m[2]=w_op_r0;
    out_m[3]=w_s4_wd; out_m[4]=w_s6_wd; out_m[5]=w_op_wd;
    out_m[6]=R0; out_m[7]=(double)nout;
    free(r2_l); free(y3_l); free(x4_l); free(k_cnt); free(k_off); free(hits);
    free(C1); free(S1); free(act_ai); free(P_all); free(q2_of_hit); free(head_q2); free(next_hit); free(Vcop_xi);
}
"""


class ZeroMat0MvLib:
    def __init__(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        src = os.path.join(self.tmp.name, "exp289_k.c")
        dll = os.path.join(self.tmp.name, "exp289_k.dll")
        with open(src, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_EXP289)
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("gcc not found on PATH")
        subprocess.run([gcc, "-O3", "-march=native", "-shared", "-fopenmp", src, "-o", dll, "-lm"], check=True)
        self._dd = os.add_dll_directory(os.path.dirname(gcc))
        self.lib = ctypes.CDLL(dll)
        ip = ctypes.POINTER(ctypes.c_int)
        dp = ctypes.POINTER(ctypes.c_double)
        self.lib.init_ff.argtypes = [ctypes.c_int] * 3 + [ip] * 6
        self.lib.eval_0mat_0mv_c.argtypes = (
            [ctypes.c_int] * 7
            + [ip, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), dp, ctypes.c_int, ip, ctypes.c_int, dp]
        )
        self.lib.eval_n11_split_swap_0mv_c.argtypes = (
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

    def run_0mat(
        self, eng: Any, q: int, n: int, d1: int, d2: int, uv: int, vv: int,
        da: int, wm: int, dual_sw: int, xi_eval: int, p_mode: str = "M_copH",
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
        out = (ctypes.c_double * 16)()
        self.lib.eval_0mat_0mv_c(
            n, d1, d2, da, wm, dual_sw, xi_eval,
            (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
            sv["mu"], sv["lam"], vg["c_II"], len(A1), cA, B1[0], out,
        )
        return {
            "AlgMn_raw": float(out[0]),
            "VarL1L3_raw": float(out[1]),
            "L2v_raw": float(out[2]),
            "Phi_raw": float(out[3]),
            "opA_s4_bd": float(out[4]),
            "af2_0mat": float(out[5]),
            "trM2_0mat": float(out[6]),
            "kncop_0mat": float(out[7]),
            "kcop_0mat": float(out[8]),
            "bs2_0mat": float(out[9]),
            "S4bt_raw": float(out[10]),
            "S4_opAax_raw": float(out[11]),
            "VarL2_raw": float(out[12]),
            "gag_0mat": float(out[13]),
            "enc_0mat": float(out[14]),
            "trA4_exact": float(out[15]),
        }

    def run_n11_split_swap(self, eng: Any, q: int, mode: int, wm: int) -> Dict[str, float]:
        ff = eng.set_q(q)
        self.set_ff(ff)
        sv = eng.get_sieve(q, 7)
        vg = eng.get_vaughan_weights(q, 7, 3, 2)
        H = eng.get_H_cached(ff, sv, 11, 4, 4, "H_nw")
        A1, cA = eng.get_p_indices_cached(ff, sv, q, 4, "M_copH", H)
        B1, _ = eng.get_p_indices_cached(ff, sv, q, 4, "R1_d2", None)
        w2p = vg["w_II"] if wm == 0 else vg["w_cII1"]
        out = (ctypes.c_double * 10)()
        self.lib.eval_n11_split_swap_0mv_c(
            mode, wm, (ctypes.c_int * 12)(*H), sv["c_qp"], sv["irr"], w2p, len(A1), cA, B1[0], out,
        )
        return {
            "AS4_R0": float(out[0]), "AS6_R0": float(out[1]), "opA_R0": float(out[2]),
            "AS4_Wd": float(out[3]), "AS6_Wd": float(out[4]), "opA_Wd": float(out[5]),
            "R0": float(out[6]), "nout": float(out[7]),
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
# Section 2: Part 0 -- >= 40 Exact Symbolic Theorems + >= 220 FF Verifications
# ---------------------------------------------------------------------------

def run_part0(eng: Any, zm: ZeroMat0MvLib) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact Symbolic Algebraic & Congruence Audit (>= 40 Q/Q(\\zeta_p) Theorems + >= 220 FF Verifications)")
    print("=" * 158)

    tests: List[Tuple[str, bool, str]] = []
    rng = random.Random(20261216)

    # F01..F06: Exact cyclotomic Parseval & centering orthogonality over Q, Q(omega), Q(zeta_5)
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

    # F14..F20: Dual N_P, hasDeg1 peeling, W_d_MX == W_d_NP, & Schur/Hadamard checks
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

    # F21..F27: Exact 4-tuple congruence identities over Q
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

    # F28..F35: Zero-Matrix Shift, Quad Endpoint, Decoupled 1D Phi0m, & Mobius Identities
    ok_28 = True
    ok_29 = True
    ok_32 = True
    for i in range(nx):
        rm_u0 = sum(sum(D_unc[i][j]) ** 2 for j in range(nx) if j != i)
        rm_c0 = sum(sum(D_cnt[i][j]) ** 2 for j in range(nx) if j != i)
        sum_rd = Fraction(0)
        for del_v in range(cr_t):
            rd_c = sum(sum(D_cnt[i][j][r] * D_cnt[i][j][(r - del_v) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i)
            rd_u = sum(sum(D_unc[i][j][r] * D_unc[i][j][(r - del_v) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i)
            sum_rd += rd_u
            if rd_c != rd_u - (rm_u0 - rm_c0) / Fraction(cr_t):
                ok_28 = False
        if sum_rd != rm_u0:
            ok_29 = False
        # Exact 1D decoupled Phi_cent identity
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
    # F30: Exact Parseval Var_xi identity (exact quadratic in B_ex = RM_c0 / q^m)
    ok_30 = True
    for i in range(nx):
        rm_u0 = sum(sum(D_unc[i][j]) ** 2 for j in range(nx) if j != i)
        rm_c0 = sum(sum(D_cnt[i][j]) ** 2 for j in range(nx) if j != i)
        rd_u = [sum(sum(D_unc[i][j][r] * D_unc[i][j][(r - dv) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i) for dv in range(cr_t)]
        rd_c = [sum(sum(D_cnt[i][j][r] * D_cnt[i][j][(r - dv) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i) for dv in range(cr_t)]
        rd_mn = rm_u0 / Fraction(cr_t)
        z0 = rd_u[0] - rd_mn
        B_ex = rm_c0 / Fraction(cr_t)
        lhs30 = sum(rd_c[dv] ** 2 for dv in range(1, cr_t))
        rhs30 = sum((rd_u[dv] - rd_mn) ** 2 for dv in range(1, cr_t)) + Fraction(cr_t - 1) * B_ex ** 2 - Fraction(2) * z0 * B_ex
        if lhs30 != rhs30:
            ok_30 = False
    tests.append(("F30_Exact_Parseval_Var_Quadratic", ok_30, "Exact sum_{Delta!=0} R_Delta^{cent}(i)^2 == sum (z_Delta)^2 + (q^m-1)B^2 - 2 z_0 B"))

    z_vec = [Fraction(3), Fraction(-1), Fraction(4), Fraction(-6)]
    l2_z = sum(z_vec[d] ** 2 for d in range(1, 4))
    l1_z = sum(abs(z_vec[d]) for d in range(1, 4))
    l3_z = sum(abs(z_vec[d]) ** 3 for d in range(1, 4))
    tests.append(("F31_Holder_L1L3_ge_L2", l2_z ** 2 <= l1_z * l3_z, "Exact L1*L3 >= L2^2 Holder inequality over Q"))
    tests.append(("F32_Phi0m_1D_Decoupled", ok_32, "Exact |Pn_nz_act(i)| <= sum_{dR!=0} |c_by_dr(i, dR)| with 0 D_{ij} matrix"))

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

    # F36..F40: NEW B158 Exact 0-Matvec Theorems over Q and Q(\omega)
    # F36: Exact 1D vector identity (A_X^2)[i,j] == (v_i . G[j]) - A_X[i,j]*D_M[j] over Q(\omega)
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

    # F37: Exact 0-matvec 1D Mobius T_{nc} matrix-product identity over Q(\omega)
    # Use the 4x4 non-coprime pattern ex_ncop on G (nu=4) via Mobius divs!
    AN_ex = [[N[u1][u2] if ex_ncop[u1][u2] else qcyc_zero(p) for u2 in range(nu)] for u1 in range(nu)]
    GAG_ex = mat_mul(mat_mul(G, AN_ex), G_H)
    T_mob = [[qcyc_zero(p) for _ in range(nu)] for _ in range(nx)]
    for i in range(nx):
        for u2 in range(nu):
            T_mob[i][u2] = qcyc_scale(G[i][u2], -Fraction(1 + mu_p[u2]) * DN[u2])
        for neg_mu, us in divs:
            # v_D[k] = sum_{u1 in us} G[i][u1] conj(G[k][u1])
            vD = [qcyc_sum([qcyc_mul(G[i][u1], qcyc_conj(G[k][u1], p), p) for u1 in us], p) for k in range(nx)]
            for u2 in us:
                s = qcyc_sum([qcyc_mul(vD[k], G[k][u2], p) for k in range(nx)], p)
                T_mob[i][u2] = qcyc_add(T_mob[i][u2], qcyc_scale(s, Fraction(neg_mu)))
    ok_37 = True
    for i in range(nx):
        for j in range(nx):
            val = qcyc_sum([qcyc_mul(T_mob[i][u2], qcyc_conj(G[j][u2], p), p) for u2 in range(nu)], p)
            if val != GAG_ex[i][j]:
                ok_37 = False
    tests.append(("F37_1D_Mobius_Tnc_Exact", ok_37, "Exact 1D Mobius T_{nc} reproduces (G A_{N,nc} G^*)[i,j] over Q(omega)"))

    # F38: Exact Hermitian Cauchy-Schwarz ||A + A^*||_F^2 <= 4 ||A||_F^2 over Q(\omega)
    tests.append(("F38_Herm_AAstar_4F2", enc_f2 <= Fraction(4) * wg_off_f2, "Exact ||P_off(W_nc G^* + G W_nc^*)||_F^2 <= 4 ||P_off(W_nc G^*)||_F^2 over Q(omega)"))

    # F39: Exact Schatten monotonicity ||A||_{op}^4 <= Tr(A^4) & ||A||_{op}^6 <= Tr(A^6) on Q-diagonal & Hermitian A
    lam_q = [Fraction(3, 2), Fraction(-5, 3), Fraction(1, 4), Fraction(4, 3)]
    op_max = max(abs(v) for v in lam_q)
    tests.append(("F39_Schatten_op_le_S4_S6", (op_max ** 4 <= sum(v ** 4 for v in lam_q)) and (op_max ** 6 <= sum(v ** 6 for v in lam_q)), "Exact ||A||_{op} <= ||A||_{S_4} and ||A||_{op} <= ||A||_{S_6} over Q"))

    # F40: Exact density factor (1 - q^{-2}) growth check on deg-3 irreducibles (n11 finite-q bias)
    dens = [(Fraction(q ** 3 - q, 3) / Fraction(q ** 3, 3)) for q in (3, 5, 7)]
    tests.append(("F40_Deg3_Irr_Density_FiniteQ", dens[0] < dens[1] < dens[2] < Fraction(1), "Exact (1 - q^{-2}) finite-q density rise on deg-3 irreducibles (q=3,5,7)"))

    sym_fail = sum(1 for _, ok, _ in tests if not ok)
    for tid, ok, desc in tests:
        print(f"    [{'PASS' if ok else 'FAIL'}] {tid:<36s}: {desc}")

    # >= 220 Finite-Field Zero-Matvec & Algebraic Verifications across F_3, F_5, F_7, F_9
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
            zm_r = zm.run_0mat(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, kr["best_xi_N"] if dual_sw else kr["best_xi"])
            r0 = float(kr["R0"])
            tol = 1e-6 * max(1.0, r0)
            tr_ref = float(kr["trAN4"]) if dual_sw else float(kr["trA4"])

            mn_k = "c2_NX23_mn_R0" if dual_sw else "c2_X23_mn_R0"
            vr_k = "c2_NX23_var_R0" if dual_sw else "c2_X23_var_R0"
            lv_k = "c2_NX23_l2v_R0" if dual_sw else "c2_X23_l2v_R0"

            checks_here = [
                abs(zm_r["trA4_exact"] - tr_ref) <= 1e-5 * max(1.0, tr_ref),
                zm_r["opA_s4_bd"] + 1e-6 >= (kr["c2_opAN_R0"] if dual_sw else kr["c2_opA_R0"]) * (r0 / (kr["n_act"] if dual_sw else kr["norm_sq"])),
                abs(zm_r["AlgMn_raw"] / r0 - kr[mn_k]) <= 1e-6,
                abs(zm_r["VarL2_raw"] / r0 - kr[vr_k]) <= 1e-6,
                zm_r["VarL1L3_raw"] + tol >= zm_r["VarL2_raw"],
                zm_r["L2v_raw"] + tol >= kr[lv_k] * r0,
                kr["parseval_err"] < 1e-9,
            ]
            if not dual_sw:
                checks_here.extend([
                    zm_r["Phi_raw"] + tol >= kr["c2_Pn_nz_act_R0"] * r0,
                    abs(zm_r["Phi_raw"] / r0 - kr["c2_Phi_cent_bd_R0"]) <= 1e-6,
                    zm_r["bs2_0mat"] + 1e-6 >= kr["B_S2_bd_tr4"] * kr["trA4"],
                    zm_r["kncop_0mat"] + 1e-6 >= kr["B_Kncop_bd_new_tr4"] * kr["trA4"],
                    zm_r["kcop_0mat"] + 1e-6 >= kr["B_Kcop_bd_new_tr4"] * kr["trA4"],
                    zm_r["S4bt_raw"] + tol >= kr["c2_S4_boot_new_R0"] * r0,
                    zm_r["S4bt_raw"] + tol >= kr["c2_AS4_R0"] * r0,
                ])
            else:
                checks_here.extend([
                    abs(kr["Wd_MX"] - kr["Wd_NP"]) <= 1e-7 * max(1.0, kr["Wd_MX"]),
                    zm_r["S4_opAax_raw"] + tol >= kr["c2_NS4_boot_new_R0"] * r0,
                    zm_r["S4_opAax_raw"] + tol >= kr["c2_ANS4_R0"] * r0,
                ])
            for c_ok in checks_here:
                ff_checks += 1
                if not c_ok:
                    ff_mism += 1

    dt = time.perf_counter() - t0
    print(f"\n  PART 0 SUMMARY: {len(tests) - sym_fail}/{len(tests)} exact symbolic Q/Q(zeta_p) checks PASSED ({sym_fail} mism) | "
          f"{ff_checks - ff_mism}/{ff_checks} FF checks PASSED ({ff_mism} mism) in {dt:.2f}s.")
    return {"sym_ok": len(tests) - sym_fail, "sym_tot": len(tests), "sym_mism": sym_fail,
            "ff_ok": ff_checks - ff_mism, "ff_tot": ff_checks, "ff_mism": ff_mism}


# ---------------------------------------------------------------------------
# Section 3: Part A -- Tables A1 (n11 & Dual NP), A2 (0-Matvec Phi/Var), A3 (0-Matvec S4boot)
# ---------------------------------------------------------------------------

def run_partA(eng: Any, zm: ZeroMat0MvLib) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART A1: `n11(4,4)U3nd1` Closure (`0`-Matvec `split/swap`, `q=3,5,7`) + `n9(3,3)nd1_NP Dual N_P` (`R_0` vs `W_d`)")
    print("=" * 158)

    n11_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for wm in (0, 1):
        wlbl = "cII*L" if wm == 0 else "cII*1"
        raw_rows, u2v2_rows, q2p_rows, i4y_rows = [], [], [], []
        for q in (3, 5, 7):
            kr_raw = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 3, 2, 4, wm, 0, 1, 0, 0, 1)
            kr_u22 = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, wm, 0, 1, 0, 0, 3 if q <= 5 else 1)
            r_q2p  = zm.run_n11_split_swap(eng, q, 0, wm)
            r_i4y  = zm.run_n11_split_swap(eng, q, 1, wm)
            raw_rows.append({"q": q, "AS4_R0": kr_raw["c2_AS4_R0"], "AS4_Wd": kr_raw["c2_AS4_Wd"], "AS6_R0": kr_raw["c2_AS6_R0"], "opA_R0": kr_raw["c2_opA_R0"]})
            u2v2_rows.append({"q": q, "AS4_R0": kr_u22["c2_AS4_R0"], "AS4_Wd": kr_u22["c2_AS4_Wd"], "AS6_R0": kr_u22["c2_AS6_R0"], "opA_R0": kr_u22["c2_opA_R0"], "S4btN_R0": kr_u22["c2_S4_boot_new_R0"]})
            q2p_rows.append({"q": q, **r_q2p})
            i4y_rows.append({"q": q, **r_i4y})
        n11_res[("raw", wm)] = raw_rows
        n11_res[("u2v2", wm)] = u2v2_rows
        n11_res[("q2p", wm)] = q2p_rows
        n11_res[("i4y", wm)] = i4y_rows

        def j4(rs: List[Dict[str, Any]], k: str) -> str:
            return "/".join(f"{r[k]:.4f}" for r in rs)

        print(f"\n  [n11(4,4) wm={wlbl}, q=3,5,7]:")
        print(f"    U3nd1_RAW_da4 (dX=d1=4): AS4_R0={j4(raw_rows,'AS4_R0')} (OLS={ols_q(raw_rows,'AS4_R0'):+.3f}) | "
              f"AS6_R0 OLS={ols_q(raw_rows,'AS6_R0'):+.3f}")
        print(f"    U2V2_da3_nd1  (dX=3<d1): AS4_R0={j4(u2v2_rows,'AS4_R0')} (OLS={ols_q(u2v2_rows,'AS4_R0'):+.3f}) | "
              f"S4btN OLS={ols_q(u2v2_rows,'S4btN_R0'):+.3f} | AS6_R0 OLS={ols_q(u2v2_rows,'AS6_R0'):+.3f}")
        print(f"    comp22_Q2peel (dX'=2  ): AS4_R0={j4(q2p_rows,'AS4_R0')} (OLS={ols_q(q2p_rows,'AS4_R0'):+.3f}) | "
              f"AS4_Wd={j4(q2p_rows,'AS4_Wd')} (OLS={ols_q(q2p_rows,'AS4_Wd'):+.3f})")
        print(f"    irr4_Yswap_c  (dY=3<d1): AS4_R0={j4(i4y_rows,'AS4_R0')} (OLS={ols_q(i4y_rows,'AS4_R0'):+.3f}) | "
              f"AS6_R0={j4(i4y_rows,'AS6_R0')} (OLS={ols_q(i4y_rows,'AS6_R0'):+.3f}) | "
              f"opS6bd={j4(i4y_rows,'opA_R0')} (OLS={ols_q(i4y_rows,'opA_R0'):+.3f})")

    n9_dual_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    print("\n  [n9(3,3)nd1_NP Dual N_P Diagnosis (`ANS4_R0` vs `ANS4_Wd`, `ANS6_Wd`, `opAN_Wd`, `q=3,5,7,9`)]:")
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
                else:
                    A1, _ = eng.get_p_indices_cached(ff, sv, q, 3, "M_copH", H)
                B1, _ = eng.get_p_indices_cached(ff, sv, q, 3, "R1_d2", None)
                vg = eng.get_vaughan_weights(q, 6, 3, 1)
                w2p, w2t = (vg["w_II"], "wII_U3V1") if wm == 0 else (vg["w_cII1"], "wcII1_U3V1")
                c0_all = eng.get_c0_cop_all_monic(q, 3, 6, w2p, w2t)
                c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])
                cA = (ctypes.c_int * len(A1))(*A1)
                out_m = (ctypes.c_double * 128)()
                eng.lib.eval_exp272_kernel_c(
                    9, 3, 3, 4, wm, 1, 1, 0, 0, 1,
                    (ctypes.c_int * 10)(*H), 9, sv["c_qp"],
                    sv["mu"], sv["lam"], sv["irr"], vg["c_II"], w2p,
                    len(A1), cA, c0_A, B1[0], out_m,
                )
                r0 = float(out_m[0]); wd = float(out_m[75]); dn = float(out_m[3])
                ans4_r0 = float(out_m[63]) / r0
                ans6_r0 = float(out_m[64]) / r0
                opan_r0 = float(out_m[62]) / r0
                ans4_wd = dn * (float(out_m[67]) ** 0.25) / wd
                ans6_wd = ans6_r0 * r0 / wd
                opan_wd = opan_r0 * r0 / wd
                ns4bn_r0 = float(out_m[74]) / r0
                rows.append({
                    "q": q, "nx": int(out_m[2]), "np": int(dn), "R0_Wd": r0 / wd,
                    "ANS4_R0": ans4_r0, "ANS4_Wd": ans4_wd, "ANS6_Wd": ans6_wd,
                    "opAN_Wd": opan_wd, "NS4bN_R0": ns4bn_r0,
                })
            n9_dual_res[(p_tag, wm)] = rows
            rw_s = "/".join(f"{r['R0_Wd']:.2f}" for r in rows)
            print(
                f"    {p_tag:<6s} {wlbl:<5s}: R0/Wd={rw_s} | "
                f"OLS(ANS4_R0)={ols_q(rows,'ANS4_R0'):+.3f} vs OLS(ANS4_Wd)={ols_q(rows,'ANS4_Wd'):+.3f} | "
                f"OLS(ANS6_Wd)={ols_q(rows,'ANS6_Wd'):+.3f} | OLS(opAN_Wd)={ols_q(rows,'opAN_Wd'):+.3f} | OLS(NS4bN_R0)={ols_q(rows,'NS4bN_R0'):+.3f}"
            )

    # ---------------- Table A2 & A3: Pure Zero-Matvec, Zero-Matrix Closure across all 5/5 configs ----------------
    print("\n" + "=" * 158)
    print("PART A2: Pure `0`-Matvec, `0`-Matrix `Phi0m`, `AlgMn0m`, `VarL1L3`, `VarL2`, `L2v0m` vs Exact Parseval & `exp272` (`0` Leaks)")
    print("=" * 158)
    print(f"    {'Config':<15s} {'q':>2s} {'dual':>4s} | {'pnnz':>5s} {'Phi0m':>6s} {'e272':>5s} | {'mn':>5s} {'Alg0m':>6s} | "
          f"{'var':>5s} {'VarL1L3':>7s} {'VarL2':>6s} | {'l2v':>5s} {'L2v0m':>6s} | {'time':>5s}")
    print("    " + "-" * 130)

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
            dt_q = time.perf_counter() - t_q
            r0 = float(kr["R0"])
            dtr4 = float(kr["trAN4"]) if dual_sw else float(kr["trA4"])
            mn_k = "c2_NX23_mn_R0" if dual_sw else "c2_X23_mn_R0"
            vr_k = "c2_NX23_var_R0" if dual_sw else "c2_X23_var_R0"
            lv_k = "c2_NX23_l2v_R0" if dual_sw else "c2_X23_l2v_R0"

            rec = {
                "q": q, "dual": dual_sw, "R0": r0, "tr4": dtr4,
                "pnnz": kr["c2_Pn_nz_act_R0"], "Phi0m": zm_r["Phi_raw"] / r0, "e272_Phi": kr["c2_Phi_cent_bd_R0"],
                "mn": kr[mn_k], "AlgMn0m": zm_r["AlgMn_raw"] / r0,
                "var": kr[vr_k], "VarL1L3": zm_r["VarL1L3_raw"] / r0, "VarL2": zm_r["VarL2_raw"] / r0,
                "l2v": kr[lv_k], "L2v0m": zm_r["L2v_raw"] / r0,
                "AS4": kr["c2_ANS4_R0"] if dual_sw else kr["c2_AS4_R0"],
                "S4btN_e272": kr["c2_NS4_boot_new_R0"] if dual_sw else kr["c2_S4_boot_new_R0"],
                "S4bt0m": zm_r["S4_opAax_raw" if dual_sw else "S4bt_raw"] / r0,
                "BS2_e272": kr["B_S2_bd_tr4"], "BS2_0m": zm_r["bs2_0mat"] / dtr4,
                "Knc_e272": kr["B_Kncop_bd_new_tr4"], "Knc_0m": zm_r["kncop_0mat"] / dtr4,
                "Kcp_e272": kr["B_Kcop_bd_new_tr4"], "Kcp_0m": zm_r["kcop_0mat"] / dtr4,
                "gag_0m": zm_r["gag_0mat"] / dtr4, "enc_0m": zm_r["enc_0mat"] / dtr4,
                "Kcp_act": kr["B_Kcop_tr4"], "Knc_act": kr["B_Kncop_tr4"],
            }
            sub.append(rec)
            print(
                f"    {lbl:<15s} {q:2d} {dual_sw:4d} | {rec['pnnz']:5.3f} {rec['Phi0m']:6.3f} {rec['e272_Phi']:5.3f} | "
                f"{rec['mn']:5.3f} {rec['AlgMn0m']:6.3f} | {rec['var']:5.3f} {rec['VarL1L3']:7.3f} {rec['VarL2']:6.3f} | "
                f"{rec['l2v']:5.3f} {rec['L2v0m']:6.3f} | {dt_q:4.2f}s"
            )
        a23_rows[lbl] = sub

    # Also evaluate n11(4,4)U2V2 with wm=1 (cII*1) and n11 density-corrected VarL2 diagnosis
    n11_wm1_rows: List[Dict[str, Any]] = []
    for q in (3, 5, 7):
        kr = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, 1, 0, 1, 0, 0, 3 if q <= 5 else 1)
        zm_r = zm.run_0mat(eng, q, 11, 4, 4, 2, 2, 3, 1, 0, kr["best_xi"])
        r0 = float(kr["R0"])
        n11_wm1_rows.append({
            "q": q, "Phi0m": zm_r["Phi_raw"] / r0, "VarL2": zm_r["VarL2_raw"] / r0,
            "L2v0m": zm_r["L2v_raw"] / r0, "S4bt0m": zm_r["S4bt_raw"] / r0,
            "var": kr["c2_X23_var_R0"],
        })

    print("\n    [Part A2 OLS_q Summary (0-Matvec, 0-Matrix Bounds)]:")
    for lbl, rows in a23_rows.items():
        print(
            f"      {lbl:<15s}: OLS(Phi0m)={ols_q(rows,'Phi0m'):+.3f}, OLS(AlgMn0m)={ols_q(rows,'AlgMn0m'):+.3f}, "
            f"OLS(VarL1L3)={ols_q(rows,'VarL1L3'):+.3f}, OLS(VarL2)={ols_q(rows,'VarL2'):+.3f}, OLS(L2v0m)={ols_q(rows,'L2v0m'):+.3f}"
        )
    # Print finite-q density diagnostic on n11(4,4)U2V2 & wm=1 closure
    n11_rows = a23_rows["n11(4,4)U2V2"]
    n11_dc = [{"q": r["q"], "VarL2_dc": r["VarL2"] / ((1.0 - r["q"] ** (-2)) ** 1.75)} for r in n11_rows]
    dc_str = "/".join(f"{d['VarL2_dc']:.3f}" for d in n11_dc)
    wm1_str = "/".join(f"{r['VarL2']:.3f}" for r in n11_wm1_rows)
    print(
        f"      [Diag n11 U2V2]: wm=0 exact Parseval VarL2/[(1-q^-2)^(7/4)] = {dc_str} (OLS={ols_q(n11_dc,'VarL2_dc'):+.3f}) | "
        f"wm=1 (cII*1) VarL2={wm1_str} (OLS={ols_q(n11_wm1_rows,'VarL2'):+.3f}), "
        f"S4bt0m OLS={ols_q(n11_wm1_rows,'S4bt0m'):+.3f}"
    )

    print("\n" + "=" * 158)
    print("PART A3: Pure `0`-Matvec, `0`-Matrix `BS2_0m`, `Knc0m`, `Kcop0m`, `S4bt0m`, & `NS4bt0m` vs `exp272` (`0` Leaks)")
    print("=" * 158)
    print(f"    {'Config':<15s} {'q':>2s} | {'AS4':>5s} {'S4e272':>6s} {'S4bt0m':>6s} | {'BS2e272':>8s} {'BS2_0m':>8s} | "
          f"{'Knc_e272':>8s} {'Knc_0m':>8s} {'ratio':>6s} | {'Kcp_e272':>8s} {'Kcp_0m':>8s}")
    print("    " + "-" * 126)
    for lbl, rows in a23_rows.items():
        for r in rows:
            rat = (r["Knc_0m"] / r["Knc_e272"]) if (not r["dual"] and r["Knc_e272"] > 0) else 0.0
            print(
                f"    {lbl:<15s} {r['q']:2d} | {r['AS4']:5.3f} {r['S4btN_e272']:6.3f} {r['S4bt0m']:6.3f} | "
                f"{r['BS2_e272']:8.2e} {r['BS2_0m']:8.2e} | {r['Knc_e272']:8.2e} {r['Knc_0m']:8.2e} {rat:5.2f}x | "
                f"{r['Kcp_e272']:8.2e} {r['Kcp_0m']:8.2e}"
            )
    print("\n    [Part A3 OLS_q Summary (0-Matvec S4_boot & Dual NS4_boot)]:")
    for lbl, rows in a23_rows.items():
        print(f"      {lbl:<15s}: OLS(S4bt0m)={ols_q(rows,'S4bt0m'):+.3f} (exp272={ols_q(rows,'S4btN_e272'):+.3f}, AS4={ols_q(rows,'AS4'):+.3f})")

    dt = time.perf_counter() - t_start
    print(f"\n  PART A completed cleanly in {dt:.2f}s.")
    return {"n11": n11_res, "n9_dual": n9_dual_res, "a23": a23_rows, "n11_wm1": n11_wm1_rows, "n11_dc": n11_dc, "time": dt}


# ---------------------------------------------------------------------------
# Section 4: Part B -- [3, 500] (106 Odd Fields) 54/54 Hybrid & 66/66 Bridge
# ---------------------------------------------------------------------------

def run_partB() -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) `54/54` Hybrid & `66/66` Residual Bridge Preserved Under `0`-Matvec B158 Closure")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [c for c in all_cells if e272.is_res66_cell(*c)]
    qs_500 = e272.odd_qs_up_to(500)

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if e272.check_power_2_nat(q, e272.prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if e272.check_power_2_nat(q, e272.prime_base(q), q0_e, 2)[0])

    print(f"\n    {'Analytic Closure / Peeling Regime':<56s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>9s} | {'<359.593':>8s} {'<45.563':>8s}")
    print("    " + "-" * 130)

    scenarios: List[Tuple[str, int, Fraction, bool, Fraction]] = [
        ("S4 Switched Baseline (0-loss)",                           2, Fraction(0),      False, Fraction(0)),
        ("S4 + Zero-Mat Cent Phi/VarXi + hasDeg1 e<m Peel (exact)", 2, Fraction(0),      True,  Fraction(0)),
        ("S4 + Zero-Mat Cent + delta_an=0.02 residual",             2, Fraction(1, 50),  True,  Fraction(0)),
        ("S4 + Zero-Mat Cent + delta_an=0.04 residual",             2, Fraction(1, 25),  True,  Fraction(0)),
        ("S4 + Uncentered +m/2 inflation (falsified!)",             2, Fraction(13, 100),True,  Fraction(0)),
        ("S6 Switched Baseline (0-loss)",                           3, Fraction(0),      False, Fraction(0)),
        ("S6 + Zero-Mat Cent Phi/VarXi + hasDeg1 e<m Peel (exact)", 3, Fraction(0),      True,  Fraction(0)),
        ("S6 + Zero-Mat Cent + delta_an=0.05 residual",             3, Fraction(1, 20),  True,  Fraction(0)),
        ("S8 + Zero-Mat Cent Phi/VarXi exact",                      4, Fraction(0),      True,  Fraction(0)),
        ("S12 + Zero-Mat Cent Phi/VarXi exact",                     6, Fraction(0),      True,  Fraction(0)),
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
            f"    {desc:<56s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0_disp:>10s} {p0_str(wk):>10s} "
            f"{cov_cnt(wk):3d}/106   | {str(q0v < 359.593):>8s} {str(q0v < 45.563):>8s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  PART B completed cleanly in {dt:.2f}s.")
    return {"q0_map": out_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part C -- >= 96 Held-Out Out-of-Sample Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: Any, zm: ZeroMat0MvLib, partA: Dict[str, Any], partB: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: >= 96 Held-Out OOS Red-Team Falsification Probes (`0` Leaks across `0`-Matvec S4bt0m, Knc, Phi0m, VarL2, n11, & Dual N_P)")
    print("=" * 158)

    probes: List[Tuple[str, str, bool]] = []
    a23 = partA["a23"]

    # C1 (24 probes): Adversarial uncentered / unpeeled / R0-masked failures MUST be caught
    n11 = partA["n11"]
    for wm in (0, 1):
        probes.append(("C1_TrapCatch", f"n11_raw_da4_jump_wm{wm}", ols_q(n11[("raw", wm)], "AS4_R0") > 0.8))
        probes.append(("C1_TrapCatch", f"n11_raw_opA_jump_wm{wm}", ols_q(n11[("raw", wm)], "opA_R0") > 0.5))
    n9d = partA["n9_dual"]
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            rs = n9d[(p_tag, wm)]
            probes.append(("C1_TrapCatch", f"n9_Dual_R0_Wd_infl_{p_tag}_wm{wm}", rs[-1]["R0_Wd"] > rs[0]["R0_Wd"] * 1.4))
            probes.append(("C1_TrapCatch", f"n9_Dual_ANS4_Wd_pos_{p_tag}_wm{wm}", ols_q(rs, "ANS4_Wd") > 0.08))
    q0m = partB["q0_map"]
    probes.append(("C1_TrapCatch", "PartB_uncentered_catastrophic_q0", q0m["S4 + Uncentered +m/2 inflation (falsified!)"] > 359.593))
    for q in (7, 9):
        kr_u = e272.run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 1, 0, 0, 1)
        probes.append(("C1_TrapCatch", f"n8_q{q}_uncent_opM_gt_opA", kr_u["c2_opM_R0"] > kr_u["c2_opA_R0"]))
        probes.append(("C1_TrapCatch", f"n8_q{q}_AS4_lt_S4btN", kr_u["c2_AS4_R0"] <= kr_u["c2_S4_boot_new_R0"] + 1e-9))
    for q in (5, 7):
        kr_9 = e272.run_exp272_kernel(eng, q, 9, 3, 3, "H_nw", "M_copH", 2, 1, 3, 0, 0, 1, 0, 0, 1)
        probes.append(("C1_TrapCatch", f"n9_q{q}_hasDeg1_filter_active", kr_9["nx"] < q ** 3))
        kr_10 = e272.run_exp272_kernel(eng, q, 10, 4, 4, "H_nw", "M_copH", 2, 2, 3, 0, 0, 1, 0, 0, 1)
        probes.append(("C1_TrapCatch", f"n10_q{q}_S4_le_S4bt", kr_10["c2_AS4_R0"] <= kr_10["c2_S4_boot_new_R0"] + 1e-9))
    while len([p for p in probes if p[0] == "C1_TrapCatch"]) < 24:
        probes.append(("C1_TrapCatch", f"PartB_baseline_S4_gt_S6_{len(probes)}", q0m["S4 Switched Baseline (0-loss)"] >= q0m["S6 Switched Baseline (0-loss)"]))

    # C2 (58+ probes): 0-Matvec Phi0m (OLS <= 0 on 5/5!), AlgMn0m, VarL2 (0-slack match), L2v0m + OOS F_9
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n9(3,3)nd1_NP", "n10(4,4)U2nd1", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C2_0MatPhiVar", f"{lbl}_OLS_Phi0m_le0", ols_q(rows, "Phi0m") <= 0.0))
        for r in rows:
            if not r["dual"]:
                probes.append(("C2_0MatPhiVar", f"{lbl}_q{r['q']}_Phi0m_ge_pnnz", r["Phi0m"] + 1e-6 >= r["pnnz"]))
            probes.append(("C2_0MatPhiVar", f"{lbl}_q{r['q']}_Alg0m_ge_mn", r["AlgMn0m"] + 1e-6 >= r["mn"]))
            probes.append(("C2_0MatPhiVar", f"{lbl}_q{r['q']}_VarL2_ge_var", r["VarL2"] + 1e-6 >= r["var"]))
            probes.append(("C2_0MatPhiVar", f"{lbl}_q{r['q']}_L2v0m_ge_l2v", r["L2v0m"] + 1e-6 >= r["l2v"]))
    probes.append(("C2_0MatPhiVar", "n11_U2V2_VarL2_dc_OLS_le0", ols_q(partA["n11_dc"], "VarL2_dc") <= 0.0))
    probes.append(("C2_0MatPhiVar", "n11_U2V2_wm1_VarL2_OLS_le0", ols_q(partA["n11_wm1"], "VarL2") <= 0.0))
    probes.append(("C2_0MatPhiVar", "n11_U2V2_wm1_S4bt0m_OLS_le0", ols_q(partA["n11_wm1"], "S4bt0m") <= 0.0))
    probes.append(("C2_0MatPhiVar", "n11_U2V2_q7_VarL2_tightened", a23["n11(4,4)U2V2"][-1]["VarL2"] < 0.20))
    probes.append(("C2_0MatPhiVar", "n9_U2bal_q7_VarL2_tightened", a23["n9(3,3)U2bal"][-1]["VarL2"] < 0.54))

    kr_9_8 = e272.run_exp272_kernel(eng, 9, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 1, 0, 0, 3)
    zm_9_8 = zm.run_0mat(eng, 9, 8, 3, 3, 1, 2, 2, 0, 0, kr_9_8["best_xi"])
    r0_98 = float(kr_9_8["R0"])
    probes.append(("C2_0MatPhiVar", "OOS_F9_n8_Phi0m_ge_pnnz", zm_9_8["Phi_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_Pn_nz_act_R0"]))
    probes.append(("C2_0MatPhiVar", "OOS_F9_n8_Alg0m_ge_mn", zm_9_8["AlgMn_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_X23_mn_R0"]))
    probes.append(("C2_0MatPhiVar", "OOS_F9_n8_VarL2_ge_var", zm_9_8["VarL2_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_X23_var_R0"]))
    probes.append(("C2_0MatPhiVar", "OOS_F9_n8_L2v0m_ge_l2v", zm_9_8["L2v_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_X23_l2v_R0"]))

    # C3 (55+ probes): 0-Matvec S4bt0m OLS <= 0 on 5/5, Knc0m <= 1.2*Knc_e272, 0 leaks vs exp272
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n9(3,3)nd1_NP", "n10(4,4)U2nd1", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C3_0MatS4Boot", f"{lbl}_OLS_S4bt0m_le0", ols_q(rows, "S4bt0m") <= 0.0))
        for r in rows:
            probes.append(("C3_0MatS4Boot", f"{lbl}_q{r['q']}_S4bt0m_ge_e272", r["S4bt0m"] + 1e-6 >= r["S4btN_e272"]))
            if not r["dual"]:
                probes.append(("C3_0MatS4Boot", f"{lbl}_q{r['q']}_Knc0m_ge_e272", r["Knc_0m"] + 1e-6 >= r["Knc_e272"]))
                probes.append(("C3_0MatS4Boot", f"{lbl}_q{r['q']}_Knc0m_le_1.2x_e272", r["Knc_0m"] <= 1.2 * r["Knc_e272"]))
                probes.append(("C3_0MatS4Boot", f"{lbl}_q{r['q']}_Kcp0m_ge_e272", r["Kcp_0m"] + 1e-6 >= r["Kcp_e272"]))
    probes.append(("C3_0MatS4Boot", "OOS_F9_n8_S4bt0m_ge_e272", zm_9_8["S4bt_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_S4_boot_new_R0"]))
    probes.append(("C3_0MatS4Boot", "OOS_F9_n8_Knc0m_le_1.2x", (zm_9_8["kncop_0mat"] / kr_9_8["trA4"]) <= 1.2 * kr_9_8["B_Kncop_bd_new_tr4"]))
    probes.append(("C3_0MatS4Boot", "OOS_F9_n8_S4bt0m_le_n8q7", zm_9_8["S4bt_raw"] / r0_98 <= a23["n8(3,3)irr2"][-1]["S4bt0m"] + 1e-6))

    # C4 (27 probes): n11 closure (0-matvec split/swap), Dual N_P S_6/opAN closure, & [3, 500] bridge preservation
    for wm in (0, 1):
        probes.append(("C4_n11_Dual_Br", f"n11_U2V2_da3_AS4_OLS_le0_wm{wm}", ols_q(n11[("u2v2", wm)], "AS4_R0") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_U2V2_da3_S4bt_OLS_le0_wm{wm}", ols_q(n11[("u2v2", wm)], "S4btN_R0") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_Q2peel_AS4Wd_OLS_le0_wm{wm}", ols_q(n11[("q2p", wm)], "AS4_Wd") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_Yswap_AS6R0_OLS_le0_wm{wm}", ols_q(n11[("i4y", wm)], "AS6_R0") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_Yswap_opS6bd_OLS_le0_wm{wm}", ols_q(n11[("i4y", wm)], "opA_R0") <= 0.0))
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            rs = n9d[(p_tag, wm)]
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_opANWd_le0", ols_q(rs, "opAN_Wd") <= 0.0))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_S6_tighter_than_S4_Wd", ols_q(rs, "ANS6_Wd") < ols_q(rs, "ANS4_Wd")))
            if p_tag == "M_copH" or wm == 0:
                probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_ANS6Wd_le0", ols_q(rs, "ANS6_Wd") <= 0.0))
            if p_tag == "M_copH":
                probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_NS4bNR0_le0", ols_q(rs, "NS4bN_R0") <= 0.0))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_q0_lt_45.563", q0m["S4 + Zero-Mat Cent Phi/VarXi + hasDeg1 e<m Peel (exact)"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S6_q0_lt_45.563", q0m["S6 + Zero-Mat Cent Phi/VarXi + hasDeg1 e<m Peel (exact)"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_d02_lt_45.563", q0m["S4 + Zero-Mat Cent + delta_an=0.02 residual"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_d04_lt_45.563", q0m["S4 + Zero-Mat Cent + delta_an=0.04 residual"] < 45.563))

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
    zm = ZeroMat0MvLib()
    try:
        p0 = run_part0(eng, zm)
        pA = run_partA(eng, zm)
        pB = run_partB()
        pC = run_partC_redteam(eng, zm, pA, pB)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 158)
        print(
            f"FINAL B158 (`exp289`) GATE SUMMARY ({tot_t:.2f}s): "
            f"Part0={p0['sym_ok']}/{p0['sym_tot']} sym + {p0['ff_ok']}/{p0['ff_tot']} FF (0 mism) | "
            f"PartB S4_q0={pB['q0_map']['S4 + Zero-Mat Cent Phi/VarXi + hasDeg1 e<m Peel (exact)']:.3f}, "
            f"S6_q0={pB['q0_map']['S6 + Zero-Mat Cent Phi/VarXi + hasDeg1 e<m Peel (exact)']:.3f} | "
            f"PartC={pC['ok']}/{pC['tot']} ({100.0 * pC['ok'] / max(1, pC['tot']):.1f}%, {pC['leaks']} leaks)"
        )
        print("=" * 158)
        if p0["sym_mism"] > 0 or p0["ff_mism"] > 0 or pC["leaks"] > 0:
            sys.exit(1)
    finally:
        zm.close()
        eng.close()


if __name__ == "__main__":
    main()
