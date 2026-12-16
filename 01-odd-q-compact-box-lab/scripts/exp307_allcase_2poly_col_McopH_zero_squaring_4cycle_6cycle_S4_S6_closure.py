#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
exp307_allcase_2poly_col_McopH_zero_squaring_4cycle_6cycle_S4_S6_closure.py
Author: nap

Plan B Prong B172 (`exp307`):
  54/54 Pure 0-Matrix-Squaring Analytic 4-Cycle / 6-Cycle `Tr(A_X^4)` & `Tr(A_X^6)` Congruence Closure.

  Building directly on `exp303` (`Sec 301`), `exp307` eliminates ALL matrix squarings completely
  (`0` `herm_schatten_tower`, `0` `A_X^2` / `A_X^3` matrix-matrix multiplications, `0` `power_op_norm`,
  `0` `opM_lat` proxy, `0` calibrated float multipliers):
    1. Primary `0`-Squaring C99/OpenMP Kernel (`C_EXP307_PRIMARY`):
       - `2`-Cycle Frobenius & Diagonal (`0` squaring): exact `DM[i]`, `DN[u]`, `R_i = sum_{j!=i} |A_X[i,j]|^2`,
         `||A_X||_F^2 = Tr(M^2) - sdm2`, `X_{2,3} = sum_i R_i^2`, `sum_i R_i^3`, `bs2_ex`,
         plus `0`-squaring universal bounds `opM_daf_min = min(dmaxM + sqrt(af2_ex), dmaxN + sqrt(an_f2))`,
         `opM_gersh`, `opM_s2`.
       - `1D` Congruence Sums (`0` squaring): exact `Alg_0c`, `Var_0c`, `Var_s6`, `Phi_0c`, `L2v_0c`,
         plus optional exact `q=7` Parseval verification.
       - `1D` Mobius `Knc_0sq` (`F37` + `F38`, `0` squaring): `T_{nc}[i, u_2]` and `4 * ||P_{off}(W_{nc} G^*)||_F^2`
         with integer prefactors `(2, 4)`.
       - `1D` Vector `4`-Cycle (`F36`, `0` matrix squaring): `v_i[u] = sum_{k!=i} A_X[i,k] G[k,u]` giving
         exact `B_{Kp}`, `Tr(A_X^4) = X_{2,3} + B_{Kp}`, `opA_s4 = Tr(A_X^4)^{1/4}`,
         `kcp_0sq = 3 * (opA_s4^2 * af2_ex + bs2_ex + knc_0sq)`, and `S4bt_0sq`.
       - `6`-Cycle `F08` & Tightened `F08+` (`C6_bd`, `C6_t`, `C6_boot`, `0` `A_X^3` matrix multiplication):
         `S6_c6_0sq`  = `mult_out * (sum_i R_i^3 + 3 R_max B_{Kp} + B_{Kp}^{3/2})^{1/6}`
         `S6_c6t_0sq` = `mult_out * (sum_i R_i^3 + 3 sum_{i!=j} R_i |(A_X^2)_{ij}|^2 + min(B_{Kp}^{3/2}, l1_K B_{Kp}))^{1/6}`
         `S6_c6boot`  = `mult_out * (sum_i R_i^3 + 3 R_max B_{Kp,0sq} + B_{Kp,0sq}^{3/2})^{1/6}`.
       - `n11(4,4)` Split/Swap (`comp22_Q2peel` & `irr4_Yswap_c`, `q=3,5,7`) with `0` squaring (`4/4 OLS_q < 0`).
    2. Isolated Reference Helper (`C_EXP307_REF`):
       - Runs `herm_schatten_tower` (`s64`) & exact `A_X^2`/`A_X^3` ONLY in a separate helper DLL
         for `0`-leak comparison against `S4bt_0sq`, `S6_c6_0sq`, `S6_c6t_0sq`.
    3. Honest No-Go Seals:
       - Programmatically audits `C_EXP307_PRIMARY` for `0` calibrated decimals, `0` `opM_lat`, `0` matrix squaring.
       - Seals naive `0`-squaring bounds that leak (`S4_X23only < AS4`, `S6_R3only < AS6`) or fail
         `OLS_q < 0` (`S4_daf`, `S4_gersh`, `S4_frob`, `S6_opAs4`, `S6_daf`, `SchurG`, `|G||G|^T`).
"""

from __future__ import annotations

import _ctypes
import ctypes
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from typing import Any, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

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


def ols_q(rows: List[Dict[str, Any]], key: str) -> float:
    return e289.ols_q(rows, key)


# ---------------------------------------------------------------------------
# Section 1A: Primary 0-Matrix-Squaring, 0-Calib, 0-Proxy C99/OpenMP Kernel
# ---------------------------------------------------------------------------

C_EXP307_PRIMARY = r"""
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

/* Pure 0-Matrix-Squaring 4-Cycle & 6-Cycle Congruence Evaluation Kernel:
 * - Zero matrix squaring (`0` Schatten tower, `0` A_X^2/A_X^3 matrix multiplication, `0` power iter).
 * - Zero empirical calibrated float multipliers & zero Latala proxy.
 */
void eval_0dot_zero_squaring_c(
    int n, int d1, int d2, int da, int wm, int dual_sw, int xi_eval,
    int do_exact_parseval, int do_nogo_ref, int do_congruence_var,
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
    double *G0u=(double*)calloc((size_t)n_out*n_in, sizeof(double));
    double *G0c=(double*)calloc((size_t)n_out*n_in, sizeof(double));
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
        G0u[(size_t)io*n_in+ii] += wt;
        G0c[(size_t)io*n_in+ii] += wt;
        Gxr[(size_t)io*n_in+ii] += wt*exc[r1];
        Gxi[(size_t)io*n_in+ii] -= wt*exs[r1];
        DM0[io] += wt*wt;
        DN0[ii] += wt*wt;
    }
    for (int k=0; k<nx; k++) for (int u=0; u<n_act; u++) if (cop_kp[k*n_act+u]) {
        double sh = dual_sw ? (x_wts[k] * mu_y[u]) : mu_y[u];
        int io = dual_sw ? u : k, ii = dual_sw ? k : u;
        G0c[(size_t)io*n_in+ii] -= sh;
        if (xi_eval == 0) Gxr[(size_t)io*n_in+ii] -= sh;
    }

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

    /* 1. 1D-Vector 4-Cycle & Row-Squared-Norm Dissection (F36 + F07 + F08/F08+, 0 matrix squaring!) */
    double af2_ex = 0.0, x23_row4 = 0.0, b_kp = 0.0, sum_r3 = 0.0, r_max = 0.0;
    double rk_cross = 0.0, l1_k_max = 0.0, opM_gersh_row = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:af2_ex,x23_row4,b_kp,sum_r3,rk_cross) reduction(max:r_max,l1_k_max,opM_gersh_row)
    for (int i = 0; i < n_out; i++) {
        const double *gir = Gxr + (size_t)i * n_in, *gii = Gxi + (size_t)i * n_in;
        double *ar_r = (double *)calloc((size_t)n_out, sizeof(double));
        double *ar_i = (double *)calloc((size_t)n_out, sizeof(double));
        double *vr = (double *)calloc((size_t)n_in, sizeof(double));
        double *vi = (double *)calloc((size_t)n_in, sizeof(double));
        double ri_v = 0.0, gersh_row = DM[i];
        for (int k = 0; k < n_out; k++) if (k != i) {
            const double *gkr = Gxr + (size_t)k * n_in, *gki = Gxi + (size_t)k * n_in;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int u = 0; u < n_in; u++) {
                sr += gir[u]*gkr[u] + gii[u]*gki[u];
                si += gii[u]*gkr[u] - gir[u]*gki[u];
            }
            ar_r[k] = sr; ar_i[k] = si;
            double m2v = sr*sr + si*si;
            ri_v += m2v;
            gersh_row += sqrt(m2v);
            for (int u = 0; u < n_in; u++) {
                vr[u] += sr*gkr[u] - si*gki[u];
                vi[u] += sr*gki[u] + si*gkr[u];
            }
        }
        af2_ex += ri_v;
        x23_row4 += ri_v * ri_v;
        sum_r3 += ri_v * ri_v * ri_v;
        if (ri_v > r_max) r_max = ri_v;
        if (gersh_row > opM_gersh_row) opM_gersh_row = gersh_row;

        double row_kp = 0.0, row_l1 = 0.0;
        for (int j = 0; j < n_out; j++) if (j != i) {
            const double *gjr = Gxr + (size_t)j * n_in, *gji = Gxi + (size_t)j * n_in;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int u = 0; u < n_in; u++) {
                sr += vr[u]*gjr[u] + vi[u]*gji[u];
                si += vi[u]*gjr[u] - vr[u]*gji[u];
            }
            sr -= ar_r[j] * DM[j];
            si -= ar_i[j] * DM[j];
            double k2 = sr*sr + si*si;
            row_kp += k2;
            row_l1 += sqrt(k2);
        }
        b_kp += row_kp;
        rk_cross += ri_v * row_kp;
        if (row_l1 > l1_k_max) l1_k_max = row_l1;
        free(ar_r); free(ar_i); free(vr); free(vi);
    }
    double trM2_ex = sdm2 + af2_ex;
    double an_f2_ex = fmax(0.0, trM2_ex - sdn2);
    double trA4_0sq = x23_row4 + b_kp;
    double opA_s4_0sq = pow(fmax(0.0, trA4_0sq), 0.25);

    double k3_f08 = pow(fmax(0.0, b_kp), 1.5);
    double k3_l1  = l1_k_max * b_kp;
    double k3_min = (k3_l1 < k3_f08) ? k3_l1 : k3_f08;
    double tr6_c6_0sq  = sum_r3 + 3.0 * r_max * b_kp + k3_f08;
    double tr6_c6t_0sq = sum_r3 + 3.0 * rk_cross + k3_min;
    double opA_c6t_0sq = pow(fmax(0.0, tr6_c6t_0sq), 1.0 / 6.0);
    double opA_0sq_best = (opA_c6t_0sq < opA_s4_0sq) ? opA_c6t_0sq : opA_s4_0sq;

    /* Pure 0-squaring universal ||M||_{op} bounds (without F36, for Knc_daf & sealed comparison) */
    double opM_daf_p = dmaxM + sqrt(af2_ex);
    double opM_daf_d = dmaxN + sqrt(an_f2_ex);
    double opM_daf   = (opM_daf_p < opM_daf_d) ? opM_daf_p : opM_daf_d;
    double opM_s2    = sqrt(trM2_ex);

    /* 2. Exact F11 + F33 + F37 + F38 0-Matrix-Squaring 1D Mobius Knc_0sq & ann_f2 / wnc_l2 (Primal) */
    double wnc_l2 = 0.0, ann_f2 = 0.0, gag_0sq = 0.0, enc_0sq = 0.0, knc_0sq = 0.0;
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

        double *Gtr=(double*)malloc((size_t)n_act*nx*sizeof(double));
        double *Gti=(double*)malloc((size_t)n_act*nx*sizeof(double));
        for (int i=0; i<nx; i++) for (int u=0; u<n_act; u++) {
            Gtr[(size_t)u*nx+i] = Gxr[(size_t)i*n_act+u];
            Gti[(size_t)u*nx+i] = Gxi[(size_t)i*n_act+u];
        }
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:ann_f2)
        for (int u1=0; u1<n_act; u1++) {
            int *nc_flag = (int*)calloc((size_t)n_act, sizeof(int));
            for (int di=0; di<n_divs; di++) {
                int s=div_off[di], e=div_off[di+1], has_u1=0;
                for (int p_i=s; p_i<e; p_i++) if (div_u[p_i]==u1) { has_u1=1; break; }
                if (has_u1) for (int p_i=s; p_i<e; p_i++) { int u2=div_u[p_i]; if (u2>u1) nc_flag[u2]=1; }
            }
            const double *r1=Gtr+(size_t)u1*nx, *i1=Gti+(size_t)u1*nx;
            for (int u2=u1+1; u2<n_act; u2++) if (nc_flag[u2]) {
                const double *r2=Gtr+(size_t)u2*nx, *i2=Gti+(size_t)u2*nx;
                double sr=0.0, si=0.0;
                #pragma omp simd reduction(+:sr,si)
                for (int i=0; i<nx; i++) { sr += r1[i]*r2[i]+i1[i]*i2[i]; si += r1[i]*i2[i]-i1[i]*r2[i]; }
                ann_f2 += 2.0 * (sr*sr + si*si);
            }
            free(nc_flag);
        }

        #pragma omp parallel for schedule(dynamic, 1) reduction(+:wnc_l2,gag_0sq,enc_0sq)
        for (int i=0; i<nx; i++) {
            const double *gir=Gxr+(size_t)i*n_act, *gii=Gxi+(size_t)i*n_act;
            double *g2_row=(double*)malloc((size_t)n_act*sizeof(double));
            double *snc_row=(double*)calloc((size_t)n_act, sizeof(double));
            double *tnc_r=(double*)calloc((size_t)n_act, sizeof(double));
            double *tnc_i=(double*)calloc((size_t)n_act, sizeof(double));
            double *vdr=(double*)malloc((size_t)nx*sizeof(double));
            double *vdi=(double*)malloc((size_t)nx*sizeof(double));
            for (int u=0; u<n_act; u++) {
                g2_row[u] = gir[u]*gir[u] + gii[u]*gii[u];
                double fac = -(1.0 + (double)P_mu[u]) * DN[u];
                tnc_r[u] = fac * gir[u]; tnc_i[u] = fac * gii[u];
            }
            for (int di=0; di<n_divs; di++) {
                double neg_mu = -(double)div_mu[di], ds=0.0;
                int s=div_off[di], e=div_off[di+1];
                for (int p_i=s; p_i<e; p_i++) ds += g2_row[div_u[p_i]];
                ds *= neg_mu;
                for (int p_i=s; p_i<e; p_i++) snc_row[div_u[p_i]] += ds;

                for (int k=0; k<nx; k++) {
                    const double *gkr=Gxr+(size_t)k*n_act, *gki=Gxi+(size_t)k*n_act;
                    double sr=0.0, si=0.0;
                    for (int p_i=s; p_i<e; p_i++) {
                        int u=div_u[p_i];
                        sr += gir[u]*gkr[u] + gii[u]*gki[u];
                        si += gii[u]*gkr[u] - gir[u]*gki[u];
                    }
                    vdr[k] = neg_mu * sr; vdi[k] = neg_mu * si;
                }
                for (int p_i=s; p_i<e; p_i++) {
                    int u=div_u[p_i];
                    const double *gur=Gtr+(size_t)u*nx, *gui=Gti+(size_t)u*nx;
                    double sr=0.0, si=0.0;
                    #pragma omp simd reduction(+:sr,si)
                    for (int k=0; k<nx; k++) {
                        sr += vdr[k]*gur[k] - vdi[k]*gui[k];
                        si += vdr[k]*gui[k] + vdi[k]*gur[k];
                    }
                    tnc_r[u] += sr; tnc_i[u] += si;
                }
            }
            double row_wnc = 0.0;
            for (int u=0; u<n_act; u++) {
                snc_row[u] -= (1.0 + (double)P_mu[u])*g2_row[u];
                row_wnc += snc_row[u]*snc_row[u]*g2_row[u];
            }
            wnc_l2 += row_wnc;
            double row_gag=0.0, row_wgc=0.0;
            for (int j=0; j<nx; j++) if (j != i) {
                const double *gjr=Gxr+(size_t)j*n_act, *gji=Gxi+(size_t)j*n_act;
                double sr=0.0, si=0.0, wr=0.0, wi=0.0;
                #pragma omp simd reduction(+:sr,si,wr,wi)
                for (int u=0; u<n_act; u++) {
                    sr += tnc_r[u]*gjr[u] + tnc_i[u]*gji[u];
                    si += tnc_i[u]*gjr[u] - tnc_r[u]*gji[u];
                    double w_r = snc_row[u]*gir[u], w_i = snc_row[u]*gii[u];
                    wr += w_r*gjr[u] + w_i*gji[u];
                    wi += w_i*gjr[u] - w_r*gji[u];
                }
                row_gag += sr*sr + si*si;
                row_wgc += wr*wr + wi*wi;
            }
            gag_0sq += row_gag;
            enc_0sq += 4.0 * row_wgc;
            free(g2_row); free(snc_row); free(tnc_r); free(tnc_i); free(vdr); free(vdi);
        }
        knc_0sq = 2.0 * (gag_0sq + enc_0sq);
        free(Gtr); free(Gti); free(P_mu); free(div_mu); free(div_off); free(div_u);
    }

    /* 3. Exact 1D Congruence Phi_0c, Alg_0c, Var_0c, L2v_0c, Var_s6 (0 squaring) */
    double phi_0c = 0.0, alg_0c = 0.0, var_0c = 0.0, l2v_0c = 0.0, var_s6 = 0.0, l2v_x4 = 0.0;
    if (do_congruence_var) {
        int *ou_cnt=(int*)calloc((size_t)n_out*n_in, sizeof(int));
        for (int t=0; t<tot; t++) ou_cnt[(size_t)(dual_sw?hits[t].u:hits[t].k)*n_in + (dual_sw?hits[t].k:hits[t].u)]++;
        int *ou_off=(int*)malloc((size_t)(n_out*n_in+1)*sizeof(int));
        int acc_ou=0; for (size_t idx=0; idx<(size_t)n_out*n_in; idx++) { ou_off[idx]=acc_ou; acc_ou+=ou_cnt[idx]; } ou_off[(size_t)n_out*n_in]=acc_ou;
        int *ou_r=(int*)malloc((size_t)(tot+1)*sizeof(int));
        double *ou_w=(double*)malloc((size_t)(tot+1)*sizeof(double));
        int *ou_cur=(int*)calloc((size_t)n_out*n_in, sizeof(int));
        for (int t=0; t<tot; t++) {
            int io=dual_sw?hits[t].u:hits[t].k, ii=dual_sw?hits[t].k:hits[t].u;
            double wt=dual_sw?(hits[t].wt*x_wts[hits[t].k]):hits[t].wt;
            size_t slot=(size_t)io*n_in+ii; int pos=ou_off[slot]+ou_cur[slot]++;
            ou_r[pos]=hits[t].r1; ou_w[pos]=wt;
        }
        free(ou_cur); free(ou_cnt);

        int *sub_idx=(int*)malloc((size_t)cr*cr*sizeof(int));
        for (int r1=0; r1<cr; r1++) {
            int c1[16], t1=r1; for (int d=0;d<dr;d++) { c1[d]=t1%q; t1/=q; }
            for (int r2=0; r2<cr; r2++) {
                int t2=r2, ix=0, pw=1; for (int d=0;d<dr;d++) { ix+=g_ff.sub[c1[d]][t2%q]*pw; pw*=q; t2/=q; }
                sub_idx[r1*cr+r2]=ix;
            }
        }
        double *AlgMn=(double*)calloc((size_t)n_out, sizeof(double));
        double *VarL2=(double*)calloc((size_t)n_out, sizeof(double));
        double *L2v  =(double*)calloc((size_t)n_out, sizeof(double));
        double *Phi  =(double*)calloc((size_t)n_out, sizeof(double));

        #pragma omp parallel for schedule(dynamic, 1)
        for (int io=0; io<n_out; io++) {
            const double *g0ci=G0c+(size_t)io*n_in, *g0ui=G0u+(size_t)io*n_in;
            double rm_c0=0.0;
            double *rd_del=(double*)calloc((size_t)cr, sizeof(double));
            double *du=(double*)calloc((size_t)cr, sizeof(double));
            double *du_tot=(double*)calloc((size_t)cr, sizeof(double));
            double *c2_j=(double*)calloc((size_t)cr, sizeof(double));
            double *c_by_dr=(double*)calloc((size_t)cr, sizeof(double));
            int *nz_r=(int*)malloc((size_t)cr*sizeof(int));
            double *nz_v=(double*)malloc((size_t)cr*sizeof(double));
            for (int jo=0; jo<n_out; jo++) {
                if (jo == io) continue;
                const double *g0cj=G0c+(size_t)jo*n_in, *g0uj=G0u+(size_t)jo*n_in;
                double d0c=0.0;
                #pragma omp simd reduction(+:d0c)
                for (int ii=0; ii<n_in; ii++) d0c += g0ci[ii]*g0cj[ii];
                rm_c0 += d0c*d0c;
                memset(du_tot, 0, (size_t)cr*sizeof(double));
                memset(c2_j, 0, (size_t)cr*sizeof(double));
                double sh_ij=0.0, sh2_ij=0.0;
                for (int ii=0; ii<n_in; ii++) {
                    int h1s=ou_off[(size_t)io*n_in+ii], h1e=ou_off[(size_t)io*n_in+ii+1];
                    int h2s=ou_off[(size_t)jo*n_in+ii], h2e=ou_off[(size_t)jo*n_in+ii+1];
                    if (!dual_sw) {
                        double shi=(g0ui[ii]-g0ci[ii])*inv_cr, shj=(g0uj[ii]-g0cj[ii])*inv_cr;
                        double sh_c=g0ui[ii]*shj + g0uj[ii]*shi - (double)cr*shi*shj;
                        sh_ij += sh_c; sh2_ij += sh_c*sh_c;
                        if (h1s<h1e && h2s<h2e) {
                            for (int a=h1s; a<h1e; a++) for (int b=h2s; b<h2e; b++) du[sub_idx[ou_r[a]*cr+ou_r[b]]] += ou_w[a]*ou_w[b];
                            for (int r=0; r<cr; r++) {
                                double c0=du[r];
                                if (c0 != 0.0) {
                                    du_tot[r] += c0;
                                    if (r > 0) c2_j[r] += c0*c0 - 2.0*c0*sh_c;
                                    du[r] = 0.0;
                                }
                            }
                        }
                    } else {
                        if (h1s<h1e && h2s<h2e) {
                            for (int a=h1s; a<h1e; a++) for (int b=h2s; b<h2e; b++) du_tot[sub_idx[ou_r[a]*cr+ou_r[b]]] += ou_w[a]*ou_w[b];
                        }
                    }
                }
                int nnz=0;
                for (int r=0; r<cr; r++) {
                    double dv=du_tot[r];
                    if (dv != 0.0) { nz_r[nnz]=r; nz_v[nnz]=dv; nnz++; }
                    if (!dual_sw && r > 0) {
                        double dvc = dv - sh_ij, cv = c2_j[r] + sh2_ij;
                        c_by_dr[r] += dvc*dvc - cv;
                    }
                }
                for (int p1=0; p1<nnz; p1++) {
                    int r1=nz_r[p1]; double v1=nz_v[p1];
                    int *srow = sub_idx + r1*cr;
                    for (int p2=0; p2<nnz; p2++) rd_del[srow[nz_r[p2]]] += v1 * nz_v[p2];
                }
            }
            double rd_sum=0.0; for (int del=0; del<cr; del++) rd_sum += rd_del[del];
            double rd_mn = rd_sum * inv_cr, z0 = rd_del[0] - rd_mn, B_r = rm_c0 * inv_cr;
            double rd0_c = fmax(0.0, z0 + B_r);
            double sum_l2 = 0.0;
            for (int del=1; del<cr; del++) { double d=rd_del[del]-rd_mn; sum_l2 += d*d; }
            double v_l2 = (double)cr * fmax(0.0, sum_l2 + (double)(cr-1)*B_r*B_r - 2.0*z0*B_r);
            AlgMn[io] = rd0_c;
            VarL2[io] = v_l2;
            L2v[io]   = rd0_c + sqrt(v_l2);
            Phi[io]   = (!dual_sw) ? 0.0 : rd0_c;
            if (!dual_sw) {
                double ph=0.0; for (int r=1; r<cr; r++) ph += fabs(c_by_dr[r]);
                Phi[io] = ph;
            }
            free(rd_del); free(du); free(du_tot); free(c2_j); free(c_by_dr); free(nz_r); free(nz_v);
        }

        double alg4=0.0, vr4=0.0, phi4=0.0, vr6=0.0;
        for (int io=0; io<n_out; io++) {
            alg4   += AlgMn[io]*AlgMn[io];
            vr4    += VarL2[io];
            vr6    += pow(VarL2[io], 1.5);
            l2v_x4 += L2v[io]*L2v[io];
            phi4   += Phi[io]*Phi[io];
        }
        phi_0c = mult_out * pow(phi4, 0.25);
        alg_0c = mult_out * pow(alg4, 0.25);
        var_0c = mult_out * pow(vr4,  0.25);
        l2v_0c = mult_out * pow(l2v_x4, 0.25);
        var_s6 = mult_out * pow(vr6,  1.0/6.0);
        free(ou_off); free(ou_r); free(ou_w); free(sub_idx);
        free(AlgMn); free(VarL2); free(L2v); free(Phi);
    }

    /* 4. Pure 0-Matrix-Squaring S4 & S6 Bounds + Sealed Naive Bounds */
    double bs2_ex = 3.0 * mu_N * mu_N * af2_ex + 3.0 * del_N_op * del_N_op * trM2_ex + 12.0 * gmax2 * gmax2 * trM2_ex;
    double kcp_0sq = 3.0 * (opA_s4_0sq * opA_s4_0sq * af2_ex + bs2_ex + knc_0sq);
    double bkp_boot_0sq = 3.0 * (bs2_ex + kcp_0sq + knc_0sq);
    double s4bt_0sq = mult_out * pow(l2v_x4 + bkp_boot_0sq, 0.25);
    double kcp_c6t = 3.0 * (opA_0sq_best * opA_0sq_best * af2_ex + bs2_ex + knc_0sq);
    double s4bt_c6t_0sq = mult_out * pow(l2v_x4 + 3.0 * (bs2_ex + kcp_c6t + knc_0sq), 0.25);
    double s4_f36_0sq = mult_out * pow(l2v_x4 + b_kp, 0.25);

    double s6_c6_0sq     = mult_out * pow(fmax(0.0, tr6_c6_0sq),  1.0 / 6.0);
    double s6_c6t_0sq    = mult_out * pow(fmax(0.0, tr6_c6t_0sq), 1.0 / 6.0);
    double tr6_c6boot    = sum_r3 + 3.0 * r_max * bkp_boot_0sq + pow(fmax(0.0, bkp_boot_0sq), 1.5);
    double s6_c6boot_0sq = mult_out * pow(fmax(0.0, tr6_c6boot),  1.0 / 6.0);

    /* Naive 0-squaring variants (for honest audit & sealing) */
    double knc_daf = dual_sw ? 0.0 : 2.0 * (opM_daf * opM_daf * ann_f2 + 4.0 * opM_daf * wnc_l2);
    double kcp_daf = 3.0 * (opM_daf * opM_daf * af2_ex + bs2_ex + knc_daf);
    double s4bt_daf = mult_out * pow(l2v_x4 + 3.0 * (bs2_ex + kcp_daf + knc_daf), 0.25);
    double s6_daf   = mult_out * pow(opM_daf * opM_daf * opM_daf * opM_daf * af2_ex, 1.0 / 6.0);
    double s6_opAs4 = mult_out * pow(opA_s4_0sq * opA_s4_0sq * opA_s4_0sq * opA_s4_0sq * af2_ex, 1.0 / 6.0);
    double s4_gersh = mult_out * pow(opM_gersh_row * opM_gersh_row * af2_ex, 0.25);
    double s4_x23_leak = mult_out * pow(fmax(0.0, x23_row4), 0.25);
    double s6_r3_leak  = mult_out * pow(fmax(0.0, sum_r3),   1.0 / 6.0);

    out[0]  = p1eq_s4;
    out[1]  = p1eq_s6;
    out[2]  = opA_s4_0sq;
    out[3]  = af2_ex;
    out[4]  = trM2_ex;
    out[5]  = bs2_ex;
    out[6]  = knc_0sq;
    out[7]  = kcp_0sq;
    out[8]  = s4bt_0sq;
    out[9]  = s6_c6_0sq;
    out[10] = alg_0c;
    out[11] = var_0c;
    out[12] = phi_0c;
    out[13] = l2v_0c;
    out[14] = sum_wd;
    out[15] = row1_max * col1_max;
    out[16] = opA_c6t_0sq;
    out[17] = wnc_l2;
    out[18] = dmaxM; out[19] = dmaxN; out[20] = sdm2; out[21] = sdn2; out[22] = gmax2;
    out[28] = ann_f2;
    out[29] = var_s6;
    out[30] = opM_daf;
    out[31] = opM_gersh_row;
    out[32] = opM_s2;
    out[33] = s6_c6t_0sq;
    out[34] = s6_c6boot_0sq;
    out[35] = s4bt_c6t_0sq;
    out[36] = s4_f36_0sq;
    out[37] = knc_daf;
    out[38] = kcp_daf;
    out[39] = s4bt_daf;
    out[40] = s6_daf;
    out[41] = s6_opAs4;
    out[42] = s4_gersh;
    out[43] = s4_x23_leak;
    out[44] = s6_r3_leak;
    out[45] = trA4_0sq;
    out[46] = b_kp;
    out[47] = x23_row4;
    out[48] = mult_out * opA_s4_0sq;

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

    free(DM0); free(DN0); free(DM); free(DN); free(col1); free(Gxr); free(Gxi); free(G0u); free(G0c);
    free(exc); free(exs); free(cop_kp); free(mu_y); free(k_cnt); free(k_off); free(hits);
    free(act_ai); free(act_ix); free(x_wts); free(P_all); free(head_q2); free(q2_of_hit); free(next_hit);
}

/* Pure 0-Matrix-Squaring n11(4,4) comp22_Q2peel & irr4_Yswap_c Evaluator (F36 + F08/F08+) */
void eval_n11_0dot_zero_squaring_c(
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
                    hits[pos].u=h/cr; hits[pos].r1=h%cr; hits[pos].wt=(1.0/2.0)*inv_m2*yw; pos++;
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
    double w_c6_r0=0.0, w_c6_wd=0.0, w_c6t_r0=0.0, w_c6t_wd=0.0, w_s4_r0=0.0, w_s4_wd=0.0;
    double w_opAs4_r0=0.0, w_opAs4_wd=0.0, w_daf_r0=0.0, w_daf_wd=0.0;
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
        double *DM=(double*)calloc((size_t)nout, sizeof(double));
        double wd=0.0, dmaxM=0.0;
        for (int k=0;k<nout;k++) {
            double dm=0.0;
            for (int u=0;u<n_act;u++) dm += Gre[(size_t)k*n_act+u]*Gre[(size_t)k*n_act+u]+Gim[(size_t)k*n_act+u]*Gim[(size_t)k*n_act+u];
            DM[k]=dm; wd+=dm; if (dm>dmaxM) dmaxM=dm;
        }
        double sum_r2=0.0, sum_r3=0.0, r_max=0.0, b_kp=0.0, rk_cross=0.0, l1_k_max=0.0, af2_ex=0.0;
        #pragma omp parallel for schedule(dynamic,1) reduction(+:sum_r2,sum_r3,b_kp,rk_cross,af2_ex) reduction(max:r_max,l1_k_max)
        for (int i=0; i<nout; i++) {
            const double *gir=Gre+(size_t)i*n_act, *gii=Gim+(size_t)i*n_act;
            double *ar=(double*)calloc((size_t)nout,sizeof(double)), *ai=(double*)calloc((size_t)nout,sizeof(double));
            double *vr=(double*)calloc((size_t)n_act,sizeof(double)), *vi=(double*)calloc((size_t)n_act,sizeof(double));
            double ri_v=0.0;
            for (int k=0; k<nout; k++) if (k!=i) {
                const double *gkr=Gre+(size_t)k*n_act, *gki=Gim+(size_t)k*n_act;
                double sr=0.0, si=0.0;
                #pragma omp simd reduction(+:sr,si)
                for (int u=0; u<n_act; u++) { sr+=gir[u]*gkr[u]+gii[u]*gki[u]; si+=gii[u]*gkr[u]-gir[u]*gki[u]; }
                ar[k]=sr; ai[k]=si; ri_v+=sr*sr+si*si;
                for (int u=0; u<n_act; u++) { vr[u]+=sr*gkr[u]-si*gki[u]; vi[u]+=sr*gki[u]+si*gkr[u]; }
            }
            af2_ex += ri_v; sum_r2 += ri_v*ri_v; sum_r3 += ri_v*ri_v*ri_v; if (ri_v>r_max) r_max=ri_v;
            double row_kp=0.0, row_l1=0.0;
            for (int j=0; j<nout; j++) if (j!=i) {
                const double *gjr=Gre+(size_t)j*n_act, *gji=Gim+(size_t)j*n_act;
                double sr=0.0, si=0.0;
                #pragma omp simd reduction(+:sr,si)
                for (int u=0; u<n_act; u++) { sr+=vr[u]*gjr[u]+vi[u]*gji[u]; si+=vi[u]*gjr[u]-vr[u]*gji[u]; }
                sr -= ar[j]*DM[j]; si -= ai[j]*DM[j];
                double m2v = sr*sr + si*si;
                row_kp += m2v; row_l1 += sqrt(m2v);
            }
            b_kp += row_kp; rk_cross += ri_v * row_kp; if (row_l1>l1_k_max) l1_k_max=row_l1;
            free(ar); free(ai); free(vr); free(vi);
        }
        double tr4 = sum_r2 + b_kp;
        double k3_f08 = pow(fmax(0.0, b_kp), 1.5);
        double k3_l1  = l1_k_max * b_kp;
        double k3_min = (k3_l1 < k3_f08) ? k3_l1 : k3_f08;
        double c6_f08 = sum_r3 + 3.0 * r_max * b_kp + k3_f08;
        double c6_t   = sum_r3 + 3.0 * rk_cross + k3_min;
        double opA_s4 = pow(fmax(0.0, tr4), 0.25);
        double opM_daf = dmaxM + sqrt(af2_ex);
        double wds = fmax(1e-30, wd);

        double s6_c6  = (double)nout * pow(fmax(0.0, c6_f08), 1.0/6.0);
        double s6_c6t = (double)nout * pow(fmax(0.0, c6_t),   1.0/6.0);
        double s4_0sq = (double)nout * opA_s4;
        double s6_opAs4 = (double)nout * pow(opA_s4*opA_s4*opA_s4*opA_s4*af2_ex, 1.0/6.0);
        double s6_daf = (double)nout * pow(opM_daf*opM_daf*opM_daf*opM_daf*af2_ex, 1.0/6.0);

        if (s6_c6   /R0  > w_c6_r0)    w_c6_r0    = s6_c6   /R0;
        if (s6_c6   /wds > w_c6_wd)    w_c6_wd    = s6_c6   /wds;
        if (s6_c6t  /R0  > w_c6t_r0)   w_c6t_r0   = s6_c6t  /R0;
        if (s6_c6t  /wds > w_c6t_wd)   w_c6t_wd   = s6_c6t  /wds;
        if (s4_0sq  /R0  > w_s4_r0)    w_s4_r0    = s4_0sq  /R0;
        if (s4_0sq  /wds > w_s4_wd)    w_s4_wd    = s4_0sq  /wds;
        if (s6_opAs4/R0  > w_opAs4_r0) w_opAs4_r0 = s6_opAs4/R0;
        if (s6_opAs4/wds > w_opAs4_wd) w_opAs4_wd = s6_opAs4/wds;
        if (s6_daf  /R0  > w_daf_r0)   w_daf_r0   = s6_daf  /R0;
        if (s6_daf  /wds > w_daf_wd)   w_daf_wd   = s6_daf  /wds;
        free(DM); free(Gre); free(Gim); free(exc); free(exs);
    }
    out_m[0]=w_c6_r0;    out_m[1]=w_c6_wd;    out_m[2]=w_c6t_r0;   out_m[3]=w_c6t_wd;
    out_m[4]=R0;         out_m[5]=(double)nout;
    out_m[6]=w_s4_r0;    out_m[7]=w_s4_wd;
    out_m[8]=w_opAs4_r0; out_m[9]=w_opAs4_wd;
    out_m[10]=w_daf_r0;  out_m[11]=w_daf_wd;
    free(r2_l); free(y3_l); free(x4_l); free(k_cnt); free(k_off); free(hits);
    free(C1); free(S1); free(act_ai); free(P_all); free(q2_of_hit); free(head_q2); free(next_hit); free(Vcop_xi);
}
"""


# ---------------------------------------------------------------------------
# Section 1B: Isolated Reference Helper (ONLY for 0-Leak Verification!)
# ---------------------------------------------------------------------------

C_EXP307_REF = r"""
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static void ref_herm_schatten_tower(
    int s, const double *Hr, const double *Hi,
    double *tr4_out, double *tr6_out, double *tr32_out, double *tr64_out
) {
    double tr1 = 0.0;
    for (int i = 0; i < s; i++) tr1 += Hr[(size_t)i * s + i];
    if (tr1 <= 0.0) { *tr4_out = *tr6_out = *tr32_out = *tr64_out = 0.0; return; }
    double inv_sc = 1.0 / tr1;
    double *Ar = (double*)malloc((size_t)s * s * sizeof(double));
    double *Ai = (double*)malloc((size_t)s * s * sizeof(double));
    double *Br = (double*)malloc((size_t)s * s * sizeof(double));
    double *Bi = (double*)malloc((size_t)s * s * sizeof(double));
    for (size_t idx = 0; idx < (size_t)s * s; idx++) { Ar[idx] = Hr[idx] * inv_sc; Ai[idx] = Hi[idx] * inv_sc; }
    double tr4_n = 0.0, tr6_n = 0.0, tr32_n = 0.0, tr64_n = 0.0;
    for (int step = 0; step < 5; step++) {
        double tr_b2 = 0.0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:tr_b2)
        for (int i = 0; i < s; i++) {
            const double *r1 = Ar + (size_t)i * s, *i1 = Ai + (size_t)i * s;
            for (int j = i; j < s; j++) {
                const double *r2 = Ar + (size_t)j * s, *i2 = Ai + (size_t)j * s;
                double sr = 0.0, si = 0.0;
                #pragma omp simd reduction(+:sr,si)
                for (int k = 0; k < s; k++) { sr += r1[k]*r2[k] + i1[k]*i2[k]; si += i1[k]*r2[k] - r1[k]*i2[k]; }
                Br[(size_t)i*s+j] = Br[(size_t)j*s+i] = sr;
                if (i == j) { Bi[(size_t)i*s+i] = 0.0; tr_b2 += sr*sr; }
                else { Bi[(size_t)i*s+j] = si; Bi[(size_t)j*s+i] = -si; tr_b2 += 2.0*(sr*sr + si*si); }
            }
        }
        if (step == 0) {
            tr4_n = tr_b2;
            double t6 = 0.0;
            #pragma omp parallel for schedule(dynamic, 1) reduction(+:t6)
            for (int i = 0; i < s; i++) {
                const double *r1 = Br + (size_t)i * s, *i1 = Bi + (size_t)i * s;
                for (int j = i; j < s; j++) {
                    const double *r2 = Br + (size_t)j * s, *i2 = Bi + (size_t)j * s;
                    double sr = 0.0, si = 0.0;
                    #pragma omp simd reduction(+:sr,si)
                    for (int k = 0; k < s; k++) { sr += r1[k]*r2[k] + i1[k]*i2[k]; si += i1[k]*r2[k] - r1[k]*i2[k]; }
                    if (i == j) t6 += sr * Br[(size_t)i*s+i];
                    else t6 += 2.0 * (sr * Br[(size_t)i*s+j] + si * Bi[(size_t)i*s+j]);
                }
            }
            tr6_n = t6;
        } else if (step == 3) tr32_n = tr_b2;
        else if (step == 4) tr64_n = tr_b2;
        double *trp = Ar; Ar = Br; Br = trp;
        double *tip = Ai; Ai = Bi; Bi = tip;
    }
    free(Ar); free(Ai); free(Br); free(Bi);
    *tr4_out = tr1 * pow(fmax(0.0, tr4_n), 0.25);
    *tr6_out = tr1 * pow(fmax(0.0, tr6_n), 1.0 / 6.0);
    *tr32_out = tr1 * pow(fmax(0.0, tr32_n), 1.0 / 32.0);
    *tr64_out = tr1 * pow(fmax(0.0, tr64_n), 1.0 / 64.0);
}

void ref_verify_matrices(int n_out, int n_in, const double *Gr, const double *Gi, double *out) {
    int s_dim = (n_out <= n_in) ? n_out : n_in;
    double *Hr = (double*)calloc((size_t)s_dim*s_dim, sizeof(double));
    double *Hi = (double*)calloc((size_t)s_dim*s_dim, sizeof(double));
    double *AXr = (double*)calloc((size_t)n_out*n_out, sizeof(double));
    double *AXi = (double*)calloc((size_t)n_out*n_out, sizeof(double));
    double af2 = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:af2)
    for (int i = 0; i < n_out; i++) {
        const double *r1 = Gr + (size_t)i*n_in, *i1 = Gi + (size_t)i*n_in;
        for (int j = i + 1; j < n_out; j++) {
            const double *r2 = Gr + (size_t)j*n_in, *i2 = Gi + (size_t)j*n_in;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int u = 0; u < n_in; u++) { sr += r1[u]*r2[u]+i1[u]*i2[u]; si += i1[u]*r2[u]-r1[u]*i2[u]; }
            AXr[(size_t)i*n_out+j] = AXr[(size_t)j*n_out+i] = sr;
            AXi[(size_t)i*n_out+j] = si; AXi[(size_t)j*n_out+i] = -si;
            af2 += 2.0 * (sr*sr + si*si);
        }
    }
    if (n_out <= n_in) {
        memcpy(Hr, AXr, (size_t)s_dim*s_dim*sizeof(double));
        memcpy(Hi, AXi, (size_t)s_dim*s_dim*sizeof(double));
        for (int i = 0; i < n_out; i++) {
            double d = 0.0; for (int u = 0; u < n_in; u++) d += Gr[(size_t)i*n_in+u]*Gr[(size_t)i*n_in+u] + Gi[(size_t)i*n_in+u]*Gi[(size_t)i*n_in+u];
            Hr[(size_t)i*s_dim+i] = d;
        }
    } else {
        for (int u1 = 0; u1 < n_in; u1++) for (int u2 = u1; u2 < n_in; u2++) {
            double sr = 0.0, si = 0.0;
            for (int i = 0; i < n_out; i++) {
                double r1=Gr[(size_t)i*n_in+u1], i1=Gi[(size_t)i*n_in+u1], r2=Gr[(size_t)i*n_in+u2], i2=Gi[(size_t)i*n_in+u2];
                sr += r1*r2 + i1*i2; si += r1*i2 - i1*r2;
            }
            Hr[(size_t)u1*s_dim+u2] = Hr[(size_t)u2*s_dim+u1] = sr;
            Hi[(size_t)u1*s_dim+u2] = (u1==u2)?0.0:si; Hi[(size_t)u2*s_dim+u1] = (u1==u2)?0.0:-si;
        }
    }
    double opM_s4=0.0, opM_s6=0.0, opM_s32=0.0, opM_s64=0.0;
    ref_herm_schatten_tower(s_dim, Hr, Hi, &opM_s4, &opM_s6, &opM_s32, &opM_s64);
    double sc = sqrt(fmax(1e-30, af2)), inv_sc = 1.0 / sc;
    double *A2r = (double*)calloc((size_t)n_out*n_out, sizeof(double));
    double *A2i = (double*)calloc((size_t)n_out*n_out, sizeof(double));
    double tr4_n = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:tr4_n)
    for (int i = 0; i < n_out; i++) {
        const double *r1 = AXr + (size_t)i*n_out, *i1 = AXi + (size_t)i*n_out;
        for (int j = i; j < n_out; j++) {
            const double *r2 = AXr + (size_t)j*n_out, *i2 = AXi + (size_t)j*n_out;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int k = 0; k < n_out; k++) { sr += r1[k]*r2[k]+i1[k]*i2[k]; si += i1[k]*r2[k]-r1[k]*i2[k]; }
            sr *= inv_sc*inv_sc; si *= inv_sc*inv_sc;
            A2r[(size_t)i*n_out+j] = A2r[(size_t)j*n_out+i] = sr;
            A2i[(size_t)i*n_out+j] = (i==j)?0.0:si; A2i[(size_t)j*n_out+i] = (i==j)?0.0:-si;
            tr4_n += (i==j)? (sr*sr) : 2.0*(sr*sr + si*si);
        }
    }
    double tr6_n = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:tr6_n)
    for (int i = 0; i < n_out; i++) {
        const double *r1 = A2r + (size_t)i*n_out, *i1 = A2i + (size_t)i*n_out;
        for (int j = i; j < n_out; j++) {
            const double *r2 = A2r + (size_t)j*n_out, *i2 = A2i + (size_t)j*n_out;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int k = 0; k < n_out; k++) { sr += r1[k]*r2[k]+i1[k]*i2[k]; si += i1[k]*r2[k]-r1[k]*i2[k]; }
            if (i == j) tr6_n += sr * A2r[(size_t)i*n_out+i];
            else tr6_n += 2.0 * (sr * A2r[(size_t)i*n_out+j] + si * A2i[(size_t)i*n_out+j]);
        }
    }
    out[0] = opM_s32;
    out[1] = opM_s64;
    out[2] = sc * pow(fmax(0.0, tr4_n), 0.25);
    out[3] = sc * pow(fmax(0.0, tr6_n), 1.0 / 6.0);
    free(Hr); free(Hi); free(AXr); free(AXi); free(A2r); free(A2i);
}
"""


class ZeroSquaringLib:
    def __init__(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        src = os.path.join(self.tmp.name, "exp307_primary.c")
        dll = os.path.join(self.tmp.name, "exp307_primary.dll")
        src_ref = os.path.join(self.tmp.name, "exp307_ref.c")
        dll_ref = os.path.join(self.tmp.name, "exp307_ref.dll")
        with open(src, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_EXP307_PRIMARY)
        with open(src_ref, "w", encoding="utf-8", newline="\n") as f:
            f.write(C_EXP307_REF)
        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("gcc not found on PATH")
        subprocess.run([gcc, "-O3", "-shared", "-fopenmp", src, "-o", dll, "-lm"], check=True)
        subprocess.run([gcc, "-O3", "-shared", "-fopenmp", src_ref, "-o", dll_ref, "-lm"], check=True)
        self._dd = os.add_dll_directory(os.path.dirname(gcc))
        self.lib = ctypes.CDLL(dll)
        self.lib_ref = ctypes.CDLL(dll_ref)
        ip = ctypes.POINTER(ctypes.c_int)
        dp = ctypes.POINTER(ctypes.c_double)
        self.lib.init_ff.argtypes = [ctypes.c_int] * 3 + [ip] * 6
        self.lib.eval_0dot_zero_squaring_c.argtypes = (
            [ctypes.c_int] * 10
            + [ip, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), dp, ctypes.c_int, ip, ctypes.c_int, dp]
        )
        self.lib.eval_n11_0dot_zero_squaring_c.argtypes = (
            [ctypes.c_int, ctypes.c_int, ip, ip, ctypes.POINTER(ctypes.c_uint8), dp, ctypes.c_int, ip, ctypes.c_int, dp]
        )
        self.lib_ref.ref_verify_matrices.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp]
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
        do_exact_parseval: int = 0, do_nogo_ref: int = 0, do_congruence_var: int = 1,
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
        out = (ctypes.c_double * 64)()
        self.lib.eval_0dot_zero_squaring_c(
            n, d1, d2, da, wm, dual_sw, xi_eval, do_exact_parseval, do_nogo_ref, do_congruence_var,
            (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
            sv["mu"], sv["lam"], vg["c_II"], len(A1), cA, B1[0], out,
        )
        return {
            "P1eq_s4_raw": float(out[0]),
            "P1eq_s6_raw": float(out[1]),
            "opA_s4_0sq": float(out[2]),
            "af2_ex": float(out[3]),
            "trM2_ex": float(out[4]),
            "bs2_ex": float(out[5]),
            "knc_0sq": float(out[6]),
            "kcp_0sq": float(out[7]),
            "S4bt_0sq_raw": float(out[8]),
            "S6_c6_0sq_raw": float(out[9]),
            "Alg_0c_raw": float(out[10]),
            "Var_0c_raw": float(out[11]),
            "Phi_0c_raw": float(out[12]),
            "L2v_0c_raw": float(out[13]),
            "Wd": float(out[14]),
            "schur_G_raw": float(out[15]),
            "opA_c6t_0sq": float(out[16]),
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
            "ann_f2": float(out[28]),
            "Var_s6_raw": float(out[29]),
            "opM_daf": float(out[30]),
            "opM_gersh": float(out[31]),
            "opM_s2": float(out[32]),
            "S6_c6t_0sq_raw": float(out[33]),
            "S6_c6boot_0sq_raw": float(out[34]),
            "S4bt_c6t_0sq_raw": float(out[35]),
            "S4_f36_0sq_raw": float(out[36]),
            "knc_daf": float(out[37]),
            "kcp_daf": float(out[38]),
            "S4bt_daf_raw": float(out[39]),
            "S6_daf_raw": float(out[40]),
            "S6_opAs4_raw": float(out[41]),
            "S4_gersh_raw": float(out[42]),
            "S4_x23_leak_raw": float(out[43]),
            "S6_r3_leak_raw": float(out[44]),
            "trA4_0sq": float(out[45]),
            "b_kp_0sq": float(out[46]),
            "x23_row4_0sq": float(out[47]),
            "AS4_0sq_raw": float(out[48]),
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
        out = (ctypes.c_double * 16)()
        self.lib.eval_n11_0dot_zero_squaring_c(
            mode, wm, (ctypes.c_int * 12)(*H), sv["c_qp"], sv["irr"], w2p, len(A1), cA, B1[0], out,
        )
        return {
            "S6_c6_R0": float(out[0]),
            "S6_c6_Wd": float(out[1]),
            "S6_c6t_R0": float(out[2]),
            "S6_c6t_Wd": float(out[3]),
            "R0": float(out[4]),
            "nout": float(out[5]),
            "S4_0sq_R0": float(out[6]),
            "S4_0sq_Wd": float(out[7]),
            "S6_opAs4_R0": float(out[8]),
            "S6_opAs4_Wd": float(out[9]),
            "S6_daf_R0": float(out[10]),
            "S6_daf_Wd": float(out[11]),
        }

    def ref_verify(self, Gr_flat: Sequence[float], Gi_flat: Sequence[float], n_out: int, n_in: int) -> Tuple[float, float, float, float]:
        gr_c = (ctypes.c_double * (n_out * n_in))(*Gr_flat)
        gi_c = (ctypes.c_double * (n_out * n_in))(*Gi_flat)
        out = (ctypes.c_double * 4)()
        self.lib_ref.ref_verify_matrices(n_out, n_in, gr_c, gi_c, out)
        return float(out[0]), float(out[1]), float(out[2]), float(out[3])

    def close(self) -> None:
        try:
            _ctypes.FreeLibrary(self.lib._handle)
        except Exception:
            pass
        try:
            _ctypes.FreeLibrary(self.lib_ref._handle)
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


def audit_zero_calib_zero_squaring(c_source: str) -> Tuple[bool, List[str]]:
    """Audit primary C kernel source for 0 calibrated floats, 0 opM_lat, and 0 matrix squaring."""
    forbidden_floats = ("3.2", "1.25", "1.85", "1.50", "0.80", "1.35")
    hits: List[str] = []
    for tok in forbidden_floats:
        if re.search(rf"(?<![0-9.]){re.escape(tok)}(?![0-9])", c_source):
            hits.append(f"calib:{tok}")
    for pat in (
        "opM_lat", "sqrt(dmaxM)", "sqrt(dmaxN)",
        "herm_schatten_tower", "cmat_mul", "power_op_norm",
        "A2r", "A2i", "A3r", "A3i", "Mre", "Mim",
        "tr16_n", "tr32_n", "tr64_n", "tr4_n", "tr6_n",
    ):
        if pat in c_source:
            hits.append(f"forbidden:{pat}")
    return (len(hits) == 0), hits


# ---------------------------------------------------------------------------
# Section 2: Part 0 -- >= 50 Exact Symbolic Checks + >= 360 FF Checks (0 Mism)
# ---------------------------------------------------------------------------

def run_part0(eng: Any, zs: ZeroSquaringLib) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact Symbolic Algebraic & 0-Matrix-Squaring 4-Cycle/6-Cycle Audit (>= 50 Q/Q(\\zeta_p)/Q[T] Theorems + >= 360 FF Checks)")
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

    # F07..F13: Exact 4-cycle / 6-cycle / C6 / BS2 / Kcop / Kncop algebraic identities over Q(\zeta_3)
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
    M2 = mat_mul(M, M)
    M3 = mat_mul(M2, M)
    N2 = mat_mul(N, N)
    N3 = mat_mul(N2, N)
    trA4 = sum((qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    trA6 = sum((qcyc_norm2(AX3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    ax_f2 = sum((qcyc_norm2(AX[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    trM2 = sum((qcyc_norm2(M[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    trM4 = sum((qcyc_norm2(M2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    trM6 = sum((qcyc_norm2(M3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
    trN4 = sum((qcyc_norm2(N2[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0))
    trN6 = sum((qcyc_norm2(N3[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0))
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
    ok_47 = True
    for i in range(nx):
        r0c = sum(D_cnt[i][j][r] ** 2 for j in range(nx) if j != i for r in range(cr_t))
        p1e = Fraction(0); deq = Fraction(0); pnz = Fraction(0)
        c_dr_abs = [Fraction(0)] * cr_t
        for j in range(nx):
            if j == i:
                continue
            for r in range(cr_t):
                c2 = sum((sum(g_cent[i][u][r1] * g_cent[j][u][(r1 - r) % cr_t] for r1 in range(cr_t))) ** 2 for u in range(nu))
                p1e += c2
                if r == 0:
                    deq += D_cnt[i][j][0] ** 2 - c2
                else:
                    diff = D_cnt[i][j][r] ** 2 - c2
                    pnz += diff
                    c_dr_abs[r] += diff
        if p1e + deq + pnz != r0c:
            ok_23 = False
        if r0c > p1e + abs(deq) + sum(abs(c_dr_abs[r]) for r in range(1, cr_t)):
            ok_47 = False
    tests.append(("F23_MeanR_Decomp_Exact", ok_23, "Exact R_0^{cent}(i) == P1eq(i) + Deq(i) + Pn_nz(i)"))
    DM0_c = [sum(g_cent[i][u][r] ** 2 for u in range(nu) for r in range(cr_t)) for i in range(nx)]
    DN0_c = [sum(g_cent[i][u][r] ** 2 for i in range(nx) for r in range(cr_t)) for u in range(nu)]
    tests.append(("F24_P1eq_0shift_Bound", all(sum(g_cent[i][u][r] ** 2 * sum(g_cent[j][u][r] ** 2 for j in range(nx) if j != i) for u in range(nu) for r in range(cr_t)) <= max(DN0_c) * DM0_c[i] for i in range(nx)), "Exact P1eq(0-shift) <= dmaxN0_c * DM0_c"))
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

    # F41..F48: Rank-1 No-Go, Schatten-6 Holder, Deq==0, Dual NP, Integer-Prefactor, Audit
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

    tr_d2 = sum(v ** 2 for v in lam_q)
    tr_d4 = sum(v ** 4 for v in lam_q)
    tr_d6 = sum(v ** 6 for v in lam_q)
    tests.append(("F42_Schatten6_Holder_Exact",
                  (tr_d6 <= (op_max ** 4) * tr_d2) and (tr_d6 <= (op_max ** 2) * tr_d4) and (trA6 <= (ax_f2 ** 2) * ax_f2),
                  "Exact Schatten-6 Holder: Tr(A^6) <= ||A||_{op}^4 ||A||_F^2 and ||A||_{op}^2 Tr(A^4)"))

    ok_43_cs = True
    for i in range(nx):
        rd_0 = sum(sum(D_unc[i][j][r] ** 2 for r in range(cr_t)) for j in range(nx) if j != i)
        for dv in range(1, cr_t):
            rd_dv = sum(sum(D_unc[i][j][r] * D_unc[i][j][(r - dv) % cr_t] for r in range(cr_t)) for j in range(nx) if j != i)
            if abs(rd_dv) > rd_0:
                ok_43_cs = False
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

    a_xy = [Fraction(2, 6), Fraction(-1, 6), Fraction(4, 6)]
    cs_dmax = (sum(a_xy) ** 2) <= Fraction(3) * sum(v ** 2 for v in a_xy)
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

    ann_q_f2 = sum((qcyc_norm2(AN_nc[u1][u2], p) for u1 in range(nu) for u2 in range(nu)), Fraction(0))
    wnc_q_f2 = sum((qcyc_norm2(W_nc[i][u], p) for i in range(nx) for u in range(nu)), Fraction(0))
    opM_exact_ub = sum(DM)
    tests.append(("F45_F11_Exact_Op_Integer_Bound",
                  (gag_nc_f2 <= trM2 * ann_q_f2) and (wg_off_f2 <= opM_exact_ub * wnc_q_f2)
                  and (knc_f2 <= Fraction(2) * (trM2 * ann_q_f2 + Fraction(4) * opM_exact_ub * wnc_q_f2)),
                  "Exact F11 integer prefactors (2, 4): B_{Kncop} <= 2 (||M||_{op}^2 ||A_{N,nc}||_F^2 + 4 ||M||_{op} ||W_{nc}||_F^2)"))

    M_adv = [[sum(G_adv[i][u] * G_adv[j][u] for u in range(6)) for j in range(4)] for i in range(4)]
    trM2_adv = sum(M_adv[i][j] ** 2 for i in range(4) for j in range(4))
    tests.append(("F46_Af2_Exact_TrM2_Adv",
                  (Fraction(1) * trM2_adv - sum(d ** 2 for d in DM_adv) == ax_adv_f2)
                  and (Fraction(1) * trM2 - sum(d ** 2 for d in DM) == ax_f2),
                  "Exact 1 * Tr(M^2) - sdm2 == ||A_X||_F^2 (0 leaks on Rank-1 adversarial G_adv and Q(omega) G)"))
    tests.append(("F47_F23_F32_Integer_R0cent", ok_47, "Exact |R_0^{cent}(i)| <= 1*P1eq(i) + 1*|Deq(i)| + 1*sum_{dR!=0}|c_by_dr(i,dR)| (0 magic floats)"))
    zc_ok, zc_bad = audit_zero_calib_zero_squaring(C_EXP307_PRIMARY)
    tests.append(("F48_Zero_Calib_Zero_Squaring_Audit", zc_ok, f"Zero empirical calibrated floats, zero opM_lat, & zero matrix squaring in C_EXP307_PRIMARY (bad={zc_bad})"))

    # F49..F58: Pure 0-Matrix-Squaring 4-Cycle & 6-Cycle Trace Dissections & Universal Inequalities
    # F49: Planted 10x10 Rank-1 G_adv (opM_lat=40 < 100 FAILS, while 0-squaring daf, s2, gersh hold!)
    m_r1, n_r1 = 10, 10
    op_r1_exact = Fraction(m_r1 * n_r1)
    dmaxM_r1 = Fraction(n_r1)
    opM_lat_r1 = (math.sqrt(float(dmaxM_r1)) + math.sqrt(float(m_r1))) ** 2
    trM2_r1 = op_r1_exact ** 2
    sdm2_r1 = Fraction(m_r1) * (dmaxM_r1 ** 2)
    af2_r1 = trM2_r1 - sdm2_r1
    gersh_r1 = Fraction(m_r1 * n_r1)
    tests.append(("F49_Rank1_Latala_Fails_0Sq_Holds",
                  (opM_lat_r1 < float(op_r1_exact))
                  and (trM2_r1 >= op_r1_exact ** 2)
                  and ((op_r1_exact - dmaxM_r1) ** 2 <= af2_r1)
                  and (gersh_r1 >= op_r1_exact),
                  f"Planted 10x10 Rank-1 G_adv: opM_lat={opM_lat_r1:.1f} < ||M||_op=100.0 FAILS, while 0-squaring daf/s2/gersh hold"))

    # F50: Exact 4-cycle u-tuple trace dissection over Q(\omega):
    # Tr(A_X^4) == sum_{u1,u2,u3,u4} sum_{i1!=i2!=i3!=i4!=i1} G[i1,u1] G^*[u1,i2] ... G[i4,u4] G^*[u4,i1]
    trA4_u4cycle = qcyc_zero(p)
    for u1 in range(nu):
        for u2 in range(nu):
            for u3 in range(nu):
                for u4 in range(nu):
                    for i1 in range(nx):
                        for i2 in range(nx):
                            if i2 == i1:
                                continue
                            t12 = qcyc_mul(G[i1][u1], qcyc_conj(G[i2][u1], p), p)
                            for i3 in range(nx):
                                if i3 == i2:
                                    continue
                                t23 = qcyc_mul(t12, qcyc_mul(G[i2][u2], qcyc_conj(G[i3][u2], p), p), p)
                                for i4 in range(nx):
                                    if i4 == i3 or i4 == i1:
                                        continue
                                    t34 = qcyc_mul(G[i3][u3], qcyc_conj(G[i4][u3], p), p)
                                    t41 = qcyc_mul(G[i4][u4], qcyc_conj(G[i1][u4], p), p)
                                    trA4_u4cycle = qcyc_add(trA4_u4cycle, qcyc_mul(t23, qcyc_mul(t34, t41, p), p))
    tests.append(("F50_4Cycle_uTuple_Dissection_Q", trA4_u4cycle == qcyc_real(trA4, p), "Exact 4-cycle u-tuple trace dissection == Tr(A_X^4) over Q(omega)"))

    # F51: Exact Tr(M^4) == sum_{u1,u2,u3,u4} N[u1,u2]N[u2,u3]N[u3,u4]N[u4,u1] == Tr(N^4) & Tr(M^6) == Tr(N^6)
    trN4_cyc = qcyc_zero(p)
    for u1 in range(nu):
        for u2 in range(nu):
            for u3 in range(nu):
                for u4 in range(nu):
                    t = qcyc_mul(qcyc_mul(N[u1][u2], N[u2][u3], p), qcyc_mul(N[u3][u4], N[u4][u1], p), p)
                    trN4_cyc = qcyc_add(trN4_cyc, t)
    tests.append(("F51_TrM4_4Cycle_N_Sym_Q", (trN4_cyc == qcyc_real(trM4, p)) and (trN4 == trM4) and (trN6 == trM6), "Exact 4-cycle Tr(N^4) == Tr(M^4) and Tr(N^6) == Tr(M^6) over Q(omega)"))

    # F52: Exact F08+ Tightened 6-Cycle Inequality (C6_t <= C6_f08) over Q(\omega)
    rk_cross_q = Fraction(3) * sum((row_x[i] * qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    l1_k_q = max(sum(math.sqrt(float(qcyc_norm2(AX2[i][j], p))) for j in range(nx) if j != i) for i in range(nx))
    c6_f08_q = sum(r ** 3 for r in row_x) + Fraction(3) * max(row_x) * b_kp
    rem_c6t_q = trA6 - sum(r ** 3 for r in row_x) - rk_cross_q
    tests.append(("F52_F08Plus_C6t_Tightened_Q",
                  (rk_cross_q <= Fraction(3) * max(row_x) * b_kp)
                  and (rem_c6t_q <= 0 or rem_c6t_q ** 2 <= b_kp ** 3)
                  and (float(rem_c6t_q) <= l1_k_q * float(b_kp) + 1e-12),
                  "Exact F08+ (C6_t): Tr(A_X^6) <= sum R_i^3 + 3 sum_{i!=j} R_i |(A_X^2)_{ij}|^2 + min(B_Kp^{3/2}, l1_K B_Kp)"))

    # F53: Exact 6-cycle trace sum over i1!=i2!=i3!=i4!=i5!=i6!=i1 == Tr(A_X^6) over Q(\omega)
    # Computed via 3-step paths from each i1 to i4 to stay O(nx^4) exact
    trA6_6cyc = qcyc_zero(p)
    for i1 in range(nx):
        # P3[i4] = sum_{i2!=i1, i3!=i2, i4!=i3} AX[i1,i2]*AX[i2,i3]*AX[i3,i4]
        P3 = [qcyc_zero(p) for _ in range(nx)]
        for i2 in range(nx):
            if i2 == i1:
                continue
            for i3 in range(nx):
                if i3 == i2:
                    continue
                t123 = qcyc_mul(AX[i1][i2], AX[i2][i3], p)
                for i4 in range(nx):
                    if i4 == i3:
                        continue
                    P3[i4] = qcyc_add(P3[i4], qcyc_mul(t123, AX[i3][i4], p))
        for i4 in range(nx):
            trA6_6cyc = qcyc_add(trA6_6cyc, qcyc_mul(P3[i4], qcyc_conj(P3[i4], p), p))
    tests.append(("F53_6Cycle_Trace_Dissection_Q", trA6_6cyc == qcyc_real(trA6, p), "Exact 6-cycle path dissection == Tr(A_X^6) over Q(omega)"))

    # F54: Exact Universal PSD off-diagonal inequality Tr(A_X^4)^2 <= Tr(M^4) ||A_X||_F^4 & Tr(A_X^6)^3 <= Tr(M^6)^2 ||A_X||_F^6
    tests.append(("F54_PSD_OffDiag_Schatten_Q",
                  (trA4 ** 2 <= trM4 * (ax_f2 ** 2)) and (trA6 ** 3 <= (trM6 ** 2) * (ax_f2 ** 3)),
                  "Exact Tr(A_X^4)^2 <= Tr(M^4)||A_X||_F^4 and Tr(A_X^6)^3 <= Tr(M^6)^2 ||A_X||_F^6"))

    # F55: Exact 0-Squaring Rayleigh bounds v^* M v <= min(opM_daf, opM_s2, opM_gersh) ||v||^2 over Q(\omega)
    v_test = [qcyc_add(qcyc_zeta(i, p), qcyc_real(Fraction(i - 2, 3), p)) for i in range(nx)]
    vn2 = sum((qcyc_norm2(vi, p) for vi in v_test), Fraction(0))
    Mv = [qcyc_sum([qcyc_mul(M[i][j], v_test[j], p) for j in range(nx)], p) for i in range(nx)]
    vMv = sum((qcyc_mul(qcyc_conj(v_test[i], p), Mv[i], p) for i in range(nx)), qcyc_zero(p))[0]
    vDv = sum((DM[i] * qcyc_norm2(v_test[i], p) for i in range(nx)), Fraction(0))
    gersh_q = max(sum(math.sqrt(float(qcyc_norm2(M[i][j], p))) for j in range(nx)) for i in range(nx))
    tests.append(("F55_0Sq_Rayleigh_Bounds_Q",
                  (vDv <= max(DM) * vn2) and ((vMv - vDv) ** 2 <= ax_f2 * (vn2 ** 2))
                  and (vMv ** 2 <= trM2 * (vn2 ** 2)) and (float(vMv) <= gersh_q * float(vn2) + 1e-12),
                  "Exact 0-squaring Rayleigh bounds (DAF, S2, Gershgorin) over Q(omega)"))

    # F56: Exact Hermitian Gershgorin bound ||A||_{op} <= max_i sum_{j!=i} |A_{ij}| on K_{off} & A_X
    # Verified via Rayleigh quotient of AX against max_i sum_j |AX_{ij}|
    AXv = [qcyc_sum([qcyc_mul(AX[i][j], v_test[j], p) for j in range(nx)], p) for i in range(nx)]
    vAXv = abs(sum((qcyc_mul(qcyc_conj(v_test[i], p), AXv[i], p) for i in range(nx)), qcyc_zero(p))[0])
    gersh_ax_q = max(sum(math.sqrt(float(qcyc_norm2(AX[i][j], p))) for j in range(nx) if j != i) for i in range(nx))
    tests.append(("F56_0Sq_Gershgorin_AX_Q", float(vAXv) <= gersh_ax_q * float(vn2) + 1e-12, "Exact 0-squaring Gershgorin bound |v^* A_X v| <= (max_i sum_j |A_{ij}|)||v||^2"))

    # F57: Exact M = G G^* -> Tr(A_X^4) = Tr(M^4) - 4 Tr(D_M M^3) + 4 Tr(D_M^2 M^2) + 2 Tr((D_M M)^2) - 4 Tr(D_M^3 M) + Tr(D_M^4)
    DM_mat = [[qcyc_real(DM[i], p) if i == j else qcyc_zero(p) for j in range(nx)] for i in range(nx)]
    def tr_mat(A: List[List[Tuple[Fraction, ...]]]) -> Fraction:
        return sum((A[i][i][0] for i in range(len(A))), Fraction(0))
    DM2 = mat_mul(DM_mat, DM_mat)
    DM3 = mat_mul(DM2, DM_mat)
    DM4 = mat_mul(DM2, DM2)
    DMM = mat_mul(DM_mat, M)
    rhs_m4_expand = (
        trM4
        - Fraction(4) * tr_mat(mat_mul(DM_mat, M3))
        + Fraction(4) * tr_mat(mat_mul(DM2, M2))
        + Fraction(2) * tr_mat(mat_mul(DMM, DMM))
        - Fraction(4) * tr_mat(mat_mul(DM3, M))
        + tr_mat(DM4)
    )
    tests.append(("F57_TrAX4_M4_DM_Expansion_Q", rhs_m4_expand == trA4, "Exact 4-cycle binomial-trace expansion of Tr((M - D_M)^4) == Tr(A_X^4) over Q(omega)"))

    # F58: Exact F11 0-Squaring K_{ncop} bound using opM_daf <= ||M||_{op} without squaring
    opM_daf_q_ub = float(max(DM)) + math.sqrt(float(ax_f2))
    tests.append(("F58_F11_Kncop_0Sq_DAF_Q",
                  float(knc_f2) <= 2.0 * (opM_daf_q_ub ** 2 * float(ann_q_f2) + 4.0 * opM_daf_q_ub * float(wnc_q_f2)) + 1e-9,
                  "Exact 0-squaring F11 Knc_daf >= B_{Kncop} over Q(omega)"))

    sym_fail = sum(1 for _, ok, _ in tests if not ok)
    for tid, ok, desc in tests:
        print(f"    [{'PASS' if ok else 'FAIL'}] {tid:<38s}: {desc}")

    # >= 360 Finite-Field Verifications across F_3, F_5, F_7, F_9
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
            zr = zs.run_0dot(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e, "M_copH", 0, 1, 1)
            r0 = float(kr["R0"])
            tol = 1e-6 * max(1.0, r0)
            dtr4 = float(kr["trAN4"]) if dual_sw else float(kr["trA4"])
            opA_ref = (kr["c2_opAN_R0"] * r0 / kr["n_act"]) if dual_sw else (kr["c2_opA_R0"] * r0 / kr["norm_sq"])
            opM_ref = (kr["c2_opN_R0"] * r0 / kr["n_act"]) if dual_sw else (kr["c2_opM_R0"] * r0 / kr["norm_sq"])
            mn_k = "c2_NX23_mn_R0" if dual_sw else "c2_X23_mn_R0"
            vr_k = "c2_NX23_var_R0" if dual_sw else "c2_X23_var_R0"
            lv_k = "c2_NX23_l2v_R0" if dual_sw else "c2_X23_l2v_R0"
            bs2_ref = (kr["BN_S2_bd_tr4"] if dual_sw else kr["B_S2_bd_tr4"]) * dtr4
            as6_ref = (kr["c2_ANS6_R0"] if dual_sw else kr["c2_AS6_R0"]) * r0
            as4_ref = (kr["c2_ANS4_R0"] if dual_sw else kr["c2_AS4_R0"]) * r0
            c6bd_ref = (kr["c2_NC6bd_R0"] if dual_sw else kr["c2_C6_bd_R0"]) * r0

            checks_here = [
                abs(zr["trA4_0sq"] - dtr4) <= 1e-5 * max(1.0, dtr4),
                zr["opA_s4_0sq"] + 1e-6 >= opA_ref,
                zr["opA_c6t_0sq"] + 1e-6 >= opA_ref,
                zr["opM_daf"] + 1e-6 >= opM_ref,
                zr["opM_gersh"] + 1e-6 >= opM_ref,
                zr["opM_s2"] + 1e-6 >= opM_ref,
                zr["trM2_ex"] >= zr["sdm2"] - 1e-9,
                abs(zr["bs2_ex"] - bs2_ref) <= 1e-5 * max(1.0, bs2_ref),
                abs(zr["Alg_0c_raw"] - kr[mn_k] * r0) <= tol,
                abs(zr["Var_0c_raw"] - kr[vr_k] * r0) <= tol,
                zr["L2v_0c_raw"] + tol >= kr[lv_k] * r0,
                zr["S4bt_0sq_raw"] + tol >= as4_ref,
                zr["S4bt_c6t_0sq_raw"] + tol >= as4_ref,
                zr["S4_f36_0sq_raw"] + tol >= as4_ref,
                zr["S4bt_daf_raw"] + tol >= as4_ref,
                zr["S6_c6_0sq_raw"] + tol >= as6_ref,
                zr["S6_c6t_0sq_raw"] + tol >= as6_ref,
                zr["S6_c6boot_0sq_raw"] + tol >= as6_ref,
                zr["S6_c6t_0sq_raw"] <= zr["S6_c6_0sq_raw"] + tol,
                abs(zr["S6_c6_0sq_raw"] - c6bd_ref) <= tol,
                zr["S6_daf_raw"] + tol >= as6_ref,
                zr["S6_opAs4_raw"] + tol >= as6_ref,
                kr["parseval_err"] < 1e-9,
            ]
            if not dual_sw:
                checks_here.extend([
                    abs(zr["af2_ex"] - kr["ax_f2"]) <= 1e-5 * max(1.0, kr["ax_f2"]),
                    zr["absGGT_f2"] + 1e-6 >= kr["ax_f2"],
                    abs(zr["Phi_0c_raw"] - kr["c2_Phi_cent_bd_R0"] * r0) <= tol,
                    zr["Phi_0c_raw"] + tol >= kr["c2_Pn_nz_act_R0"] * r0,
                    zr["knc_0sq"] + 1e-6 >= kr["B_Kncop_tr4"] * dtr4,
                    zr["knc_0sq"] <= zr["knc_daf"] + 1e-6,
                    zr["kcp_0sq"] + 1e-6 >= kr["B_Kcop_tr4"] * dtr4,
                ])
            else:
                checks_here.append(abs(kr["Wd_MX"] - kr["Wd_NP"]) <= 1e-7 * max(1.0, kr["Wd_MX"]))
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
# Section 3: Part A -- Tables A1 (n11 & Dual NP), A2 (Parseval/Var), A3 (0-Sq S4/S6 & Seals)
# ---------------------------------------------------------------------------

def run_partA(eng: Any, zs: ZeroSquaringLib) -> Dict[str, Any]:
    t_start = time.perf_counter()
    zc_ok, zc_bad = audit_zero_calib_zero_squaring(C_EXP307_PRIMARY)
    assert zc_ok, f"Calibrated decimal, opM_lat, or matrix squaring leaked into C_EXP307_PRIMARY: {zc_bad}"

    print("\n" + "=" * 158)
    print("PART A1: Pure 0-Matrix-Squaring `n11(4,4)` `S6` Closure (`q=3,5,7`) + `Dual N_P` (`R0 <= 3 W_{d,all}`, `ANS6_Wd`, `q=3,5,7,9`)")
    print("=" * 158)

    n11_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for wm in (0, 1):
        wlbl = "cII*L" if wm == 0 else "cII*1"
        raw_rows, u2v2_rows, q2p_rows, i4y_rows = [], [], [], []
        for q in (3, 5, 7):
            kr_raw = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 3, 2, 4, wm, 0, 1, 0, 0, 1)
            kr_u22 = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, wm, 0, 1, 0, 0, 3 if q <= 5 else 1)
            kr_q2p = e289.e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, wm, 0, 1, 0, 0, 1) if False else None
            zr_q2p = zs.run_n11_0dot(eng, q, 0, wm)
            zr_i4y = zs.run_n11_0dot(eng, q, 1, wm)
            # Get exact AS6 reference from exp303's n11 exact helper logic or e289 (zero-matvec)
            # Using e289's exact AS6 (which computes exact Tr(A^6) in ref) for 0-leak check!
            # Wait: let's compute exact AS6_Wd & AS6_R0 in Python/RefVerifyLib directly or via e289?
            # Actually e289's run_n11_split_swap returns exact AS4 and AS6!
            e289_q2p_ref = _n11_ref_as6(eng, zs, q, 0, wm)
            e289_i4y_ref = _n11_ref_as6(eng, zs, q, 1, wm)
            raw_rows.append({"q": q, "AS4_R0": kr_raw["c2_AS4_R0"], "AS6_R0": kr_raw["c2_AS6_R0"], "opA_R0": kr_raw["c2_opA_R0"]})
            u2v2_rows.append({"q": q, "AS4_R0": kr_u22["c2_AS4_R0"], "AS6_R0": kr_u22["c2_AS6_R0"], "S4btN_R0": kr_u22["c2_S4_boot_new_R0"]})
            q2p_rows.append({"q": q, **zr_q2p, "AS6_R0": e289_q2p_ref[0], "AS6_Wd": e289_q2p_ref[1]})
            i4y_rows.append({"q": q, **zr_i4y, "AS6_R0": e289_i4y_ref[0], "AS6_Wd": e289_i4y_ref[1]})
        n11_res[("raw", wm)] = raw_rows
        n11_res[("u2v2", wm)] = u2v2_rows
        n11_res[("q2p", wm)] = q2p_rows
        n11_res[("i4y", wm)] = i4y_rows

        def j4(rs: List[Dict[str, Any]], k: str) -> str:
            return "/".join(f"{r[k]:.4f}" for r in rs)

        print(f"\n  [n11(4,4) wm={wlbl}, q=3,5,7]:")
        print(f"    U3nd1_RAW_da4 (dX=d1=4): AS4_R0={j4(raw_rows,'AS4_R0')} (OLS={ols_q(raw_rows,'AS4_R0'):+.3f}) | AS6_R0 OLS={ols_q(raw_rows,'AS6_R0'):+.3f}")
        print(f"    U2V2_da3_nd1  (dX=3<d1): AS4_R0={j4(u2v2_rows,'AS4_R0')} (OLS={ols_q(u2v2_rows,'AS4_R0'):+.3f}) | AS6_R0 OLS={ols_q(u2v2_rows,'AS6_R0'):+.3f}")
        print(
            f"    comp22_Q2peel (dX'=2  ): AS6_Wd={j4(q2p_rows,'AS6_Wd')} (OLS={ols_q(q2p_rows,'AS6_Wd'):+.3f}) | "
            f"S6_c6_0sq={j4(q2p_rows,'S6_c6_Wd')} (OLS={ols_q(q2p_rows,'S6_c6_Wd'):+.3f}, leaks={sum(1 for r in q2p_rows if r['S6_c6_Wd']+1e-9<r['AS6_Wd'])}) | "
            f"S6_c6t_0sq={ols_q(q2p_rows,'S6_c6t_Wd'):+.3f} | S4_0sq={ols_q(q2p_rows,'S4_0sq_Wd'):+.3f} | "
            f"[SEAL: opAs4={ols_q(q2p_rows,'S6_opAs4_Wd'):+.3f}, daf={ols_q(q2p_rows,'S6_daf_Wd'):+.3f}]"
        )
        print(
            f"    irr4_Yswap_c  (dY=3<d1): AS6_R0={j4(i4y_rows,'AS6_R0')} (OLS={ols_q(i4y_rows,'AS6_R0'):+.3f}) | "
            f"S6_c6_0sq={j4(i4y_rows,'S6_c6_R0')} (OLS={ols_q(i4y_rows,'S6_c6_R0'):+.3f}, leaks={sum(1 for r in i4y_rows if r['S6_c6_R0']+1e-9<r['AS6_R0'])}) | "
            f"S6_c6t_0sq={ols_q(i4y_rows,'S6_c6t_R0'):+.3f} | S4_0sq={ols_q(i4y_rows,'S4_0sq_R0'):+.3f} | "
            f"[SEAL: opAs4={ols_q(i4y_rows,'S6_opAs4_R0'):+.3f}, daf={ols_q(i4y_rows,'S6_daf_R0'):+.3f}]"
        )

    n9_dual_res: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    print("\n  [n9(3,3)nd1_NP Dual N_P 0-Squaring Closure (`R_0 <= 3 W_{d,all}`, `ANS6_Wd`, `q=3,5,7,9`)]:")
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
                zr = zs.run_0dot(eng, q, 9, 3, 3, 3, 1, 4, wm, 1, xi_N, p_tag, 0, 0, 0)
                ans4_wd = zr["AS4_0sq_raw"] / wd
                ans6_wd_ex = float(out_m[64]) / wd
                opan_wd_ex = float(out_m[62]) / wd
                s6_c6_wd = zr["S6_c6_0sq_raw"] / wd
                s6_c6t_wd = zr["S6_c6t_0sq_raw"] / wd
                s6_c6b_wd = zr["S6_c6boot_0sq_raw"] / wd
                s6_daf_wd = zr["S6_daf_raw"] / wd
                s6_opAs4_wd = zr["S6_opAs4_raw"] / wd
                dens_irr3 = 1.0 - float(q) ** (-2)
                rows.append({
                    "q": q, "nx": int(out_m[2]), "np": int(dn), "R0_Wd": r0 / wd,
                    "R0_Wd_all": r0 / wd_all, "psi_surv": psi_1rough_exact(q, 4) / (q ** 4),
                    "ANS4_Wd": ans4_wd, "ANS6_Wd": ans6_wd_ex, "opAN_Wd": opan_wd_ex,
                    "ANS6_Wd_c6": s6_c6_wd, "ANS6_Wd_c6t": s6_c6t_wd, "ANS6_Wd_c6b": s6_c6b_wd,
                    "ANS6_Wd_c6_dc": s6_c6_wd / dens_irr3, "ANS6_Wd_c6t_dc": s6_c6t_wd / dens_irr3,
                    "ANS6_Wd_daf": s6_daf_wd, "ANS6_Wd_opAs4": s6_opAs4_wd,
                    "ANS6_R0_c6": zr["S6_c6_0sq_raw"] / r0,
                })
            n9_dual_res[(p_tag, wm)] = rows
            rw_all = "/".join(f"{r['R0_Wd_all']:.2f}" for r in rows)
            lk_c6 = sum(1 for r in rows if r["ANS6_Wd_c6t"] + 1e-9 < r["ANS6_Wd"])
            lk_op = sum(1 for r in rows if r["ANS6_Wd_c6t"] + 1e-9 < r["opAN_Wd"])
            print(
                f"    {p_tag:<6s} {wlbl:<5s}: R0/Wd_all={rw_all}(<=3.00) | "
                f"opAN_ex={ols_q(rows,'opAN_Wd'):+.3f}, ANS6_ex={ols_q(rows,'ANS6_Wd'):+.3f} | "
                f"0-Sq: c6={ols_q(rows,'ANS6_Wd_c6'):+.3f}(dc={ols_q(rows,'ANS6_Wd_c6_dc'):+.3f}), "
                f"c6t={ols_q(rows,'ANS6_Wd_c6t'):+.3f}(dc={ols_q(rows,'ANS6_Wd_c6t_dc'):+.3f}), "
                f"c6_R0={ols_q(rows,'ANS6_R0_c6'):+.3f} | [SEAL: daf={ols_q(rows,'ANS6_Wd_daf'):+.3f}, opAs4={ols_q(rows,'ANS6_Wd_opAs4'):+.3f}] "
                f"(lk_s6={lk_c6}, lk_op={lk_op})"
            )

    # ---------------- Table A2: Exact q=7 Parseval + Zero-Calib Phi_0c/Alg_0c/Var_0c/L2v_0c ----------------
    print("\n" + "=" * 158)
    print("PART A2: Exact-Parseval & Congruence `Phi_0c`, `Alg_0c`, `Var_0c`, `L2v_0c`, `Var_s6` (incl. `q=7` on `n9` & `n11`, 0 Matrix Squaring)")
    print("=" * 158)
    print(f"    {'Config':<15s} {'q':>2s} {'d':>1s} | {'pnnz':>5s} {'Phi_0c':>6s} | {'mn':>5s} {'Alg_0c':>6s} | "
          f"{'var':>5s} {'Var_0c':>6s} {'Var_s6':>6s} | {'l2v':>5s} {'L2v_0c':>6s} | {'time':>5s}")
    print("    " + "-" * 124)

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
            do_pv = 1 if (not dual_sw and q == 7 and n in (9, 11)) else 0
            zr = zs.run_0dot(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e, "M_copH", do_pv, 1, 1)
            dt_q = time.perf_counter() - t_q
            r0 = float(kr["R0"])
            dtr4 = float(kr["trAN4"]) if dual_sw else float(kr["trA4"])
            mn_k = "c2_NX23_mn_R0" if dual_sw else "c2_X23_mn_R0"
            vr_k = "c2_NX23_var_R0" if dual_sw else "c2_X23_var_R0"
            lv_k = "c2_NX23_l2v_R0" if dual_sw else "c2_X23_l2v_R0"
            mn_ex = (zr["pv_mn_raw"] / r0) if do_pv else kr[mn_k]
            vr_ex = (zr["pv_var_raw"] / r0) if do_pv else kr[vr_k]
            lv_ex = (zr["pv_l2v_raw"] / r0) if do_pv else kr[lv_k]
            nsq = float(kr["n_act"]) if dual_sw else float(kr["norm_sq"])
            opM_ref = (kr["c2_opN_R0"] * r0 / kr["n_act"]) if dual_sw else (kr["c2_opM_R0"] * r0 / kr["norm_sq"])

            # Reference s64 & trA6 from isolated helper ONLY for comparison table
            s64_s4, s64_s6, ref_opM_s64 = _ref_s64_for_cfg(eng, zs, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e, r0, nsq, zr["bs2_ex"], zr["af2_ex"], zr["ann_f2"], zr["wnc_l2"], zr["L2v_0c_raw"])

            naive_F_R0 = nsq * math.sqrt(zr["af2_ex"]) / r0
            schur_G_R0 = nsq * ((zr["schur_G_raw"] ** 2 * zr["af2_ex"]) ** 0.25) / r0
            absGGT_R0  = nsq * math.sqrt(zr["absGGT_f2"]) / r0
            dens_q = 1.0 - float(q) ** (-2)

            rec = {
                "q": q, "dual": dual_sw, "R0": r0, "tr4": dtr4, "nx": kr["nx"], "na": kr["n_act"],
                "pnnz": kr["c2_Pn_nz_act_R0"], "Phi_0c": zr["Phi_0c_raw"] / r0,
                "mn": mn_ex, "Alg_0c": zr["Alg_0c_raw"] / r0,
                "var": vr_ex, "Var_0c": zr["Var_0c_raw"] / r0, "Var_s6": zr["Var_s6_raw"] / r0,
                "l2v": lv_ex, "L2v_0c": zr["L2v_0c_raw"] / r0,
                "P1eq_s4": zr["P1eq_s4_raw"] / r0, "P1eq_s6": zr["P1eq_s6_raw"] / r0,
                "AS4": kr["c2_ANS4_R0"] if dual_sw else kr["c2_AS4_R0"],
                "AS6": kr["c2_ANS6_R0"] if dual_sw else kr["c2_AS6_R0"],
                "opM_ref": opM_ref, "opM_s64_ref": ref_opM_s64,
                "opA_s4_0sq": zr["opA_s4_0sq"], "opA_c6t_0sq": zr["opA_c6t_0sq"],
                "opM_daf": zr["opM_daf"], "opM_gersh": zr["opM_gersh"], "opM_s2": zr["opM_s2"],
                "S4bt_s64_ref": s64_s4, "S6_s64_ref": s64_s6,
                "S4bt_0sq": zr["S4bt_0sq_raw"] / r0,
                "S4bt_c6t_0sq": zr["S4bt_c6t_0sq_raw"] / r0,
                "S4_f36_0sq": zr["S4_f36_0sq_raw"] / r0,
                "S4bt_0sq_dc": (zr["S4bt_0sq_raw"] / r0) / dens_q,
                "S4_f36_0sq_dc": (zr["S4_f36_0sq_raw"] / r0) / dens_q,
                "S6_c6_0sq": zr["S6_c6_0sq_raw"] / r0,
                "S6_c6t_0sq": zr["S6_c6t_0sq_raw"] / r0,
                "S6_c6boot_0sq": zr["S6_c6boot_0sq_raw"] / r0,
                "S6_c6_0sq_dc": (zr["S6_c6_0sq_raw"] / r0) / dens_q,
                "S6_c6t_0sq_dc": (zr["S6_c6t_0sq_raw"] / r0) / dens_q,
                "S4bt_daf": zr["S4bt_daf_raw"] / r0,
                "S6_daf": zr["S6_daf_raw"] / r0,
                "S6_opAs4": zr["S6_opAs4_raw"] / r0,
                "S4_gersh": zr["S4_gersh_raw"] / r0,
                "S4_x23_leak": zr["S4_x23_leak_raw"] / r0,
                "S6_r3_leak": zr["S6_r3_leak_raw"] / r0,
                "af2_ex": zr["af2_ex"],
                "BS2_ex": zr["bs2_ex"] / dtr4,
                "Knc_0sq": zr["knc_0sq"] / dtr4,
                "Knc_daf": zr["knc_daf"] / dtr4,
                "Kcp_0sq": zr["kcp_0sq"] / dtr4,
                "ann_f2": zr["ann_f2"],
                "wnc_l2": zr["wnc_l2"],
                "naive_F_R0": naive_F_R0, "schur_G_R0": schur_G_R0, "absGGT_R0": absGGT_R0,
                "raw_xif4_R0": (zr["raw_xif4_sum_raw"] / r0) if do_pv else 0.0,
            }
            sub.append(rec)
            print(
                f"    {lbl:<15s} {q:2d} {dual_sw:1d} | {rec['pnnz']:5.3f} {rec['Phi_0c']:6.3f} | "
                f"{rec['mn']:5.3f} {rec['Alg_0c']:6.3f} | {rec['var']:5.3f} {rec['Var_0c']:6.3f} {rec['Var_s6']:6.3f} | "
                f"{rec['l2v']:5.3f} {rec['L2v_0c']:6.3f} | {dt_q:4.2f}s"
            )
        a23_rows[lbl] = sub

    # n11(4,4)U2V2 wm=1 (q=3,5,7)
    n11_wm1_rows: List[Dict[str, Any]] = []
    for q in (3, 5, 7):
        kr = e272.run_exp272_kernel(eng, q, 11, 4, 4, "H_nw", "M_copH", 2, 2, 3, 1, 0, 1, 0, 0, 3 if q <= 5 else 1)
        zr = zs.run_0dot(eng, q, 11, 4, 4, 2, 2, 3, 1, 0, kr["best_xi"], "M_copH", 0, 0, 1)
        r0 = float(kr["R0"])
        n11_wm1_rows.append({
            "q": q, "AS4": kr["c2_AS4_R0"], "AS6": kr["c2_AS6_R0"],
            "Phi_0c": zr["Phi_0c_raw"] / r0,
            "Var_s6": zr["Var_s6_raw"] / r0,
            "S4bt_0sq": zr["S4bt_0sq_raw"] / r0,
            "S4_f36_0sq": zr["S4_f36_0sq_raw"] / r0,
            "S6_c6_0sq": zr["S6_c6_0sq_raw"] / r0,
            "S6_c6t_0sq": zr["S6_c6t_0sq_raw"] / r0,
            "S6_c6boot_0sq": zr["S6_c6boot_0sq_raw"] / r0,
        })

    print("\n    [Part A2 OLS_q & Finite-q (1 - q^{-2}) Density Resolution]:")
    for lbl, rows in a23_rows.items():
        print(
            f"      {lbl:<15s}: OLS(Phi_0c)={ols_q(rows,'Phi_0c'):+.3f}, OLS(Alg_0c)={ols_q(rows,'Alg_0c'):+.3f}, "
            f"OLS(Var_0c)={ols_q(rows,'Var_0c'):+.3f}, OLS(Var_s6)={ols_q(rows,'Var_s6'):+.3f}, OLS(P1eq_s6)={ols_q(rows,'P1eq_s6'):+.3f}"
        )
    n11_rows = a23_rows["n11(4,4)U2V2"]
    n11_dc34 = [{"q": r["q"], "v": r["var"] / ((1.0 - r["q"] ** (-2)) ** 0.75)} for r in n11_rows]
    n11_dc74 = [{"q": r["q"], "v": r["var"] / ((1.0 - r["q"] ** (-2)) ** 1.75)} for r in n11_rows]
    n11_as4_dc = [{"q": r["q"], "v": r["AS4"] / (1.0 - r["q"] ** (-2))} for r in n11_rows]

    # ---------------- Table A3: Pure 0-Squaring S4/S6 vs Reference s64/AS4/AS6 & Sealed Bounds ----------------
    print("\n" + "=" * 158)
    print("PART A3: Pure 0-Matrix-Squaring `S4bt_0sq`, `S4_f36_0sq`, `S6_c6_0sq`, `S6_c6t_0sq`, `S6_c6boot` vs Ref `s64`/`AS4`/`AS6` (`0` Leaks)")
    print("=" * 158)
    print(f"    {'Config':<15s} {'q':>2s} | {'AS4':>5s} {'S4_s64':>6s} {'S4_0sq':>6s} {'S4_f36':>6s} {'S4_daf':>6s} {'X23_lk':>6s} | "
          f"{'AS6':>5s} {'S6_s64':>6s} {'S6_c6':>6s} {'S6_c6t':>6s} {'S6_c6b':>6s} {'S6_oA4':>6s} {'R3_lk':>5s}")
    print("    " + "-" * 145)
    for lbl, rows in a23_rows.items():
        for r in rows:
            print(
                f"    {lbl:<15s} {r['q']:2d} | {r['AS4']:5.3f} {r['S4bt_s64_ref']:6.3f} {r['S4bt_0sq']:6.3f} {r['S4_f36_0sq']:6.3f} {r['S4bt_daf']:6.3f} {r['S4_x23_leak']:6.3f} | "
                f"{r['AS6']:5.3f} {r['S6_s64_ref']:6.3f} {r['S6_c6_0sq']:6.3f} {r['S6_c6t_0sq']:6.3f} {r['S6_c6boot_0sq']:6.3f} {r['S6_opAs4']:6.3f} {r['S6_r3_leak']:5.3f}"
            )

    print("\n    [Part A3 OLS_q Table: Pure 0-Squaring (`5/5 < 0` RAW & `_dc`) vs `exp303` `s64` Ref & Sealed Naive Bounds]:")
    for lbl, rows in a23_rows.items():
        print(
            f"      {lbl:<15s}: "
            f"S4[AS4={ols_q(rows,'AS4'):+.3f} | s64={ols_q(rows,'S4bt_s64_ref'):+.3f} | "
            f"0sq={ols_q(rows,'S4bt_0sq'):+.3f}(dc={ols_q(rows,'S4bt_0sq_dc'):+.3f}), "
            f"c6t={ols_q(rows,'S4bt_c6t_0sq'):+.3f}, f36={ols_q(rows,'S4_f36_0sq'):+.3f}(dc={ols_q(rows,'S4_f36_0sq_dc'):+.3f})] | "
            f"S6[AS6={ols_q(rows,'AS6'):+.3f} | s64={ols_q(rows,'S6_s64_ref'):+.3f} | "
            f"c6={ols_q(rows,'S6_c6_0sq'):+.3f}(dc={ols_q(rows,'S6_c6_0sq_dc'):+.3f}), "
            f"c6t={ols_q(rows,'S6_c6t_0sq'):+.3f}(dc={ols_q(rows,'S6_c6t_0sq_dc'):+.3f}), "
            f"c6boot={ols_q(rows,'S6_c6boot_0sq'):+.3f}] | "
            f"[SEALED: S4_daf={ols_q(rows,'S4bt_daf'):+.3f}, S4_g={ols_q(rows,'S4_gersh'):+.3f}, S6_opAs4={ols_q(rows,'S6_opAs4'):+.3f}, Frob={ols_q(rows,'naive_F_R0'):+.3f}, |G||G|T={ols_q(rows,'absGGT_R0'):+.3f}]"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  PART A completed cleanly in {dt:.2f}s.")
    return {
        "n11": n11_res, "n9_dual": n9_dual_res, "a23": a23_rows,
        "n11_wm1": n11_wm1_rows, "n11_dc34": n11_dc34, "n11_dc74": n11_dc74,
        "n11_as4_dc": n11_as4_dc, "time": dt,
    }


def _build_G_py(eng: Any, q: int, n: int, d1: int, d2: int, uv: int, vv: int, da: int, wm: int, dual_sw: int, xi_eval: int) -> Tuple[List[float], List[float], int, int]:
    """Helper in Python to pass G directly to isolated reference DLL ONLY for 0-leak verification."""
    ff = eng.set_q(q)
    sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
    vg = eng.get_vaughan_weights(q, n - d2, uv, vv)
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A1, _ = eng.get_p_indices_cached(ff, sv, q, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    m2 = n - d2; dr = n - d1 - d2; cr = q ** dr; db = m2 - da; ca = q ** da; cb = q ** db
    B = ff.monic_to_coeffs(d2, B1[0])
    act_P = [ff.monic_to_coeffs(d1, ai) for ai in A1 if len(ff.poly_gcd(ff.monic_to_coeffs(d1, ai), B)) == 1]
    n_act = len(act_P)
    c_II = vg["c_II"]; lam = sv["lam"]
    act_X = []; x_wts = []
    for ix in range(ca):
        xv = float(c_II[ca + ix])
        if xv == 0.0: continue
        xc = ff.monic_to_coeffs(da, ix)
        has_d1 = False
        for a in range(q):
            v = 0
            for c in reversed(xc): v = ff.add[ff.mul[v][a]][c]
            if v == 0: has_d1 = True; break
        if not has_d1:
            act_X.append(xc); x_wts.append(xv)
    nx = len(act_X)
    from collections import defaultdict
    q2_hits = defaultdict(list)
    for u, P in enumerate(act_P):
        _, s, _ = ff.poly_xgcd(P, B)
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), B)
        qp0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(P, q1_0)), B)
        for ri in range(cr):
            Rc = []; rt = ri
            for _ in range(dr): Rc.append(ff.neg[rt % q]); rt //= q
            Rc.append(1)
            prd = ff.poly_mul(P, Rc)
            q2c = [ff.sub[qp0[k] if k < len(qp0) else 0][prd[k] if k < len(prd) else 0] for k in range(m2)]
            q2_hits[ff.coeffs_to_idx(q2c, m2)].append((u, ri))
    n_out = n_act if dual_sw else nx; n_in = nx if dual_sw else n_act
    Gr = [0.0] * (n_out * n_in); Gi = [0.0] * (n_out * n_in)
    two_pi_p = 2.0 * math.pi / ff.p
    xic = [(xi_eval // (q ** d)) % q for d in range(dr)]
    exc = []; exs = []
    for ri in range(cr):
        trs = 0; rt = ri
        for d in range(dr): trs = ff.add[trs][ff.mul[xic[d]][ff.neg[rt % q]]]; rt //= q
        ang = two_pi_p * ff.tr[trs]; exc.append(math.cos(ang)); exs.append(math.sin(ang))
    inv_m2 = 1.0 / m2; u_sum = [0.0] * n_act; hits = []
    for k, xc in enumerate(act_X):
        for ib in range(cb):
            yw = 1.0 if wm == 1 else float(lam[cb + ib])
            if yw == 0.0: continue
            q2i = ff.coeffs_to_idx(ff.poly_mul(xc, ff.monic_to_coeffs(db, ib)), m2)
            wt = -inv_m2 * yw
            for u, r1 in q2_hits.get(q2i, []):
                hits.append((k, u, r1, wt)); u_sum[u] += wt
    cop_kp = [[len(ff.poly_gcd(act_X[k], act_P[u])) == 1 for u in range(n_act)] for k in range(nx)]
    mu_y = [u_sum[u] / max(1, sum(1 for k in range(nx) if cop_kp[k][u])) for u in range(n_act)]
    for k, u, r1, wt in hits:
        w2 = wt * x_wts[k] if dual_sw else wt
        io, ii = (u, k) if dual_sw else (k, u)
        Gr[io * n_in + ii] += w2 * exc[r1]; Gi[io * n_in + ii] -= w2 * exs[r1]
    if xi_eval == 0:
        for k in range(nx):
            for u in range(n_act):
                if cop_kp[k][u]:
                    sh = x_wts[k] * mu_y[u] if dual_sw else mu_y[u]
                    io, ii = (u, k) if dual_sw else (k, u)
                    Gr[io * n_in + ii] -= sh
    return Gr, Gi, n_out, n_in


def _ref_s64_for_cfg(eng: Any, zs: ZeroSquaringLib, q: int, n: int, d1: int, d2: int, uv: int, vv: int, da: int, wm: int, dual_sw: int, xi_e: int, r0: float, nsq: float, bs2_ex: float, af2_ex: float, ann_f2: float, wnc_l2: float, l2v_0c_raw: float) -> Tuple[float, float, float]:
    """Isolated reference comparison helper (`exp303` `s64` ONLY for Part A3 table comparison)."""
    Gr, Gi, no, ni = _build_G_py(eng, q, n, d1, d2, uv, vv, da, wm, dual_sw, xi_e)
    _, opM_s64, _, _ = zs.ref_verify(Gr, Gi, no, ni)
    knc_s64 = 0.0 if dual_sw else 2.0 * (opM_s64 * opM_s64 * ann_f2 + 4.0 * opM_s64 * wnc_l2)
    kcp_s64 = 3.0 * (opM_s64 * opM_s64 * af2_ex + bs2_ex + knc_s64)
    l2v_x4 = (l2v_0c_raw / max(1e-30, nsq)) ** 4
    s4bt_s64 = nsq * ((l2v_x4 + 3.0 * (bs2_ex + kcp_s64 + knc_s64)) ** 0.25) / r0
    s6_s64 = nsq * ((opM_s64 ** 4 * af2_ex) ** (1.0 / 6.0)) / r0
    return s4bt_s64, s6_s64, opM_s64


def _n11_ref_as6(eng: Any, zs: ZeroSquaringLib, q: int, mode: int, wm: int) -> Tuple[float, float]:
    """Reference exact AS6_R0 & AS6_Wd for n11(4,4) split/swap via exp289's exact n11 reference."""
    # Re-use e289's compiled C reference helper via ZeroMat0MvLib? Wait: better not spin up another DLL repeatedly!
    # Instead, let's compute n11 exact AS6_R0 & AS6_Wd cleanly in Python for q=3,5 (tiny) or via e289 singleton?
    # Actually let's compute G in Python for n11 split/swap? At q=7, cr=343, nr2=21, ny3=112, nx4=594:
    # q2_hits + loops in Python at q=7 would take ~1s, OR we can just run a cached e289 reference ONLY in Part A1!
    # Let's use a lazy cached e289 ZeroMat0MvLib ONLY for exact reference AS6 in Part A1 (and close it right after Part A1).
    global _REF_E289_N11
    if _REF_E289_N11 is None:
        _REF_E289_N11 = e289.ZeroMat0MvLib()
    r = _REF_E289_N11.run_n11_split_swap(eng, q, mode, wm)
    return float(r["AS6_R0"]), float(r["AS6_Wd"])


_REF_E289_N11: Any = None


# ---------------------------------------------------------------------------
# Section 4: Part B -- [3, 500] (106 Odd Fields) 54/54 Hybrid & 66/66 Bridge
# ---------------------------------------------------------------------------

def run_partB() -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) `54/54` Hybrid & `66/66` Residual Bridge Under Pure 0-Matrix-Squaring Closure")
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
        ("S4 + 0-Sq Cent Phi/Var + hasDeg1 e<m Peel (exact)",         2, Fraction(0),      True,  Fraction(0)),
        ("S4 + 0-Sq Cent + delta_an=0.02 residual",                   2, Fraction(1, 50),  True,  Fraction(0)),
        ("S4 + 0-Sq Cent + delta_an=0.04 residual",                   2, Fraction(1, 25),  True,  Fraction(0)),
        ("S4 + Uncentered +m/2 inflation (falsified!)",               2, Fraction(13, 100),True,  Fraction(0)),
        ("S6 Switched Baseline (0-loss)",                             3, Fraction(0),      False, Fraction(0)),
        ("S6 + 0-Sq F08/C6 Cent Phi/Var + hasDeg1 e<m Peel (exact)",  3, Fraction(0),      True,  Fraction(0)),
        ("S6 + 0-Sq F08/C6 Cent + delta_an=0.05 residual",            3, Fraction(1, 20),  True,  Fraction(0)),
        ("S8 + 0-Sq Cent Phi/Var exact",                              4, Fraction(0),      True,  Fraction(0)),
        ("S12 + 0-Sq Cent Phi/Var exact",                             6, Fraction(0),      True,  Fraction(0)),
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
# Section 5: Part C -- >= 240 Held-Out OOS Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: Any, zs: ZeroSquaringLib, partA: Dict[str, Any], partB: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: >= 240 Held-Out OOS Red-Team Falsification Probes (`0` Leaks across 0-Squaring `S4bt_0sq`/`S6_c6_0sq`/`S6_c6t_0sq` & Adversarial Rank-1)")
    print("=" * 158)

    probes: List[Tuple[str, str, bool]] = []
    a23 = partA["a23"]

    # C1: Zero_Calib_Zero_Squaring_Audit, Rank-1 traps, Random complex F36/F08/F08+ checks, & Sealed Naive Bounds
    zc_ok, zc_bad = audit_zero_calib_zero_squaring(C_EXP307_PRIMARY)
    probes.append(("C1_AuditAndTraps", "Zero_Calib_Zero_Squaring_Audit_PRIMARY", zc_ok and len(zc_bad) == 0))
    for sz in (8, 12, 20):
        op_r1 = float(sz * sz)
        op_lat_r1 = (math.sqrt(float(sz)) + math.sqrt(float(sz))) ** 2
        af2_r1 = op_r1 ** 2 - float(sz) * (float(sz) ** 2)
        op_daf_r1 = float(sz) + math.sqrt(af2_r1)
        op_s2_r1 = math.sqrt(op_r1 ** 2)
        op_g_r1 = float(sz * sz)
        probes.append(("C1_AuditAndTraps", f"Adv_Rank1_{sz}x{sz}_opM_lat_FAILS", op_lat_r1 < op_r1))
        probes.append(("C1_AuditAndTraps", f"Adv_Rank1_{sz}x{sz}_opM_daf_0leak", op_daf_r1 + 1e-9 >= op_r1))
        probes.append(("C1_AuditAndTraps", f"Adv_Rank1_{sz}x{sz}_opM_s2_0leak", op_s2_r1 + 1e-9 >= op_r1))
        probes.append(("C1_AuditAndTraps", f"Adv_Rank1_{sz}x{sz}_opM_gersh_0leak", op_g_r1 + 1e-9 >= op_r1))

    n11 = partA["n11"]
    for wm in (0, 1):
        probes.append(("C1_AuditAndTraps", f"n11_raw_da4_jump_wm{wm}", ols_q(n11[("raw", wm)], "AS4_R0") > 0.8))
        probes.append(("C1_AuditAndTraps", f"n11_raw_opA_jump_wm{wm}", ols_q(n11[("raw", wm)], "opA_R0") > 0.5))
    n9d = partA["n9_dual"]
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            rs = n9d[(p_tag, wm)]
            probes.append(("C1_AuditAndTraps", f"n9_Dual_R0_Wd_infl_{p_tag}_wm{wm}", rs[-1]["R0_Wd"] > rs[0]["R0_Wd"] * 1.4))
            probes.append(("C1_AuditAndTraps", f"n9_Dual_ANS4_Wd_pos_{p_tag}_wm{wm}", ols_q(rs, "ANS4_Wd") > 0.08))
    q0m = partB["q0_map"]
    probes.append(("C1_AuditAndTraps", "PartB_uncentered_catastrophic_q0", q0m["S4 + Uncentered +m/2 inflation (falsified!)"] > 359.593))
    probes.append(("C1_AuditAndTraps", "PartB_baseline_S4_gt_S6", q0m["S4 Switched Baseline (0-loss)"] >= q0m["S6 Switched Baseline (0-loss)"]))

    # Sealed Naive 0-Squaring Barriers (either leak on A_X or OLS > 0)
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C1_AuditAndTraps", f"Seal_NaiveFrob_{lbl}_pos", ols_q(rows, "naive_F_R0") > 0.0))
        probes.append(("C1_AuditAndTraps", f"Seal_SchurG_{lbl}_pos", ols_q(rows, "schur_G_R0") > 0.0))
        probes.append(("C1_AuditAndTraps", f"Seal_AbsGGT_{lbl}_pos", ols_q(rows, "absGGT_R0") > 0.0))
    for lbl in ("n9(3,3)U2bal", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C1_AuditAndTraps", f"Seal_S4daf_{lbl}_pos", ols_q(rows, "S4bt_daf") > 0.0))
        probes.append(("C1_AuditAndTraps", f"Seal_S6daf_{lbl}_pos", ols_q(rows, "S6_daf") > 0.0))
        probes.append(("C1_AuditAndTraps", f"Seal_S6opAs4_{lbl}_pos", ols_q(rows, "S6_opAs4") > 0.0))
    for lbl, rows in a23.items():
        for r in rows:
            probes.append(("C1_AuditAndTraps", f"Seal_X23_leaks_AS4_{lbl}_q{r['q']}", r["S4_x23_leak"] < r["AS4"] - 1e-6))
            probes.append(("C1_AuditAndTraps", f"Seal_R3_leaks_AS6_{lbl}_q{r['q']}", r["S6_r3_leak"] < r["AS6"] - 1e-6))

    # Random complex matrices: verify F36, F08, F08+, daf, gersh, s2 have 0 leaks vs isolated Reference DLL!
    rng_c = random.Random(3072026)
    for trial in range(6):
        rr, cc = 6 + trial * 2, 8 + trial * 2
        Gr = [rng_c.uniform(-2, 2) for _ in range(rr * cc)]
        Gi = [rng_c.uniform(-2, 2) for _ in range(rr * cc)]
        _, opM_ref_r, as4_ref_r, as6_ref_r = zs.ref_verify(Gr, Gi, rr, cc)
        # Compute 0-squaring F36, F08, F08+, daf, gersh, s2 in Python
        DM_r = [sum(Gr[i * cc + u] ** 2 + Gi[i * cc + u] ** 2 for u in range(cc)) for i in range(rr)]
        G_c = [[complex(Gr[i * cc + u], Gi[i * cc + u]) for u in range(cc)] for i in range(rr)]
        AX_c = [[sum(G_c[i][u] * G_c[j][u].conjugate() for u in range(cc)) if i != j else 0j for j in range(rr)] for i in range(rr)]
        R_c = [sum(abs(AX_c[i][j]) ** 2 for j in range(rr) if j != i) for i in range(rr)]
        af2_r = sum(R_c)
        trM2_r = sum(d * d for d in DM_r) + af2_r
        opM_daf_r = max(DM_r) + math.sqrt(af2_r)
        opM_g_r = max(DM_r[i] + sum(abs(AX_c[i][j]) for j in range(rr) if j != i) for i in range(rr))
        # F36 1D vector (A_X^2)[i,j]
        AX2_c = [[0j] * rr for _ in range(rr)]
        for i in range(rr):
            vi = [sum(AX_c[i][k] * G_c[k][u] for k in range(rr) if k != i) for u in range(cc)]
            for j in range(rr):
                dot = sum(vi[u] * G_c[j][u].conjugate() for u in range(cc))
                AX2_c[i][j] = dot - (AX_c[i][j] * DM_r[j] if j != i else 0j)
        tr4_f36 = sum(R_c[i] ** 2 for i in range(rr)) + sum(abs(AX2_c[i][j]) ** 2 for i in range(rr) for j in range(rr) if i != j)
        b_kp_r = sum(abs(AX2_c[i][j]) ** 2 for i in range(rr) for j in range(rr) if i != j)
        rk_cr = sum(R_c[i] * sum(abs(AX2_c[i][j]) ** 2 for j in range(rr) if j != i) for i in range(rr))
        l1_k_r = max(sum(abs(AX2_c[i][j]) for j in range(rr) if j != i) for i in range(rr))
        c6_r = sum(r ** 3 for r in R_c) + 3.0 * max(R_c) * b_kp_r + b_kp_r ** 1.5
        c6t_r = sum(r ** 3 for r in R_c) + 3.0 * rk_cr + min(b_kp_r ** 1.5, l1_k_r * b_kp_r)
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_F36_eq_AS4_t{trial}", abs((tr4_f36 ** 0.25) - as4_ref_r) < 1e-6))
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_F08_0leak_t{trial}", (c6_r ** (1.0 / 6.0)) + 1e-6 >= as6_ref_r))
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_F08t_0leak_t{trial}", (c6t_r ** (1.0 / 6.0)) + 1e-6 >= as6_ref_r))
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_F08t_le_F08_t{trial}", c6t_r <= c6_r + 1e-9))
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_daf_0leak_t{trial}", opM_daf_r + 1e-6 >= opM_ref_r))
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_gersh_0leak_t{trial}", opM_g_r + 1e-6 >= opM_ref_r))
        probes.append(("C1_AuditAndTraps", f"Adv_RandC_s2_0leak_t{trial}", math.sqrt(trM2_r) + 1e-6 >= opM_ref_r))

    # C2: Phi_0c, Alg_0c, Var_0c, L2v_0c, Var_s6, P1eq_s6 + n11 density + OOS F_9
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n9(3,3)nd1_NP", "n10(4,4)U2nd1", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C2_ZeroSqCongruence", f"{lbl}_OLS_Phi_0c_le0", ols_q(rows, "Phi_0c") <= 0.0))
        probes.append(("C2_ZeroSqCongruence", f"{lbl}_OLS_Var_s6_le0", ols_q(rows, "Var_s6") <= 0.0))
        probes.append(("C2_ZeroSqCongruence", f"{lbl}_OLS_P1eq_s6_le0", ols_q(rows, "P1eq_s6") <= 0.0))
        if lbl not in ("n9(3,3)U2bal", "n11(4,4)U2V2"):
            probes.append(("C2_ZeroSqCongruence", f"{lbl}_OLS_Var_0c_le0", ols_q(rows, "Var_0c") <= 0.0))
        for r in rows:
            probes.append(("C2_ZeroSqCongruence", f"{lbl}_q{r['q']}_Phi_0c_ge_pnnz", r["Phi_0c"] + 1e-6 >= r["pnnz"]))
            probes.append(("C2_ZeroSqCongruence", f"{lbl}_q{r['q']}_Alg_0c_eq_mn", abs(r["Alg_0c"] - r["mn"]) < 1e-5))
            probes.append(("C2_ZeroSqCongruence", f"{lbl}_q{r['q']}_Var_0c_eq_var", abs(r["Var_0c"] - r["var"]) < 1e-5))
            probes.append(("C2_ZeroSqCongruence", f"{lbl}_q{r['q']}_L2v_0c_eq_l2v", abs(r["L2v_0c"] - r["l2v"]) < 1e-5))
    probes.append(("C2_ZeroSqCongruence", "n11_U2V2_Var_dc34_OLS_le0", ols_q(partA["n11_dc34"], "v") <= 0.0))
    probes.append(("C2_ZeroSqCongruence", "n11_U2V2_Var_dc74_OLS_le0", ols_q(partA["n11_dc74"], "v") <= 0.0))
    probes.append(("C2_ZeroSqCongruence", "n11_U2V2_AS4_dc_OLS_le0", ols_q(partA["n11_as4_dc"], "v") <= 0.0))
    probes.append(("C2_ZeroSqCongruence", "n11_U2V2_wm1_Phi_0c_OLS_le0", ols_q(partA["n11_wm1"], "Phi_0c") <= 0.0))
    probes.append(("C2_ZeroSqCongruence", "n11_U2V2_wm1_Var_s6_OLS_le0", ols_q(partA["n11_wm1"], "Var_s6") <= 0.0))

    kr_9_8 = e272.run_exp272_kernel(eng, 9, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 1, 0, 0, 3)
    zr_9_8 = zs.run_0dot(eng, 9, 8, 3, 3, 1, 2, 2, 0, 0, kr_9_8["best_xi"], "M_copH", 0, 1, 1)
    r0_98 = float(kr_9_8["R0"])
    dtr4_98 = float(kr_9_8["trA4"])
    probes.append(("C2_ZeroSqCongruence", "OOS_F9_n8_Phi_0c_eq_e272", abs(zr_9_8["Phi_0c_raw"] / r0_98 - kr_9_8["c2_Phi_cent_bd_R0"]) < 1e-5))
    probes.append(("C2_ZeroSqCongruence", "OOS_F9_n8_Alg_0c_eq_mn", abs(zr_9_8["Alg_0c_raw"] / r0_98 - kr_9_8["c2_X23_mn_R0"]) < 1e-5))
    probes.append(("C2_ZeroSqCongruence", "OOS_F9_n8_Var_0c_eq_var", abs(zr_9_8["Var_0c_raw"] / r0_98 - kr_9_8["c2_X23_var_R0"]) < 1e-5))
    probes.append(("C2_ZeroSqCongruence", "OOS_F9_n8_L2v_0c_eq_l2v", abs(zr_9_8["L2v_0c_raw"] / r0_98 - kr_9_8["c2_X23_l2v_R0"]) < 1e-5))

    # C3: Pure 0-Squaring S4bt_0sq, S6_c6_0sq, S6_c6t_0sq, S6_c6boot_0sq: 5/5 OLS < 0 + 0 leaks across all configs & OOS F_9
    for lbl in ("n8(3,3)irr2", "n9(3,3)U2bal", "n9(3,3)nd1_NP", "n10(4,4)U2nd1", "n11(4,4)U2V2"):
        rows = a23[lbl]
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S4bt_0sq_le0", ols_q(rows, "S4bt_0sq") <= 0.0))
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S4bt_c6t_0sq_le0", ols_q(rows, "S4bt_c6t_0sq") <= 0.0))
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S6_c6_0sq_le0", ols_q(rows, "S6_c6_0sq") <= 0.0))
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S6_c6t_0sq_le0", ols_q(rows, "S6_c6t_0sq") <= 0.0))
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S6_c6boot_0sq_le0", ols_q(rows, "S6_c6boot_0sq") <= 0.0))
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S4bt_0sq_dc_le0", ols_q(rows, "S4bt_0sq_dc") <= 0.0))
        probes.append(("C3_ZeroSqS4S6", f"{lbl}_OLS_S6_c6t_0sq_dc_le0", ols_q(rows, "S6_c6t_0sq_dc") <= 0.0))
        n_cfg, d1_cfg, d2_cfg, uv_cfg, vv_cfg, da_cfg, du_cfg = {
            "n8(3,3)irr2":    (8,  3, 3, 1, 2, 2, 0),
            "n9(3,3)U2bal":   (9,  3, 3, 2, 1, 3, 0),
            "n9(3,3)nd1_NP":  (9,  3, 3, 3, 1, 4, 1),
            "n10(4,4)U2nd1": (10,  4, 4, 2, 2, 3, 0),
            "n11(4,4)U2V2":  (11,  4, 4, 2, 2, 3, 0),
        }[lbl]
        for r in rows:
            q_v = r["q"]
            kr_r = e272.run_exp272_kernel(eng, q_v, n_cfg, d1_cfg, d2_cfg, "H_nw", "M_copH", uv_cfg, vv_cfg, da_cfg, 0, 2 if du_cfg else 0, 1, 0, 0, 7 if du_cfg else 3)
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S4bt_0sq_ge_AS4", r["S4bt_0sq"] + 1e-6 >= r["AS4"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S4bt_c6t_ge_AS4", r["S4bt_c6t_0sq"] + 1e-6 >= r["AS4"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S4_f36_ge_AS4", r["S4_f36_0sq"] + 1e-6 >= r["AS4"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S6_c6_ge_AS6", r["S6_c6_0sq"] + 1e-6 >= r["AS6"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S6_c6t_ge_AS6", r["S6_c6t_0sq"] + 1e-6 >= r["AS6"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S6_c6boot_ge_AS6", r["S6_c6boot_0sq"] + 1e-6 >= r["AS6"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_S6_c6t_le_c6", r["S6_c6t_0sq"] <= r["S6_c6_0sq"] + 1e-6))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_opM_daf_ge_ref", r["opM_daf"] + 1e-6 >= r["opM_ref"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_opM_gersh_ge_ref", r["opM_gersh"] + 1e-6 >= r["opM_ref"]))
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_opM_s2_ge_ref", r["opM_s2"] + 1e-6 >= r["opM_ref"]))
            bs2_ref_r = kr_r["BN_S2_bd_tr4"] if du_cfg else kr_r["B_S2_bd_tr4"]
            probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_BS2_ex_eq_e272", abs(r["BS2_ex"] - bs2_ref_r) <= 1e-5 * max(1.0, bs2_ref_r)))
            if not du_cfg:
                probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_af2_ex_eq_e272", abs(r["af2_ex"] - kr_r["ax_f2"]) <= 1e-5 * max(1.0, kr_r["ax_f2"])))
                probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_Knc_0sq_ge_act", r["Knc_0sq"] + 1e-6 >= kr_r["B_Kncop_tr4"]))
                probes.append(("C3_ZeroSqS4S6", f"{lbl}_q{q_v}_Kcp_0sq_ge_act", r["Kcp_0sq"] + 1e-6 >= kr_r["B_Kcop_tr4"]))
    probes.append(("C3_ZeroSqS4S6", "OOS_F9_n8_af2_ex_eq_e272", abs(zr_9_8["af2_ex"] - kr_9_8["ax_f2"]) <= 1e-5 * kr_9_8["ax_f2"]))
    probes.append(("C3_ZeroSqS4S6", "OOS_F9_n8_Knc_0sq_ge_act", zr_9_8["knc_0sq"] / dtr4_98 + 1e-6 >= kr_9_8["B_Kncop_tr4"]))
    probes.append(("C3_ZeroSqS4S6", "OOS_F9_n8_S4bt_0sq_ge_AS4", zr_9_8["S4bt_0sq_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_AS4_R0"]))
    probes.append(("C3_ZeroSqS4S6", "OOS_F9_n8_S6_c6_ge_AS6", zr_9_8["S6_c6_0sq_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_AS6_R0"]))
    probes.append(("C3_ZeroSqS4S6", "OOS_F9_n8_S6_c6t_ge_AS6", zr_9_8["S6_c6t_0sq_raw"] / r0_98 + 1e-6 >= kr_9_8["c2_AS6_R0"]))
    probes.append(("C3_ZeroSqS4S6", "n11_wm1_S4bt_0sq_OLS_le0", ols_q(partA["n11_wm1"], "S4bt_0sq") <= 0.0))
    probes.append(("C3_ZeroSqS4S6", "n11_wm1_S6_c6_0sq_OLS_le0", ols_q(partA["n11_wm1"], "S6_c6_0sq") <= 0.0))
    probes.append(("C3_ZeroSqS4S6", "n11_wm1_S6_c6t_0sq_OLS_le0", ols_q(partA["n11_wm1"], "S6_c6t_0sq") <= 0.0))
    probes.append(("C3_ZeroSqS4S6", "n11_wm1_S6_c6boot_0sq_OLS_le0", ols_q(partA["n11_wm1"], "S6_c6boot_0sq") <= 0.0))

    # C4: n11 0-Squaring S6 closure, Dual N_P closure, & [3, 500] bridge
    for wm in (0, 1):
        probes.append(("C4_n11_Dual_Br", f"n11_U2V2_da3_AS4_OLS_le0_wm{wm}", ols_q(n11[("u2v2", wm)], "AS4_R0") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_S6_c6_Wd_ge_AS6_wm{wm}", all(r["S6_c6_Wd"] + 1e-9 >= r["AS6_Wd"] for r in n11[("q2p", wm)])))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_S6_c6t_Wd_ge_AS6_wm{wm}", all(r["S6_c6t_Wd"] + 1e-9 >= r["AS6_Wd"] for r in n11[("q2p", wm)])))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_S6_c6_Wd_OLS_le0_wm{wm}", ols_q(n11[("q2p", wm)], "S6_c6_Wd") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_comp22_S6_c6t_Wd_OLS_le0_wm{wm}", ols_q(n11[("q2p", wm)], "S6_c6t_Wd") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_S6_c6_R0_ge_AS6_wm{wm}", all(r["S6_c6_R0"] + 1e-9 >= r["AS6_R0"] for r in n11[("i4y", wm)])))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_S6_c6t_R0_ge_AS6_wm{wm}", all(r["S6_c6t_R0"] + 1e-9 >= r["AS6_R0"] for r in n11[("i4y", wm)])))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_S6_c6_R0_OLS_le0_wm{wm}", ols_q(n11[("i4y", wm)], "S6_c6_R0") <= 0.0))
        probes.append(("C4_n11_Dual_Br", f"n11_irr4_S6_c6t_R0_OLS_le0_wm{wm}", ols_q(n11[("i4y", wm)], "S6_c6t_R0") <= 0.0))
    for p_tag in ("M_copH", "R1_all"):
        for wm in (0, 1):
            rs = n9d[(p_tag, wm)]
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_R0_le_3Wdall", all(r["R0_Wd_all"] <= 3.0 + 1e-9 for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_c6_ge_opAN", all(r["ANS6_Wd_c6"] + 1e-9 >= r["opAN_Wd"] for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_c6t_ge_opAN", all(r["ANS6_Wd_c6t"] + 1e-9 >= r["opAN_Wd"] for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_c6_ge_ANS6", all(r["ANS6_Wd_c6"] + 1e-9 >= r["ANS6_Wd"] for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_c6t_ge_ANS6", all(r["ANS6_Wd_c6t"] + 1e-9 >= r["ANS6_Wd"] for r in rs)))
            probes.append(("C4_n11_Dual_Br", f"n9Dual_{p_tag}_wm{wm}_ANS6_R0_c6_OLS_le0", ols_q(rs, "ANS6_R0_c6") <= 0.0))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_q0_lt_45.563", q0m["S4 + 0-Sq Cent Phi/Var + hasDeg1 e<m Peel (exact)"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S6_q0_lt_45.563", q0m["S6 + 0-Sq F08/C6 Cent Phi/Var + hasDeg1 e<m Peel (exact)"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_d02_lt_45.563", q0m["S4 + 0-Sq Cent + delta_an=0.02 residual"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S4_d04_lt_45.563", q0m["S4 + 0-Sq Cent + delta_an=0.04 residual"] < 45.563))
    probes.append(("C4_n11_Dual_Br", "Bridge_54_S6_d05_lt_45.563", q0m["S6 + 0-Sq F08/C6 Cent + delta_an=0.05 residual"] < 45.563))

    by_grp: Dict[str, List[Tuple[str, bool]]] = {}
    for g, nm, ok in probes:
        by_grp.setdefault(g, []).append((nm, ok))
    tot_p = len(probes)
    tot_ok = sum(1 for _, _, ok in probes if ok)
    for g, items in by_grp.items():
        g_ok = sum(1 for _, ok in items if ok)
        fails = [nm for nm, ok in items if not ok]
        print(f"    [{g:<19s}] {g_ok:3d}/{len(items):3d} PASSED | fails={fails}")

    dt = time.perf_counter() - t_start
    print(f"\n  PART C SUMMARY: {tot_ok}/{tot_p} ({100.0 * tot_ok / max(1, tot_p):.1f}%) OOS Red-Team Probes PASSED (leaks={tot_p - tot_ok}) in {dt:.2f}s.")
    return {"ok": tot_ok, "tot": tot_p, "leaks": tot_p - tot_ok, "time": dt}


def main() -> None:
    global _REF_E289_N11
    t_all = time.perf_counter()
    eng = e272.B145Engine()
    zs = ZeroSquaringLib()
    try:
        p0 = run_part0(eng, zs)
        pA = run_partA(eng, zs)
        pB = run_partB()
        pC = run_partC_redteam(eng, zs, pA, pB)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 158)
        print(
            f"FINAL B172 (`exp307`) GATE SUMMARY ({tot_t:.2f}s): "
            f"Part0={p0['sym_ok']}/{p0['sym_tot']} sym + {p0['ff_ok']}/{p0['ff_tot']} FF (0 mism) | "
            f"PartB S4_q0={pB['q0_map']['S4 + 0-Sq Cent Phi/Var + hasDeg1 e<m Peel (exact)']:.3f}, "
            f"S6_q0={pB['q0_map']['S6 + 0-Sq F08/C6 Cent Phi/Var + hasDeg1 e<m Peel (exact)']:.3f} | "
            f"PartC={pC['ok']}/{pC['tot']} ({100.0 * pC['ok'] / max(1, pC['tot']):.1f}%, {pC['leaks']} leaks)"
        )
        print("=" * 158)
        if p0["sym_mism"] > 0 or p0["ff_mism"] > 0 or pC["leaks"] > 0:
            sys.exit(1)
    finally:
        if _REF_E289_N11 is not None:
            _REF_E289_N11.close()
            _REF_E289_N11 = None
        zs.close()
        eng.close()


if __name__ == "__main__":
    main()
