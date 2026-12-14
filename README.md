# NappuHidda $\mathbb{F}_q[T]$ Goldbach & Parity Tools (`NappuHidda-fq-goldbach-tools`)

- **Author / Maintainer**: `nap` (`@CappuChira`)
- **Visibility**: Private (`OurGoldbachProofs` organization-readable internal toolkit)
- **Last Sync**: `2026-12-14` (UTC+8)
- **Target Toolchain**: `leanprover/lean4:v4.36.0` + `mathlib4@fc4f59e5` + pure-stdlib Python 3 (`python -B -I`)

本仓库面向 `OurGoldbachProofs` 组织内部成员开放，系统整理作者 **`nap`**（`@CappuChira`）团队在函数域多项式环 $\mathbb{F}_q[T]$（重点覆盖固定奇特征 $q = 3, 5, 7, 9$ 与特征二 $q = 2$）及哥德巴赫 `1+1` 障碍剖析中沉淀出的可复用实验工具、归约蓝图、诚实证伪记录与独立 Lean `v4.36.0` 形式化证书。

This private repository archives reusable experimental toolkits, reduction blueprints, honest obstruction records, and standalone Lean `v4.36.0` certificates developed by **`nap`** (`@CappuChira`) for fixed-$q$ function-field Goldbach/Chowla problems over $\mathbb{F}_q[T]$ ($q = 3, 5, 7, 9$ and $q = 2$) and parity-barrier diagnostics.

---

## 1. 仓库结构与证据分层 / Repository Layout & Evidence Discipline

| 目录 / Module | 内容与定位 / Scope | 证据等级与体量 / Evidence |
|---|---|---|
| [`01-odd-q-compact-box-lab/`](01-odd-q-compact-box-lab/ODD_Q_COMPACT_BOX_BLUEPRINT.md) | 奇特征（$q=3,5,7,9$）紧箱归约、Sylvester 消元、Squareful-Part 去奇异化 `(1,2,0)+(0,1,1)`、精确 Hankel–CF 格、50% 奇偶纤维恒等式、粗模双线性 Marchenko–Pastur 色散与 $W_0^\perp$ Katz 门槛 | `ODD_Q_COMPACT_BOX_BLUEPRINT.md` + **15 个纯标准库 Python 探针**（`Exp 1`–`Exp 15`）+ **1 份零 Mathlib Lean 4.36.0 证书**（6 条定理，空公理集 `[]`） |
| [`02-char2-parity-lab/`](02-char2-parity-lab/PARITY_INSPIRATION_REPORT.md) | 特征二 $\mathbb{F}_2[T]$ 精确 Hasse-$e_2$ 奇偶公式、对数迹互反律、Walsh 奇偶显微镜、`Part58` 钩阵棋盘抵消与平滑动量窗压缩、Swan 模 8 判别式与 $\mathbb{Z}$ 迁移检验 | `PARITY_INSPIRATION_REPORT.md` + **13 个纯标准库 Python 探针**（`Exp 1`–`Exp 12` 含 `exp4b`）+ **2 份 Lean 4.36.0 证书**（10 条定理，对齐 Mathlib `fc4f59e5`） |

### 严格证据口径（Evidence Tiers）
1. **Lean `v4.36.0` 内核证书（3 文件，共 16 条定理）**：
   - `01-odd-q-compact-box-lab/lean/OddQSylvesterCert.lean`：**零 Mathlib 依赖**（纯 Lean 4 内核 `Nat` 证明，6 条定理 `#print axioms` 为空 `[]`）。
   - `02-char2-parity-lab/lean/Char2HasseParity.lean`：5 条定理（特征二 $e_2$ Berlekamp 根恒等式、3-根/4-根消去、二项式模 2 周期性、根级对数迹互反律，依赖 Mathlib `fc4f59e5`）。
   - `02-char2-parity-lab/lean/Char2WUnitWall.lean`：5 条定理（$W$-单位 `Part58` 逐点/求和恒等式、无损素对限制、半素数上墙负性与 $(\Omega=2,\Omega=2)$ 正性，依赖 Mathlib `fc4f59e5`）。
2. **纯标准库 Python 穷举与谱审计脚本（28 个脚本，零第三方依赖）**：全部经设计可在 `python -B -I` 下独立复算；对应数值、反例及结构发现均在各自报告中标明精确测试范围与耗时。
3. **诚实排雷与证伪路线（Verified No-Gos）**：每项实验均同步收录已证伪路线，防止重复踩坑（见下文第 3 节）。

---

## 2. 核心可复用工具与发现 / Highlights

### 2.1 `01-odd-q-compact-box-lab/` — 奇特征紧箱与 $q=3$ 突围工具组
- **特征无关 Gevrey-$G^2$ 光滑领圈接口（`Exp 1`, `ODD_Q_COMPACT_BOX_BLUEPRINT.md` §1–2）**：
  精确对接 `429349613/fq-char2-superpoly-chowla` `v1.0.0`（`Theorem 1.3` / `Proposition 9.1`），实证确认奇特征 $q=3,5,7,9$ 下 Gevrey 隆起可将上角 $[0, (\frac{1}{2}-\delta)n]^2$ $L^1$ 质量压低 $325\times$。
- **上三角 Sylvester 消元（`Exp 2`, `OddQSylvesterCert.lean`）**：
  消去 $w$-无关顶行将有效 $\rho = 2s/\eta$ 降至 $\rho_{\mathrm{eff}} = s(1+1/\eta)$，无外部新假设将短区间 Chowla 门槛压低 `3.30x–7.09x`。
- **Squareful-Part 关联去奇异化 `(1,2,0) + (0,1,1)`（`Exp 5` & `Exp 14`）**：
  在 $I_j = \{(w, h_1, \dots, h_s) : f_i(w) = q_i h_i^2\}$ 上仅对小因子 $h_i$ 施加无平方因子 Bézout 约束，将 $\rho=4$ 底数从 `40.7440` 压至 `15.0086`（在 `low-diagonal` 角区配 `exp(p) = 2p/(p-1)` 把最小素域门槛压至 $p_0 = 823$ / $1{,}193$），并给出全部三项尚存代数几何义务的精确刻画。
- **精确 Hankel–CF 格 & 对偶 CF 领圈（`Exp 6, 9, 15`）**：
  在 $\mathbb{F}_3[T]$（$n=2..9$）与 $\mathbb{F}_5[T]$（$n=2..6$）全量验证 Hankel 核空间与连分数收敛格 $Q = AQ_k + BQ_{k+1}$ 的无抵消双射，证明 $\widehat{\Gamma}_d(\gamma)$ 深度-$k$ $\infty$-零化与次弧占优（$99.87\%$ 谱能量位于 $r \ge 3$）。
- **通用奇特征 50% 奇偶纤维恒等式（`Exp 12`）**：
  对全部固定奇特征 $q \ge 3$ 分解 $f(T) = A(T^2) + T B(T^2)$（$\dim A = \lceil n/2 \rceil \ge 50\%$），在 `108,094` 个首一多项式上 `0` 误差验证 $\mu(f)$ 与 $G_{\mathrm{mon}}(U) = (-1)^n(A^2 - U B^2)$ 之间的精确 $\gcd(f(T), f(-T))$ 恒等式，并完成坏 $B$ 纤维全分类（奇数次 $n$ 仅 0 条、偶数次至多 2 条，$99\%+$ 好纤维呈现 $O(q^{\dim A / 2})$ 抵消）。
- **粗模双线性 Marchenko–Pastur 色散审计（`Exp 13`）**：
  针对 `Exp 10` 遗留的不可破粗糙核 $\deg M_{\ge m_u} \ge 4m_u$，在 `548,316` 次筛选与 `115,956` 次 DDF 校验中实证双线性特征阵 $K(r,u)$ 严格服从纯 Marchenko–Pastur 谱律（$\|K\|_{\mathrm{op}} < \sqrt{\#r} + \sqrt{\#u}$ 全量成立、4 阶矩比 $\in [0.979, 1.279]$），将 `prop:low-diagonal` 闭合归约为 $2n/3$-维仿射导数纤维上的 4 点立方移位平均关联 $O(n^{-10})$。
- **$W_0^\perp$ Katz Kloosterman 推广与 `S99`/`S110` 门槛图谱（`Exp 8`）**：
  给出任意奇素数 $p \in [3, 19]$ 的精确闭式 $q > \bigl(\frac{c R^R}{(R-1)^{R-1}}\bigr)^2$ 并复现紧凑盒与 `S99`/`S110` 前沿门槛全表。

### 2.2 `02-char2-parity-lab/` — 特征二奇偶公式与 `Part58` 诊断工具组
- **特征二精确 Hasse-$e_2$ 公式 & 对数迹互反律（`Exp 1`, `Char2HasseParity.lean`）**：
  全量验证 `2,046` 个特征二无平方因子多项式（$\deg 2..11$，`0` 反例）：$\mu(f) = (-1)^{d + \lfloor d/4 \rfloor + e_2(T D^{(2)} f / f' \bmod f)}$，以及 4 行留数法证明的 $[P, Q]_2 + [Q, P]_2 \equiv \deg P \cdot \deg Q \pmod 2$。
- **`Part58` 钩阵抵消与平滑动量窗（`Exp 3, 5, 6`, `Char2WUnitWall.lean`）**：
  定位特征二单墙上 $L^1_{\mathrm{hook}} > \mathfrak{S}_2(h)$ 绝对值撞墙原因（主导振荡来自 $\gcd(a, c) \mid h$），证明用光滑 S-曲线次数窗代替硬截断可将残差压缩 **`2.5x`**（余量达 $\mathfrak{S}_2$ 的 `97.8%`）。
- **Swan 模 8 判别式与 $\mathbb{Z}$ 单墙迁移对照（`Exp 4, 5`）**：
  验证 Swan 模 8 定理（254/254 零反例）并对比 $\mathbb{Z}$ 对数等宽分块与 $\mathbb{F}_2[T]$ 固定次数钩和的本质差异。

---

## 3. 已证伪路线 / 诚实排雷清单（Verified No-Gos）

- **Gysin `2j > L` 障碍（`01-odd-q-compact-box-lab/scripts/exp3_kappa_wall_incidence_probe.py`）**：零截面 Gysin 同构在 $j = \lfloor L/2 \rfloor + 1$ 处即便是泛纤维也必然失效（且短区间 $a_1 = 1$ 非野生纤维存在精确特征值 $-q^{2L/3}$）。
- **特征 3 线性 Cartier–Manin 矩阵（`exp12_even_odd_50pct_split_and_cm_probe.py`）**：`rank` / `det(M_CM)` 与 $\mu(f)$ 的 $R^2$ 退化为 $O(3^{-n})$ 纯噪声。
- **迹格高斯和 $G_n(f)$ 原始对偶切换（`exp11_trace_gauss_newton_duality.py`）**：$2n > n$ 的 Parseval 约束使 `HIGH_TAIL`（$\max(\deg A, \deg B) \ge n/2$）保留 `97.42%–99.95%` 的 $L^1$ 质量。
- **连分数 1D 固定-$B$ 铅笔（`exp9_hankel_cf_lattice_and_moments.py`）**：$|\alpha_\gamma Q_k\|_\infty = q^{-\deg Q_{k+1}}$ 导致 $\varphi_A$ 在低位系数退化，单 $B$ 振幅突破 $\sqrt{N_A}$。
- **对偶 CF 领圈的奇偶换位（`exp15_dual_cf_collar_collapse.py`）**：纯次弧 $(Q_1, Q_2)$ 展开仍留存 $\Theta(1)$ 相位相关性，几乎全部衰减依然依靠 $\mu(Q_1)\mu(Q_2)$ 奇偶抵消。
- **特征二 Walsh $U^2$ 奇偶盲区 & 对换 $(A,B) \leftrightarrow (B,A)$（`02-char2-parity-lab/scripts/exp1, exp2`）**：主弧 + $U^2$ / 次弧 $\ell^\infty$ 界无法屏蔽无素数的伪权重 $\Lambda_{\mathrm{even}} = (1+\lambda)\Lambda_{\mathrm{sel}}$。

---

## 4. 快速复现 / Quick Reproduction

```bash
# 独立运行任一纯标准库 Python 探针（示例）
python -B -I 01-odd-q-compact-box-lab/scripts/exp13_bilinear_dispersion_rough_tail.py
python -B -I 02-char2-parity-lab/scripts/exp5_z_single_wall_and_smooth_hooks.py

# 零 Mathlib 独立内核复验 OddQSylvesterCert.lean（需 Lean v4.36.0）
lean 01-odd-q-compact-box-lab/lean/OddQSylvesterCert.lean
```

*(注：`Char2HasseParity.lean` 与 `Char2WUnitWall.lean` 为独立文件形式，需置于已配置 `Mathlib fc4f59e5` 的 Lean `v4.36.0` 工程环境中通过 `lake env lean` 核验。)*
