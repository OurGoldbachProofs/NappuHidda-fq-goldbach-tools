> B站关注NappuHidda谢谢喵

# NappuHidda $\mathbb{F}_q[T]$ Goldbach & Parity Tools (`NappuHidda-fq-goldbach-tools`)

- **Author / Maintainer**: `nap` (`@CappuChira`)
- **Visibility**: Private (`OurGoldbachProofs` organization-readable internal toolkit)
- **Last Sync**: `2026-12-17` (UTC+8)
- **Target Toolchain**: `leanprover/lean4:v4.36.0` (zero-Mathlib standalone kernel certs + `mathlib4@fc4f59e5` for char-2 certs) & pure-stdlib Python 3 (`python -B -I`)

本仓库面向 `OurGoldbachProofs` 组织内部成员开放，系统整理作者 **`nap`**（`@CappuChira`）团队在函数域多项式环 $\mathbb{F}_q[T]$（重点覆盖**大/中/小奇特征 `ALL-CASE 66-Cell` 向下合围**与**特征二 $q = 2$**）以及整数环 $\mathbb{Z}$ 固定偶移位哥德巴赫/BV 路线中沉淀出的可复用实验工具、归约蓝图、诚实证伪记录与独立 Lean `v4.36.0` 形式化证书。

This private repository archives reusable experimental toolkits, reduction blueprints, honest obstruction records, and standalone Lean `v4.36.0` certificates developed by **`nap`** (`@CappuChira`) for fixed-$q$ function-field Goldbach/Chowla problems over $\mathbb{F}_q[T]$ (both the `ALL-CASE 66-Cell` odd-$q$ downward push and $q = 2$ parity diagnostics) and companion integer-Goldbach BV/shell-dual reductions.

---

## 1. 仓库结构与证据分层 / Repository Layout & Evidence Discipline

| 目录 / Module | 内容与定位 / Scope | 证据等级与体量 / Evidence |
|---|---|---|
| [`01-odd-q-compact-box-lab/`](01-odd-q-compact-box-lab/HANDOFF_GUIDE.md) | 大/中奇域 `ALL-CASE 66-Cell` 通用解析下压、**Round 4 逐 $H$ 算子范数归约 (`Outer.md` O2)** + K01/K02/Assault A+B 精确有理审计，以及平行推进的 $\mathbb{Z}$ 固定偶移位 BV/壳对偶探针 | [`HANDOFF_GUIDE.md`](01-odd-q-compact-box-lab/HANDOFF_GUIDE.md) + `round4_plus_k01_k02_audit/`（**33 文件，含 91 条实编 Mathlib Lean 4.36.0 定理** + `JointTest` 障碍分析）+ 蓝图/日志（`ODD_Q_COMPACT_BOX_BLUEPRINT.md`, `RESEARCH_NOTEBOOK.md`）+ **307 个纯标准库 Python 探针**（`Exp 1`–`Exp 309`）+ **11 份零 Mathlib Lean 4.36.0 证书**（1,058 条声明） |
| [`02-char2-parity-lab/`](02-char2-parity-lab/PARITY_INSPIRATION_REPORT.md) | 特征二 $\mathbb{F}_2[T]$ 精确 Hasse-$e_2$ 奇偶公式、对数迹互反律、Walsh 奇偶显微镜、`Part58` 钩阵棋盘抵消与平滑动量窗压缩、Swan 模 8 判别式与 $\mathbb{Z}$ 迁移检验 | `PARITY_INSPIRATION_REPORT.md` + **13 个纯标准库 Python 探针**（`Exp 1`–`Exp 12` 含 `exp4b`）+ **2 份 Lean 4.36.0 证书**（10 条定理，对齐 Mathlib `fc4f59e5`） |

### 严格证据口径（Evidence Tiers）
1. **Lean `v4.36.0` 形式化定理与内核证书（19 文件，共 1,159 条定理/引理声明）**：
   - `01-odd-q-compact-box-lab/round4_plus_k01_k02_audit/round4/*.lean`（**6 文件，91 条实编通过的 Mathlib `fc4f59e5` 定理**，`0 sorryAx`，零解析公理注入）：`AngleBudget.lean` (6)、`GramPoint.lean` (26)、`HalfConductor.lean` (13)、`OperatorBudget.lean` (13)、`RectangleBudget.lean` (17)、`SparseUnitary.lean` (16)。
   - `01-odd-q-compact-box-lab/lean/*.lean`（**11 文件，共 1,058 条 `theorem`/`lemma` 声明，零 Mathlib 依赖**）：
     - `OddQAndZAnalyticBridgesCert.lean` (276), `OddQChar3DiagAndLatticeCert.lean` (147), `OddQChar3AlgebraicBridgesCert.lean` (116), `ZFixedEvenBVRowLockAndOrth6Cert.lean` (86), `OddQLargeMediumDownwardCert.lean` (76), `OddQMediumLandauAndGL2Cert.lean` (74), `OddQP3WallHBSemiprimeAndGapSweepCert.lean` (74), `OddQDBPelletAndSmoothBoxCert.lean` (66), `OddQDBRichertAndR3bSmoothSplitCert.lean` (66), `OddQMglobAGLAndDeflatedKlPPCert.lean` (66), `OddQSylvesterCert.lean` (11)。
   - `02-char2-parity-lab/lean/Char2HasseParity.lean`（5 条定理，依赖 Mathlib `fc4f59e5`）与 `Char2WUnitWall.lean`（5 条定理，依赖 Mathlib `fc4f59e5`）。
2. **纯标准库 Python 穷举、谱审计与精确 `Fraction` 检验脚本**：
   - `01-odd-q-compact-box-lab/round4_plus_k01_k02_audit/`：6 支 Round 4 复验脚本 + 2 支 K01/K02/Assault A+B 精确有理审计脚本（`check_progress.py --gate` 诚实返回退出码 `2`）。
   - `01-odd-q-compact-box-lab/scripts/`（307 支：`Exp 1`–`Exp 309`，其中部分 `exp272+` 脚本会在本机存在 `gcc -O3 -fopenmp` 时编译临时共享库加速计算并在结束后自动清理）。
   - `02-char2-parity-lab/scripts/`（13 支：`Exp 1`–`Exp 12` 含 `exp4b`）。
3. **诚实状态定界与 Round 4 最新复核结论（见 [`round4_plus_k01_k02_audit/SUMMARY_AND_AUDIT_REPORT.md`](01-odd-q-compact-box-lab/round4_plus_k01_k02_audit/SUMMARY_AND_AUDIT_REPORT.md)）**：
   - **已严格证明（Round 4 `Outer.md` O2）**：对真实有号 Vaughan 权（$U=V=n/16$），全 66 格点上逐目标（pointwise-in-$H$）、无投影算子范数归约 $\sup_H q^{-(d+b)/2} \max\{\|M - S_{\mathrm{deep}}\|_{\mathrm{op}}, \|R_{76k} - S_{\mathrm{deep}}\|_{\mathrm{op}}\} \le q^{-18k+o(n)}$ 严格成立，且完全绕开已被证伪的 `exp295`。
   - **早期上游 `exp295` 已渐近失效并被取代**：Round 4 审计证实 $T^q - T$ 模余次数恒 $\le q-1$，在 $d_2 \ge q$ 时 `(G2)` 平移避振条件数学上不可满足（且 `N02/N03/N04` 已有独立反例），由 Round 4 `Outer.md` O2 接替。
   - **为何 `q_0 < 359.593` 尚未无条件闭环**：`R06`/`H02`（`K01`）在 $e=182k, c=218k, j=36k$ 处角节省仍为 `0`（需 `35k` 平方节省）；`JointTest.md` 证明仅靠单字符 Hayes–Weil `(R3)` 至多给 `34k`（$q_0 \ge 417.572$）；Path 1A/1B 与 `exp320` Landreau+Hölder（在 real $w_2$ 上遗留 `79.5k` 未覆盖区间 $d_b \in (34.5k, 114k)$）均已在精确 `Fraction` 脚本中证伪；`K02` 与 `L02` 亦需待 `K01` 完成后继续推进。

---

## 2. 核心进展与工具索引 / Highlights

### 2.1 `01-odd-q-compact-box-lab/` — 大/中奇域 `ALL-CASE 66-Cell` 向下合围 & 平行 $\mathbb{Z}$ BV 工具组
- **接手总指南与严格零重叠边界（[`HANDOFF_GUIDE.md`](01-odd-q-compact-box-lab/HANDOFF_GUIDE.md)）**：
  精确给出 `66` 格点划分（`54` Hybrid + `12` BV）、三档目标门槛（`359.593` 纯 Betti / `45.563` `GL_2(5/8)` / `16.000` 理想地板）及与特征 3 小域路线 `S271`–`S278` 的零重叠边界。
- **`(G2)` 主项零 FFT/零循环闭环（`exp295`, `exp301`）**：
  含素域/合数域 $T^q - T$ 共振 1 步移位消去，在 `[3, 500]` 全 106 个奇素数幂上 `8/8 OLS_q <= 0`。
- **去 `opM_lat` 代理与无矩阵平方（`exp300` -> `exp303` -> `exp307`, `exp302` -> `exp306`）**：
  彻底消除 `opM_lat` 泄漏代理（`F49`）与矩阵平方，`S4`/`S6` 达到 `16.945` / `11.845`，`Tr4ex`/`q2Hyb` 将 `66/66` 格点拉至 `16.000` 并抗 `Spike A/B`。
- **上三角 Sylvester 消元与 Squareful-Part 去奇异化（`Exp 2, 5, 14`, `OddQSylvesterCert.lean`）**：
  将短区间有效指数降至 $\rho_{\mathrm{eff}} = s(1+1/\eta)$，`(1,2,0)+(0,1,1)` 去奇异化将 $\rho=4$ 底数从 `40.7440` 压至 `15.0086`。
- **精确 Hankel–CF 格、50% 奇偶纤维与粗糙双线性 Marchenko–Pastur 色散（`Exp 6, 9, 12, 13, 15`）**：
  给出 Hankel 核空间与 CF 格双射、通用奇特征 $A(T^2)+TB(T^2)$ 50% 奇偶恒等式，以及粗模双线性矩阵的纯 MP 谱律审计。
- **平行 $\mathbb{Z}$ 固定偶移位 BV/壳对偶探索（`exp*_Z_*.py`, `ZFixedEvenBVRowLockAndOrth6Cert.lean`）**：
  保留 57 支纯标准库探索脚本与 86 条定理的 Lean 4.36 独立内核证书，覆盖自适应对数区间 Farkas 对偶、`LP-free` 解析对偶与正交 6 核行锁定界。

### 2.2 `02-char2-parity-lab/` — 特征二奇偶公式与 `Part58` 诊断工具组
- **特征二精确 Hasse-$e_2$ 公式 & 对数迹互反律（`Exp 1`, `Char2HasseParity.lean`）**：
  全量验证 `2,046` 个特征二无平方因子多项式（$\deg 2..11$，`0` 反例）：$\mu(f) = (-1)^{d + \lfloor d/4 \rfloor + e_2(T D^{(2)} f / f' \bmod f)}$，以及 4 行留数法证明的 $[P, Q]_2 + [Q, P]_2 \equiv \deg P \cdot \deg Q \pmod 2$。
- **`Part58` 钩阵抵消与平滑动量窗（`Exp 3, 5, 6`, `Char2WUnitWall.lean`）**：
  定位特征二单墙上 $L^1_{\mathrm{hook}} > \mathfrak{S}_2(h)$ 绝对值撞墙原因（主导振荡来自 $\gcd(a, c) \mid h$），证明用光滑 S-曲线次数窗代替硬截断可将残差压缩 **`2.5x`**（余量达 $\mathfrak{S}_2$ 的 `97.8%`）。
- **Swan 模 8 判别式与 $\mathbb{Z}$ 单墙迁移对照（`Exp 4, 5`）**：
  验证 Swan 模 8 定理（254/254 零反例）并对比 $\mathbb{Z}$ 对数等宽分块与 $\mathbb{F}_2[T]$ 固定次数钩和的本质差异。

---

## 3. 已证伪路线 / 诚实排雷清单（Verified No-Gos）

1. **`opM_lat = (\sqrt{d_{max,M}}+\sqrt{d_{max,N}})^2` 代理（`exp303` `F49`）**：在 `10x10` Rank-1 全 1 矩阵上 `40.0 < 100.0` 直接漏穿，全线禁用。
2. **Rank-1 / `w_adv` / Hadamard 下的 `0`-`r`-循环 `[1^4]` 通用化幻想（`exp309` `S23`–`S25`）**：不能当成通用矩阵不等式使用，必须从 `w_{II,\perp U}` 的算术结构正面证出或改走带解析色散的 4-元组分解。
3. **`S43` Rank-1 Spike 打破 `Q_2` 等分布（`exp293` / `exp298`）**：破坏 Frobenius 4 次方估计与 `sp_det`；抗 Spike 必须走 `Dual-Gram` `z2_0vr`、`Q+P` 或 `4`-元组 `Tr(U_r^4)`。
4. **未中心化 `+m/2` 膨胀与经验浮点（`exp272` / `exp303`）**：会把 `54` 格点门槛推升至 `22,211.58`，严禁使用任何无证明经验校准小数。
5. **未移位的 $T^q - T$ 域方程共振（`exp295` / `exp301`）**：当 $n \ge q$ 且 $\deg(H \bmod (T^q-T)) < d_2$ 时会产生尖峰，必须配合非 $\mathbb{F}_p$ 的 $P'$ 与 `1`-步移位 $H \mapsto H - P_{\mathrm{shift}}$。
6. **Gysin `2j > L` 障碍（`exp3`）**：零截面 Gysin 同构在 $j = \lfloor L/2 \rfloor + 1$ 处泛纤维亦失效。
7. **特征 3 线性 Cartier–Manin 矩阵（`exp12`）与迹格高斯和原始对偶切换（`exp11`）**：前者与 $\mu(f)$ 相关度退化为 $O(3^{-n})$，后者在 `HIGH_TAIL` 保留 `97.42%–99.95%` 的 $L^1$ 质量。
8. **连分数 1D 固定-$B$ 铅笔（`exp9`）、对偶 CF 领圈奇偶换位（`exp15`）与特征二 Walsh $U^2$ 奇偶盲区（`02-char2-parity-lab` `exp1, exp2`）**：均已构造明确反例证伪。

---

## 4. 快速复现 / Quick Reproduction

```bash
# 独立复验全部 11 份零 Mathlib Lean 4.36.0 证书（需 Lean v4.36.0）
for f in 01-odd-q-compact-box-lab/lean/*.lean; do lean "$f"; done

# 运行大/中奇域核心探针（建议环境具备 Python 3.10+ 与 gcc -O3 -fopenmp）
cd 01-odd-q-compact-box-lab/scripts
python -B -I exp295_allcase_2poly_G2_zero_FFT_and_qpr_Frobenius_resonance_avoidance_closure.py
python -B -I exp306_allcase_2poly_G1_zero_Ur_4tuple_TrUr4_and_matfree_Pspace_closure.py
python -B -I exp307_allcase_2poly_col_McopH_zero_squaring_4cycle_6cycle_S4_S6_closure.py
python -B -I exp309_allcase_2poly_G1_analytic_cong_proof_bridge_and_kurtUB_tightening.py
python -B -I exp301_allcase_2poly_66cell_unified_proof_chain_audit_and_cross_coupling.py

# 运行特征二纯标准库探针
python -B -I 02-char2-parity-lab/scripts/exp5_z_single_wall_and_smooth_hooks.py
```

*(注：`Char2HasseParity.lean` 与 `Char2WUnitWall.lean` 为独立文件形式，需置于已配置 `Mathlib fc4f59e5` 的 Lean `v4.36.0` 工程环境中通过 `lake env lean` 核验；`01-odd-q-compact-box-lab/lean/*.lean` 全数 11 份无需任何外部依赖即可由原版 `lean` 直接内核编译通过。)*
