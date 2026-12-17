# 第四轮复审｜从 H 平均到逐 H：不可约行列的真实有号核

**结论：三项任务尚未全部完成。** 这次没有把平均估计改名为逐点估计。对原截断，已逐目标处理完例外行列、主项、单误差以及大量双误差，并且不再要求外向量均值为零。现在缺的是一个明确写出的深层双误差和，不是待调的浮点系数。它还不能给出原题 $q_0<359.593$。

## 可独立引用的最强结果

固定奇素数幂 $q$，$n=400k$，$k\to\infty$，$d,b\ge128k,\ d+b\le296k$，$m=n-d-b$。对每个首项 $2T^n$ 的 $H$，令
$$
 M_{PB}=1_{P\ne B}\ q^{-m}\sum_{\substack{X,Z\ \mathrm{首一}\\
 \deg X=n-d,\;\deg Z=n-b\\PX+BZ=H}} w_1(X)w_2(Z),
$$
$P,B$ 分别是 $d,b$ 次首一不可约式，$w_i=(\Lambda-I_{a,i}+I_{b,i})/(n-D_i)$，$D_1=d,D_2=b$，两侧均取 $U=V=n/16$。$R_{76k}$ 是按目标加法频率扣去有限导子次数加顶部深度至多 $76k$ 的部分。则有
$$
 \sup_H q^{-(d+b)/2}
 \max\{\|M-S_{\rm deep}\|_{\rm op},\ \|R_{76k}-S_{\rm deep}\|_{\rm op}\}
 \le q^{-18k+o(n)}.
$$
其中 $S_{\rm deep}$ 由 [Rectangle (R6)](Rectangle.md) 按 [Angles (A1)](Angles.md) 筛选定义；它保留相位，不能换成独立随机数。证明终步见 [Outer (O1)–(O2)](Outer.md)，前置依次为 [PointwiseBands §§2–4](PointwiseBands.md)、[Rectangle §§2–4](Rectangle.md)、[Hybrid §2](Hybrid.md)、[Angles §§2–4](Angles.md)。输入的非主 Hayes 特征和平方根界见 [Gorodetsky §3.1.2，式 (3.5)–(3.8)](https://arxiv.org/pdf/1810.00483#page=8)。未使用 exp295 的失效估计，未在证明中运行任何规模随 $q^n$ 增长的扫描。

**这不是对 $S_{\rm deep}$ 本身的上界。** 算子范数也不能当成同指数的 Frobenius 范数。此处 $M$ 已除以 $q^m$，不能再次扣除此因子。

## 核查表与事实账本

| 主张 | 证据位置 | 状态 | 对主定理的影响 |
|---|---|---|---|
| 逐 $H$ 的常规频带 | [PointwiseBands](PointwiseBands.md) (1) | 数学证明 | 原 $76k$ 切点可推进到 $154k$（Frobenius）或 $182k$（算子） |
| 混合项与旧三块的含义 | [Mixed](Mixed.md)、[Exceptional](Exceptional.md) | 数学证明 | 小截断可用混合界；旧例外是 18k 层显式除法权，不是任意噪声 |
| 不改真实截断，改变频率代表 | [Rectangle](Rectangle.md) R2–R6 | 数学证明 | 非单位按公因子分层；$e\le182k,\ c=e+j\le218k$ 唯一覆盖，不用逐 $H$ 采样 |
| 删去低乘积导子及近对角角对 | [Angles](Angles.md)、[Outer](Outer.md) | 数学证明 | 剩余必有 $164k<e\le182k,\ 18k<j<54k$，有限乘积导子次数 $>164k$；真有号权甚至可不用投影 |
| 另一条绕过 G₂ 的路线 | [Hybrid](Hybrid.md) §5 | 归约已证，深层未决 | 保留原 $H$，也处理 $H$ 有重因子的情形。它与 A1 二选一，不能把两个节省相加 |
| 局部字符上界是否足够 | [PrimePair](PrimePair.md)、[JointTest](JointTest.md) §§3–6、[Marginals](Marginals.md) | 方法反例 | 即使保留截断除法项，比较权仍可使余和大。不是对真实 $\Lambda$ 或原猜想的反例 |
| 任务 2 | [原 19 节点](DAG19_review.tsv)、[替代依赖表](DAG4.tsv)、[局部格点](partial_grid.csv) | 部分回填，未冻结 | 保留原 ID、依赖、反例和范围，没有把局部证明算成原节点通过 |
| 任务 3 | [验证日志](run_log.txt) | 六个模块实编通过；总证明未完成 | 已有真实多项式域上的线性拆分及唯一性、有限恒等式和整数预算，不含完整谱估计和总定理 |

“数学证明”指所附书面推导，不表示已经由 Lean 或第三方审定。背景对应发布包蓝图 2423–2429、2860、2897–2904，TeX 227–236 及早期包 exp295、301、309。沿用三轮的不可约行列路径；它**不**恢复被反驳的扩大域普遍命题。历史检查：原发布入口缺 exp272/295/313/315，上一轮记录退出 1；exp320 的 $\Delta=0$ 多计、exp327 硬编码 57 与理想模型 63 的区别、旧总装 Lean 失败均未以新证书覆盖。本轮重新核对了原包 SHA、缺失模块与 19 节点依赖，未把旧总入口重新运行成功作为前提。

## 未决量与验收条件

- 记 $c=e+j$，在 $e=182k,\ c=218k,\ j=36k$，两侧与乘积有限特征皆本原，顶位角差深度 $j-1$，且 $H$ 与平方自由 $E$ 互素。现有平方节省为 **0**，不是所需的 $35k$ 或 $36k$。这个整层含 $(1-1/q)^2q^n$ 个加法频率（尚未按角对删减），不是可略去的端点。66 格均出现这个算术缺口，并非 66 个实际核反例。
- 最坏格 $d=b=148k$，若只计给定乘数，$298^{36}<2^{296}<299^{36}$，$351^{35}<2^{296}<352^{35}$，而 $(359593/1000)^{34}<2^{296}$。所以 $35k$ 的平方节省也足以过这条标尺。**299 和 352 均非原题已证门槛**。格点文件均为 $k$ 单位、平方节省，负值表示粗公式劣于平凡界。
- 下一处需要新的分析输入：证明 A1 剩余和（R06）或 Hybrid §5 的和（H02）对真实权逐目标抵消。JointTest §6 精确说明，仅对 (R3) 取绝对值无法补齐；§5 的比较权在模 $J$ 与顶部的完整谱中有两个浅层异常点。真实权的整张联合谱不具有这类异常，尚未把这一差异转化为足够的相消。比较权只是否定某种证明方法。
- 即使这一步解决，K02 也需复核原始外权的范数总预算、是否随频率变化、所有次数与其他块、互素限制、首项和目标编码。特别是两首一积的和首项为 2，逐列改变目标不等于同一 $H$。不可直接推到源文全部 Goldbach/孪生素数命题。K03、L02 在此之前不签发。

## Lean 及可执行复查

| 源文件 | 本轮具名 theorem 条数 | 覆盖 |
|---|---:|---|
| [HalfConductor.lean](HalfConductor.lean) | 13 | Mathlib 有限域多项式消去子、线性拆分、最小模存在、唯一性及统一定理 primitive_window；未打通全部字符对应 |
| [GramPoint.lean](GramPoint.lean) | 26 | 抽象共轭、Gram、双去常量和频差分组恒等式 |
| [SparseUnitary.lean](SparseUnitary.lean) | 16 | 整数绝对值 Schur 界、稀疏版及顶部指数；不是完整复数 Jacobi 界 |
| [OperatorBudget.lean](OperatorBudget.lean) | 13 | 频带、异常行和指定乘数的整数算术 |
| [RectangleBudget.lean](RectangleBudget.lean) | 17 | 不对称窗口、非单位层增益及缺口 |
| [AngleBudget.lean](AngleBudget.lean) | 6 | 角筛精确不等式、端点、整数幂比较 |

共 **91 条**。Lean 4.36.0，Mathlib 清单版本 fc4f59e577feb1a4956671bc04ac18aaaf8cd842。通过临时副本逐条追加公理检查，允许 Lean 标准 propext、Classical.choice、Quot.sound，最终无 sorryAx。没有把纸面分析作为 Lean 公理引入。原 10 份证书和前几轮模块均未计入本轮 91 条。

在本目录下，以可用的 Python 3.12 和已编译 Mathlib 对应的 Lean 4.36.0 运行：

~~~powershell
python -I -B -X utf8 replay.py --mode python
python -I -B -X utf8 replay.py --mode lean --lean PATH_TO_LEAN_EXE --packages PATH_TO_PROJECT/.lake/packages
python -I -B -X utf8 check_progress.py --gate
~~~

[replay.py](replay.py) 可另传 --archive、--early、--prior 核对两原包及三轮包 SHA。最后一条直接运行退出 **2**，表示发布条件不满足；回归驱动核对该拒绝行为本身，退出 0 并不代表通过发布。测试限于固定小例：
- [bands_test.py](bands_test.py) 与 [rect_test.py](rect_test.py)：$\mathbb F_3,n=6$，两个窗口各 729 个频率，纯素幂与实际有号权分别 4,374 个逐目标等式；
- [exceptional_test.py](exceptional_test.py)：E1 的 4,374 个等式，含 486 个 $P\mid H$；
- [jacobi_tests.py](jacobi_tests.py)：7,380 对顶部特征、29,523 个对角项，含特征整除深度；
- [finite_angles_test.py](finite_angles_test.py)：15,339 个有限模纤维值、38,826 个精确导子掩码界；
- [check_progress.py](check_progress.py)：66 个有序格点的整数回算、旧节点保真和替代依赖排序，不会因改动标签签发总定理。

**版本与恢复。** 全部是独立增量，未修改输入包或前几轮文件。原哈希见日志首段，新文件见 [SHA256SUMS.txt](SHA256SUMS.txt)。原 19 节点只在副本增加 round4 列。恢复时使用原 ZIP 或三轮目录即可，无需对旧树执行脚本。日志含本机路径，仅供本地复查。
