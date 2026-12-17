# 固定目标的素数对核：乘法模目标的精确归约与一个联合障碍

**结论边界。** 本文不声称已经控制真实 $\Lambda\Lambda$ 核的逐目标高频。第 1 节把问题精确化成乘法字符的**带相位**二次型。第 2–4 节给出反例：即使保留了 $\Lambda$ 的支集、非负性、所有纯有限乘法特征和的平方根界，以及低导子处整族加法系数的平方和界，投影后的高频仍可没有任何指数节省。反例是特制权，不是 $\Lambda$；第 5 节指出真实权有而该反例没有的混合检验。

## 1. 真实 $\Lambda\Lambda$ 的一条精确归约

取固定奇素数幂 $q$。沿用上一轮不可约行列的记号：
$n=400k,\ d,b\ge128k,\ d,b\le168k,\ m=n-d-b\ge104k$，
$Y_1=n-d,\ Y_2=n-b$，$P\in\mathrm{Irr}_d$，$B\in\mathrm{Irr}_b$。$N_d,N_b$ 分别是两集大小。讨论子族 $H=2J$，其中 $J$ 为 $n$ 次首一不可约。对任意两权定义未归一化核
$$
 K_{P,B}(H)=\sum_{\substack{X\in\mathcal M_{Y_1},\,Z\in\mathcal M_{Y_2}\\PX+BZ=H}} f(X)g(Z).
$$
$\mathcal M_a$ 是 $a$ 次首一集。$P=B$ 时自动为零。记 $G=(\mathbb F_q[T]/J)^\times$，$D=|G|=q^n-1$。因为左端次数为 $n$ 且首项系数为 2，原等式**等价于** $PX\equiv-BZ\bmod J$。所有因子都是单位。写
$$
 F(\chi)=\sum_X f(X)\chi(X),\qquad G_2(\chi)=\sum_Z g(Z)\chi(Z).
$$
则逐项严格有
$$
 K_{P,B}=\frac1D\sum_{\chi\in\widehat G}\chi(-1)\chi(P)\overline{\chi(B)}
                  F(\chi)G_2(\bar\chi). \tag{1}
$$
左右各投掉常量，记投影为 $\Pi_d,\Pi_b$。主特征项消失。特别是 $d=b$、两侧同取实权 $\Lambda$ 时，权因子为 $\chi(-1)|F(\chi)|^2$，而非 $|F(\chi)|^2$。若 $\mathbf u,\mathbf v$ 是正交于常数的单位向量，令
$$
 A_\chi=\sum_P\bar u_P\chi(P),\qquad B_\chi=\sum_B\bar v_B\chi(B).
$$
则 $\sum_\chi |A_\chi|^2=\sum_\chi |B_\chi|^2=D$。普通 Weil 界给 $|F(\chi)|\le n q^{Y_1/2}$，$|G_2(\chi)|\le n q^{Y_2/2}$（非主特征，真实 $\Lambda$）。在 (1) 中对 $A_\chi,B_\chi$ 用 Cauchy 仅给
$$
 \|\Pi_d K\Pi_b\|_{\rm op}\le n^2 q^{(Y_1+Y_2)/2}
 = n^2 q^{(n+m)/2}. \tag{2}
$$
这没有给出所需的 $q^{-0.045n}$ 量级节省。

另一种尝试是把 $-B/P$ 扩到全群。去掉主特征后的核写成 $C(-B/P)$，其中
$$C(r)=D^{-1}\sum_{\chi\ne1}\overline{\chi(r)}F(\chi)G_2(\bar\chi).$$
因 $d+b<n$，非对角的比值 $-B/P$ 两两不同：模 $J$ 交叉相乘即为多项式等式，再用唯一分解。故
$$
 \sum_{P\ne B}|C(-B/P)|^2
 \le\sum_{r\in G}|C(r)|^2
 =D^{-1}\sum_{\chi\ne1}|F(\chi)G_2(\bar\chi)|^2
 \le n^4 q^{n+m}. \tag{3}
$$
当 $d=b$，对角上原核为零，去主项后同为 $-F(1)G_2(1)/D$，总平方代价 $O(N_d q^{2m})$。这一路也没有所需的 $q^{-0.09n}$ 节省。直接改用全群四次矩还有额外问题：当 $d=b,\ f=g=\Lambda$，$C(1)=\sum_X\Lambda(X)^2-q^{2Y_1}/D\gg Y_1 q^{Y_1}$，来自 $X=Z$ 的真对角。$r=1$ 并非当前取样点。不能将其当作一般比值的噪声规模。

## 2. 为反例准备：真正素数对核的未投影均值

本节只用前一轮的联合秩均方及 Hayes 界。为清楚起见，说明为何它们给出
$$
 K_{\Lambda,\Lambda}(2J)=q^m\big(S_q\mathbf 1\mathbf 1^t+E_J\big),\qquad
 \|E_J\|_F=o(\sqrt{N_dN_b}),\qquad
 S_q=\prod_{\ell\ \text{首一不可约}}\left(1-\frac1{\phi(\ell)^2}\right)>0
 \tag{4}
$$
对**比例 $1-o(1)$ 的 $J$** 成立。$\phi(E)=|(\mathbb F_q[T]/E)^\times|$。这不是对给定 $J$ 的下界。

令 $t=76k$。目标上低频指有限最小模 $E$ 的次数 $e$ 加上最高自由位深度 $j$ 满足 $e+j\le t$。加法 Fourier 取平均归一，有限相位作用在完整多项式余数上。对每个互素单元，$K/q^m$ 的目标 Fourier 系数是两侧权在拉回频率的系数乘积（使用低位坐标时另带模长 1 的相位）。因为 $e<d,b$，乘 $P,B$ 在有限模上为单位；首一性使顶部坐标为仿射双射。对同一 $E,j$ 的本原分子与恰深度相位，真实 $\Lambda$ 的拉回系数是
$$
 1_{j=0}\mu(E)/\phi(E)+\epsilon_i,\qquad
 \sum_{\text{该族}}|\epsilon_i|^2\ll n^{O(1)}q^{e+j-Y_i}. \tag{5}
$$
此处及下文所用的标准输入是非主 Hayes 特征的显式公式界
$$
 \big|\sum_{F\in\mathcal M_Y}\Lambda(F)\nu(F)\big|
 \le (\deg R+j)q^{Y/2}
$$
（有限模 $R$、顶部深度 $j$，来源沿用上一轮 sharp_average.md §3 所列 [Gorodetsky §3, (3.5)–(3.7)](https://arxiv.org/pdf/1810.00483#page=8)，未另作文献复核）。(5) 的证明是对模 $E$ 余数和顶部 $j$ 位的局部质量函数先作乘法 Parseval：扣除单位均匀质量后，各乘性系数至多 $O(n q^{-Y_i/2})$，非单位上的 $\Lambda$ 只来自 $E$ 素因子的纯幂，质量 $O(nq^{-Y_i})$。于是质量误差平方和 $O(n^2q^{-Y_i})$。再作加法 Parseval 付出 $q^{e+j}$。单位均匀质量的本原加法系数为 $1_{j=0}\mu(E)/\phi(E)$。这一证明也适用于第 3 节的零主项分量。

固定 $J$ 后，两纯主项相乘，按本原分子求和得到 $\mu(E)$，因为 $J$ 与各 $E$ 互素；故低频主和为
$\sum_{\deg E\le t}\mu(E)^3/\phi(E)^2=S_q+o(1)$，绝对收敛且各局部因子为正。误差按族用 (5) 和 Cauchy 求和：单误差代价至多 $q^{t-\min Y_i/2+o(n)}$，双误差代价至多 $q^{2t-(Y_1+Y_2)/2+o(n)}$，均指数小。低频部分这里逐目标有效。

高频用上一轮 DoubleSieve.md (8) 的联合秩均方：全目标、全首一行列下的归一化高频平方均值至多 $q^{-t}\prod_i\mathbb E\Lambda^2\le n^2q^{-t}$，非互素格置零。限制 $P,B,J$ 均不可约只损 $O(n^3)$。再用 Markov 得到 (4)；若 $d=b$，对角空洞的相对平方成本为 $O(1/N_d)$。**此步只用了不随 $J$ 改变的真实 $\Lambda$。**

## 3. 低导子及纯有限乘法检验都看不见的扭曲

现在固定任一满足 (4) 的 $J$。令 $\rho$ 是模 $J$ 的二次乘法特征，$\psi$ 为 $\mathbb F_q$ 上一个非平凡加法特征，$c(F)$ 为首一多项式的次高系数，规定 $c(1)=0$。定义
$$
 \tau(F)=\rho(F)\psi(c(F)),\qquad h(F)=\Lambda(F)\tau(F).
$$
因 $c(AB)=c(A)+c(B)$，这是一个有限模 $J$ 与无穷位深度 1 的乘性扭曲。

* **纯有限测试。** 对任意有限模 $R$（次数 $O(n)$）的任意特征 $\chi$，包括主特征，$\tau\chi$ 仍有非平凡无穷分量。因此 $|\sum_{\mathcal M_Y}h(F)\chi(F)|\ll n q^{Y/2}$。特别是模 $J$ 取 $\chi=\bar\rho$ 时剩下的无穷位分量仍非主。同样结论适用于 $\bar h$。
* **小模加顶部测试。** 任意有限模 $E$、$\deg E<n$、顶部深度 $j=O(n)$ 的 Hayes 特征乘以 $\tau$ 或 $\bar\tau$ 后仍有非平凡模 $J$ 分量，因为 $(J,E)=1$。故同样有平方根界。由 (5) 的两次 Parseval，$h,\bar h$ 在 $e+j\le t$ 的每个拉回加法族都满足 (5)，但主系数为零。

然而在 $PX+BZ=2J$ 上有
$$
 \rho(X)\rho(Z)=\rho(-B/P),\qquad
 c(X)+c(Z)= [T^{n-1}]H-c(P)-c(B).
$$
故对这一固定目标有**精确等式**
$$
 K_{h,h}(H)_{P,B}
 =\gamma\, r(P)r(B) K_{\Lambda,\Lambda}(H)_{P,B},\quad
 r(A)=\rho(A)\overline{\psi(c(A))},\quad
 \gamma=\rho(-1)\psi([T^{n-1}]H).
 \tag{6}
$$
$\rho$ 为二次字符，故两边使用同一个函数。由 Hayes 界并扣除高次素幂，
$$
 \left|N_a^{-1}\sum_{A\in\mathrm{Irr}_a}r(A)\right|\ll n^{O(1)}q^{-a/2}
 \quad(a=d,b).
$$
于是 (4) 的常量矩阵被变为几乎正交于常量的秩一矩阵。对 (6) 取左右投影，用误差的 Frobenius 范数控制算子范数，得
$$
 \|\Pi_d K_{h,h}(2J)\Pi_b\|_{\rm op}
 \ge(S_q-o(1))q^m\sqrt{N_dN_b}. \tag{7}
$$
对 $h,h$ 的低频部分，(5) 只有双误差，因此逐单元至多 $q^{m+2t-(Y_1+Y_2)/2+o(n)}$，远小于 (7) 所需的尺度。**把低频实际扣掉后，(7) 仍成立。** 扣低频是把 $h$ 固定不变视作目标变量上的卷积，再在 $H=2J$ 处取值；不是对每个新目标重选权后做 Fourier 变换。

## 4. 同一个非负实权也能产生障碍

对五次单位根 $\zeta$ 令
$$
 f_\zeta(F)=\Lambda(F)\big(1+\tfrac12\operatorname{Re}(\zeta\tau(F))\big).
$$
两侧取同一 $f_\zeta$。它与 $\Lambda$ 支集相同，夹在 $\Lambda/2$ 与 $3\Lambda/2$ 之间；模 $J$ 的主和为 $q^Y+O(nq^{Y/2})$。第 3 节两类测试中，它与 $\Lambda$ 的和相差 $O(nq^{Y/2})$，故所有单字符平方根界及由这些界推出的任意固定阶绝对矩上界保持不变（容许多项式因子）。低导子族的主项仍为 (5) 中的同一主项，误差仍满足 (5)。

记 $K^{>t}$ 为减掉低频的核。由双线性和五次单位根正交，
$$
 \frac15\sum_{\zeta^5=1}\zeta^{-2}K^{>t}_{f_\zeta,f_\zeta}(2J)
 =\frac1{16}K^{>t}_{h,h}(2J).
$$
所以至少一个 $\zeta$ 满足
$$
 \|\Pi_d K^{>t}_{f_\zeta,f_\zeta}(2J)\Pi_b\|_{\rm op}
 \ \ge\ (S_q/16-o(1))q^m\sqrt{N_dN_b}.
 \tag{8}
$$
平方后，Frobenius 范数下界也是 $q^{n+m-o(n)}$。若再除去 $Y_1Y_2$，只损多项式。这里改变的是输入权，**不是发现真实 $\Lambda$ 在某个目标上的反例**。

## 5. 这排除了什么，还能用什么

(7)–(8) 排除的是如下推理：仅由模目标的纯乘法 Weil 上界及其绝对矩，再加低导子加法族控制、支集、非负性，就能推出逐目标高频的指数节省。权随选中的 $J$ 构造，因此也不与真实权的全目标平均定理冲突。

更强的一类测试确实可以识别本例：同时允许大有限模 $J$ 和顶部深度 1，取混合特征 $\bar\tau$ 即可。因为 $\bar\tau$ 非主且 $\bar\tau^2$ 的顶部部分仍非主（奇特征），
$$
 \sum_{\mathcal M_Y} f_\zeta(F)\bar\tau(F)
   =\tfrac{\zeta}{4}q^Y+O(nq^{Y/2}),
$$
而真实 $\Lambda$ 在该混合检验下只有 $O(nq^{Y/2})$。因此不能把本例说成排除了全部 Hayes 检验。实际所需的新输入，是使 (1) 中 $\chi(-1)F(\chi)G_2(\bar\chi)$ 对稀疏行列谱有额外抵消的估计，或充分利用上述大模与顶部的联合信息；本文未证明这一步。

