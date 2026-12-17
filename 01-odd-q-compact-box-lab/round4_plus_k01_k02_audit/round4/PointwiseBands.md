# 逐 H 的角算子界：从 76k 推进到 182k，并定位剩下的频率

## 1. 对象和结论

固定奇素数幂 $q$。取 $k\to\infty,\ n=400k,\ d=4ik,\ b=4lk,\ i,l\ge32,\ i+l\le74$，$m=n-d-b,\ Y_1=n-d,\ Y_2=n-b$。行、列分别为 $P\in{\rm Irr}_d,\ B\in{\rm Irr}_b$。$H$ 是**任意**首项 $2T^n$ 的目标。权可取纯 $\Lambda$，或两侧原有号权
$$w_i=(\Lambda-I_{a,i}+I_{b,i})/Y_i,\qquad s_i=U_i+V_i\le 50k,$$
其中 $I_a,I_b$ 的定义见 [混合项附录 M.4](Mixed.md)；纯 $\Lambda$ 记 $s_i=0$。设
$$M_{PB}(H)=1_{P\ne B}\ q^{-m}\sum_{PX+BZ=H}f(X)g(Z),\qquad
 X\in\mathcal M_{Y_1},\quad Z\in\mathcal M_{Y_2}.$$
$\mathcal M_a=T^a+V_a$，$V_a$ 是次数 $<a$ 的多项式空间。$Q_U,Q_V$ 是各自消常数的正交投影，可以依赖 $H$；先分频后投影。范数记
$$\mathcal O(A)=q^{-(d+b)/2}\|Q_U A Q_V\|_{\rm op},\qquad
\mathcal F(A)=q^{-(d+b)/2}\|Q_U A Q_V\|_F.$$
换用不可约数目归一只差多项式。若照旧用未归一核 $K=q^m M$，两范数应除以 $q^{(n+m)/2}$。

按目标 $H$ 的加法频率分族。族 $(E,j)$ 的最小有限模 $E$ 首一，$e=\deg E$，最高自由系数深度恰为 $j$，记 $c=e+j$。$L_t$ 为 $c\le t$ 的部分，$R_t=M-L_t$，与上一轮相同。下列上界不平均 $H$：

**定理 1（逐目标频带）。** 对上述权，包括两侧 $U_i=V_i=n/16$，有
$$
\sup_H\mathcal F(L_{154k}-L_{76k})\le q^{-18k+o(n)},\qquad
\sup_H\mathcal O(L_{182k}-L_{76k})\le q^{-18k+o(n)}. \tag{1}
$$
把两式中的 $L_{76k}$ 换成零也成立。设 $\mathcal C$ 取所有满足
$$
c\le200k,\quad c+s_i\le Y_i\ (i=1,2),\qquad e\le182k
$$
的族，其总算子也满足同一 $\mathcal O$ 界。特别地，纯 $\Lambda$ 或 $s_i\le32k$ 时，完全不必限制 $j$，只需 $c\le200k,\ e\le182k$。

**定理 2（更细的剩余式）。** 对两边纯 $\Lambda$，去掉一个逐 $H$ 满足 $\mathcal O\le q^{-18k+o(n)}$ 的矩阵后，余下恰好是 §6 的三个显式和：
1. $e+c>382k$ 且 $P,B$ 均为模 $E$ 单位的双误差；
2. $j=0,\ 182k<e\le200k,\ E=PD$ 的例外主项乘第二侧误差；
3. 转置的例外主项。

这些结论是对原高导子余项的一部分给出逐点幂次节省，**不是对整个 $R_{76k}$ 的上界**。最坏格 $\min(d,b)=148k$，$2^{296}<300^{36}$，所以已经处理的频段在乘 $2^{\min(d,b)}$ 后仍可对 $q\ge300$ 指数衰减。算子界可控制任意两个给定外向量的双线性式；不能把它当成同样指数的 Frobenius 界。本文没有用 G₂ 的不成立的逐纤维 Fourier 上界。

## 2. 频率分解直到 n/2 的端点

固定非平凡加法特征 $\psi$，用 $\mathbb F_q$ 线性泛函经 $\psi$ 参数化全部加法特征。$r=n/2$。对任意 $V_n$ 上频率 $\theta$，线性映射
$$V_{r+1}\to V_r^*,\quad D\mapsto [z\mapsto\theta(Dz)]$$
有非零核。取其中非零多项式归一成首一，记为 $D$。$\theta$ 仅依赖于模 $D$ 余式和最高 $r-\deg D$ 位，因为两者共同的核恰为 $DV_r$。约去有限相位的公因子，并去掉不用的顶位后得 $E,j$，$e+j\le r$。两种表示若相同，可以同时指定两个有限模的最小公倍式余数和顶端 $\max(j,j')$ 位：因为
$$\deg [E,E']+\max(j,j')\le e+e'+\max(j,j')\le 2r=n.$$
故最小表示唯一。不必损失 $3r$。对 $t\le r$，深度和 $\le t$ 的频率数为 $q^{2t}$：次数 $e$ 的本原分子数总和为 $1$（$e=0$）或 $(1-1/q)q^{2e}$（$e>0$），每个可配 $q^{t-e}$ 个顶端相位。用 $\sum_{D\mid E}\phi(D)=|E|$ 即得前一计数。全频都已计入。

用全多项式余式和最高自由位写相位。对非互素格始终置零；互素格的卷积反演是
$$
 M_{PB}(H)=\sum_{E,j}\sum_{\theta\in\Theta_{E,j}}
  \psi_\theta(H)\ a_P(\theta)\,b_B(\theta),
\quad
 a_P(\theta)=\mathbb E_X f(X)\overline{\psi_\theta(PX)},\quad
 b_B(\theta)=\mathbb E_Z g(Z)\overline{\psi_\theta(BZ)}. \tag{2}
$$
$\psi_\theta$ 对 $n$ 次多项式各系数作线性评价，有限模相位作用在完整余式，顶部相位只取自由系数。各个首项的常相位在 $H-PX-BZ$ 中抵消。按加法正交，总因子 $q^{n-Y_1-Y_2}=q^{-m}$。这不是在目标上取 Parseval；以下保留 $\psi_\theta(H)$，只用它的模为 1。

## 3. 每个模的角算子估计

令 $Q=q^c$（本节临时记号）。局部坐标为 $X\bmod E$ 与 $T^{-Y_1}X\bmod T^{-(j+1)}$ 的前 $j$ 个自由位。加法上是大小 $Q$ 的向量空间，单位部分乘法群为
$$G=(\mathbb F_q[T]/E)^\times\times(1+u\mathbb F_q[u])/(1+u^{j+1}\mathbb F_q[u]),\quad u=T^{-1},$$
第二因子指截断主单位群。$|G|=\phi(E)q^j=q^{c-o(n)}$，$E=1$ 采用平凡有限群。首一 $P$ 对局部坐标的作用为模 $E$ 相乘和反向首部相乘。$(P,E)=1$ 时是乘法群平移，亦是全加法坐标的仿射双射。

设 $\delta_i$ 为 $\Lambda$ 在局部坐标的质量分布减去单位群上的均匀概率分布，质量采用 $\mathbb E_{X\in\mathcal M_{Y_i}}$。对每个乘性特征（未归一和），
$$
 \left|\sum_{z\in G}\delta_i(z)\chi(z)\right|
 \le q^{-Y_i/2+o(n)}. \tag{3}
$$
对非主特征用 [Gorodetsky §3.1.2 式 (3.8)](https://arxiv.org/pdf/1810.00483#page=8) 的 Hayes–Weil 界，模数不必平方自由。主特征误差与非单位总质量至多 $O(n q^{-Y_i})$，因为 $\sum\Lambda=q^{Y_i}$，且不互素的素幂只来自 $E$ 的素因子。

对于 $w_i$，乘 $P$ 后若有限导子约分成 $F=E/(P,E)$，最高位深度仍为 $j$。当 $c+s_i\le Y_i$，每个次数 $\le s_i$ 的除法条件与导子和顶位可按最小公倍式计数。于是 $a_P$ 分为
$$
 a_P(\theta)=1_{j=0}A_1(F)+\epsilon_1(P,\theta).
$$
对 $\Lambda$，$A_i(F)=\mu(F)/\phi(F)$；对 $w_i$，
$$
 A_i(F)=Y_i^{-1}\left(\mu(F)/\phi(F)
       -\sum_{D:F\mid D}\frac{c_{i,D}}{|D|}\right),
\qquad I_{a,i}-I_{b,i}=\sum_{D\mid X}c_{i,D}.
$$
所有 $A_i(F)$ 都满足 $|A_i(F)|\le q^{-\deg F+o(n)}$，因为每个系数至多 $O(n)$。上式使用**全余式**相位；对 $j=0$，乘一个单位不会多出平移相位。$\epsilon_i$ 就是 $\delta_i$ 的加法 Fourier 和（$w_i$ 情形再除 $Y_i$），在相应拉回频率上取值。第二侧公式将 $P$ 换为 $B$。

**角算子引理。** 令 $D_1=d,D_2=b$。将 $\epsilon_i$ 只限于单位行，非单位行填零，形成行索引为不可约多项式、列索引为 $\theta\in\Theta_{E,j}$ 的矩阵 $T_i$。计数范数下
$$
q^{-D_i/2}\|T_i\|_{\rm op}
 \le q^{-Y_i/2+(c-D_i)_+/2+o(n)}. \tag{4}
$$
证明：先用 $G$ 全群作行表，局部单位作列，矩阵为 $\delta_i(g^{-1}z)$。乘法 Fourier 对角化和 (3) 给谱范数 $q^{-Y_i/2+o(n)}$。右乘未归一加法 Fourier 矩阵（零延拓到非单位坐标），代价 $\sqrt Q$；再限制频率列不会增加谱范数。相同 $g$ 在 $D_i$ 次首一行中至多重复 $q^{(D_i-c)_+}$ 次，因为指定余式和顶部的共同差空间维数为 $(D_i-c)_+$。除以 $q^{D_i/2}$ 即为 (4)。非单位质量的每个系数至多 $O(nq^{-Y_i})$，直接用 Frobenius 估计后至多 $O(nq^{c/2-Y_i})$，因 $c\le Y_i$ 足够。这里的乘法 Fourier 只用于局部坐标，并非对目标做均值。

另一个需要的估计，包括 $P\mid E$：
$$
\Big(\sum_{\theta\in\Theta_{E,j}}|\epsilon_i(P,\theta)|^2\Big)^{1/2}
 \le q^{(c-Y_i)/2+o(n)}. \tag{5}
$$
对约分后的模 $F$ 用 (3) 和两次 Parseval，得总平方 $\le q^{\deg F+j-Y_i+o(n)}$。提升回 $E$ 时每个频率至多重复 $q^{e-\deg F}$ 次；顶位三角变换可逆。常相位不改绝对值。这证明 (5)。

## 4. 投影、异常行与对角空洞

写 $A_i=1_{j=0}A_i(E)$，即统一使用未约分的主项。定义
$$
u_P=a_P-A_1=\epsilon_1(P,\theta)+1_{P\mid E,\ j=0}\Delta_1(P,E),\qquad
\Delta_1=A_1(E/P)-A_1(E),
$$
右边同理为 $v_B$。每个互素格
$$a_P b_B=A_1A_2+A_2 u_P+A_1 v_B+u_P v_B.$$
前三项在填满矩阵后分别为常数、只看行、只看列，双投影精确消掉。若 $d=b$，只需减回这三项在 $P=B$ 的对角。对每个固定 $P$：
- 纯主项对各 $(E,0)$ 绝对求和至多 $q^{o(n)}$，因为 $q^{2e}q^{-2e}=1$；
- $A_2\epsilon_1$ 对每模用 (5) 与 Cauchy，再求和至多 $q^{t-Y_1/2+o(n)}$，$t$ 是所用最大 $c$，另一侧类同；
- $A_2\Delta_1$ 仅在 $P\mid E$ 出现，次数 $e$ 层至多 $q^{e-d}q^e q^{-e}q^{-(e-d)+o(n)}=q^{o(n)}$。
即使 $t=200k$，归一化 Frobenius 对角损失也至多 $q^{-d/2}(1+q^{t-(n-d)/2})q^{o(n)}$。**注意**在 $t=200k$ 此粗 Frobenius 界只给 $q^{o(n)}$，故大范围取算子范数，此时对角因子是 $q^{-d}$，节省至少 $d/2$；在 $t\le154k$ 取 Frobenius 也够。

下面处理 $u_P v_B$。两个不同的不可约行列不可能同时除 $E$，因为 $e\le200k<d+b$。若 $P=B$ 且两者整除 $E$，该格从始至终为零；**绝不补入两个例外主项的乘积**。

**正常行列。** 两侧均为单位时，逐模矩阵为
$T_1\,{\rm diag}(\psi_\theta(H))\,T_2^{\mathsf t}$，故同一 $e,j$ 的全部 $E$ 合计至多
$$q^{-r/2+o(n)},\qquad
 r=n+m-2e-(c-d)_+-(c-b)_+. \tag{6}$$
这来自 (4)、算子范数次乘性及 $q^e$ 个模数的三角不等式。要 Frobenius 界，可在逐模时乘 $q^{\min(c,d,b)/2}$，因为秩不超过三者对应的大小。$P=B$ 时删去单位对角，算子范数至多乘 2，Frobenius 不增，秩估计放在删对角之前。

**例外 $P\mid E$。** 先固定 $P$，次数 $e$ 的模仅有 $q^{e-d}$ 个。对每模，按 $B$ 取 $q^{-b/2}$ 归一行长，(4) 和 (5) 给出 $\epsilon_1\epsilon_2$ 的总预算
$$ q^{e-d+(c-Y_1)/2-Y_2/2+(c-b)_+/2+o(n)}. \tag{7}$$
这里 (7) 已计入全部 $q^{e-d}$ 个模。此界一致于 $P$，故给出同样的归一化 Frobenius 界；不再乘 $q^d$。主差乘误差只在 $j=0,\ c=e$，用 $|\Delta_1|\le q^{-(e-d)+o(n)}$，得到
$$ q^{e-d+c/2-(e-d)-Y_2/2+(c-b)_+/2+o(n)}
  = q^{(c-n+b+(c-b)_+)/2+o(n)}. \tag{8}$$
$B\mid E$ 时互换 $d,b$。例外行的另一侧只取单位，这已自动排除 $P=B$。

## 5. 精确预算和完整性

若 $c\le154k$，则 $r-\min(d,b,c)\ge36k$：若 $c\ge\max(d,b)$，左边 $=2n-2(e+c)-\min(d,b)\ge800k-616k-148k$；若只有一个超过或两个都不超过相应行列次数，左边 $\ge n+m-2e-c\ge42k$。故 (6) 达到所需 Frobenius 节省。若 $e+c\le382k$，则 $r\ge36k$：在 $c\ge\max(d,b)$ 时恰为 $2n-2(e+c)$，其余情况可把 $c,e$ 一同增至 $\max(d,b)\le168k$ 来比较。(7) 在 $c\le200k$ 时始终达标。(8) 在 $e=c\le182k$ 时达标；$c<b$ 时用 $b\le168k$。对角已在 §4 单计。所有层数只损多项式。适用 (1) 时 $182k+s_i\le232k\le Y_i$。由此证明定理 1；这些估计适用于所述条件内任意完整族的子集，不需要按 $H$ 平均。

## 6. 明列没有控制的部分（纯 Λ）

写 $\lambda_P(\theta)=\mathbb E_X\Lambda(X)\overline{\psi_\theta(PX)}$，$\epsilon_P=\lambda_P-1_{j=0}\mu(E/(P,E))/\phi(E/(P,E))$，列侧同理。以下从头就把 $P=B$ 置零。式 (2) 中仍欠逐目标抵消的是
$$
\begin{aligned}
T^{00}_{PB}&=\sum_{\substack{e+j\le200k,\ 2e+j>382k\\(PB,E)=1}}\ 
 \sum_{\theta\in\Theta_{E,j}}\psi_\theta(H)\epsilon_P(\theta)\epsilon_B(\theta),\\
T^{10}_{PB}&=\sum_{\substack{182k<e\le200k,\ j=0\\P\mid E,\ B\nmid E}}
  \Delta_1(P,E)\sum_{\theta\in\Theta_{E,0}}\psi_\theta(H)\epsilon_B(\theta),\\
T^{01}_{PB}&=\text{转置对应项}.
\end{aligned}
$$
外和包含所有相应首一 $E$。前一式必有 $e>182k,\ j<18k$，但这不意味着只有很少的频率。仅 $e=200k,\ j=0$ 的本原族就有 $(1-1/q)q^n$ 个频率。其正常项按 (6) 直接估算只给指数 0。其余各项已由 §4–5 控制，证明定理 2。对任意 $s_i\le14k$，由 Mixed.md 的逐目标界和 (1) 分别用于纯素核及有号核，同样的三项除以 $Y_1Y_2$ 后就给出了有号 $R_{76k}$，差的投影算子范数 $\le q^{-18k+o(n)}$。对 $s_i=50k$，不能用这个最后的替换。

**实际量词。** 不可约行列、原目标、双投影是必要限定。定理 2 给出替代 G₂ 的一条明确算子归约，但未证明最后三项之和的一致节省。即使这些算子估计完成，也仍须核对外层权与原问题之间的全部损失。
