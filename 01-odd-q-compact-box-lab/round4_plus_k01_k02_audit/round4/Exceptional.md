# 例外频率的精确回代：不是另一个自由误差项

沿用 [PointwiseBands.md](PointwiseBands.md) 的记号。这里不平均目标，不把 $P\mid E$ 或 $B\mid E$ 当作小概率后丢弃。

## 1. 有限主项在原变量中的像

记 $c_D(W)=\sum_{L\mid(D,W)}|L|\mu(D/L)$，即本原分子之和。设
$$
F_a(X)=\sum_{\deg D=a}\frac{\mu(D)}{\phi(D)}c_D(X),\qquad
L_i=200k-D_i,\quad D_1=d,\ D_2=b,\qquad
F_{\le L}(X)=\sum_{0\le a\le L}F_a(X).
$$
这是实际定义的除法权，不需要逐 $X$ 扫描来证明下式。因为固定 $L'\mid X$ 后其系数绝对值至多
$$ |L'| \sum_{\deg D=a,\ L'\mid D}1/\phi(D)\le q^{o(n)},$$
每层及其任意部分和都满足 Mixed.md 的系数上界，且在非零次数 $O(n)$ 的 $X$ 上为 $q^{o(n)}$。此处 $L_i$ 在 $32k$ 至 $72k$ 之间，可能超过前一附录的 $50k$，但证明除法权与局部相位独立只需 $L_i+c\le Y_i$，恰好恒成立。

固定 $e>182k$，$P\mid E,\ c=e,\ E=PD,\ \deg D=a=e-d$。则 $a\le L_1<\min(d,b)$，$(P,D)=1$，$P\ne B$ 时 $(B,E)=1$。写 $A(E)=\mu(E)/\phi(E)$。有
$$\Delta_1(P,PD)=\frac{q^d}{q^d-1}\frac{\mu(D)}{\phi(D)}.$$
对原素数权，令 $T^{10}_e$ 为此层例外主项乘另一侧误差。利用本原分子求和：
$$
\begin{aligned}
T^{10}_e(P,B)
&=\sum_{\deg D=a}\Delta_1(P,PD)\Big[
 \mathbb E_Z\Lambda(Z)c_P(H-BZ)c_D(H-BZ)
 -A(PD)c_{PD}(H)\Big]\\
&=\frac{q^d}{q^d-1}
 \Big[M(F_a,\Lambda)_{PB}
 -\mathbb E_Z\Lambda(Z)F_a(H-BZ)\Big]
 -\sum_{\deg D=a}\Delta_1(P,PD)A(PD)c_{PD}(H).
\end{aligned} \tag{E1}
$$
这里 $P\ne B$。因为 $c_P(W)=q^d1_{P\mid W}-1$，在匹配格 $X=(H-BZ)/P$，$c_D(PX)=c_D(X)$，且 $q^d q^{-Y_2}=q^{-m}$，所以归一化精确。第二行方括号内第二项只依赖列，最后一项只依赖行。前者因 $H-BZ$ 首一非零而有 $q^{o(n)}$ 界；后者用 $|c_{PD}(H)|\le |P|\tau(H)|(D,H)|$ 和 $\sum_{\deg D=a}|(D,H)|\le q^a\tau(H)$，同样至多 $q^{o(n)}$。故双投影后
$$
\mathcal F\left(T^{10}-\frac{q^d}{q^d-1}
 M\left(\sum_{182k-d<a\le200k-d}F_a,\Lambda\right)\right)
 \le 1_{d=b}q^{-d/2+o(n)}. \tag{E2}
$$
互换行列得 $T^{01}$。例外主项并非随意的对角噪声，而是**恰好 18k 层**的确定除法权。Mixed.md 中的 (M1) 对这些层仍有证明，因为只需 $a<\min(d,b,m)$；最后一层 $a=200k-d$ 的平方节省 $m-a-(d+a-b)_+=0$，没有因此取得全界。

## 2. 正常双误差的原变量表达

定义 $f_i^\circ=\Lambda-F_{\le L_i}$，这是在 $Y_i$ 次首一集合上的权。对**每个** $c\le200k$ 的相位，$X\mapsto PX$ 拉回的最小有限模 $D=E/(E,P)$。若 $j=0$，由 $L_i+\deg D\le Y_i$，所有 $a\le L_i$ 次本原相位与此相位正交，除非两者逐字相同。若 $j>0$，由 $L_i+c\le Y_i$，顶部相位使得内积为零。故 $f_i^\circ$ 的对应系数恰为
$$\epsilon_i+1_{j=0,\ \deg D>L_i}\mu(D)/\phi(D).$$
特别是当 $P\mid E$ 时 $\deg D\le L_1$，**所有例外主项被精确吸收**。不要求 $\Lambda$ 在给定余式上等于它的均值。

在单位行上剩余的主项 $A_i(E)1_{e>L_i}$ 与行无关。若 $P\mid E$ 而 $e>L_i$，为了统一填入这一行无关项，必须扣除 $A_i(E)$，其大小仅为 $q^{-e+o(n)}$，而不是 $q^{-(e-d)+o(n)}$。于是按 PointwiseBands.md §4 的同一分解，(8) 再省 $d$（转置省 $b$），涵盖 $e\le200k$。对角空洞仍按该节单计。结论为
$$
 \mathcal O\left(M(f_1^\circ,f_2^\circ)-T^{00}\right)\le q^{-18k+o(n)}. \tag{E3}
$$

这一步没有免费删除原权的一部分。$L_1+L_2=m$，故 $M(F_{\le L_1},F_{\le L_2})$ 按 CRT 在互素格是常数，只需计对角；另外两块正是 (E2) 及其转置，外加由 (M1) 已控制的低层。具体地，$a\le182k-d$ 时 $m-a-(d+a-b)_+\ge36k$；转置同理。因 $q^d/(q^d-1)=1+O(q^{-d})$，改成系数 1 只花指数小误差。

**故题目所要的逐目标攻关可完全在原变量继续：** 正常项是两个除尽低模主项后的素数权的相关；例外项是两组明确的 18k 层除法权与素数权的相关。它们可以一起抵消；不能从某个分块估计失败推断总和失败。
