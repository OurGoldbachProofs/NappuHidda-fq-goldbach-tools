# 例外项的局部分布障碍：正性、真因子一致性和分模 RH 仍不足

本文只讨论 [PointwiseBands.md](PointwiseBands.md) §6 的 $T^{10}$ 及 [Exceptional.md](Exceptional.md) 式 (E1) 第一行。**这是局部数据假设的反例，不是 $\Lambda$ 的反例，也不是同一个全局权的反例。** 末节给出不能由全局权实现的严格证明。

## 1. 精确命题

取同样的 $n=400k$、$d,b$、奇素数幂 $q$，记 $Y=Y_2=n-b$。令
$$
e=200k,\qquad s=e-d\in[32k,72k],\qquad H=2J,\quad J\in{\rm Irr}_n .
$$
对每个首一 $A$、$\deg A\le e$，给出模 $A$ 的局部概率质量 $p_A$，非单位处为零。记 $G_A=(\mathbb F_q[T]/A)^\times$，$p_A^0=1_{G_A}/\phi(A)$，$\delta_A=p_A-p_A^0$。在 $T^{10}$ 中把第二侧的局部误差换成 $\delta_A$ 的加法变换，即定义
$$
\widetilde T_{PB}=1_{P\ne B}\frac{q^d}{q^d-1}
\sum_{182k-d<\deg D\le s}\frac{\mu(D)}{\phi(D)}
\sum_{z\bmod PD}\delta_{PD}(z)c_{PD}(H-Bz),\quad
c_A(W)=\sum_{L\mid(A,W)}|L|\mu(A/L).
\tag{L1}
$$
这是局部模型中的整个 $T^{10}$，不必在不同模数下共用一个 $Z$。当 $P\ne B$ 时 $B$ 自动与 $PD$ 互素，且 $H$ 为单位。投影取各自到常向量正交补的正交投影 $Q_U,Q_V$；这里没有 $P\mid H$、$B\mid H$ 的行列。

**命题。** 存在局部分布族同时满足：

1. $\tfrac12 p_A^0\le p_A\le\tfrac32p_A^0$；若 $A'\mid A$，则 $p_A$ 推到模 $A'$ 恰为 $p_{A'}$。
2. 对所有乘性特征，包括主特征，
$$
\left|\sum_{z\in G_A}\delta_A(z)\chi(z)\right|
\ll_q q^{-Y/2}.
\tag{L2}
$$
主特征的左边为零。若还要求 $j>0,\ \deg A+j\le e$ 的局部数据，可在这些坐标上全取均匀单位质量，兼容性和同样的界保持成立。
3. 只改动 $\deg A=e$ 的某些模数，即可达到
$$
k^{-2}\ll_q q^{-(d+b)/2}\|Q_U\widetilde T Q_V\|_{\rm op}
\le q^{-(d+b)/2}\|Q_U\widetilde T Q_V\|_F\ll_q k^{-2}.
\tag{L3}
$$

因此，仅假设这些局部条件，哪怕完整保留 $D$ 的求和符号、全体乘性特征间的正交关系和行列双去均值，也推不出任何固定指数的节省。该结论不排除利用**同一全局序列**的大筛、转置或其他方法。

## 2. 局部族构造

取偶数大小的子集 $\mathcal P\subset{\rm Irr}_d,\ \mathcal B\subset{\rm Irr}_b$，大小分别记 $N_P\asymp q^d/d,\ N_B\asymp q^b/b$。当 $d=b$ 时分取不相交的两部分；否则天然不交。记 $\mathcal D={\rm Irr}_s$。所用计数来自 $\# {\rm Irr}_r=r^{-1}\sum_{h\mid r}\mu_{\mathbb Z}(h)q^{r/h}$。只对
$$
\mathscr A=\{A=PD:P\in\mathcal P,\ D\in\mathcal D\}
$$
施加扰动。因 $s<\min(d,b)$，分解唯一。行上取任意均衡符号 $u_P\in\{\pm1\}$。列上选均衡符号 $v_B$，使
$$
\left|\sum_{B\in\mathcal B}v_B\chi(B)\right|\le C_q\sqrt{nN_B}
\quad(A\in\mathscr A,\ \chi\in\widehat G_A).
\tag{L4}
$$
事实上，列两两配对，每对独立随机取 $(+1,-1)$ 或 $(-1,+1)$。实部和虚部都是独立符号与绝对值不超过 2 的系数的和；由 $\cosh t\le e^{t^2/2}$ 和指数 Markov 界，单项超限概率至多 $4\exp(-C_q^2n/8)$。共有至多 $q^{2e}=q^n$ 项，取足够大的固定 $C_q$ 即得。

对 $A=PD\in\mathscr A$，在 $G_A=G_P\times G_D$ 上记 $E_P,E_D$ 为分别平均相应坐标的算子，$\Pi_A=(I-E_P)(I-E_D)$。它是到两个分量均非主的乘性特征所张子空间的正交投影。定义
$$
h_A(H/B)=v_B\ (B\in\mathcal B),\qquad h_A=0\ \text{于其余单位},\qquad
\delta_A=\tfrac18q^{-e}u_P\mu(D)\Pi_A h_A.
\tag{L5}
$$
这里 $H/B$ 在模 $A$ 单位群中计算；$B$ 次数小于 $e$ 且与 $A$ 互素，故各取值点互异。非单位上的扰动、其他模数的扰动一律为零。

$\|\Pi_A h_A\|_\infty\le4$，而 $\phi(A)\le q^e$，故正性和所述上下界成立。扰动在每个真因子上边际均为零；均匀单位分布在因子下推仍为均匀单位分布。所改动的模都已达到最大次数，不需要检验其严格扩模。对非本原乘性特征，扰动系数为零；对本原特征，由 (L4) 和 $\chi(H/B)=\chi(H)\overline{\chi(B)}$，其大小
$$
\ll_q q^{-e}\sqrt{nN_B}\ll_q q^{-e+b/2}=q^{-Y/2}.
$$
非单位质量为零，因而满足局部估计所需的非单位质量上界，但不声称再现实际素幂质量。

## 3. 双去均值仍然饱和

按计数 $\ell^2$ 范数有 $\|h_A\|_2^2=N_B$。非本原特征占比至多 $1/(q^s-1)+1/(q^d-1)$。由乘法 Parseval 和 (L4)，对每个改动的模，
$$
\|\Pi_A h_A\|_2^2\ge N_B-O_q(nN_B q^{-s})\ge N_B/2
$$
对充分大的 $k$ 成立。又因扰动的真因子边际为零，(L1) 的内和只有 $L=A$ 留下，即 $q^e\delta_A(H/B)$。故当 $P\in\mathcal P,\ P\ne B$，
$$
\widetilde T_{PB}
=\frac{q^d}{8(q^d-1)}u_P
\sum_{D\in\mathcal D}\frac{(\Pi_{PD}h_{PD})(H/B)}{q^s-1}.
\tag{L6}
$$
其余行全零。所有格绝对值 $\ll_q \#\mathcal D/(q^s-1)\ll_q 1/s$，乘矩阵大小平方根并正规化即得 (L3) 上界；正交投影不增 Frobenius 范数。

把 $u,v$ 在选定行列外补零，分别除以 $\sqrt{N_P},\sqrt{N_B}$ 即得已在投影像内的单位向量。两支集不交，故无需补回对角项。代入 (L6)，用
$$
\sum_{B\in\mathcal B}v_B(\Pi_A h_A)(H/B)
=\langle h_A,\Pi_A h_A\rangle=\|\Pi_Ah_A\|_2^2
$$
得归一化算子范数至少
$$
\frac{q^d}{16(q^d-1)}q^{-(d+b)/2}
\sqrt{N_P N_B}\frac{\#\mathcal D}{q^s-1}
\gg_q \frac{1}{s\sqrt{db}}\gg_q k^{-2}.
$$
这里两次 $\mu(D)$ 是同一个真实符号，已经相乘为 1。结论只要求存在上述标准投影；并非对所有可能的更小投影都给出下界。

## 4. 为什么不能误作全局反例

即便允许有号权，这组 $p_A$ 也不可能是同一 $\mathcal M_Y$ 上质量的余式边际。取次数 $e-1,e$ 的两个不同不可约模 $R,S$，它们均未扰动。找 $U,V$ 使 $US-VR=1$。定义 $\mathbf e(f)=\psi([T^{-1}]f)$，其中 $\psi$ 是 $\mathbb F_q$ 的非平凡加法特征，系数在无穷远展开。由于 $\deg(RS)-Y=b-1\ge2$，逐个 $Z\in\mathcal M_Y$ 都有
$$
\mathbf e(UZ/R)=\mathbf e(VZ/S).
$$
然而两边按相应局部分布取均值却分别为 $-1/(q^{e-1}-1)$ 和 $-1/(q^e-1)$。这是不同模数间的**同频约束**，不由真因子一致性推出。

更强的是，**扰动 $\delta$ 本身**也不能由一个全局有号权实现，故不能直接把它加到真实 $\Lambda$ 上。取任一 $A\in\mathscr A$。因 $\delta_A\ne0$ 且真因子边际全零，存在模 $A$ 本原加法特征 $\mathbf e(aZ/A)$ 对 $\delta_A$ 的和非零。记 $R$ 为 $a^{-1}\bmod A$ 的次数 $<e$ 代表。下面构造非零 $\tau$，$\deg\tau\le k$，使
$$
A'=A+(\tau R\bmod A)
$$
有次数 $\le k$ 的非平凡因子，从而 $\deg A'=e$ 且 $A'\notin\mathscr A$。

- 若 $e-\deg R\le k$，取 $\tau=T^{e-\deg R}/\operatorname{lc}(R)$，则 $A'=\tau R$ 可被 $T$ 整除。
- 否则选一个不整除 $AR$ 的 $k$ 次不可约 $L$（由不可约计数，对充分大的 $k$ 存在），取 $\tau\equiv-A/R\bmod L$、$\deg\tau<k$。此时 $\tau R$ 不需对 $A$ 约减，$L\mid A'$。

令 $a'=(aA'-\tau)/A$，由构造是多项式。因 $Y+\deg\tau\le 2e-2$，
$$
\mathbf e(aZ/A)=\mathbf e(a'Z/A')\qquad(Z\in\mathcal M_Y).
$$
左边在扰动下的和非零，右边因 $\delta_{A'}=0$ 为零，矛盾。可见本模型精确指出的是分模方法的缺口，不是实际 $T^{10}$ 的下界。
