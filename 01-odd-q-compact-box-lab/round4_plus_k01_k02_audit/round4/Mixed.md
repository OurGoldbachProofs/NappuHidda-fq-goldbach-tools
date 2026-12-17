# 附录 M｜逐目标的混合项：小模数一侧与另一侧的 Λ

**结论。** 在不可约行列、互素格保留、非互素格置零的原核上，若至少一侧为 Vaughan 的 $I_a$ 或 $I_b$，可用等差数列的乘法特征均方得出逐 $H$ 界。两侧截断之和分别不超过 $0.035n$ 即可一致节省归一化**平方**的 $0.09n$ 个 $q$ 指数。取 $U_i=V_i=1$，则最坏节省为 $0.16n-o(n)$。不包含纯 $\Lambda\times\Lambda$，也没有把只在互素矩阵上成立的结果用于所有合数行列。

## M.1 定义和精确节省

固定奇素数幂 $q$，$n=d+b+m$，$Y_1=b+m,\ Y_2=d+m$。设 $d,b\ge0.32n$、$d+b\le0.74n$，$H\in2T^n+V_n$ 任取，$V_n$ 表示次数小于 $n$ 的多项式。$P,B$ 分别遍历 $d,b$ 次首一不可约多项式。定义
$$
M(f,g)_{PB}=1_{P\ne B}\,q^{-m}
\sum_{\substack{X\in\mathcal M_{Y_1}, Z\in\mathcal M_{Y_2}\\PX+BZ=H}} f(X)g(Z),
\qquad
\mathcal E(M)=q^{-d-b}\|\mathcal Q_U M\mathcal Q_V\|_F^2.
$$
两投影可依赖 $H$，要求为正交投影且消去各自的常向量。把 $q^{d+b}$ 换成不可约对总数只差多项式。取
$$
F_i(W)=\sum_{\substack{D\mid W\\\deg D\le s_i}} c_{i,D},\quad
|c_{i,D}|\le q^{o(n)},\qquad 0\le s_i\le n/8.
$$
所有因子都取首一，系数对行列共同，且上界一致。记
$$
\sigma_1=m-s_1-(d+s_1-b)_+,\qquad
\sigma_2=m-s_2-(b+s_2-d)_+,\quad x_+=\max(x,0).
$$
则
$$
\begin{aligned}
\mathcal E(M(F_1,\Lambda))&\le q^{-\sigma_1+o(n)}+1_{d=b}q^{-d+o(n)},\\
\mathcal E(M(\Lambda,F_2))&\le q^{-\sigma_2+o(n)}+1_{d=b}q^{-d+o(n)},\\
\mathcal E(M(F_1,F_2))&\le 1_{d=b}q^{-d+o(n)} .
\end{aligned}\tag{M1}
$$
可另把 $P\mid H$ 或 $B\mid H$ 的行列清零；此时各行右端再加 $q^{-\min(d,b)+o(n)}$ 即可。不要求 $H$ 平方自由。

## M.2 混合项的证明

只证第一式。固定 $P$、次数 $e\le s_1$ 的 $D$ 和 $B\ne P$。记 $A=PD,\ a=d+e,\ Y=Y_2$。因 $e<\min(d,b)$，有 $(P,D)=(B,A)=1$。条件 $D\mid X$ 等价于
$$
Z\equiv H B^{-1}\pmod A,\qquad Z\in\mathcal M_Y.
$$
得到 $Z$ 后 $X=(H-BZ)/P$ 唯一；首项 $2-1=1$ 保证其首一且次数正确。$Y-a=m-e>0$。

**非单位情形。** 若 $(H,A)\ne1$，取其任意不可约因子 $\ell$。则 $\ell\mid Z$；在全部首一 $Y$ 次多项式中，能有 $\Lambda(Z)\ne0$ 的此类 $Z$ 至多一个，即 $\ell^{Y/\deg\ell}$（若幂次为整数）。故该 $D$ 的归一化贡献绝对值不超过 $Yq^{-m}$。所有 $D$ 合并后平方代价不超过 $q^{-2(m-s_1)+o(n)}$，因 $2(m-s_1)\ge\sigma_1$ 足够。此处包含 $P\mid H$；$B\mid H$ 不妨碍模 $PD$ 求逆。

**单位情形。** 设 $(H,A)=1$，在 $(\mathbb F_q[T]/A)^\times$ 上令
$$
L_A(v)=q^{-m}\sum_{\substack{Z\in\mathcal M_Y\\Z\equiv v\bmod A}}\Lambda(Z),\qquad
J_A=\frac{q^{-m}}{\phi(A)}\sum_{\substack{Z\in\mathcal M_Y\\(Z,A)=1}}\Lambda(Z).
$$
对非主模 $A$ 乘法特征（含非本原），由函数域 Dirichlet/Weil 界
$|\sum_{\mathcal M_Y}\Lambda(Z)\chi(Z)|\le a q^{Y/2}$。这是 [Gorodetsky §3, (3.5)–(3.7)](https://arxiv.org/pdf/1810.00483#page=8) 的有限模情形；非本原的遗漏欧拉因子逆根模至多 $1$。在单位群上 Parseval 给出
$$
\frac1{\phi(A)}\sum_{v\in(A)^\times}|L_A(v)-J_A|^2
=\frac{q^{-2m}}{\phi(A)^2}\sum_{\chi\ne1}
\left|\sum_{\mathcal M_Y}\Lambda(Z)\chi(Z)\right|^2
\le q^{-m-e+o(n)}. \tag{M2}
$$
这里 $(A)^\times$ 简记模 $A$ 的单位群，$\phi(A)=q^{a-o(n)}$ 一致成立，因为固定 $q$ 时次数 $O(n)$ 的多项式有 $o(n)$ 个不同不可约因子。

每个单位模 $A$ 的余类至多给出 $q^{(b-a)_+}$ 个 $b$ 次首一 $B$；当 $b<a$，最多只有一个。映射 $B\mapsto HB^{-1}$ 在单位群上置换余类。因此
$$
q^{-b}\sum_{B\in\mathrm{Irr}_b,\ B\ne P}|L_A(HB^{-1})-J_A|^2
\le q^{-m-e+(a-b)_++o(n)}. \tag{M3}
$$
这一步没有假定短区间内的不可约多项式余类均匀；$(a-b)_+$ 是显式付出的代价。按归一化平方根范数用三角不等式合并 $q^e$ 个 $D$，再平方，次数 $e$ 层代价至多
$$q^{-m+e+(d+e-b)_++o(n)}.$$
最坏取 $e=s_1$；各层及行平均不再损失指数。

**主项和对角。** 主项矩阵的互素格为
$$J(P)=\sum_{\substack{\deg D\le s_1\\(H,PD)=1}} c_{1,D}J_{PD}.$$
它与 $B$ 无关。因 $\sum_{\mathcal M_Y}\Lambda=q^Y$，有 $|J_{PD}|\le q^{-e+o(n)}$，于是 $|J(P)|\le q^{o(n)}$。将主项填满全行后右投影消零；$d=b$ 时还要减去对角 $J(P)$，其归一化平方至多 $q^{-d+o(n)}$。其余项用投影收缩性，得第一式。转置即得第二式。

## M.3 两侧都是除法权

对 $D\mid X,E\mid Z$ 记 $e=\deg D,f=\deg E,G=(D,E)$。因为 $P,B$ 不同且不可约，$(PD,BE)=G$。写 $X=DX', Z=EZ'$。若 $G\nmid H$ 无解，若 $G\mid H$，则 $Z'$ 被限定在模 $PD/G$ 的一个余类中，次数为 $d+m-f$。因 $e+f\le n/4<m$，解数恰为 $q^{m-e-f}|G|$。所以每个互素格都等于同一个常数
$$\sum_{D,E}c_{1,D}c_{2,E}\,1_{(D,E)\mid H}\frac{|(D,E)|}{|D||E|}.$$
它的绝对值为 $q^{o(n)}$：也可直接用 $|F_i|\le q^{o(n)}\tau(W)=q^{o(n)}$ 和每互素格 $q^m$ 个解。固定 $q$ 时 $\tau(W)=q^{o(n)}$，因为对任意固定 $L$，次数 $\le L$ 的有限种素因子只给多项式损失，其余至多给 $2^{O(n)/(L+1)}$。故只有对角空洞有代价。若额外清零与 $H$ 不互素的行列，因 $H$ 至多有 $n/d$ 个 $d$ 次及 $n/b$ 个 $b$ 次不可约因子，清零前后矩阵差的归一化平方至多 $q^{-\min(d,b)+o(n)}$。此论证对混合项也成立。

## M.4 回到 Vaughan 分解

在次数 $Y$ 上定义
$$
I_a(W)=\sum_{\substack{D\mid W\\\deg D\le U}}\mu(D)(Y-\deg D),\qquad
I_b(W)=\sum_{\substack{RC\mid W\\\deg R\le U,\ \deg C\le V}}\mu(R)\Lambda(C).
$$
合并同一 $D=RC$，系数绝对值至多 $\sum_{C\mid D}\Lambda(C)=\deg D$。故 $I_a$ 用 $s=U$，$I_b$ 用 $s=U+V$。对 $w_i=(\Lambda-I_{a,i}+I_{b,i})/Y_i$（两边同时变号不影响乘积），应用 (M1) 得
$$
\mathcal E\left(M(w_1,w_2)-\frac{M(\Lambda,\Lambda)}{Y_1Y_2}\right)
\le q^{-\sigma+o(n)},\qquad
\sigma=\min(\sigma_1,\sigma_2,d,b),\quad s_i=U_i+V_i .
$$
因为 $m-|d-b|=n-2\max(d,b)\ge0.16n$，所以 $\sigma\ge0.16n-2\max(s_1,s_2)$。若 $s_i\le0.035n$ 则 $\sigma\ge0.09n$；若 $U_i=V_i=1$ 则 $\sigma\ge0.16n-4$。对 $U_i=V_i=n/16$，此方法在 $(d,b,m)=(0.42,0.32,0.26)n$ 仅给首侧 $I_b\times\Lambda$ 的 $\sigma_1=-0.09n$，不优于平凡界。缩小截断改变 $w_i$，不能据此声称同一大截断也已通过。若将此项用于原始问题，仍须另行控制纯 $\Lambda\times\Lambda$ 及所有外层权。
