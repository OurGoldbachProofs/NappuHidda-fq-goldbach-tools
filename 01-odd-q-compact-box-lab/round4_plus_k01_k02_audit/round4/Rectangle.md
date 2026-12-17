# 原有号权的逐 H 定理：非单位分层与不对称导子窗口

**这是本轮的主结果。** 它加强 [PointwiseBands](PointwiseBands.md)，不靠小截断替换真实权，适用于不可约行列上的原 $U=V=n/16$。所有界均对每个允许的 $H$ 成立，无目标均值。给出一个明确的逐点余项，**不是余项全界**。

## 1. 定理与量词

沿用 [PointwiseBands §1](PointwiseBands.md) 的归一化：固定奇素数幂 $q$，$k\to\infty$，$n=400k,\ d,b\ge128k,\ d+b\le296k$（不要求 $d,b$ 是 $4k$ 的倍数），$m=n-d-b,\ Y_1=n-d,\ Y_2=n-b$。$H$ 任取首项 $2T^n$。令
$$
 M_{PB}=1_{P\ne B}q^{-m}\sum_{PX+BZ=H}f_1(X)f_2(Z),
 \quad P\in{\rm Irr}_d,\ B\in{\rm Irr}_b,\quad
 X\in\mathcal M_{Y_1},\ Z\in\mathcal M_{Y_2}.
$$
两侧独立取 $\Lambda$ 或 $w_i=(\Lambda-I_{a,i}+I_{b,i})/Y_i$，$1\le U_i,V_i,\ U_i+V_i\le50k$，定义见 [Mixed §M.4](Mixed.md)。用 $Q_U,Q_V$ 表示任意消常数的正交投影，可依赖 $H$。记 $\mathcal O(K)=q^{-(d+b)/2}\|Q_U K Q_V\|_{\rm op}$。

设 $L_{76k}$ 仍为同一批低频，$R_{76k}=M-L_{76k}$。存在下文显式给出的单一余项 $S_*(H)$，使
$$
 \sup_H \mathcal O(M-S_*)\ ,\qquad
 \sup_H \mathcal O(R_{76k}-S_*)\ \le q^{-18k+o(n)}. \tag{R1}
$$
符号表示两个上确界各满足右界。$S_*$ 只有 $P,B$ **都与相位有限模互素**的项，没有一个公因子例外行主项；不再单列 $T^{10},T^{01}$。最小模 $E$ 与顶位深度 $j$ 满足
$$
 164k<e=\deg E\le182k,\quad 200k<c=e+j\le218k,\quad
 18k<j<54k,\quad e+c>382k.
$$
此外仅需保留与 $H$ 的公因子次数小于 $18k$、平方因子 $D^2\mid E$ 的 $\deg D<18k$ 的模。精确条件见 (R6)。

**不可把“换表示”读成已对旧三项各自证明节省。** 新表示直接控制原核减去一个和，可能包含旧三项之间的抵消。已控制部分满足 $2^{2\min(d,b)}q^{-36k+o(n)}=o(1)$ 对每个固定 $q\ge299$，因为 $2^{296}<299^{36}$。此处只测试指定乘数。

## 2. 特征和：先消除 $c+U+V\le Y$ 的限制

以下 $q^{o(n)}$ 对总导子和次数 $O(n)$ 的全部参数一致，常数可依赖固定 $q$。非主 Hayes 特征 $\chi$ 的有限模可不本原，无穷位深度任意 $O(n)$，非单位延拓为零。对 $0\le l\le Cn$，
$$
 \Big|\sum_{\mathcal M_l}\alpha(A)\chi(A)\Big|\le q^{l/2+o(n)}
 \quad(\alpha=1,\ \mu,\ \Lambda). \tag{R2}
$$
对 $\Lambda$ 用 [Gorodetsky §3.1.2 式 (3.5)–(3.8)](https://arxiv.org/pdf/1810.00483#page=8)。以下解释为何另外两者也不损 $2^{O(n)}$。以 $L(z,\chi)=\sum\chi(A)z^{\deg A}$ 为准，$1/L$ 的系数给出 $\mu$ 和。由同一逆根界，$|z|<q^{-1/2}$ 内对数有解析支，且
$$
 |\log L(z,\chi)|\le
 \sum_{h\ge1}\frac{\min(q^h,C'n q^{h/2})}{h}|z|^h .
$$
取 $|z|=q^{-1/2}e^{-\delta},\ \delta=(\log n)^{-1/2}$。$h\le\lfloor\log_q n\rfloor$ 用第一界合计 $O_q(\sqrt n)$；其余用第二界合计
$O_q(n e^{-\delta\lfloor\log_q n\rfloor}/(\delta\log n))=o(n)$。
于是在该圆上 $L$ 和 $1/L$ 模均为 $\exp(o(n))$。Cauchy 提系数再费 $\exp(l\delta)=\exp(o(n))$，证明 (R2)。加入与次数 $O(n)$ 的固定多项式互素的限制，只是把特征提升到更大模，约化在单位群上满射，非主性不变。

**分层引理。** 固定首一 $E$、深度 $j$；$R\mid E,\ a=\deg R,\ F=E/R$。对模 $F$ 与顶位 $j$ 的任意非主特征，
$$
 \left|\sum_{\substack{X\in\mathcal M_Y\\(X,E)=R}}
     f(X)\chi(X/R)\right|
 \le q^{(Y-a)/2+o(n)}. \tag{R3}
$$
对 $\Lambda$，$R=1$ 即 (R2)，$R\ne1$ 时非零至多一个。对 $I_b$ 写 $X=DCW$，分别带 $\mu(D),\Lambda(C),1$，先固定三者次数。按下列唯一顺序分配公因子：
$$
 R_1=(D,R),\qquad R_2=(C,R/R_1),\qquad R_3=R/(R_1R_2).
$$
写 $D=R_1D', C=R_2C', W=R_3W'$。精确约束为
$(D',R_2R_3)=(C',R_3)=1$ 及 $(D'C'W',F)=1$；反向代入即复原。$\chi$ 因子分裂为三项。若 $R_1$ 非平方自由则 $\mu(D)=0$，否则 $\mu(D)=\mu(R_1)\mu(D')1_{(D',R_1)=1}$。若 $R_2\ne1$，固定次数的 $C'$ 至多一个使 $\Lambda(C)\ne0$，否则用 (R2)。因此三个独立和相乘恰有 (R3) 的上界，总次数是 $Y-a$。分配数至多 $\tau(R)^2=q^{o(n)}$；次数选择仅多项式个。$I_a$ 只需两个因子并乘常数 $Y-\deg D$，证明相同。这里用到了真实的 $\mu,\Lambda$，不是对任意除法系数的断言。

## 3. 非单位也可以做角算子估计

在第 $R$ 层，$X/R$ 的局部单位坐标为 $G_{F,j}=(\mathbb F_q[T]/F)^\times\times U_j$，$U_j$ 如 [Hybrid](Hybrid.md)。记 $\nu_R$ 为按 $q^{-Y}f(X)$ 赋质量的推前，$p_R$ 为总质量。令 $\delta_R=\nu_R-p_R\,{\rm Unif}(G_{F,j})$。由 $|f|\le q^{o(n)}$ 得 $|p_R|\le q^{-a+o(n)}$；(R3) 给出 $\delta_R$ 的所有乘法变换模至多 $q^{-(Y+a)/2+o(n)}$，主特征处为零。将 $X/R$ 乘回 $R$，本原模 $E$ 的有限相位约成模 $F$ 的本原相位，顶部乘以反向首部 $R^*$ 的作用可逆。于是各层均匀质量合计的主项为
$$
 1_{j=0}A_f(E),\qquad A_f(E)=
 \sum_{R\mid E}p_R\,\frac{\mu(E/R)}{\phi(E/R)},\qquad
 |A_f(E)|\le q^{-e+o(n)}.
$$
这里 $p_R$ 是总质量而非单位点值。对 $\Lambda$，此定义包括有限个素幂引起的修正，与旧文选择的 $\mu(E)/\phi(E)$ 主项可不同。$j>0$ 时均为零。

对行 $P$，设 $D_1=d$，列侧以 $B,D_2=b$ 代替。若 $(P,E)=1$，记 $T_{1,R}(P,\theta)$ 为 $\delta_R$ 经乘回 $PR$ 后按 $\overline{\psi_\theta}$ 评价的值，非单位行填零。$T_{2,S}$ 同理。设 $c=e+j$，则
$$
 q^{-D_i/2}\|T_{i,R}\|_{\rm op}
 \le q^{-Y_i/2+(c-D_i-a)_+/2+o(n)}. \tag{R4}
$$
证明：在 $G_{F,j}$ 上平移 $\delta_R$ 的矩阵由乘法特征对角化，范数不超过 $q^{-(Y_i+a)/2+o(n)}$。零延拓后右乘加法 Fourier 矩阵花费 $q^{(c-a)/2}$，恢复到 $E$ 的频率每列至多重复 $q^a$ 次，花费 $q^{a/2}$。相同行坐标重复至多 $q^{(D_i-c+a)_+}$，花费其平方根；乘积经归一化即 (R4)。顶位仿射变换给出的列相位不影响范数：先把 $R$ 的作用放在加法变换一侧，$P$ 的作用是单位行的群平移。相同计算对固定一行用乘法 Parseval、加法 Parseval 得到误差行长 $\le q^{(c-Y_i)/2+o(n)}$，合并所有层只损 $q^{o(n)}$。

若 $P\mid E$，先对整权把模降至 $E/P$，再按新模作上述分层，顶部深度不变。主项为 $1_{j=0}A_f(E/P)$，误差行长在提升回 $E$ 时乘至多 $q^{d/2}$，仍不超过 $q^{(c-Y_1)/2+o(n)}$。即使不假定 $E$ 平方自由，乘以 $P$ 也只约去一份 $P$。

## 4. 不对称表示和精确余项

置 $r=182k$。对 $V_n$ 上任意线性频率 $\theta$，取 $V_{r+1}\to V_r^*$ 的核中非零 $D$，使 $\theta(DV_r)=0$，首一化。原频率只依赖模 $D$ 余式及最高 $n-r-\deg D$ 位。约分后恰落入
$$
 e\le r,\qquad c=e+j\le n-r=218k.
$$
两种这样的最小表示必相同：$\deg[E,E']+\max(j,j')\le\max(e+c',e'+c)\le n$，可同时指定余式和顶部。总数亦为 $q^{n-r}\sum_{e\le r}q^{-e}\sum_{\deg E=e}\phi(E)=q^n$。$L_{76k}$ 中的相位仍是相同的表示。这里 $r$ 不是 $n/2$；改变的是唯一代表的选择窗口，而非求和目标。

按 [PointwiseBands §4](PointwiseBands.md) 的双去常量分解。主项和单误差只在 $j=0$ 出现，此时 $e\le182k$，故旧对角估计和例外主差估计 (8) 均足够。$P\mid E$ 的双误差按 (7) 的平方节省为
$$
 800k+d-2e-c-\max(b,c)\ge d,
$$
因为 $e\le182k$、$c,b\le218k$；另一侧对称。$P=B$ 始终保留空洞。正常双误差按 (R4) 对全层使用 (6)，$e+c\le382k$ 时平方节省至少 $36k$。因此余下的 $e+c>382k$ 必有 $e>164k,c>200k,j>18k,j<54k$；两侧主项全为零。

在这个区域，令
$$
 g=2(e+c-382k),\qquad
 v(E,H)=\max\{\deg(E,H),\ \max_{D^2\mid E}\deg D\}.
$$
同时固定 $e,j,v$ 时，模数个数至多 $q^{e-v+o(n)}$。若取公因子分支，枚举 $H$ 的次数 $v$ 的首一因子；若取平方分支，至多 $q^v$ 个 $D$，每个有至多 $q^{e-2v}$ 个倍式。两者取并即可，不重复索取节省。

对 $R,S\mid E$ 写 $a=\deg R,\ z=\deg S$。按 (R4) 和模数计数，逐 $(e,j,v,a,z)$ 组的平方节省至少
$$
 36k-g+2v+\min(a,c-d)+\min(z,c-b). \tag{R5}
$$
确实，先取 $a=z=v=0$ 得 $2(n-e-c)$，其余正是相对增益。由 $c-d,\ c-b\ge g+14k$（代入 $e\le182k,c\le218k,d,b\le168k$），只要 $2v+a+z\ge g$ 就够。所有层按三角不等式合并；每个 $E$ 的 $(R,S)$ 数是 $q^{o(n)}$。

故定义唯一未控项为
$$
 S_{*,PB}=1_{P\ne B}
 \sum_{\substack{E,j:\ e\le182k,\ c\le218k,\ e+c>382k\\ (E,PB)=1}}
 \ \sum_{\substack{R,S\mid E\\2v(E,H)+\deg R+\deg S<g}}
 \ \sum_{\theta\in\Theta_{E,j}}
 \psi_\theta(H)T_{1,R}(P,\theta)T_{2,S}(B,\theta). \tag{R6}
$$
所有删除部分已逐 $H$ 估计，得 (R1)。求和定义用于陈述等式，并不要求执行 $q^n$ 次枚举来认证已处理的界。

## 5. 端点核对

取 $e=182k,\ c=218k,\ j=36k,\ v=a=z=0$，(R5) 为 **0**。例如 $H=2J$、$J$ 不可约，平方自由 $E$ 与 $J$ 互素即可进入这一组。即使只取 $E$ 不可约，频率数也为 $q^{400k-o(n)}$，不能当成指数稀疏集。整个 $e=182k,\ j=36k$ 层的频率精确为 $(1-1/q)^2q^n$，含所有模。达到 $36k$ 的平方节省仍需跨模相消或对实际外权的更强估计。这里的 0 是上界方法给出的节省，不是实际值的下界。

[JointTest](JointTest.md) 对固定的伪权也适用于这个窗口：其低模所有扭曲检验仍非主，$\Lambda$ 在非单位上的素幂数至多多项式，所以 (R3) 仍成立。对该伪权，(R1) 与 §5 的大方向给出 $\mathcal O(S_*)\ge q^{-17k-o(n)}$。因此不能用 (R3) 本身来填掉 (R6)，更不能把实测通过率视作缺失的定理。
