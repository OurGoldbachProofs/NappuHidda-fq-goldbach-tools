# 不用投影的版本与实际外向量能得到什么

这里把 [Angles](Angles.md) 的结论加强为**无需消常数投影**的估计。仍为不可约行列、非互素格置零、$H$ 首项 $2T^n$。以下 $\|K\|_*:=q^{-(d+b)/2}\|K\|_{\rm op}$，星号在本页并非核范数。记 $\mathbf J$ 为完整全一矩阵。所有界均逐 $H$。

**定理。** 对 [Rectangle §1](Rectangle.md) 的任意两侧权，定义
$$
 C(H)=\sum_{\deg E\le182k} A_1(E)A_2(E)c_E(H),
\quad c_E(H)=\sum_{D\mid(E,H)} |D|\mu(E/D).
$$
这里仅在 $j=0$ 用 [PointwiseBands §3](PointwiseBands.md) 的显式主项，而非 (R3) 后的层总质量约定。则
$$
 \|M-C(H)\mathbf J-S_{\rm deep}\|_*\le q^{-18k+o(n)}. \tag{O1}
$$
其中 $|C(H)|\le q^{o(n)}$；只要至少一侧是 $w$ 且其 $U\ge18k$，就有 $|C(H)|\le q^{-18k+o(n)}$。特别地对两侧 **$U=V=n/16=25k$ 的真实有号权**，
$$
 \sup_H\|M-S_{\rm deep}\|_*\ ,\qquad
 \sup_H\|R_{76k}-S_{\rm deep}\|_*\ \le q^{-18k+o(n)}. \tag{O2}
$$
若两边纯 $\Lambda$，$C(H)$ 还可以换成
$\prod_{\pi\nmid H}(1-\phi(\pi)^{-2})\prod_{\pi\mid H}(1+\phi(\pi)^{-1})$，乘积遍历首一不可约多项式。

## 证明

$j>0$ 的各项没有主项，所有算子上界在使用左右投影之前已经成立；[Rectangle](Rectangle.md) 和 [Angles](Angles.md) 中删去的这些部分不用改变。$j=0$ 时 $e\le182k$，有 $e+U_i+V_i\le Y_i$，可以直接采用 PointwiseBands 的 (3)–(8)，所有双误差和例外主差乘误差都已处理，不需投影。因 $S_{\rm deep}$ 全部在 $j>0$，它的定义没有变化。只须重估之前依靠投影消去的常数、单行和单列。

主项乘积贡献 $C(H)$，因
$\sum_{\deg E=e}|c_E(H)|\le q^e\tau(H)$ 及 $|A_i(E)|\le q^{-e+o(n)}$，有 $|C(H)|\le q^{o(n)}$。对纯 $\Lambda$，无限和绝对收敛，次数 $>182k$ 的尾和 $\le q^{-182k+o(n)}$；对更大的 $e$ 用 $1/\phi(E)\le q^{-e+o(e)}$ 一致求几何尾。由 $c_\pi(H)=|\pi|1_{\pi\mid H}-1$ 直接得上述 Euler 乘积。去掉 $d=b$ 时的对角花费 $q^{-d+o(n)}$。

考虑 $A_2\epsilon_1$。先把 $P$ 侧向量复制到所有列，在 $q^{-(d+b)/2}$ 归一化下只需估计行向量的 $q^{-d/2}$ 倍计数长度。对 $P\nmid E$ 的行，以目标相位为长至多 $q^{e/2}$ 的列向量，代入角算子 (4)，并按 $q^e$ 个模取三角不等式。该次数总成本至多
$$
 q^{e-e+e/2-Y_1/2+(e-d)_+/2+o(n)}.
$$
$e\ge d$ 时指数为 $e-n/2\le-18k$，否则为 $(e+d-n)/2\le-32k$。对 $P\mid E$ 的行，逐行用 (5)，因为只有 $q^{e-d}$ 个模，成本至多
$$q^{e-d-e+e/2+(e-Y_1)/2+o(n)}
 =q^{e-d-Y_1/2+o(n)}\le q^{-18k+o(n)}.$$
转置项同理。复制成矩阵后删掉对角时，任一矩阵的对角范数不大于其谱范数，故至多损失因子 2。

剩余 $A_2\Delta_1$ 只在 $E=PD$。令 $l=e-d$，$l\le54k<d$。对固定 $P$ 按 $D$ 求和，利用 $(D,P)=1$，
$$
 \sum_{\deg D=l}|A_2(PD)\Delta_1(P,PD)c_{PD}(H)|
 \le q^{-e-l+o(n)} |c_P(H)| q^l\tau(H).
$$
$P\nmid H$ 时 $|c_P(H)|=1$；其余至多 $n/d$ 行，$|c_P(H)|\le q^d$，故归一化行长至多 $q^{-e+o(n)}+q^{-e+d/2+o(n)}$。转置同理。上述估计也逐层适用，故 (O1) 成立，单独处理 $L_{76k}$ 时以 $76k$ 截止的主项代替即可。

**有号权的常数项确实小。** 写
$$
 b_l(F)=\sum_{\substack{\deg D=l\\ F\mid D}}\frac{\mu(D)}{|D|},
\quad
 \sum_l b_l(F)z^l=
 \frac{\mu(F)}{|F|}z^{\deg F}(1-z)
 \prod_{\pi\mid F}(1-z^{\deg\pi}/|\pi|)^{-1}.
$$
$F$ 不平方自由时两边皆零。对 $l=O(n)$，$|b_l(F)|\le q^{-l+o(n)}$：乘积展开的计数是素因子支集受限的首一多项式数，次数 $\le L$ 的有限种素因子给多项式损失，其余的种数至多 $O(n/L)$，总重数至多 $O(n/L)$，故损失 $\exp(O(n/L))$，再令 $L$ 任意大。对无限尾也可直接在任意固定半径 $1<r<q$ 上估计：每因子至多 $(1-r/q)^{-1}$，不同素因子数 $o(n)$，故系数至多 $r^{-l}q^{o(n)}$。先对每个固定 $r$ 求尾再令 $r\uparrow q$，可得 $\sum_{l>U}(1+l+Y)|b_l(F)|\le q^{-U+o(n)}$ 一致成立。

取 $z=1$ 及一阶导，得到 $\sum b_l(F)=0$ 和 $\sum(Y-l)b_l(F)=\mu(F)/\phi(F)$。因此
$$
 \widehat I_a(E)=\sum_{l\le U}(Y-l)b_l(E)=\mu(E)/\phi(E)+O(q^{-U+o(n)}),
\qquad
 \widehat I_b(E)=\sum_{\deg C\le V}\frac{\Lambda(C)}{|C|}\sum_{l\le U}b_l(E/(C,E))
 =O(q^{-U+o(n)}).
$$
后式外层绝对质量为 $V$，且 $E\mid DC$ 等价于 $E/(C,E)\mid D$。从而 $|A_w(E)|\le q^{-\max(U,e)+o(n)}$。任一侧取此界、另一侧取次数界、再用 $c_E$ 的绝对和，便得 $|C(H)|\le q^{-U+o(n)}$，也适用于 $76k$ 截断。这证明 (O2)。

## 可用的外层接口和限制

设 $u_\nu,v_\nu$ 为任意外向量，可依赖 $H$，在不可约行列之外无需定义。对 (O2) 的权，若
$$ \sum_\nu \|u_\nu\|_2\|v_\nu\|_2\le q^{(d+b)/2+o(n)}2^{\min(d,b)}, $$
则
$$
 q^{-d-b}\left|\sum_\nu u_\nu^*(M-S_{\rm deep})v_\nu\right|
 \le 2^{\min(d,b)} q^{-18k+o(n)}.
$$
这只是算子范数的定义和三角不等式。它允许非零均值的外向量；把 $P\mid H$ 或 $B\mid H$ 的行列屏蔽也只是限制外向量。不允许把随 $\theta$ 改变的外向量移到频率和外。以上没有证明源文件中所有块均可用这一接口，也未估计 $S_{\rm deep}$ 的贡献。
