# 逐目标联合变换：绕过 exp295，并保留不会自动消失的部分

本文与 [频带证明](PointwiseBands.md) §6 是**并列**的精确归约，不把不同坐标系下各自省下的部分当成可以相加的两个节省。§1–4 作用于纯 $\Lambda\times\Lambda$。由 [Mixed.md](Mixed.md)，它也能用于两侧 $U_i+V_i\le14k$ 的有号核；更大截断不能直接套用。新增 §5 使用 [非单位分层](Rectangle.md) 处理原大截断。

## 1. 两个谱坐标同时使用

设 $J=H/2$，任取首一 $n$ 次，不要求不可约或平方自由，$G=(\mathbb F_q[T]/J)^\times,\ D=\phi(J)$。$t=200k$，$U_t=1+u\mathbb F_q[u]\bmod u^{t+1}$，$W=q^t$。首一多项式 $F$ 的最高 $t$ 位记作 $F^*$（反向首部，不足补零，置常数项 1），故 $(AB)^*=A^*B^*$。先限 $P,B,X,Z$ 都与 $J$ 互素：

- $P\mid J$ 或 $B\mid J$ 仅 $O(1)$ 行或列，每格至多 $q^{o(n)}$（指已除 $q^m$ 的原核），归一 Frobenius 损失至多 $q^{-\min(d,b)/2+o(n)}$。
- $X$ 或 $Z$ 非单位且 $\Lambda\ne0$，只能是 $J$ 的某个不可约因子的纯幂。给定一侧另一侧唯一，每格损失至多 $q^{-m+o(n)}$。$P=B$ 且均为单位时方程无解。

给任意计数 $\ell^2$ 范数为 1 的外向量 $a_P,b_B$，可先吸收投影，下面只求范数不超过 1。设 $A_{\rho,\lambda}=\sum_{P\nmid J}\bar a_P\rho(P)\lambda(P^*)$，$B_{\bar\rho,\mu}=\sum_{B\nmid J} b_B\bar\rho(B)\mu(B^*)$。记
$$
F_i(\rho,\lambda)=q^{-Y_i/2}\sum_{\substack{X\in\mathcal M_{Y_i}\\(X,J)=1}}\Lambda(X)\rho(X)\lambda(X^*),\quad
V_{\lambda\mu}=\mathbb E_{x\in U_t}\overline{\lambda(x)\mu(2-x)}.
$$
除 $(1,1)$ 之外 $|F_i|\le n+t$，用 [Hayes–Weil 显式公式 (3.8)](https://arxiv.org/pdf/1810.00483#page=8)。$V$ 是酉矩阵：由群特征正交和 $x\mapsto2-x$ 的置换性直接相乘即得。令 $J^*$ 表示首一 $J$ 的反向首部。

**逐 $H$ 的等式。** 限单位的归一化双线性式 $q^{-(d+b)/2}a^*M b$ 等于
$$\frac1{DW}\sum_{\rho,\lambda,\mu}
\rho(-1)\frac{V_{\lambda\mu}}{\lambda(J^*)\mu(J^*)}
 A_{\rho,\lambda} B_{\bar\rho,\mu}
 F_1(\rho,\lambda)F_2(\bar\rho,\mu). \tag{H1}$$
事实上，$PX\equiv-BZ\bmod J$ 因首项之和为 2，等价于原方程。另乘一个冗余但精确的指示
$1_{x+y=2}$，其中 $x=(PX)^*/J^*,y=(BZ)^*/J^*$。前者用模 $J$ 的乘法正交，后者的乘法展开系数为 $V_{\lambda\mu}/W$。最后 $Y_1+Y_2=n+m=d+b+2m$，故无额外 $q$ 幂。这里没有平移目标。

## 2. 顶部反射矩阵的精确支集和大小

令 $j$ 为 $\lambda$ 的最小顶部深度。$V_{1,1}=1$，且非零项必须两边深度相同，因为 $x\mapsto2-x$ 保持每一层局部常值子空间，亦保持其正交补。对 $j>0$，非零项进一步要求 $\lambda,\mu$ 在 $1+u^j\mathbb F_q$ 上的最后字符相同，且
$$|V_{\lambda\mu}|=q^{-(j-1)/2} \tag{H2}$$
在这些条件下成立。以下给出不需要形式对数的证明。

可降到深度 $j$，令 $s=\lfloor j/2\rfloor$。在 $1+u^{s+1}\mathbb F_q[u]\bmod u^{j+1}$ 上乘法就是加法，故两个字符的限制写成 $\psi([u^j]a\delta),\psi([u^j]b\delta)$，其中 $a,b$ 模 $u^{j-s}$，$a_0,b_0\ne0$。对 $x\mapsto x+\delta$ 平均，$\delta\in u^{s+1}$，只有
$$a/x=b/(2-x)\pmod {u^{j-s}}$$
留下。常数项要求 $a_0=b_0$，于是 $a+b$ 可逆，$x=2a/(a+b)$ 模 $u^{j-s}$ 唯一。$j=2s+1$ 时余下一个陪集，积分模为 $q^{-s}$。$j=2s$ 时留下的比例 $q^{-(s-1)}$，还需平均第 $s$ 位 $z$。固定代表 $x_0$，看
$$
g(z)=\lambda(1+zu^s/x_0)\mu(1-zu^s/(2-x_0)).
$$
由乘法，$g(z+z')/(g(z)g(z'))=\psi(-2a_0zz')$。因此 $|\mathbb E g|^2$ 按差 $z'$ 平均时只有 $z'=0$ 留下，等于 $1/q$。证明 (H2)，包括特征整除 $j$ 的情形。

## 3. 三类已逐点控制的项

下列各步均在同一个 $H$ 下进行。两外向量对任意 $\rho$ 都有
$$
\sum_{\lambda:\ \operatorname{depth}\le j}|A_{\rho,\lambda}|^2\le q^{\max(d,j)},\qquad
\sum_{\rho,\lambda:\ \operatorname{depth}(\lambda)\le j}|A_{\rho,\lambda}|^2\le Dq^j .
$$
第一式由顶部相同的行至多 $q^{(d-j)_+}$ 个和正交得到；第二式先用模 $J$ 余式互异。列侧同理。唯一双主项直接估计 $\le q^{-t+o(n)}$：代 $|A|\le q^{d/2}, |B|\le q^{b/2}, |F_i(1,1)|\le q^{Y_i/2}$ 和 $D=q^{n-o(n)}$。

1. **有限导子短。** $\rho$ 的最小有限导子次数 $\le382k$ 的特征数至多 $q^{382k+o(n)}$（对 $J$ 的每个因子求和）。除去双主项后，固定 $\rho$ 用 $V$ 酉性和第一式 $j=t$，两侧平方和根之积至多 $q^t$ 乘多项式。合计至多 $q^{-18k+o(n)}$。
2. **顶部深度短。** 余下的 $\rho$，$j\le182k$。利用按深度分块的酉性和第二式，两外向量平方和根之积至多 $Dq^{182k}$，代 (H1) 得 $q^{-18k+o(n)}$。
3. **深但接近对角。** 保持 $j>182k$，只取 $\operatorname{depth}(\lambda\bar\mu)\le82k$。每行列至多 $q^{82k}$ 个允许的配对，(H2) 与 Schur 检验把每个深度块的算子范数压至 $q^{82k-(j-1)/2}$。再用第二式给该块代价
$$q^{j-t+82k-(j-1)/2+o(n)}\le q^{-18k+o(n)}.$$
常数 $1/2$ 已计为 $o(n)$。求和至多多项式。对任意外向量一致，故是算子界。

只剩 (H1) 中
$$\deg\operatorname{cond}\rho>382k,\quad
j_\lambda=j_\mu>182k,\quad
\operatorname{depth}(\lambda\bar\mu)>82k,\quad
\lambda|_{1+u^j\mathbb F_q}=\mu|_{1+u^j\mathbb F_q}. \tag{H3}$$
本归约既避开了 exp295 的 $U_2$ 假设，也没有把 $H$ 平均用于逐点化。它**没有**证明 (H3) 剩余和的节省。

## 4. 为什么单纯继续加深顶部不构成证明

若不筛 $\rho$，而先对其完整求和，则每个 $j\ge1$ 的完整同深度块恰等于 $(q^j-q^{j-1})/q^t$ 倍原单位双线性式。证明：深度 $\le j$ 的截断反射展开等于 $(q^j/q^t)1_{x+y=2\bmod u^{j+1}}$，而完整 $\rho$ 和已强迫原方程，故此指示为 1。相邻两层相减即得。最高一层仍有 $1-1/q$ 的系数。因此，“深度越大，Jacobi 系数越小”不能单独解决问题，必须控制同层大量异字符的带相位叠加。

## 5. 不改截断的原权版本

取 [Rectangle §1](Rectangle.md) 的两侧任意权。先去掉 $P\mid J$ 或 $B\mid J$ 的行列，其代价仍如 §1，因为每格解数为 $q^m$（对角置零），每权 $q^{o(n)}$。对保留的 $P,B$，方程强迫
$$A=(X,J)=(Z,J).$$
分 $A\mid J$ 求和。若 $a=\deg A\ge18k$，给定 $P\ne B$，全部解可写 $X=X_0+Bz,\ Z=Z_0-Pz,\ z\in V_m$。条件 $A\mid X$ 只留至多 $q^{(m-a)_+}$ 个解。因此这些层合计每格至多 $q^{-18k+o(n)}$，因 $\tau(J)=q^{o(n)}$。

在 $a<18k$ 时令 $J'=J/A,\ X'=X/A,\ Z'=Z/A$。剩下的 $X',Z'$ 都是模 $J'$ 单位；只要求与 $J'$ 互素，不能再加上与 $A$ 互素。用 $n'=n-a,\ Y_i'=Y_i-a,\ m'=m-a$ 在模 $J'$ 上应用 (H1)，顶位仍取 $t=200k$，外面另乘 $q^{-a}$。权换为 $X'\mapsto f_1(AX')$ 和 $Z'\mapsto f_2(AZ')$，(R3) 取有限模 $J$ 及公因子 $A$ 给出所有非主的归一化特征和 $\le q^{o(n)}$。两主项用平凡界；$P=B$ 时因 $J'\ne1$ 且各项为单位，不可能满足方程。

重复 §3，有限导子次数 $\le382k$ 的非主块代价至多 $q^{-a+382k-(n-a)+o(n)}=q^{-18k+o(n)}$；顶部深度 $j\le182k+a$ 的块代价至多 $q^{-a+j-200k+o(n)}$；其余块中角差深度 $\le82k+a$ 的部分代价至多 $q^{-a+j-200k+82k+a-(j-1)/2+o(n)}$。都达标。每个 $A$ 的主项也至多 $q^{-a-t+o(n)}$。因此原权版本只剩
$$
 a<18k,\quad \deg\operatorname{cond}\rho>382k,\quad
 j_\lambda=j_\mu>182k+a,\quad
 \operatorname{depth}(\lambda\bar\mu)>82k+a
$$
且末位相同的部分，有限模是 $J/A$，仍要带 $q^{-a}$ 和 (H1) 的全部相位。这个结论不调用原 exp295 的失败估计；它仍没有控制这个剩余和。
