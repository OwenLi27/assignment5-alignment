# difficulty_reweightings

A5 `5.3 · `derive_difficulty_reweightings` 与 `think_about_advantage_normalization`

## 0. 结果

| 方法 | 优势 $A_j$ | $w(x)$（$Z=G$，$G\to\infty$） | 等价目标（第 6 节） | $G=8$ 时 1/8 组相对 4/8 组的权重 |
|---|---|---|---|---|
| (a) Dr. GRPO，不归一化 | $r_j-\mu$ | $1$ | $\mathbb E_x[\eta]$ | $1$ |
| (b) GRPO，除以 std | $\frac{r_j-\mu}{\mathrm{std}}$ | $\frac{1}{\sigma_\theta(x)}=\frac{1}{\sqrt{\eta_\theta(x)(1-\eta_\theta(x))}}$ | $\mathbb E_x[2\arcsin\sqrt{\eta}]$ | $4/\sqrt7\approx1.51$ |
| (c) MaxRL，除以均值 | $\frac{r_j-\mu}{\mu}$ | $\frac{1}{\eta_\theta(x)}$ | $\mathbb E_x[\log\eta]$ | $4$ |

$\eta_\theta(x)=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[r(y\mid x)]$ 是当前策略在题目 $x$ 上的正确率，handout 用它表示难度。$\sigma_\theta(x)$ 是奖励的标准差。(b) 中第二个等号用到了 0/1 奖励。

---

## 1. 问题与记号

- 题目 $x\sim\rho$。每道题从当前策略独立采样 $G$ 条回答 $y^{(1)},\dots,y^{(G)}\overset{\mathrm{iid}}{\sim}\pi_\theta(\cdot\mid x)$。
- 奖励 $r(y\mid x)$ 表示回答是否正确，本作业中取 0 或 1（handout 2.3 节、式 (39)）。推导 $w$ 本身不需要这个假设。只有把 $\sigma$ 写成 $\eta$ 的函数（b），以及把 $\eta$ 解释成答对的概率（c）时才用到。
- 记号如下。

$$
\begin{aligned}
r_j&=r(y^{(j)}\mid x), &s_j&=\nabla_\theta\log\pi_\theta(y^{(j)}\mid x),\\
\mu&=\frac1G\sum_{j=1}^G r_j, &\eta_\theta(x)&=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[r(y\mid x)].
\end{aligned}\tag{1}
$$

- **为什么题目要假设 constant 归一化？** $\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$，所以 $s_j$ 就是回答中所有 token 的梯度之和。handout 式 (37) 用常数 $Z$ 时，对 $t$ 的求和合成 $s_j$，得到式 (43) 的序列级写法。sequence 归一化会给每条回答乘上 $1/\mathrm{len}(y^{(j)})$，会改变下式。
- 三个估计量都减去组均值。式 (41)–(43) 取 $Z=G$ 后，对固定的一道题 $x$ 可以统一写成

$$
\hat g_G(x)=\frac1G\sum_{j=1}^G\frac{r_j-\mu}{c_G}\,s_j,\qquad
c_G=\begin{cases}
1 & \text{Dr. GRPO, (41)}\\
\mathrm{std} & \text{GRPO, (42)}\\
\mu & \text{MaxRL, (43)}
\end{cases}\tag{2}
$$

- $c_G$ 由同组奖励算出，整组共用，不随 $j$ 变化，随问题 $x$ 变化。
- 要回答的问题是，当 $G\to\infty$ 时，$\mathbb E_x[\hat g_G(x)]$ 对应哪一个 $w$ 的代理目标梯度（handout 式 (38)、(40)）？

$$
\nabla_\theta J_{\theta,w}=\nabla_\theta\,\mathbb E_{x\sim\rho}
\Big[w\big(x,\mathrm{stopgrad}(\pi_\theta)\big)\,\eta_\theta(x)\Big]\tag{3}
$$

---

## 2. 准备

### 2.1 两个恒等式

**(I1) 策略梯度**（handout 式 (10)–(13)）。利用对数导数技巧 $\nabla_\theta\pi_\theta=\pi_\theta\,\nabla_\theta\log\pi_\theta$，

$$
\begin{aligned}
\nabla_\theta\eta_\theta(x)
&=\sum_y\nabla_\theta\pi_\theta(y\mid x)\,r(y\mid x)\\
&=\sum_y\pi_\theta(y\mid x)\,\nabla_\theta\log\pi_\theta(y\mid x)\,r(y\mid x)
=\mathbb E_y[r\,s].
\end{aligned}\tag{4}
$$

**(I2) score function 的期望为 0**（handout 式 (17)）。

$$
\mathbb E_y[s]=\sum_y\nabla_\theta\pi_\theta(y\mid x)
=\nabla_\theta\sum_y\pi_\theta(y\mid x)=\nabla_\theta 1=0\tag{5}
$$

两式合起来就是 handout 式 (16)。只要 $b$ 不依赖 $y$，$\mathbb E_y[(r-b)\,s]=\nabla_\theta\eta_\theta(x)$。

**0/1 奖励下的条件形式**（第 7.3 节要用）。记 $g_+=\mathbb E[s\mid r=1]$、$g_-=\mathbb E[s\mid r=0]$，分别是正确回答和错误回答的平均 score。由 $P(r=1)=\eta$，式 (4)、(5) 变成

$$
\nabla_\theta\eta=\eta\,g_+,\qquad
\eta\,g_++(1-\eta)\,g_-=0
\quad\Rightarrow\quad\nabla_\theta\eta=-(1-\eta)\,g_-\tag{6}
$$

### 2.2 stopgrad

$\mathrm{stopgrad}$ 前向时取原值，求梯度时当作常数，在代码里就是 `.detach()`。严格的写法是把 $w$ 中的策略换成一份不求导的拷贝 $\bar\theta$，求完梯度再令 $\bar\theta=\theta$。

$$
\begin{aligned}
J(\theta;\bar\theta)&=\mathbb E_x\big[w(x,\pi_{\bar\theta})\,\eta_\theta(x)\big],\\
\nabla_\theta J_{\theta,w}
&=\left.\nabla_\theta J(\theta;\bar\theta)\right|_{\bar\theta=\theta}
=\mathbb E_x\big[w(x,\pi_\theta)\,\nabla_\theta\eta_\theta(x)\big].
\end{aligned}\tag{7}
$$

最后一步交换了 $\nabla_\theta$ 和 $\mathbb E_{x\sim\rho}$（handout 式 (11)–(13) 处说明两者可以交换）。

- 估计量天然满足 stopgrad。$\mu$ 和 std 由奖励算出，奖励只是采样结果的数值，不在计算图里。
- 如果对 $w$ 求导，$\nabla_\theta[w(\eta)\,\eta]=(w(\eta)+w'(\eta)\,\eta)\nabla_\theta\eta$，多出的一项会改变信号。
  - $w=1-\eta$ 时，系数从 $1-\eta\ge0$ 变成 $1-2\eta$，$\eta>0.5$ 的题反而被往下推。
  - $w=1/\eta$（MaxRL）时，$w\,\eta\equiv1$，梯度恒为 0。

### 2.3 引理

固定 $x$。若组级标量 $c_G$ 在 $G\to\infty$ 时收敛到只依赖 $x$ 的函数 $c(x)>0$，则

$$
\hat g_G(x)=\frac1{c_G}\cdot\frac1G\sum_{j=1}^G(r_j-\mu)\,s_j
\longrightarrow\frac{\nabla_\theta\eta_\theta(x)}{c(x)}\tag{8}
$$

**证明。** $c_G$ 不随 $j$ 变化，先提到求和外面，再把求和拆成两项。

$$
\frac1G\sum_j(r_j-\mu)\,s_j=
\underbrace{\frac1G\sum_j r_j\,s_j}_{\to\ \mathbb E[r\,s]=\nabla_\theta\eta}
-\underbrace{\mu}_{\to\ \eta}\,
\underbrace{\frac1G\sum_j s_j}_{\to\ \mathbb E[s]=0}\tag{9}
$$

- 三个样本均值都由大数定律收敛（$r_js_j$、$r_j$、$s_j$ 各自独立同分布）。极限分别由式 (4)、$\eta$ 的定义、式 (5) 给出。
- 第二项的极限是 $\eta\cdot0=0$。$\mu$ 本身依赖 $y^{(j)}$，但它收敛到只和 $x$ 有关的 $\eta_\theta(x)$，在极限下是合法的 baseline（handout 式 (16)）。
- 最后除以 $c_G$。因为 $c_G\to c(x)>0$，由连续映射定理，商收敛到极限之商。

严格地说，从几乎必然收敛推出期望收敛还需要一致可积等条件。按题意，这里只看 $G\to\infty$ 时估计量趋向什么。

### 2.4 组内 std 的极限

`torch.std` 默认用 $G-1$ 作分母。

$$
\mathrm{std}^2=\frac1{G-1}\sum_j(r_j-\mu)^2
=\frac G{G-1}\left(\frac1G\sum_j r_j^2-\mu^2\right)\tag{10}
$$

第二个等号来自 $\sum_j(r_j-\mu)^2=\sum_j r_j^2-2\mu\sum_j r_j+G\mu^2=\sum_j r_j^2-G\mu^2$，用到了 $\sum_j r_j=G\mu$。由大数定律 $\frac1G\sum_j r_j^2\to\mathbb E[r^2]$，$\mu\to\eta$，又 $\frac G{G-1}\to1$，所以

$$
\mathrm{std}^2\to\mathbb E[r^2]-\eta^2=\mathrm{Var}_y[r]=\sigma_\theta^2(x),
\qquad\mathrm{std}\to\sigma_\theta(x)\tag{11}
$$

开方是连续函数。handout 式 (30) 用 $1/G$ 作系数，与上式的标准差只差因子 $\sqrt{(G-1)/G}\to1$，极限相同。

---

## 3. (a) Dr. GRPO，$w=1$

式 (2) 中 $c_G=1$，由引理 (8) 得

$$
\hat g_G(x)\to\nabla_\theta\eta_\theta(x),\qquad
\mathbb E_x[\hat g_G(x)]\to\mathbb E_x[\nabla_\theta\eta_\theta(x)]=\nabla_\theta J_\theta\tag{12}
$$

最后一个等号交换了 $\nabla_\theta$ 与 $\mathbb E_x$，得到 handout 式 (39) 的 $\nabla_\theta J_\theta$。与式 (7) 对照，

$$
\boxed{w(x)=1}
$$

**解释。** $w\equiv1$ 时，$J_{\theta,1}=\mathbb E_x[\eta_\theta(x)]=J_\theta$，就是原始目标。所有题一视同仁，Dr. GRPO 估计的是真正的策略梯度。这与 5.1 节一致。std 归一化和按长度归一化都会改变期望，Dr. GRPO 把两者都撤掉。

**有限 $G$ 的检查。** 不取极限也能直接求期望。$\mu$ 中含有 $r_j$ 本身。

$$
\begin{aligned}
\mathbb E[(r_j-\mu)\,s_j]
&=\mathbb E[r_js_j]-\frac1G\left(\mathbb E[r_js_j]+\sum_{k\ne j}\mathbb E[r_k]\,\mathbb E[s_j]\right)\\
&=\left(1-\frac1G\right)\nabla_\theta\eta .
\end{aligned}\tag{13}
$$

$k\ne j$ 时 $r_k$ 与 $s_j$ 独立，且 $\mathbb E[s_j]=0$。所以 $\mathbb E[\hat g_G(x)]=\frac{G-1}G\nabla_\theta\eta$，即有限 $G$ 时 $w=\frac{G-1}G$。这个因子对所有题相同，只缩放步长，不改变方向。取 $Z=G-1$ 则严格无偏。

**检查。** 若 $\eta\in\{0,1\}$，组内奖励全相同，$r_j-\mu\equiv0$，估计量为 0。另一方面 $\eta_\theta(x)\in[0,1]$，在可微的参数域内部达到 0 或 1 时为极值，$\nabla_\theta\eta=0$。两边一致。

**简答。** $w(x)=1$。$Z=G$、$G\to\infty$ 时 $\mu\to\eta_\theta(x)$，只依赖 $x$，相当于合法的 baseline。由策略梯度恒等式和 $\mathbb E[\nabla_\theta\log\pi_\theta]=0$，估计量收敛到 $\mathbb E_x[\nabla_\theta\eta_\theta(x)]=\nabla_\theta J_\theta$，即不加权的原始目标梯度。

---

## 4. (b) GRPO，$w=1/\sigma_\theta(x)$

式 (2) 中 $c_G=\mathrm{std}$。由式 (11)，$\mathrm{std}\to\sigma_\theta(x)$。当 $\sigma_\theta(x)>0$ 时，由引理 (8) 得

$$
\begin{aligned}
\hat g_G(x)&\to\frac{\nabla_\theta\eta_\theta(x)}{\sigma_\theta(x)},\\
\mathbb E_x[\hat g_G(x)]&\to\mathbb E_x\left[\frac{\nabla_\theta\eta_\theta(x)}{\sigma_\theta(x)}\right]
=\nabla_\theta\mathbb E_x\left[\frac{\eta_\theta(x)}{\mathrm{stopgrad}(\sigma_\theta(x))}\right].
\end{aligned}\tag{14}
$$

对一般奖励，

$$
\boxed{w(x)=\frac1{\sigma_\theta(x)}
=\frac1{\sqrt{\mathrm{Var}_{y\sim\pi_\theta(\cdot\mid x)}[r(y\mid x)]}}}
$$

0/1 奖励下 $r^2=r$，所以 $\mathbb E[r^2]=\eta$，$\sigma^2=\eta-\eta^2$。也可以按 $P(r=1)=\eta$ 直接枚举。

$$
\sigma_\theta^2(x)=\eta\,(1-\eta)^2+(1-\eta)\,(0-\eta)^2
=\eta(1-\eta)\big[(1-\eta)+\eta\big]=\eta(1-\eta)\tag{15}
$$

$$
\boxed{w(x)=\frac1{\sqrt{\eta_\theta(x)\big(1-\eta_\theta(x)\big)}}}
$$

**解释。** $w$ 呈 U 形，关于 $\eta=0.5$ 对称，在 $\eta=0.5$ 取最小值 2，两端趋于无穷，很难和很容易的题都被加权。$w$ 依赖当前策略，估计量不对 std 求导，对应式 (40) 里的 stopgrad。

**检查**

- $\sigma=0$（$\eta\in\{0,1\}$）时引理不适用，但这时组内奖励全相同，分子 $r_j-\mu\equiv0$。代码加 `advantage_eps` 可以把 $0/0$ 变成 $0/\epsilon=0$。$G=8$ 时非零样本 std 最小为 $\sqrt{1/8}\approx0.354$（1/8 或 7/8 组），远大于 $10^{-6}$。本文推导忽略这个很小的修正。
- 分母用 $G$ 还是 $G-1$？两者只差一个对所有组相同的因子 $\sqrt{G/(G-1)}$，不改变题目之间的相对权重，$G\to\infty$ 时也消失。
- handout 4.1.6 节已经说明，除以 std 后期望不再是原始梯度。这是让训练更稳定的技巧，第 7.4 节会看到它让每个非退化组的优势向量具有相同的长度。

**简答。** $w(x)=1/\sigma_\theta(x)$，0/1 奖励下为 $1/\sqrt{\eta_\theta(x)(1-\eta_\theta(x))}$。分子同 (a) 收敛到 $\nabla_\theta\eta_\theta(x)$。样本 std 由大数定律收敛到总体标准差 $\sigma_\theta(x)$，它对整组是常数且不参与求导，所以估计量收敛到 $\mathbb E_x[\nabla_\theta\eta_\theta(x)/\sigma_\theta(x)]$。0/1 奖励下 $\sigma^2=\eta(1-\eta)$。

---

## 5. (c) MaxRL，$w=1/\eta_\theta(x)$

式 (2) 中 $c_G=\mu$。由大数定律 $\mu\to\eta_\theta(x)$。当 $\eta_\theta(x)>0$ 时，直接由引理 (8) 得

$$
\hat g_G(x)\to\frac{\nabla_\theta\eta_\theta(x)}{\eta_\theta(x)},
\qquad\boxed{w(x)=\frac1{\eta_\theta(x)}}
$$

> dividing by average reward $\mu_i$ will on average upweight more difficult prompts

**解释 1. 最大化“答对”的对数似然。**

$$
\mathbb E_x\left[\frac{\nabla_\theta\eta_\theta(x)}{\eta_\theta(x)}\right]
=\mathbb E_x[\nabla_\theta\log\eta_\theta(x)]
=\nabla_\theta\,\mathbb E_x[\log\eta_\theta(x)]\tag{16}
$$

$\eta_\theta(x)$ 是策略答对 $x$ 的概率，所以这是最大似然，对应名字 Maximum Likelihood RL。Dr. GRPO 最大化 $\mathbb E_x[\eta_\theta(x)]$，MaxRL 在每道题外面套了一个 $\log$。

**解释 2. 在正确回答上做 SFT。** 由式 (6) 得

$$
\nabla_\theta\log\eta_\theta(x)=\frac{\nabla_\theta\eta}{\eta}
=g_+=\mathbb E\big[\nabla_\theta\log\pi_\theta(y\mid x)\,\big|\,r=1\big]\tag{17}
$$

也就是正确回答的平均 score。有限 $G$ 也有同样的结构。组内有 $K\ge1$ 条正确回答时 $\mu=K/G$，优势 $\frac{r_j-\mu}\mu=\frac GK\,r_j-1$，于是

$$
\hat g_G(x)=\underbrace{\frac1K\sum_{j:\,r_j=1}s_j}_{\mathrm{(i)}}
-\underbrace{\frac1G\sum_{j=1}^G s_j}_{\mathrm{(ii)}}\tag{18}
$$

(i) 是在本组正确回答上做 SFT 的平均对数似然梯度。(ii) 在不筛选组时的期望为 0（式 (5)），起 baseline 的作用。对比 RFT（handout 式 (35)）的梯度 $\frac1Z\sum_j\mathbf 1_{\{r_j=1\}}\,s_j$，每道题的贡献正比于正确条数 $K$。MaxRL 除以 $K$，每道有正确回答的题权重相同。

**检查**

- 需要 $\eta>0$。$\eta=0$ 时组内全错，$\mu=0$，分子也是 0。加上 `advantage_eps` 后优势为 $0/\epsilon=0$（`compute_group_normalized_rewards_maxrl` 要求加 eps）。
- $\eta\to0^+$ 时 $w\to\infty$，但贡献 $w\,\nabla_\theta\eta=g_+$ 不含显式发散因子（第 7.3 节）。
- $\eta\to1$ 时 $w\to1$，与 Dr. GRPO 相同。
- 要求 $r\ge0$ 且 0 表示失败。$\mu$ 在分母上，若奖励平移（例如改成 $\pm1$），$\mu$ 可能接近 0 或为负，优势会爆炸或变号。

**简答。** $w(x)=1/\eta_\theta(x)$（要求 $\eta_\theta(x)>0$）。分子同 (a) 收敛到 $\nabla_\theta\eta_\theta(x)$，组均值收敛到 $\eta_\theta(x)$，所以估计量收敛到 $\mathbb E_x[\nabla_\theta\eta_\theta(x)/\eta_\theta(x)]=\nabla_\theta\mathbb E_x[\log\eta_\theta(x)]$。它最大化每道题答对概率的对数，难题（$\eta$ 小）权重更大。

---

## 6. 统一理解等价的目标函数

若 $w$ 只通过 $\eta$ 依赖策略，即 $w(x,\pi_\theta)=\varphi(\eta_\theta(x))$，取 $F'=\varphi$，由链式法则得到

$$
\nabla_\theta\,\mathbb E_x[F(\eta_\theta(x))]
=\mathbb E_x[\varphi(\eta_\theta(x))\,\nabla_\theta\eta_\theta(x)]
=\nabla_\theta J_{\theta,w}\tag{19}
$$

所以带 stopgrad 的 $J_{\theta,w}$ 与不带 stopgrad 的 $\mathbb E_x[F(\eta)]$ 梯度处处相同，函数值可以不同。

| 方法 | $w=F'(\eta)$ | $F(\eta)$ | 哪些提高同样值钱 |
|---|---|---|---|
| Dr. GRPO | $1$ | $\eta$ | 任何题提高 1 个百分点都一样 |
| GRPO | $\frac1{\sqrt{\eta(1-\eta)}}$ | $2\arcsin\sqrt{\eta}$ | 1% → 2% 与 98% → 99%（关于 0.5 对称） |
| MaxRL | $\frac1\eta$ | $\log\eta$ | 正确率翻倍，1% → 2% 与 50% → 100% 都加 $\log2$ |

- 验证 GRPO 一行，$\frac d{d\eta}2\arcsin\sqrt\eta=2\cdot\frac1{\sqrt{1-\eta}}\cdot\frac1{2\sqrt\eta}=\frac1{\sqrt{\eta(1-\eta)}}$。又 $F(1-\eta)=\pi-F(\eta)$，所以两端对称。
- $w=F'(\eta)$ 是边际收益，说明在难度为 $\eta$ 的题上把正确率提高一点，目标增加多少。第 7.2 节的图画的就是它。
- 三个 $F$ 都单调递增。如果能把每道题都做到 $\eta=1$，三者的最优解相同。区别在于能力有限时题目之间怎么取舍，以及优化路径。
- $2\arcsin\sqrt\eta$ 是二项比例的方差稳定变换。$\hat\eta=K/G$ 的方差为 $\eta(1-\eta)/G$，由 delta 方法 $\mathrm{Var}[2\arcsin\sqrt{\hat\eta}]\approx F'(\eta)^2\cdot\frac{\eta(1-\eta)}G=\frac1G$，与 $\eta$ 无关。GRPO 以每道题自身的采样噪声为单位衡量进步，和第 7.4 节每组 $\sum_j A_j^2=G-1$ 是同一个思路。

---

## 7. think_about_advantage_normalization

> Before running any experiments, think about the difference between normalizing the group advantages by the group std, the group mean, or doing no advantage normalization. What are the pros and cons of each approach? Are there specific settings or examples where one approach seems better?

### 7.1 核心：组内一个标量，组间一个权重

- 三种方法的优势都是 $A_j=(r_j-\mu)/c_G$，$c_G$ 整组共用。对正分母，归一化不改变组内的相对关系，符号、大小顺序、比例都不变。改变的是每组整体乘上的 $1/c_G$，也就是题目之间的权重。
- 第 3–5 节说明这个权重在 $G\to\infty$ 时就是 $w(\eta)$，依次为 $1$、$1/\sqrt{\eta(1-\eta)}$、$1/\eta$。
- 关注相对权重。Adam 的更新 $m/\sqrt v$ 对梯度的整体缩放近似不变，梯度裁剪也会吸收一部分尺度，所以曲线整体乘以常数通常影响较小，要比较的是形状。

### 7.2 三种权重曲线

![三种权重 w(η) 的比较](compare_difficulty_reweights.png)

[Python 绘图脚本](compare_difficulty_reweights.py) · 在本目录运行 `uv run --no-project compare_difficulty_reweights.py` 即可重新生成。

- **蓝线** $w=1$（Dr. GRPO），所有题一视同仁。
- **橙线** $w=1/\eta$（MaxRL），单调递减。难题（$\eta\to0$）权重趋于无穷，$\eta\to1$ 时降到 1，与蓝线在极限点 $(1,1)$ 相接，对易题和 Dr. GRPO 一样。
- **绿线** $w=1/\sqrt{\eta(1-\eta)}$（GRPO），U 形，关于 0.5 对称，最小值 2 在 $\eta=0.5$，两端趋于无穷。
- **绿线与橙线交于 $(0.5,2)$**。$1/\eta>1/\sqrt{\eta(1-\eta)}\iff\sqrt{\eta(1-\eta)}>\eta\iff1-\eta>\eta\iff\eta<0.5$。难的一侧 MaxRL 加权更重，容易的一侧 GRPO 仍在加权，MaxRL 不再加权。
- 图只画了 $w$，实际贡献是 $w\,\nabla_\theta\eta$。当条件平均 score 有界时，$\nabla_\theta\eta$ 在两端本身趋于 0（见下节），单看图会高估两端题目的实际贡献。

### 7.3 实际贡献 $w\,\nabla_\theta\eta$

用式 (6) 把 $\nabla_\theta\eta$ 写成 $\eta\,g_+$ 或 $-(1-\eta)\,g_-$。

| 方法 | $w\,\nabla_\theta\eta$（用 $g_+$） | $w\,\nabla_\theta\eta$（用 $g_-$） | $\eta\to0$ | $\eta\to1$ |
|---|---|---|---|---|
| 不归一化 | $\eta\,g_+$ | $-(1-\eta)\,g_-$ | $\propto\eta$ | $\propto1-\eta$ |
| std | $\sqrt{\frac\eta{1-\eta}}\,g_+$ | $-\sqrt{\frac{1-\eta}\eta}\,g_-$ | $\propto\sqrt\eta$ | $\propto\sqrt{1-\eta}$ |
| mean | $g_+$ | $-\frac{1-\eta}\eta\,g_-$ | 不衰减 | $\propto1-\eta$ |

$g_+$、$g_-$ 是正确、错误回答的平均 score。表中两端的比较只看显式的 $\eta$ 因子。

- 不归一化时，难题和易题的贡献都线性衰减。梯度主要来自中等难度的题。
- std 在两端衰减得慢一些（平方根），对称地照顾难题和易题。
- mean 对难题的贡献不衰减。只要采到正确回答，它就以 $g_+$（正确回答的平均方向）全额进入更新。易题照样线性衰减。

### 7.4 有限 $G$ 的例子（$G=8$）

0/1 奖励下，有 $K$ 条正确回答的组，$\mu=\hat\eta=K/G$，样本 std 为 $\sqrt{\frac G{G-1}\hat\eta(1-\hat\eta)}$（式 (10)、(15)）。

| 组 | $\mu$ | std | 方法 | 正确回答的 $A$ | 错误回答的 $A$ | 组系数 $1/c_G$ | 相对 4/8 组 | $\sum_j A_j^2$ |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1/8 | 0.125 | 0.354 | 不归一化 | +0.875 | −0.125 | 1 | 1 | 0.875 |
| | | | std | +2.47 | −0.354 | 2.83 | **1.51** | 7 |
| | | | mean | +7 | −1 | 8 | **4** | 56 |
| 4/8 | 0.5 | 0.535 | 不归一化 | +0.5 | −0.5 | 1 | 1 | 2 |
| | | | std | +0.935 | −0.935 | 1.87 | 1 | 7 |
| | | | mean | +1 | −1 | 2 | 1 | 8 |
| 7/8 | 0.875 | 0.354 | 不归一化 | +0.125 | −0.875 | 1 | 1 | 0.875 |
| | | | std | +0.354 | −2.47 | 2.83 | 1.51 | 7 |
| | | | mean | +0.143 | −1 | 1.14 | 0.571 | 1.14 |
| 0/8、8/8 | 0 或 1 | 0 | 三种 | 0 | 0 | — | — | 0 |

1. **组内比例不变。** 1/8 组里正确与错误回答的优势之比在三种方法下都是 $-7$（绝对值 $0.875/0.125\approx2.47/0.354\approx7/1=7$），4/8 组都是 $-1$。每组优势之和都是 0，归一化只是给整组乘一个数。
2. **组间权重与理论一致。** 1/8 组相对 4/8 组的权重是 1、1.51、4，正好等于 $w(1/8)/w(1/2)$。
   - std 给出 $\sqrt{\frac{0.5\times0.5}{0.125\times0.875}}=\sqrt{16/7}=4/\sqrt7\approx1.51$。
   - mean 给出 $0.5/0.125=4$。

   0/1 奖励下这在有限 $G$ 也精确成立。组系数就是 $w(\hat\eta)$（std 多一个对所有组相同的 $\sqrt{(G-1)/G}$，比值中约掉）。与极限的唯一区别是 $\hat\eta=K/G$ 只是 $\eta$ 的估计，带噪声（第 7.5 节）。
3. **1/8 与 7/8。**
   - std 对称。两组都是 4/8 组的 1.51 倍，只是角色互换。1/8 组唯一的正确回答得 +2.47，7/8 组唯一的错误回答得 −2.47。
   - mean 不对称。1/8 组是 4 倍，7/8 组只有 0.571 倍。错误回答的优势恒为 $\frac{0-\mu}\mu=-1$，正确回答的优势 $\frac{G-K}K$ 随 $K$ 减小而增大。MaxRL 放大罕见的成功，不放大罕见的失败。
   - 不归一化时组系数都是 1，但 1/8、7/8 组的 $\sum_j A_j^2$ 只有 4/8 组的 0.44 倍，中等难度的题本来就占主导。
4. **每组的更新大小 $\sum_j A_j^2$。** 它是组内优势向量长度的平方，可以作为该组梯度大小的代理。不同回答的 score 不正交，所以它不完全等于梯度范数的平方。
   - 不归一化时 $\sum_j(r_j-\mu)^2=G\hat\eta(1-\hat\eta)$，中等难度最大。
   - std 给出 $\sum_j(r_j-\mu)^2/\mathrm{std}^2=G-1$，每个非退化组都相同（忽略 eps）。这就是 handout 4.1.6 节说的稳定技巧，每组更新的大小大致相等。
   - mean 给出 $G(1-\hat\eta)/\hat\eta$，越难越大（56、8、1.14）。
5. **0/8 和 8/8。** 优势全为 0，归一化不能凭空制造信号。

### 7.5 噪声：$\hat\eta$ 只来自 8 个样本

设某道难题的真实正确率 $\eta=0.125$，组内正确条数 $K\sim\mathrm{Bin}(8,0.125)$。

| $K$ | 概率 | $\hat\eta$ | std 的组系数 $1/\mathrm{std}$ | mean 的组系数 $1/\mu$ |
|---|---:|---|---|---|
| 0 | 0.344 | 0 | 无信号 | 无信号 |
| 1 | 0.393 | 0.125 | 2.83 | 8 |
| 2 | 0.196 | 0.25 | 2.16 | 4 |
| 3 | 0.056 | 0.375 | 1.93 | 2.67 |
| ≥ 4 | 0.011 | ≥ 0.5 | — | — |

- 同一道题，组系数随采样运气变化。mean 在 8、4、2.67 之间（差 3 倍），std 在 2.83、2.16、1.93 之间（差 1.47 倍），不归一化恒为 1。加权越激进，越依赖 $\hat\eta$ 的准确性，额外引入的方差越大。
- 最大的系数落在证据最少的组上。$K=1$ 时整组方向只由一条正确回答决定。如果这条回答是蒙对的，或钻了奖励函数的空子，mean 会把它放大成本步更新的主导方向。
- 增大 $G$ 能降低 $\hat\eta$ 的噪声。这对 std 和 mean 比对不归一化更重要。

### 7.6 联系 seed 339

[training.csv](../experiments/grpo-standard-on-policy/training.csv) 中 seed 339 的开头有如下特点。

- step 0–4 每步 32 组中最多 1 组有信号，整批 256 条回答最多 1 条正确。
- step 0–13 每步最多 3 组有信号，最多 4 条正确，有信号的组都是 1/8 或 2/8。

由此可以看出以下几点。

- **只有一组有信号时**，梯度是这一组的 $\hat g_G(x)$ 乘一个标量，三种方法方向相同。Adam 对整体缩放近似不变，梯度裁剪也会把过大的范数压到 1，步长也相近。单纯放大的作用有限。
- **几组都是 1/8 或 2/8 时**，各组 $\hat\eta$ 相近，三种方法的相对权重也相近。1/8 组相对 2/8 组，mean 是 2 倍，std 是 1.31 倍。
- 所以换归一化很难解决 339 的慢启动，瓶颈是有信号的组太少。增大 $G$ 更直接。$P(K\ge1)=1-(1-\eta)^G$，$\eta=0.01$ 时 $G=8$ 只有 7.7%，$G=32$ 为 27.5%。这里算的是单组至少答对一次的概率。
- 有多组信号且难度不同时，mean 的放大才起作用。真正做对的难题被放大，梯度偏向难题，偶然的成功也被放大。339 最终回答只有约 11 个 token，格式通过率最高却答对最少（见[实验报告](../experiments/grpo-standard-on-policy/README.md)）。如果偶然答对的恰好是只给数字的短回答，mean 会把它放大得更多。这只是个假设，报告里已说明短答与低分同时出现不能判定因果。

### 7.7 各方法的优缺点

**不归一化（Dr. GRPO）**

- 优点
  - 极限是原始目标 $\mathbb E_x[\eta]$ 的梯度（第 3 节）。有限 $G$ 只差公共因子 $(G-1)/G$，期望方向不变。
  - 不放大 $\hat\eta$ 的噪声，也不放大偶然的成功或失败。
  - 对奖励平移不变（已减去均值）。
- 缺点
  - 优势随奖励尺度线性缩放，学习率要跟着奖励的量纲调。
  - 难题和易题的贡献分别 $\propto\eta$、$\propto1-\eta$，信号集中在中等难度。训练早期大部分题很难时，有效梯度很小。
  - 每步梯度大小随这一批的难度分布波动（$\sum_j A_j^2=G\hat\eta(1-\hat\eta)$）。

**除以 std（GRPO）**

- 优点
  - 对奖励的平移和正缩放都不变，换一套奖励设计不必重调学习率。
  - 每个非退化组 $\sum_j A_j^2=G-1$，各组更新大小相同，训练稳定（handout 4.1.6 节）。
  - 适用于连续奖励。
- 缺点
  - 不再是原始目标的梯度，带有按难度的偏置（Dr. GRPO 论文称为 question-level difficulty bias）。
  - 易题同样被加权。7/8 组唯一的错误回答得 −2.47，梯度花在把 7/8 推到 8/8 上。
  - 组内奖励几乎相同时 std 很小，微小差异被放大到 $\pm1$ 量级。0/1 奖励、$G=8$ 时非零 std 至少 0.354，问题不大。连续奖励（例如奖励模型打出 0.71、0.70、0.72）下会放大噪声。
  - 0/1 奖励下 std 只是 $\hat\eta$ 的函数，尺度不变性用不上，剩下的主要是难度加权。

**除以均值（MaxRL）**

- 优点
  - 极限是 $\nabla_\theta\mathbb E_x[\log\eta]$，即最大化答对的对数似然（第 5 节）。$\eta\to0$ 时 $\log\eta\to-\infty$，这个目标最在意把做不出的题变成偶尔做得出。
  - 难题的贡献不衰减（$w\,\nabla_\theta\eta=g_+$），成功稀少时学得快。
  - 易题权重趋于 1，不会像 std 那样追着罕见的失败。
  - 对奖励正缩放不变。
- 缺点
  - 方差最大。组系数 $1/\hat\eta$ 随采样运气大幅波动（第 7.5 节），最大的系数给证据最少的组。
  - 偶然的成功（蒙对、奖励函数的漏洞）会被放大成主导方向。
  - 对奖励平移不再不变。要求 $r\ge0$ 且 0 表示失败。有负奖励（例如格式惩罚）时 $\mu$ 可能接近 0 或为负。

**不变性汇总**

| 方法 | $r\to r+b$ | $r\to a\,r$（$a>0$） |
|---|---|---|
| 不归一化 | 不变 | 优势乘以 $a$ |
| std | 不变 | 不变 |
| mean | 改变 | 不变 |

### 7.8 适用场景

| 场景 | 更合适 | 理由 |
|---|---|---|
| 0/1 可验证奖励，题偏难，成功稀少 | mean | 难题的贡献不衰减，$G=8$ 时 1/8 组的权重是 4/8 组的 4 倍。 |
| 奖励可能被钻空子或有噪声 | 不归一化 | mean 把单个可疑的成功放大到 +7，std 到 +2.47，不归一化只有 +0.875。 |
| 大部分题已掌握，想把 90% 推到 99% | std | 罕见错误被放大（7/8 组的错误回答 −2.47，权重是 4/8 组的 1.51 倍）。 |
| 想把梯度留给还没学会的题 | mean 或不归一化 | 易题不被额外加权（7/8 组 mean 为 0.571 倍，不归一化为 1 倍）。 |
| 奖励尺度未知、连续奖励或多种奖励混合 | std | 平移、缩放都不变。 |
| 目标就是平均正确率 $\mathbb E_x[\eta]$ | 不归一化 | 三者中唯一在极限下无偏的选择，再配合 constant 长度归一化就是 Dr. GRPO。 |
| $G$ 很小 | 不归一化或 std | $\hat\eta$ 只有几个取值，$1/\hat\eta$ 波动大。$G=2$ 时有信号的组只能是 1/2，三种方法只差一个全局常数。 |
| 每步只有一两组有信号（seed 339 早期） | 都差不多 | 单组时方向相同，尺度可被 Adam 部分吸收。应设法增加有信号的组。 |

### 7.9 简答

三种归一化都只是给每组优势乘一个组级标量，组内相对关系不变，改变的是题目之间的权重。$Z=G$、$G\to\infty$ 时，不归一化对应 $w=1$，是原始目标 $\mathbb E_x[\eta]$ 的无偏梯度。除以 std 对应 $w=1/\sqrt{\eta(1-\eta)}$，同时放大很难和很容易的题。除以均值对应 $w=1/\eta$，即 $\nabla_\theta\mathbb E_x[\log\eta]$，只放大难题。$G=8$ 时 1/8 组相对 4/8 组的权重分别为 1、1.51、4。

不归一化最忠实于目标，不放大噪声，但难题信号弱，优势大小随奖励尺度变化。std 对奖励平移和缩放都不变，每组更新大小相同，最稳定。但它带难度偏置，会追着易题的罕见错误（7/8 组的错误回答 −2.47），连续奖励下还会放大微小差异。mean 在成功稀少的难题上学得最快，但组系数 $1/\hat\eta$ 噪声最大，会把单个偶然的成功放大到 +7，并且要求奖励非负、0 表示失败。题偏难且奖励可靠时选 mean，奖励尺度不确定或看重稳定时选 std，目标是平均正确率或奖励有噪声时选不归一化。

---

## 8. 结论

1. 三种归一化都是组级标量。组内关系不变，组间按难度重新加权，权重分别是 $1$、$1/\sqrt{\eta(1-\eta)}$、$1/\eta$。
2. $w$ 只依赖 $\eta$ 时，带 stopgrad 的代理目标与 $\mathbb E_x[F(\eta)]$ 梯度相同。$F$ 分别为 $\eta$、$2\arcsin\sqrt\eta$、$\log\eta$。只有 Dr. GRPO 优化的是原始目标。
3. 0/1 奖励下，有限 $G$ 的组系数即 $w(\hat\eta)$（std 差一个公共因子）。$G=8$ 时 1/8 组相对 4/8 组的权重为 1 ∶ 1.51 ∶ 4，与理论一致。
4. 加权越激进，越依赖 $\hat\eta$ 的准确性。mean 的组系数波动最大，最大的系数落在证据最少的组上。
5. 只有一组有信号时三种方法等价到一个正比例因子，归一化解决不了信号稀少的问题。

---

## 参考

- CS336 Spring 2026, Assignment 5 handout。2.3 节（0/1 奖励），4.1 节式 (9)–(17)（策略梯度、baseline、score function 期望为 0），4.1.6 节式 (25) 与 Algorithm 1 的式 (29)、(30)（std 归一化），5.1 节式 (33)（Dr. GRPO），5.2 节式 (35)（RFT），5.3 节式 (37)–(43)（MaxRL 与本题）。
- Z. Liu et al., 2025. *Understanding R1-Zero-Like Training: A Critical Perspective.*（Dr. GRPO）
- F. Tajwar et al., 2026. *Maximum Likelihood Reinforcement Learning*（MaxRL）. arXiv:2602.02710.
- [rlvr_to_grpo.md](rlvr_to_grpo.md) 介绍策略梯度与 baseline 的一般推导。
- [baseline_calcs.md](baseline_calcs.md) 讨论 baseline 对方差的影响。
- [grpo_length_normalization.md](grpo_length_normalization.md) 对比 sequence 与 constant 长度归一化。
