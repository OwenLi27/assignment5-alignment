# baseline_calcs - 两动作策略的方差计算

个人学习笔记：作业 5 第 4.1.5 节 `baseline_calcs` 的推导记录。

## 0. 结论速览

| | 结果 |
|---|---|
| 梯度的期望 | $\mathbb{E}[Z] = p(1-p)$，和 $b$ 无关 |
| (a) 不带 baseline | $\mathrm{Var} = \dfrac{p(1-p)^3}{n} = \dfrac{1}{n} \cdot \dfrac{e^{-3\theta}}{(1+e^{-\theta})^4}$ |
| (b) 常数 baseline $b$ | $\mathrm{Var} = \dfrac{p(1-p)(1-p-b)^2}{n}$ |
| 比较：取 $b = p$ | 只有 $0 < p < \frac{2}{3}$ 时方差更小；$p > \frac{2}{3}$ 时反而更大 |
| 方差最小的 $b$ | $b^* = 1 - p$，此时方差为 0 |

---

## 1. 问题设定

- 动作 $A \in \{0, 1\}$，策略 $\pi_\theta(A = 1) = p = \sigma(\theta) = \frac{1}{1 + e^{-\theta}}$，$\pi_\theta(A = 0) = 1 - p$。
- 奖励 $r(A) = \mathbb{1}\{A = 1\}$。
- 两个估计量（handout 式 (18)、(19)），$A_1, \dots, A_n$ 独立地从 $\pi_\theta$ 采样：

$$\hat{g} = \frac{1}{n}\sum_{i=1}^{n} r(A_i)\, \nabla_\theta \log \pi_\theta(A_i), \qquad \hat{g}_b = \frac{1}{n}\sum_{i=1}^{n} \big(r(A_i) - b\big)\, \nabla_\theta \log \pi_\theta(A_i) \qquad (1)$$

- 记单个样本为 $Z = \big(r(A) - b\big)\, \nabla_\theta \log \pi_\theta(A)$（$b = 0$ 就是 $\hat{g}$ 的单个样本）。$n$ 个独立同分布样本取平均，方差缩小 $n$ 倍：

$$\mathrm{Var}(\hat{g}_b) = \frac{\mathrm{Var}(Z)}{n} = \frac{\mathbb{E}[Z^2] - \mathbb{E}[Z]^2}{n} \qquad (2)$$

---

## 2. 预备：score function 和换算公式

利用 $\sigma'(\theta) = \sigma(\theta)\big(1 - \sigma(\theta)\big) = p(1-p)$：

$$\nabla_\theta \log \pi_\theta(A{=}1) = \frac{\sigma'(\theta)}{\sigma(\theta)} = 1 - p, \qquad \nabla_\theta \log \pi_\theta(A{=}0) = \frac{-\sigma'(\theta)}{1 - \sigma(\theta)} = -p \qquad (3)$$

$\theta$ 形式和 $p$ 形式之间的换算：

$$p = \frac{1}{1+e^{-\theta}}, \qquad 1 - p = \frac{e^{-\theta}}{1+e^{-\theta}}, \qquad e^{-\theta} = \frac{1-p}{p}, \qquad 1 + e^{-\theta} = \frac{1}{p} \qquad (4)$$

---

## 3. (a) 不带 baseline

| 动作 | 概率 | $r$ | score function | $Z = r \cdot \nabla_\theta \log \pi_\theta$ |
|---|---|---|---|---|
| $A = 1$ | $p$ | 1 | $1 - p$ | $1 - p$ |
| $A = 0$ | $1 - p$ | 0 | $-p$ | $0$ |

$$\mathbb{E}[Z] = p(1-p), \qquad \mathbb{E}[Z^2] = p(1-p)^2 \qquad (5)$$

$$\mathrm{Var}(Z) = p(1-p)^2 - p^2(1-p)^2 = p(1-p)^2(1-p) = p(1-p)^3 \qquad (6)$$

所以

$$\boxed{\mathrm{Var}(\hat{g}) = \frac{p(1-p)^3}{n} = \frac{1}{n} \cdot \frac{e^{-3\theta}}{(1+e^{-\theta})^4}} \qquad (7)$$

换算：把分母的四次方拆成 $(1+e^{-\theta}) \cdot (1+e^{-\theta})^3$，由式 (4) 得 $\frac{e^{-3\theta}}{(1+e^{-\theta})^4} = \frac{1}{1+e^{-\theta}} \cdot \Big(\frac{e^{-\theta}}{1+e^{-\theta}}\Big)^3 = p(1-p)^3$。

**检查**
- $\theta = 0$（$p = 0.5$）：$p(1-p)^3 = \frac{1}{16}$；$\theta$ 形式为 $\frac{e^{0}}{2^4} = \frac{1}{16}$，两者一致。
- $\theta \to +\infty$（$p \to 1$）：每次几乎都采到 $A = 1$，而 $Z = 1 - p \to 0$，方差趋于 0。
- $\theta \to -\infty$（$p \to 0$）：$Z$ 几乎总是 0，偶尔取到 $1 - p$，方差也趋于 0。

---

## 4. (b) 带常数 baseline

| 动作 | 概率 | $r - b$ | score function | $Z$ |
|---|---|---|---|---|
| $A = 1$ | $p$ | $1 - b$ | $1 - p$ | $(1-b)(1-p)$ |
| $A = 0$ | $1 - p$ | $-b$ | $-p$ | $bp$（两个负号相乘为正） |

**期望和 $b$ 无关（无偏）**

$$\mathbb{E}[Z] = p(1-b)(1-p) + (1-p)\,bp = p(1-p)\big[(1-b) + b\big] = p(1-p) \qquad (8)$$

和式 (5) 相同，在具体例子里验证了“减去 baseline 不改变期望”。

**二阶矩和方差**

$$\mathbb{E}[Z^2] = p(1-b)^2(1-p)^2 + (1-p)\,b^2p^2 = p(1-p)\big[(1-b)^2(1-p) + b^2 p\big] \qquad (9)$$

$$\mathrm{Var}(Z) = p(1-p)\big[(1-b)^2(1-p) + b^2 p - p(1-p)\big] \qquad (10)$$

化简方括号：

$$
\begin{aligned}
(1-b)^2(1-p) + b^2 p - p(1-p) &= (1-p) - 2b(1-p) + b^2(1-p) + b^2 p - p(1-p) \\
&= (1-p)^2 - 2b(1-p) + b^2 \\
&= (1 - p - b)^2
\end{aligned}
\qquad (11)
$$

所以

$$\boxed{\mathrm{Var}(\hat{g}_b) = \frac{p(1-p)(1-p-b)^2}{n}} \qquad (12)$$

**$\theta$ 形式（中间结果）**

记 $u = e^{-\theta}$：

$$\mathrm{Var}(\hat{g}_b) = \frac{1}{n} \cdot \frac{b^2 u + 2b(b-1)\,u^2 + (1-b)^2 u^3}{(1+u)^4} = \frac{1}{n} \cdot \frac{u\,\big(u(1-b) - b\big)^2}{(1+u)^4} \qquad (13)$$

分子提出公因子 $u$ 后，剩下的三项是完全平方。用式 (4) 换成 $p$：
- $u(1-b) - b = \frac{(1-p)(1-b) - bp}{p} = \frac{1 - p - b}{p}$；
- $u = \frac{1-p}{p}$，$\frac{1}{(1+u)^4} = p^4$；
- 合起来：$p^4 \cdot \frac{1-p}{p} \cdot \frac{(1-p-b)^2}{p^2} = p(1-p)(1-p-b)^2$，与式 (12) 一致。

**检查**
- $b = 0$：退回式 (7) 的 $p(1-p)^3 / n$。
- 方差是“非负数 × 平方”，恒 $\ge 0$。（中间推错过一次：$\theta = 0$ 时算出负方差，说明推导有误。）
- $p \to 0$ 或 $p \to 1$ 时趋于 0，不发散：$Z$ 只取 $(1-b)(1-p)$ 和 $bp$ 两个有界的值，方差不可能无穷大。

---

## 5. 比较：$b = p$ vs 不带 baseline

$$\mathrm{Var}_{b=p} = \frac{p(1-p)(1-2p)^2}{n}, \qquad \mathrm{Var}_{b=0} = \frac{p(1-p)(1-p)^2}{n} \qquad (14)$$

两边约去公因子 $\frac{p(1-p)}{n} > 0$，只需比较 $(1-2p)^2$ 和 $(1-p)^2$，即比较 $\lvert 1-2p \rvert$ 和 $1-p$（$1 - p > 0$）：
- $p \le \frac{1}{2}$：$\lvert 1-2p \rvert = 1-2p < 1-p$（因为 $p > 0$），方差更小；
- $p > \frac{1}{2}$：$\lvert 1-2p \rvert = 2p-1 < 1-p \iff p < \frac{2}{3}$。

**结论**：$b = p$ 在 $0 < p < \frac{2}{3}$ 时降低方差，$p = \frac{2}{3}$ 时相等，$p > \frac{2}{3}$ 时增大方差。

**直观解释**：比较两种情况下的 $Z$：

| 动作 | 概率 | $Z$（$b = 0$） | $Z$（$b = p$） |
|---|---|---|---|
| $A = 1$ | $p$ | $1 - p$ | $(1-p)^2$ |
| $A = 0$ | $1 - p$ | $0$ | $p^2$ |

- 不带 baseline 时，错误动作的 $Z = 0$，不贡献梯度。加了 baseline，错误动作也得到非零权重（$p^2$），也就是“压低错误动作”的信号。
- $p$ 很大时，错误动作很少出现，但一出现，$Z = p^2$ 就很大，远离均值 $p(1-p)$，于是方差被放大。

**数值例子**

| $p$ | $\mathrm{Var}_{b=0} \cdot n$ | $\mathrm{Var}_{b=p} \cdot n$ | 变化 |
|---|---|---|---|
| 0.3 | $0.3 \times 0.7^3 \approx 0.103$ | $0.3 \times 0.7 \times 0.4^2 \approx 0.034$ | 约缩小为 $\frac{1}{3}$ |
| 0.9 | $0.9 \times 0.1^3 = 0.0009$ | $0.9 \times 0.1 \times 0.8^2 = 0.0576$ | 增大 64 倍 |

---

## 6. 延伸：方差最小的 baseline

- 由式 (12)，方差 $\propto (1-p-b)^2$，在 $b^* = 1 - p$ 时取最小值 **0**。
- **为什么是 0**：代入 $b = 1-p$，两个动作的 $Z$ 分别是 $(1-b)(1-p) = p(1-p)$ 和 $bp = (1-p)p$，完全相同，都等于真实梯度 $p(1-p)$。不管采到哪个动作，单个样本就是精确的梯度。
- **最优 $b$ 不是期望奖励**：期望奖励是 $p$，最优 baseline 却是 $1-p$。
- **一般公式**：由式 (8)，$\mathbb{E}[Z]$ 与 $b$ 无关，所以最小化方差等价于最小化 $\mathbb{E}\big[(r-b)^2 g^2\big]$，其中 $g = \nabla_\theta \log \pi_\theta(A)$。对 $b$ 求导并令导数为 0：

$$-2\,\mathbb{E}\big[(r - b)\, g^2\big] = 0 \;\Rightarrow\; b^* = \frac{\mathbb{E}[r\, g^2]}{\mathbb{E}[g^2]} \qquad (15)$$

  即用 $g^2$ 加权的平均奖励。本例中 $\mathbb{E}[g^2] = p(1-p)^2 + (1-p)p^2 = p(1-p)$，$\mathbb{E}[r g^2] = p(1-p)^2$，所以 $b^* = 1-p$，与上面一致。
- **$b^*$ 仍然是合法的 baseline**：它依赖策略（$p$），但不依赖采到的动作，所以不引入偏差（handout：baseline 可以是 "a function of the policy"）。
- **方差能降到 0 是这个例子特有的**：只有两种结果，一个可调的标量 $b$ 就能把两个 $Z$ 值调成一样。语言模型的回答空间巨大，梯度又是高维向量，一个标量 baseline 消不掉方差。

---

## 7. 结论

1. **baseline 不改变期望**：无论 $b$ 取多少，$\mathbb{E}[Z] = p(1-p)$（式 (8)）。
2. **baseline 会改变方差，而且不一定变小**：$\mathrm{Var} \propto (1-p-b)^2$ 是 $b$ 的二次函数。取 $b = p$（期望奖励）时，只有 $p < \frac{2}{3}$ 才降低方差。
3. **方差最小的 baseline 不是期望奖励**：本例中 $b^* = 1 - p$，方差为 0；一般情况下是用 $g^2$ 加权的平均奖励（式 (15)）。
4. **样本数**：所有结果都带 $\frac{1}{n}$，增加样本总能降低方差。
5. **与 GRPO 的联系**：GRPO 用组内平均奖励当 baseline，相当于在估计 $b = p$。这个选择方便，也（近似）无偏，但既不是方差最优的，也不保证一定降低方差。

---

## 参考

- CS336 Spring 2026, Assignment 5 handout, 4.1.5 节（Baselines），式 (15)–(19)。
- [rlvr_to_grpo.md](rlvr_to_grpo.md) 第 3 节：策略梯度与 baseline 的一般推导。
- Greensmith, Bartlett & Baxter, 2004. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning.*
