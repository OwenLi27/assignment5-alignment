# Pairwise token-level importance reweighting

CS336 Assignment 5 §6.2.1 · `derive_surrogate_objectives` · Handout 式 (50)–(55)

## 1. 从梯度估计量反推目标函数

设回答长度固定为偶数 $L$，按 $(1,2),(3,4),\ldots,(L-1,L)$ 分成 $L/2$ 对。给定题目 $x\sim\rho$，实际回答 $y$ 由旧策略 $\pi_0(\cdot\mid x)$ 采样。

$$
p_s=\pi_\theta(y_s\mid x,y_{<s}),\qquad
q_s=\pi_0(y_s\mid x,y_{<s}).
$$

第 $t$ 对 token 的条件联合概率分别记为

$$
P_t=p_{2t-1}p_{2t},\qquad Q_t=q_{2t-1}q_{2t}.
$$

这里用的是自回归链式法则。第二个 token 的条件 $y_{<2t}$ 已经包含第一个 token $y_{2t-1}$，所以相乘不需要假设两个 token 相互独立。

用这套记号，题目式 (55) 给出的单样本梯度估计量可以写成

$$
\hat g_\theta(x,y)
=\sum_{t=1}^{L/2}
\frac{P_t}{Q_t}\,r(y\mid x)\,\nabla_\theta\log P_t.
$$

每一对用的都是**整条回答的奖励** $r(y\mid x)$。要找的是一个标量目标 $J_\theta^{\mathrm{pair}}$，使它的梯度等于 $\mathbb E_{x\sim\rho,\,y\sim\pi_0(\cdot\mid x)}[\hat g_\theta(x,y)]$。

## 2. 反向使用 Log Derivative Trick

由 $P_t\nabla_\theta\log P_t=\nabla_\theta P_t$ 得

$$
\begin{aligned}
\frac{P_t}{Q_t}\,r(y\mid x)\,\nabla_\theta\log P_t
&=\frac{r(y\mid x)}{Q_t}\,\nabla_\theta P_t\\
&=\nabla_\theta\left[\frac{P_t}{Q_t}\,r(y\mid x)\right].
\end{aligned}
$$

第二个等号用到了两个条件。更新期间旧策略 $\pi_0$ 固定，且给定 $x,y$ 后，奖励函数不显式依赖 $\theta$。所以求导时 $Q_t$ 和 $r(y\mid x)$ 都是常数。

再对题目和旧策略生成的回答取期望。由于采样分布也不依赖 $\theta$，在可交换求导与期望的条件下，可以把梯度提到最外层。

$$
\begin{aligned}
\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(\cdot\mid x)}
[\hat g_\theta(x,y)]
&=\mathbb E_{x\sim\rho}\mathbb E_{y\sim\pi_0(\cdot\mid x)}
\left[\sum_{t=1}^{L/2}
\nabla_\theta\left(\frac{P_t}{Q_t}r(y\mid x)\right)\right]\\
&=\nabla_\theta\mathbb E_{x\sim\rho}
\left[\sum_{t=1}^{L/2}
\mathbb E_{y\sim\pi_0(\cdot\mid x)}
\left[\frac{P_t}{Q_t}r(y\mid x)\right]\right].
\end{aligned}
$$

至此，去掉最外层的 $\nabla_\theta$，就得到了目标函数的重要性加权形式。接下来要解释，里面每一项究竟对应哪个策略。

## 3. 展开旧策略，消掉分母

固定 $x$ 和第 $t$ 对 token，把内层期望展开为对所有完整回答的求和。

$$
\mathbb E_{y\sim\pi_0(\cdot\mid x)}
\left[\frac{P_t}{Q_t}r(y\mid x)\right]
=\sum_y\underbrace{\pi_0(y\mid x)\frac{P_t}{Q_t}}_{\tilde\pi_t(y\mid x)}
r(y\mid x).
$$

$$
\begin{aligned}
\tilde\pi_t(y\mid x)
&=\pi_0(y\mid x)\frac{P_t}{Q_t}\\
&=\left(\prod_{s=1}^{2t-2}q_s\right)
\underbrace{q_{2t-1}q_{2t}}_{Q_t}
\left(\prod_{s=2t+1}^{L}q_s\right)
\frac{P_t}{Q_t}\\
&=\left(\prod_{s=1}^{2t-2}q_s\right)
p_{2t-1}p_{2t}
\left(\prod_{s=2t+1}^{L}q_s\right).
\end{aligned}
$$

这里假设旧策略覆盖代理策略可能生成的回答，从而可以使用重要性采样。第一对之前和最后一对之后的空乘积均取 1。

## 4. 结果

把简写还原，第 $t$ 个代理策略（surrogate policy）为

$$
\boxed{
\begin{aligned}
\tilde\pi_t(y\mid x)
={}&\left(\prod_{s=1}^{2t-2}\pi_0(y_s\mid x,y_{<s})\right)\\
&\cdot\pi_\theta(y_{2t-1}\mid x,y_{<2t-1})
\cdot\pi_\theta(y_{2t}\mid x,y_{<2t})\\
&\cdot\left(\prod_{s=2t+1}^{L}\pi_0(y_s\mid x,y_{<s})\right).
\end{aligned}
}
$$

代回第 2 节，得到式 (55) 对应的 **surrogate objective**。

$$
\boxed{
J_\theta^{\mathrm{pair}}
=\mathbb E_{x\sim\rho}
\left[
\sum_{t=1}^{L/2}
\mathbb E_{y\sim\tilde\pi_t(\cdot\mid x)}
\left[r(y\mid x)\right]
\right]
}
$$

因此 $\mathbb E[\hat g_\theta]=\nabla_\theta J_\theta^{\mathrm{pair}}$。式 (55) 对各对 token 求和，所以目标也求和。若改成平均，梯度会多出 $2/L$ 的因子。
