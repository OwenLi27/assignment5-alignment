# Importance reweighting 中的偏差与方差

CS336 Assignment 5 §6.3 · `think_about_importance_reweighting` · Handout 第 36 页

## 1. 三种方法的比较

旧策略 $\pi_0$ 生成一批回答后，模型可能用这批数据更新多次。随着当前策略 $\pi_\theta$ 逐渐偏离旧策略，这批回答就越来越难代表当前策略会生成的回答。重要性加权可以修正这种分布差异，但少数极端权重也可能让梯度估计的方差变大。

| 方法 | 偏差来源 | 权重对方差的影响 | 适用场景 |
| --- | --- | --- | --- |
| No reweighting | 忽略新旧策略的分布差异 | 权重恒为 1，不引入额外波动 | 新旧策略接近，rollout 复用次数少 |
| PPO/GRPO | 忽略前后缀的分布变化，并裁剪目标 | 对局部概率变化敏感，裁剪限制部分极端更新 | 策略有一定偏移，需要区分各 token 的变化 |
| GSPO | 用几何平均替代概率比的连乘，并裁剪目标 | 能平滑局部波动，整条回答共享权重 | 长链推理、序列级奖励、局部概率波动较大 |

### (a) No importance reweighting

所有 token 的权重都为 1。如果刚采样完还没更新参数，新旧策略相同，此时无需修正分布差异。随着同一批 rollout 被反复使用，忽略策略偏移带来的偏差可能增大。因此，学习率较小、每批数据只用一次或少数几次时，这种做法很有吸引力。

introduces no additional variance from importance weights but can suffer from substantial bias as the current policy diverges from the behavior policy. It is preferable in near-on-policy settings with small learning rates and limited rollout reuse.

### (b) PPO/GRPO 的 token 级加权

每个 token 使用自己的概率比

$$
w_t = \frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_0(y_t\mid x,y_{<t})}.
$$

它能区分同一条回答中哪些 token 的概率升高了、哪些降低了。但第 $t$ 项只修正当前位置，前缀和后缀仍按旧策略采样。即使不裁剪，这也只是在优化一个[代理目标](pair_token_level_reweightings.md)。裁剪进一步引入偏差，同时限制部分极端概率比对更新的影响。

partially corrects distribution shift while controlling variance through token-level ratios and clipping. However, ignoring prefix and suffix reweighting and applying clipping introduce bias. It is suitable when fine-grained token-level policy changes are important.


### (c) GSPO 的序列级加权

GSPO 对长度为 $L$ 的回答使用一个共享权重

$$
s = \left(\prod_{t=1}^{L} w_t\right)^{1/L}
  = \exp\left(\frac{1}{L}\sum_{t=1}^{L}\log w_t\right).
$$

例如，若四个 token 的概率比分别为 $2, 0.5, 1, 1$，则 $s=1$。GRPO 能区分前两个 token 的变化，GSPO 则让它们在对数空间中相互抵消。如果这些变化主要来自局部噪声，而奖励又只评价整条推理过程的最终答案，平滑波动就可能让训练更稳定。代价是几何平均改变了完整序列的重要性权重，裁剪也会引入偏差。

smooths token-level fluctuations through the geometric mean and can reduce gradient variance, at the cost of bias introduced by geometric averaging and clipping. It may be preferable for long reasoning sequences with sequence-level rewards and noisy token-level importance ratios.


## 2. 如何理解偏差与方差的权衡

完整序列的重要性采样（Full IS）使用 $\prod_{t=1}^{L} w_t$。在旧策略覆盖当前策略的支持集时，它可以精确修正序列分布，但长序列上的连乘可能产生极端权重。另一个极端是完全不加权，避免了权重波动，却保留了分布偏移。

**GRPO 和 GSPO 的偏差与梯度方差没有固定排序。** 判断哪一种更合适，关键在于局部概率变化包含多少有用信息、不同 token 的变化是否相关，以及新旧策略已经偏离了多远。
