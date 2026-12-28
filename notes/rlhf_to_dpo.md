# RLHF - 从PPO到DPO - 简化原理与推导

## 0. 核心观点

- **RLHF**：先用人类偏好数据训练一个奖励模型 $r_\phi$，再用 RL（PPO）让策略在奖励模型下拿高分，同时用 KL 惩罚把策略拴在参考模型附近。
- **DPO**（Direct Preference Optimization，直接偏好优化）：在 KL 约束下，"奖励"和"最优策略"之间有固定的换算公式，所以奖励可以写成策略的函数，直接在偏好数据上训练策略。奖励模型和 RL 都省掉了，剩下一个类似二分类的监督学习问题。"Direct" 指的就是跳过奖励模型、直接优化策略。
- 讲座（"DPO — RLHF without tears?"）的概括：PPO 太复杂；DPO 去掉奖励模型和所有 on-policy 的部分（rollout、外层循环），改成对好回答沿降低 log-loss 的方向走（推高概率），对坏回答反方向走（压低概率），并适当加权。

---

## 1. 符号与预备知识

### 1.1 符号

| 符号 | 含义 |
|---|---|
| $x$ | prompt（问题或指令） |
| $y$ | 一条完整的回答 |
| $y_w,\ y_l$ | 同一个 $x$ 下，人更喜欢的回答（winner）和不喜欢的回答（loser） |
| $\mathcal{D}$ | 数据集。偏好数据是三元组 $(x, y_w, y_l)$；RL 阶段只需要 prompt $x$ |
| $\pi_\theta(y \mid x)$ | 正在训练的语言模型生成整条回答 $y$ 的概率，$\theta$ 是参数 |
| $\pi_\theta(\cdot \mid x)$ | 固定 $x$ 时，模型在所有回答上的概率分布（见下方"记号 $\cdot$"） |
| $\pi_{\text{ref}}(y \mid x)$ | 参考模型（冻结的 SFT 模型）生成 $y$ 的概率 |
| $\pi_r(y \mid x)$ | 奖励 $r$ 对应的最优策略，式（15） |
| $r(x, y)$ | 奖励：衡量回答 $y$ 有多好的一个实数 |
| $r_\phi(x, y)$ | 奖励模型（参数为 $\phi$）给回答的打分，见 2.3 |
| $\hat{r}_\theta(x, y)$ | $\pi_\theta$ 的隐式奖励，式（22） |
| $\tilde{r}_\theta(x, y)$ | 不带 $\beta$ 的对数概率比，$\hat{r}_\theta = \beta\, \tilde{r}_\theta$，式（26） |
| $\beta$ | KL 惩罚系数，$\beta > 0$ |
| $\sigma(z)$ | sigmoid 函数 |
| $Z(x)$ | 归一化常数（配分函数），式（14） |

- **策略（policy）**：RL 把"看到输入、决定输出"的东西叫策略。语言模型给定 $x$ 后输出回答的概率分布，所以语言模型就是策略，记号 $\pi$ 取自 policy。
- **记号 $\cdot$**：占位符，表示"这个位置空着"。$\pi_\theta(y_1 \mid x)$ 是一个数，即回答 $y_1$ 的概率；$\pi_\theta(\cdot \mid x)$ 是一整个分布，比如 4.2 例子里的 $\pi_{\text{ref}}(\cdot \mid x) = [0.5, 0.3, 0.2]$。这类似于用 $f(\cdot)$ 指整个函数，而 $f(3)$ 只是一个函数值。$y \sim \pi_\theta(\cdot \mid x)$ 表示"$y$ 从这个分布中采样"。
- $\pi_\theta(y \mid x)$ 怎么算，见 1.3 的式（2）、（3）。

### 1.2 数学基础

1. **期望**：按概率加权平均，$\mathbb{E}_{y \sim \pi}[f(y)] = \sum_y \pi(y)\, f(y)$。也可以理解为无限多次采样的平均。$\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}[\cdot]$ 就是对数据集中的样本取平均。
2. **对数**：$\log(ab) = \log a + \log b$，$\log \frac{a}{b} = \log a - \log b$，$\log e^{z} = z$。
3. **sigmoid**：$\sigma(z) = \frac{1}{1 + e^{-z}}$，把任意实数压到 $(0, 1)$，可以当作概率。
   - $\sigma(0) = 0.5$，$\sigma(2) \approx 0.881$，$\sigma(-2) \approx 0.119$；
   - $\sigma(-z) = 1 - \sigma(z)$；
   - 导数：$\frac{d}{dz} \log \sigma(z) = \sigma(-z)$。因为 $\log \sigma(z) = -\log(1 + e^{-z})$，求导得 $\frac{e^{-z}}{1 + e^{-z}} = \frac{1}{e^{z} + 1} = \sigma(-z)$。
4. **KL 散度**：衡量分布 $p$ 和 $q$ 差多少：

   $$\mathrm{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{p(y)}{q(y)} \qquad (1)$$

   - 推导要用的两条性质：$\mathrm{KL}(p \,\|\, q) \ge 0$；当且仅当 $p = q$ 时等于 0。
   - 第一条的证明（可跳过）：$\log$ 是凹函数，由 Jensen 不等式，$-\mathrm{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{q(y)}{p(y)} \le \log \sum_y p(y) \frac{q(y)}{p(y)} = \log \sum_y q(y) = 0$。

### 1.3 整条回答的概率怎么算

- $\pi_\theta(y \mid x)$ 是模型恰好生成整条序列 $y$ 的概率，是一个数。计算它不需要遍历所有回答，按 token 链式相乘即可（$\prod$ 表示连乘，$y_{<t}$ 表示 $y_t$ 之前的所有 token）：

  $$\pi_\theta(y \mid x) = \prod_{t=1}^{\lvert y \rvert} \pi_\theta(y_t \mid x, y_{<t}) = \pi_\theta(y_1 \mid x) \times \pi_\theta(y_2 \mid x, y_1) \times \cdots \qquad (2)$$

  - 语言模型每一步输出的是**词表上的一个概率分布**（softmax 的结果，约 $10^5$ 个数，和为 1）。每个因子就是第 $t$ 步的分布里，实际 token $y_t$ 对应的那个概率；
  - 例：$y$ = "今天 天气 好"，三步取出的概率分别是 0.5、0.4、0.9，则 $\pi_\theta(y \mid x) = 0.5 \times 0.4 \times 0.9 = 0.18$；
  - 所有因子一次前向就能拿到：把 $x$ 和 $y$ 拼起来输入模型，每个位置的输出就是下一个 token 的分布，和 SFT 的 teacher forcing 一样。$\pi_{\text{ref}}$ 对同一条 $y$ 做同样的计算。
- **取对数**：很多个小于 1 的数连乘会小到下溢（100 个 token、每个概率 0.5，乘积约 $8 \times 10^{-31}$）。取对数后乘积变成求和（和 SFT 里算的是同一个量）：

  $$\log \pi_\theta(y \mid x) = \sum_{t=1}^{\lvert y \rvert} \log \pi_\theta(y_t \mid x, y_{<t}) \qquad (3)$$

  上例：$\log 0.5 + \log 0.4 + \log 0.9 \approx -0.693 - 0.916 - 0.105 = -1.715$。后文的 $\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 就是两个式（3）相减；DPO 公式里的 $\pi_\theta(y_w \mid x)$、$\pi_\theta(y_l \mid x)$ 也是这样算的整条回答概率。
- **整个分布从来不用显式算出来**：词表约 $10^5$ 个 token，长度为 100 的回答就有约 $(10^5)^{100} = 10^{500}$ 种，不可能枚举。只需要算用到的那几条 $y$ 的概率，每条一次前向。
- **可导性**：$y$ 一旦确定（比如已经采样出来），$\pi_\theta(y \mid x)$ 对 $\theta$ 可导，因为每个因子都来自 softmax；不可导的只是"采样"这一步本身（见 2.4）。

---

## 2. RLHF：是什么、在优化什么

### 2.1 RLHF 是什么

- **全称**：Reinforcement Learning from Human Feedback，基于人类反馈的强化学习。用人对回答的偏好判断作为训练信号，让模型的输出更符合人的期望（有用、无害、诚实）。"HF"指人给出的偏好数据，"RL"指用强化学习按这些偏好去优化模型。
- **为什么需要**：
  - SFT 只能模仿示范答案。高质量示范写起来很贵，而且"有用""无害""语气得体"这类标准，很难写成标准答案或判分规则；
  - 让人比较两个回答哪个更好，比让人自己写一个好回答容易得多；
  - 在模型自己生成的回答上训练，不会逼模型模仿它够不着的回答，还能压低坏回答的概率。
- **经典三步**（InstructGPT）：
  1. **SFT**：用人写的示范回答微调 base model，得到 SFT 模型。它是后面两步的起点，也是参考模型 $\pi_{\text{ref}}$；
  2. **训练奖励模型**：用 SFT 模型对同一个 prompt 生成多个回答，由人比较好坏；用这些偏好数据训练奖励模型 $r_\phi$，让它学会预测人更喜欢哪个回答（2.2、2.3）；
  3. **RL 优化**：策略从 SFT 模型初始化，用 PPO 最大化奖励模型的打分，同时用 KL 惩罚防止离 $\pi_{\text{ref}}$ 太远（2.4、2.5）。
- **发展脉络**：Christiano et al.（2017）是奠基性工作，用人类偏好比较训练游戏和机器人控制的 RL 智能体；Stiennon et al.（2020）把它用在文本摘要上；InstructGPT（2022）用于指令遵循，ChatGPT 沿用了这套方法。
- **相关叫法**：
  - 把人类反馈换成 AI 模型的反馈，叫 RLAIF（如 Constitutional AI）；
  - 奖励来自判分程序（比对答案、运行测试）而不是偏好的，叫 RLVR，作业 5 的主体就是 RLVR；
  - DPO 把第 2、3 步合并成一步（第 3、4 节）。

### 2.2 偏好数据与 Bradley-Terry 模型

- **数据**：对同一个 prompt $x$ 的几个回答，由人比较好坏或排序，再拆成两两比较，得到三元组 $(x, y_w, y_l)$。例如 InstructGPT 让标注者给 4-9 个回答排序。
- **建模假设**：每个回答有一个看不见的"真实得分" $r(x, y)$。人的选择有随机性：得分高的回答更可能被选中，但不是一定。
- **Bradley-Terry（BT）模型**把这个假设写成公式（$y_w \succ y_l$ 意思是"$y_w$ 比 $y_l$ 好"）：

  $$P(y_w \succ y_l \mid x) = \frac{e^{r(x, y_w)}}{e^{r(x, y_w)} + e^{r(x, y_l)}} \qquad (4)$$

  分子分母同除以 $e^{r(x, y_w)}$：

  $$P(y_w \succ y_l \mid x) = \frac{1}{1 + e^{-(r(x, y_w) - r(x, y_l))}} = \sigma\big(r(x, y_w) - r(x, y_l)\big) \qquad (5)$$

- **类比**：国际象棋的 Elo 等级分。分差越大，高分者赢的概率越大；分差为 0 时各 50%。例如分差为 2 时，$y_w$ 被选中的概率是 $\sigma(2) \approx 0.88$。
- **关键性质：概率只取决于分差。** 把同一个 $x$ 下所有回答的得分都加上同一个数 $f(x)$（这个数可以随 $x$ 变），分差不变，所有偏好概率都不变。所以奖励只能确定到"差一个只依赖 $x$ 的项"。DPO 推导就是靠这一点消掉一个算不出来的量（4.5 的式（20））。

### 2.3 训练奖励模型：最大似然

- 用一个网络 $r_\phi(x, y)$ 拟合未知的 $r$。
- **最大似然**：选参数 $\phi$，让数据集里"实际已发生的人类选择"在模型下的概率尽量大。取 $\log$、加负号、对数据求平均，就得到要最小化的 loss：

  $$\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big] \qquad (6)$$

- 本质是二分类（"这一对里哪个更好"），形式和逻辑回归的 loss 一样。

数值感受：

| 分差 $r_\phi(x, y_w) - r_\phi(x, y_l)$ | $-\log \sigma(\cdot)$ | 含义 |
|---|---|---|
| $2$ | $0.127$ | 排对了，而且有把握 |
| $0$ | $0.693$ | 分不出好坏 |
| $-2$ | $2.127$ | 排反了 |

记住这个形状：$-\log \sigma$（好回答的分 - 坏回答的分）。DPO 的 loss（式（23））和它一模一样。

### 2.4 带 KL 约束的奖励最大化

有了奖励模型，让策略 $\pi_\theta$ 在它下面拿高分：

$$\max_{\pi_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta\, \mathrm{KL}\big[\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big] \qquad (7)$$

**各项含义**
- $\max_{\pi_\theta}$：在所有可选的策略里找使整个式子最大的那一个。策略由参数 $\theta$ 决定，所以就是找最优的 $\theta$。式子里只有 $\theta$ 在变：$r_\phi$ 和 $\pi_{\text{ref}}$ 都冻结，数据集固定。
- $x \sim \mathcal{D}$：从数据集中抽 prompt。式子要对所有 prompt 取平均，$x$ 只在算单个 prompt 的那一项时固定。
- $y \sim \pi_\theta(\cdot \mid x)$：回答由当前模型采样得到，是**随机**的，不是由 $\theta$ 确定地"算出来"的。期望并不是只取一条 $y$，而是对所有可能的 $y$ 按生成概率加权平均（1.2）；实际训练时每个 prompt 采几条，见下面的"实际怎么算"。
- **第一项**：策略自己生成的回答平均能拿多少分；$r_\phi(x, y)$ 是冻结的奖励模型给回答打的分。
- **第二项**：在同一个 $x$ 上，当前策略和参考模型 $\pi_{\text{ref}}$ 的输出分布差多少，乘以 $\beta$ 作为惩罚。KL 比较的是两个分布，所以括号里放的是整个分布；对所有 $y$ 的求和来自 KL 的定义（式（1）），不是 $\cdot$ 的含义。
- **$\beta$ 像一根绳子**：$\beta$ 越大绳子越短，策略越不敢离开 $\pi_{\text{ref}}$；$\beta$ 越小越只顾奖励。拴绳子的原因：
  - 奖励模型只在它见过的那类回答上可靠。策略跑远了，奖励模型就会乱打分，策略会钻它的空子（reward hacking）；
  - 保留 SFT 模型的语言能力和多样性。

**完整写法**

KL 项依赖 $x$，严格来说要放进对 $x$ 的平均里（式（7）省略了这层括号）：

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\Big[\, \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta\, \mathrm{KL}\big[\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big] \Big] \qquad (8)$$

方括号里是单个 prompt 的目标，即 4.1 的 $J_x$（式（11））。把它按定义写成对 $y$ 的求和；两个求和的权重都是 $\pi_\theta(y \mid x)$，可以合并成一个期望：

$$
\begin{aligned}
J_x(\pi_\theta) &= \sum_y \pi_\theta(y \mid x)\, r_\phi(x, y) - \beta \sum_y \pi_\theta(y \mid x) \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \\
&= \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\Big[\, r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \Big]
\end{aligned}
\qquad (9)
$$

所以整个目标可以写成

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\Big[\, r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \Big] \qquad (10)$$

- 方括号里是每条回答的**有效奖励**：奖励模型的分数，减去 $\beta \times$"当前策略比参考模型更偏爱这条回答多少"，即 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.8 里的 $R(x, y)$。单条回答的对数概率比可以是负数，但它在 $\pi_\theta$ 下的平均（也就是 KL）总是 $\ge 0$。
- $\theta$ 给定后，$J(\theta)$ 是一个确定的数。$\theta$ 不直接决定 $y$ 是什么，而是决定每个 $y$ 的生成概率：调高高奖励回答的概率，第一项变大；但分布离 $\pi_{\text{ref}}$ 越远，KL 惩罚越大。最优解在两者之间折中。
- 4.2 的表格就是它的缩小版：$x$ 固定、只有 3 个回答，每个候选策略对应一个目标值。换成神经网络后，每个 $\theta$ 对应一个策略，相当于表里的一行。

**实际怎么算**
- $J(\theta)$ 没法精确计算：$\sum_y$ 要遍历约 $10^{500}$ 种回答（1.3）。所以用采样估计式（10）：
  1. 从 $\mathcal{D}$ 抽一批 prompt $x$；
  2. 用当前模型为每个 $x$ 生成一条或多条回答 $y$；
  3. 对每条回答算有效奖励 $r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，对数概率按式（3）计算；
  4. 对这一批所有 $(x, y)$ 取平均。样本越多，估计越准。
- **每个 prompt 采几条**取决于算法：
  - 只采 1 条也可以。单条样本的估计是无偏的（平均来看等于真值），只是噪声大；一批里有很多 prompt，平均下来噪声会小很多。经典的 PPO 版 RLHF 通常每个 prompt 生成 1 条回答，再用价值模型（critic，估计"这个回答预期能拿多少分"的辅助网络）提供 baseline 来压低噪声。
  - 采多条，估计更准。GRPO 每道题采 $G$ 条（作业 5 默认 $G = 8$，一批 32 道题 × 8 = 256 条回答），同一道题这 $G$ 条回答的平均奖励直接当 baseline，所以不需要 critic（见 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.3、4.6）。作业 5 的 GRPO 没有 KL 项，但"每题采多条"的做法相同。
- **必须用 RL 优化**：优化需要 $J(\theta)$ 对 $\theta$ 的梯度，但采样的分布 $\pi_\theta(\cdot \mid x)$ 本身随 $\theta$ 变化，"采样"这一步又不能反向传播（1.3）。所以只能用策略梯度类方法（PPO）：用当前策略生成回答 → 打分 → 按分数调整这些回答的概率 → 重复（原理见 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.4–4.7）。

### 2.5 PPO 版 RLHF 为什么麻烦

- **模型多**：策略、参考、奖励、价值四个大模型同时在显存里；
- **必须在线采样（on-policy）**：每轮更新前都要用当前策略现场生成一批回答，而生成很慢；
- **流程长、超参多**：先训练奖励模型，再跑 PPO 的外层循环；裁剪范围、KL 系数、advantage（回答比预期好多少）的估计都要调，训练容易不稳定。

---

## 3. DPO 的思路

- 问题：2.5 的麻烦都来自奖励模型和 RL 这两部分。能不能跳过它们，只用偏好数据直接训练策略？
- 关键观察：如果策略可以是任意分布，式（7）的优化问题有**闭式解**，最优策略可以直接写出来；反过来，知道了最优策略也能算出奖励。
- 于是：
  1. 每个策略 $\pi_\theta$ 都对应一个**隐式奖励**：使 $\pi_\theta$ 恰好成为最优策略的那个奖励；
  2. 用训练奖励模型的同一个 loss（式（6））去训练这个隐式奖励；
  3. 隐式奖励拟合好了，它对应的最优策略就是 RLHF 想要的策略，也就是我们训练的模型本身。
- **类比**：RLHF 先训练一个"评委"（奖励模型），再让"选手"（策略）去讨好评委。DPO 发现最优选手和评委可以互相换算，于是直接训练选手，让选手"心里的评分"符合人类偏好。
- DPO 论文的标题说的就是这件事：*Your Language Model is Secretly a Reward Model*（你的语言模型其实是一个奖励模型）。

---

## 4. DPO 推导

推导分四步（4.1、4.4、4.5、4.6），结果汇总在 4.7。下面把 $r_\phi$ 简写成 $r$：推导对任何固定的奖励函数都成立。

### 4.1 第 1 步：带 KL 约束的最优策略

**① 非参数假设。** 神经网络能表示的分布，是由有限个参数决定的一族（参数化）。这里先假设策略可以是**任意**概率分布，记作 $\pi$（不带参数 $\theta$；每个 $\pi(y \mid x) \ge 0$，总和为 1），不受网络表达能力的限制。这样问题变成纯数学问题，可以直接求出最优解。

**② 每个 prompt 单独优化。** 目标是对 $x$ 取平均，而在非参数假设下，策略在不同 $x$ 上的分布可以分别选择、互不影响。所以只要对每个 $x$ 分别最大化式（8）方括号里的部分：

$$J_x(\pi) = \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big[\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big] \qquad (11)$$

**③ 按定义展开。** 期望和 KL（式（1））都写成对 $y$ 的求和，再提出公因子 $-\beta$：

$$
\begin{aligned}
J_x(\pi) &= \sum_y \pi(y \mid x)\, r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \\
&= -\beta \sum_y \pi(y \mid x) \Big[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta}\, r(x, y) \Big]
\end{aligned}
\qquad (12)
$$

**④ 把奖励也放进对数。** $\frac{1}{\beta} r(x, y) = \log \exp\big(\frac{1}{\beta} r(x, y)\big)$，两个对数相减等于相除：

$$\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{1}{\beta}\, r(x, y) = \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\big(\frac{1}{\beta} r(x, y)\big)} \qquad (13)$$

**⑤ 把分母归一化成一个分布。** 式（13）的分母 $\pi_{\text{ref}}(y \mid x) \exp\big(\frac{1}{\beta} r(x, y)\big)$ 是"参考模型的概率 × 一个随奖励增大的放大系数"，但它对 $y$ 求和一般不等于 1，还不是概率分布。把总和记作

$$Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\Big(\frac{1}{\beta}\, r(x, y)\Big) \qquad (14)$$

再除以它，就得到一个合法的概率分布：

$$\pi_r(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x) \exp\Big(\frac{1}{\beta}\, r(x, y)\Big) \qquad (15)$$

- 每一项非负，并且 $\sum_y \pi_r(y \mid x) = \frac{1}{Z(x)} \sum_y \pi_{\text{ref}}(y \mid x) \exp\big(\frac{1}{\beta} r(x, y)\big) = \frac{Z(x)}{Z(x)} = 1$；
- $Z(x)$ 只依赖 $x$，不依赖 $y$，对 $y$ 求和时是常数。这种归一化常数也叫**配分函数**（partition function）；
- 下标 $r$ 表示"由奖励 $r$ 决定的分布"。

**⑥ 代回去。** 由式（15），式（13）的分母 $= Z(x)\, \pi_r(y \mid x)$，所以

$$\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp\big(\frac{1}{\beta} r(x, y)\big)} = \log \frac{\pi(y \mid x)}{Z(x)\, \pi_r(y \mid x)} = \log \frac{\pi(y \mid x)}{\pi_r(y \mid x)} - \log Z(x) \qquad (16)$$

把式（16）代入式（12）：

$$
\begin{aligned}
J_x(\pi) &= -\beta \sum_y \pi(y \mid x) \Big[ \log \frac{\pi(y \mid x)}{\pi_r(y \mid x)} - \log Z(x) \Big] \\
&= -\beta \underbrace{\sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_r(y \mid x)}}_{\mathrm{KL}(\pi \,\|\, \pi_r)} + \beta \log Z(x) \underbrace{\sum_y \pi(y \mid x)}_{=\,1} \\
&= -\beta\, \mathrm{KL}\big[\pi(\cdot \mid x) \,\|\, \pi_r(\cdot \mid x)\big] + \beta \log Z(x)
\end{aligned}
\qquad (17)
$$

**⑦ 读出最优解。**
- $\beta \log Z(x)$ 和 $\pi$ 无关，怎么选 $\pi$ 都改变不了它；
- $\mathrm{KL} \ge 0$，所以第一项 $\le 0$，当且仅当 $\pi = \pi_r$ 时取到最大值 0。

所以带 KL 约束的奖励最大化（式（7）），最优策略就是式（15）的 $\pi_r$，目标的最大值是 $\beta \log Z(x)$。"在所有策略里找最好的"被改写成"离 $\pi_r$ 越近越好"，答案直接读出来，不需要迭代优化，这就是**闭式解**。

**⑧ 理解这个最优策略。**
- $\pi_r(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta}$：以参考模型为底，按奖励给每个回答加权。两个回答的奖励每相差 $\beta$，它们的概率之比就在参考模型的基础上多乘一个 $e \approx 2.718$；
- $\beta \to 0$：奖励的微小差距被无限放大，概率全部集中到奖励最高的回答上，等于只管奖励；
- $\beta \to \infty$：$e^{r/\beta} \to 1$，$\pi_r \to \pi_{\text{ref}}$，完全不动；
- 参考模型给概率 0 的回答，最优策略也给 0。最优策略只在参考模型已有的回答之间重新分配概率，这就是"绳子"的效果。

### 4.2 玩具例子

假设某个 $x$ 只有 3 个可能的回答：

| | $y_1$ | $y_2$ | $y_3$ |
|---|---|---|---|
| $\pi_{\text{ref}}(y \mid x)$ | 0.5 | 0.3 | 0.2 |
| $r(x, y)$ | 0 | 1 | 2 |

取 $\beta = 1$，按式（14）、（15）计算：
- 加权：$\pi_{\text{ref}} \cdot e^{r} = [0.5 \times 1,\ 0.3 \times e,\ 0.2 \times e^2] \approx [0.500,\ 0.815,\ 1.478]$；
- 求和：$Z(x) \approx 2.793$；
- 归一化：$\pi_r \approx [0.179,\ 0.292,\ 0.529]$。

和其他策略比较目标值（平均奖励 $- \beta \times$ KL，$\beta = 1$）：

| 策略 | 平均奖励 | KL（相对 $\pi_{\text{ref}}$） | 目标值 |
|---|---|---|---|
| 最优策略 $\pi_r = [0.179, 0.292, 0.529]$ | 1.350 | 0.323 | **1.027** |
| 不动，$\pi_{\text{ref}} = [0.5, 0.3, 0.2]$ | 0.700 | 0 | 0.700 |
| 全押 $y_3$：$[0, 0, 1]$ | 2.000 | $\log 5 \approx 1.609$ | 0.391 |

- 最优策略的目标值正好是 $\beta \log Z(x) = \log 2.793 \approx 1.027$，与 4.1 ⑦ 一致；
- "全押奖励最高的回答"奖励最高，但 KL 代价太大；"不动"没有 KL 代价，但奖励太低。最优策略在两者之间折中。

$\beta$ 的影响（两端就是 4.1 ⑧ 的两个极限）：

| $\beta$ | $\pi_r(y_1 \mid x)$ | $\pi_r(y_2 \mid x)$ | $\pi_r(y_3 \mid x)$ |
|---|---|---|---|
| $\to 0$ | 0 | 0 | 1 |
| 0.5 | 0.04 | 0.16 | 0.80 |
| 1 | 0.18 | 0.29 | 0.53 |
| 2 | 0.33 | 0.32 | 0.35 |
| $\to \infty$ | 0.5 | 0.3 | 0.2 |

### 4.3 为什么不能直接用这个解：$Z(x)$ 算不出来

- 算 $Z(x)$（式（14））要对所有可能的回答求和，约 $10^{500}$ 种（1.3），不可能枚举，玩具例子能算，只是因为只有 3 个回答。
- 所以第 1 步只告诉我们最优策略"长什么样"，没法直接算出来。RLHF 的做法是用神经网络边采样边逼近它（2.4）；DPO 则用接下来两步绕开 $Z(x)$。

### 4.4 第 2 步：用策略表示奖励

对式（15）两边取对数：

$$\log \pi_r(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{1}{\beta}\, r(x, y) - \log Z(x) \qquad (18)$$

移项、两边乘以 $\beta$，解出奖励：

$$r(x, y) = \beta \log \frac{\pi_r(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) \qquad (19)$$

- 读法：回答的奖励 = $\beta$ ×（最优策略比参考模型更偏爱它多少，用对数概率比衡量）+ 一个只和 $x$ 有关的项；
- 给定 $\pi_{\text{ref}}$ 和 $\beta$，奖励和最优策略可以互相换算：知道奖励，用式（15）算出最优策略；知道最优策略，用式（19）算回奖励。多出来的只依赖 $x$ 的项无关紧要，2.2 说过它不影响任何偏好概率；
- 用 4.2 的例子验证（$\beta = 1$）：$y_3$ 的奖励 $= \log \frac{0.529}{0.2} + \log 2.793 \approx 0.973 + 1.027 = 2$；$y_1$ 的奖励 $= \log \frac{0.179}{0.5} + 1.027 \approx -1.027 + 1.027 = 0$。都和设定一致；
- 但右边还有算不出来的 $\beta \log Z(x)$，下一步消掉它。

### 4.5 第 3 步：代入 Bradley–Terry，$Z(x)$ 抵消

BT 模型（式（5））只看奖励差，而 $y_w$ 和 $y_l$ 回答的是**同一个** $x$。把式（19）分别代入：

$$
\begin{aligned}
r(x, y_w) - r(x, y_l) &= \Big[\beta \log \frac{\pi_r(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x)\Big] - \Big[\beta \log \frac{\pi_r(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x)\Big] \\
&= \beta \log \frac{\pi_r(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_r(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
\end{aligned}
\qquad (20)
$$

两个 $\beta \log Z(x)$ 完全相同，相减抵消。代入式（5）：

$$P(y_w \succ y_l \mid x) = \sigma\Big(\beta \log \frac{\pi_r(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_r(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big) \qquad (21)$$

- 人类偏好的概率现在只用最优策略和参考模型表示，既不需要 $Z(x)$，也不需要显式的奖励函数；
- 直觉：由 4.1 ⑦，$\beta \log Z(x)$ 是这道题在最优策略下的目标值，可以理解为这道题整体的“分数水平”。它是两个回答共有的，比较时抵消。这也是偏好数据必须是“同一问题下两两比较”的原因。

### 4.6 第 4 步：用 $\pi_\theta$ 代替最优策略，做最大似然

- 用正在训练的模型 $\pi_\theta$ 代替 $\pi_r$，由式（19）（省略只依赖 $x$ 的 $\beta \log Z(x)$）得到 $\pi_\theta$ 的**隐式奖励**（implicit reward）：

  $$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \qquad (22)$$

- 和训练奖励模型的式（6）一样，用最大似然拟合人类偏好，只是把 $r_\phi$ 换成 $\hat{r}_\theta$：

  $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big)\Big] \qquad (23)$$

  也就是 $\mathcal{L}_{\text{DPO}} = -\mathbb{E}\big[\log \sigma\big(\hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)\big)\big]$，和式（6）形状完全相同。奖励不再是另一个网络的输出，而是由策略自己的概率算出来的，所以训练这个“奖励模型”就是在训练策略。
- **为什么得到的就是 RLHF 想要的策略**：假设 $\hat{r}_\theta$ 完美拟合了真实奖励，即 $\hat{r}_\theta(x, y) = r(x, y) + f(x)$。由式（22），$\pi_\theta(y \mid x) = \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta} \cdot e^{f(x)/\beta}$。$\pi_\theta$ 对 $y$ 求和必须为 1，这迫使 $e^{f(x)/\beta} = 1/Z(x)$，于是 $\pi_\theta = \pi_r$，正是式（15）的最优策略。在非参数假设下，“先拟合奖励、再求最优策略”（RLHF）和“直接拟合策略”（DPO）得到同一个结果。

### 4.7 推导回顾

| 步骤 | 做法 | 结果 |
|---|---|---|
| 1 | 非参数假设下，求带 KL 约束的奖励最大化 | 式（15）：$\pi_r = \frac{1}{Z(x)}\, \pi_{\text{ref}}\, e^{r/\beta}$ |
| 2 | 两边取对数，反解奖励 | 式（19）：$r = \beta \log \frac{\pi_r}{\pi_{\text{ref}}} + \beta \log Z(x)$ |
| 3 | 代入 BT 模型，同一 prompt 下 $Z(x)$ 抵消 | 式（21）：偏好概率只依赖 $\pi_r$ 和 $\pi_{\text{ref}}$ |
| 4 | 用 $\pi_\theta$ 代替 $\pi_r$，做最大似然 | 式（23）：$\mathcal{L}_{\text{DPO}}$ |

---

## 5. DPO 的梯度：模型实际被怎样更新

记一条样本的隐式奖励差为 $u = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$（$\hat{r}_\theta$ 见式（22）），这条样本在式（23）里的 loss 是 $-\log \sigma(u)$。

- 链式法则，加上 1.2 的 $\frac{d}{du} \log \sigma(u) = \sigma(-u)$：

  $$\nabla_\theta \big[-\log \sigma(u)\big] = -\sigma(-u)\, \nabla_\theta u \qquad (24)$$

- $\pi_{\text{ref}}$ 不依赖 $\theta$，所以 $\nabla_\theta u = \beta\big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\big)$；
- $\sigma(-u) = \sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)$。

把这两项代入式（24），再对数据求平均：

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\, \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big) \big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\big)\Big] \qquad (25)$$

有的资料把 $\beta$ 放在隐式奖励外面，见本节末尾的式（26）–（28）。

梯度下降沿 $-\nabla_\theta \mathcal{L}_{\text{DPO}}$ 更新参数，所以对每条样本：
- **推高好回答**：$+\nabla_\theta \log \pi_\theta(y_w \mid x)$，和在 $y_w$ 上做 SFT 的方向相同（SFT 只有这一项，且权重恒为 1）；
- **压低坏回答**：$-\nabla_\theta \log \pi_\theta(y_l \mid x)$，方向相反；
- **按“错得多厉害”加权**：权重是 $\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)$。当前隐式奖励把这一对排反了（认为坏回答更好）时，权重接近 1，更新大；已经排对且差距明显时，权重接近 0，几乎不再更新。

| 隐式奖励差 $\hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)$ | 权重 | 状态 |
|---|---|---|
| $2$ | $\sigma(-2) \approx 0.12$ | 已排对，更新小 |
| $0$ | $\sigma(0) = 0.5$ | 分不出，正常更新 |
| $-2$ | $\sigma(2) \approx 0.88$ | 排反了，更新大 |

- 这就是讲座说的“适当加权”（第 0 节）。DPO 论文报告，去掉这个权重、对所有样本一视同仁，模型会退化；权重让更新集中在还没学好的样本上。
- **对比策略梯度**（见 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.4）：策略梯度是 $\mathbb{E}_{y \sim \pi_\theta}\big[A\, \nabla_\theta \log \pi_\theta(y \mid x)\big]$，回答由模型自己现场采样；DPO 的回答来自固定数据集，权重由隐式奖励决定。形式上都是“加权的 $\nabla \log \pi$”，区别在于**数据从哪来**和**权重是什么**。

**另一种常见写法：$\beta$ 放在隐式奖励外面**

有的资料把隐式奖励定义成不带 $\beta$ 的对数概率比。这里记作 $\tilde{r}_\theta$，以和式（22）的 $\hat{r}_\theta$ 区分：

$$\tilde{r}_\theta(x, y) = \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \frac{1}{\beta}\, \hat{r}_\theta(x, y) \qquad (26)$$

把 $\hat{r}_\theta = \beta\, \tilde{r}_\theta$ 代入式（23）和式（25），$\beta$ 就要显式写出来：

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\log \sigma\big(\beta\,(\tilde{r}_\theta(x, y_w) - \tilde{r}_\theta(x, y_l))\big)\Big] \qquad (27)$$

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\, \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\Big[\sigma\big(\beta\,(\tilde{r}_\theta(x, y_l) - \tilde{r}_\theta(x, y_w))\big) \big(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\big)\Big] \qquad (28)$$

- 式（27）、（28）和式（23）、（25）只是记号不同，loss 和梯度完全一样；
- 这种写法下 $\beta$ 出现在两个地方：sigmoid 里面（把对数概率比的差放大 $\beta$ 倍），以及梯度最前面的系数；
- 读资料时，先看隐式奖励的定义里有没有 $\beta$，再对照式（25）或式（28）。

---

## 6. RLHF vs DPO：简化了什么

| | RLHF（PPO） | DPO |
|---|---|---|
| 流程 | SFT → 训练奖励模型 → PPO | SFT → DPO |
| 训练时的模型 | 策略、参考、奖励、价值（4 个） | 策略、参考（2 个） |
| 训练中是否生成回答 | 是，每轮都要在线采样（on-policy） | 否，只用固定的偏好数据（offline） |
| 奖励 | 显式奖励模型 $r_\phi$ | 隐式奖励 $\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$（式（22）） |
| KL 约束 | 显式惩罚项（式（7）） | 通过 $\beta$ 和 $\pi_{\text{ref}}$ 隐含在 loss 中 |
| loss | RL 替代 loss，数值没有“越小越好”的含义 | 偏好对上的二分类负对数似然（式（23）） |
| 调参与稳定性 | 超参多，容易不稳定 | 主要是 $\beta$ 和学习率，较稳定 |

- 两者都从 SFT 模型出发：$\pi_\theta$ 用它初始化，$\pi_{\text{ref}}$ 是它的冻结副本。
- 计算上 DPO 和 SFT 很像：都是对给定的回答算对数概率、反向传播。区别是每条样本有一对回答、要用到参考模型，以及 loss 的形式。
- DPO 介于 SFT 和 RL 之间：数据像 SFT（固定数据集），目标来自 RLHF（带 KL 约束的奖励最大化），并且能压低坏回答。

---

## 7. 局限

- **离线，不探索**：只在数据集已有的 $y_w, y_l$ 之间比较，学不到数据里没有的更好回答。PPO 每轮用当前策略采样，奖励模型可以评价新回答。
- **数据和参考模型的匹配**：DPO 论文中，偏好数据由 SFT 模型采样，$\pi_{\text{ref}}$ 也取同一个 SFT 模型。没有这样的 SFT 模型时，先在 $y_w$ 上做最大似然训练得到 $\pi_{\text{ref}}$，以减小数据和参考模型之间的分布差异。
- **等价性依赖非参数假设**：推导假设策略能表示任意分布、数据无限多。实际的模型容量和数据都有限，DPO 和 PPO 得到的策略不一定相同；文献中两者孰优孰劣的结论也不一致。
- **只约束差值**：loss 只依赖隐式奖励的差，不直接要求 $\pi_\theta(y_w \mid x)$ 变大。$y_w$ 和 $y_l$ 的对数概率可以同时下降，只要 $y_l$ 降得更多，loss 照样下降。这是 loss 形式本身的性质。

---

## 8. 与作业补充材料的对应

- `cs336_spring2026_assignment5_supplement_safety_rlhf.pdf` 第 6 节的公式（1）、（2）、（3）分别对应本文：奖励模型的 loss → 式（6）；用策略表示的奖励 → 式（19）、（22）；DPO loss → 式（23）。
- 设置：$\pi_\theta$ 的初始化和 $\pi_{\text{ref}}$ 都是 Llama 3.1 8B 的 SFT 模型，偏好数据是 Anthropic HH，$\beta = 0.1$。
- 相关题目：`dpo_loss`（测试接口 `run_compute_per_instance_dpo_loss`）、`look_at_hh`、`dpo_training`。本文不写这些题的答案，也不预测实验结果。

---

## 9. 自测问题

- 训练刚开始时 $\pi_\theta = \pi_{\text{ref}}$，隐式奖励（式 (22)）、DPO loss（式 (23)）和梯度权重各是多少？
- 对某个 $x$，把所有回答的奖励都加上 5，$\pi_r$（式 (15)）、$Z(x)$（式 (14)）和最优目标值 $\beta \log Z(x)$ 分别怎么变？
- 4.2 的例子取 $\beta = 0.5$ 时，最优策略的目标值是多少？
- RLHF 的有效奖励（式 (10)）里是 $-\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$，DPO 的隐式奖励（式 (22)）却是 $+\beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$，两者矛盾吗？（提示：把 $\pi_\theta = \pi_r$ 代入有效奖励看看。）

---

## 参考

- Rafailov et al., 2023. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.*
- Bradley & Terry, 1952. *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons.*
- Christiano et al., 2017. *Deep Reinforcement Learning from Human Preferences.*
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback*（InstructGPT）。
- Stiennon et al., 2020. *Learning to summarize from human feedback.*
- Bai et al., 2022. *Constitutional AI: Harmlessness from AI Feedback.*
- Schulman et al., 2017. *Proximal Policy Optimization Algorithms.*
- CS336 Spring 2026, Lecture 15: Mid/post-training（SFT/RLHF），DPO 部分。
- CS336 Spring 2026, Assignment 5 Supplement: Safety and RLHF，第 6 节。
