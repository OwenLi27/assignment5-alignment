# RLVR - 从策略梯度到GRPO - 原理与推导

## 0. 核心观点

- **RLVR**（Reinforcement Learning with Verifiable Rewards，可验证奖励的强化学习）：奖励由程序自动判定（比对最终答案、运行单元测试、检查格式），而不是由学出来的奖励模型打分。目标和 RLHF 一样是最大化期望奖励；区别在于判分程序很难被"钻空子"，所以可以放心地做大量 RL 优化。DeepSeek-R1 的长链推理就是这样训练出来的（OpenAI o1 没有公开细节，但一般认为思路类似）。
- **策略梯度**：期望奖励的梯度等于"从模型采样回答，用奖励给它的 $\nabla_\theta \log \pi_\theta$ 加权"的平均（式（7））。只要会算回答的 log-prob 就能训练。减去一个与回答无关的 baseline 不改变梯度的期望，权重随之从奖励变成 advantage，即"这个回答比平均水平好多少"。
- **PPO**：生成很慢，希望一批 rollout 能更新多次。PPO 用重要性比值 $\rho$ 修正新旧策略的差异，再把 $\rho$ 裁剪到 $[1-\varepsilon, 1+\varepsilon]$，限制每批数据能把策略推多远；advantage 由价值模型（critic）加 GAE 估计。代价是多一个和策略差不多大、而且很难训准的价值模型。
- **GRPO**（Group Relative Policy Optimization，组相对策略优化）：每道题采样 $G$ 个回答，用组内奖励的均值当 baseline（再除以组内标准差），直接得到每个回答的 advantage，**省掉价值模型**；其余沿用 PPO 的裁剪目标，并把 KL 惩罚从奖励里挪到 loss 里。奖励只在结尾给一次 0/1 时，价值模型本来就很难提供逐 token 的信息，用组内比较代替它损失不大。
- **一条主线**：REINFORCE → 加 baseline → PPO（重要性采样 + 裁剪 + critic）→ GRPO（组内 baseline 代替 critic）→ 各种变体（改 advantage 的归一化、改 loss 在 token 上的平均方式、改重要性比值的粒度）。每一步回答的都是同一个问题：怎样用尽量少的样本和模型，得到方差小、又不会让策略一步走坏的梯度估计。
- **讲座（Lecture 16, Post-training 2: RLVR）的框架**：
  - 起点：预训练 + RLHF 大约能做到 GPT-3.5，这一讲要走到 o1/R1。RLHF 的奖励模型会被过度优化（overoptimization），没法靠堆算力干净地扩展；于是转向 RL 擅长的领域，在那里"优化的正是我们想要的东西"；
  - 内容分两部分：核心算法（PPO → GRPO → GRPO 的变体，本文第 3-7 节），以及案例 DeepSeek-R1、Kimi K1.5、Qwen 3（第 8 节）；
  - 结尾的三条总结：过度优化是个问题，在窄领域做 RL 是一种解法；GRPO 简单（但有缺陷），使 RLVR 成为可能；现在已经有很多成功的配方（R1、Kimi 1.5、Qwen3）。讲者特别强调两点：RL 归根到底是奖励的问题；GRPO 的函数形式和更新方式要像预训练的 loss 一样熟。

---

## 1. 符号与预备知识

### 1.1 符号

| 符号 | 含义 |
|---|---|
| $x$ | 问题（prompt）。DeepSeekMath 论文记作 $q$ |
| $y$ | 一条完整回答。DeepSeekMath 记作 $o$ |
| $y_t,\ y_{<t}$ | 回答的第 $t$ 个 token；它之前的所有 token |
| $\lvert y \rvert$ | 回答长度（token 数） |
| $s_t = (x, y_{<t})$ | 第 $t$ 步的状态：问题 + 已生成的前缀 |
| $\mathcal{D}$ | 题目集：只有题目和判分依据，没有示范回答 |
| $\pi_\theta(y \mid x)$ | 正在训练的策略（语言模型）生成整条回答 $y$ 的概率，$\theta$ 是参数 |
| $\pi_{\theta_{\text{old}}}$ | 生成当前这批回答时的策略（"旧策略"），在用这批数据更新期间保持不变 |
| $\pi_{\text{ref}}$ | 参考模型（冻结），KL 惩罚以它为基准 |
| $r(x, y)$ | 奖励。RLVR 中通常答对为 1、答错为 0 |
| $J(\theta)$ | 优化目标：期望奖励，式（5） |
| $b$ | baseline：与回答无关的参照值 |
| $A,\ \hat{A}$ | advantage（优势）：奖励减 baseline；$\hat{A}$ 表示它的估计值 |
| $V_\psi(s_t)$ | 价值模型（critic），参数为 $\psi$，估计从状态 $s_t$ 出发最终能拿到的期望奖励 |
| $\rho_t(\theta)$ | token 级重要性比值 $\pi_\theta(y_t \mid s_t) / \pi_{\theta_{\text{old}}}(y_t \mid s_t)$，式（13） |
| $\varepsilon$ | PPO/GRPO 的裁剪范围，常取 0.2 |
| $G$ | GRPO 中每道题采样的回答数（组大小） |
| $y_i,\ r_i,\ \hat{A}_i$ | 同一道题的第 $i$ 个回答、它的奖励、它的 advantage（$i = 1, \dots, G$）；$y_{i,t}$ 是 $y_i$ 的第 $t$ 个 token |
| $\beta$ | KL 惩罚系数 |
| $\gamma,\ \lambda$ | 折扣因子；GAE 的参数，见 4.4 |

- 本文沿用 [rlhf_to_dpo.md](rlhf_to_dpo.md) 的记号：问题 $x$，回答 $y$。读 DeepSeekMath / R1 论文时，把 $q, o$ 换成 $x, y$ 即可。
- 作业 5 handout 的记号：
  - 奖励写作 $r(y \mid x)$，题目分布记作 $\rho$；
  - 每批 $B$ 道题，第 $i$ 道题的第 $j$ 个回答记作 $y^{(i,j)}$；组均值、组标准差记作 $\mu_i$、$\mathrm{std}_i$，advantage 记作 $A^{(i,j)}$；
  - off-policy 部分用 $\pi_0$ 表示采样用的旧策略（本文的 $\pi_{\theta_{\text{old}}}$）；$w_t^{(i,j)}$ 是 token 级比值（本文的 $\rho_{i,t}$），$s^{(i,j)}$ 是 GSPO 的序列级比值（本文的 $s_i$）。
- $\pi_\theta(\cdot \mid x)$ 表示固定 $x$ 时在所有回答上的整个分布，记号 $\cdot$ 的含义见 [rlhf_to_dpo.md](rlhf_to_dpo.md) 1.1。

### 1.2 数学基础

1. **期望与采样估计**：$\mathbb{E}_{y \sim \pi}[f(y)] = \sum_y \pi(y)\, f(y)$。从 $\pi$ 中独立采 $N$ 个样本，平均值 $\frac{1}{N} \sum_{n=1}^{N} f(y^{(n)})$ 是期望的**无偏估计**：平均来看等于真值，方差按 $1/N$ 缩小。回答约有 $10^{500}$ 种（[rlhf_to_dpo.md](rlhf_to_dpo.md) 1.3），不可能精确求和，所以 RL 里所有的期望（包括梯度）都要用样本估计。

2. **log-derivative trick**（对数导数技巧）：$\nabla_\theta \log \pi_\theta(y) = \frac{\nabla_\theta \pi_\theta(y)}{\pi_\theta(y)}$，移项得

   $$\nabla_\theta \pi_\theta(y) = \pi_\theta(y)\, \nabla_\theta \log \pi_\theta(y) \qquad (1)$$

   "对概率求导"变成"概率 × 对数概率的导数"。多出来的因子 $\pi_\theta(y)$ 正好可以当作期望的权重，于是梯度也能写成期望、用采样估计。

3. **score function 的期望为 0**：$\nabla_\theta \log \pi_\theta(y)$ 叫 score function。由式（1）和"概率之和恒为 1"：

   $$\mathbb{E}_{y \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(y)\big] = \sum_y \nabla_\theta \pi_\theta(y) = \nabla_\theta \sum_y \pi_\theta(y) = \nabla_\theta 1 = 0 \qquad (2)$$

   直觉：概率总量固定为 1，调高一些回答的概率，别的回答就必须调低，平均下来"调整方向"为 0。3.3 节证明 baseline 不引入偏差时要用到它。

4. **重要性采样**（importance sampling）：要求分布 $p$ 下的期望，手里却只有分布 $q$ 的样本时，给每个样本乘上比值 $p/q$：

   $$\mathbb{E}_{y \sim p}\big[f(y)\big] = \sum_y q(y)\, \frac{p(y)}{q(y)}\, f(y) = \mathbb{E}_{y \sim q}\Big[\frac{p(y)}{q(y)}\, f(y)\Big] \qquad (3)$$

   - 要求 $p(y) > 0$ 的地方 $q(y) > 0$：$p$ 可能产生的样本，$q$ 也得能产生；
   - 等式精确成立，代价在方差：比值 $p/q$ 偏离 1 越远，少数样本的权重越大，估计越不稳定；
   - 例：$q = [0.5, 0.5]$，$p = [0.9, 0.1]$，$f = [1, 0]$。两个回答的比值分别是 1.8 和 0.2，$\mathbb{E}_q\big[\frac{p}{q} f\big] = 0.5 \times 1.8 \times 1 + 0.5 \times 0.2 \times 0 = 0.9 = \mathbb{E}_p[f]$。

5. **KL 散度**：$\mathrm{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{p(y)}{q(y)} = \mathbb{E}_{y \sim p}\big[\log \frac{p(y)}{q(y)}\big]$。非负，当且仅当 $p = q$ 时为 0（证明见 [rlhf_to_dpo.md](rlhf_to_dpo.md) 1.2）。它不对称：一般 $\mathrm{KL}(p \,\|\, q) \ne \mathrm{KL}(q \,\|\, p)$。

6. **整条回答的概率按 token 分解**（详见 [rlhf_to_dpo.md](rlhf_to_dpo.md) 1.3）：$\log \pi_\theta(y \mid x) = \sum_{t} \log \pi_\theta(y_t \mid x, y_{<t})$，所以

   $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{\lvert y \rvert} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \qquad (4)$$

   每一项都来自一次前向中对应位置的 softmax 输出，和 SFT 里算的是同一个量。

### 1.3 把语言模型看成 RL 智能体

| RL 概念 | 在语言模型上 |
|---|---|
| 状态 $s_t$ | 问题 + 已生成的前缀 $(x, y_{<t})$ |
| 动作 $a_t$ | 下一个 token $y_t$，从约 $10^5$ 个 token 的词表里选 |
| 策略 $\pi_\theta(a_t \mid s_t)$ | 语言模型在该前缀下输出的 next-token 分布 |
| 状态转移 | 确定的：把 $y_t$ 接到前缀后面，$s_{t+1} = (x, y_{\le t})$ |
| 一个回合（episode） | 生成一条完整回答，遇到结束符或长度上限为止 |
| 奖励 | 通常只在结尾给一次：$t < \lvert y \rvert$ 时为 0，最后一步为 $r(x, y)$ |

- **两种看法**：
  - **token 级**：每个 token 是一步动作，一条回答是一个几百到上万步的回合。PPO 的价值模型和 GAE（4.4）建立在这种看法上；
  - **序列级**：整条回答看成一个动作，题目是"上下文"，相当于一个动作空间巨大的 contextual bandit。GRPO 的组内比较更接近这种看法；
  - 奖励只在结尾出现时，两种看法给出同一个策略梯度：式（4）把序列的梯度拆成了 token 梯度之和。
- **和经典 RL（Atari、机器人）的差别**（参见 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.1）：
  - 环境转移确定、免费，没有外部世界；
  - 动作空间巨大，回合很长，奖励稀疏且只看结果。几百个 token 里是哪几个决定了答案对错，这就是**信用分配**问题；
  - 从预训练模型出发，而不是从随机策略出发。模型本来就"偶尔能做对"，RL 才有正样本可以强化；
  - 主要开销在生成 rollout，而不在梯度更新。

---

## 2. RLVR：是什么、在优化什么

### 2.1 从 RLHF 到 RLVR

- **RLHF 的瓶颈在奖励模型**（[rlhf_to_dpo.md](rlhf_to_dpo.md) 2.4）：$r_\phi$ 只在它见过的那类回答上可靠。策略优化得越狠、离初始模型越远，越容易找到奖励模型打高分、人却不认可的回答（reward hacking / over-optimization）。所以 RLHF 必须用 KL 把策略拴住，没法长时间、大幅度地优化。
  - 讲座的说法：RLHF 受标注量的限制；对同一个奖励模型不断投入算力，迟早会把它过拟合，正则化做得再好也一样。
- **RLVR 的想法**：去 RL 擅长的领域，即目标定义得清清楚楚、可以精确判定对错的地方（比如围棋的胜负），在那里优化的就是我们真正想要的东西。具体说，在答案能被程序检查的领域（有确定答案的数学题、有测试用例的编程题、有明确约束的指令），直接用程序当奖励：
  - 便宜：不需要人工标注，也不需要训练和部署奖励模型；
  - 可靠：判定标准客观，策略很难靠"讨好评委"拿高分；
  - 可扩展：可以在大量题目上长时间训练。o1、R1 一类推理模型正是靠这一点，在 RL 中学会了更长、更有效的推理。
- **名字**：RLVR 这个说法来自 Tülu 3（Lambert et al., 2024）；DeepSeek-R1 称为 rule-based reward（基于规则的奖励）。
- **适用范围**：只适用于结果可验证的任务。写作、对话、安全这类没有标准答案的任务，仍然要靠奖励模型或偏好数据（RLHF / DPO）。

### 2.2 可验证奖励长什么样

| 奖励 | 怎么判 | 例子 |
|---|---|---|
| 答案奖励 | 从回答里抽出最终答案，规范化后与标准答案比对，相同为 1，否则为 0 | GSM8K / MATH：抽出 `<answer>` 标签或 `\boxed{}` 里的答案，和标准答案比较 |
| 代码奖励 | 运行测试用例，全部通过为 1 | 编程竞赛题 |
| 格式奖励 | 输出是否符合规定格式 | R1-Zero：推理写在 `<think>…</think>` 之间，答案写在 `<answer>…</answer>` 之间 |

- DeepSeek-R1-Zero 只用"答案奖励 + 格式奖励"两种规则奖励，刻意不用神经网络奖励模型。理由是大规模 RL 中神经奖励模型容易被钻空子，重新训练它又增加成本和复杂度。
- "可验证"不等于"钻不了空子"：判分规则有漏洞时（只检查格式、答案抽取写得太宽松），策略同样会利用；只看最终答案时，答案对不代表推理对。
- **讲座结尾的提醒："RLVR 只和你的奖励一样稳健"**：
  - 我们敢往 RL 里大量投入算力，前提是相信奖励很难被钻空子；这个前提一旦不成立，RL 就会去优化漏洞；
  - 代码智能体的例子：训练模型修 bug 时，如果仓库里留着"未来的提交"，模型很容易学会用 `git log` 直接查到修复；禁止用 `git log`，它可能添加一个远程仓库，再去查那些提交；
  - 连形式化证明检查器 Lean 也不是对抗稳健的：存在某些字符串，能让本不该通过的证明在某些模式下通过验证；
  - 反过来，判分太严也有问题：Kimi K1.5 发现，严格的字符串比对会冤枉"思路对、只是格式不同"的回答（比如在答案框里多写了东西），所以数学题改用训练出来的答案等价性判断模型（8.2）。

### 2.3 目标函数

RLVR 和 RLHF 的优化目标形式相同，只是 $r$ 换成判分程序：

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\, \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y)\big] \qquad (5)$$

- **0/1 奖励时，$J$ 就是平均正确率**：记 $p_\theta(x) = \Pr_{y \sim \pi_\theta(\cdot \mid x)}\big[r(x, y) = 1\big]$ 为单次采样做对第 $x$ 题的概率，则 $\mathbb{E}_{y}[r(x, y)] = 1 \times p_\theta(x) + 0 \times (1 - p_\theta(x)) = p_\theta(x)$，所以 $J(\theta) = \mathbb{E}_{x}[p_\theta(x)]$，即期望的 pass@1。
- **可以加 KL 约束**，和 RLHF 的目标（[rlhf_to_dpo.md](rlhf_to_dpo.md) 式（7））一样：

  $$J_\beta(\theta) = J(\theta) - \beta\, \mathbb{E}_{x \sim \mathcal{D}}\Big[\mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)\Big] \qquad (6)$$

  RLVR 的奖励可靠得多，KL 的必要性下降：DeepSeekMath 的 GRPO 用 $\beta = 0.04$；DAPO、Dr. GRPO 等后续工作直接去掉了 KL 项，作业 5 的 GRPO 也没有 KL 项。
- **为什么不能直接反向传播**：$y$ 是离散采样得到的，判分程序也不可导，奖励对 $\theta$ 没有梯度可传。对 $\theta$ 可导的只有生成概率 $\pi_\theta(y \mid x)$，策略梯度（第 3 节）正是把梯度全部转移到这一项上。

---

## 3. 策略梯度：从 REINFORCE 到 advantage

### 3.1 推导

固定一个问题 $x$，记 $J_x(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[r(x, y)]$。式（5）只是再对 $x$ 取平均，梯度同样再取平均即可。

**① 写成求和。** $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$。

**② 求导。** 奖励是判分结果，不依赖 $\theta$；只有生成概率依赖 $\theta$：

$$\nabla_\theta J_x(\theta) = \sum_y \nabla_\theta \pi_\theta(y \mid x)\, r(x, y)$$

**③ 用 log-derivative trick 变回期望。** 代入式（1）：

$$\nabla_\theta J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x)\, r(x, y) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\Big[r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x)\Big] \qquad (7)$$

**④ 拆到 token。** 代入式（4）：

$$\nabla_\theta J_x(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\Big[r(x, y) \sum_{t=1}^{\lvert y \rvert} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\Big] \qquad (8)$$

**⑤ 用样本估计。** 对 $x$ 采样 $N$ 条回答 $y^{(1)}, \dots, y^{(N)}$：

$$\hat{g} = \frac{1}{N} \sum_{n=1}^{N} r(x, y^{(n)})\, \nabla_\theta \log \pi_\theta(y^{(n)} \mid x) \qquad (9)$$

$\hat{g}$ 是 $\nabla_\theta J_x$ 的无偏估计（1.2 第 1 条）。这就是 **REINFORCE**（Williams, 1992）。

**怎么用它训练**：构造一个"替代 loss"，让自动求导算出的梯度正好是 $-\hat{g}$：

$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} r(x, y^{(n)})\, \log \pi_\theta(y^{(n)} \mid x)$$

求导时 $r$ 是常数（它本来就是判分结果，没有梯度）。

- 读法：**在模型自己的样本上做带权重的 SFT**，权重是奖励。和 SFT 的 loss 只差这个权重（对照 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 5.4）。
- 这个 loss 的数值没有"越小越好"的含义：换一批样本，它的值就变了。监控训练要看奖励和验证集准确率。
- **REINFORCE 的问题是方差大**：0/1 奖励时，答错的回答权重为 0，对梯度毫无贡献，正确率低的题大部分样本都浪费了。而且所有权重都 $\ge 0$：只会推高采样到的正确回答，错误回答从不被主动压低（它们的概率只是在 softmax 里被动下降）。3.3 的 baseline 就是为了解决这个问题。

### 3.2 玩具例子

假设某道题只有 3 种可能的回答，策略直接由 3 个 logit $z = (z_1, z_2, z_3)$ 决定，$\pi = \mathrm{softmax}(z)$。当前 $\pi = [0.2,\ 0.5,\ 0.3]$，只有 $y_1$ 正确：$r = [1, 0, 0]$。

- 目标：$J = 0.2 \times 1 = 0.2$，就是正确率。
- softmax 的对数概率对 logit 求导：$\frac{\partial \log \pi(y_k)}{\partial z_j} = \mathbb{1}[j = k] - \pi(y_j)$，即 $\nabla_z \log \pi(y_k) = e_k - \pi$（$e_k$ 是第 $k$ 位为 1 的单位向量）：
  - $\nabla_z \log \pi(y_1) = [0.8,\ -0.5,\ -0.3]$
  - $\nabla_z \log \pi(y_2) = [-0.2,\ 0.5,\ -0.3]$
  - $\nabla_z \log \pi(y_3) = [-0.2,\ -0.5,\ 0.7]$
- 真实梯度（式（7），对 3 种回答精确求和）：$0.2 \times 1 \times [0.8, -0.5, -0.3] = [0.16,\ -0.10,\ -0.06]$。也可以直接对 $J = \pi_1$ 求导验证：$\frac{\partial \pi_1}{\partial z_1} = \pi_1(1 - \pi_1) = 0.16$，$\frac{\partial \pi_1}{\partial z_2} = -\pi_1 \pi_2 = -0.10$，$\frac{\partial \pi_1}{\partial z_3} = -\pi_1 \pi_3 = -0.06$。方向是提高正确回答的 logit、降低另外两个。

只采 1 个样本时的 REINFORCE 估计（式（9），$N = 1$）：

| 采到的回答 | 概率 | 奖励 | 梯度估计 $r \times \nabla_z \log \pi(y)$ |
|---|---|---|---|
| $y_1$ | 0.2 | 1 | $[0.8,\ -0.5,\ -0.3]$ |
| $y_2$ | 0.5 | 0 | $[0,\ 0,\ 0]$ |
| $y_3$ | 0.3 | 0 | $[0,\ 0,\ 0]$ |

- 按概率加权平均：$0.2 \times [0.8, -0.5, -0.3] = [0.16, -0.10, -0.06]$，等于真实梯度，无偏；
- 但 80% 的情况下估计是 0，偶尔才得到一个很大的向量。3.3 加上 baseline 后再看这张表。

### 3.3 Baseline：不改变期望

**结论**：对任意不依赖回答 $y$ 的 $b(x)$，

$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[b(x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = b(x)\, \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big] = 0 \qquad (10)$$

第一步把与 $y$ 无关的 $b(x)$ 提到期望外面，第二步用式（2）。所以从式（7）里减去它，期望不变：

$$\nabla_\theta J_x(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\Big[\big(r(x, y) - b(x)\big)\, \nabla_\theta \log \pi_\theta(y \mid x)\Big] \qquad (11)$$

- **advantage**：$A(x, y) = r(x, y) - b(x)$，"这个回答比参照值好多少"。$A > 0$ 的回答被推高，$A < 0$ 的被压低。
- **最自然的 baseline 是期望奖励本身**：$b(x) = \mathbb{E}_{y \sim \pi_\theta}[r(x, y)] = p_\theta(x)$，即"模型在这道题上的平均水平"，这时 $A$ 衡量的是"比平时好多少"。它需要估计：PPO 用价值模型去学（4.4），GRPO 用同一道题的其他样本去算（第 5 节）。
- **前提是 $b$ 不依赖 $y$**：如果 baseline 用到了这个回答自己的奖励，式（10）的第一步就不成立，梯度会有偏差。GRPO 的组均值恰好包含样本自己，见 5.2。
- **token 级版本**：baseline 也可以依赖状态 $s_t$（但不能依赖 $y_t$ 及之后的 token），每个 token 减去各自的 $b(s_t)$。证明同理：在 $s_t$ 处有 $\mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid s_t)}[\nabla_\theta \log \pi_\theta(y_t \mid s_t)] = 0$。PPO 的价值模型就是这种 baseline。
- baseline 的目的是降低方差，但方差是否真的下降、什么时候下降，要具体计算（作业 `baseline_calcs`，本文不展开）。

续 3.2 的例子，取 $b = 0.2$（恰好等于期望奖励 $J$）：

| 采到的回答 | 概率 | advantage $r - b$ | 梯度估计 $(r - b) \times \nabla_z \log \pi(y)$ |
|---|---|---|---|
| $y_1$ | 0.2 | $+0.8$ | $[0.64,\ -0.40,\ -0.24]$ |
| $y_2$ | 0.5 | $-0.2$ | $[0.04,\ -0.10,\ 0.06]$ |
| $y_3$ | 0.3 | $-0.2$ | $[0.04,\ 0.10,\ -0.14]$ |

- 期望：$0.2 \times [0.64, -0.40, -0.24] + 0.5 \times [0.04, -0.10, 0.06] + 0.3 \times [0.04, 0.10, -0.14] = [0.16,\ -0.10,\ -0.06]$，和 3.2 完全相同，验证了式（11）；
- 区别在于答错的样本也有信号了：采到 $y_2$ 时，$z_2$ 被压低，概率让给另外两个回答；采到 $y_3$ 时同理。

### 3.4 信用分配：同一条回答的 token 拿到同一个权重

- 式（8）、（11）中，回答里每个 token 的梯度都乘以同一个 $A(x, y)$：答对的回答里每个 token 都被推高，答错的回答里每个 token 都被压低，哪怕其中很多 token（格式、复述题目）和对错无关。
- 平均来看这不是问题：无关的 token 在正确和错误的回答里都会出现，一会儿被推高、一会儿被压低，期望上相互抵消；只有真正影响对错的选择会被持续推向同一个方向（[pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.5）。代价仍是方差：要很多样本才能把无关的部分"平均掉"。
- 要做得更细，就要给每个 token 估计不同的 advantage：比如 4.4 的价值模型，或者给每个推理步骤打分的过程奖励模型（PRM）。前者昂贵，后者难以定义和标注（R1 的失败尝试，见第 8 节）。GRPO 走了另一个方向：放弃 token 级信用分配，用更好的序列级 baseline 降低方差。

---

## 4. PPO：重要性采样、裁剪与价值模型

### 4.1 为什么需要 off-policy

- 每一轮 RL 的流程：用当前策略生成一批回答 → 打分 → 算梯度、更新。生成长回答是最慢的一步。
- 用完一次就扔掉这批数据太浪费，所以希望同一批 rollout 做多步梯度更新；大规模系统中，生成和训练往往在不同的机器上异步进行，采样用的权重本来就落后训练端几步。
- 从第二步起 $\theta$ 已经变了，样本却来自 $\pi_{\theta_{\text{old}}}$，式（11）的期望对象不对了，要用重要性采样（式（3））修正：

  $$\nabla_\theta J_x(\theta) = \mathbb{E}_{y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)}\Big[\frac{\pi_\theta(y \mid x)}{\pi_{\theta_{\text{old}}}(y \mid x)}\, A(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x)\Big] \qquad (12)$$

- **序列级比值实际上不可用**：$\frac{\pi_\theta(y \mid x)}{\pi_{\theta_{\text{old}}}(y \mid x)} = \prod_t \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{\text{old}}}(y_t \mid s_t)}$ 是 $\lvert y \rvert$ 个比值的连乘。每个 token 的比值哪怕只偏离 1%，1000 个 token 后就是 $1.01^{1000} \approx 2 \times 10^{4}$ 或 $0.99^{1000} \approx 4 \times 10^{-5}$。少数样本权重爆炸，其余几乎为 0，估计的方差极大。

### 4.2 PPO 的替代目标

PPO（Schulman et al., 2017）把序列级比值换成**逐 token 的比值**：

$$\rho_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{\text{old}}}(y_t \mid s_t)} \qquad (13)$$

先不考虑裁剪，最大化下面的替代目标（surrogate objective）：

$$J^{\text{IS}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)}\Big[\frac{1}{\lvert y \rvert} \sum_{t=1}^{\lvert y \rvert} \rho_t(\theta)\, \hat{A}_t\Big] \qquad (14)$$

- 讲座把 PPO 的来历概括成三次尝试：① 策略梯度，方差太大；② TRPO，在当前策略附近把问题线性化；③ PPO，把比值裁剪在 $\varepsilon$ 以内。
- 逐 token 的比值不是式（12）的精确改写。PPO 的立场是：只要新旧策略足够接近，这个替代目标就可以用。名字里的 Proximal（近端）说的就是这一点：每批数据只允许策略在 $\pi_{\theta_{\text{old}}}$ 附近移动。TRPO 用显式约束 $\mathrm{KL}(\pi_{\theta_{\text{old}}} \,\|\, \pi_\theta) \le \delta$ 保证这一点，但要做二阶优化；PPO 用 4.3 的裁剪达到类似效果，只需要一阶梯度。
- 换成 token 级比值之后，替代目标的梯度对应的是什么目标、偏差和方差怎样，是作业 handout 6.2.1 节推导的内容（式（48）–（55）），本文不展开（第 11 节）。
- 刚开始用这批数据更新时 $\theta = \theta_{\text{old}}$，所有 $\rho_t = 1$。
- $\frac{1}{\lvert y \rvert}$ 是在回答内部按长度取平均，沿用 DeepSeekMath 对 PPO 的写法。不同实现在 token 上的平均方式不同，第 7 节的变体会改这里。

### 4.3 裁剪

PPO-Clip 的目标：

$$J^{\text{CLIP}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)}\Big[\frac{1}{\lvert y \rvert} \sum_{t=1}^{\lvert y \rvert} \min\Big(\rho_t(\theta)\, \hat{A}_t,\ \mathrm{clip}\big(\rho_t(\theta), 1 - \varepsilon, 1 + \varepsilon\big)\, \hat{A}_t\Big)\Big] \qquad (15)$$

$\mathrm{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$ 把 $\rho$ 截到区间 $[1-\varepsilon, 1+\varepsilon]$ 里。$\min$ 在"未裁剪"和"裁剪后"两项里取较小的，也就是**更悲观的那个**。

分情况看（固定一个 token，记 $\rho = \rho_t(\theta)$，$A = \hat{A}_t$）：

**$A > 0$：好动作，目标想增大 $\rho$**
- $\rho \le 1 + \varepsilon$：$\min = \rho A$，梯度正常（$\rho < 1 - \varepsilon$ 时 $\mathrm{clip}(\rho) A = (1-\varepsilon) A > \rho A$，$\min$ 仍取 $\rho A$）；
- $\rho > 1 + \varepsilon$：$\min = (1 + \varepsilon) A$，是常数，梯度为 0。概率已经比旧策略高出 $\varepsilon$ 以上，这批数据不再继续推高它。

**$A < 0$：坏动作，目标想减小 $\rho$**
- $\rho \ge 1 - \varepsilon$：$\min = \rho A$，梯度正常（$\rho > 1 + \varepsilon$ 时 $\rho A < (1+\varepsilon) A$，$\min$ 仍取 $\rho A$）；
- $\rho < 1 - \varepsilon$：$\min = (1 - \varepsilon) A$，是常数，梯度为 0。概率已经比旧策略低了 $\varepsilon$ 以上，不再继续压低。

数值例子（$\varepsilon = 0.2$，裁剪区间 $[0.8, 1.2]$）：

| $A$ | $\rho$ | $\rho A$ | $\mathrm{clip}(\rho) A$ | $\min$ | 梯度 |
|---|---|---|---|---|---|
| $+1$ | 1.1 | 1.1 | 1.1 | 1.1 | 有，继续推高 |
| $+1$ | 1.5 | 1.5 | 1.2 | 1.2 | 0，已经推得够多 |
| $+1$ | 0.6 | 0.6 | 0.8 | 0.6 | 有，把概率拉回来 |
| $-1$ | 0.9 | $-0.9$ | $-0.9$ | $-0.9$ | 有，继续压低 |
| $-1$ | 0.6 | $-0.6$ | $-0.8$ | $-0.8$ | 0，已经压得够多 |
| $-1$ | 1.5 | $-1.5$ | $-1.2$ | $-1.5$ | 有，把概率拉回来 |

- **裁剪只拦"沿 advantage 方向走得太远"的那一侧**：沿着 advantage 指示的方向走出区间后，梯度归零；如果某个 token 被前几步更新推向了相反的方向（第 3、6 行），$\min$ 选中未裁剪的项，梯度照常把它拉回来。
- 所以 $J^{\text{CLIP}}$ 是未裁剪目标的一个**下界**（悲观估计）：替代目标离 $\pi_{\theta_{\text{old}}}$ 越远越不可信，裁剪保证策略不会因为它在远处过于乐观而一步走坏。
- 每批只更新一次（on-policy）时，$\rho_t \equiv 1$，裁剪永远不会触发，式（15）退化为带 advantage 的策略梯度。
- 训练时常监控 **clip fraction**：被裁剪（梯度为 0）的 token 占比。比例过高说明每批更新得太多，或学习率太大。

### 4.4 价值模型与 GAE

PPO 的 $\hat{A}_t$ 是**逐 token** 的，由价值模型（critic）$V_\psi(s_t)$ 帮助估计。$V_\psi(s_t)$ 预测"从前缀 $s_t$ 继续生成，最终期望能拿多少奖励"，是 3.3 中 token 级 baseline 的一个学出来的版本。

**TD 误差**：第 $t$ 步拿到即时奖励 $r_t$、到达 $s_{t+1}$ 后，

$$\delta_t = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t) \qquad (16)$$

即"走了这一步之后的估计"减"走之前的估计"：$\delta_t > 0$ 说明这一步让情况变好了。

**GAE**（Generalized Advantage Estimation，Schulman et al., 2016）把之后各步的 TD 误差按 $(\gamma \lambda)^l$ 衰减后加起来（$T = \lvert y \rvert$ 是最后一步）：

$$\hat{A}_t = \sum_{l=0}^{T - t} (\gamma \lambda)^l\, \delta_{t+l} \qquad (17)$$

- $\lambda = 0$：$\hat{A}_t = \delta_t$，只看一步。方差小，但完全依赖价值模型准不准（偏差大）；
- $\lambda = 1$：一直用到结尾的真实奖励。偏差小，方差大。$\lambda$ 在两者之间折中。

**LLM 上的简化**：常取 $\gamma = \lambda = 1$，奖励只在最后一步出现，结束后的价值记为 $V_\psi(s_{T+1}) = 0$。式（17）变成望远镜求和，中间的 $V_\psi$ 两两抵消：

$$\hat{A}_t = \sum_{l=0}^{T-t} \big(r_{t+l} + V_\psi(s_{t+l+1}) - V_\psi(s_{t+l})\big) = \sum_{l=0}^{T-t} r_{t+l} - V_\psi(s_t) = r(x, y) - V_\psi(s_t) \qquad (18)$$

即"最终奖励 - 价值模型在第 $t$ 步的预测"，同一条回答里不同 token 的 advantage 只因 $V_\psi(s_t)$ 不同而不同。讲座的说法：对语言模型来说这其实是一个 bandit 问题，取 $\gamma = \lambda = 1$ 就行，此时 GAE 就是"reward-to-go 减价值"。

- **价值模型能提供什么**：中间步 $r_t = 0$，所以 $\delta_t = V_\psi(s_{t+1}) - V_\psi(s_t)$，正是"这一步让预期成功率变了多少"。例：写下关键一步时 $V_\psi$ 从 0.3 跳到 0.8，这个 token 的 $\delta_t = 0.5$；复述题目的 token 前后 $V_\psi$ 几乎不变，$\delta_t \approx 0$。这就是序列级 advantage 给不了的逐 token 信用分配。前提是 $V_\psi$ 真的准。
- **价值模型怎么训练**：回归到实际回报，$\mathcal{L}_V(\psi) = \mathbb{E}_t\big[(V_\psi(s_t) - \hat{R}_t)^2\big]$，其中 $\hat{R}_t = \hat{A}_t + V_{\psi_{\text{old}}}(s_t)$。$\gamma = \lambda = 1$ 且只有结尾奖励时，$\hat{R}_t$ 就是最终奖励。

### 4.5 RLHF 中的 PPO：KL 惩罚加进奖励

用于 RLHF 时（InstructGPT），KL 惩罚以逐 token 的形式加进奖励（DeepSeekMath 式（2）的写法；奖励模型的分数只在最后一个 token 给出）：

$$r_t = \mathbf{1}[t = T]\, r_\phi(x, y) - \beta \log \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\text{ref}}(y_t \mid s_t)} \qquad (19)$$

- 对所有 token 求和：$\sum_t r_t = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$，正好是 [rlhf_to_dpo.md](rlhf_to_dpo.md) 式（10）的有效奖励；
- 这样 KL 也参与了 GAE 和价值模型的计算，每个 token 都有一点即时奖励。
- **讲座展示的实现细节**（AlpacaFarm 的 PPO，裁剪范围 0.2）：
  - 奖励塑形就是式（19）：每个 token 加 KL 惩罚，最后一个 token 加整条回答的奖励；
  - 实际中还会把逐 token 的 $\log \pi_\theta - \log \pi_{\text{ref}}$ 截断在 0 以上：新策略的 log-prob 低于参考模型时，不让这一项变成正奖励。讲者的评价：从 KL 的定义看这毫无道理，单个 token 上的这一项本来就有正有负；但去掉它，训练会立刻发散；
  - 正常的训练曲线：总奖励（包括奖励模型的分数）上升，KL 那部分奖励为负。

### 4.6 PPO 为什么贵

| 模型 | 训练中是否更新 | 作用 |
|---|---|---|
| 策略 $\pi_\theta$ | 是 | 被优化的模型 |
| 参考模型 $\pi_{\text{ref}}$ | 否 | KL 的基准 |
| 奖励模型 $r_\phi$ | 否 | 打分（RLVR 中换成判分程序） |
| 价值模型 $V_\psi$ | 是 | 估计 baseline，用于 GAE |

- **显存和计算**：价值模型通常和策略一样大（DeepSeekMath："another model of comparable size as the policy model"），多一份前向、反向和优化器状态；
- **难训准**：奖励只在最后一个 token 出现，却要价值模型对每个前缀都给出准确的预测。它不准，GAE 给出的逐 token advantage 就是噪声，甚至带偏差；
- **实现细节多**：advantage 归一化、价值裁剪、GAE 参数、KL 系数……调不好就不稳定。讲座的调侃："如果一个算法需要专门的博客来列它的实现细节，你就知道日子不好过了"；不同环境下还可能需要各种 hack 才能稳定。

**为什么还需要新算法**（讲座 "Why do we need yet another RL algorithm"）：
- 为什么不用 PPO：实现复杂；价值模型吃显存，还要额外调参。
- 为什么不用 DPO（[rlhf_to_dpo.md](rlhf_to_dpo.md)）：RLVR 的数据天然不是成对的偏好（不是 Bradley-Terry 比较的形式）；DPO 是离线的（虽然可以迭代着做成 online）。

---

## 5. GRPO：用组内比较代替价值模型

### 5.1 思路

- PPO 中价值模型的作用是提供 baseline。而 baseline 只需要估计"模型在这道题上的平均水平"$\mathbb{E}_y[r(x, y)]$（3.3）。那就对同一道题多采几个回答，直接用它们的平均奖励来估计。
- **类比**：要判断一个学生这次答得好不好，不必训练一个"预测这道题能得几分"的老师（价值模型），让同一个学生把这道题做 8 遍，比一比就知道。高于这 8 次平均的那次就是"答得好"。
- 这样就去掉了价值模型，只剩策略（和可选的参考模型）。代价是每道题要采 $G$ 个回答，但 RL 本来就要大量采样，推理引擎对同一个 prompt 生成多个回答也很高效（共享 prompt 的计算）。
- **讲座的定义**：从 PPO 出发（大部分相同）；去掉价值函数和 advantage 的计算；把 advantage 算成"组内的 z-score"。讲座还强调：**在 online 情形下（采样后立即更新），GRPO 就是用组内归一化奖励做的策略梯度**（见 5.5）。

### 5.2 组相对 advantage

对问题 $x$，用 $\pi_{\theta_{\text{old}}}$ 采样一组 $G$ 个回答 $\{y_1, \dots, y_G\}$，判分得到 $r_1, \dots, r_G$。每个回答的 advantage：

$$\hat{A}_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G) + \epsilon} \qquad (20)$$

$\epsilon$ 是防止除以 0 的小常数，不要和裁剪范围 $\varepsilon$ 混淆。讲座的例子里取 $10^{-4}$；只有一个样本，或者组内奖励完全相同（0/1 奖励下很常见）时，std 为 0，不加就会除以 0。作业中这个常数是 `advantage_eps`，默认值见 handout 4.2.3 节。

- **同一个回答的所有 token 共享同一个 advantage**：$\hat{A}_{i,t} = \hat{A}_i$。DeepSeekMath 称之为 outcome supervision（结果监督）。
- **组内 advantage 加起来为 0**（分子之和 $\sum_i (r_i - \bar{r}) = 0$）：同一道题里，有回答被推高，就一定有回答被压低。
- **全对或全错的组没有信号**：$r_1 = \cdots = r_G$ 时分子全为 0，$\hat{A}_i = 0$。太简单或太难的题不贡献梯度。
- **组均值包含样本自己**：$\bar{r}$ 里有 $r_i$，3.3 说过 baseline 依赖样本本身会带来偏差。只减均值时，这个偏差只是一个常数系数：

  $$r_i - \frac{1}{G}\sum_{j=1}^{G} r_j = \frac{G-1}{G}\Big(r_i - \frac{1}{G-1}\sum_{j \ne i} r_j\Big) \qquad (21)$$

  - 推导：$r_i - \frac{1}{G}\big(r_i + \sum_{j \ne i} r_j\big) = \frac{G-1}{G}\, r_i - \frac{1}{G}\sum_{j \ne i} r_j$，再提出 $\frac{G-1}{G}$；
  - 括号里用"其他 $G-1$ 个回答的平均"当 baseline（leave-one-out，RLOO 方法就用它）。各回答独立采样，这个 baseline 和 $y_i$ 无关，满足式（10）的条件，是无偏的；
  - 所以只减组均值得到的梯度，期望是真实梯度的 $\frac{G-1}{G}$ 倍，方向不变。handout 也提到了这个系数。
- **除以 std 之后**，每道题的梯度被重新缩放，不再是原目标 $J$ 的无偏梯度。讲座专门有一页 "GRPO doesn't use a 'valid' baseline"：baseline 定理只允许**减去**与动作无关的量，除以 std 打破了这个约定。讲者说，严格按策略梯度和 baseline 定理推导，既不会出现 std 归一化，也不会出现 $\frac{1}{\lvert y_i \rvert}$ 的长度归一化（式（22）），见第 7 节。handout 4.1.6 节也指出了这一点，并给出一种理解：可以把它看成稳定训练的技巧，假设每个梯度向量是独立同分布的高斯，除以组内 std 能让每组更新的范数大致相等。
- std 归一化具体怎样给不同难度的题加权，是作业 `derive_difficulty_reweightings` / `think_about_advantage_normalization` 的内容，本文不展开。

### 5.3 GRPO 目标函数

DeepSeekMath（Shao et al., 2024）的 GRPO 目标：

$$
J_{\text{GRPO}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\ \{y_i\}_{i=1}^{G} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)}\Bigg[\frac{1}{G} \sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert} \sum_{t=1}^{\lvert y_i \rvert} \Big\{ \min\Big(\rho_{i,t}(\theta)\, \hat{A}_{i,t},\ \mathrm{clip}\big(\rho_{i,t}(\theta), 1 - \varepsilon, 1 + \varepsilon\big)\, \hat{A}_{i,t}\Big) - \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big] \Big\}\Bigg] \qquad (22)
$$

其中 $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$。逐项看：

| 部分 | 含义 | 和 PPO（式（15））的关系 |
|---|---|---|
| $\frac{1}{G}\sum_i$ | 对组内 $G$ 个回答取平均 | PPO 通常每题 1 个回答 |
| $\frac{1}{\lvert y_i \rvert}\sum_t$ | 在回答内部对 token 取平均（按长度归一化） | 相同 |
| $\min(\rho \hat{A},\ \mathrm{clip}(\rho) \hat{A})$ | 裁剪的替代目标 | 相同 |
| $\hat{A}_{i,t} = \hat{A}_i$ | 组内归一化的奖励，式（20） | PPO 用价值模型 + GAE |
| $-\beta\, \mathbb{D}_{\text{KL}}$ | 直接放在目标里的 KL 惩罚，逐 token 估计（5.4） | PPO 把 KL 放进每个 token 的奖励（式（19）） |

- **为什么把 KL 从奖励里挪出来**：放在奖励里，KL 会混进 advantage，干扰组内的奖励比较；直接放进目标，advantage 只反映判分结果。DeepSeekMath 的原话是 GRPO 把 KL 直接加进 loss，"avoiding complicating the calculation of $\hat{A}_{i,t}$"。
- **读论文时的一个坑**：DeepSeek-R1 论文把式（22）写成序列级的简写（用整条回答的比值 $\pi_\theta(y_i \mid x)/\pi_{\theta_{\text{old}}}(y_i \mid x)$，没有 $\frac{1}{\lvert y_i \rvert}\sum_t$），常见实现仍按式（22）逐 token 计算。

### 5.4 KL 的估计：为什么是 $\frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$

式（22）里的 $\mathbb{D}_{\text{KL}}$ 不是精确的 KL（那要对整个词表求和），而是在每个采样到的 token 上计算的估计量（DeepSeekMath 式（4））：

$$\mathbb{D}_{\text{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big] = \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - \log \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - 1 \qquad (23)$$

记 $u = \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)}$（$a$ 是在状态 $s$ 下从 $\pi_\theta$ 采到的 token），式（23）就是 $k_3 = u - \log u - 1$。它有两个好性质：

**① 无偏。** 在 $a \sim \pi_\theta(\cdot \mid s)$ 下：
- $\mathbb{E}[u] = \sum_a \pi_\theta(a \mid s)\, \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} = \sum_a \pi_{\text{ref}}(a \mid s) = 1$；
- $\mathbb{E}[-\log u] = \sum_a \pi_\theta(a \mid s) \log \frac{\pi_\theta(a \mid s)}{\pi_{\text{ref}}(a \mid s)} = \mathrm{KL}\big(\pi_\theta(\cdot \mid s) \,\|\, \pi_{\text{ref}}(\cdot \mid s)\big)$；
- 合起来：

  $$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\big[u - \log u - 1\big] = 1 + \mathrm{KL}\big(\pi_\theta(\cdot \mid s) \,\|\, \pi_{\text{ref}}(\cdot \mid s)\big) - 1 = \mathrm{KL}\big(\pi_\theta(\cdot \mid s) \,\|\, \pi_{\text{ref}}(\cdot \mid s)\big) \qquad (24)$$

**② 每个样本都非负。** 令 $f(u) = u - \log u - 1$（$u > 0$）：$f'(u) = 1 - \frac{1}{u}$，$f''(u) = \frac{1}{u^2} > 0$，是凸函数，在 $u = 1$ 处取最小值 $f(1) = 0$。所以 $k_3 \ge 0$，当且仅当 $\pi_\theta(a \mid s) = \pi_{\text{ref}}(a \mid s)$ 时为 0。

和两个更简单的估计量对比（Schulman, 2020, *Approximating KL Divergence*）：

| 估计量 | 公式 | 无偏 | 每个样本都非负 |
|---|---|---|---|
| $k_1$ | $-\log u = \log \frac{\pi_\theta}{\pi_{\text{ref}}}$ | 是 | 否：不少样本为负，方差大 |
| $k_2$ | $\frac{1}{2}(\log u)^2$ | 否（$\pi_\theta$ 接近 $\pi_{\text{ref}}$ 时偏差很小） | 是 |
| $k_3$ | $u - \log u - 1$ | 是 | 是 |

- $k_3 = k_1 + (u - 1)$：在 $k_1$ 上加了一个期望为 0 的修正项（由 ① 的第一条，$\mathbb{E}[u - 1] = 0$），它把每个样本的值抬到 $\ge 0$，也降低了方差。
- 数值例子：某个 token 上 $\pi_\theta = 0.5$、$\pi_{\text{ref}} = 0.4$，$u = 0.8$：$k_1 = -\log 0.8 \approx 0.223$，$k_3 = 0.8 + 0.223 - 1 \approx 0.023$。反过来 $\pi_\theta = 0.4$、$\pi_{\text{ref}} = 0.5$，$u = 1.25$：$k_1 = -\log 1.25 \approx -0.223$（负的），$k_3 = 1.25 - 0.223 - 1 \approx 0.027$。
- 式（22）中的 token 实际是从 $\pi_{\theta_{\text{old}}}$ 而不是 $\pi_\theta$ 采样的，所以严格来说只在 $\pi_\theta = \pi_{\theta_{\text{old}}}$ 时无偏。
- **进阶注**：把 $k_3$ 直接放进 loss 求导（采样到的 token 当常数）时，$\nabla_\theta k_3 = (1 - u)\, \nabla_\theta \log \pi_\theta(a \mid s)$（推导见 5.5），它在 $a \sim \pi_\theta$ 下的期望是 $\sum_a \pi_\theta(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s) - \sum_a \pi_{\text{ref}}(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s) = 0 - \sum_a \pi_{\text{ref}}(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s) = \nabla_\theta \mathrm{KL}\big(\pi_{\text{ref}} \,\|\, \pi_\theta\big)$，即反方向 KL 的梯度，而不是 $\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$ 的梯度。两者都在 $\pi_\theta = \pi_{\text{ref}}$ 时为 0，都把策略拉向参考模型，所以作为正则项都能用；但"估计量无偏"不等于"梯度无偏"，读文献时会遇到这方面的讨论。

### 5.5 GRPO 的梯度

为了看清 GRPO 实际在做什么，按 DeepSeekMath 附录的做法，假设每批只更新一次：$\pi_{\theta_{\text{old}}} = \pi_\theta$，所以 $\rho_{i,t} = 1$，裁剪不起作用。对式（22）逐项求梯度（下面把 $\pi_\theta(y_{i,t} \mid x, y_{i,<t})$ 简写为 $\pi_\theta$，$\pi_{\text{ref}}$ 同理）：

- **advantage 项**：$\nabla_\theta \rho_{i,t} = \frac{\nabla_\theta \pi_\theta}{\pi_{\theta_{\text{old}}}} = \rho_{i,t}\, \nabla_\theta \log \pi_\theta$（式（1）），在 $\rho_{i,t} = 1$ 处就是 $\nabla_\theta \log \pi_\theta$，所以这一项贡献 $\hat{A}_{i,t}\, \nabla_\theta \log \pi_\theta$；
- **KL 项**：$\nabla_\theta \frac{\pi_{\text{ref}}}{\pi_\theta} = -\frac{\pi_{\text{ref}}}{\pi_\theta^2} \nabla_\theta \pi_\theta = -\frac{\pi_{\text{ref}}}{\pi_\theta} \nabla_\theta \log \pi_\theta$，$\nabla_\theta\big(-\log \frac{\pi_{\text{ref}}}{\pi_\theta}\big) = \nabla_\theta \log \pi_\theta$，所以 $\nabla_\theta k_3 = \big(1 - \frac{\pi_{\text{ref}}}{\pi_\theta}\big) \nabla_\theta \log \pi_\theta$；乘以 $-\beta$，贡献 $\beta\big(\frac{\pi_{\text{ref}}}{\pi_\theta} - 1\big) \nabla_\theta \log \pi_\theta$。

合起来：

$$\nabla_\theta J_{\text{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G} \frac{1}{\lvert y_i \rvert}\sum_{t=1}^{\lvert y_i \rvert} \underbrace{\Big[\hat{A}_{i,t} + \beta\Big(\frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - 1\Big)\Big]}_{\text{梯度系数}}\, \nabla_\theta \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})\Bigg] \qquad (25)$$

- 每个 token 的更新都是"梯度系数 × $\nabla_\theta \log \pi_\theta$"，和 SFT 的"$1 \times \nabla_\theta \log \pi_\theta$"只差系数；
- 系数的第一部分 $\hat{A}_{i,t}$ 来自判分：比组平均好就推高，比组平均差就压低；
- 第二部分来自 KL，像一根弹簧：某个 token 被压得比参考模型还低（$\pi_\theta < \pi_{\text{ref}}$）时 $\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 > 0$，把它往回推高；被推得比参考模型高时往回压低。

### 5.6 数值例子

一道题采样 $G = 8$ 个回答，奖励 $r = [1, 0, 0, 1, 0, 0, 0, 1]$（3 对 5 错）：

- 均值：$\bar{r} = 3/8 = 0.375$；
- 减均值：答对的 $1 - 0.375 = 0.625$，答错的 $0 - 0.375 = -0.375$。检查：$3 \times 0.625 + 5 \times (-0.375) = 0$；
- 标准差（这里按 handout 式（30），除以 $G$）：$\sqrt{\frac{1}{8}\big(3 \times 0.625^2 + 5 \times 0.375^2\big)} = \sqrt{0.234} \approx 0.484$；若除以 $G - 1$，约为 $0.518$。实现里用哪一种，handout 4.1.6 节另有说明；
- 式（20）（取 0.484）：答对的 $\hat{A} = 0.625 / 0.484 \approx +1.29$，答错的 $\hat{A} = -0.375 / 0.484 \approx -0.77$。

| 回答 | $r_i$ | $r_i - \bar{r}$ | leave-one-out baseline | $r_i$ - LOO baseline | $\times \frac{7}{8}$ | 式（20）的 $\hat{A}_i$ |
|---|---|---|---|---|---|---|
| 答对的（3 个） | 1 | $+0.625$ | $2/7 \approx 0.286$ | $+0.714$ | $+0.625$ | $\approx +1.29$ |
| 答错的（5 个） | 0 | $-0.375$ | $3/7 \approx 0.429$ | $-0.429$ | $-0.375$ | $\approx -0.77$ |

- 第 4–6 列验证了式（21）：leave-one-out 的 advantage 乘以 $\frac{G-1}{G} = \frac{7}{8}$，正好等于减组均值的结果；
- 更新时，3 个正确回答的每个 token 以 $+1.29$ 的系数推高，5 个错误回答的每个 token 以 $-0.77$ 的系数压低（再按式（22）除以各自长度、对组取平均）；
- 如果 8 个全对：均值为 1，advantage 全为 0，这道题这一轮什么也不教。

### 5.7 算法流程

DeepSeekMath 的“迭代 GRPO”（论文 Algorithm 1 的文字版）。输入：初始策略 $\pi_{\theta_{\text{init}}}$、奖励（判分程序或奖励模型）、题目集 $\mathcal{D}$、超参数 $\varepsilon, \beta, G$，以及每批 rollout 的更新次数 $\mu$。

1. 用 $\pi_{\theta_{\text{init}}}$ 初始化策略 $\pi_\theta$。
2. **外层迭代**：把当前策略复制一份作为参考模型 $\pi_{\text{ref}}$。
3. **内层每一步**：
   1. 从 $\mathcal{D}$ 中抽一批题目；
   2. 冻结一份当前策略作为旧策略 $\pi_{\theta_{\text{old}}}$；
   3. **采样**：每道题用 $\pi_{\theta_{\text{old}}}$ 生成 $G$ 个回答；
   4. **打分**：算出每个回答的奖励 $r_i$；
   5. **算 advantage**：在每道题的组内按式（20）归一化，回答的每个 token 共享 $\hat{A}_i$；
   6. **更新**：在这批数据上做 $\mu$ 次梯度上升，每次最大化式（22）。$\mu = 1$ 就是 on-policy，$\rho \equiv 1$。
4. 如果用的是奖励模型，在新策略的样本上用回放机制继续训练它（判分程序则不需要）。回到第 2 步，直到外层迭代结束。

- 讲座的总结：没有价值函数，GRPO 非常简单，核心就四步：对每个 rollout 算奖励；每组做均值/方差归一化；算 KL 项；对 loss 做梯度更新。
- DeepSeekMath 的设置：每题 $G = 64$ 个回答，$\beta = 0.04$，学习率 $1 \times 10^{-6}$，最大长度 1024，batch 1024，每批只更新一次（$\mu = 1$）。
- 作业 5 的 GRPO 没有参考模型和 KL 项，所以没有第 2 步。handout 4.1.8 节的 Algorithm 1 就是这个 on-policy 版本（$\mu = 1$）；off-policy 部分（handout 第 6 节）让同一批 rollout 更新 32 次（第 11 节）。
- loss 在 token 上怎样聚合、怎样做 mask 和梯度累积，属于作业要自己实现的部分，本文不涉及。

### 5.8 推导回顾

| 步骤 | 做法 | 结果 |
|---|---|---|
| 1 | 期望奖励求导，用 log-derivative trick 写回期望 | 式（7）：$\nabla J = \mathbb{E}[r\, \nabla \log \pi_\theta]$ |
| 2 | 减去与回答无关的 baseline | 式（11）：$\nabla J = \mathbb{E}[(r - b)\, \nabla \log \pi_\theta]$ |
| 3 | 用旧策略的样本，token 级重要性比值 + 裁剪 | 式（15）：PPO-Clip |
| 4 | 价值模型 + GAE 估计逐 token 的 advantage | 式（17）、（18）：$\hat{A}_t = r - V_\psi(s_t)$ |
| 5 | 用组内均值（和标准差）代替价值模型 | 式（20）：$\hat{A}_i$ |
| 6 | KL 用无偏、非负的 $k_3$ 估计，直接放进目标 | 式（22）、（23）：$J_{\text{GRPO}}$ |
| 7 | on-policy 下求梯度 | 式（25）：梯度系数 $\hat{A}_{i,t} + \beta\big(\frac{\pi_{\text{ref}}}{\pi_\theta} - 1\big)$ |

---

## 6. 统一视角：都是“加权的 $\nabla \log \pi$”

DeepSeekMath 第 5.2 节把 SFT、RFT、DPO、PPO、GRPO 写成同一个形式：

$$\nabla_\theta J_{\mathcal{A}}(\theta) = \mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{data}}}\Bigg[\frac{1}{\lvert y \rvert}\sum_{t=1}^{\lvert y \rvert} GC_{\mathcal{A}}(x, y, t, \pi_{\text{rf}})\, \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\Bigg] \qquad (26)$$

三个要素：**数据来源** $\mathcal{D}_{\text{data}}$（训练哪些回答）、**奖励函数** $\pi_{\text{rf}}$（规则还是模型）、**梯度系数** $GC_{\mathcal{A}}$（每个 token 的权重）。

| 方法 | 数据来源 | 奖励 | 梯度系数 |
|---|---|---|---|
| SFT | 人工标注的 $(x, y)$ | – | 1 |
| RFT | SFT 模型离线采样 | 规则 | $\mathbf{1}[y \text{ 答对}]$ |
| DPO | SFT 模型离线采样的回答对 $(y^+, y^-)$ | 规则 | 好回答为 $+\sigma(\cdot)$，坏回答为 $-\sigma(\cdot)$，$\sigma$ 里是隐式奖励差（[rlhf_to_dpo.md](rlhf_to_dpo.md) 第 5 节） |
| Online RFT | 当前策略实时采样 | 规则 | $\mathbf{1}[y \text{ 答对}]$ |
| PPO | 当前策略实时采样 | 模型 | $\hat{A}_t$（GAE） |
| GRPO | 当前策略实时采样，每题 $G$ 个 | 模型 | $\hat{A}_{i,t} + \beta\big(\frac{\pi_{\text{ref}}}{\pi_\theta} - 1\big)$，式（25） |

（“规则”“模型”是 DeepSeekMath 实验中的设置；GRPO 用于 RLVR 时，奖励换成规则。）

DeepSeekMath 据此得到的几个观察：
- **数据来源**：Online RFT 明显好于 RFT，训练后期差距更大。RFT 的样本来自初始的 SFT 模型，策略变化后越来越“过时”；online 的样本始终来自当前策略。
- **梯度系数**：论文的解释是，Online RFT 不惩罚错误回答，并以相同的力度强化所有正确回答；GRPO 的系数随奖励（论文里是奖励模型给出的连续分数）的大小变化，可以按程度推高或压低不同的回答。实验中 GRPO 优于 Online RFT。
- **过程监督**：讲座引用原论文的结果，GRPO 优于 RFT（只强化正确答案），过程监督（给每个推理步骤打分，$\hat{A}_{i,t}$ 取该 token 之后各步归一化奖励之和）还能再带来一些提升。但 R1 放弃了过程监督（8.1）。
- **迭代 RL**：外层迭代（更新参考模型、继续训练奖励模型）带来进一步提升，第一轮最明显。
- **RL 为什么有效**：RL 提升了 Maj@K（多数投票的准确率），但几乎不提升 Pass@K。作者认为 RL 主要让输出分布更稳健，把本来就在 Top-K 里的正确答案提到前面，而不是提升基础能力。这和 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.10 里 Yue et al.（2025）的结论一致。

---

## 7. GRPO 的缺陷与变体

### 7.1 两个不是从推导里来的项

对照第 3 节的推导，式（22）里有两项不是从策略梯度推出来的：
- **std 归一化**（式（20）的分母）：baseline 定理（式（10）；讲座引 Sutton & Barto：“可以从奖励里减去任何只依赖状态的项”）只允许“减”，GRPO 却“除”了 std。
- **长度归一化** $\frac{1}{\lvert y_i \rvert}$：式（8）对 token 是**求和**，没有除以长度。

讲座接着问：“GRPO 的无偏梯度版本是什么？”答案是 Dr. GRPO（Liu et al., 2025）。讲者说它“已经很接近带 leave-one-out baseline 的 REINFORCE”（对照式（21））。

### 7.2 Dr. GRPO

$$\hat{A}_i = r_i - \mathrm{mean}(r_1, \ldots, r_G), \qquad J_{\text{Dr.GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G} \sum_{t=1}^{\lvert y_i \rvert} \min\Big(\rho_{i,t}(\theta)\, \hat{A}_i,\ \mathrm{clip}\big(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\, \hat{A}_i\Big)\Bigg] \qquad (27)$$

- **两处改动**：advantage 只减均值，不除以 std；去掉 $\frac{1}{\lvert y_i \rvert}$，在 token 上直接求和。为了让 loss 的量级稳定，再除以一个和回答无关的常数：handout 式（33）取 $Z = B \cdot G \cdot L$，即 $B$ 道题 × $G$ 个回答 × 最大生成长度 $L = 512$。这只是整体缩放，不改变梯度方向。
- **和 RLOO 的关系**：由式（21），减组均值 $= \frac{G-1}{G}$ × leave-one-out 的 advantage。所以在 on-policy、不触发裁剪时，Dr. GRPO 的梯度和“带 leave-one-out baseline 的 REINFORCE”只差一个常数倍。
- **为什么这样改**：讲座 “Length biases of GRPO”一页问的就是“这两项各做了什么、修正之后又怎样”，配了 Dr. GRPO 论文的图。论文把它们分别称为题目级和回答级的偏差。偏差的方向和机制，即 std 项怎样给不同难度的题加权、按长度归一化怎样影响正确和错误回答的长度，正是作业 `derive_difficulty_reweightings`、`think_about_advantage_normalization`、`think_about_length_normalization` 要推导的内容。本文不写结论，建议对照讲座那一页和论文的图自己推一遍。
- 讲座还引用了 Dr. GRPO 对 R1-Zero 两个现象的质疑，见 8.1。

### 7.3 作业中的其他变体

- **RFT**（rejection sampling fine-tuning）：只保留答对的回答，在它们上面做 SFT（handout 式（34）、（35））。对照第 6 节的表，梯度系数就是 $\mathbf{1}[y \text{ 答对}]$。讲座在 Kimi 部分提到它的另一个名字 expert iteration，并说过去很多工作用它取得了不错的效果。
- **MaxRL**（Tajwar et al., 2026）：advantage 除以组均值，$\hat{A}_i = \frac{r_i - \mu}{\mu}$（handout 式（37））。它对应什么目标、怎样给不同难度的题加权，也是 `derive_difficulty_reweightings` 的内容。
- **GSPO**（Zheng et al., 2025）：把 token 级比值换成序列级比值的几何平均，并按整条回答裁剪：

  $$s_i(\theta) = \Big(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)}\Big)^{\frac{1}{\lvert y_i \rvert}} = \exp\Big(\frac{1}{\lvert y_i \rvert}\sum_{t=1}^{\lvert y_i \rvert} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\Big) \qquad (28)$$

  $$J_{\text{GSPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G} \min\Big(s_i(\theta)\, \hat{A}_i,\ \mathrm{clip}\big(s_i(\theta), 1-\varepsilon, 1+\varepsilon\big)\, \hat{A}_i\Big)\Bigg] \qquad (29)$$

  - 开 $\lvert y_i \rvert$ 次方，相当于对 token 的对数比值取平均，比值的量级不再随长度连乘爆炸（对照 4.1 的 $1.01^{1000}$）；
  - 裁剪以整条回答为单位：一条回答要么整体参与更新，要么整体被裁掉；
  - handout 6.3 节（式（62）–（65））用的就是这个形式，裁剪范围取 $3 \times 10^{-4}$（来自原论文），比 token 级裁剪的 0.2 小得多：$\log s_i$ 是各 token 对数比值的平均，单个 token 的偏离被平均掉，$s_i$ 本来就离 1 很近；
  - 和 token 级比值相比的偏差–方差取舍，是作业 `think_about_importance_reweighting` 的内容。

### 7.4 其他常见变体（讲座没讲，供延伸）

| 方法 | 改了什么 |
|---|---|
| RLOO（Ahmadian et al., 2024） | 用 leave-one-out baseline（式（21）括号里的形式），不用价值模型和裁剪 |
| DAPO（Yu et al., 2025） | 非对称裁剪（$\varepsilon_{\text{low}} = 0.2$、$\varepsilon_{\text{high}} = 0.28$），给低概率 token 更多上涨空间，防止熵坍缩；动态采样：丢掉全对或全错的组，补采到 batch 填满；在整个 batch 的所有 token 上取平均；对超长回答做奖励塑形；去掉 KL |
| CISPO（MiniMax-M1, 2025） | 不裁剪 token 的更新，而是裁剪重要性权重本身并停止它的梯度，所有 token 都保留梯度。handout 6.2.2 节的式（61）就是这种写法：权重截到 $1 + \varepsilon$ 以下，但梯度不清零 |

汇总（前五行是 handout 5.4 节的配置）：

| 方法 | baseline | advantage 归一化 | loss 在 token 上的归一化 | 说明 |
|---|---|---|---|---|
| 标准 GRPO | 组均值 | std | 每条回答除以长度 | 式（20）、（22），作业中 $\beta = 0$ |
| GRPO_constant | 组均值 | std | 常数 $Z$ | 只换掉长度归一化 |
| Dr. GRPO | 组均值 | 无 | 常数 $Z$ | 式（27） |
| RFT | 无 | 无 | 常数 $Z$ | 只有答对的回答有权重 |
| MaxRL | 组均值 | 组均值 | 常数 $Z$ | $\hat{A}_i = (r_i - \mu)/\mu$ |
| GSPO（off-policy） | 组均值 | std | 序列级 | 几何平均比值，按整条回答裁剪 |

---

## 8. 案例：DeepSeek-R1、Kimi K1.5、Qwen 3

讲座选这三个的理由：R1 是很多 RLVR 工作的核心，细节丰富；Kimi K1.5 与 R1 同期发布，细节和 R1 互补；Qwen 3 是更新的开放推理模型，特点是用很少的数据做 RLVR。

### 8.1 DeepSeek-R1

**为什么重要**（讲座）：
- 性能超过 OpenAI o1；
- 公开了一个（相当简单的）RL 配方；
- 终结了“必须用 MCTS / PRM”的猜测；
- 在 SFT 方面也有启示：R1-Zero 和蒸馏出的小模型。

**算法**：沿用 DeepSeekMath 的 GRPO，但**不用过程监督**，只看最终结果。

**R1-Zero：受控实验**
- 直接从 DeepSeek-V3 base 开始做 RL，不做 SFT；
- 奖励只有两种：准确率奖励（答案对不对）+ 格式奖励（推理要写在 thinking 标签里）；
- 训练数据未公开；结果比 o1 稍差。R1 论文报告的 AIME 2024 pass@1 从 15.6% 升到 71.0%，多数投票为 86.7%；
- 训练中的现象：回答越来越长；出现“aha moment”，即模型在推理中途停下来重新检查；
- 讲座的评价是“可能有点被夸大了”，依据是 Dr. GRPO 的后续分析：长度增长会不会来自有偏的目标（7.2）？base model 本来就会“aha”。

**R1：把性能再往上推**
- **流程**：DeepSeek-V3 → 推理 SFT（冷启动）→ RL（GRPO）→ SFT / RLHF。
- **和 R1-Zero 的关键区别**：SFT 初始化；给 CoT 加语言一致性奖励；第二阶段加入不可验证的奖励。
- **SFT 初始化**：先用普通的长 CoT 数据，可能再加一些验证步骤（论文写得比较含糊）。声称的好处是可读性，但数据来源不太清楚。
- **少量 SFT 就能“启动”推理**：讲座举的例子是 s1，用 1k 道数学和科学题配上 Gemini / R1 生成的长 CoT（参见 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 3.4）。
- **RL 阶段**：基本和 R1-Zero 一样。值得注意的是语言切换：RL 似乎会自然导致 CoT 里多种语言混杂，所以额外加了语言一致性奖励（CoT 中目标语言词的比例）。
- **SFT / RLHF**：常规的后训练放在推理 RL **之后**。
  - SFT 训 2 个 epoch：推理数据 60 万条，包括“写出 X 的证明”这类不可验证的任务，用 V3 当评判；非推理数据 20 万条，来自 V3 的 SFT 数据。
  - RLHF 阶段：推理部分沿用 R1-Zero 式的 RL；不可验证的任务沿用 V3 的 RLHF 流程，**仍然用 GRPO**。
- **蒸馏**：用 R1 生成 80 万条 CoT，在 Qwen 2.5 等模型上做 SFT，原本不会推理的模型也学会了推理（参见 [pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 5.5）。
- **失败的尝试**（R1 论文专门有一节）：
  - **PRM**（过程奖励模型）：DeepSeekMath 时期大量用过程监督（PRM800K 一类数据），R1 里却没有了。论文说试过，但帮助不大。讲者的总结：结果奖励已经足够好，而且数据更容易规模化；
  - **MCTS**：在 token 级的搜索上效果不好。

### 8.2 Kimi K1.5

**为什么看它**：和 R1 同时发布，同样用 RL 超过了 o1；很多细节和 R1 互补。

**流程**：数据构建（按难度筛选）→ 长 CoT 的 SFT → RL（他们自己的策略梯度 loss）。

**数据整理与 SFT**：
- 常规的数学类数据整理，平衡各个主题；
- 排除选择题和判断题：容易蒙对，会产生“假阳性”奖励；
- 去掉不写推理也能在 8 次之内直接答对的题，只保留 best-of-8 仍做不对的。讲者的解释：RL 有一个额外的麻烦，题太难就拿不到奖励，没有奖励就没有信号，没有信号就学不到；所以要挑“合适”的题，这也省算力；
- SFT 的描述很少，只说是“prompt engineering”（讲者猜可能是蒸馏）。

**Kimi 的 RL 目标：DPO 式的推导**

Kimi 用参考答案 $y^*$ 判分，奖励记作 $r(x, y, y^*)$；回答由推理过程 $z$ 和最终答案 $y$ 组成。第 $i$ 轮迭代以上一轮的策略 $\pi_{\theta_i}$ 为参考：

$$\max_\theta\ \mathbb{E}_{(x, y^*) \sim \mathcal{D}}\Big[\mathbb{E}_{(y, z) \sim \pi_\theta}\big[r(x, y, y^*)\big] - \tau\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\theta_i}(\cdot \mid x)\big)\Big] \qquad (30)$$

**① 闭式解。** 式（30）和 [rlhf_to_dpo.md](rlhf_to_dpo.md) 式（7）形式相同（$\beta \to \tau$，$\pi_{\text{ref}} \to \pi_{\theta_i}$）。在非参数假设下，最优策略是（[rlhf_to_dpo.md](rlhf_to_dpo.md) 式（15））

$$\pi^*(y, z \mid x) = \frac{1}{Z}\, \pi_{\theta_i}(y, z \mid x) \exp\Big(\frac{r(x, y, y^*)}{\tau}\Big)$$

**② 反解奖励。** 取对数、移项（同 [rlhf_to_dpo.md](rlhf_to_dpo.md) 式（19））：

$$r(x, y, y^*) - \tau \log Z = \tau \log \frac{\pi^*(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}$$

**③ 用平方损失逼近这个等式**（讲座：“use squared loss as a surrogate”），样本来自 $\pi_{\theta_i}$：

$$L(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}}\Bigg[\mathbb{E}_{(y, z) \sim \pi_{\theta_i}}\Bigg[\Big(r(x, y, y^*) - \tau \log Z - \tau \log \frac{\pi_\theta(y, z \mid x)}{\pi_{\theta_i}(y, z \mid x)}\Big)^2\Bigg]\Bigg] \qquad (31)$$

**④ 近似 $\tau \log Z$，求梯度。** $\tau \log Z$ 和 DPO 里的 $Z(x)$ 一样算不出来，Kimi 用同一道题 $k$ 个样本的平均奖励 $\bar{r}$ 来近似。记 $\ell_j = \log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)}$，对平方项链式求导得 $-2\tau\big[(r_j - \bar{r})\nabla_\theta \ell_j - \tau\, \ell_j \nabla_\theta \ell_j\big]$；而 $\nabla_\theta \ell_j = \nabla_\theta \log \pi_\theta(y_j, z_j \mid x)$，$\ell_j \nabla_\theta \ell_j = \frac{1}{2}\nabla_\theta \ell_j^2$。取负梯度并除以常数 $2\tau$，更新方向是

$$\frac{1}{k}\sum_{j=1}^{k}\Big[\big(r(x, y_j, y^*) - \bar{r}\big)\, \nabla_\theta \log \pi_\theta(y_j, z_j \mid x) - \frac{\tau}{2}\, \nabla_\theta \Big(\log \frac{\pi_\theta(y_j, z_j \mid x)}{\pi_{\theta_i}(y_j, z_j \mid x)}\Big)^2\Big] \qquad (32)$$

- 第一项就是**以组平均奖励为 baseline 的策略梯度**（3.3）；第二项是把策略拴在上一轮附近的平方正则，作用类似 GRPO 的 KL 项。讲座的概括是 “baselined policy gradient w/ regularization”。讲者的评价：从 DPO 式的推导出发，绕了一圈“重新发明”了组均值 baseline。
- 这里没有除以 std，也没有按长度归一化。讲座：“Kimi 的目标没有 GRPO 那样的长度偏差问题。”

**长度控制**

Kimi 还想进一步压缩 CoT，于是加了一个启发式的长度奖励。对同一道题的 $k$ 个回答，记其中最短、最长的长度为 $\text{min\_len}$、$\text{max\_len}$：

$$\lambda_i = 0.5 - \frac{\mathrm{len}(i) - \text{min\_len}}{\text{max\_len} - \text{min\_len}}, \qquad \text{len\_reward}(i) = \begin{cases} \lambda_i & \text{答对} \\ \min(0, \lambda_i) & \text{答错} \end{cases} \qquad (33)$$

- 讲座的读法：$\lambda \in [-0.5, 0.5]$，组内越长越负；鼓励答对的回答变短；鼓励答错的回答短于组内长度范围的中点（比中点长才受罚）。这个奖励会影响性能，所以只在训练后期才打开。讲者的评价："这个奖励出奇地复杂。"
- 例：某道题的回答长度在 1000–3000 token 之间。答对、长 1500：$\lambda = 0.5 - 500/2000 = 0.25$；答对、长 2800：$\lambda = -0.4$；答错、长 1500：$\min(0, 0.25) = 0$；答错、长 2800：$-0.4$。

**其他细节**：
- **课程学习**：给题目标注难度，从易到难；按 $(1 - \text{成功率})$ 的比例采样题目，避免反复练已经会的题。
- **奖励**：
  - 代码题：用已有的标准解生成新的测试用例；
  - 数学题：用 80 万条样本训练一个 CoT 奖励模型来判断答案是否等价。原因见 2.2 末尾：严格比对会冤枉思路正确的回答。
- **RL 基础设施**：讲座强调系统效率非常重要。RL 难以高效的原因有三个：
  - on-policy 意味着每轮都要做 rollout，也就是很慢的推理；
  - 训练和 rollout 之间切换，往往要换框架；
  - 长 CoT 让同一个 batch 里的长度很不均匀。
- 讲座还展示了 Kimi 的扩展结果（小模型只在数学数据上训练），以及和 expert iteration 的对比：讲座的问题是"能不能不要 RL 式的负梯度，只从正确样本学？"。这和作业的 `think_about_rft` 直接相关，结论请看讲座那一页的图。

### 8.3 Qwen 3

- 讲座：比 o1 和 R1 都强（当然发布更晚），有意思的是扩展和数据方面的结果。
- **整体流程**：RLHF 放在推理 RL **之后**（和 R1 一样），蒸馏放在最后（小模型从旗舰模型蒸馏）。
- **SFT + 推理 RL**，套路和前面一样：
  - 按难度筛选（best-of-n，和 Kimi 一样）；
  - 去掉不写 CoT 也能做对的题；
  - 去掉和验证集太像的题；
  - 人工筛选 CoT 的质量，区分"猜对的"和"真的做对的"；
  - RL 用 GRPO，**只用了 3995 道题**。讲者认为这是 Qwen 3 最值得注意的一点。
- **思维模式融合**（thinking mode fusion），用来控制 CoT 的长度：
  - 把思考和非思考的数据混在一起训练，用标签区分；
  - 用一个特殊字符串提前终止思考（思考预算）。
  - 讲者觉得意外的是：减小思考预算时，性能平滑下降；即使思考到一半被截断，模型也能给出相当合理的回答。
- **各阶段的组合**：通用 RLHF 之后，数学/STEM 能力会轻微下降。

### 8.4 智能体 RL：Qwen3-Coder-Next

- 基于 Qwen3-Next，专门为智能体能力做了后训练。讲者：智能体的后训练和前面讲的并没有本质区别。
- **Mid-training 数据**：
  - GitHub 仓库级的长上下文数据（把文件拼接起来），6000 亿 token；
  - pull request，配上检索到的仓库状态；
  - Common Crawl 中文本和代码混合的文档，用 LLM 解析 HTML；
  - 合成数据：让 LM 针对编程相关的网页出问答；
  - 在各种环境里运行编程智能体得到的轨迹；
  - 指令遵循和填中间（fill-in-the-middle）数据。
- **专家模型**：从 mid-train 后的 Qwen3-Next 分别训练 Web 开发、UX、单轮代码问答、SWE 等专家，再蒸馏回一个模型（Qwen3-Coder-Next）。
  - Web 开发专家：在通过检查（VLM + 智能体操作）的"有效网页代码"上做 SFT；
  - UX 专家：在多种工具调用格式上训练；
  - 单轮问答：标准的单轮代码生成，主要靠加数据。
- **环境构建**：自动构建 SWE-bench 风格的环境，约 80 万个任务，然后在这些环境里做智能体 RL。
- **奖励稳健性**：git log 的例子就来自这里（2.2 末尾）。

---

## 9. PPO、GRPO、DPO 对比

| | PPO（经典 RLHF） | GRPO（RLVR） | DPO |
|---|---|---|---|
| 奖励来源 | 奖励模型 | 判分程序（也可以用奖励模型） | 偏好对，隐式奖励 |
| 训练中是否生成回答 | 是 | 是，每题 $G$ 个 | 否，只用固定数据 |
| advantage / 权重 | 价值模型 + GAE，逐 token | 组内均值（和标准差），每个回答一个 | $\sigma$（隐式奖励差），每对一个 |
| 训练时的模型 | 策略、参考、奖励、价值 | 策略（+ 可选的参考） | 策略、参考 |
| KL | 逐 token 加进奖励，式 (19) | 加进目标，用 $k_3$ 估计（式 (23)）；常被去掉 | 隐含在 $\beta$ 和 $\pi_{\text{ref}}$ 中 |
| 信用分配 | token 级（取决于价值模型准不准） | 序列级 | 序列级 |
| 主要开销 | 4 个模型 + 在线生成 | 每题 $G$ 次生成 | 和 SFT 相近 |

- 三者的梯度都是"加权的 $\nabla_\theta \log \pi_\theta$"（第 6 节）。区别在于**数据从哪来**（自己现场采样还是固定数据集）和**权重是什么**（价值模型、组内比较还是隐式奖励差）。
- GRPO 能丢掉价值模型，靠的是 RLVR 的设定：奖励只在结尾出现、稀疏、0/1，价值模型很难提供可靠的逐 token 信息；同时每道题能便宜地采多个回答。奖励稠密、回合很长、需要逐步信用分配的任务，价值模型仍然有用。

---

## 10. 局限

- **一切取决于奖励**：RLVR 只和奖励一样稳健（2.2 末尾）。判分有漏洞会被利用；判分太严会冤枉正确的思路；只看结果不看过程，答案对不代表推理对。
- **稀疏奖励**：只有采样到正确回答才有正向信号，全对或全错的组没有梯度。讲者的说法是"题太难就没有奖励，没有奖励就没有信号，没有信号就学不到"。所以各家都做难度筛选和课程学习（8.2、8.3），也常先做 SFT，让模型离目标足够近、能开始拿到奖励。
- **只能强化采样得到的行为**：base model 从来做不对的题，RL 学不到，效果强烈依赖 base model（[pretrain_midtrain_sft_rl.md](pretrain_midtrain_sft_rl.md) 4.10、5.5）。
- **序列级信用分配**：同一条回答的所有 token 共享一个 advantage，需要大量样本把无关的 token "平均掉"。过程奖励模型试图解决这个问题，但在 R1 中没有成功（8.1）。
- **GRPO 的归一化不是从推导来的**：除以 std、按长度归一化都会改变各题、各回答的相对权重，梯度不再无偏（第 7 节）。讲座的原话是 "GRPO is simple (but with some flaws)"。
- **系统开销和不稳定**：on-policy 每轮都要生成，训练和推理要来回切换，长 CoT 让 batch 很不均匀（8.2）；结果对实现细节敏感，不同随机种子差异明显。handout 2.1 节说得很直接：RL 又慢又不稳定，不同随机种子之间方差很大，看似很小的实现细节影响很大。

---

## 11. 与作业 5 的对应

handout 是 `cs336_spring2026_assignment5_alignment.pdf`（Reasoning RL，39 页）。

**设置**（handout 2.2、3、4.3、6.4 节）
- **模型和数据**：OLMo-2-0425-1B base（预训练 + mid-training 共约 4T token）；GSM8K，训练用 6400 道，验证至少 1024 道。
- **R1-Zero 风格**：不做 SFT，直接从 base model 开始 RL。主要用 `r1_zero` prompt：推理写在 `<think>` 里，答案写在 `<answer>` 里，生成到 `</answer>` 停止。
- **奖励**：0/1，总奖励就是答案奖励；格式奖励只用于记录（handout 3.3 节）。这和 2.2 中的 R1-Zero 不同，作业不奖励格式。
- **建议设置**：
  - 200 个 rollout 步，每步 32 道题 × $G = 8$ = 256 条回答；
  - 学习率 $10^{-5}$；采样温度 1.0，最长 512 token；
  - on-policy 时每批 rollout 只做 1 次 optimizer 更新；
  - 主要实验跑 4 个随机种子，目标是验证集准确率平均不低于 25%。
- **Off-policy**（handout 6.4 节）：同一批 256 条回答做 32 次 optimizer 更新。token 级裁剪取 $\varepsilon = 0.2$，GSPO 取 $\varepsilon = 3 \times 10^{-4}$。
- **整份 handout 没有 KL 项，也没有参考模型**：作业的 GRPO 相当于式 (22) 取 $\beta = 0$，5.4 的 $k_3$ 和 5.7 的外层迭代都用不上。

**公式对应**（handout 的节号和式号）：

| 本文 | handout |
|---|---|
| 式 (5)：RL 目标 | 4 节，式 (1)、(7)（记号对照见 1.1 末尾） |
| 式 (7)–(9)：策略梯度及其样本估计 | 4.1.4 节，式 (9)–(14) |
| 式 (10)、(11)：baseline | 4.1.5 节，式 (15)–(17) |
| 式 (21)：组均值与系数 $\frac{G-1}{G}$ | 4.1.5 节，式 (20)–(24) |
| 式 (20)：除以 std | 4.1.6 节，式 (25)；std 的定义见式 (30) |
| 式 (22) 中的 $\frac{1}{\lvert y_i \rvert}$ | 4.1.7 节，式 (26)、(27) |
| 5.7 算法（on-policy，无 KL） | 4.1.8 节 Algorithm 1，式 (28)–(31)；4.2.3 节的目标式 (32) |
| 7.2 Dr. GRPO | 5.1 节，式 (33) |
| 7.3 RFT | 5.2 节，式 (34)–(36) |
| 7.3 MaxRL；按难度加权的目标 | 5.3 节，式 (37)–(43) |
| 4.1 重要性采样；序列比值 = token 比值的连乘 | 6.1 节，式 (44)–(47) |
| 4.2 token 级比值及其对应的目标 | 6.2.1 节，式 (48)–(55) |
| 4.3 裁剪的分情况分析 | 6.2.2 节，式 (56)–(60)；式 (61) 是 CISPO 式的写法 |
| 7.3 GSPO | 6.3 节，式 (62)–(65) |

**书面题**（本文不写答案，也不预测实验结果）：
- `baseline_calcs`（4.1.5）：两个动作的策略、奖励为 $\mathbb{1}\{A = 1\}$，推导不加 baseline 和加常数 baseline 时估计量的方差，并比较 $b = p$ 的情形。3.2、3.3 的玩具例子可以当热身，但本文没有算方差。
- `think_about_length_normalization`（5.1）：按回答长度归一化 vs 统一除以一个常数。
- `think_about_rft`（5.2）：二值奖励下，常数归一化的 RFT 和 on-policy Dr. GRPO 的期望、方差，以及各自适合什么时候。
- `derive_difficulty_reweightings`（5.3）：Dr. GRPO、GRPO（除以 std）、MaxRL（除以均值）分别等价于用什么权重 $w(x)$ 去优化 $J_{\theta, w}$。
- `think_about_advantage_normalization`（5.3）：除以 std、除以均值、不归一化，各自的利弊和适用场景。
- `derive_surrogate_objectives`（6.2.1）：handout 式 (55) 那个"成对"的重要性加权估计量，在优化什么替代目标。
- `think_about_importance_reweighting`（6.3）：不加权、token 级裁剪、序列级（几何平均）裁剪，在偏差-方差上各处在什么位置。

**代码题和本文概念的对应**（实现留给自己）：
- `compute_group_normalized_rewards_*`（grpo / drgrpo / maxrl）：5.2 的组内归一化，7.2、7.3 的变体；
- `compute_policy_gradient_loss_*`（on-policy / off-policy / gspo）：3.1 的替代 loss，4.3 的裁剪，7.3 的 GSPO；
- `aggregate_loss_across_microbatch_*`（sequence / constant）：式 (22) 的 $\frac{1}{\lvert y_i \rvert}$，以及 7.2 的常数 $Z$；
- `grpo_train_step_*`：5.7 的一轮更新；
- `try_your_own`（handout 第 7 节）：自己设计一个策略梯度估计器，第 7 节的各种变体可以当参照。

---

## 12. 自测问题

- 3.2 的例子里把 baseline 换成 $b = 0.5$：三种采样结果下的梯度估计各是多少？它们的期望还等于 $[0.16, -0.10, -0.06]$ 吗？
- PPO-Clip，$\varepsilon = 0.2$：$A = -2$、$\rho = 0.75$ 时，$\min$ 取哪一项？这个 token 有没有梯度？$A = +2$、$\rho = 1.25$ 呢？
- $G = 4$，$r = [1, 0, 0, 0]$：按式 (20)（std 除以 $G$）每个回答的 advantage 是多少？只减均值的、leave-one-out 的又各是多少？用它验证式 (21)。
- handout 式 (58) 把裁剪写成按 $A$ 的符号分情况的 $\min$ / $\max$。验证它和式 (15)、4.3 的表是同一件事。
- $\pi_\theta = \pi_{\text{ref}}$ 时，式 (23) 的 $k_3$ 是多少？式 (25) 中来自 KL 的那部分梯度系数是多少？
- 讲座说"在 online 情形下，GRPO 就是用组内归一化奖励做的策略梯度"。从式 (22) 出发，需要哪些条件才能得到这个结论？
- R1-Zero 只用答案奖励和格式奖励。去掉格式奖励可能出什么问题？只留格式奖励呢？
- Kimi 的式 (32) 在 $\theta = \theta_i$ 处，第二项的梯度是多少？这时式 (32) 和"减组均值的 REINFORCE"是什么关系？
- Kimi 的长度奖励（式 (33)）：一组回答长度完全相同时会出什么问题？答错的回答为什么用 $\min(0, \lambda_i)$ 而不是 $\lambda_i$？
- GRPO 中全对或全错的组没有梯度；Kimi 按 $(1 - \text{成功率})$ 采样题目。两种做法针对的是同一个问题吗？
- RLHF 中的 PPO 用价值模型提供逐 token 的 advantage，GRPO 在 RLVR 里却可以不要。什么样的任务里，价值模型仍然值得它的成本？
- 按答案正确性给奖励时，"答案对"一定意味着"推理对"吗？举一个 GSM8K 上可能出现的反例。

---

## 参考

- CS336 Spring 2026, Lecture 16: Post-training 2 — Reinforcement Learning from Verifiable Rewards (Tatsu Hashimoto)。
- CS336 Spring 2026, Assignment 5 handout（Reasoning RL）。
- Williams, 1992. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*（REINFORCE）。
- Sutton & Barto, 2018. *Reinforcement Learning: An Introduction*（baseline）。
- Schulman et al., 2015. *Trust Region Policy Optimization*（TRPO）。
- Schulman et al., 2016. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*（GAE）。
- Schulman et al., 2017. *Proximal Policy Optimization Algorithms.*
- Schulman, 2020. *Approximating KL Divergence*（博客，$k_1, k_2, k_3$ 估计量）。
- Zheng et al., 2023. *Secrets of RLHF in Large Language Models Part I: PPO.*
- Dubois et al., 2023. *AlpacaFarm: A Simulation Framework for Methods that Learn from Human Feedback.*
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback*（InstructGPT）。
- Lambert et al., 2024. *TÜLU 3: Pushing Frontiers in Open Language Model Post-Training*（RLVR 一词）。
- Shao et al., 2024. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*（GRPO）。
- DeepSeek-AI, 2025. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.*
- Kimi Team, 2025. *Kimi k1.5: Scaling Reinforcement Learning with LLMs.*
- Qwen Team, 2025. *Qwen3 Technical Report.*
- Qwen Team. *Qwen3-Coder-Next* 技术报告（讲座的智能体 RL 案例）。
- Liu et al., 2025. *Understanding R1-Zero-Like Training: A Critical Perspective*（Dr. GRPO）。
- Ahmadian et al., 2024. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*（RLOO）。
- Yu et al., 2025. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.*
- Zheng et al., 2025. *Group Sequence Policy Optimization*（GSPO）。
- MiniMax, 2025. *MiniMax-M1*（CISPO）。
- Tajwar et al., 2026. *Maximum Likelihood Reinforcement Learning*（MaxRL）。
- Muennighoff et al., 2025. *s1: Simple test-time scaling.*
- Lightman et al., 2023. *Let's Verify Step by Step*（PRM800K）。
- Yue et al., 2025. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*
