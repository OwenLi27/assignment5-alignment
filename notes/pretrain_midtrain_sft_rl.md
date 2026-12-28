# 预训练、Mid-training、SFT、RL：细节与横向对比

## 0. 核心观点

- 预训练决定模型"会什么"（知识、能力、各种行为模式）；后训练主要决定它"以什么方式把会的东西拿出来"。
- 预训练、mid-training、SFT 用的是**同一种更新**：next-token 交叉熵（最大似然）+ 反向传播 + AdamW。区别只在数据和"量"（规模、学习率、步数）。
- RL 改变的是**目标本身**：训练数据来自模型自己的采样，每条样本按奖励加权，权重可正可负。

---

## 1. 预训练（Pre-training）

- **目标**：$\mathcal{L} = -\sum_t \log p_\theta(x_t \mid x_{<t})$。文档里所有 token 都算 loss。
- **数据**：海量网页文本，经过过滤、去重、质量筛选（例如 DCLM-Baseline）。
- **规模**：万亿 token 级。作业用的 OLMo-2-0425-1B 预训练加 mid-training 共约 4T token，约为参数量的 4000 倍。
- **学习率**：较大（7B 级模型常见约 3e-4），warmup 后长时间训练，再按 cosine 或 WSD 衰减。
- **学到什么**：语法、事实知识、推理能力，以及大量不同的"子分布/人格"（问答、对话、教程……）。
- **局限**：base model 不知道该进入"助手模式"。给它一个问题，它可能续写出更多问题。

## 2. Mid-training

- **目标**：同预训练，通常所有 token 都算 loss。
- **数据**：更高质量、更聚焦的混合数据，比如数学、代码、指令类数据、STEM 论文、合成数据；同时混入一部分通用预训练数据，防止遗忘。
  - 例：OLMo 2 的 Dolmino-mix-1124 约 50% DCLM + 50% 指令遵循/数学/代码/STEM 论文/wiki。
- **规模**：百亿—千亿 token 级。
- **学习率**：处在退火阶段，从预训练学习率衰减到接近 0。
- 有时还包括长上下文扩展。
- **作用**：用预训练的规模把目标领域的能力和行为写进模型，后训练只需要"抽取"。也正因如此，mid-training 和 SFT 的边界越来越模糊。

---

## 3. SFT（Supervised Fine-Tuning，监督微调）

### 3.1 机制

- **Teacher forcing**：把"问题 + 标准答案"整段输入，一次前向就得到每个位置对下一个 token 的预测，再和标准答案里真实的下一个 token 算交叉熵。训练时模型**不生成**，每个位置看到的都是标准答案的前缀。
- **Loss mask**：通常只对回答部分算 loss，学的是 $p(y \mid x)$（给定问题 $x$ 生成答案 $y$），不学怎么生成问题：

  $$\mathcal{L}_{\text{SFT}} = -\sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

  只对回答 $y$ 的 token 求和，问题 $x$ 只作为条件。
- 数据是"指令 + 回答"格式时，也叫 **instruction tuning（指令微调）**。
- **学习率**：小（7B 级模型常见约 1e-5），通常训几个 epoch。
- **规模**：千—百万条样本。
- 机制和预训练一样，效果却不同：数据少、步数少、学习率小，参数只能小幅移动，所以主要学到的是"怎么回答"（格式、风格、行为），很难写入新知识。

### 3.2 变体

机制不变、只改细节的：
- **哪些 token 算 loss**：只算回答（主流）；问题也算；多轮对话中所有助手回复都算，或只算最后一轮。
- **怎么加权**：按 token 平均还是按样本平均；按样本质量加权。
- **更新哪些参数**：全参数，或 LoRA 这类只训练少量新增参数的方法（loss 不变）。
- **数据从哪来**：人写的；强模型生成的（蒸馏）；模型自己采样再按正确性筛选的（rejection fine-tuning / expert iteration）。

真正改了机制的：
- **软标签蒸馏**：每个位置的目标是老师模型的完整概率分布（用 KL 匹配），而不是那一个正确 token。
- **On-policy 蒸馏**（如 GKD、Qwen3 的小模型训练）：学生自己生成回答，老师对每个 token 给出分布作为目标。数据来自模型自己（像 RL），信号是逐 token 的（像 SFT），介于两者之间。
- **Unlikelihood training**：加入负例，压低坏 token 的概率。实际很少用。

### 3.3 SFT 数据的三条经验（讲座 "Putting it together — SFT Data"）

**① SFT 最适合"抽取"预训练已有的行为，而不是"添加"新东西**
- LIMA 的 *Superficial Alignment Hypothesis*：知识和能力几乎都来自预训练，对齐只是教模型用哪种格式和用户交互。
- 用 ChatGPT 的输出微调开源模型：语气和格式学得很像，但在模仿数据没覆盖到的任务上，能力差距几乎没缩小（Gudibande et al., 2023）。学到的是风格，不是能力。

**② 加入（事实正确的！）数据也可能有害**
- 一个样本可以教两样东西：(a) 知识——"这个问题的答案是 $y$"；(b) 行为——"碰到这类问题，就给出具体、自信、带细节的回答"。
- 模型本来就知道 $y$：(a)(b) 一致，学会"把知道的说出来"。
- 模型不知道 $y$：少量样本很难把 (a) 写进参数，降低 loss 最省力的办法是学 (b)，也就是不知道也编一个像样的答案。这就是**幻觉**。
- 例：训练回答里引用了一篇论文。模型没见过它，学到的就是"在这放引用的位置生成一个长得像引用的字符串"。
- 证据：Schulman (2023)：示范者比模型知道得多时，行为克隆等于在教模型猜；Gekhman et al. (2024)：含新知识的样本学得明显更慢，一旦被拟合，幻觉倾向近似线性上升。
- 结论：好数据不仅要"对世界正确"，还要**和模型自身的知识一致**。

**③ 少量"对的"数据作用很大，但长尾需要更多数据**
- LIMA：1k 条精选样本就能得到不错的对话模型；再加 30 条多轮对话样本，多轮能力大幅提升。
- 安全：在指令数据里混入约 3%（几百条）安全示范，安全性显著提升；加太多会过度拒绝无害请求（Bianchi et al., 2023, *Safety-Tuned LLaMAs*）。
- 长尾：特定格式约束、小语种、专业领域、复杂推理、工具调用、安全边界情况……每类都需要覆盖。"更多数据"主要指**覆盖面更广**：LIMA 的消融显示，单纯堆同一来源的数据并不提升效果。

### 3.4 用强模型的推理链做 SFT

- 推理链里大部分是**技能/套路**（拆解问题、套用定理、检查、回溯），新事实很少。所以"幻觉"表现为**学会了推理的样子，却没学会推理本身**：
  - 写"让我验证一下……，正确"，其实没有真的验证；
  - 照搬"化简得……""由 XX 定理可知……"的句式，但这一步做不出来，给出看似合理的错误结果；
  - 学会 "Wait, let me reconsider" 之类的口头禅，回溯却没有真的纠正错误。
- **为什么"样子"学得会**：loss 对所有回答 token 取平均，绝大多数 token 只负责"样子"，决定对错的关键 token 很少。学好"样子"，平均 loss 就已经很低。
- **危害不只是正确性没保障**：显得很有把握的表达和真实正确性脱钩，错误答案看起来和正确答案一样可信，更难被发现。
- **抽取还是添加，取决于（数据，模型）的组合**，关键在每一步是否在模型够得着的范围内：
  - 抽取：LIMO、s1 只用约 1k 条强模型推理链，就让 32B 模型的数学推理大幅提升（知识预训练时已有，示范只提供思考模板）。
  - 添加：Li et al. (2025, *Small Models Struggle to Learn from Strong Reasoners*)：3B 及以下的小模型从强模型长 CoT 里获益不稳定，更短、更简单的推理链反而更好。
  - 数据量足够大时（如 R1 蒸馏 1.5B 模型用了约 80 万条），SFT 接近继续预训练，可以真正"添加"。
- **判断方法**：让 base model 对同一道题多次采样。能做对，说明能力已在模型里（抽取）；从来做不对，就是添加。

---

## 4. RL（强化学习）

### 4.1 背景：什么是强化学习

- **基本框架**：智能体（agent）在环境中采取动作，环境给出奖励；目标是学到一个策略，让累计奖励最大。
- **和监督学习的区别**：监督学习给出"输入 + 正确输出"，模型去模仿；RL 没有"正确动作"的标签，只有对结果好坏的评价，模型只能靠试错，自己发现哪些行为能拿到奖励。
- **三个核心难点**：
  - **探索与利用**：模型只能从自己尝试过的行为中学习。只重复已知的好行为，可能错过更好的；尝试太多新行为，又会浪费采样。
  - **信用分配**：奖励往往在很多步之后才出现，需要弄清是哪些动作带来了好结果。
  - **数据随策略变化**：训练数据由当前策略产生，策略一变，数据分布也跟着变。
- **两大类方法**：
  - **基于价值**（value-based）：学习"某个状态或动作有多好"的估计，再据此选动作，例如玩 Atari 游戏的 DQN。
  - **基于策略**（policy-based）：直接对策略参数做梯度上升，例如 REINFORCE、PPO。**Actor-critic** 结合两者：用一个价值模型（critic）估计状态价值作为 baseline，目的是降低策略梯度的方差。PPO 就属于这一类。
  - LLM 基本都用策略梯度类方法：语言模型本身就是一个现成的随机策略（每一步输出词表上的概率分布），可以直接对它求梯度。
- **经典成就**：Atari 游戏（DQN）、围棋（AlphaGo）、机器人控制。
- **LLM 上的 RL 有什么特别**：
  - "环境"很简单：状态转移是确定的（新状态 = 旧前缀 + 新 token），没有外部世界。
  - 奖励通常只在回答结束时给一次，稀疏，且只看结果。
  - 起点很强：从预训练模型出发，而不是从随机策略出发，探索不是从零开始。这也是 RL 很大程度上在"抽取"能力的原因。
  - 主要成本在生成（采样），而不在梯度更新。
- **发展脉络**：
  - 2017：Christiano et al. 用人类的偏好比较训练 RL 智能体；
  - 2022：InstructGPT / ChatGPT 用 RLHF 把 base model 变成助手；
  - 2024–2025：OpenAI o1、DeepSeek-R1 用可验证奖励（RLVR）训练推理能力。R1-Zero 表明，不做 SFT，直接在 base model 上做 RL，也能学出长链推理。

### 4.2 LLM 中的 RL 设定

| LM 术语 | RL 术语 |
|---|---|
| 语言模型 $\pi_\theta$ | 策略（policy） |
| 当前前缀 | 状态（state） |
| 下一个 token | 动作（action） |
| 一条完整回答 | 一个回合（trajectory / rollout） |

- **奖励**：回答结束后给一个标量 $r(y \mid x)$（作业里答案正确为 1，否则为 0）。
- **目标**：

  $$J(\theta) = \mathbb{E}_{x \sim \rho}\, \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \big[ r(y \mid x) \big]$$

- **难点**：没有逐 token 的标准答案，只有对整条回答的一个分数；$y$ 是离散采样的，判分函数也不可导，所以不能直接对奖励反向传播。

**RL 的目标：优化，而不是模仿**

讲座把它写作 "Optimization (RLHF)"：找到 $\hat{p}(y \mid x)$，使得 $\max_p \mathbb{E}_p[R(y, x)]$。这是 RL 的通用目标，并不关心奖励从哪来：
- $R$ 是用人类偏好训练出的奖励模型 → RLHF；
- $R$ 是判分规则（比对答案）→ RLVR。作业 5 handout 的公式 (1) 和上面的 $J(\theta)$ 完全相同，只是 $r$ 是 0/1 判分；
- 实际做 RLHF 时还会加 KL 约束：$\max_p \mathbb{E}_p[R(y, x)] - \beta\, \mathrm{KL}(p \,\|\, p_{\text{ref}})$。讲座这页省略了这一项。

讲座的两个要点：
1. **"Maximize some reward function that we can measure"**：不需要示范答案 $y^*$，只要能给输出打分。打分（人做比较、程序判卷）通常比写出标准答案容易得多。
2. **"LMs are policies, not a model of some distribution"**：
   - SFT / 预训练：让 $\hat{p}(y \mid x)$ 拟合参考分布 $p^*(y \mid x)$。最大似然等价于最小化 $\mathrm{KL}(p^* \,\|\, p_\theta)$，模型要尽量覆盖参考分布里的所有可能。
   - RL：没有要拟合的目标分布，模型被当成"决策者"，选择能拿高奖励的输出。只最大化奖励的话，最优解会把概率全部集中到奖励最高的回答上，多样性下降。这也是 RLHF 要加 KL 约束的原因之一（另一个原因是防止钻奖励模型的空子）。

| | 模仿（SFT） | 优化（RL / RLHF） |
|---|---|---|
| 目标 | $\hat{p}(y \mid x) \approx p^*(y \mid x)$ | $\max_p \mathbb{E}_p[R(y, x)]$ |
| 需要什么 | 参考分布的样本（示范答案） | 一个能打分的奖励函数 |
| LM 的角色 | 分布的模型 | 策略（决策者） |

### 4.3 训练数据长什么样

- **数据集里只有"题目 + 判分依据"，没有要模仿的回答**：
  - RLVR（作业 5）：GSM8K 的题目 + 标准答案。数据集里答案的格式是 `{rationale} #### {answer}`，只取 `####` 后面的答案交给判分函数；解题过程（rationale）不作为训练目标。如果做 SFT，这段解题过程恰恰是要模仿的内容。
  - RLHF：只需要 prompt，奖励由奖励模型给出（奖励模型另外用人类偏好对训练）。
- **真正用于更新的样本是训练中现场生成的**：每道题采样 $G$ 个回答（rollout）。作业默认 $G = 8$，一批 256 条回答，即 32 道题 × 8 个回答。每条样本包含：
  - prompt 和模型生成的回答 token；
  - 奖励（答对为 1，答错为 0）；
  - advantage（组内比较后的权重）；
  - off-policy 时，还有生成时旧策略的 log-prob。
- **例子**：某道题 8 个回答的奖励是 $r = [1, 0, 0, 1, 0, 0, 0, 1]$，组均值 $\mu = 0.375$。答对的 3 条 advantage 为正，概率被推高；答错的 5 条 advantage 为负，概率被压低。
- **数据的特点**：
  - 由当前模型产生，分布随训练变化：模型变强，答对的比例就变高。
  - 奖励稀疏：只有采样到正确回答，才有正向信号；模型从来答不对的题，没有东西可以强化。handout 提到，训练初期奖励可能接近 0，要过几步才会采样到正确回答。
  - 题目难度要落在模型"偶尔能做对"的区间：在 GRPO 中，一组回答全对或全错时，组内奖励相同，advantage 全为 0，这道题不提供学习信号。
  - 采样温度设为 1.0（作业设置），保留多样性，方便探索。

### 4.4 策略梯度（REINFORCE）

$$
\begin{aligned}
\nabla_\theta J &= \sum_y \nabla_\theta \pi_\theta(y \mid x)\, r(y \mid x) \\
&= \sum_y \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x)\, r(y \mid x) \\
&= \mathbb{E}_{y \sim \pi_\theta}\big[ r(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x) \big]
\end{aligned}
$$

第二步用到 log-derivative trick：$\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$。其中 $\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$。

- 含义：从模型里采样回答，按奖励高低推高它们的 log-prob。需要可导的只有 $\log \pi_\theta$，奖励只充当权重。
- 实现上构造"替代 loss" $-r(y \mid x) \cdot \log \pi_\theta(y \mid x)$，它的梯度正好等于策略梯度。计算部分和 SFT 几乎一样（都是对回答 token 求 log-prob），但这个 loss 的**数值没有"越小越好"的含义**，监控训练要看奖励和准确率。

### 4.5 Baseline 与 Advantage

- 减去一个不依赖 $y$ 的 baseline $b$，梯度期望不变：

  $$\mathbb{E}_{y \sim \pi_\theta}\big[ b\, \nabla_\theta \log \pi_\theta(y \mid x) \big] = b \sum_y \nabla_\theta \pi_\theta(y \mid x) = b\, \nabla_\theta \sum_y \pi_\theta(y \mid x) = b\, \nabla_\theta 1 = 0$$

- **Advantage** $A = r - b$，意思是"比预期好多少"：$A > 0$ 的回答被推高，$A < 0$ 的被压低。
- 引入 baseline 是为了降低方差，但**方差并不保证下降，可能变小也可能变大**（作业 `baseline_calcs` 会推导）。
- **RL 天然聚焦关键决策**：不影响结果的"形式" token 在高分和低分回答里都会出现，一边被推高、一边被压低，期望上相互抵消；只有真正让结果变好的选择会被持续推高。对比 SFT：梯度被大量"形式" token 主导。

### 4.6 GRPO

- 每道题采样 $G$ 个回答，用组内平均奖励当 baseline，可再除以组内标准差：

  $$A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \varepsilon}$$

- 同一条回答的所有 token 共享同一个 $A_i$。
- 不需要 critic。PPO 用一个和策略模型差不多大的价值模型估计 baseline，既贵又难训。
- 直觉：组内均值约等于"当前模型做这道题的平均水平"，$A$ 衡量的是同一道题里这个回答比平时好多少。
- handout 中的细节：组均值包含样本自身，期望会差一个 $\frac{G-1}{G}$ 的系数；除以 std 之后，不再保持原目标的期望；原版 GRPO 还会对每条回答按长度取平均（sequence normalization）。
- 作业中的变体：
  - **Dr. GRPO**：去掉 std 归一化，loss 除以常数；
  - **MaxRL**：advantage 除以组均值；
  - **RFT**：只保留答对的样本，对它们做 SFT。

### 4.7 重要性采样与裁剪（off-policy）

- 生成很慢，所以常对同一批 rollout 做多步更新。从第二步起，样本来自旧策略 $\pi_{\text{old}}$，需要用比值 $\pi_\theta / \pi_{\text{old}}$ 修正。
- 序列级比值是 $|y|$ 个 token 比值的乘积，方差随长度指数增长。所以 PPO/GRPO 改用 **token 级比值**，并裁剪到 $[1-\varepsilon,\ 1+\varepsilon]$：
  - $A > 0$ 时，比值超过 $1+\varepsilon$ 后不再推高；
  - $A < 0$ 时，比值低于 $1-\varepsilon$ 后不再压低；
  - 效果是每批数据只允许策略挪动一小步。
- 每批只更新一次（on-policy）时，比值恒为 1，不需要修正。
- **GSPO**：使用序列级比值的几何平均（按长度开方），并在序列级裁剪。
- **CISPO**：只对比值做上界截断，被截断的 token 仍然有梯度。

### 4.8 奖励来源：RLHF、RLVR 与 DPO

**RLHF**（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）的经典三步（InstructGPT）：
1. **SFT**：用人写的示范回答微调 base model，得到一个**新的 checkpoint**，记作 SFT 模型 $\pi^{\text{SFT}}$。之后的步骤都从它出发，不再使用原始的 base model。
2. **训练奖励模型**：对同一个问题，用 SFT 模型生成几个回答，由人来比较哪个更好。用这些偏好数据训练奖励模型 $r_\phi$（reward model, RM），让人类更喜欢的回答 $y_w$ 得分高于不喜欢的 $y_l$（Bradley–Terry 模型）：

   $$\mathcal{L}_{\text{RM}} = -\log \sigma\big( r_\phi(x, y_w) - r_\phi(x, y_l) \big)$$

   - 奖励模型是**另一个独立的网络**：拿一份 SFT 模型，把最后输出词表概率的那一层换成只输出一个标量的输出头，再用偏好数据训练。
   - 注意区分另外两个也"输出一个数"的东西：RLVR 里的判分函数是程序，不是训练出来的网络；价值模型（critic）估计的是"预期能拿多少奖励"（用作 baseline），不是奖励本身。InstructGPT 不管策略多大，都用 6B 的 SFT 模型来初始化奖励模型。
   - 用 SFT 模型而不是 base model 生成候选回答，是因为第 3 步的策略从 SFT 模型出发，奖励模型需要学会给这类"助手式"回答打分；base model 的输出还不是这种形式。迭代式 RLHF（如 Llama 2）在后续轮次会改用最新的策略来生成候选。
3. **RL 优化**：策略 $\pi_\theta$ 从 SFT 模型初始化，用 PPO 最大化奖励，同时减去 KL 惩罚，防止策略离 SFT 模型太远。这里的参考模型 $\pi_{\text{ref}}$ 就是冻结不动的那份 SFT 模型：

   $$R(x, y) = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

各个模型之间的关系：

| 模型 | 从哪来 | RL 阶段是否更新 | 作用 |
|---|---|---|---|
| base model | 预训练 | — | 只作为第 1 步的起点 |
| SFT 模型 | base model + SFT | 否（冻结） | 第 2 步生成候选回答；第 3 步用来初始化策略，并充当参考模型 $\pi_{\text{ref}}$ |
| 奖励模型 $r_\phi$ | SFT 模型 + 标量输出头，用偏好数据训练 | 否（冻结） | 给策略生成的回答打分 |
| 策略 $\pi_\theta$ | 从 SFT 模型初始化 | 是 | 被优化的模型，也是最终交付的模型 |
| 价值模型（critic） | 从奖励模型初始化 | 是 | 估计 baseline，用来算 advantage |

为什么用"偏好"，而不是继续写示范：
- 比较比写容易；
- 能表达"有用、无害、诚实"这类难以写成判分程序的标准；
- 在模型自己的输出上训练，不会逼模型模仿它够不着的回答，还能压低坏回答的概率。

RLHF 的问题：
- 奖励模型不完美，策略会钻它的空子（reward hacking），常见表现是回答越来越长、越来越谄媚，所以必须加 KL 约束；
- 人工标注贵，标注者之间也常有分歧；
- PPO 版本要同时维护策略、参考、奖励、价值四个模型。
- 把人类反馈换成 AI 反馈，就是 RLAIF / Constitutional AI。

| | 奖励从哪来 | 是否在线采样 | 需要的模型 |
|---|---|---|---|
| RLHF（PPO） | 用人类偏好训练出的奖励模型 | 是 | 策略、参考、奖励、价值模型 |
| RLVR（作业 5） | 判分规则（比对答案、单元测试） | 是 | 只需要策略模型（GRPO 不需要 critic，作业的实现也没有参考模型） |
| DPO | 不单独训练奖励模型，直接用偏好对 | 否 | 策略、参考模型 |

- RLVR 的奖励可靠得多，不少工作直接去掉 KL；作业的 GRPO 没有参考模型或 KL 项。
- DPO 介于 SFT 和 RL 之间：使用固定的偏好对，同时推高好回答、压低差回答，并用参考模型约束。

### 4.9 模型如何调整和迭代

**一轮迭代**（作业的设置：训练在 GPU 0，vLLM 推理在 GPU 1）：
1. **同步权重**：把训练端的最新参数同步到推理引擎。
2. **采样（rollout）**：取 $B$ 道题，每题用温度 1.0 生成 $G$ 个回答。这是最耗时的一步。
3. **打分**：判分函数给每条回答 0/1 奖励。
4. **算 advantage**：在每道题的 $G$ 个回答内部做比较。
5. **更新参数**：计算这些回答 token 在当前模型下的 log-prob，按 advantage 加权后反向传播。一批数据放不进显存时，切成 microbatch 做梯度累积；裁剪梯度范数后，执行一次 optimizer step。
6. 回到第 1 步：
   - on-policy：每批 rollout 只更新一次；
   - off-policy：同一批 rollout 更新多次（作业中是 32 次），需要重要性加权和裁剪。

**参数层面发生了什么**：
- 对 advantage 为正的回答，提高其中每个 token "在那个前缀下被选中"的概率；在 softmax 下，其他 token 的概率相应降低。
- 对 advantage 为负的回答，降低相应的概率。
- 每一步只是小幅调整（学习率小、梯度裁剪，off-policy 时还有比值裁剪）。反复迭代后，概率逐渐集中到能拿到奖励的推理路径上。
- 这是一个自我强化的过程：模型越常答对，正样本就越多，这些路径被强化得也越多，因此不同随机种子的训练轨迹差异很大，handout 要求主要实验跑 4 个随机种子。

**训练中要看的指标**（作业要求记录）：
- 验证集奖励/准确率：这才是真正的目标；
- 训练奖励（总奖励、格式奖励）；
- token 熵、梯度范数、验证集平均回答长度；
- off-policy 时还有 clip fraction。

loss 的数值本身没有"越小越好"的含义，不能拿来判断训练进展。

### 4.10 效果：RL 训练后模型会怎样

**目标任务上明显提升**：
- InstructGPT：1.3B 的 RLHF 模型，回答比 175B 的 GPT-3 更受标注者偏好；真实性提高，有害输出减少。但在部分公开 NLP 基准上有退化（"alignment tax"），通过在 PPO 训练中混入预训练梯度来缓解。
- DeepSeek-R1-Zero：直接在 base model 上用规则奖励做 RL，AIME 2024 的 pass@1 从 15.6% 提升到 71.0%，推理中自发出现反思、验证等行为。但它可读性差、语言混杂，所以正式版 R1 先用少量冷启动 SFT 数据，再做 RL。
- 作业 5：在 GSM8K 上，要求 4 个随机种子平均的最终验证准确率不低于 25%。

**RL 是在"抽取"还是"添加"能力（仍有争议）**：
- Yue et al. (2025)：RLVR 显著提升 pass@1，但当 $k$ 很大时，base model 的 pass@k 反而更高。他们认为 RL 主要是把"偶尔能做对"变成"稳定做对"（让分布更尖锐），并没有扩展能力边界，同时输出多样性下降。
- ProRL (2025)：训练时间足够长、足够稳定的 RL，可以扩展能力边界。
- 和前文一致：RL 只能强化采样得到的行为，所以效果强烈依赖 base model。这也是作业选用训练了 4T token 的 OLMo-2-0425-1B 的原因。

**常见副作用与风险**：
- reward hacking：钻判分函数或奖励模型的空子；
- 其他任务退化（alignment tax、遗忘）；
- 慢且不稳定：handout 强调，RL 训练方差大，不同随机种子差异明显，实现上的小细节影响很大；
- 效果高度依赖模型、数据和 prompt 的组合，在一个组合上得到的结论不一定能迁移到别的组合。

---

## 5. 横向对比

### 5.1 更新机制

| | 预训练 | Mid-training | SFT | RL（PPO/GRPO 等） |
|---|---|---|---|---|
| 目标 | next-token 交叉熵 | 同左 | 同左 | 最大化期望奖励（RLHF 常加 KL 约束；作业的 GRPO 不加） |
| 算 loss 的 token | 全部 | 通常全部 | 只算回答 | 只算模型自己生成的回答 |
| 训练文本由谁产生 | 真实语料 | 真实语料 | 数据集（人写或强模型生成） | 模型自己采样 |
| 训练时看到的前缀 | 真实文本 | 真实文本 | 标准答案的前缀（teacher forcing） | 自己生成的前缀（与推理时一致） |
| 监督信号 | 每个 token | 每个 token | 每个回答 token | 整条回答一个标量奖励 |
| 每条样本的权重 | 1 | 1 | 1 | advantage，可正可负 |
| 能否针对性压低坏输出 | 不能 | 不能 | 不能 | 能（advantage 为负时） |

### 5.2 数据、规模与超参

| | 预训练 | Mid-training | SFT | RL |
|---|---|---|---|---|
| 数据 | 海量网页等 | 更高质量的混合数据（数学/代码/指令类等）+ 部分通用数据 | 问答对 | 题目 + 奖励函数（回答由模型生成） |
| 规模 | 万亿 token | 百亿—千亿 token | 千—百万条样本 | 通常远小于预训练 |
| 学习率（7B 级常见量级） | ~3e-4 | 从预训练学习率退火到接近 0 | ~1e-5，训几个 epoch | ~1e-6（作业中 1B 模型的 GRPO 建议 1e-5） |

### 5.3 作用与风险

| | 预训练 | Mid-training | SFT | RL |
|---|---|---|---|---|
| 主要作用 | 知识、能力、大量行为模式 | 用预训练的规模写入目标领域能力 | 抽取行为：助手模式、格式、风格 | 在可评判的任务上提升正确率 |
| 能力上限 | — | — | 受示范数据限制 | 可以超过示范，前提是偶尔能采样到更好的回答 |
| 主要风险 | 算力成本最高 | 遗忘通用能力 | 数据超出模型能力时教会"装懂" | reward hacking、不稳定、不同随机种子间方差大 |

### 5.4 梯度形式对比

| 阶段 | 公式 | 说明 |
|---|---|---|
| 预训练 / mid-training | $\mathcal{L} = -\sum_t \log p_\theta(x_t \mid x_{<t})$ | 所有 token |
| SFT | $\mathcal{L} = -\sum_{t=1}^{\lvert y \rvert} \log p_\theta(y_t \mid x, y_{<t})$ | $y$ 来自数据，权重恒为 1 |
| RL（策略梯度） | $\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\big[ A \cdot \nabla_\theta \log \pi_\theta(y \mid x) \big]$ | $y$ 来自模型自己，$A$ 可正可负 |

计算形式上都是"加权的 $\nabla \log p$"，非常像；根本区别在于**数据从哪来**和**权重是什么**。

### 5.5 长推理能力从哪来

常见的简化说法是"长推理能力主要来自 RL，pre/mid-training 只是提供领域知识"。这两句都只对了一半。更准确的说法是：**pre/mid-training 决定模型"能不能"，也就是能力的上限和起点；RL 和蒸馏决定这些能力能不能被稳定地、长时间地用出来。**

**RL 的作用确实大：**
- R1-Zero 直接在 base model 上做 RL，就学出了长链推理和反思、验证等行为。
- 多步工具调用、写代码这类长程智能体任务，在网页语料里几乎找不到"带反馈的长轨迹"，所以这部分更依赖在环境里做 RL（或在 agent 轨迹上做 SFT）。

**但长推理的"零件"大多来自 pre/mid-training：**
- Gandhi et al. (2025)：用同样的 RL 配方，Qwen-2.5-3B 提升很大，Llama-3.2-3B 很快停滞。区别在于 base model 本来有没有验证、回溯、拆子目标这些行为。先给 Llama 喂一些带这类行为的数据，哪怕答案是错的，RL 也能跟着起效；用强化了这类行为的数学语料做继续预训练，效果也一样。
- OctoThinker (2025)：mid-training 用什么数据，直接决定后续 RL 能不能 scale。
- Dr. GRPO 论文 (2025)：base model 在 RL 之前就已经会自我反思（所谓的 "aha moment"）。
- Yue et al. (2025)：$k$ 很大时，base model 的 pass@k 不低于 RL 后的模型，说明很多推理路径本来就在 base model 的分布里。
- 长链推理还需要长上下文能力，而这主要靠 pre/mid-training 阶段的长上下文扩展。

**长推理也不是只能靠 RL**：R1 蒸馏模型只用 SFT（约 80 万条推理链）就学会了长推理。R1 论文还发现，对较小的模型来说，蒸馏的效果比直接做大规模 RL 更好。

**pre/mid-training 提供的也不只是知识**，还有：
- 基本技能：语言、算术、代码；
- 各种行为模式的雏形：人写的解题过程、论坛讨论里本来就有验证、回溯；
- 这些行为出现的频率：它决定了 RL 采样时能不能碰到这些行为。

| 阶段 | 对长推理的贡献 |
|---|---|
| 预训练 | 知识、基础技能、推理行为的雏形 |
| Mid-training | 强化目标领域的能力、长上下文、推理风格的数据，决定 RL 能不能起效 |
| SFT / 蒸馏 | 直接示范长推理的格式和策略；数据量够大时，本身就能教出长推理 |
| RL | 把偶尔出现的有效行为（反思、验证、坚持推下去）变成稳定的习惯；学会什么时候用、用多长；在长任务里不跑偏，出错后能恢复 |

这和前面的框架一致：RL 只能强化采样得到的行为，所以 base model 里没有的东西，RL 很难凭空造出来。

---

## 6. 总结

1. 预训练、mid-training、SFT 是同一种更新，构成一个连续谱：数据越少、步数越少、学习率越小，就越接近"抽取"；放大到 mid-training 的规模，就能"添加"。
2. SFT 表现为"抽取"，不是机制不同，而是因为更新幅度小，而且新事实在 SFT 数据里通常只出现一次，缺少预训练那种大量、多样的重复，更容易被死记而不是学会。
3. RL 的根本转变：数据来自模型自己的采样，权重来自奖励（advantage）。所以训练内容天然在模型能力范围内，还能压低坏输出。
4. "抽取还是添加"取决于数据和模型的组合，可以用 base model 多次采样的结果来探测。
5. 长推理能力：pre/mid-training 决定模型"能不能"（知识、技能、推理行为的雏形）；RL 和蒸馏决定这些能力能不能被稳定地、长时间地用出来（见 5.5）。

---

## 7. 与作业 5（Spring 2026, Reasoning RL）的对应

- 模型/任务：OLMo-2-0425-1B，GSM8K。
- 结构：prompting 基线 → on-policy GRPO → RL 变体（Dr. GRPO、RFT、MaxRL）→ off-policy GRPO（token 级裁剪、GSPO）→ 自己设计一个策略梯度估计器。
- 必做部分**没有单独的 SFT**：走 DeepSeek R1-Zero 的路线，不做 SFT，直接在 base model 上做 RL（所以 prompt 叫 `r1_zero`）。这样可行，是因为 base model 训练了 4T token，而且 mid-training 数据里约一半是指令/数学/代码等，相关能力已经在模型里。
- RFT（5.2 节）= 对模型自己答对的样本做 SFT。
- `tokenize_prompt_and_output` 中的 `response_mask` 就是"只对回答算 loss"的 mask。
- 可选补充作业：instruction tuning（SFT）、safety、DPO。

---

## 8. 留给自己推导的问题（作业书面题，此处不写答案）

- `baseline_calcs`：加 baseline 后，方差什么时候变小、什么时候变大？
- `think_about_length_normalization`：按序列长度归一化 vs 除以常数，各有什么利弊？
- `derive_difficulty_reweightings` / `think_about_advantage_normalization`：除以 std、除以均值、不归一化，分别对不同难度的题怎么加权？
- `think_about_rft`：RFT 和 Dr. GRPO 的期望是否相同？谁的方差更小？各适合什么场景？
- `derive_surrogate_objectives` / `think_about_importance_reweighting`：不同重要性加权方式在偏差-方差上分别处在什么位置？
- 自测：按答案正确性筛选样本时，"答案对"一定意味着"推理对"吗？

---

## 参考

- Zhou et al., 2023. *LIMA: Less Is More for Alignment.*
- Gudibande et al., 2023. *The False Promise of Imitating Proprietary LLMs.*
- Schulman, 2023. *Reinforcement Learning from Human Feedback: Progress and Challenges*（Berkeley 讲座）。
- Gekhman et al., 2024. *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?*
- Bianchi et al., 2023. *Safety-Tuned LLaMAs.*
- Ye et al., 2025. *LIMO: Less is More for Reasoning.*
- Muennighoff et al., 2025. *s1: Simple test-time scaling.*
- Li et al., 2025. *Small Models Struggle to Learn from Strong Reasoners.*
- DeepSeek-AI, 2025. *DeepSeek-R1.*
- Shao et al., 2024. *DeepSeekMath*（GRPO）。
- Schulman et al., 2017. *Proximal Policy Optimization Algorithms.*
- Liu et al., 2025. *Understanding R1-Zero-Like Training: A Critical Perspective*（Dr. GRPO）。
- Zheng et al., 2025. *Group Sequence Policy Optimization*（GSPO）。
- Tajwar et al., 2026. *Maximum Likelihood Reinforcement Learning*（MaxRL）。
- MiniMax, 2025. *MiniMax-M1*（CISPO）。
- Agarwal et al., 2024. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*（GKD）。
- Christiano et al., 2017. *Deep Reinforcement Learning from Human Preferences.*
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback*（InstructGPT）。
- Mnih et al., 2015. *Human-level control through deep reinforcement learning*（DQN）。
- Silver et al., 2016. *Mastering the game of Go with deep neural networks and tree search*（AlphaGo）。
- Yue et al., 2025. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*
- Liu et al., 2025. *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models.*
- Gandhi et al., 2025. *Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs.*
- Wang et al., 2025. *OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling.*
