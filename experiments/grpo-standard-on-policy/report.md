# GRPO 标准 on-policy 实验 · GSM8K

四个种子在第 200 步的平均验证准确率为 **36.40%**，高于题目要求的 25%。样本标准差为 **20.76 个百分点**。四次中有三次超过 45%，另一次只有 5.27%。在这套设置下训练通常能改善得分，但单次训练的可靠性有限。

## (b) 50 步试跑

[试跑曲线与回答样例](pilot.md)。固定 1024 题，依次答对 2、21、36、46、55、65 题。第 50 步仍有 678 条输出复述提示模板中的占位语。观察到了奖励提升和个别题目的计算改善，也发现格式达标远早于正确求解。试跑独立于正式四次训练，未计入最终均值。

## (c) 正式实验

使用两张同机 RTX 5090 32 GB，OLMo-2-0425-1B，零样本 r1_zero，GSM8K 前 6400 条训练题，按种子 336 从测试集固定抽取 1024 题。每次验证每题生成一条回答，按 r1_zero_reward_fn 原样评分，既要求标签格式，也要求最终答案通过判分。每轮从基础模型独立开始，复用固定验证题，未按验证表现挑选种子或最佳步骤。

每步 32 题 × 8 条回答，整批生成后更新一次。每个 micro-batch 8 条，梯度累积 32 次。组均值基线、样本标准差归一化、逐回答平均，AdamW 学习率 1e-5，β=(0.9, 0.95)，权重衰减 0，梯度裁剪阈值 1。采样温度 1，最多 512 个生成 token，保留结束标签。每 10 步验证，每 40 步保存 10 条训练样本。

为解决双卡通信与显存问题，采用 NCCL 共享内存传输，vLLM 显存比例 0.65，训练启用梯度检查点，并移除各 micro-batch 末端共同的右侧填充。保留 32 次梯度累积和所有有效 token。正式四次用时约 3 小时 13 分钟，不含安装、排错和试跑。

### 部分验证步骤答对的题数（分母 1024）

| 种子 | 第 0 步 | 第 50 步 | 第 100 步 | 第 150 步 | 第 200 步 | 最终准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 336 | 1 | 61 | 416 | 444 | 482 | 47.07% |
| 337 | 0 | 428 | 461 | 469 | 469 | 45.80% |
| 338 | 0 | 370 | 451 | 453 | 486 | 47.46% |
| 339 | 0 | 40 | 46 | 52 | 54 | 5.27% |

### 指标与种子间差异

每张图同时画出各个种子、算术均值和最小至最大范围。阴影反映本次观测范围，不代表置信区间。训练指标比较首尾各 10 步的均值，验证指标比较第 0 和第 200 步。训练曲线横轴为本次采样前已完成的更新次数，因此最后一个训练点是 199。

#### 验证总奖励

四种子均值从 0.024% 升到 36.40%。337 和 338 在前 50 步已有大幅提升，336 在 50 至 100 步才明显改善。339 始终较低。

![验证总奖励](plots/eval_mean_total_reward.png)

#### 验证格式奖励

均值从 49.10% 升至 94.87%。339 的格式通过率最高，达到 99.90%，但答对的题最少，说明单独跟踪格式容易误判。

![验证格式奖励](plots/eval_mean_format_reward.png)

#### 验证回答长度

均值从 117.9 变为 116.3 个 token，掩盖了明显分化。336、337、338 最终分别为 135.2、186.3、132.5，339 仅 11.1。短答与低分同时出现，无法据此判定因果。

![验证回答长度](plots/eval_mean_response_tokens.png)

#### 训练总奖励

均值从 2.48% 提高到 39.68%。前三个种子末段在 50.5% 至 52.0% 之间，339 仅约 5.0%，与验证集分化一致。

![训练总奖励](plots/train_mean_total_reward.png)

#### 训练格式奖励

均值从 61.20% 提高到 93.49%，四次运行末段约为 87.3% 至 97.7%。模型可以很快学会闭合标签，却未必能解决问题。

![训练格式奖励](plots/train_mean_format_reward.png)

#### 策略损失

均值从 −0.0112 变为 −0.0183，存在明显的逐批波动。不同批次由当前策略重新采样，组内优势有正有负。339 末段损失接近零但得分低，不能只按损失判断效果。

![策略损失](plots/train_loss.png)

#### 裁剪前梯度范数

均值从 0.36 升至 1.35，339 最后 10 步平均为 2.44，其他三次约 0.94 至 1.08。图上超过 1 的值代表裁剪前的大小。

![裁剪前梯度范数](plots/train_grad_norm.png)

#### 回答 token 熵

有效回答位置的平均熵从 1.106 降至 0.160 nat。前三个种子末段约 0.116 至 0.130，339 为 0.265。熵下降说明预测分布更集中，无法单独判断答案质量。

![回答 token 熵](plots/train_token_entropy.png)

## 同题回答对照

下面有意选取两种改善和一个失败对照。保留原始生成文本。题号为固定验证子集中的行号，从 1 开始。

### 第 963 题

A bag of buttons had 21 buttons in it. Seven buttons had two holes and the rest had four holes. How many holes were in all the buttons in the bag?

参考答案为 70。336 最初遗漏了两孔纽扣，训练后正确合并两部分。339 对同一问题只给出数字，没有可核查的计算。

种子 336 · 第 0 步，奖励 0

```text
Let’s break down the problem step by step. First, we need to find out the total number of holes in all the buttons. Since seven buttons had two holes, the rest, which is 21 - 7 = 14 buttons, had four holes each. </think> <answer>There were 14 buttons that had four holes each, and each of those buttons has 4 holes. So, the total number of holes is 14 buttons * 4 holes/button = 56 holes. </answer>
```

种子 336 · 第 200 步，奖励 1

```text
 The 7 buttons with two holes each would have 7 * 2 = 14 holes. The rest of the buttons, which is 21 - 7 = 14 buttons, had four holes each. So, 14 * 4 = 56 holes. In total, the buttons in the bag would have 14 + 56 = 70 holes. </think> <answer> 70 </answer>
```

种子 339 · 第 200 步，奖励 0

```text
11</think> <answer>8</answer>
```
### 第 315 题

On average Joe throws 25 punches per minute.  A fight lasts 5 rounds of 3 minutes.  How many punches did he throw?

参考答案为 375。336 训练前已经写对了乘法和结果，但答案带有额外文字，被评分器判错。训练后只给数值。这类得分提升反映的是输出规范改善。

种子 336 · 第 0 步，奖励 0

```text
 ... so if he throws 25 punches per minute and the fight is 5 rounds of 3 minutes each, then the total number of punches thrown is 25 * 5 * 3. </think> <answer> That's 375 punches in total. </answer>
```

种子 336 · 第 200 步，奖励 1

```text
 Joe throws 25 punches per minute. In one round, he throws 25 punches * 3 minutes = 75 punches. Since there are 5 rounds, he throws 75 punches per round * 5 rounds = 375 punches in total. </think> <answer> 375 </answer>
```

种子 339 · 第 200 步，奖励 0

```text
75</think> <answer>225</answer>
```
### 第 281 题

James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?

参考答案为 540。336 起初只计算了一次训练的距离，之后补齐每周三次的乘数。最终答案正确，文字中的单位仍不够严谨。

种子 336 · 第 0 步，奖励 0

```text
Let's break down the calculation step by step. James runs 60 meters per sprint. He runs 3 sprints per week. So, we need to calculate the total distance he runs in a week.</ think> <answer> He runs 3 sprints a week. So, the distance he runs is 3 sprints * 60 meters per sprint = 180 meters. </answer>
```

种子 336 · 第 200 步，奖励 1

```text
 James runs 60 meters per sprint and he runs 3 sprints 3 times a week. So, the total distance he runs in one session is 60 meters/sprint * 3 sprints = 180 meters. Since he runs 3 times a week, the total distance he runs in a week is 180 meters/sprint * 3 sprints/week = 540 meters/week. </think> <answer> 540 </answer>
```

种子 339 · 第 200 步，奖励 0

```text
60</think> <answer>180</answer>
```

## 结论与局限

为检查格式改善的影响，只对比同一次运行中训练前后均通过格式检查的题。336 在 511 题中从 1 题升至 248 题，337 在 337 题中从 0 升至 173，338 在 595 题中从 0 升至 292，339 在 491 题中从 0 升至 33。即使标签都合规，答案得分也有提升。但这是事后筛选，且判分受答案表达方式影响，不能证明推理过程全部正确。

本次实验支持在指定模型、提示模板和验证集上，采用这套训练过程可以提高平均得分。没有与其他优化算法做受控比较，也没有独立的新测试集。四个种子复用了相同的 1024 道题，4096 次最终采样不代表 4096 道独立题目。

## 数据与复核

| 实验 | 训练指标 | 验证指标 |
|---|---|---|
| 50 步试跑 | [50 次更新](pilot_training.csv) | [6 次验证](pilot_validation.csv) |
| 四个正式种子 | [800 次更新](training.csv) | [84 次验证](validation.csv) |

rollout_step 表示已完成的更新次数。训练表第 0 步对应首次更新，验证表第 0 步对应训练前的基线。time/ 开头的列以秒为单位。

在正式验证表中筛选 rollout_step = 200，对四行 eval/mean_total_reward 求算术平均值和样本标准差，即可复核开头的结果。每行奖励乘以 1024 即为当次答对的题数。

这里只收录指标、曲线和精选回答。完整生成记录与运行日志保留在本地。本次实验没有保存模型权重或优化器检查点。
