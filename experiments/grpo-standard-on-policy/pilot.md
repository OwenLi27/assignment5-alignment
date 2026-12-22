# (b) 50 步试跑

OLMo-2-0425-1B · GSM8K · r1_zero · seed 336。固定 1024 道验证题，每题采样一次。第 0 步是更新前的基线。

| 已更新步数 | 答对题数 | 总奖励 | 格式奖励 | 平均生成 token 数 | 包含模板占位语的条数 |
|---:|---:|---:|---:|---:|---:|
|0|2|0.20%|53.61%|123.0|1|
|10|21|2.05%|76.76%|46.7|61|
|20|36|3.52%|90.92%|33.5|20|
|30|46|4.49%|99.32%|19.2|344|
|40|55|5.37%|99.51%|14.6|556|
|50|65|6.35%|99.80%|15.3|678|

![验证总奖励](plots/pilot_eval_mean_total_reward.png)

验证准确率提高了 6.15 个百分点。模型逐渐学会按要求闭合标签并给出数值答案，但格式奖励比总奖励增长更快。第 50 步有 678 条输出复用了提示词中的 “reasoning process here”，其中 31 条得到了满分。不能把总奖励的全部增长归因为推理能力提升。

## 同题对照

以下样本刻意选取两种改善方式，不能代表整体验证集。第 281 题补齐了遗漏的乘数，第 315 题起初已经列对算式，但答案含额外文字，后来改为可判分的数字。

### 验证集第 281 行

James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?

参考答案为 540。

第 0 步，奖励 0

```text
Let's break down the calculation step by step. James runs 60 meters per sprint. He runs 3 sprints per week. So, we need to calculate the total distance he runs in a week.</ think> <answer> He runs 3 sprints a week. So, the distance he runs is 3 sprints * 60 meters per sprint = 180 meters. </answer>
```

第 50 步，奖励 1

```text
 3 * 60 * 3 = 540 </think> <answer> 540 </answer>
```

### 验证集第 315 行

On average Joe throws 25 punches per minute.  A fight lasts 5 rounds of 3 minutes.  How many punches did he throw?

参考答案为 375。

第 0 步，奖励 0

```text
 ... so if he throws 25 punches per minute and the fight is 5 rounds of 3 minutes each, then the total number of punches thrown is 25 * 5 * 3. </think> <answer> That's 375 punches in total. </answer>
```

第 50 步，奖励 1

```text
 25 * 3 * 5 = 375 </think> <answer> 375 </answer>
```
