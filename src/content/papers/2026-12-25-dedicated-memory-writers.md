---
title: "论文综述：MemoraX W1——专门负责写长期记忆的小模型"
originalTitle: "Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents"
originalUrl: "https://arxiv.org/abs/2612.37536"
authors: "Heng You, Jinyi Liu, Haoran Li et al."
institution: "MemoraX AI"
hfVotes: 188
publishDate: "2026-12-22"
reviewDate: "2026-12-25"
tags: ["Agent Memory", "Memory Writer", "GRPO", "Qwen3.5-9B", "Long-Term Memory", "LoCoMo", "RL"]
description: '基于 Qwen3.5-9B 训练专门写长期记忆的模型，经监督微调加两轮强化学习得到质量版与效率版，效率版少存 52.1% 记忆而问答分降 3.13，均为作者自测'
---

## 一、论文是干什么的？

给 AI 助手加「长期记忆」时，通常分成几步：先有一个**写手**（writer），把聊天记录或文档整理成一条条记忆存起来；之后有人提问时，**检索器**去记忆库里找相关内容；最后**回答模型**根据找到的内容作答。论文关注的是第一步。写手如果漏记了关键信息，后面的环节再强也找不回来；如果什么都记，存储、检索干扰和输入成本又会上升。

打个比方：写手像开会时的记录员。记得太少，事后查不到决定；记得太多，翻记录比重开一次会还累。论文的观点是，单靠提示词让通用大模型当记录员，很难同时管住「信息完整」「格式一致」「输出别太长」这三件事，所以不如专门训练一个小模型来干这件事。

论文是 MemoraX AI 团队的技术报告。他们基于 Qwen3.5-9B 训练了 MemoraX-Text-Writer-1.0（简称 MemoraX W1），一个系列两个模型：**Quality Writer**（偏重下游问答质量）和 **Efficient Writer**（偏重输出更短）。他们还做了一个端到端评测框架 EvalFramework 和一个私有评测集 MemoraX-MemBench。需要注意：论文里的分数都是作者自己在自己设定的评测流程下得到的。

## 二、核心方法与创新

**1. 统一的五字段记忆格式。** 每条记忆有五个字段：

- `bucket_type`：记忆的语义类别；
- `subject_key`：记忆属于哪个实体，避免把偏好、计划张冠李戴；
- `predicate_key`：主体与属性或事件之间的关系；
- `text`：自包含的事实陈述，保留条件、时间和状态；
- `source_ids`：指向原始证据，便于追溯。

**2. 只增不改（add-only）的写入约定。** 写手每次只看 `history_turns`（可为空的前文）和 `current_turn`（当前片段），不会读取已有记忆。只出现在历史里、当前轮没有重新提及的信息不写；明确的更正或状态变化，写成一条新的增量记录。论文明确说，这不等于写手会去重、做冲突消解或维护版本，这些要由上层系统负责。

**3. 数据管线。** 作者收集了金融、医疗、陪伴对话、办公任务、小说等多类材料（对话、任务记录、领域文档、叙事），标准化后按自然边界切片，每个窗口由「当前片段加一部分前文」构成，目标是五字段记忆；窗口里没有值得记的内容时，目标是空输出，用来教模型「什么时候不写」。数据做过结构一致性、证据有效性、事实准确性和冗余检查。论文没有给出 SFT 样本数量。

**4. 两阶段训练。**

- **阶段一，全参数监督微调（SFT）**：用标准的自回归交叉熵，只对回答部分的 token 计损失，得到 SFT model。检查点按下游评测而不是只看损失来选。
- **阶段二，两轮 GRPO 强化学习**：两轮使用同一种奖励结构，由两部分组成：下游问答得分，以及相对于源文本块长度的输出长度惩罚。第一轮从 SFT 检查点出发，长度惩罚放松，得到 Quality Writer；第二轮从 Quality Writer 继续，加强长度惩罚，得到 Efficient Writer。训练时每个输入采样多个候选记忆集，在组内标准化奖励，并加一个很小的 KL 惩罚。

**5. RL 的奖励从哪来。** 对每个训练文本块，作者生成带有证据锚定的问题和评分细则，写手看不到这些问题。保留类问题分三种：W1 关键细节（限定词、数值是否保留）、W2 归属（事实是否绑定在正确的实体上）、W3 时间与状态更新（旧状态是否与当前状态分开）；另有「忽略」类问题，检验写手能否按指令不记某些信息。问题经过两步过滤：空记忆下回答模型就能得分的题被丢弃；再给回答模型直接看原文，验证可答性。训练时，冻结的回答模型只读一个候选记忆集和问题列表（不看原文），冻结的裁判模型按细则打 0 到 1 的分，对该块全部问题取平均。

**6. 评测方式。** EvalFramework 把「写记忆、检索、回答、裁判」四步串起来，比较写手时固定检索器、回答模型和裁判，只换写手。用于对比写手的 MemoryHarness Lite 是一个轻量的 Add/Search 流程（精确向量检索，带来源信息，做去重和覆盖过滤）。

**7. 额外探索：把两个版本合成一个模型。** 论文发现，只在提示词里加「请写得简短」几乎不改变输出长度。他们先用方向性 DPO 让模型分清两种模式提示，再用双教师离线蒸馏，让同一个稠密模型通过系统提示在质量模式与高效模式之间切换。这部分是内部离线探索，与主结果分开报告。

## 三、使用了哪些模型和计算资源？

| 项目 | 论文给出的信息 |
|---|---|
| 写手基座 | Qwen3.5-9B（全参数微调与全参数 RL） |
| 训练产物 | SFT model、Quality Writer、Efficient Writer，以及一个统一两种模式的单模型（探索部分） |
| 回答模型（评测与 RL 奖励） | DeepSeek-V4.1-Flash-1017，评测与 RL 中均冻结 |
| 裁判模型 | GPT-6.1 Sol，冻结 |
| 对比系统 | Hy-Memory（用其开源实现，Hy-Memory-30B-A3B）、MemOS 与 Supermemory（通过 API 访问托管服务）、EverMemOS、Mem0、OpenBear AI（开源实现，以 DeepSeek-V4.1-Flash-1017 作写手） |
| RL 监控集 | 三个互不重叠的内部集合，共 298 个文本块、600 个问题（Set-A 74 块、Set-B 74 块、Set-C 150 块） |
| 记忆格式合法率 | 标准 RL 检查点上格式有效性保持在 99% 以上 |
| 缩小写手的初步实验 | 0.8B 写手在 MemoraX-MemBench 上总分比其基座提高 22.87 分，约为 9B Quality Writer 总分的 90.4% |
| GPU 型号、数量、训练时长 | 论文未披露 |
| 图 3 中的 SFT 框 | 标注 Full-parameter · 32K，含义论文未展开 |
| 学习率、批大小、训练轮数、每组采样数、SFT 数据条数、RL 数据条数 | 论文未披露 |
| 代码与权重 | 论文的 Resource Availability 一节写明模型权重、MemoryHarness Lite 等工程组件随报告未发布，未来是否发布会在官网、GitHub 和 Hugging Face 公布；可联系团队申请免费 API 额度（见第五节） |

## 四、实验结果

以下数字全部来自论文自测。论文强调分数是写、检、答、判整条流水线的系统级分数，换检索器、回答模型或裁判，结论可能改变。

### 1. 内部三集：质量与存储的取舍（Table 2）

三个内部集合共 298 块、600 题。Avg QA 是三个集合的等权平均，相对存储以 Quality Writer 的有效记忆 token 总数为 100%。

| 模型 | Set-A QA / 相对长度 | Set-B QA / 相对长度 | Set-C QA / 相对长度 | Avg QA | 相对存储 |
|---|---|---|---|---|---|
| SFT model | 74.67 / 32.3% | 80.71 / 32.1% | 74.67 / 32.1% | 76.68 | 32.2% |
| Quality Writer | 91.37 / 100.0% | 94.78 / 100.0% | 91.31 / 100.0% | 92.49 | 100.0% |
| Efficient Writer | 89.01 / 49.3% | 89.43 / 44.7% | 89.64 / 49.0% | 89.36 | 47.9% |

- 第一轮 RL 把 Avg QA 从 76.68 提到 92.49（加 15.81 分），代价是记忆变长。
- 第二轮 RL 把总存储压到 Quality Writer 的 47.9%（减少 52.1%），Avg QA 降 3.13 分，仍比 SFT model 高 12.68 分。论文算出约每节省 10 个百分点的存储损失约 0.60 分。
- 论文称在相近存储下，从 Quality Writer 压缩下来的轨迹比从 SFT 往上扩的轨迹问答分更高，并以此支持「先提质量，再加强长度控制」。这是论文自己基于拟合曲线的说法。

### 2. 私有基准 MemoraX-MemBench（Table 3，0 到 100 分，按题加权）

该基准覆盖 31 个来源、7 个能力族、25 个子类，用于开发与选模型，公开基准评测是在选定模型之后做的。

| 系统 | 总分 | 事实回忆 | 多跳 | 时序 | 治理 | 个性化 | 规则与 ICL | 安全与隐私 |
|---|---|---|---|---|---|---|---|---|
| MemoraX W1（Quality） | 75.54 | 82.81 | 77.35 | 85.38 | 72.54 | 57.57 | 36.84 | 87.22 |
| MemoraX W1（Efficient） | 71.78 | 78.69 | 72.16 | 78.53 | 72.27 | 61.45 | 32.87 | 84.57 |
| SFT model | 63.92 | 70.09 | 67.97 | 63.50 | 67.59 | 52.35 | 24.21 | 84.11 |
| Qwen3.5-9B 基座 | 56.54 | 61.77 | 58.94 | 57.33 | 57.68 | 41.10 | 22.27 | 81.41 |
| EverMemOS | 64.99 | 73.66 | 69.21 | 66.58 | 67.64 | 55.34 | 19.13 | 79.97 |
| Supermemory | 58.31 | 65.79 | 59.84 | 50.73 | 66.61 | 52.74 | 24.50 | 81.81 |
| Mem0 | 57.60 | 64.77 | 56.98 | 52.73 | 68.52 | 57.82 | 15.82 | 80.09 |
| Hy-Memory | 53.38 | 59.09 | 54.53 | 50.68 | 59.38 | 44.02 | 18.60 | 77.39 |
| MemOS | 41.39 | 46.14 | 39.76 | 34.12 | 37.67 | 39.95 | 15.32 | 84.82 |
| OpenBear AI | 37.55 | 28.16 | 35.01 | 32.79 | 50.14 | 39.57 | 15.01 | 80.59 |

- 论文称 Quality Writer 在六个能力族里最高，Efficient Writer 在「个性化」最高。两者总分都高于所有外部系统。
- 相对基座，Quality 与 Efficient 的总分分别高 19.00 和 15.24 分；SFT model 比基座高 7.38 分，但低于 EverMemOS（64.99）。
- Efficient 在多跳与时序上比 Quality 分别低 5.19 和 6.85 分，论文推测偏好类信息保留得较好，而关系与时间细节对压缩更敏感。
- 「规则与 ICL」一类所有系统分数都偏低，Quality 也只有 36.84。

### 3. 八个公开基准

论文用各基准自己的主指标分别报告，不做跨基准平均：LoCoMo（官方总分）、LoCoMo-Refined（LLM 裁判的题级准确率）、PersonaMem-32K、PersonaMem-v2-32K、ScriptMem（均为选项匹配的准确率）、BEAM-1M（nugget 评测的裁判均分）、MemoryArena 的 Travel 与 Shop（分别报告 sPS 与 PS）。各集规模见论文附录 Table 4，例如 LoCoMo 为 1,986 题，LoCoMo-Refined 为 1,382 题，PersonaMem-v2-32K 为 5,000 题。

- 论文称 Quality Writer 在其中六个基准上得分最高，Efficient Writer 在 Travel 与 Shop 上最高。具体每个系统的柱状图数值见论文 Figure 1，本文不逐项转录。
- SFT model 在八项中有七项优于基座，提升从 BEAM-1M 的 0.09 分到 LoCoMo-Refined 的 20.62 分，Shop 上反而低 2.44 分（60.89）。
- RL 阶段相对 SFT，论文特别点出的是 LoCoMo-Refined（Quality 加 18.01 分、Efficient 加 16.06 分）和 Travel（分别加 6.54、6.94 分；SFT 在 Travel 已为 85.93）。此外，按 Figure 1 的读数，ScriptMem 上 Quality 比 SFT 高 10.50 分（86.21 对 75.71），LoCoMo 上 Quality 约高 10.3 分（65.65 对 55.31），幅度也大于 Travel。
- 压缩并非在所有任务上都无代价：ScriptMem 上 Efficient 比 Quality 低 9.62 分（SFT 为 75.71）。BEAM-1M 上 Efficient（51.55）与基座（51.82）、SFT（51.91）基本相当，Quality 比基座高 2.32 分。论文认为基座在 BEAM-1M 与 Shop 上已接近或超过外部基线，所以单改写手的边际收益较小。

### 4. 单模型统一与小模型（第 6.3、7 节）

- 统一模型（方向性 DPO 加双教师离线蒸馏）在留出集上，Quality 模式的问答分接近 Quality 教师，Efficient 模式的问答分超过 Efficient 教师，两种模式输出长度都在各自教师的 2% 以内；从 Quality 切到 Efficient，总存储大约减半，在两种模式都有有效输出的块中，98.0% 的块 Efficient 输出严格更短。论文正文没有在这里列出具体问答分数。
- 0.8B 写手的结果来自「初步实验」，只给了总分提升和相对 9B 的比例。

## 五、潜在应用与已落地应用

**潜在应用**（论文的表述）：

- 给长期对话助手、任务型 Agent 配一个专用写手，在存储成本和回答质量之间选工作点。
- 论文第 6.3 节展望端侧写手：手机、电脑等设备本地抽取和整理记忆，复杂任务交给云端，以降低延迟并减少敏感交互数据外传。这只是展望，论文给出的实证只有 0.8B 的初步结果。
- 论文计划把写手并入完整的 MemoraX 线上系统，并在真实服务中评估成本与稳定性。

**已落地与开源情况**：

- 论文称模型权重、MemoryHarness Lite 与相关工程组件随报告未发布；MemoraX 线上系统未来更新会提供这些模型，目前可联系团队申请免费 API 额度评估。这是作者的说法，未经验证。
- HF 论文页链接了[项目官网](https://www.memoraxai.com/)与[交互式技术报告 Space](https://huggingface.co/spaces/memoraxai/memorax-w1-technical-report)。HF 组织页显示 memoraxai 名下没有模型和数据集。HF API 显示该论文没有关联 GitHub 仓库。
- GitHub 的 [memorax-ai](https://github.com/memorax-ai) 组织下有 [ScriptMem](https://github.com/memorax-ai/ScriptMem)（论文把它列为所用的公开基准之一）和 [memorax-code](https://github.com/memorax-ai/memorax-code) 等仓库；后者的描述是面向 AI 编程的记忆插件，未见它与 W1 写手相关的说明，不能当作本文模型的发布。
- 独立验证：检索范围内未见第三方复现论文分数的报道。

## 六、网络上的讨论与评价

以下为各渠道的讨论情况：

- [Hugging Face 论文页](https://huggingface.co/papers/2612.37536)共 6 条评论（2026-12-24 至 12-25）：团队账号 ranhaoli 的论文介绍（作者自述，并向读者提问「记忆写作是否应成为专门能力」）；一条只有「awesome」的评论；用户 AkinoH 的一条内容概述，复述了论文要点；用户 huraizart123 的提问，认为把质量与效率权衡做成显式训练目标比提示词更可信，同时问五字段协议是否带有旧记忆失效或被取代的信息，以及评测是否包含必须忽略旧记忆才能答对的题；用户 polyarti 的提问，问训练中没被问到的细节，Efficient Writer 是否比 Quality Writer 丢得更多；最后是 Librarian Bot 自动推荐的相似论文。作者团队没有在页面上回复这两个提问（抓取时 replies 数为 0）。
- [Hacker News](https://news.ycombinator.com/item?id=51036927)：用户 SndOfViento 在 2026-12-24 提交了指向该 arXiv 页面的帖子，标题是「Can an AI learn what to remember without seeing the questions?」，抓取时 1 分、无评论。
- GitHub 上有项目引用该论文：Claude Code 与 Codex 的记忆工具 [monot](https://github.com/rajnandan1/monot) 的维护者提了两个 issue，均已关闭：[#165](https://github.com/rajnandan1/monot/issues/165) 参考论文「用固定读者模型只看记忆来答题」的评分思路，为抽取步骤增加问题测试；[#167](https://github.com/rajnandan1/monot/issues/167) 参考论文「每条记忆保存支持它的消息」的做法，给每条抽取的事实增加指向原始轮次的字段。另有一位用户在自己的研究笔记仓库提交了[关于该论文的双语笔记](https://github.com/moruku36/tech-research-notes/pull/263)，描述里提到只增不改的更正、序列化 token 数和跨任务问答。GitHub 上另有若干每日 arXiv 摘要类 issue 收录了该论文，为自动汇总。
- Reddit 搜索接口返回 403，未能确认；X、知乎、微信公众号未检索到针对该论文的讨论；网页搜索也未发现博客级别的独立评测。

## 七、思维导图

```mermaid
mindmap
  root((MemoraX W1 专用记忆写手))
    研究问题
      通用 LLM 靠提示词难兼顾完整性 结构一致与输出成本
      写手质量要经下游检索与问答验证
    五字段记忆协议
      五个字段 bucket_type subject_key predicate_key text source_ids
      add-only 只输出新增记忆 不读旧记忆
      输入为 history_turns 与 current_turn
    数据与两阶段训练
      多路数据管线 history-aware 窗口 含空目标
      全参数 SFT 得到 SFT model
      两轮 GRPO 强化学习
        Quality RL 宽松长度惩罚
        Efficient RL 从 Quality Writer 续训 强长度惩罚
      奖励与 RL 题目
        QA 得分加相对源块长度的惩罚
        W1 关键细节 W2 归属 W3 时间状态
    评测框架
      EvalFramework 固定检索器 回答模型 裁判
      MemoryHarness Lite 提供 Add 与 Search
      MemoraX-MemBench 31 个来源 7 个能力族
      8 个公开基准 各用自己的主指标
    实验结果
      内部三集 QA 76.68 到 92.49 再到 89.36
      Efficient 少存 52.1% 记忆 QA 降 3.13 分
        三集相对存储降到 47.9%
      MemBench 总分 Quality 75.54 对 Efficient 71.78
      公开基准 Quality 领先 6 项 Efficient 领先 Travel 与 Shop
        ScriptMem 上 Efficient 比 Quality 低 9.62 分
    统一模式与局限
      方向性 DPO 加双教师离线蒸馏 单模型切换模式
      只加提示词几乎不改输出长度
      局限 不做去重与更新 标注可能有误
      结论受下游组件配置限制 权重与 Harness 未发布
```
