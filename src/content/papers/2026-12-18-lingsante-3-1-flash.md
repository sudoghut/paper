---
title: "论文综述：LingSante-3.1-flash——把医学推理、职业判断和长程执行装进同一个开源大模型"
originalTitle: "LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence"
originalUrl: "https://arxiv.org/abs/2612.16318"
authors: "LingSante Team"
hfVotes: 133
publishDate: "2026-12-10"
reviewDate: "2026-12-18"
tags: ["Medical LLM", "Mixture-of-Experts", "On-Policy Distillation", "Agentic RL", "Healthcare Agents", "Open-Weight"]
description: '560B 总参数、25B 激活的开源医疗 MoE 模型，用证据对齐的数据合成、专家 RL 和多教师在线蒸馏（含 E-MOPD）把医学推理、职业行为与长程智能体能力合并进一个模型'
---

## 一、论文是干什么的？

先说背景。过去的医疗大模型大多像一个「考试高手」：给它一道选择题，它给出答案。但真实的临床工作不是做选择题，而是更像一位住院医师：先翻病人的病历，发现缺了关键信息就要追问，需要数据就要写查询去查，最后还要把医嘱真正下出去、把解释写给病人。也就是说，模型既要有**医学推理和职业判断**，又要会**搜索、调用工具、执行多步任务**，而且两种能力要在同一个工作流里配合使用。

这篇技术报告介绍的 LingSante-3.1-flash 就是冲着这个目标做的。它是一个开源权重的混合专家（Mixture-of-Experts，MoE）模型，总参数 560B（5600 亿），每个 token 只激活 25B，支持 1M token 的上下文，属于 Ling-3.1-flash 模型家族。训练流程分四步：（1）在医学和通用混合语料上预训练与中期训练，其中包含精心整理的 2.4T token 医学语料；（2）监督微调（SFT）；（3）分别训练若干「专科」强化学习（RL）教师，包括临床判断、医疗工作流和通用智能体；（4）用多教师在线蒸馏（MOPD）把这些教师的本领合并到一个学生模型里。

可以这样类比：先让几位医生分别去进修（推理专家、问诊专家、搜索专家、写代码专家），最后再让一个「全科住院医」同时向这几位前辈学习。难点是不同前辈教的东西力度不一样、有时还会互相拉扯，所以作者提出了 E-MOPD，在学生答对的时候不再惩罚它和教师「写法不同」的那些 token。需要先说明：论文中的绝大多数成绩来自作者自己的评测设置，且作者自己也承认在专家级医学推理和专业产出上与前沿闭源模型仍有差距。

论文署名为 LingSante Team（arXiv 仅 v1）；附录 A.1 按字母序列出 86 位贡献者。

## 二、核心方法与创新

### 1. 模型与训练流程

- **架构**：混合线性 MoE。63 个 KDA 层加 9 个 gated MLA 层（比例 7:1），另有 4 个稠密层；512 个路由专家、1 个共享专家、每个 token 激活 8 个专家；64 个注意力头，隐藏维度 4096，专家 FFN 中间维度 1280，稠密 FFN 中间维度 10240，词表 157,184。
- **数据**：2.4T token 的医学语料来自网页、书籍、医学教科书、临床指南、药物手册、病例报告、医学百科和学术文献。先用规则和轻量语义模型过滤乱码、重复、临床上不合理或低可靠来源，再按连贯性、语言一致性、领域相关性、知识密度、教育水平、疑似合成等维度打分，并用大模型辅助标注加专家核验标出专科和临床实体，用于按疾病、专科重采样。
- **课程式训练**：第一阶段混合广覆盖医学来源和通用数据；第二阶段转向教科书、指南、学术文献、药物参考等专业来源；最后的中期训练阶段加入去标识化的诊断推理路径、病例报告和智能体轨迹。

### 2. 复杂推理：Evidence-to-Capability Matching（ECM）与 MEDPAR

数据合成的核心想法是「任务需要什么证据，就挑能提供这类证据的材料」。ECM 的步骤为：Profile（定义任务画像）、Match（从疾病与任务分类里选材料）、Generate（生成草稿题）、Align（对比画像，保留能满足的要求）、MEDPAR、Review（核查医学准确性、答案唯一性）、Mixture（用于 SFT 或 RL）。

其中 **MEDPAR**（Medical Profile-Routed Agentic Refinement）把 Align 发现的缺口改写成六类修订指令：知识目标、决策边界、证据结构、推理操作、选项区分、评估接口。

推理 RL 用 GRPO，并提出 **RA-Toggle**（Repetition-Aware Toggle）来压低冗余生成。设同一题的有效回答 $i$ 的正确性奖励为 $r_i$，生成长度为 $L_i$，参考预算为 $B=\max\{Q_q(L_{\mathcal{C}}),\kappa\operatorname{median}(L_{\mathcal{C}}),B_{\min}\}$，门控 $g_t(x)=1$ 且 $L_i>B$ 时把奖励置零（公式 1；$g$ 的具体条件为任务合格、处于 toggle 活跃阶段、组内正确率足够高，详见论文）。再引入每条回答的重复度分数 $d_i\in[0,1]$，得到轨迹级信号（公式 2）：

$$z_i^{\mathrm{RA}}=\mathcal{N}(r)_i+\alpha\left[\mathcal{N}(\widetilde{r})_i-\mathcal{N}(r)_i\right]-\beta h_i\left(d_i-\overline{d}_{\mathcal{V}}\right)$$

长上下文推理则分通用和医学两种奖励（公式 3）：通用任务把最终答案正确性与中间检查点通过率加权；医学任务要求回答既准确又完整，并对超过长度 $\ell_0$ 的最终答案扣分。

### 3. 职业行为对齐：行为矩阵与成对长度控制

- **行为矩阵**：医生先定义回应原则（例如关键信息缺失且会改变下一步建议时应追问；证据不足时应限定结论），再把查询类型（以 HealthBench Professional 的 Consult 与 Writing 类别为起点）与原则交叉，得到矩阵，用它指导每条查询的评分细则（rubric）并选择新增样本。训练集从 1,700 条扩到 8,476 条，HB-Pro 分数从 41.53 升到 59.00。
- **成对长度控制**：只在同一提示下「满分且结构完整」的回答集合 $C$ 内部偏好更短的回答。当 $|C|\geq 3$ 时，调整量为（公式 4；此处的 $d_i$ 是长度调整量，与上一小节 RA-Toggle 中的重复度 $d_i$ 无关，是论文自身的符号复用）：

$$d_i=\frac{\lambda}{|C|-1}\sum_{j\in C,\,j\neq i}\frac{L_j-L_i}{L_j+L_i},\qquad \lambda=0.1$$

策略更新的优势在 $C$ 内为 $A_i=A_i^{\mathrm{rubric}}+s_g d_i$，其余保持不变（公式 5）。

### 4. 医疗智能体：三类环境

- **交互问诊**：把问诊建模成部分可观测决策问题，智能体可以提问、查记录或给建议；把对话质量与管理决策分开评分，排除「靠一个自己从未获得的事实得出正确建议」的示范。
- **临床数据查询**：基于 MIMIC-IV 患者事件图，采样临床证据路径并编译成 SQL 模板，得到 EHR-Complex 题目；智能体用 SQL 或 Python 查询并可根据结果修改。
- **工作流执行**：用 20 万份去标识电子病历和临床指南，找到临床决策点，构造「只含当时可见信息」的可查询记录（用 FHIR 结构化），并为预授权（prior authorization）任务构建政策依赖图。所有任务要在沙箱里回放验证：空工作区得零分、参考解得满分。

### 5. 长程智能体：任务构造、数据选择与奖励设计

- **工具使用环境**：Real MCP、Mock MCP、World Model 三种机制扩展工具覆盖；通过「多条件交集」「当前决策依赖未来偶发事件」「对独立选择施加联合约束」三种方式让环境「进化」，使任务更难。
- **SWE 与终端**：从 GitHub 抓取真实 PR 和 issue，配置可复现环境，验证 F2P 和 P2P 测试。SFT 数据经过反作弊与质量过滤、信息增益选择、错误恢复与自我验证过采样、上下文一致性损失屏蔽。RL 种子从 987 个经审计后减到 883 个（移除 104 个存在奖励作弊路径的种子，例如策略曾从编译后的 .pyc 文件中恢复隐藏测试内容）。
- **终端奖励**：成功率低于一半时，失败轨迹按连续通过的检查数获得部分奖励，进度分数 $P_{gi}=\frac{m_{gi}(m_{gi}+1)}{M_g(M_g+1)}$（公式 6）；成功率高于一半时偏好交互轮数更少的成功轨迹。
- **搜索奖励**：只在答对的尝试之间比较工具调用数 $c_i$ 与生成 token 数 $t_i$，分别取最小值 $c_*$、$t_*$（公式 8），奖励 $R_i=D_c(c_i,c_*)D_t(t_i,t_*)$，用 GSPO 更新。
- **多智能体信用分配**：由独立裁判把子智能体的报告标为有帮助（$c=+1$）、有害（$c=-1$）或中性（$c=0$），再门控团队优势（公式 9）：$g(c,A)=\max(A,0)$（$c=+1$）、$A$（$c=0$）、$\min(A,0)$（$c=-1$）。
- **专业交付物（Cowork）**：奖励是逐条要求的评分表得分与对参考成品的胜负比较（胜 1、平 0.5、负 0）的加权和（公式 13、14）。

### 6. 多教师在线蒸馏与 E-MOPD

标准 MOPD 中，学生自己生成轨迹，由对应任务的教师给每个 token 打分。设 $d_t=\log\pi_T(y_t\mid x,y_{<t})-\log\pi_{\mathrm{roll}}(y_t\mid x,y_{<t})$，则 $A_t^{\mathrm{MOPD}}=\lambda_k d_t$（公式 10）。问题一：即使学生的整条轨迹成功，只要教师给某个 token 的概率比学生低，这个 token 仍会被惩罚。问题二：不同教师的纠正幅度差别很大，同样的采样比例会造成监督不均。

**E-MOPD** 的做法是：对选定任务中成功的轨迹，把负的 token 系数置零、保留正系数（公式 11）：

$$\widetilde{A}_t=\begin{cases}\lambda_k\max(d_t,0), & \mathrm{gated}\ \land\ r=1,\\ A_t^{\mathrm{MOPD}}, & \mathrm{otherwise}\end{cases}$$

其中第一种情形指任务 $k$ 被门控且该轨迹成功（$r=1$），其余情况保持标准 MOPD 系数。

同时为每个任务调整采样比例和蒸馏权重 $\lambda_k$，并用每个任务占总绝对 token 系数的份额 $\widehat{s}_k$（公式 12）作为分配诊断指标，观察学生与教师的 KL 散度。

## 三、使用了哪些模型和计算资源？

| 项目 | 论文给出的信息 |
|---|---|
| 本模型 | LingSante-3.1-flash，560B 总参数、25B 激活，1M 上下文，属于 Ling-3.1-flash 家族 |
| 架构 | 63 个 KDA 层加 9 个 gated MLA 层（7:1）、4 个稠密层、512 个路由专家加 1 个共享专家、激活 8 个专家 |
| 训练数据 | 2.4T token 医学语料（混合通用语料预训练）；SFT 为大规模多来源数据；临床工作流任务基于 20 万份去标识电子病历；SWE RL 种子 883 个 |
| 训练流程 | 预训练与中期训练、SFT、领域专家 RL、MOPD（含 E-MOPD） |
| 对照实验用到的其他模型 | Qwen3-8B（验证合成数据的迁移）；另有一个名为 ling-3.0-flash-Sante 的模型用于终端训练配方消融（论文表 7）；论文未说明 ling-3.0-flash-Sante 与 LingSante-3.1-flash 的关系 |
| 评测对比模型 | DeepSeek-V4.1-Flash-1017、GLM-5.3、Kimi-K3.1-Pro、Tencent Hy4、MiniMax-M3.1-Flash、Claude Opus 5.5、GPT-6 Astra、Gemini 4 Argon（均为论文表 1 的写法） |
| 评测采样设置 | temperature 为 1.0、`top_p` 为 0.95；对比模型尽量使用最高推理强度；多个基准使用 1M 上下文；PhysicianBench 的裁判模型为 gpt-5-2025-08-07 |
| 训练 GPU 型号与数量 | 论文未披露 |
| 训练总耗时、训练 token 总数、GPU 小时 | 论文未披露（超参数和模型配置细节论文指向 Ling-3.1-flash 模型卡） |
| 推理硬件 | 论文未披露；模型卡（并非论文）给出的 SGLang 示例为 8 张 H200（TP8 加 EP8），或 4 张 GB300 |

HF 页面上，权重的 safetensors 元数据显示总参数约 572B（主要为 FP8，F8_E4M3 约 5706 亿个），文件总大小约 574 GB，许可证为 MIT。这是 HF 页面的数据，不是论文里的数字。

## 四、实验结果

### 1. 总体评测（论文表 1，共 34 个基准）

下面仅摘录部分行，数字照抄原表。对比模型依次为：DeepSeek-V4.1-Flash-1017（DS）、GLM-5.3、Kimi-K3.1-Pro、Tencent Hy4、MiniMax-M3.1-Flash、Claude Opus 5.5、GPT-6 Astra、Gemini 4 Argon。

| 基准 | LingSante | DS | GLM-5.3 | Kimi-K3.1-Pro | Hy4 | MiniMax | Opus 5.5 | GPT-6 Astra | Gemini 4 |
|---|---|---|---|---|---|---|---|---|---|
| MedQA-USMLE | 94.50 | 95.13 | 93.09 | 96.15 | 91.67 | 94.19 | 97.25 | 97.33 | 97.33 |
| MedMCQA | 83.89 | 83.82 | 82.36 | 86.83 | 81.52 | 77.91 | 89.53 | 88.14 | 89.55 |
| DiagnosisArena-MCQ | 83.9 | 76.5 | 70.7 | 79.7 | 76.4 | 73.2 | 82.6 | 84.7 | 77.8 |
| MedXpertQA-Text | 57.27 | 52.69 | 49.96 | 55.51 | 53.39 | 40.94 | 67.14 | 63.22 | 71.35 |
| HealthBench Professional | 65.72 | 52.04 | 51.18 | 55.87 | 49.20 | 40.79 | 61.19 | 64.18 | 55.91 |
| PhysicianBench | 57 | 56 | 36 | 39 | 51 | 41 | 53 | 45 | 58 |
| CHI-Bench | 28.00 | 20.00 | 19.56 | 23.56 | 17.33 | 22.67 | 25.33 | 13.33 | 29.33 |
| EHR-Complex | 74.40 | 67.60 | 71.00 | 68.80 | 65.00 | 70.81 | 41.80 | 74.20 | 71.00 |
| PatientAgentBench | 4.722 | 4.360 | 4.220 | 4.299 | 4.421 | 3.978 | 4.241 | 4.438 | 4.368 |
| TeleMedBench | 18.89 | 12.50 | 3.90 | 19.10 | 18.91 | 0.80 | 19.10 | 20.60 | 19.70 |
| DeepSearchQA | 94.71 / 95.92（多智能体） | 95.06 | 94.78 | 95.03 | 93.96 | 91.51 | 94.91 | 93.51 | 90.80 |
| BrowseComp (w. context) | 94.10 | 89.49 | 68.33 | 92.10 | 92.00 | 80.33 | 90.80 | 91.50 | 77.52 |
| HLE（纯文本，带工具） | 72.22 / 74.87（多智能体） | 58.53 | 62.50 | 70.00 | 65.76 | 61.36 | 63.03 | 63.59 | 61.17 |
| HLE（纯文本，无工具） | 44.07 | 42.96 | 42.30 | 50.28 | 40.87 | 46.90 | 58.11 | 53.94 | 53.29 |
| MCP-Atlas | 83.98 | 80.50 | 81.80 | 81.80 | 84.00 | 82.20 | 85.40 | 81.60 | 88.30 |
| GDPval-AA v2.1 | 1600 | 1746 | 1644 | 1861 | 1533 | 1465 | 1866 | 1586 | 1634 |
| Terminal-Bench 4.0 | 26.5 | 33.8 | 41.9 | 67.2 | 37.4 | 25.8 | 59.6 | 59.1 | 57.1 |
| SWE-Bench Pro (Public, v1) | 65.25 | 67.31 | 60.88 | 62.79 | 70.73 | 61.15 | 89.90 | 60.55 | 58.96 |

论文第 2.3 节自己的总结是：在表 1 的模型里，LingSante-3.1-flash 在 EHR-Complex 和 PatientAgentBench 上排第一，在 PhysicianBench 和 CHI-Bench 上排第二；在 HealthBench Professional 和三个公开搜索基准（DeepSearchQA、BrowseComp、带工具的 HLE）上得分最高（DeepSearchQA 与 HLE 带工具按多智能体结果排名）；但在 MedXpertQA-Text 和两个编程基准上有若干模型更高。从上表也能直接看到，MedQA-USMLE、MedMCQA、无工具 HLE、GDPval-AA 等上它并不领先，Terminal-Bench 4.0 上只有 26.5，明显落后。EHR-Complex 上它仅领先 GPT-6 Astra 0.2 分（74.40 对 74.20）。表中还有若干作者内部基准（AFUMED 系列、InclusionMed-DxFiles、MedEthicAlign、MedSCE 等），其数据集细节在附录 A.2.2 中简述。

### 2. 合成数据与推理（第 3 节）

- **MEDPAR 消融（MedXpertQA-Text，生成题数固定）**：六类指南全开为 59.59%，完全不用指南为 52.16%，基础模型为 50.69%。去掉「推理操作」降 5.55 个百分点，去掉「证据结构」降 4.45 个百分点，这是单类里降幅最大的两项。
- **迁移到 Qwen3-8B**：用同一份合成数据微调，准确率从 16.53% 升到 19.22%。
- **RA-Toggle**：在 Figure 6(b) 的评估检查点上，内部推理数据集的平均输出长度比不用时低 21.28%。
- **长上下文推理**：推理专家在每一个上下文长度区间都高于基线，包括超过 128K token 的输入，最大提升出现在 16K 到 64K token。
- **行为对齐**：在七个模型的比较中，LingSante-3.1-flash 的长度校正后 HB-Pro 得分最高、平均分第二（论文 Figure 8，此处只能引用文字结论，具体柱状数值未从文字中提取）。成对长度控制运行中，长度校正 HB-Pro 在最后评估区间从 61.90 升到 64.87；在 InclusionMed-DxFiles 的 312 个病例上，Non-Bad 比例从 48.08% 升到 63.58%，至少含一个无依据诊断的比例从 11.22% 降到 0.66%，最终答案平均长度从 1,270 降到 571 token。

### 3. 医疗智能体（第 4 节）

- **EHR-Complex（SFT 之后）**：群体查询成功率从 50.0% 升到 62.0%，单患者查询从 82.8% 升到 86.4%；总体从 66.4% 升到 SFT 检查点的 74.2%，发布模型为 74.4%。
- **从 SFT 到医疗 RL 教师**：PhysicianBench 全案例 Pass@1 从 51.0% 升到 58.33%，CHI-Bench 从 25.4% 升到 27.1%。
- **TeleMedBench**：发布模型在 18.89% 的病例上满足全部要求；论文指出这个整体通过率并不单独衡量追问质量。

### 4. 长程智能体训练（第 5 到 6 节）

- **SWE SFT 配方（SWE-Bench Pro，三次平均）**：起始检查点 50.48%，随机采样 15k 条为 56.71%（加 6.23），加过滤与过采样为 59.99%，加信息增益选择为 61.24%，加上下文损失屏蔽为 62.06%，再加 Mini-SWE-Agent 轨迹为 63.20%。
- **SWE RL 重新审计**：移除 104 个种子后，训练奖励上升更慢，留出的 SWE-Bench Pro 得分从 64.29 升到 67.17（加 2.88）。
- **终端 RL（TB4.0）**：通过率从 SFT 初始的 25.92% 升到完整配方的 30.16%（表 4）。需注意：这是训练检查点的内部通过率（表 4 的说明写明表 1 报告的是发布模型得分），与表 1 中发布模型的 26.5 不是同一口径，论文未解释二者差异。附录表 7（在 ling-3.0-flash-Sante 上、TB2.1；论文未说明该模型与 LingSante-3.1-flash 的关系）：SFT 基线 40.50%，加 GRPO 为 49.83%，加通过率过滤为 53.29%，加奖励塑形为 53.93%，加推理数据为 58.17%。
- **Cowork 迭代**：第三轮训练后相对初始基线，GDPVal 提升 140 个 Elo，CHI-Bench 提升 8.00 个百分点，ALE-CLI v1.0 提升 9.90 个百分点；作者说明由于任务、检查和策略训练同时演化，这些结果不能区分各奖励成分的贡献。
- **多智能体搜索**：DeepSearchQA 的 $F_1$ 从 94.71% 升到 95.92%，带工具的 HLE 从 72.22% 升到 74.87%。贡献感知训练相比 SFT 初始化减少关键路径步数 39.5%；相比只用准确率奖励的联合 RL，准确率提高 2.49 个百分点、步数减少 24.5%。

### 5. 蒸馏整合（第 7 节）

- 在某个共同训练阶段，调整采样比例和蒸馏权重后，MCP-Atlas 从 78.40 升到 83.40，HB-Pro 从 59.45 升到 65.72，HLE 从 43.10 升到 44.07；MCP-Atlas 的平均系数份额从 2.38% 降到 1.27%。作者注明该对比中采样比例与蒸馏权重是同时改变的。
- 在 15 项评测中，完整 E-MOPD 配置比标准 MOPD 高 11 项、持平 1 项、低 3 项。相对各领域教师：在 TeleMedBench、DeepSearchQA、MCP-Atlas 上超过对应教师，在 HealthBench Professional 和 SWE-Bench Pro 上仍低于教师。

### 6. 跨任务迁移（第 8 节）

用编码 RL（Code RL）作为通用训练的代表：SWE 和 TerminalBench 2.1 分别提升 4.7% 和 12.0%（论文未说明是相对提升还是百分点）。表 5：GPQA-Diamond 加 5.6 个百分点且少用 26.7% token；五个医学基准平均加 1.38 个百分点、少用 12.1% token；BrowseComp 首次尝试加 2.01 个百分点、工具调用少 29.8%；PhysicianBench 全案例成功加 2.0 个百分点、少用 21.3% token 和 22.2% 工具调用。在同一批 100 个 PhysicianBench 案例上，起始模型通过 52 个，Code RL 为 54 个，Search RL 为 51 个，但两者在工作流环节上的变化方向相反：Search RL 在检索和计算环节更好、执行与交付环节更差（表 6，执行与交付每百次尝试少满足 13.2 条要求，其中新增的 40 条未满足要求里有 32 条涉及缺失文件）。

## 五、潜在应用与已落地应用

**潜在应用**（论文第 9 节和模型卡所述方向）：

- 辅助医生做证据检索与综合、查询电子病历做队列统计、执行预授权等行政与临床工作流。
- 临床研究辅助，论文计划从回顾性队列研究开始（把研究问题转成入排标准、查询授权数据、执行分析并解读）。
- 作者的未来工作还包括专科推理、跨就诊的连续照护、推理预算与执行可靠性等。

**已落地情况（我实际查到的）**：

- **作者自己的发布**：[HF 模型页](https://huggingface.co/inclusionAI/LingSante-3.1-flash)，MIT 许可证，创建于 2026-11-19，早于论文上线（12-10）；截至 2026-12-18 查询，显示约 6.3k 下载、229 个点赞。模型卡给出 SGLang 与 vLLM 的部署方式，并附有 [ModelScope](https://www.modelscope.cn/models/inclusionAI/LingSante-3.1-flash) 链接，还有一个 Computrix API 入口。模型卡声明：仅用于研究和评估，不是医疗器械，不得作为诊断、处方或治疗的独立依据。
- **作者的同系列发布**：[LingSante-3.1-air-VL](https://huggingface.co/inclusionAI/LingSante-3.1-air-VL) 多模态版本、[LingSante-3.1-flash-MXFP4](https://huggingface.co/inclusionAI/LingSante-3.1-flash-MXFP4) 量化版、[LingSante-Pulse](https://github.com/inclusionAI/LingSante-Pulse)（约 92 星）和 [MedGuard](https://github.com/inclusionAI/LingSante-MedGuard)（约 21 星），星数同为截至 2026-12-18 查询。这些并不是本论文的内容，只说明该系列在持续发布。
- **第三方量化与适配**：HF 上能搜到 Xylolabs 的 [NVFP4 版](https://huggingface.co/Xylolabs/LingSante-3.1-flash-NVFP4) 和 GGUF 版（后者截至 2026-12-18 查询约 5.3k 下载）、EXL3 量化、以及面向 DGX Spark 的 GitHub 仓库等社区复用；我只确认了这些页面存在及下载量，没有验证其质量或速度声明。
- **独立评测**：HF 搜索结果中有一份 [AIxScience-EVAL 的 LingSante-3.1-Benchmark 仓库](https://github.com/AIxScience-EVAL/LingSante-3.1-Benchmark)，我没有读取内容，不能当作验证结论。模型卡自称在 InclusionMed 基准上总分 45.064、在 23 个模型配置里排第五，这是作者自报；我没有找到独立复现。
- **临床或生产落地**：论文和我检索到的公开页面都没有显示在真实医院里投入使用的案例，模型卡也明确不建议用于独立临床决策。

## 六、网络上的讨论与评价

我实际检索了下列渠道，只记录看到的别人的内容：

- [Hugging Face 论文页](https://huggingface.co/papers/2612.16318)：论文提交者 Ocean1497 贴了摘要；用户 bleaki 问了一个问题：大模型处理兽医工作（尤其是外来物种）和人类医学有何差别（页面上无人回答）；用户 motazalqaoud 提问：EHR-Complex 的训练模板和患者是否与测试题分开，因为 74.4 对 74.2 只领先 0.2 分，想知道对没见过的题型有多少收益能迁移；Ocean1497 回复称源数据、记录和模板与评测是分开的。另有一条评论被标为垃圾信息而隐藏，一条是 Librarian Bot 的自动推荐。
- [HF 模型页讨论区](https://huggingface.co/inclusionAI/LingSante-3.1-flash/discussions)：两个帖子。其一是用户 eleius 希望出 127B 左右、适合本地使用的版本，并说 GGUF 通常会很快有人提供；官方账号 sheilashenyue 回复给出 MXFP4 版本，并说明用的是对路由专家做 MXFP4 的 RTN 后训练量化。其二是机器人 nielsr 提的元数据 PR（加 moe 标签和 `library_name`）。
- Hacker News（Algolia 搜索）：一条 2026-11-23 的投稿 [Ant Group open-sources LingSante-3.1, a 560B MIT-licensed medical model](https://news.ycombinator.com/item?id=50615432)，2 分，没有评论；另有一条评论在 MedGemma 的帖子里顺带推荐它（「如果你有 GPU，可以看看这个更大的、大概也是医学的模型」），在 [GPT-6.3 Astra 的帖子](https://news.ycombinator.com/item?id=50857431) 里还有人在模型发布时间表里提到它。没有实质性的技术讨论。
- 媒体：[量子位的报道](https://www.qbitai.com/2026/11/512017.html)（2026-11-23，我读到了正文）介绍了 LingSante 系列，并提到多数性能数字来自厂商自测、未经独立验证；作者的小规模手工试用中，flash 给出的血钠纠正上限建议比指南值更保守。另有 [MarkTechPost](https://www.marktechpost.com/2026/11/28/ant-group-lingsante-3-1-flash-open-source-medical-ai/)、[AI Weekly](https://aiweekly.co/alerts/ant-open-sources-lingsante-31-flash-a-560b-medical-moe)、[Towards AI](https://pub.towardsai.net/this-560b-parameter-ai-model-is-designed-for-long-horizon-medical-tasks-25c577d61014) 等页面出现在搜索结果里，其中 MarkTechPost 和 Towards AI 返回 403，我没能读到正文，因此不转述其内容。搜索摘要还提到有页面引用 Artificial Analysis 的 MLCR-AA 长上下文医学测试给出 23.3%，我没有找到原始页面，不作为结论。
- [alphaXiv 页面](https://www.alphaxiv.org/abs/2612.16318) 能打开，但我没有提取到用户评论内容。
- Reddit 和 X：用 curl 带浏览器 User-Agent 访问时没有得到可用结果，因此无法确认这两个平台上是否有讨论；知乎和微信公众号我只做了网页搜索，没有看到针对这篇论文的讨论。

## 七、思维导图

```mermaid
mindmap
  root((LingSante-3.1-flash 医疗开源 MoE 模型))
    研究背景与问题
      医疗任务从答题走向长程执行 需要追问 查询 行动的闭环 推理 检索 执行要在同一任务里整合
    模型与预训练
      混合线性 MoE 560B 总参数 25B 激活
        63 层 KDA 加 9 层 gated MLA 比例 7:1 512 路由专家 激活 8 个 1M 上下文
      2.4T token 医学语料 指南 教科书 病例报告 学术文献
    医学推理与职业行为对齐
      复杂推理
        ECM 证据到能力匹配 MEDPAR 六类指南家族
        MedXpertQA-Text 59.59 对 52.16
        RA-Toggle 公式 1 2 输出长度降低 21.28%
      职业行为对齐
        行为矩阵 原则乘查询类型
        样本 1700 扩到 8476 HB-Pro 41.53 到 59.00
        成对长度控制 公式 4 5 λ=0.1
    智能体任务与训练
      医疗智能体
        问诊模拟与 EHR-Complex SQL 查询 MIMIC-IV 路径编译为模板
        FHIR 工作流与预授权依赖图 沙箱验证 空工作区零分
        PhysicianBench 51.0% 到 58.33%
      长程智能体训练
        工具环境进化 多条件交集 未来偶发 联合约束
        SWE 反作弊 987 种子减到 883
        终端进度奖励 公式 6 TB4.0 25.92% 到 30.16%
        多智能体报告门控 公式 9 步数少 39.5%
    多教师蒸馏
      MOPD 学生在线轨迹 教师打分 公式 10
      E-MOPD 成功轨迹去掉负系数 公式 11 并用公式 12 监督份额调采样比例与权重
      15 项评测 11 胜 1 平 3 负
    实验与局限
      表 1 共 34 个基准
        EHR-Complex 74.40 PatientAgentBench 4.722 第一
        Terminal-Bench 4.0 仅 26.5
      Code RL 迁移 GPQA-Diamond 加 5.6 个百分点
      作者承认专家级推理与专业产出仍有差距
```
