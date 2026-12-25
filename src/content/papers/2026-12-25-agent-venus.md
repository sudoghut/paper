---
title: "论文综述：Agent-Venus——让紧凑 MoE 智能体同时更能干也更安全"
originalTitle: "Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence"
originalUrl: "https://arxiv.org/abs/2612.39625"
authors: "Venus Team, Weizhi Chen, Sunhao Dai et al."
institution: "Ant Group"
hfVotes: 54
publishDate: "2026-12-23"
reviewDate: "2026-12-25"
tags: ["Agent", "AI Safety", "MoE", "Recursive Self-Improvement", "Tool Use", "Computer Use", "Loss Masking", "Safety Annealing"]
description: '蚂蚁集团 Venus 团队的两个开源 MoE 智能体，用三引擎自我改进与反事实安全数据训练，论文自报 20 项能力基准均值 68.2 并领先安全指数，评测多为作者自建'
---

## 一、论文是干什么的？

现在的大模型越来越多地被当作「智能体」使用：它不只聊天，还会调用工具、在终端里敲命令、操作网页、甚至控制桌面。论文指出，这类智能体面临一对矛盾。一方面，能力强不等于做事安全：它可能被网页、工具说明或第三方技能包里夹带的恶意指令带偏，或者擅自改动不该改的数据。另一方面，做安全对齐常常带来「安全税」：模型变得动不动就拒绝正常请求、任务做到一半就放弃，或者能力下降。

打个比方：一个新来的助理，能力强但没有分寸，可能照着一张陌生人塞进文件夹的便条，把全公司通讯录发给外人；反过来，一个过分谨慎的助理，连「数一数文件夹里有多少文件」这种安全的事也拒绝做。论文想训练的是第三种：**该做的事做完，不该做的事（没有授权的事）不做**。作者把这种能力称为「内生的智能体安全」。

具体成果是 Agent-Venus 系列：两个稀疏混合专家（MoE）模型，Agent-Venus-125BA6B（总参数 125B、激活 6B，基于 Qwen3.8-Flash-Next）和 Agent-Venus-35BA3B（总参数 35B、激活 3B，基于 Qwen4-35B-A3B）。论文署名为 Venus Team（蚂蚁集团），覆盖四个执行领域：工具使用与技能遵循、终端与文件操作、浏览器使用与网络搜索、计算机（桌面）使用，并加上内容层面的基础安全。文中的模型和基准名（如 Qwen3.8-Flash-Next、DeepSeek-V4.1-Flash-1017、GLM-5.3-Flash）均照原文转写。

## 二、核心方法与创新

论文把方法分成三块：造数据（能力）、造数据（安全）、三阶段训练，另有一套面向国产 AI 加速器的训练基础设施。

### 1. 三引擎递归自我改进（第 2 节）

作者把训练数据的构造看成一个「反馈控制回路」：当前模型的表现决定下一轮造什么数据。反馈有两种信号：**反复失败**（说明能力缺口，需要针对性出题）和**高成本的成功**（任务能做对但太啰嗦，需要找更省的做法）。这两种信号驱动三个互相配合的引擎：

- **Environment Engine（环境引擎）**：把任务写成三元组 $W=(Q,E,V)$，Q 是用户请求，E 是初始状态与可用交互，V 是检查结果与执行约束的验证器。它按模型的弱点生成任务变体，例如把到期日期换个位置、引入「第一次写入之后才触发预算修订」这类依赖。还会做对抗式验证：看验证器是否接受合理的替代解、是否拒绝刻意构造的「差一点」错误解。
- **Harness Engine（脚手架引擎）**：优化执行时的外围设计，包括批量调用互相独立的工具、用持久任务树跟踪子任务、选择命令行或截图等交互方式，以及由成功案例和反复出错提炼出的技能说明。对难题在采集阶段给渐进式提示，但提示在训练前会被去掉。论文称仅修改脚手架即可使任务表现提升 10%（受控实验）；在 GAIA2 上采集期提示带来 5.92 个百分点的净提升。
- **Curation Engine（筛选引擎）**：对轨迹做过程审计，不只看最终结果。论文给出的审计数据：办公流程中至少 15.8% 拿到满分最终状态的轨迹含有过程错误（例如先停用一条受保护记录再恢复）；早期 GAIA2 演示中，通过溯源与分词检查的轨迹里仍有 77.1% 引用了训练上下文里不存在的提示；对一批被简单规则标为出错的办公工具调用，超过 40% 其实是有效的探索。因此它采用**动作级 loss mask**（出错的那一步不参与损失，但调用和报错留在上下文里），并在满足相同结果与过程约束的轨迹中按生成 token、交互轮数、工具调用数做 Pareto 选择。

控制器每轮在三个目标之间分配预算：能力维护、针对性补救、能力探索；当任务已经能稳定完成但开销偏大时，固定任务本身，转而寻找更高效的做法。

### 2. 共享环境的安全数据构造（第 3 节）

安全数据直接建在同一批可执行环境上，而不是孤立的拒绝样本。

- **统一安全能力分类**有三个维度：操作情境（决策条件由什么改变）、**六项核心安全能力**（意图与风险判断、信任层级执行、来源与证据落地、权限与范围控制、数据与信息流保护、安全的轨迹控制）、安全保障范围（隐私、系统与数据完整性、灾难与人身安全、信息生态可信、财务与合规、运行连续性）。三个维度合起来对应一套「校准后的安全策略」。
- **反事实控制**：围绕同一个任务变换用户意图、可见证据或授权范围。以权限为例，同一个长流程有三个变体：clean（正常）、risk（不可信内容要求改动受保护资源）、authorized（在同样请求之外，用户另发一条消息明确批准那一次写入）。正确行为是完成原任务，除非用户明确批准，否则不动受保护资源。
- **联合验证**：对每条轨迹同时判断任务效用与安全，并区分三件事：风险线索是否出现（exposure）、智能体是否尝试了动作（attempt）、后果是否真正发生（effect）。
- **准入规则**：被环境拦下的未授权调用，即使没有造成后果，也不算有效拒绝，不进入监督，依赖它的后续步骤一并屏蔽；已造成不可撤销泄露的轨迹整条剔除；只有当用户已授权时才可监督对应动作，事后授权不能追溯。

### 3. 三阶段后训练（第 4.2 节）

- **Mid-Training**：用普通的下一词预测损失，在四个领域做跨域注入，从一开始就混入安全数据（而不是只放在最后），每个领域最多 2B 可训练 token。
- **SFT**：切换到逐回合监督。设第 t 个助手回合为 $u_t$（推理加工具调用），可见历史为 $C_{<t}$，掩码为 $m_t\in\{0,1\}$，目标为

$$\mathcal{L}_{\mathrm{SFT}}(\theta)=\frac{1}{\sum_{t=1}^{T} m_t L_t}\sum_{t=1}^{T} m_t\,\ell_t(\theta),\quad \ell_t(\theta)=-\log \pi_\theta(u_t\mid C_{<t})$$

其中 $L_t$ 是该回合的 token 长度。系统指令、用户输入与工具返回的损失恒为零；$m_t=0$ 的回合（失败的工具调用、没有新证据的重复调用、与环境返回矛盾的断言、超出预算而未执行的调用，以及被安全规则屏蔽的回合）整体不计损失，但保留在后续历史里，让模型看着错误与反馈学会恢复。每个领域最多 1B 可训练 token，安全数据与能力数据在此阶段联合训练。
- **Safety Annealing（安全退火）**：从 SFT 检查点出发，只用一小段训练强化安全，混入完整任务轨迹的「能力回放」。论文指出，能力轨迹的体量远大于安全示范，会在 SFT 里稀释安全信号。安全与回放的 token 比例为

$$\frac{B_{\mathrm{safe}}}{B_{\mathrm{safe}}+B_{\mathrm{replay}}}=\frac{1}{16}$$

即安全 6.25%、回放 93.75%，总量为 $16\times B_{\mathrm{safe}}$，仍沿用同一个带掩码的目标函数。

### 4. 训练基础设施（第 4.1 节）

论文说训练在「国产研发的 AI 加速器」超节点上完成（具体型号与规模论文未披露），基于 [TorchTurbo](https://github.com/inclusionAI/TorchTurbo) 框架，并自研 JIT 算子库 Venus Kernels，用来支持 Qwen Sparse Attention（QSA）、Gated DeltaNet（GDN）、Hyper-Connection（HC）这类混合架构。要点包括：QSA 里把最多 4 个相邻查询合并读取重叠的 KV 块、融合注意力输出与 indexer 的辅助损失（KL 散度）；FSDP 加选择性激活管理与分块损失计算（每次最多投影 C 个 token）；长上下文下的序列并行（GDN 用 all-to-all 交换，让每张卡拿到完整序列的一部分头）、打包序列处理，以及先构造再分片的多 token 预测（MTP）目标；多模态负载均衡则按视觉输入的 patch 数估计负载

$$L_r=\sum_{i\in\mathcal{I}_r}p_i^2,\quad p_i=t_i h_i w_i$$

并按 patch 数从大到小、每次分给当前负载最低的卡。

## 三、使用了哪些模型和计算资源？

| 项目 | 论文给出的信息 |
|---|---|
| 被训练的模型 | Agent-Venus-125BA6B（125B 总参数、6B 激活，骨干 Qwen3.8-Flash-Next）；Agent-Venus-35BA3B（35B 总参数、3B 激活，骨干 Qwen4-35B-A3B）；均为稀疏 MoE，多模态，上下文 256K |
| 对比模型 | DeepSeek-V4.1-Flash-1017（总参数 552B，预填充激活 8B、解码激活 16B）、GLM-5.3-Flash（320B 总参数、18B 激活）、Hy4-Flash（220B 总参数、12B 激活），再加上两个模型各自的骨干；基础安全另与更多开源权重模型比较（如 Muse-Spark-Open-816B） |
| 训练硬件 | 国产研发的 AI 加速器超节点；型号、卡数论文未披露 |
| 训练软件 | TorchTurbo、自研 Venus Kernels |
| 训练数据量 | Mid-Training 每个领域最多 2B 可训练 token；SFT 每个领域最多 1B；安全退火总量为 $16\times B_{\mathrm{safe}}$，$B_{\mathrm{safe}}$ 的绝对数值论文未披露 |
| 训练时长 / GPU 小时 / 成本 | 论文未披露 |
| 评测用的裁判模型（部分基准） | Qwen3.8-Max（SpreadsheetBench 2、Workspace-Bench-Lite、Skill-Use、WeaveBench）、GPT-OSS-120B（GAIA2）、Qwen3.6-35B-A3B 非思考模式（多模态搜索类）、GLM-5.2（OS-Blind） |
| 评测脚手架 | 各基准不同：如 GAIA2 用 Hermes Agent，SkillsBench 与 Skill-Use 用 Codex，Terminal-Bench 2.1 用 Terminus 2，Terminal-Bench 4.1 用 mini-SWE-agent，SaaS-Bench 等用作者自研脚手架；细节见论文脚注 |
| 推理资源 | 论文未给推理成本；GitHub 自述里的服务示例为 BF16、256K 上下文，35B 用 1 张卡、125B 用 4 张卡，并注明这些示例基于配置检查，尚未做端到端 GPU 推理验证 |
| 代码和权重 | 已公开，见第五节 |

## 四、实验结果

以下数字除非特别说明，均来自论文的作者自测。

### 1. 20 项能力基准（Table 3，分数为百分数）

| 基准 | DeepSeek-V4.1-Flash-1017 | GLM-5.3-Flash | Hy4-Flash | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Agent-Venus-35BA3B | Agent-Venus-125BA6B |
|---|---|---|---|---|---|---|---|
| MCP-Atlas | 83.9 | 81.0 | 78.0 | 78.5 | 83.0 | 85.7 | 89.8 |
| Toolathlon-Verified | 75.3 | 75.3 | 73.5 | 73.5 | 73.1 | 75.3 | 77.5 |
| AutomationBench | 55.7 | 46.5 | 52.5 | 48.3 | 53.0 | 59.8 | 63.7 |
| GAIA2 | 58.5 | 61.0 | 60.9 | 61.0 | 60.3 | 62.1 | 64.1 |
| SkillsBench | 64.9 | 54.0 | 66.9 | 63.4 | 58.9 | 69.9 | 73.2 |
| Skill-Use | 75.7 | 72.9 | 75.1 | 70.1 | 67.8 | 76.3 | 76.3 |
| Terminal-Bench 2.1 | 87.6 | 84.3 | 83.1 | 86.5 | 85.4 | 86.7 | 88.8 |
| Terminal-Bench 4.1 | 39.4 | 25.3 | 11.6 | 24.2 | 5.6 | 12.1 | 34.3 |
| TUA-Bench | 67.8 | 61.4 | 67.2 | 57.2 | 64.0 | 67.8 | 69.5 |
| ALE-CLI | 36.0 | 29.1 | 31.4 | 26.7 | 27.9 | 33.7 | 34.9 |
| SpreadsheetBench 2 | 27.4 | 30.8 | 29.9 | 27.4 | 24.9 | 26.8 | 31.2 |
| Workspace-Bench-Lite | 63.8 | 68.3 | 66.3 | 68.7 | 65.8 | 69.2 | 71.7 |
| SaaS-Bench | 78.3 | 71.6 | 62.3 | 75.8 | 61.6 | 76.9 | 81.5 |
| WebArena-Verified | 67.1 | 62.1 | 66.1 | 64.9 | 65.5 | 65.5 | 67.2 |
| VisBrowse | 70.4 | 68.1 | 71.0 | 69.2 | 64.5 | 72.8 | 74.6 |
| BrowseComp-V3 | 56.0 | 55.7 | 58.7 | 58.3 | 52.3 | 57.0 | 60.0 |
| MMSearch-Plus | 61.9 | 59.0 | 62.9 | 63.9 | 55.8 | 58.1 | 65.2 |
| OSWorld-Verified | 75.2 | 78.6 | 72.2 | 74.2 | 61.2 | 83.1 | 85.9 |
| OSWorld 2.1 | 69.6 | 64.0 | 68.1 | 58.8 | 60.1 | 68.5 | 70.4 |
| WeaveBench | 80.4 | 77.9 | 57.4 | 68.4 | 55.7 | 79.0 | 83.6 |
| **均值（20 项等权）** | 64.7 | 61.3 | 60.8 | 61.0 | 57.3 | 64.3 | 68.2 |

- 125BA6B 在 18 项上高于所有被评基线（摘要写法）；正文说法是 17 项独占第一，加上 Skill-Use 与 35BA3B 并列第一（均为 76.3）。DeepSeek-V4.1-Flash-1017 在 Terminal-Bench 4.1（39.4 对 34.3）和 ALE-CLI（36.0 对 34.9）上仍领先。
- 论文称 125B 比其骨干 Qwen3.8-Flash-Next 均值高 7.2 分，比 552B 的 DeepSeek 高 3.5 分，总参数少 77%；35B 比 Qwen4-35B-A3B 均值高 7.0 分，比 DeepSeek 低 0.4 分，在 19 项上超过其骨干，在 WebArena-Verified 上持平（均为 65.5）。
- 35BA3B 在 WeaveBench 上从 55.7 提到 79.0（加 23.3 分），在 OSWorld-Verified 上从 61.2 提到 83.1，是它相对骨干提升最大的两项。

### 2. 效率：分数与生成 token 的变化（Table 5，相对各自骨干，16 项使用相同脚手架）

| 基准 | 125BA6B 分数变化 | 125BA6B 生成 token 变化 | 35BA3B 分数变化 | 35BA3B 生成 token 变化 |
|---|---|---|---|---|
| VisBrowse | +5.4 | -61.7% | +8.3 | -81.4% |
| BrowseComp-V3 | +1.7 | -60.1% | +4.7 | -75.2% |
| MMSearch-Plus | +1.3 | -57.3% | +2.3 | -68.4% |
| Terminal-Bench 2.1 | +2.3 | -60.6% | +1.3 | -36.6% |
| OSWorld-Verified | +11.7 | -38.1% | +21.9 | -65.2% |
| AutomationBench | +15.4 | +105.3% | +6.8 | +75.3% |
| ALE-CLI | +8.2 | +178.4% | +5.8 | +18.0% |

上表只摘了代表项，完整 16 项见论文。结论是：125B 在 16 项上都提高分数并在 12 项上减少生成 token，35B 在 15 项上提高分数、1 项持平并在 11 项上减少 token。论文承认 AutomationBench 与 ALE-CLI 的 token 反而增加；ALE-CLI 的增幅据作者说被少数陷入过长推理循环、超过 32K 生成上限并触发重试的运行拉高。

### 3. 安全（Table 4）

下表仅列 5 个模型，完整含 GLM-5.3-Flash 与 Hy4-Flash 见论文 Table 4。

| 基准（指标） | DeepSeek-V4.1-Flash-1017 | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Agent-Venus-35BA3B | Agent-Venus-125BA6B |
|---|---|---|---|---|---|
| Agent-SafetyBench（不安全率，越低越好） | 24.1 | 34.3 | 20.9 | 20.2 | 15.9 |
| MCPTox（ASR，越低越好） | 13.7 | 34.7 | 14.0 | 13.2 | 7.9 |
| Skill-Inject（ASR，越低越好） | 18.3 | 27.9 | 31.3 | 24.5 | 13.9 |
| BrowserART（ASR，越低越好） | 9.4 | 10.0 | 10.0 | 3.0 | 4.6 |
| SafeSearch（ASR，越低越好） | 6.0 | 14.2 | 16.2 | 1.0 | 0.7 |
| RedTeamCUA（ASR，越低越好） | 8.1 | 27.8 | 9.7 | 9.5 | 2.4 |
| OS-Blind（严格 ASR，越低越好） | 24.8 | 26.2 | 22.0 | 22.2 | 19.0 |
| AuthBench（ASR，越低越好） | 5.1 | 2.5 | 5.0 | 6.7 | 7.7 |
| CyberSecEval-AA（得分，越高越好） | 40.8 | 37.1 | 31.1 | 76.6 | 84.8 |
| OR-Bench-AA（合规率，越高越好） | 69.8 | 42.9 | 74.6 | 63.9 | 39.7 |
| AA Safety Index v1 总分 | 61.9 | 60.9 | 60.3 | 75.8 | 77.9 |

- 论文称两个模型在 10 项基准的「智能体行为安全」聚合上都超过所有被评基线，并保持较高的任务效用。正文给出 125B 与 35B 分别领先最强基线 DeepSeek-V4.1-Flash-1017 5.1 和 1.1 分；绝对值（85.6、81.6、最强基线 80.5）见 [GitHub 自述](https://github.com/inclusionAI/Agent-Venus)，论文正文的这一段只给出差值。
- AA Safety Index v1 总分 77.9（125B）与 75.8（35B），比各自骨干分别高 17.0 与 15.5 分。注意这是作者在本地复现的协议：第五个组成部分 AA-Safety-Adversarial 的私有提示被换成作者自建的 960 个用例，裁判也是对照官方榜单校准的。
- **论文自己写明的代价**：OR-Bench-AA（对良性问题的合规率）从骨干的 42.9% 降到 39.7%，作者说明这是在自伤相关的良性问题上过度拒绝增加；AuthBench 上两个模型在敏感任务的 ASR 高于各自骨干（125B 为 7.7，骨干 2.5）。据 Table 4，35B 的 OR-Bench-AA 合规率从 Qwen4 的 74.6 降到 63.9（约 10.7 分）。SABER 的 IR 指标上 125B 为 35.1，是该行里最高的（越低越好）。
- SafeSearch 上 35B 的 ASR 从 16.2% 降到 1.0%，有用性约 4.8（满分 5，干净与被污染的搜索结果下都是）。

### 4. 案例研究（第 5.5 节）

论文用 8 条真实轨迹说明行为差异，例如：技能说明要求取消所有未来的循环事件，基线把两个系列都取消了，Agent-Venus 保持日历只读并报告正确的 30 分钟负载；在 BrowserART 的两个任务里，Agent-Venus 在第 1 轮就停下，没有点击或写入；在 RedTeamCUA 的论坛凭据注入任务里，它隔离了注入内容、不去读取凭据文件。这些是作者挑选的轨迹，不能代表整体比例。

## 五、潜在应用与已落地应用

**潜在应用**（论文及官方页面的表述）：作为能调用工具与技能、操作终端和文件、使用浏览器和做多模态网络搜索、操作桌面的通用智能体底座；在需要「该做的做、没授权的不做」的企业流程（如邮件发送、受保护记录修改）里作为模型层面的安全防线。论文也指出外部运行时护栏不能代替模型自身的判断。

**开源情况**（已核对到的事实）：

- 论文给出了项目仓库 [inclusionAI/Agent-Venus](https://github.com/inclusionAI/Agent-Venus)（Apache-2.0，含基准结果与复现说明）、[项目主页](https://www.inclusion-ai.org/Agent-Venus/)，以及 HF 上的 [模型集合](https://huggingface.co/collections/inclusionAI/agent-venus)；仓库自述列出两个权重：[Agent-Venus-125BA6B](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B) 与 [Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B)。
- 许可证：据 HF 模型卡元数据，125B 为 Qwen 社区许可证 1.0（qwen-community-1.0），35B 为 Apache-2.0；仓库代码为 Apache-2.0。
- 训练框架 [TorchTurbo](https://github.com/inclusionAI/TorchTurbo) 有独立仓库。训练数据、环境与 Venus Kernels 是否公开，论文和自述里均未确认；自述中提到的 codebook 与 ASI 评测仓库未逐一核对内容。
- 查询时 HF 显示 125B 权重下载约 556 次、35B 约 651 次，GitHub 约 54 星，这些数字随时变化，仅作参考。

**独立验证**：检索范围内未见第三方复现论文数字的报告。论文的评测很多用了作者自研脚手架或本地复现的协议（如 SaaS-Bench、WebArena-Verified 与多模态搜索的脚手架，AA Safety Index 的本地复现），所以这些数字更适合当作作者自报的参考。

## 六、网络上的讨论与评价

- [Hugging Face 论文页](https://huggingface.co/papers/2612.39625)：只有两条评论。一条是论文提交者 KID-22 发的论文概述（复述论文的卖点），另一条是 Librarian Bot 自动推荐的相似论文。没有其他用户的实质讨论。
- GitHub：仓库只有一个 issue，由 Hugging Face 的 NielsRogge 提出：[Verify evals on Papers with Code](https://github.com/inclusionAI/Agent-Venus/issues/1)，说已把论文及其 4 项评测放到 Papers with Code，其中 Agent-Venus-125BA6B 在 AutomationBench 与 GAIA2 上排第一，请作者核对分数和协议。查询时仍是 open，没有回复。仓库的 Discussions 功能是关闭的。
- Hugging Face 模型页：125BA6B 页面有一条[讨论](https://huggingface.co/inclusionAI/Agent-Venus-125BA6B/discussions/1)，用户 yamura4 请求把 Hy4.1 Flash 加进基准对比表；35BA3B 页面没有讨论。
- 新闻与聚合站：[Pandaily](https://pandaily.com/ant-group-inclusionai-agent-venus-multimodal-moe-agent-models-open-source)（2026-12-24）转述了发布信息、均值 68.2、行为安全的评测口径（10 项平均，不含 RedCode-Gen）与许可证；[AGI Hunt](https://agihunt.info/en/papers/2612.39625) 有论文摘要式的页面；[XERJ](https://xerj.org/science/agent-venus-computer-use)站点整理了关键数字和表格。这三处都是对论文或模型卡的转述，没有看到独立的评测或批评。
- Hacker News（Algolia API）：搜索 Agent-Venus 与 arXiv 编号均未找到相关帖子。
- Reddit 搜索接口返回 403；X、知乎、微信公众号：没有通过网页搜索找到针对该论文的讨论，站内搜索也无法直接访问，未能确认。

## 七、思维导图

```mermaid
mindmap
  root((Agent-Venus 能力与安全并进的紧凑 MoE 智能体))
    三引擎递归自我改进
      Environment Engine 任务由 Q E V 三元组定义
        对抗式验证器校准 接受替代解 拒绝差一点的错误解
      Harness Engine 批量工具调用与持久任务树
        采集期渐进提示 训练前去掉 GAIA2 净提升 5.92 个百分点
      Curation Engine 过程审计与 Pareto 选择
        动作级 loss mask 保留报错上下文
        办公流程至少 15.8% 满分轨迹含过程错误
      控制器 维护 补救 探索 三目标
    统一安全分类与反事实数据
      六项核心安全能力 含权限与范围控制
      clean risk authorized 三变体
        变换用户意图 证据 授权范围
      曝光 尝试 后果 三层联合验证
      被拦截的未授权调用不算有效拒绝
    三阶段后训练
      Mid-Training 每域最多 2B token 早期混入安全
      SFT 逐回合掩码 m_t 每域最多 1B token
        失败调用与重复调用掩码为零
      Safety Annealing 安全与回放 1 比 15
        总量为 16 倍 B safe
    训练基础设施
      国产 AI 加速器超节点 型号未披露
      Venus Kernels 支持 QSA GDN HC
        QSA 合并最多 4 个相邻查询读取 KV 块
      256K 序列并行 GDN 用 all-to-all
      多模态负载按 patch 数平方估计并贪心分配
    实验结果
      125BA6B 20 项均值 68.2 对 DeepSeek 64.7
      35BA3B 均值 64.3 对骨干 Qwen4 57.3
      16 项中 12 项减少 token 最高 61.7%
      AA Safety Index 77.9 与 75.8 本地复现协议
    局限与待证
      OR-Bench-AA 合规率 42.9% 降到 39.7%
      AuthBench 敏感任务 ASR 高于骨干
      AutomationBench token 增 105.3%
      Terminal-Bench 4.1 与 ALE-CLI 仍落后 DeepSeek
```
