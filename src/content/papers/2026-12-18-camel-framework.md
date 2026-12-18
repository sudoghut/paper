---
title: "论文综述：CAMEL Framework——面向智能体规模化的开源多智能体框架技术报告"
originalTitle: "CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications"
originalUrl: "https://arxiv.org/abs/2612.18082"
authors: "Guohao Li, Wendong Fan, Ziyi Yang, et al."
institution: "CAMEL-AI.org"
hfVotes: 41
publishDate: "2026-12-11"
reviewDate: "2026-12-18"
tags: ["Multi-Agent", "Agent Framework", "Workforce", "Scaling Laws of Agents", "MCP", "RL Environment", "Toolkit", "Open Source"]
description: '开源多智能体框架 CAMEL 的技术报告：四条设计原则、Workforce 协作引擎、浏览器与终端工具包、RL 环境，并在 30 多个基准与应用上做了验证'
---

## 一、论文是干什么的？

这是一篇**框架技术报告**，不是提出某个新算法的论文。CAMEL 是一个从 2023 年开始开发的开源多智能体（multi-agent）框架（GitHub 仓库 [camel-ai/camel](https://github.com/camel-ai/camel)，Apache-2.0 协议）。这份报告把它三年多来积累的组件、接口和用它搭建的各种系统，系统介绍了框架的组件、接口和相关应用。arXiv v1 的作者栏共 166 位（以 CAMEL-AI.org 开头，Guohao Li、Wendong Fan、Ziyi Yang 为带头人，高级顾问含 Bernard Ghanem 和 Philip Torr），目前只看到 v1，没有版本差异可比。

打个比方：如果把「让多个大模型分工协作完成任务」比作开一家公司，那么 CAMEL 提供的就是一整套办公基础设施——员工（Agent）、员工的大脑（Model）、记事本（Memory）、办公工具（Tool），以及负责拆分任务、派活、验收的项目经理（Workforce）。作者说，他们的使命是做一个「研究基础设施」，用来寻找 **智能体的规模定律**（scaling laws of agents）。作者**假设**这种规律来自三个维度：智能体的数量、环境的丰富程度，以及智能体通过与环境交互不断进化。需要特别说明：论文在附录的局限性部分明确承认，**这篇论文并没有严格证明这样的定律**，只是给出了一些初步证据。

报告围绕四条设计原则展开：

- **可进化**（Evolvability）：智能体可以通过数据生成、与环境交互，以及强化学习或监督学习持续改进。
- **可扩展**（Scalability）：目标是能构建百万级智能体的系统。
- **有状态**（Statefulness）：把智能体的上下文当作状态转移过程来管理，支持动态记忆。
- **代码即提示**（Code-as-prompt）：每一行代码和注释都相当于提示词，人类和智能体都能读懂。

此外，报告声称在 30 多个基准和应用上验证了框架的通用性（这个数字是论文自己的说法）。

## 二、核心方法与创新

### 1. 两个入口：ChatAgent 和 Workforce

- **ChatAgent**：单智能体的基本单元，初始化时配置四样东西——系统消息（角色）、模型、工具、记忆；运行时通过 `step` / `astep` 做迭代（读取记忆、带上工具说明请求模型、执行工具、把结果写回记忆），还支持用 `response_format` 输出结构化结果、用 max iteration 限制 ReAct 推理步数。
- **Workforce**：多智能体协作引擎。内部有三类核心角色：协调者（coordinator agent）负责把子任务派给最合适的工人，任务智能体（task agent）负责分解任务，新工人模板（new worker agent）用于动态创建工人。工人可以是单个智能体，也可以是「用户加助手」的角色扮演对。任务被分解成树状结构，子任务失败时可以重试、重新规划、换人，或者创建新工人；各子任务的结果最后逐步汇总。工人之间通过**异步通信通道**取任务、交结果。

### 2. 核心组件（模型、记忆、工具）

- **模型**：统一的 `BaseModelBackend` 接口，通过 `ModelFactory.create` 可调用 40 多个模型（OpenAI、Anthropic、Gemini，以及 Ollama、vLLM 等本地部署），还有 `OpenAICompatibleModel` 基类用于快速接入兼容 OpenAI 接口的新服务商。
- **记忆**：由可组合的积木拼成，例如 `VectorDBBlock`（对接 Neo4j、Chroma、Qdrant 等）、`ScoreBasedContextCreator`（按相关性打分裁剪上下文）、`LongtermAgentMemory`（跨会话持久记忆）。还有两种上下文工程手段：上下文摘要，以及把重复任务的解题步骤存成 markdown 文件的 `WorkflowMemoryManager`。
- **工具**：每个工具是一个 `FunctionTool`（Python 函数加 OpenAI 风格的 schema，没有 schema 时从函数签名和 docstring 自动生成），多个工具可以打包成 `BaseToolkit`；也支持「外部工具」，即把调用请求交还给宿主程序去执行。

### 3. 基础组件与特色工具包

- **数据加载**：10 多个加载器，覆盖 20 多种文件格式和数据源。
- **RAG**：`HybridRetriever` 把稠密向量检索与 BM25 用 Reciprocal Rank Fusion（RRF）融合，`CohereRerankRetriever` 用交叉编码器重排，统一封装在 `AutoRetriever` 里。
- **Agent 即 MCP**：既能通过 `MCPToolkit` 消费外部 MCP 服务，也能把任何 toolkit 甚至整个智能体作为 MCP 服务器暴露给 Claude Desktop 等客户端。
- **代码执行工具包**：六种后端（`internal_python`、`subprocess`、`docker`、`jupyter`，以及云端的 e2b 和 microsandbox），支持导入白名单和 `action_space` 限制可调用函数。
- **浏览器工具包**（`HybridBrowserToolkit`）：Python 加 TypeScript 的混合架构，通过 WebSocket 通信；同时提供文本 DOM 快照和带 Set-of-Mark 标注的截图，对动态页面有引用恢复机制，共 23 个专用工具。
- **终端工具包**：支持阻塞与非阻塞命令执行，以及与长时间运行的进程交互，默认本地，也可挂接 Docker 容器。

### 4. 应用、生命周期控制、数据与环境

- **应用组件**：知识图谱管线（抽取、去重、图数据库存储、图加向量的混合 RAG）、Discord 和 Slack 机器人、基于 OWL（Optimized Workforce Learning）的 GUI 自动化；生态里还有 Loong、OASIS、OWL、Eigent 等项目。
- **生命周期控制**：人在回路（可把某些工具标记为需要人工批准）、运行时与沙箱（`DockerRuntime`；`LLMGuardRuntime` 在执行工具前让一个 ChatAgent 按三档风险量表评估并拦截）、触发器（webhook 和定时 cron）。
- **数据生成**：CoT、Self-Instruct、Source2Synth、Self-Improving CoT 四类管线。
- **环境与强化学习**：Gym 风格的 `SingleStepEnv` 与 `MultiStepEnv`，接口为 setup、reset、step、is_done；奖励由 extractor 和 verifier 计算。CAMEL 把「rollout（智能体试跑）」与训练框架**解耦**，可以对接 AReaL、rLLM、Verl、Slime 等训练框架，并通过环境变量开启完整轨迹日志，方便收集监督微调数据。
- **基准集成**：内置 APIBank、BrowseComp、GAIA 等基准。

### 5. 与其他框架的对比

论文的表 1 把 CAMEL 与 LangGraph、AutoGen、LlamaIndex、smolagents 逐项对比（异步通信通道、动态任务协调、代码执行、检索、浏览器、终端、Agent 即 MCP、RL 支持、合成数据生成、基准测试、人在回路）。这是作者自己做的功能对比：在多数行上只有 CAMEL 是原生支持，但终端工具包、人在回路等项 LangGraph、AutoGen 等也有原生支持。读者应当把它视为作者视角的对照表。

## 三、使用了哪些模型和计算资源？

这篇报告包含几十个独立的子实验，论文未提供覆盖所有实验的统一训练与算力统计（附录 D 给出了部分成本示例）。下面按论文写明的信息列出：

| 项目 | 论文给出的信息 |
|---|---|
| 框架本身是否需要训练 | 框架本身不是一个需要训练的模型 |
| 各实验使用的模型 | 因实验而异，包括 GPT-4o、GPT-4.1 / GPT-4.1-mini、GPT-5 / GPT-5.1 / GPT-5 mini、Claude-3.5/3.7-Sonnet、Claude-4.5-Sonnet、MiniMax-M2.5、Qwen2.5-7B-Instruct、Qwen3-8B、Qwen3-32B、Qwen3.5 系列、gpt-oss-20b/120b、Qwen-VL-Max 等 |
| 搜索与检索服务 | Web 搜索基准用 Google Search API；DeepResearch Bench 用 Jina API；PopQA 的检索语料与细节见论文 |
| 终端环境 RL（Terminal Bench 1.0 实验） | 基座为 Qwen3-8B，用 GRPO 训练；分别用 400 个环境的子集和 1376 个任务的完整数据集训练到收敛；GPU 型号、数量、耗时论文未披露 |
| 工具知识蒸馏（6.4 节） | 学生模型 Qwen2.5-MATH-7B-Instruct，LoRA（rank 64），Unsloth，BF16，训练 3 个 epoch；GPU 与耗时论文未披露 |
| 百万级智能体规模分析（附录 B） | 使用 vLLM 部署的开源模型；第一个智能体的实例化开销约 23 MB，之后每多一个约 30 KB；瓶颈是高并发下的 LLM 推理 |
| 附录 B 的延迟表 | 每次模型调用被模拟成固定 0.1 秒延迟、没有真实调用 LLM，因此测的是调度开销而不是端到端推理延迟 |
| 成本信息 | 附录 D 称：GPT-4.1-mini 单智能体跑一次 SWE-bench 就可能花约 100 美元；Google 搜索每次约 0.005 美元；VISTA 实验中 GPT-5.6-sol 配 CAMEL 单智能体每个应用的估算成本为 1.77 美元 |
| 各实验使用的 GPU 型号、数量与总耗时 | 论文未披露（除上述个别项外） |

## 四、实验结果

下面只摘录主要的几组结果，数字照抄论文表格。因为各实验的基线、模型、评测设置不同，这些结果彼此不能直接比较。

### 1. 检索问答 PopQA（EM）

| 方法 | EM |
|---|---|
| Qwen2.5-7B-Instruct 直接推理 | 0.140 |
| Qwen2.5-7B-Instruct 单次 RAG | 0.392 |
| Search-R1-instruct（RL） | 0.397 |
| CAMEL 多智能体 RAG（Qwen2.5-7B-Instruct） | 0.403 |
| Qwen3-8B 直接推理 | 0.173 |
| CAMEL 多智能体 RAG（Qwen3-8B） | 0.438 |

多智能体管线比单次 RAG 只高 0.011，论文自己也把这个差距归因于 Workforce 编排。

### 2. 网页搜索（准确率 %，Eigent-Search 与 Search Only 对比，节选）

| 模型 | SimpleQA-Verified | FRAMES | WebWalkerQA | XBench-DeepSearch |
|---|---|---|---|---|
| GPT-4.1-mini Search Only | 63.7 | 54.7 | 12.9 | 18.0 |
| GPT-4.1-mini Eigent-Search | 86.7 | 62.5 | 32.5 | 34.0 |
| GPT-5.1 Search Only | 83.6 | 69.4 | 25.6 | 27.0 |
| GPT-5.1 Eigent-Search | 93.4 | 76.0 | 40.0 | 38.0 |
| MiniMax-M2.5 Search Only | 95.5 | 83.3 | 40.9 | 59.0 |
| MiniMax-M2.5 Eigent-Search | 95.3 | 79.2 | 53.7 | 57.0 |

在 MiniMax-M2.5 上，Eigent-Search 在 SimpleQA-Verified、FRAMES、XBench 上并没有超过只带搜索工具的版本，作者把这归因于该模型自带较强的推理能力。BrowseComp 因 Google 搜索成本高只测了 GPT-4.1-mini：Eigent-Search 为 3.2%，基础模型为 1.5%。裁判模型是 gpt-4.1-2025-04-14，并屏蔽了 huggingface.co、hf.co、oxen.ai 等可能泄露答案的站点。

### 3. 其他基准

- **DeepResearch Bench（英文 50 题，RACE 总分）**：迭代多搜索加质量控制版本相对单次搜索流水线，claude-3.5-sonnet 为 0.4050 对 0.3962，gpt-4.1 为 0.4277 对 0.3994，gpt-5.1 为 0.4351 对 0.4038，gpt-5-mini 为 0.4303 对 0.4285。
- **RoboTwin 2.0（6 个任务各 50 回合，成功率 %）**：用 GPT-4o 作为中央视觉语言模型调用感知与控制工具、无需训练。例如 Pick Diverse Bottles 为 50（Pi0 为 27，ACT 为 7），Place A2B Left 为 40（Pi0 为 31）；但 Adjust Bottle 为 93，低于 ACT 和 DP 的 97。
- **τ²-Bench（$\mathrm{Pass}^{k}$）**：在 CAMEL 中复现，用户模拟器为 GPT-4.1。零售域 GPT-4.1-mini 的 $\mathrm{Pass}^{4}$ 由原版 36.9% 变为 42.1%，GPT-4.1 由 52.3% 变为 58.8%（论文正文写 58.8%，表中为 58.77%）；航空域差别较小，GPT-5 的航空域结果与原版几乎一致。
- **Terminal Bench 2.0（Claude Sonnet 4.5，89 个任务）**：CAMEL-AI 46.5%±2.4，Goose 为 43.1%±2.6，Terminus 2 为 42.8%±2.8，OpenHands 为 42.6%±2.8，Mini-SWE-Agent 为 42.5%±2.8，Claude Code 为 40.1%±2.9。
- **环境规模化（Terminal Bench 1.0，Qwen3-8B，Pass@16）**：基座 2.9%，400 个环境 RL 后 4.9%，1376 个环境 RL 后 11%。这是论文用来支持「环境越多越好」假设的主要证据。
- **GAIA 验证集（平均）**：单智能体 GPT-4o 为 37.58，角色扮演（CAMEL）GPT-4o 为 58.18，Workforce 加重试 GPT-4o 为 60.61，Claude-3.7-Sonnet 为 69.70；表中 OpenAI Deep Research 为 67.36。论文正文称 Workforce 优于包括 OpenAI Deep Research（67.36）在内的专用基线；但表中专有框架 Trase Agent v0.3（70.30）和 Langfun Agent v2.1（71.52）均高于 CAMEL 最好的 69.70。去掉重试且不重新规划时，GPT-5 为 52.73，GPT-5 mini 为 32.73。附录的消融（仅 Level 1，GPT-5）：有 RAG 无重试 60.38，无 RAG 无重试 52.83，无 RAG 加重试 71.70。
- **M3-Bench（fuzzy 子集）**：GPT-4.1 平均得分 0.452，GPT-4.1-mini 为 0.389；官方榜单上 GPT-5 为 0.506。
- **MME**：CAMEL 加 Qwen-VL-Max 的感知总分 1733.90（单独 Qwen-VL-Max 为 1732.05，基本持平），认知总分 728.57（单独为 643.57，论文称相对提升 13.2%）。每个问题需调用 6 次 Qwen-VL-Max。
- **VISTA（视觉规格转网页应用）**：GPT-5.6-sol 配 CAMEL 0.2.90 单智能体的综合得分为 0.538±0.016（3 个完整批次），中位时间 7.5 分钟，90K token；表中 Fable-5 配 Claude Code 2.1.152 为 0.533，43.3 分钟，757K token。论文自己注明这是针对具体框架组合的结果，不是控制模型的对比；CAMEL Workforce 配 GPT-5.6-luna 为 0.357。数据来自 2026 年 8 月 12 日查看的官方实时榜单。

### 4. 应用中的结果与不利发现

- **状态机式多智能体 harness（HotpotQA、MuSiQue、BrowseComp-Plus）**：论文报告在 4 个模型乘 3 个基准共 12 格上取平均，EM 提升 3.30、LLM 裁判（LaaJ）提升 11.75（单位为百分点）。但表 18 里并非处处提升，例如 Qwen3-32B 在 MuSiQue 的 EM 从 22.71 降到 15.56，Qwen3.5-35B-A3B 在 HotpotQA 的 EM 从 51.47 降到 47.94。
- **CAMEL-as-a-Judge（MT-Bench，1,117 对人类偏好）**：CAMEL 加 gpt-oss-120b 的一致率 65.17%，GPT-4 为 62.76%，Cohen's kappa 为 0.4432 对 0.4076。
- **AIME 数据合成**：生成的 30 道题平均质量分 7.33，低于 AIME 2024 的 8.61 和 AIME 2025 的 8.44；其中 Correctness 为 6.20，Answer Validity 为 5.50（真题为 8.43）。作者自己承认还需要改进正确性与答案有效性，并提示用 GPT-4o 既生成又评估可能有偏差。
- **工具知识蒸馏**：SFT 后 AIME 从 7.8 升到 10.0，但 MATH500 从 82.4 降到 78.2，GSM8K 从 95.5 降到 91.1。
- **ChatDev 复现**：CAMEL 流程的平均质量 0.7363，对直接调用 LLM 的基线 0.6959；但基线在完整性、一致性、可执行性三项上更高，CAMEL 流程只在丰富度上明显更高（0.7756 对 0.4526）。
- **其他应用**：长视频生成（VideoCamel）、论文转视频摘要、论文转海报（PosterAgent）、论文转演示视频（PaperTalker）、群体决策模拟（MF-LLM，WEIBO 语料）、角色扮演基准 FURINA、狼人杀 ONUW、InjecAgent 安全评估、内部威胁数据模拟（Chimera）、单细胞扰动分析（PerturbAgent）、交互式医疗问诊（EviMed-1K）、催化剂数字孪生 CatDT（600 个训练表面，在 50 个未见表面上端点 PASS 率从 41.2% 升到 83.5%，无状态基线为 48.6%）。其中多数是对已有工作的复现或在 CAMEL 上的重新实现。

### 5. 论文自己承认的局限

- 没有严格建立智能体的规模定律，缺少能同时验证三个维度的基准。
- 工具执行的鲁棒性和安全性仍无法保证，大规模系统可能出现级联失败。
- 复现成本高，部分基准有许可限制。
- 路线图列出：环境规模化、RL 与多智能体 RL、跨环境泛化、自进化机制、技能获取、持续学习、沙箱与运行时。

## 五、潜在应用与已落地应用

**潜在应用**：

- 研究基础设施：为多智能体、强化学习与环境规模化研究提供现成的环境、rollout 与数据生成管线。
- 通用任务自动化：网页浏览、终端操作、桌面自动化、深度研究、数据合成与评测等。
- 垂直领域：论文中展示了医疗、生物、催化、安全、社会模拟等方向的原型。

**已落地情况**（区分作者自报与实际查到的）：

- 开源仓库 [camel-ai/camel](https://github.com/camel-ai/camel)：经 GitHub API 查询约 18,138 个星标、2,186 个 fork，Apache-2.0 协议，2023-03-17 创建，最近一次推送为 2026-12-16；最新正式发布为 v0.2.90（2026-03-22）。这与论文摘要里「超过 18,000 星标和 2,200 个 fork」基本吻合。
- 包发行：PyPI 上有 `camel-ai`，最新稳定版 0.2.90，另有 0.2.91 的 alpha 预发布版；pypistats 显示最近一个月下载量约 51,577 次（来自 [pypistats](https://pypistats.org/packages/camel-ai) 的接口，仅核对了数字本身）。
- 同一生态的相关项目（作者团队或其社区维护）：[OWL](https://github.com/camel-ai/owl)（约 20,206 星）、[Eigent](https://github.com/eigent-ai/eigent)（约 16,028 星）、[OASIS](https://github.com/camel-ai/oasis)（约 5,539 星）。这些是生态内项目，不能算作「独立第三方」。
- 论文的 VISTA 一节引用了外部排行榜，上面有 CAMEL 0.2.90 的条目，但这是论文转述的榜单数据，未单独核对榜单。
- Hugging Face 论文页没有关联模型、数据集或 Space（经 API 检查）。
- 在本次检索范围内，未找到大型企业在生产环境中采用该框架的独立公开报道；论文中的应用案例多数是作者团队及合作者自己做的复现和实验。

## 六、网络上的讨论与评价

实际搜索了以下渠道，结果如下：

- [Hugging Face 论文页](https://huggingface.co/papers/2612.18082)：共 3 条评论，没有回复。第一条来自用户 echo-yiyiyi（2026-12-15），发布的是技术报告介绍：称这是 166 位作者、50 多个机构的联合工作，总结了 2023 到 2026 年的组件（Workforce、数据合成管线、RL 环境、浏览器和终端工具包、Agent 即 MCP、人在回路），并列出 30 多个基准与应用。第二条是 Librarian Bot 的自动相似论文推荐。第三条来自用户 george-veras（2026-12-16），他从自己运行多智能体系统的经验出发说，单独扩大智能体数量是他最不信任的维度，因为协调成本增长得比工作量更快，会带来共享状态的冲突写入和互相核查的负担；他想知道论文的基准里三个维度哪一个最先撞上协调瓶颈、失败时是什么样子。这条评论没有得到论文作者回复。
- Hacker News：用 Algolia API 搜索 camel-ai 与论文编号，没有找到讨论这篇技术报告的帖子；只有与框架生态相关的更早帖子，例如 [Launch: Eigent](https://news.ycombinator.com/item?id=44736010)（2025-07-30，8 分，15 条评论）。
- [alphaXiv 页面](https://www.alphaxiv.org/abs/2612.18082)：页面可以打开，但内容由前端脚本加载，我没能读到其中是否有评论。
- Reddit：搜索接口返回 403，未能确认；X、知乎：网页搜索没有找到针对这篇报告的内容，我也无法直接访问这两个平台，因此暂无法获取。
- 网页搜索只找到聚合站 [OpenTrain](https://www.opentrain.ai/papers/camel-framework-a-comprehensive-framework-for-scaling-agent-systems-and-applicat--arxiv-2612.18082/) 的条目（转述摘要），以及 CAMEL-AI 自己的博客 [The Mission at CAMEL-AI.org](https://www.camel-ai.org/blogs/mission-at-camel-ai-org-finding-the-scaling-laws-of-agents)，后者属于项目方自述，不是独立评价。

## 七、思维导图

```mermaid
mindmap
  root((CAMEL 多智能体框架技术报告))
    研究目标与四原则
      目标 寻找 Scaling Laws of Agents
        三维度 智能体数量 环境 进化
      四条原则
        Evolvability 可进化
        Scalability 百万级智能体
        Statefulness 状态转移式上下文
        Code-as-prompt 代码即提示
    核心组件
      ChatAgent 四要素
        系统消息 模型 工具 记忆
      Workforce 协作引擎
        coordinator task agent 新工人模板
        树状任务分解 失败重试与新建工人
        异步通信通道
      模型 记忆 工具 三大组件
        ModelFactory 40 多个模型
        VectorDBBlock 与 ScoreBasedContextCreator
        FunctionTool 与 BaseToolkit
    基础与控制组件
      浏览器工具包 HybridBrowserToolkit 23 个工具
      代码执行六种后端 与 HybridRetriever 加 RRF
      Agent 即 MCP 与 LLMGuardRuntime 风险评估
      数据生成 CoT Self-Instruct Source2Synth
      RL 环境 rollout 与训练框架解耦
    实验与应用
      网页搜索 SimpleQA-Verified GPT-4.1-mini 86.7
      终端基准 Terminal Bench 2.0 46.5
      环境规模化 Pass@16 2.9 到 11
      通用助手 GAIA Workforce Claude-3.7 69.70
      视觉编码 VISTA 0.538 与其他应用
    局限与未来
      未建立量化规模定律
      工具执行鲁棒性与安全性
      路线图 自进化 技能获取 持续学习
```
