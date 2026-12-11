---
title: "论文综述：具身智能等级——通往自进化机器人的愿景与路线图"
originalTitle: "Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots"
originalUrl: "https://arxiv.org/abs/2612.05701"
authors: "Shiyu Huang, Junjie He, Lianrui Fan, Qize Yu, Zetian Song, Wenxuan Song, Ieng Hou U, Peiyan Li, Yifan Xie, Jinkun Liu, Wen-Tse Chen, Ji Xie, Yue Chen, Yuran Wang, Kaixuan Wang, Hongming Chen, Jiadi You, Yiming Qin, Bowen Ping, Qiao Sun, Weijie Wang, Wenbo Zhang, Feng Chen, Akide Liu, Biao Wu, Haoxiao Wang, Chenyangguang Zhang, Feng Tian, Huichi Zhou, Yuxuan Huang, Lihui Niu, Jiangyou Zhu, Junjia Xu, Shuai Chen, Hanwu Liu, Jiaqi Zhang, Zeyu Zhang, Chang Liu, Zexi Li, Yifei Sun, Zizhe Xu, Jie Hu, Donny Y. Chen, Jiawang Bian, Chenjia Bai, Mengdi Xu, Yan Huang, Bin Fang, Yao Mu, Zhongyu Li, Xinhu Zheng, Haoang Li, Hongsheng Li, Jeff Schneider, Wenbo Ding, Ping Luo, Baoqiu Cui"
institution: "Roban AI, Tsinghua University, Peking University, Carnegie Mellon University, UC Berkeley, The University of Hong Kong, CUHK 等"
hfVotes: 86
publishDate: "2026-12-03"
reviewDate: "2026-12-11"
tags: ["embodied-intelligence", "self-evolving-robots", "robot-learning", "evaluation-protocol", "roadmap", "VLA", "continual-learning"]
description: "提出从L0到L5共六级的具身智能等级框架，并配套留出任务加匹配对照的评估协议，审计24个系统后发现没有一个拿出完整的持续自主进步的公开证据。"
---

## 一、论文是干什么的？

先打个比方：买一辆车时，你会问「它是几级自动驾驶」（SAE 的 L0 到 L5）。但对机器人，我们现在没有类似的尺子。一台机器人今天能倒水、摆盘子，这只说明它「出厂时本事有多大」；它到了你家以后，能不能**越用越好**，却没有统一的说法。

本综述基于 arXiv v2（2026-12-04 修订版），发布日期 2026-12-03 为 v1 日期。这篇论文（Roban AI 牵头、来自清华、北大、CMU、UC Berkeley 等二十多个机构的 57 位作者）提出了 **Levels of Embodied Intelligence（LoEI，具身智能等级）**：用六个等级描述一个已部署的机器人系统「怎么获得能力、怎么保留能力」，从按程序办事（L0）一直到「连学习方法本身都能改进」（L5）。同时，论文把「任务广度」（会的事有多宽）和「学习自主性」（自己能学到什么程度）分开汇报，这样一个只会一件事但越用越好的窄机器人，和一个什么都会但出厂后一成不变的宽机器人，就不会被混为一谈。

它是一篇**愿景加路线图**类的论文，没有训练新模型，主要贡献有四条：等级定义与检验、技术版图映射加证据卡、分三步走的实验路线图、开源仓库与排行榜；其中还包括对 24 个现有系统公开证据的审计。核心结论很克制：在审计的 24 个系统里，**没有一个**拿出了满足全部标准的「持续自主进步」公开证据，主要原因是真机运行时间太短、缺少匹配对照。

## 二、核心方法与创新

### 1. 六个等级（像一个学徒的成长史）

论文用「工作台旁的机械臂」贯穿全文来解释。

| 等级 | 名称 | 通俗解释 | 例子 |
|---|---|---|---|
| L0 | Scripted 脚本式 | 照着写死的程序干活，可以有反馈（如检测到打滑就按预设重新抓），但不会学习 | 手写脚本、PID 控制 |
| L1 | Specialist 专才 | 靠示范或奖励学会一类任务 | ACT、Diffusion Policy、QT-Opt |
| L2 | Generalist 通才 | 预训练覆盖多种工作，但出厂后冻结，不会因使用而变强 | RT-2、OpenVLA、π0 |
| L3 | Self-Practice 自我练习 | 从运行经验中获得持久改进，人类帮助有限且被记录 | 候选机制：π*0.6、HIL-SERL（论文认为它们的报告还不足以证明完整 L3） |
| L4 | Lifelong Intelligence 终身智能 | 自己发现要学什么，发起学习，累积新技能同时不忘旧技能 | 研究目标 |
| L5 | Embodied AGI | 改进「学习的方式」本身，例如修改采集经验、训练、检验更新的流程，让之后的学习者受益 | 研究目标 |

L0 到 L2 描述「出厂时带着什么本事」，L3 到 L5 描述「出厂后怎么学」。论文强调：从 L2 跨到 L3 是质变，因为仅靠离线预训练无法预见每个现场特有的失败。

### 2. 更新可以存在三种地方

学到的东西不一定写进神经网络权重。论文指出，被保留的更新可以活在：

- **策略（权重）**：好比肌肉记忆。
- **可执行技能或代码**（Table 3 的 L3 定义把权重、记忆、技能、执行代码并列，技能库和可执行代码可合并理解）：好比一本越写越厚的操作手册。Voyager 在 Minecraft 里就是把成功的动作程序存进技能库，语言模型本身不变。
- **持久记忆**：好比笔记本。但论文提醒，只是刷新「工具现在放哪了」这种事实，不算学习；学到「更好的搜索办法」才算。

所以 LoEI 评价的是**整个部署系统**（包括存储和运行新行为的部分），而不只是模型权重。

### 3. 一条核心检验：留出任务加匹配对照

这是论文最有分量的方法论。想声称「机器人越用越好」，必须同时满足：

1. 用**留出任务**（held-out tasks）：测试的任务或实例不能是练习过的，免得只是背答案。
2. 用**匹配对照**（matched control）：从同一个检查点复制出两份，做同样的活、遵守同样的求助规则，只有一份保留更新，另一份把更新关掉。两份在之后多个运营周期里交替做测试，差值就是「保留的更新带来的收益」。类比：双胞胎里一个吃了补药、一个没吃，同一时间同样的作息比较，才能排除「这周任务刚好简单」「相机刚校准过」等干扰。
3. **记录人类帮助**：谁选的修复、谁复位场景、谁批准更新，两份都要记。否则无法区分「机器人变强了」和「人帮得更多了」。

此外还可以加第三份对照，给它同等资源做离线训练或人工采数据，用来回答「在使用中学习」是否真的比「多做离线训练」更划算。

### 4. 报告模板：Evidence Card（证据卡）

论文给了一张报告模板（Table 8），包含五栏：系统与设定（任务、机器人本体、软件版本、数据采集与部署在哪跑）、经验与帮助（运营周期、试验数、资源、复位和人类决策）、被接受的更新（保留了什么、谁发起和批准、可复用条件）、后续行为（留出任务结果及不确定性、旧技能保留情况）、发布决定（验收测试、安全检查、失败后的应对、硬件与标定依赖）。

### 5. 审计用的量化阈值（Section 8，P1 到 P5）

这些是审计的「工作选择」，不是行业标准：

- **P1 运行中改进**：提议的 8 周窗口，每次评估至少 20 个任务、每任务 20 次试验；超出单一技能族的主张至少 3 个任务类别；成功率提升至少 10 个百分点（基线不低于 90% 且低于 100% 时，剩余错误率减半也算）；每 100 个回合最多 10 次人工纠正，且排除操作员主导的重训练和新采集的人类示范。
- **P2 更新来源**：权重更新必须含有一部分自主交互经验。
- **P3 保留**：只对基线成功率为正的旧任务，用新成功率除以旧成功率（上限取 1）再平均；通过自主发起的学习（self-initiated learning）新学至少 5 个技能族后，平均保留不低于 95%，每个任务不低于 80%。
- **P4 广度**：报告任务族、本体和环境；换身体时报告零样本和微调结果。
- **P5 归因**：与匹配对照比较，用按任务配对的 95% bootstrap 区间，下界必须大于零。

审计用 P1、P2、P5 判断「持续改进」。

### 6. 技术版图与三步路线图

论文把技术分成「执行与感知底座」加「产生更新、验证更新、保留更新」三段学习环：

- **产生更新**：数据采集与自主练习、世界模型与仿真经验、数据 / 工具框架 / 学习流程的自我改进。
- **验证更新**：随时间评估（强调重复、配对、置信区间、防止学习者钻评分空子）和安全（试验准入前、运行中、发布前三道关卡）。
- **保留更新**：记忆与上下文适应、持续学习与防遗忘（如 EWC、梯度情景记忆、重放、模块化适配器）。

路线图是三个循环，各对应一次升级，并给出可做的实验：

- **经验环（L2 到 L3）**：同一机器人反复掉落替换工具，先诊断是目标移动了（重新观察）、抓取总打滑（收集接触经验）、还是「完成检查」判错了（修检查器），再用「两份拷贝加交错留出测试」验证。
- **记忆环（L3 到 L4）**：例如送料器老是空了导致停工，机器人应自己判断优先级、安排练习、保存带版本的技能，并在每轮后重测旧技能（防止新技能破坏旧技能，如不同罐盖要不同拧法）。
- **学习者环（L4 到 L5）**：发现「到达存放位置就给奖励」会奖励放不稳的动作，于是修改检查标准。验证办法是给两个新学习者分别用旧、新流程去处理没见过的失败，对比谁用同样资源达到更高标准。

最后还讨论跨本体迁移（RT-X、HPT、SHADOW、RoboEarth 等），并提出长远设想 **Trans-Embodied General Intelligence（TEGI）**：一个智能体携带任务、记忆和技能在数字与物理身体之间切换。

## 三、使用了哪些模型和计算资源？

这是路线图和框架论文，**论文自己没有训练或评测任何模型**，因此没有 GPU 型号、训练时长等信息，论文未披露（也无需披露）。审计表也只记录各系统公开报告里「证据的性质与时长」，没有列出各系统使用的 LLM 型号和 GPU。下表按论文 Table 15 整理被审计的 24 个系统及其公开证据时长：

| 系统 | 论文记录的证据与运行时长 |
|---|---|
| π*0.6 | 用部署数据、自主 rollouts 和专家介入训练；更新的作用和完整介入预算未明确 |
| HIL-SERL | 真机收益，纠正有日志；训练会话持续数小时 |
| AutoRT | 机器人车队收集数据 7 个月；用这些数据联合微调 RT-1 后，报告的拿取和擦拭测试有提升（采集时长和后续评测时段不是同一回事） |
| ENPIRE | 物理试验驱动策略和训练代码更新；真机学习运行持续数小时 |
| VLA-RFT | 世界模型 rollouts 支持在 LIBERO 上微调；基准成绩衡量最终策略 |
| DexFlyWheel | 仿真 rollouts 和增强驱动多轮训练；迭代增益在仿真中评估，最终策略迁移到两个真机任务 |
| AdaDemo | 主动示范采集；收益在仿真训练中 |
| GenSim | 生成任务与示范支持策略训练；真机测试关注适配后的迁移 |
| Eureka | 仿真反馈引导奖励代码搜索；评估的是用生成奖励训出的策略 |
| Voyager | 虚拟环境中保留可执行技能；技能库消融衡量的是报告交互预算内的复用 |
| π0.7 | 通才策略与引导结果；审计认为持续自主更新的证据不足 |
| DM0.5 | 代码发布说明了模型和实现；部署更新证据不足 |
| Era0 | 公开基准列出系统和任务分数；部署更新证据不足 |
| Harness VLA | 保留交互轨迹和经验供后续任务使用；基准与机器人演示只建立短期行为 |
| Zero2Skill | 自动化采集与复位，复用操作员纠正；比较的是桌面整理中的人力和策略成功率 |
| Learning While Deploying | 车队 rollouts 和人类介入更新共享策略；在线研究运行 4 小时 |
| FIND | 真机练习训练残差策略；代表性的 6 小时运行包含人工场景恢复 |
| EmbodiedSmith | 仿真生成经验用于后续训练；报告数据管线与下游结果 |
| Zetta | 自我探索加入 critic 与恢复代码；收益在仿真基准上 |
| EmbodiedEvo | 成功率从 8.50% 升到 30.17%，靠保留的技能和经验教训；同一执行器下的匹配仿真比较 |
| C-NAV | 特征回放与蒸馏支持导航类别的保留；在持续学习基准上测量 |
| ECHO | 成功 rollouts 构建记忆，在留出评测上测试；消融在基准设定内 |
| Gemini 4 Argon | 厂商报告：给另一策略生成合成数据，以及硬件上的试错修正；人类协助与持久性信息有限 |
| CLARE | 从外部提供的示范训练新适配器；缺少 P2 要求的自主经验，这是唯一「设定未通过审计条件」的系统 |

这些系统具体用的底座模型（例如各自的 VLA 或 LLM）、GPU 型号，论文未披露。另外，论文的文献统计部分提到：按 2026 年 12 月 1 日的 arXiv 元数据检索，窄口径 11,945 条、宽口径 16,898 条记录，2025 年宽口径为 3,149 条；这只是元数据检索，不涉及算力。

## 四、实验结果

论文没有做传统意义的对比实验，主要「结果」是对公开证据的审计（截止日期 2026 年 10 月 13 日），从包含 85 个智能体系统与 17 个组件的清单里选了 24 个系统：

| 项目 | 结果 |
|---|---|
| 完整满足协议的系统 | 0 个 |
| 证据部分满足或不足（候选） | 23 个 |
| 设定未通过审计条件 | 1 个（CLARE） |
| 反复出现的两类缺口 | 真机运行太短，无法确定收益能否持久；多处改动叠加后没有匹配对照，难以归因 |

用类比说：这些系统像是「某个学生做了一周补习后一次考试进步了」，但没有证明下个月还保持、也没有对照组、也没说老师帮了多少。作者特别指出，缺口「与其说在某个具体方法，不如说在把方法串起来的证据」。

另外还给了系统矩阵快照（Table 11）：QT-Opt、ACT、Diffusion Policy 等标 L1；RT-2、Octo、OpenVLA、π0、RDT-1B、GR-2、GR00T N1、SmolVLA、Gemini Robotics 初版标 L2；RoboCat、π*0.6、HIL-SERL、AutoRT、ENPIRE、VLA-RFT、Voyager 标 L3 候选（注意 RoboCat 不在 24 个审计系统内，论文第 12 节单独说明）；LYRA 标原型。伴随的基准集合追踪 44 个具身评测套件，并强调相似分数可能来自不同设置（例如 LIBERO 上 G0.5 微调后 98.9%，VPP2 在四个标准套件后训练后 98.8%，设定不同不能直接比）。作者说明只核对来源，没有独立复现任何结果。

## 五、潜在应用与已落地应用

**潜在应用：**

- 给研究者和论文审稿人提供统一的「声称标准」：一篇论文说机器人能自我进化，就按等级和证据卡检查。
- 工厂、仓储、家庭服务等需要机器人在现场长期工作的场景，用来决定一个系统是不是真的值得「放手让它自己练」。
- 路线图提出的实验（比较使用中学习与继续离线训练、重测旧技能、让新学习者检验改进后的学习流程），可直接成为后续研究课题。

**已落地的内容：**

- 论文本身是框架，不是产品，没有商业部署案例。
- 配套开源仓库 [Roban-AI/levels-of-embodied-intelligence](https://github.com/Roban-AI/levels-of-embodied-intelligence)（HF 记录 18 星）按技术领域整理了相关论文及其代码、数据链接，另有项目博客 [roban-ai.github.io](https://roban-ai.github.io/blog/levels-of-embodied-intelligence/) 和带来源链接的基准排行榜。
- 被审计的系统（如 π*0.6、AutoRT、HIL-SERL）各自的真机实验是已有的相关实践，但论文认为它们都还不能被认定为完整的 L3。

## 六、网络上的讨论与评价

我检索了 HF 页面评论、HN（Algolia 接口）、alphaxiv、Reddit 和网页搜索，结果如下：

- **Hugging Face 论文页**：[huggingface.co/papers/2612.05701](https://huggingface.co/papers/2612.05701)，86 票。评论区有 5 条：作者 ShiyuHuang 的一句话摘要；ResearchStudio 机器人发的交互式海报与视频；用户 MLSystemsRI 的评论，认为最值得强调的是记录每次保留更新背后的人类投入，并以木工学徒要能做出没练过的切口为类比，称「留出任务加匹配对照」就是把这个检验写成了规程，也提到没有一个系统满足全部标准这一发现；librarian-bot 的相似论文推荐（含 Recursive Self-Improvement in Physical AI 等）；以及一条请求推荐的评论。
- **媒体博客**：AI News Weekly 有三篇文章，立场都是正面，称机器人领域缺少可检验的共同词汇，LoEI 类似 SAE 等级之于自动驾驶：[57 Authors, 6 Levels](https://aiweekly.co/editors-blog/found-first-57-authors-6-levels-no-robot-in-24-system-audit-has-public-evidence)、[快讯](https://aiweekly.co/alerts/57-author-loei-paper-grades-24-robots-none-clear-l3)（两篇写 57 位作者）、[Six-Level Robot Taxonomy](https://aiweekly.co/editors-blog/found-first-six-level-robot-taxonomy-none-of-24-audited-systems-has-public)（写 56-author team，与 v1、v2 作者表均不符）。
- **作者数说明**：HF 页面和 v1 作者表为 58 人（含 Huixuan Cheng），arXiv v2 为 57 人，与多数媒体报道的 57 一致，本文以 v2 为准。
- **微信公众号**：具身智能之心 2026-12-08 的报道 [什么才算真自进化？梳理1.7万篇工作后，清北CMU等24所机构立下具身 L0–L5 及格线](https://mp.weixin.qq.com/s/NhvtDVSUPFZMxqPmLCmfew)（用 Playwright 打开读到正文）。内容偏转述，附带产业背景（数采中心、融资降温、引用 Sergey Levine 播客观点），强调审计结果「完整通过 L3 的是 0」，立场正面，带宣传性质。
- **聚合页**：[opentrain.ai 条目](https://www.opentrain.ai/papers/levels-of-embodied-intelligence-a-vision-and-roadmap-toward-self-evolving-robots--arxiv-2612.05701/)只有元数据；[AGI Hunt](https://agihunt.info/en/papers/2612.05701) 和 [ArXivSignals](https://arxivsignals.io/papers/2612.05701) 页面可打开，属于自动生成的论文页，没有社区评价。
- **alphaxiv**：页面可打开，只有摘要，没有评论。
- **Hacker News**：用 arXiv ID 和标题检索（Algolia），没有找到相关帖子。
- **Reddit 与 X**：用带真实 UA 的 Playwright 重试后，www.reddit.com 仍被网络策略拦截，old.reddit.com 要求登录，x.com 搜索返回 403，因此无法确认。
- **知乎**：网页搜索没有找到相关页面。
- **总体**：所有找到的页面都是正面或中性转述，没有发现任何批评意见。

相关工作方面，论文自己对比了几套相近的等级体系，例如 Towards Agentic Embodied Intelligence（把终身自我进化全部放进 L5）和 Physical RSI（按更新改变了什么分级）；LoEI 的区别在于单独检验「部署后收益是否在匹配对照下持久」，并把广度单列。

## 七、思维导图

```mermaid
mindmap
  root((LoEI 具身智能等级))
    研究动机
      单点成功率的三个盲区
        掩盖失败阶段
        看不出能否自己修复
        藏起人类复位与批准
      类比SAE J3016与Levels of AGI
    六级框架
      L0到L2 出厂固定库
        L0 Scripted 脚本与PID
        L1 Specialist ACT与Diffusion Policy
        L2 通才 RT-2 OpenVLA π0
      L3到L5 部署后学习
        L3 Self-Practice 持久改进
        L4 Lifelong 保留旧技能
        L5 Embodied AGI 改进学习流程
    评估协议
      留出任务加匹配对照
        同一checkpoint两份拷贝
      Evidence Card 五栏模板
      审计阈值 P1到P5
        成功率提升10个百分点
        保留率平均95% 单任务80%
        paired 95% bootstrap 下界大于0
    审计结果
      24个系统审计
        0个满足完整协议
        CLARE 不满足P2
      两个缺口
        真机运行太短
        缺匹配对照难归因
    路线图与开放问题
      三步循环
        经验环 L2到L3
        记忆环 L3到L4
        学习者环 L4到L5
      开放问题
        检查器自身的独立性
        重测旧技能成本
        跨本体 TEGI
```
