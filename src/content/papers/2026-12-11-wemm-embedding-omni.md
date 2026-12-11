---
title: "论文综述：WeMM-Embedding-Omni，一个模型同时读懂文字、图片、声音和带声音的视频"
originalTitle: "WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales"
originalUrl: "https://arxiv.org/abs/2612.15097"
authors: "Junjie Zhou, Ke Mei, Lei Li, Tianyi Wang, Qijie Wei, Guanyou He, Jinjing Huang, Chen Ling, Rihong Qiu, Feng Lin, Fengyun Rao, Jing Lyu"
institution: "WeChat Vision, Tencent Inc."
hfVotes: 55
publishDate: "2026-12-09"
reviewDate: "2026-12-11"
tags: ["embedding", "omnimodal", "audio-visual", "knowledge-distillation", "Matryoshka", "MMEB-v3", "retrieval", "Tencent"]
description: "腾讯微信视觉团队发布的全模态嵌入模型家族，覆盖0.9B到35B-A3B五种尺寸，把文字、图片、文档、音频和带声音的视频映射到同一向量空间，并在MMEB-v3上拿到65.4分"
---

## 一、论文是干什么的？

先说什么是「嵌入模型」。想象一座巨大的图书馆，里面不光有书，还有照片、录音、视频。你想找「那段下雨天有人弹吉他的视频」，总不能一个个翻。嵌入模型（embedding model）做的事，就是给每一份内容在一张「意义地图」上钉一个坐标点，也就是一串几百到几千个数字组成的向量。意思相近的内容，坐标就挨得近；你的提问也被换算成一个坐标，系统只要找离它最近的点，就能把答案捞出来。搜索、推荐、问答里的 RAG（先检索资料再回答）背后，都靠这种「坐标」。

这篇论文用的是「双编码器」（bi-encoder）思路，可以理解成「问题和资料各自独立过一遍安检、各自领一个坐标」，两边互不见面，最后只比较坐标远近。好处是资料的坐标可以提前算好存起来，查询时只需算一次问题的坐标，所以速度极快；代价是它不能像「把问题和资料放在一起细读」的模型那样精细。

WeMM-Embedding-Omni 是腾讯微信视觉团队（WeChat Vision）在自家上一代 WeMM-Embedding 基础上做的升级版。上一代能处理文字、图片、视频画面和文档，但完全听不见声音（官方表里音频一栏是 0 分）。这一代要做「全模态」（omnimodal）：文字、图片、视觉文档、单独的音频（语音、音乐、环境声），以及带原声的视频，甚至任意混排的输入，都能放进同一张意义地图。模型共有 0.9B、3B、5B、9B 和 35B-A3B 五种尺寸，可以按手机端、服务器端等不同预算挑选，并且输出向量的长度也可以灵活截短。

## 二、核心方法与创新

**1. 底座：WeMM-Video。** 模型不是从零训练，而是从团队自家的全模态基础模型 WeMM-Video 初始化，再改造成嵌入模型。它用统一的序列处理各种输入：文字走分词器；图片和视频帧共用视觉编码器；音频先重采样到 16 kHz，做成对数梅尔频谱，交给基于 Whisper 的音频编码器，再用一个「窗口级 Q-Former」把每一小段时间压缩成 1 个音频 token。可以类比成「把一段录音切成一格一格的小卡片，每格只留一张摘要卡」。0.9B 和 3B 每格 0.2 秒（每秒 5 个 token），5B、9B、35B-A3B 每格 0.1 秒（每秒 10 个 token），后者时间更精细。

**2. 怎么得到一个坐标。** 把所有输入按顺序排成一串 token，最后追加一个特殊的 `<embedding>` 标记。由于模型是因果注意力，这个末尾标记能「看见」前面所有内容，它在最后一层的隐藏状态，经过 L2 归一化，就是整份输入的向量：

$$e^{(d)}=\frac{h_{\mathrm{emb},1:d}}{\|h_{\mathrm{emb},1:d}\|_2}$$

两个向量的相似度用内积 $s(q,c)=e_q^{\top}e_c$ 计算。对带声音的视频，画面帧、时间戳和对应时间段的音频按时间顺序交错排列，这样声音和画面是对齐的。

**3. 俄罗斯套娃式的灵活维度（Matryoshka，MRL）。** 同一个向量，只取前 $d$ 个数字再归一化，也是一个可用的向量，就像大套娃里套着小套娃。想省存储就用短的（模型卡里 0.9B 支持 64、128、256、512、1024 维），想要精度就用全长。五个尺寸的全维度分别是 1024、2048、2560、4096、2048。

**4. 三阶段训练（核心创新）。** 可以类比「先广泛预习，再名师精讲，最后加练新题型」：

**第一阶段**（大规模全模态对齐）：用海量文字、图片、音频、视频、混排数据的配对，先把大家拉到同一张地图上。主要损失是对比学习的 InfoNCE，同时用批内样本和显式难负例当「干扰项」，并用双向去重掩码避免把近似重复的样本误当成负例。对带「相关度打分」的数据，则用按分差加权的 CoSENT 排序损失，保证相对远近关系正确。下面是 InfoNCE 的通用写法，论文本身只用文字描述、没有列出这条公式（其中负例既包括显式难负例 $c_j^{-}$，也包括同一批次里其他样本充当的批内负例，公式里的 $c_j^{-}$ 只代表难负例这一部分）：

$$\mathcal{L}_{\mathrm{NCE}}=-\log\frac{\exp\big(s(q,c^{+})/\tau\big)}{\exp\big(s(q,c^{+})/\tau\big)+\sum_{j}\exp\big(s(q,c_j^{-})/\tau\big)}$$

其中 $c^{+}$ 是正确答案，$c_j^{-}$ 是干扰项，$\tau$ 是温度。

**第二阶段**（精选数据加多教师蒸馏）：在一份均衡、难度高、带重排序器（reranker）监督的精选子集上继续训练。「蒸馏」就是让学生模仿老师对一堆候选的「打分口味」。老师和学生各自对候选池 $C_i$ 算出带温度的相似度分布：

$$p_T(c\mid q_i)=\frac{\exp(s_T(q_i,c)/\tau_T)}{\sum_{c'\in C_i}\exp(s_T(q_i,c')/\tau_T)}$$

学生分布 $p_S$ 同理。再最小化 $D_{\mathrm{KL}}(p_T\,\|\,p_S)$ 及其「候选到查询」方向的对称项，合起来是双向蒸馏损失 $\mathcal{L}_{\mathrm{KD}}$，与当前任务损失 $\mathcal{L}_{\mathrm{task}}$ 一起优化；只有分配了教师的数据集才加 $\mathcal{L}_{\mathrm{KD}}$，没有教师的数据集只用 $\mathcal{L}_{\mathrm{task}}$。「多教师」是指不同数据集各配一位对应的老师：通用的老师来自家族里更大的模型，另有针对特定模态和任务的专门老师。具体是哪些老师，论文未披露。

**第三阶段**（联合适配，含闭集决策任务）：在第二阶段的检查点上做轻量续训，把三类数据混着喂：一是通用「回放」数据，防止忘掉旧本领；二是闭集决策任务；三是少量多向量（multi-vector）任务。最后每个尺寸只得到一个统一的检查点。

**5. 闭集决策任务：让搜索模型也会「做选择题」。** 闭集决策是在有限选项里选一个（比如选工具、选答案）。做法是把「上下文、问题、全部选项」一起写进查询侧，得到查询向量 $e_{\tilde q}$，每个选项单独编码成 $e_{c_m}$，然后选内积最大的：

$$\hat m=\arg\max_{1\le m\le M}\; e_{\tilde q}^{\top}e_{c_m}$$

训练时会打乱选项顺序以消除位置偏见；单选题用 InfoNCE（正确选项对比同题干扰项），带概率标签的题则用 KL 散度去拟合目标概率。这样同一个模型既能做开放式向量搜索，又能做封闭式选择，论文称这只是初步探索。

**6. 多向量匹配。** 对很长的候选（长文档、长视频），每隔一定长度（评测中是每 128 个 token）插入一个 `<embedding>` 标记，得到多个局部向量，查询和候选的得分取最大值：$s_{\mathrm{MV}}(q,c)=\max_{j}e_q^{\top}e_{c,j}$。这相当于给长文章每一章都做一张「书签」，而不是只给整本书一个总标签。此外，在模态边界处加标记，单次前向就能同时拿到「仅图像」「图像加音视频」等不同粒度的向量，且无需额外训练。

**7. 数据。** 沿用上一代的「指令加源目标对」格式。音频数据达到数千万训练对，涵盖语音内容与检索、嗓音属性与说话人、音乐理解、声音事件与定位四大类；来源包括公开数据集、WeMM-Video 整理的视频音频库、以及语音合成。有两条有趣的自动化流水线：「视频配乐匹配」，用微调过的 WeMM-Video 多轮评估哪段背景音乐配哪段视频，只留一致性高的；「声音事件挖掘」，用 WeMM-Video 对野外视频做带时间戳的密集标注并验证，截出真正听得见又看得见的片段。文本数据扩充了多语言检索、代码、科学金融法律、长文档、推理型查询、带否定的多条件指令、智能体工具与记忆检索，并用大模型合成了双语查询文档对。

## 三、使用了哪些模型和计算资源？

| 项目 | 内容 |
|---|---|
| 初始化底座 | WeMM-Video（腾讯微信视觉团队自研的全模态基础模型，论文未给出其内部语言模型的名称）。Hugging Face 仓库 config.json 中的 model_type：0.9B 到 9B 为 `qwen3_5`（文本部分为 `qwen3_5_text`），35B-A3B 为 `qwen3_5_moe`，音频部分为 whisper。据此可推测语言骨干与 Qwen3.5 系列同架构，但这是据配置文件的推断，论文正文未明说 |
| 音频模块 | 基于 Whisper 的音频编码器、窗口级 Q-Former、线性投影 |
| 视觉模块 | 图片与视频帧共用的视觉编码器 |
| 家族尺寸 | 0.9B、3B、5B、9B（稠密）和 35B-A3B（混合专家 MoE，每个 token 激活约 3B 参数） |
| 蒸馏教师 | 家族内更大的模型，外加按模态和任务选取的专门教师，另有重排序器监督；具体型号论文未披露 |
| 训练框架 | WeChat-YATT 分布式训练库，覆盖稠密和 MoE 各尺寸 |
| GPU 型号和数量 | 论文未披露 |
| 训练数据总量 | 论文未披露总量；仅说明音频语料为数千万训练对 |
| 训练时长、推理吞吐 | 论文未披露 |

部署方面，GitHub 仓库提供了 vLLM 和 SGLang 的服务补丁（BF16），并给出 35B-A3B 需设置张量并行为 2（即至少两张 GPU）的说明；0.9B 还提供 FP8 与 GGUF 量化版本。这些来自仓库说明而非论文。

## 四、实验结果

论文在多个公开榜单和腾讯自建的真实业务数据上评测，默认都用全维度单向量。

**1. MMEB-v3（190 个任务，覆盖图像、视频、视觉文档、音频、复杂文本、智能体）。** 没有音频能力的模型，音频任务按 0 分计，所以总分有结构性差异。

| 模型 | 尺寸 | 总分 |
|---|---|---|
| jina-embeddings-v5-omni-nano | 1.0B | 38.9 |
| EmbeddingGemma 2 | 0.7B | 43.1 |
| Qwen3-VL-Embedding | 2B | 51.0 |
| Qwen3-VL-Embedding | 8B | 53.5 |
| WeMM-Embedding（上一代） | 9B | 59.3 |
| Ovis-Omni-Embedding | 3B | 58.5 |
| **WeMM-Embedding-Omni** | 0.9B | 58.1 |
| **WeMM-Embedding-Omni** | 3B | 61.8 |
| **WeMM-Embedding-Omni** | 5B | 63.8 |
| **WeMM-Embedding-Omni** | 9B | 64.7 |
| **WeMM-Embedding-Omni** | 35B-A3B | 65.4 |

0.9B 的小模型比 EmbeddingGemma 2 高 15.0 分，超过多数 2B 到 7B 的对手，但仍略低于 Ovis-Omni-3B（58.5）和上一代 WeMM-Embedding-9B（59.3）。35B-A3B 在视频（75.1）、复杂文本（54.8）、智能体（55.2）三类上是家族最高。

需要注意这张总分表有结构性偏差：Audio 类共 11 个任务，约占 190 个任务的 5.8%，而上一代 WeMM-Embedding-9B（59.3）、Qwen3-VL-Embedding 等不支持音频的模型在 Audio 一栏记 0.0，所以 65.4 对 59.3 的差距有一部分来自「不支持音频记 0」的规则。以 9B 对比上一代 9B 为例，总分高 5.4 分，其中音频类按 Audio 均分 57.0 乘以 11/190 约贡献 3.3 分（这是我据表 3 的算术，Neurohive 也有相同估计）；而 Image 类 9B 为 81.1、上一代 9B 为 81.0，几乎没有提升。另外 35B-A3B 并非处处最强：MMEB-v3 的 Audio 类 9B 为 57.0、35B-A3B 为 54.1。多向量匹配把 0.9B 在 6 个 LongEmbed 长文本任务上的均分从 60.8 提到 64.3，在 5 个视频检索任务上从 55.5 提到 56.4。

**2. 音频与音视频。**

| 榜单 | 最强对手 | WeMM-Embedding-Omni 最好成绩 |
|---|---|---|
| MAEB（30 个音频任务） | Ovis-Omni-Embedding-3B，57.3 | 9B，67.0；0.9B 也有 59.7 |
| MVEB（23 个视频任务，其中 18 个含音频或跨模态音频输入，5 个仅视觉；MVEB-TV 是 19 个纯视觉任务） | Ovis-Omni-Embedding-3B，61.8 | 35B-A3B，71.3；9B 为 70.4 |
| MVEB-TV（仅画面） | Qwen3-VL-Embedding-8B，60.9 | 35B-A3B，68.1 |

0.9B 在 MVEB 上就以 63.2 超过 Gemini Embedding 2（50.0）。论文摘要说领先「近 10 分」，对应 9B 的 MAEB 比 Ovis 高 9.7 分、35B-A3B 的 MVEB 比 Ovis 高 9.5 分。

同样，35B-A3B 在 MAEB 上为 64.6，低于 9B 的 67.0。

联合音视频编码的收益：和只看画面相比，加入音频后，MVEB 的 12 个任务子集平均提升 3.3 到 5.4 分（35B-A3B 达 65.7）；MMEB-v3 的 5 个音频丰富的视频任务提升 3.0 到 4.5 分，其中视频检索在 35B-A3B 上从 58.6 提到 67.3。

**3. 文本和图文。**

- MTEB 多语言 v2（131 个任务）：9B 和 35B-A3B 的九类均分为 59.2 和 59.8，是开源多模态和全模态模型中最高；多语言检索 9B 达 75.8、35B-A3B 达 75.2，高于 Gemini Embedding 2（70.0）和 8B 纯文本模型。35B-A3B 的多语言检索低于 9B（75.2 对 75.8）。但纯文本的专业选手总分仍更高，例如 harrier-oss-v1 27B 为 64.2，Gemini Embedding 2 为 61.2，差距主要来自分类和语义相似度。
- MIEB-lite（51 个图文任务）：35B-A3B 类别均分 73.9，比 LCO-Embedding-Omni-7B（68.8）高 5.1 分；0.9B 为 62.2。

**4. 闭集决策（Decision Index，初步探索）。** 5B 就在公开文本和视觉两个面板上超过 30B 的 MetaEncoder v0，文本面板（47.6）与 MetaEncoder v1 持平，视觉面板（68.1）高 6.7 分；9B 取得 54.1（文本）和 71.4（视觉），反而高于 35B-A3B 的 50.8 和 70.7。但论文也承认，专门的单塔决策模型在复杂推理上更强，例如 vLLM-SR d3-ultra 为 71.6（文本）和 75.5（视觉）。

**5. 腾讯内部真实业务评测（115 个任务）。** 图文 87 个任务：9B 为 73.6，高于 Qwen3-VL-Embedding-8B（62.0）和 Ovis-VL-Embedding-9B（63.0），也高于上一代 WeMM-Embedding-9B（71.7）；3B 为 71.0。音频 28 个任务：3B 为 61.5，9B 为 64.4，而 Ovis-Omni-Embedding-3B 为 33.9，E5-Omni-7B 为 40.0。

**6. 局限。** 论文没有做系统的消融实验；这些结果都是作者自己跑出来或引用榜单的，论文中没有独立第三方复现。35B-A3B 并非处处最强，例如音频 MAEB 上 9B 更高（67.0 对 64.6）。

## 五、潜在应用与已落地应用

**潜在方向：**

- 跨模态搜索：用一句话找视频片段、找歌曲、找某段对话，或「以图搜声音」。
- 视频推荐与内容审核：同时利用画面和声音理解短视频、直播。
- 为视频配乐：论文中的「视频配乐匹配」任务正对应这一场景。
- 智能体与 RAG 的记忆、工具检索：同一个检查点既能搜库又能在候选工具里做选择。
- 端侧与大规模服务的分层部署：0.9B 面向端侧，35B-A3B 每个 token 只激活约 3B 参数，适合线上大规模服务；向量可用 MRL 截短来省存储。

**已落地与开源情况：**

- 论文称模型在微信的真实应用任务上较强基线有明显提升，并以 115 个来自微信业务的任务做评测；但没有披露具体是哪些产品、上线规模，细节论文未披露。此外，上一代 WeMM-Embedding 的论文和公开介绍提到已用于微信视频号、公众号等场景，本代的具体上线情况论文未说明。
- 已开源：权重和代码都已发布，在 [Hugging Face 的 tencent 模型集合](https://huggingface.co/collections/tencent/wemm-embedding)和 [GitHub 仓库 Tencent/WeMM-Embedding](https://github.com/Tencent/WeMM-Embedding)中，GitHub 的更新日志标明 2026-12-08 发布。模型卡标注许可证为 Apache 2.0。五个尺寸各有 BF16 模型卡，例如 [0.9B](https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B) 和 [35B-A3B](https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B)，0.9B 另有 FP8 和 GGUF 量化版；支持 Sentence Transformers、vLLM（带补丁）和 SGLang（带补丁）。
- Hugging Face 论文页还关联了三个社区演示 Space（Draw Challenge、RPS、Face Charades 等小游戏）。

## 六、网络上的讨论与评价

我用论文标题、模型名和 arXiv ID 搜了网页搜索、Hacker News（Algolia 接口）、Reddit、alphaxiv、Pith 和 Hugging Face 论文页评论区，结果如下：

- [Hugging Face 论文页](https://huggingface.co/papers/2612.15097)：截至撰写时有 55 个点赞，评论区除作者之一（Junjie Zhou）自己贴出的 GitHub 链接与简介外，只有 Librarian Bot 的自动留言，没有第三方实质性讨论。
- [Hacker News 帖子](https://news.ycombinator.com/item?id=50837723)：标题为「Tencent open-sources WeMM-Embedding-Omni: 35B-A3B tops MMEB-v3 at 65.4」，2026-12-10 发布，3 分，0 条评论，没有实质讨论。
- [Neurohive 报道](https://neurohive.io/en/news/wemm-embedding-omni-tencent-omnimodal-embeddings/)：属于新闻转述，同时给出了几点批评：所有数字都来自腾讯自己，暂无独立复现；MMEB-v3 的领先有一部分来自规则（不支持音频的模型在 11 个音频任务上记 0 分）；纯文本是最弱项，Gemini Embedding 2 等在分类和相似度上更好；35B-A3B 并非处处最强，9B 的音频更好；仅做图像任务时，相比上一代几乎没有提升。这些观点与论文表格一致，可信度较高，但文中的成本估算是作者自己的算术，不是论文结论：例如按 Gemini Embedding 2 的 API 计价，处理 1000 小时录音约 576 美元，批处理约 288 美元（文章原话含有这些估算，我未独立核实价格）。
- [AI Weekly 简讯](https://aiweekly.co/alerts/tencent-opens-wemm-embedding-omni-hits-654-on-mmeb-v3)和 [Emergent 资讯](https://emergent.sh/news/tencent-wemm-embedding-omni-tops-mmeb-v3-65-4)：标题转述 65.4 分的成绩，属于新闻改写。AI Weekly 含一段编辑评论，认为单一双编码器覆盖五种模态会加固腾讯在检索基础设施上的开源权重影响力，也给团队提供了替代分别建多个编码器的选项，属观点性点评，没有实质性新证据，页面其余是付费产品推广。
- Reddit 在我的请求下返回拦截页（网络策略封锁），没能拿到内容；alphaxiv 页面（[链接](https://www.alphaxiv.org/abs/2612.15097)）可打开，只有摘要、作者和 AI 生成概览，没有用户评论（概览里复述了论文的音视频对比：MVEB 12 任务子集上 35B-A3B 从 61.3 提到 65.7、检索从 69.0 提到 77.7，MMEB-v3 的 5 个音频视频任务从 70.4 提到 74.9）；pith.science 被人机验证拦截（405），没能拿到内容。此外有两个二手页面：[hyper.ai 论文页](https://hyper.ai/en/papers/2612.15097)，以及 GitHub 上 Larry-PaperClaw 仓库的摘要 issue（只有双语摘要，不是社区讨论）。知乎、微信公众号、X 没有搜到该论文的专门讨论。

## 七、思维导图

```mermaid
mindmap
  root((WeMM-Embedding-Omni 全模态嵌入))
    背景与动机
      上一代WeMM-Embedding听不见声音
      全模态模型的短板
        文本和视觉落后于纯VL模型
        音频与音视频能力有待提升
    架构与表示
      WeMM-Video底座
        Whisper音频编码器加窗口级Q-Former
      末尾embedding标记取向量加L2归一化
      Matryoshka MRL前缀截断后再归一化
    三阶段训练
      阶段一 全模态对齐
        InfoNCE加难负例加去重掩码
        CoSENT排序损失
      阶段二 多教师蒸馏
        温度缩放分布的双向KL蒸馏
        一个数据集配一位教师加reranker监督
      阶段三 联合适配
        闭集决策InfoNCE与KL软标签
        每128 token插入embedding的多向量max匹配
    数据构建
      音频数千万训练对
        视频配乐匹配与声音事件挖掘
      音视频原声数据与时序定位
      文本检索扩充
    实验结果
      MMEB-v3 190任务
        35B-A3B得65.4 0.9B得58.1
      音频与音视频
        MAEB 9B得67.0 MVEB 35B-A3B得71.3
        联合音视频比纯视觉高3.3到5.4分
      文本图文与决策
        MIEB-lite 73.9 MTEB检索75.8
        Decision Index 9B得54.1文本71.4视觉
    影响与局限
      Apache 2.0开源五个尺寸
      算力与训练耗时论文未披露
      纯文本分类与STS落后专用模型
      决策任务弱于单塔模型
```
