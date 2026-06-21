# 学习型 KV Cache 管理策略研究



**副标题：**面向大语言模型推理的缓存替换小复现



**摘要：**大语言模型推理需要保存历史 Key 和 Value 矩阵。长上下文和多轮对话会放大 KV Cache 的容量压力。本文从系统结构角度分析该问题，设计一种轻量学习型替换策略，并用合成注意力追踪完成小复现。实验表明，该策略能够减少片外读取次数，但收益依赖追踪特征和容量设置。



**关键词：**大语言模型；KV Cache；缓存替换；学习型缓存；系统结构



## 1 引言

Transformer 结构推动了大语言模型的发展。模型在生成每一个新 token 时，需要访问历史 token 对应的 Key 和 Value 向量。推理框架通常将这些向量缓存在显存或片上缓存附近，以避免重复计算注意力结果。这个缓存被称为 KV Cache。

KV Cache 的规模随序列长度、层数和注意力头数线性增长。对一个长上下文请求而言，计算单元的乘加能力并不是唯一瓶颈。历史向量的保存、读取和搬运也会限制系统吞吐。该现象与计算机系统结构课程中讨论的存储层次、缓存替换和访存局部性密切相关。

本文聚焦大语言模型推理中的 KV Cache 管理策略。该问题表面上属于模型推理优化，实质上却是典型的系统结构问题。它涉及缓存容量、片外访存、替换策略、数据搬运和硬件资源利用率。若缓存管理策略不合理，推理系统会在高并发和长上下文场景下产生明显延迟。

本文的目标不是复现完整大模型推理系统。完整系统涉及张量并行、连续批处理、内存分页和 GPU 内核调度。作为课程小复现，本文抽象出“历史 token 是否仍值得保留”这一核心问题，并比较 Recent-only、LRU、H2O-like 和 Learned 四种策略。该抽象保留了缓存容量有限、访问存在局部性和部分旧 token 会被重新访问三个关键特征。

围绕这一核心问题，本文首先分析 KV Cache 的形成机制和容量增长规律。随后从系统结构角度讨论缓存替换的代价，并提出一种轻量学习型替换策略。最后，本文用可运行的仿真实验比较不同策略的命中率和片外读取开销。



## 2 研究背景

Transformer 的自注意力机制会为每个位置生成 Query、Key 和 Value。生成式推理通常采用自回归方式。系统先处理提示词，再逐步生成新 token。若每一步都重新计算所有历史位置的 Key 和 Value，时间开销会随序列增长而迅速增加。

KV Cache 的作用是保存历史位置已经计算出的 Key 和 Value。生成第 t 个 token 时，系统只需要计算新 token 的 Key 和 Value，然后让新 Query 与历史缓存进行注意力计算。这个机制降低了重复计算量，却把问题转移到缓存容量和访存带宽上。

从系统结构角度看，KV Cache 不是普通软件数组。它经常位于 GPU 显存中，并受到页式管理、批处理调度和内存带宽约束。PagedAttention 通过把 KV Cache 划分为块并进行分页管理，降低了连续内存分配带来的浪费。FlashAttention 则强调 I/O 感知，说明注意力计算的性能经常受数据搬运影响。

当上下文很长或请求数量很多时，系统无法无限保留所有历史向量。简单做法是保留最近窗口。LRU 策略会保留最近访问过的块。H2O 等方法指出，一些 token 在注意力中长期保持高重要性，应当优先保留。学习型缓存进一步尝试用轻量模型预测未来重用价值。

传统缓存策略通常假定程序访问具有时间局部性和空间局部性。大语言模型推理也有局部性，但这种局部性更受语义结构影响。开头的角色设定、输出格式和关键实体可能长期有效。普通缓存策略难以直接理解这些语义因素，只能从访问历史中间接观察它们。



## 3 KV Cache 的系统结构问题

设模型有 L 层，每层有 H 个注意力头，每个头的维度为 d_h，每个元素占 b 字节。若缓存 T 个历史 token，则 KV Cache 的近似容量可写为：

M_KV = 2 × L × H × d_h × b × T        （3-1）

式中，M_KV 表示缓存容量。系数 2 对应 Key 和 Value 两类向量。L、H、d_h、b 和 T 分别表示层数、注意力头数、头维度、元素字节数和历史 token 数。

公式（3-1）说明，序列长度是 KV Cache 容量增长的直接因素。以多轮对话为例，用户反复追加输入会让 T 持续增加。若系统同时服务多个请求，则总缓存需求还要乘以并发请求数。显存容量不足时，系统可能需要驱逐缓存、量化缓存或把部分缓存移动到较慢存储层。

缓存替换的难点在于访问模式并不完全等同于普通程序。最近 token 通常重要，因为语言模型具有明显的局部上下文依赖。开头的系统提示、任务说明和格式约束也可能在后续生成中反复被关注。某些主题词在相隔较远的位置还会重新出现。只依赖“最近访问”可能忽略这类长期重要 token。

从硬件视角看，错误驱逐会造成两类代价。第一类是片外读取或重算代价，它会增加延迟。第二类是缓存空间浪费，它会降低可并发服务的请求数。更好的策略应当在近期局部性和长期重要性之间取得平衡。

工程系统还需要确定替换粒度。token 级替换最容易分析，但实际推理框架常以块或页为单位管理缓存。块级管理可以降低元数据开销，也便于批量搬运。它的问题是一个块内部可能同时包含高价值 token 和低价值 token。若整个块被驱逐，系统会损失其中仍然重要的内容。

另一个问题是替换决策的时机。若每次生成都重新计算所有缓存块的重要性，控制开销可能抵消收益。更可行的方式是在容量紧张、批处理变化或上下文长度跨过阈值时触发评估。本文的小复现采用每次容量溢出时评估候选块的方式，便于观察不同策略的基本行为。



## 4 学习型缓存策略设计

本文设计的学习型策略采用轻量线性预测器。该策略不依赖深度模型，也不引入复杂训练框架。它的输入特征来自缓存块的运行状态，包括 token 位置、是否属于开头位置、累计访问次数、上次访问间隔、相对位置和是否处于近期窗口。

对缓存块 i，预测器输出未来一段窗口内的重用价值：

û_i = w^T x_i        （4-1）

式中，û_i 表示预测重用价值。w 表示模型参数。x_i 表示缓存块 i 的特征向量。训练标签为未来 32 个生成步中该 token 被访问的次数。

当缓存容量不足时，策略选择预测价值最低的块作为驱逐对象：

v = arg min_i û_i        （4-2）

式中，v 表示被驱逐的缓存块。候选集合排除当前生成步正在访问的 token。若所有缓存块都属于保护集合，则退化为在全体缓存块中选择。

该方法的优点是实现简单，适合课程小复现。它能够把历史访问频率、最近访问间隔和位置特征合并到一个统一分数中。它的缺点也很明显。线性模型只能表达有限关系，训练追踪若与测试追踪差异较大，预测结果可能失效。因此，本文把该方法视为学习型缓存的最小原型，而不是完整工程方案。

该策略的训练过程采用离线方式。仿真器先生成若干条训练追踪，再为候选 token 统计未来 32 个生成步内的访问次数。线性模型通过岭回归求解参数。这个过程不需要反向传播，也不需要深度学习框架。它更接近系统课程中的性能建模实验。

在真实系统中，预测器必须足够轻量。一次替换决策不能引入复杂神经网络推理，否则缓存管理本身会成为新的瓶颈。因此，本文选择线性模型具有合理性。它牺牲了一部分表达能力，但保留了可解释性和低运行开销。



## 5 小复现实验

实验使用 Python 实现。代码生成 10 条训练追踪和 20 条测试追踪。每条追踪包含 720 个 token。每个生成步会访问若干历史 token，访问分数由近期局部性、开头 token、主题锚点和随机显著性共同决定。主题锚点会隔一段时间重新被访问，用来模拟长对话中旧信息再次变得重要的情况。

缓存容量设置为 96 个 token。该容量小于完整序列长度，因此策略必须驱逐部分历史 token。实验比较四种策略。Recent-only 保留位置最近的 token。LRU 保留最近访问过的 token。H2O-like 使用累计访问次数和近期窗口形成启发式分数。Learned 使用第 4 节的线性预测器。

评价指标包括缓存命中率、每千 token 的片外读取次数和归一化访问延迟。归一化访问延迟把缓存命中记为 1 个单位，把缓存未命中记为 8 个单位。该设定不是硬件实测值，而是用于体现片外访问更慢这一系统结构事实。

复现代码分为三部分。第一部分生成合成追踪。第二部分训练线性预测器。第三部分在同一测试集上运行四种替换策略，并把结果写入 CSV 文件。图表由脚本自动生成，论文中的实验表格也从 CSV 读取。这样可以避免手工修改数据时产生不一致。

该复现的可重复性较好。脚本固定随机种子，训练集和测试集数量也固定。重新运行脚本时，输出的命中率、片外读取次数和图表应保持一致。若改变缓存容量或访问追踪生成方式，结果可能发生变化。这一点也体现了缓存研究对工作负载的敏感性。



## 6 结果分析与讨论

实验结果显示，Recent-only 的片外读取次数最高。这说明只保留最近 token 会丢失一部分长期重要信息。LRU 的效果明显更好，因为它能够保留最近被实际访问过的旧 token。H2O-like 在本实验中没有超过 LRU，原因是启发式累计访问分数会保留部分已经过时的高频 token。

Learned 策略取得最高命中率，并把每千 token 的片外读取次数从 LRU 的 35.67 次降至 28.16 次。按该指标计算，片外读取次数约减少 21.05%。这个结果说明，即使是很小的线性模型，也能从访问间隔和位置特征中学习到一部分未来重用规律。

需要注意的是，该复现实验使用合成追踪。它不能代表真实大模型在所有任务上的行为。真实系统还需要考虑 KV Cache 分块粒度、页表维护、批处理中的请求到达顺序、GPU 内核执行和显存碎片。本文实验更适合作为课程层面的机制验证。

从系统结构课程角度看，该实验提供了三个启示。第一，缓存替换策略的优劣取决于访问局部性。第二，单纯增加容量并不能消除替换决策的重要性。第三，学习型策略只有在特征与未来访问存在稳定关联时才有价值。

H2O-like 在本实验中表现不佳，并不意味着 H2O 思想本身无效。本文实现的是简化版本，只使用累计访问次数和近期窗口。真实方法还会结合注意力分布和更细的保留规则。该现象提醒我们，论文复现需要区分“思想验证”和“完整算法复现”。小复现适合验证机制方向，但不能替代严格工程评测。

Learned 策略的优势也应谨慎理解。它在测试追踪上减少了片外读取次数，但训练追踪和测试追踪来自同一生成模型。若真实请求的主题变化更剧烈，或者模型注意力模式与合成追踪差异较大，线性预测器可能需要重新训练。学习型缓存的工程价值取决于稳定工作负载、低预测开销和可靠退化机制。

对课程作业而言，这个结果已经足以支撑选题。它把大模型推理问题转化为缓存管理问题，并通过可运行代码展示不同策略的差异。它还保留了进一步扩展的空间，例如把合成追踪替换为真实注意力日志，或把 token 级替换改成页式块替换。



## 7 结论

本文研究了大语言模型推理中的 KV Cache 管理策略。该问题与缓存、存储层次和访存带宽直接相关，也可以结合轻量机器学习方法进行机制验证。

论文分析了 KV Cache 的容量增长规律和替换难点，设计了一个轻量学习型替换策略，并用合成注意力追踪完成了仿真实验。结果表明，学习型策略在该追踪上优于 LRU，并能减少片外读取次数。

后续工作可以从三个方向展开。第一，使用真实模型导出的注意力权重替代合成追踪。第二，把 token 级替换扩展为块级替换。第三，把缓存策略与动态批处理、PagedAttention 和 KV Cache 量化结合起来评估。

总体来看，KV Cache 管理把大模型推理中的性能问题具体化为缓存替换问题。这个视角能够帮助读者理解软件推理框架背后的存储层次压力，也能体现系统结构方法在人工智能计算中的应用价值。



## 参考文献

[1]Vaswani A, Shazeer N, Parmar N, et al.: Attention Is All You Need, Advances in Neural Information Processing Systems, 2017, 30.

[2]Kwon W, Li Z, Zhuang S, et al.: Efficient Memory Management for Large Language Model Serving with PagedAttention, Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023: 611-626.

[3]Dao T, Fu D Y, Ermon S, Rudra A, Ré C.: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness, Advances in Neural Information Processing Systems, 2022, 35: 16344-16359.

[4]Dao T.: FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning, International Conference on Learning Representations, 2024.

[5]Yu G-I, Jeong J S, Kim G-W, Kim S, Chun B-G.: Orca: A Distributed Serving System for Transformer-Based Generative Models, Proceedings of the 16th USENIX Symposium on Operating Systems Design and Implementation, 2022: 521-538.

[6]Sheng Y, Zheng L, Yuan B, et al.: FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU, Proceedings of the 40th International Conference on Machine Learning, 2023.

[7]Xiao G, Tian Y, Chen B, Han S, Lewis M.: Efficient Streaming Language Models with Attention Sinks, International Conference on Learning Representations, 2024.

[8]Zhang Z, Sheng Y, Zhou T, et al.: H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models, Advances in Neural Information Processing Systems, 2023, 36.

[9]Liu Z, Desai A, Lian F, et al.: Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time, Advances in Neural Information Processing Systems, 2023, 36.

[10]Ge S, Zhang Y, Liu L, Zhang M, Han J, Gao J.: Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs, International Conference on Learning Representations, 2024.

[11]Liu Z, Zhao C, Fedorov I, et al.: KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache, Proceedings of the 41st International Conference on Machine Learning, 2024.

[12]Belady L A.: A Study of Replacement Algorithms for a Virtual-Storage Computer, IBM Systems Journal, 1966, 5(2): 78-101.

[13]Mattson R L, Gecsei J, Slutz D R, Traiger I L.: Evaluation Techniques for Storage Hierarchies, IBM Systems Journal, 1970, 9(2): 78-117.

[14]Kraska T, Beutel A, Chi E H, Dean J, Polyzotis N.: The Case for Learned Index Structures, Proceedings of the ACM SIGMOD International Conference on Management of Data, 2018: 489-504.

[15]Vietri G, Rodriguez C, Martinez W A, Lyons S, Liu J, Rangaswami R, Zhao M.: Driving Cache Replacement with ML-based LeCaR, Proceedings of the 10th USENIX Workshop on Hot Topics in Storage and File Systems, 2018.

[16]Hennessy J L, Patterson D A.: Computer Architecture: A Quantitative Approach, Morgan Kaufmann, 2019.

[17]Patterson D A, Hennessy J L.: Computer Organization and Design RISC-V Edition, Morgan Kaufmann, 2021.