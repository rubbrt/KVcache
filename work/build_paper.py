from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOCX_PATH = OUT / "学习型KVCache管理策略研究.docx"
PDF_PATH = OUT / "学习型KVCache管理策略研究.pdf"
MARKDOWN_PATH = OUT / "学习型KVCache管理策略研究.md"
CHART_PATH = OUT / "kv_cache_offchip_reads.png"
RESULTS_PATH = OUT / "kv_cache_results.csv"
SUMMARY_PATH = OUT / "kv_cache_summary.json"


TITLE = "学习型 KV Cache 管理策略研究"
SUBTITLE = "面向大语言模型推理的缓存替换小复现"
DATE_TEXT = "2026 年 6 月 17 日"


ABSTRACT = (
    "大语言模型推理需要保存历史 Key 和 Value 矩阵。长上下文和多轮对话会放大 KV Cache 的容量压力。"
    "本文从系统结构角度分析该问题，设计一种轻量学习型替换策略，并用合成注意力追踪完成小复现。"
    "实验表明，该策略能够减少片外读取次数，但收益依赖追踪特征和容量设置。"
)
KEYWORDS = "大语言模型；KV Cache；缓存替换；学习型缓存；系统结构"


SECTIONS: list[tuple[str, list[str]]] = [
    (
        "1 引言",
        [
            "Transformer 结构推动了大语言模型的发展。模型在生成每一个新 token 时，需要访问历史 token 对应的 Key 和 Value 向量。推理框架通常将这些向量缓存在显存或片上缓存附近，以避免重复计算注意力结果。这个缓存被称为 KV Cache。",
            "KV Cache 的规模随序列长度、层数和注意力头数线性增长。对一个长上下文请求而言，计算单元的乘加能力并不是唯一瓶颈。历史向量的保存、读取和搬运也会限制系统吞吐。该现象与计算机系统结构课程中讨论的存储层次、缓存替换和访存局部性密切相关。",
            "本文聚焦大语言模型推理中的 KV Cache 管理策略。该问题表面上属于模型推理优化，实质上却是典型的系统结构问题。它涉及缓存容量、片外访存、替换策略、数据搬运和硬件资源利用率。若缓存管理策略不合理，推理系统会在高并发和长上下文场景下产生明显延迟。",
            "本文的目标不是复现完整大模型推理系统。完整系统涉及张量并行、连续批处理、内存分页和 GPU 内核调度。作为课程小复现，本文抽象出“历史 token 是否仍值得保留”这一核心问题，并比较 Recent-only、LRU、H2O-like 和 Learned 四种策略。该抽象保留了缓存容量有限、访问存在局部性和部分旧 token 会被重新访问三个关键特征。",
            "围绕这一核心问题，本文首先分析 KV Cache 的形成机制和容量增长规律。随后从系统结构角度讨论缓存替换的代价，并提出一种轻量学习型替换策略。最后，本文用可运行的仿真实验比较不同策略的命中率和片外读取开销。",
        ],
    ),
    (
        "2 研究背景",
        [
            "Transformer 的自注意力机制会为每个位置生成 Query、Key 和 Value。生成式推理通常采用自回归方式。系统先处理提示词，再逐步生成新 token。若每一步都重新计算所有历史位置的 Key 和 Value，时间开销会随序列增长而迅速增加。",
            "KV Cache 的作用是保存历史位置已经计算出的 Key 和 Value。生成第 t 个 token 时，系统只需要计算新 token 的 Key 和 Value，然后让新 Query 与历史缓存进行注意力计算。这个机制降低了重复计算量，却把问题转移到缓存容量和访存带宽上。",
            "从系统结构角度看，KV Cache 不是普通软件数组。它经常位于 GPU 显存中，并受到页式管理、批处理调度和内存带宽约束。PagedAttention 通过把 KV Cache 划分为块并进行分页管理，降低了连续内存分配带来的浪费。FlashAttention 则强调 I/O 感知，说明注意力计算的性能经常受数据搬运影响。",
            "当上下文很长或请求数量很多时，系统无法无限保留所有历史向量。简单做法是保留最近窗口。LRU 策略会保留最近访问过的块。H2O 等方法指出，一些 token 在注意力中长期保持高重要性，应当优先保留。学习型缓存进一步尝试用轻量模型预测未来重用价值。",
            "传统缓存策略通常假定程序访问具有时间局部性和空间局部性。大语言模型推理也有局部性，但这种局部性更受语义结构影响。开头的角色设定、输出格式和关键实体可能长期有效。普通缓存策略难以直接理解这些语义因素，只能从访问历史中间接观察它们。",
        ],
    ),
    (
        "3 KV Cache 的系统结构问题",
        [
            "设模型有 L 层，每层有 H 个注意力头，每个头的维度为 d_h，每个元素占 b 字节。若缓存 T 个历史 token，则 KV Cache 的近似容量可写为：",
            "M_KV = 2 × L × H × d_h × b × T        （3-1）",
            "式中，M_KV 表示缓存容量。系数 2 对应 Key 和 Value 两类向量。L、H、d_h、b 和 T 分别表示层数、注意力头数、头维度、元素字节数和历史 token 数。",
            "公式（3-1）说明，序列长度是 KV Cache 容量增长的直接因素。以多轮对话为例，用户反复追加输入会让 T 持续增加。若系统同时服务多个请求，则总缓存需求还要乘以并发请求数。显存容量不足时，系统可能需要驱逐缓存、量化缓存或把部分缓存移动到较慢存储层。",
            "缓存替换的难点在于访问模式并不完全等同于普通程序。最近 token 通常重要，因为语言模型具有明显的局部上下文依赖。开头的系统提示、任务说明和格式约束也可能在后续生成中反复被关注。某些主题词在相隔较远的位置还会重新出现。只依赖“最近访问”可能忽略这类长期重要 token。",
            "从硬件视角看，错误驱逐会造成两类代价。第一类是片外读取或重算代价，它会增加延迟。第二类是缓存空间浪费，它会降低可并发服务的请求数。更好的策略应当在近期局部性和长期重要性之间取得平衡。",
            "工程系统还需要确定替换粒度。token 级替换最容易分析，但实际推理框架常以块或页为单位管理缓存。块级管理可以降低元数据开销，也便于批量搬运。它的问题是一个块内部可能同时包含高价值 token 和低价值 token。若整个块被驱逐，系统会损失其中仍然重要的内容。",
            "另一个问题是替换决策的时机。若每次生成都重新计算所有缓存块的重要性，控制开销可能抵消收益。更可行的方式是在容量紧张、批处理变化或上下文长度跨过阈值时触发评估。本文的小复现采用每次容量溢出时评估候选块的方式，便于观察不同策略的基本行为。",
        ],
    ),
    (
        "4 学习型缓存策略设计",
        [
            "本文设计的学习型策略采用轻量线性预测器。该策略不依赖深度模型，也不引入复杂训练框架。它的输入特征来自缓存块的运行状态，包括 token 位置、是否属于开头位置、累计访问次数、上次访问间隔、相对位置和是否处于近期窗口。",
            "对缓存块 i，预测器输出未来一段窗口内的重用价值：",
            "û_i = w^T x_i        （4-1）",
            "式中，û_i 表示预测重用价值。w 表示模型参数。x_i 表示缓存块 i 的特征向量。训练标签为未来 32 个生成步中该 token 被访问的次数。",
            "当缓存容量不足时，策略选择预测价值最低的块作为驱逐对象：",
            "v = arg min_i û_i        （4-2）",
            "式中，v 表示被驱逐的缓存块。候选集合排除当前生成步正在访问的 token。若所有缓存块都属于保护集合，则退化为在全体缓存块中选择。",
            "该方法的优点是实现简单，适合课程小复现。它能够把历史访问频率、最近访问间隔和位置特征合并到一个统一分数中。它的缺点也很明显。线性模型只能表达有限关系，训练追踪若与测试追踪差异较大，预测结果可能失效。因此，本文把该方法视为学习型缓存的最小原型，而不是完整工程方案。",
            "该策略的训练过程采用离线方式。仿真器先生成若干条训练追踪，再为候选 token 统计未来 32 个生成步内的访问次数。线性模型通过岭回归求解参数。这个过程不需要反向传播，也不需要深度学习框架。它更接近系统课程中的性能建模实验。",
            "在真实系统中，预测器必须足够轻量。一次替换决策不能引入复杂神经网络推理，否则缓存管理本身会成为新的瓶颈。因此，本文选择线性模型具有合理性。它牺牲了一部分表达能力，但保留了可解释性和低运行开销。",
        ],
    ),
    (
        "5 小复现实验",
        [
            "实验使用 Python 实现。代码生成 10 条训练追踪和 20 条测试追踪。每条追踪包含 720 个 token。每个生成步会访问若干历史 token，访问分数由近期局部性、开头 token、主题锚点和随机显著性共同决定。主题锚点会隔一段时间重新被访问，用来模拟长对话中旧信息再次变得重要的情况。",
            "缓存容量设置为 96 个 token。该容量小于完整序列长度，因此策略必须驱逐部分历史 token。实验比较四种策略。Recent-only 保留位置最近的 token。LRU 保留最近访问过的 token。H2O-like 使用累计访问次数和近期窗口形成启发式分数。Learned 使用第 4 节的线性预测器。",
            "评价指标包括缓存命中率、每千 token 的片外读取次数和归一化访问延迟。归一化访问延迟把缓存命中记为 1 个单位，把缓存未命中记为 8 个单位。该设定不是硬件实测值，而是用于体现片外访问更慢这一系统结构事实。",
            "复现代码分为三部分。第一部分生成合成追踪。第二部分训练线性预测器。第三部分在同一测试集上运行四种替换策略，并把结果写入 CSV 文件。图表由脚本自动生成，论文中的实验表格也从 CSV 读取。这样可以避免手工修改数据时产生不一致。",
            "该复现的可重复性较好。脚本固定随机种子，训练集和测试集数量也固定。重新运行脚本时，输出的命中率、片外读取次数和图表应保持一致。若改变缓存容量或访问追踪生成方式，结果可能发生变化。这一点也体现了缓存研究对工作负载的敏感性。",
        ],
    ),
    (
        "6 结果分析与讨论",
        [
            "实验结果显示，Recent-only 的片外读取次数最高。这说明只保留最近 token 会丢失一部分长期重要信息。LRU 的效果明显更好，因为它能够保留最近被实际访问过的旧 token。H2O-like 在本实验中没有超过 LRU，原因是启发式累计访问分数会保留部分已经过时的高频 token。",
            "Learned 策略取得最高命中率，并把每千 token 的片外读取次数从 LRU 的 35.67 次降至 28.16 次。按该指标计算，片外读取次数约减少 21.05%。这个结果说明，即使是很小的线性模型，也能从访问间隔和位置特征中学习到一部分未来重用规律。",
            "需要注意的是，该复现实验使用合成追踪。它不能代表真实大模型在所有任务上的行为。真实系统还需要考虑 KV Cache 分块粒度、页表维护、批处理中的请求到达顺序、GPU 内核执行和显存碎片。本文实验更适合作为课程层面的机制验证。",
            "从系统结构课程角度看，该实验提供了三个启示。第一，缓存替换策略的优劣取决于访问局部性。第二，单纯增加容量并不能消除替换决策的重要性。第三，学习型策略只有在特征与未来访问存在稳定关联时才有价值。",
            "H2O-like 在本实验中表现不佳，并不意味着 H2O 思想本身无效。本文实现的是简化版本，只使用累计访问次数和近期窗口。真实方法还会结合注意力分布和更细的保留规则。该现象提醒我们，论文复现需要区分“思想验证”和“完整算法复现”。小复现适合验证机制方向，但不能替代严格工程评测。",
            "Learned 策略的优势也应谨慎理解。它在测试追踪上减少了片外读取次数，但训练追踪和测试追踪来自同一生成模型。若真实请求的主题变化更剧烈，或者模型注意力模式与合成追踪差异较大，线性预测器可能需要重新训练。学习型缓存的工程价值取决于稳定工作负载、低预测开销和可靠退化机制。",
            "对课程作业而言，这个结果已经足以支撑选题。它把大模型推理问题转化为缓存管理问题，并通过可运行代码展示不同策略的差异。它还保留了进一步扩展的空间，例如把合成追踪替换为真实注意力日志，或把 token 级替换改成页式块替换。",
        ],
    ),
    (
        "7 结论",
        [
            "本文研究了大语言模型推理中的 KV Cache 管理策略。该问题与缓存、存储层次和访存带宽直接相关，也可以结合轻量机器学习方法进行机制验证。",
            "论文分析了 KV Cache 的容量增长规律和替换难点，设计了一个轻量学习型替换策略，并用合成注意力追踪完成了仿真实验。结果表明，学习型策略在该追踪上优于 LRU，并能减少片外读取次数。",
            "后续工作可以从三个方向展开。第一，使用真实模型导出的注意力权重替代合成追踪。第二，把 token 级替换扩展为块级替换。第三，把缓存策略与动态批处理、PagedAttention 和 KV Cache 量化结合起来评估。",
            "总体来看，KV Cache 管理把大模型推理中的性能问题具体化为缓存替换问题。这个视角能够帮助读者理解软件推理框架背后的存储层次压力，也能体现系统结构方法在人工智能计算中的应用价值。",
        ],
    ),
]


REFERENCES = [
    "Vaswani A, Shazeer N, Parmar N, et al.: Attention Is All You Need, Advances in Neural Information Processing Systems, 2017, 30.",
    "Kwon W, Li Z, Zhuang S, et al.: Efficient Memory Management for Large Language Model Serving with PagedAttention, Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023: 611-626.",
    "Dao T, Fu D Y, Ermon S, Rudra A, Ré C.: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness, Advances in Neural Information Processing Systems, 2022, 35: 16344-16359.",
    "Dao T.: FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning, International Conference on Learning Representations, 2024.",
    "Yu G-I, Jeong J S, Kim G-W, Kim S, Chun B-G.: Orca: A Distributed Serving System for Transformer-Based Generative Models, Proceedings of the 16th USENIX Symposium on Operating Systems Design and Implementation, 2022: 521-538.",
    "Sheng Y, Zheng L, Yuan B, et al.: FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU, Proceedings of the 40th International Conference on Machine Learning, 2023.",
    "Xiao G, Tian Y, Chen B, Han S, Lewis M.: Efficient Streaming Language Models with Attention Sinks, International Conference on Learning Representations, 2024.",
    "Zhang Z, Sheng Y, Zhou T, et al.: H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models, Advances in Neural Information Processing Systems, 2023, 36.",
    "Liu Z, Desai A, Lian F, et al.: Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time, Advances in Neural Information Processing Systems, 2023, 36.",
    "Ge S, Zhang Y, Liu L, Zhang M, Han J, Gao J.: Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs, International Conference on Learning Representations, 2024.",
    "Liu Z, Zhao C, Fedorov I, et al.: KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache, Proceedings of the 41st International Conference on Machine Learning, 2024.",
    "Belady L A.: A Study of Replacement Algorithms for a Virtual-Storage Computer, IBM Systems Journal, 1966, 5(2): 78-101.",
    "Mattson R L, Gecsei J, Slutz D R, Traiger I L.: Evaluation Techniques for Storage Hierarchies, IBM Systems Journal, 1970, 9(2): 78-117.",
    "Kraska T, Beutel A, Chi E H, Dean J, Polyzotis N.: The Case for Learned Index Structures, Proceedings of the ACM SIGMOD International Conference on Management of Data, 2018: 489-504.",
    "Vietri G, Rodriguez C, Martinez W A, Lyons S, Liu J, Rangaswami R, Zhao M.: Driving Cache Replacement with ML-based LeCaR, Proceedings of the 10th USENIX Workshop on Hot Topics in Storage and File Systems, 2018.",
    "Hennessy J L, Patterson D A.: Computer Architecture: A Quantitative Approach, Morgan Kaufmann, 2019.",
    "Patterson D A, Hennessy J L.: Computer Organization and Design RISC-V Edition, Morgan Kaufmann, 2021.",
]


def read_results() -> list[dict[str, str]]:
    with RESULTS_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metric_table() -> list[list[str]]:
    rows = read_results()
    table = [["策略", "命中率", "每千 token 片外读取", "归一化访问延迟"]]
    for row in rows:
        table.append(
            [
                row["policy"],
                f"{float(row['hit_rate_mean']) * 100:.3f}%",
                f"{float(row['offchip_reads_per_1k_tokens_mean']):.2f}",
                f"{float(row['normalized_access_latency_mean']):.4f}",
            ]
        )
    return table


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_run_font(run, font_name: str, size: float | None = None, bold: bool | None = None) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def configure_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.6)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "SimSun"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(3)

    for name, size, before, after in [
        ("Heading 1", 16, 12, 6),
        ("Heading 2", 14, 10, 5),
        ("Heading 3", 12, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "SimHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.line_spacing = 1.25
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    header = section.header.paragraphs[0]
    header.text = TITLE
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in header.runs:
        set_run_font(run, "SimSun", 10.5)
    add_page_number(section.footer.paragraphs[0])


def add_body_para(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    set_run_font(run, "SimSun", 12)


def add_center_para(doc: Document, text: str, font="SimSun", size=12, bold=False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_run_font(run, font, size, bold)


def add_docx_table(doc: Document, title: str, data: list[list[str]], widths: list[int]) -> None:
    add_center_para(doc, title, "SimSun", 10.5, True)
    table = doc.add_table(rows=len(data), cols=len(data[0]))
    table.style = "Table Grid"
    table.autofit = False
    for r, row in enumerate(data):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_width(cell, widths[c])
            if r == 0:
                set_cell_shading(cell, "F2F4F7")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c == 0 or r == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.1
            run = p.add_run(value)
            set_run_font(run, "SimSun", 10.5, r == 0)


def build_docx() -> None:
    doc = Document()
    configure_doc(doc)

    add_center_para(doc, TITLE, "SimHei", 18, True)
    add_center_para(doc, SUBTITLE, "SimSun", 14, False)
    doc.add_paragraph()
    for line in ["课程名称：计算机系统结构", "班级：________________", "姓名：________________", f"完成日期：{DATE_TEXT}"]:
        add_center_para(doc, line, "SimSun", 12, False)
    doc.add_page_break()

    add_center_para(doc, "摘  要", "SimHei", 16, True)
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(ABSTRACT)
    set_run_font(run, "KaiTi", 12)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(24)
    p = doc.add_paragraph()
    run = p.add_run("关键词：" + KEYWORDS)
    set_run_font(run, "KaiTi", 12)
    doc.add_page_break()

    add_center_para(doc, "目  录", "SimHei", 16, True)
    toc_items = ["1 引言", "2 研究背景", "3 KV Cache 的系统结构问题", "4 学习型缓存策略设计", "5 小复现实验", "6 结果分析与讨论", "7 结论", "参考文献"]
    for item in toc_items:
        add_body_para(doc, item, indent=False)
    doc.add_page_break()

    for title, paragraphs in SECTIONS:
        doc.add_heading(title, level=1)
        for para in paragraphs:
            if "（3-1）" in para or "（4-1）" in para or "（4-2）" in para:
                add_center_para(doc, para, "SimSun", 12, False)
            else:
                add_body_para(doc, para)
        if title.startswith("5 "):
            add_docx_table(doc, "表 5-1 KV Cache 小复现实验结果", metric_table(), [1900, 1800, 2800, 2500])
            doc.add_paragraph()
            doc.add_picture(str(CHART_PATH), width=Inches(5.8))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_center_para(doc, "图 5-1 不同缓存策略的片外读取开销比较", "SimSun", 10.5, False)
            add_body_para(doc, "图 5-1 的纵轴从 0 开始，避免通过截断坐标轴夸大策略差异。图中 Learned 的柱形最低，说明它在该追踪上能够减少慢速访问。")

    doc.add_heading("参考文献", level=1)
    for i, ref in enumerate(REFERENCES, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(-18)
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(f"[{i}]{ref}")
        set_run_font(run, "SimSun", 10.5)

    doc.save(DOCX_PATH)


def register_pdf_fonts() -> tuple[str, str, str]:
    simsun = r"C:\Windows\Fonts\simsun.ttc"
    simhei = r"C:\Windows\Fonts\simhei.ttf"
    simkai = r"C:\Windows\Fonts\simkai.ttf"
    pdfmetrics.registerFont(TTFont("SimSun", simsun))
    pdfmetrics.registerFont(TTFont("SimHei", simhei))
    pdfmetrics.registerFont(TTFont("KaiTi", simkai))
    return "SimSun", "SimHei", "KaiTi"


def draw_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("SimSun", 9)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))
    canvas.setFont("SimSun", 9)
    canvas.drawCentredString(A4[0] / 2, A4[1] - 1.2 * cm, TITLE)
    canvas.restoreState()


def build_pdf() -> None:
    register_pdf_fonts()
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "BodyCN",
        parent=styles["Normal"],
        fontName="SimSun",
        fontSize=11.5,
        leading=17,
        firstLineIndent=24,
        alignment=TA_LEFT,
        spaceAfter=4,
    )
    body_no_indent = ParagraphStyle("BodyNoIndent", parent=body, firstLineIndent=0)
    h1 = ParagraphStyle("H1CN", parent=body, fontName="SimHei", fontSize=15.5, leading=22, firstLineIndent=0, spaceBefore=12, spaceAfter=6)
    center = ParagraphStyle("CenterCN", parent=body, alignment=TA_CENTER, firstLineIndent=0)
    caption = ParagraphStyle("CaptionCN", parent=center, fontSize=10.5, leading=14)
    abstract_style = ParagraphStyle("AbstractCN", parent=body, fontName="KaiTi", fontSize=11.5, leading=17)
    ref_style = ParagraphStyle("RefCN", parent=body_no_indent, fontSize=9.5, leading=13, leftIndent=18, firstLineIndent=-18)

    story: list = []
    story.append(Spacer(1, 4.2 * cm))
    story.append(Paragraph(TITLE, ParagraphStyle("TitleCN", parent=center, fontName="SimHei", fontSize=19, leading=26)))
    story.append(Paragraph(SUBTITLE, ParagraphStyle("SubTitleCN", parent=center, fontName="SimSun", fontSize=13, leading=20)))
    story.append(Spacer(1, 2.2 * cm))
    for line in ["课程名称：计算机系统结构", "班级：________________", "姓名：________________", f"完成日期：{DATE_TEXT}"]:
        story.append(Paragraph(line, center))
        story.append(Spacer(1, 0.25 * cm))
    story.append(PageBreak())

    story.append(Paragraph("摘  要", h1))
    story.append(Paragraph(ABSTRACT, abstract_style))
    story.append(Paragraph("关键词：" + KEYWORDS, abstract_style))
    story.append(PageBreak())
    story.append(Paragraph("目  录", h1))
    for item in ["1 引言", "2 研究背景", "3 KV Cache 的系统结构问题", "4 学习型缓存策略设计", "5 小复现实验", "6 结果分析与讨论", "7 结论", "参考文献"]:
        story.append(Paragraph(item, body_no_indent))
    story.append(PageBreak())

    for title, paragraphs in SECTIONS:
        story.append(Paragraph(title, h1))
        for para in paragraphs:
            if "（3-1）" in para or "（4-1）" in para or "（4-2）" in para:
                story.append(Paragraph(para, center))
            else:
                story.append(Paragraph(para, body))
        if title.startswith("5 "):
            story.append(Paragraph("表 5-1 KV Cache 小复现实验结果", caption))
            table = Table(metric_table(), colWidths=[3.2 * cm, 3.0 * cm, 4.8 * cm, 4.3 * cm], repeatRows=1)
            table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "SimSun"), ("FONTSIZE", (0, 0), (-1, -1), 9.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#666666")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
            story.append(table)
            story.append(Spacer(1, 0.25 * cm))
            story.append(Image(str(CHART_PATH), width=15.0 * cm, height=9.0 * cm))
            story.append(Paragraph("图 5-1 不同缓存策略的片外读取开销比较", caption))
            story.append(Paragraph("图 5-1 的纵轴从 0 开始，避免通过截断坐标轴夸大策略差异。图中 Learned 的柱形最低，说明它在该追踪上能够减少慢速访问。", body))

    story.append(Paragraph("参考文献", h1))
    for i, ref in enumerate(REFERENCES, start=1):
        story.append(Paragraph(f"[{i}]{ref}", ref_style))

    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, rightMargin=2.6 * cm, leftMargin=2.8 * cm, topMargin=2.5 * cm, bottomMargin=2.5 * cm)
    doc.build(story, onFirstPage=draw_page_number, onLaterPages=draw_page_number)


def build_markdown() -> None:
    lines = [f"# {TITLE}", "", f"**副标题：**{SUBTITLE}", "", f"**摘要：**{ABSTRACT}", "", f"**关键词：**{KEYWORDS}", ""]
    for title, paragraphs in SECTIONS:
        lines.append(f"## {title}")
        lines.extend(paragraphs)
        lines.append("")
    lines.append("## 参考文献")
    for i, ref in enumerate(REFERENCES, start=1):
        lines.append(f"[{i}]{ref}")
    MARKDOWN_PATH.write_text("\n\n".join(lines), encoding="utf-8")


def main() -> None:
    if not RESULTS_PATH.exists() or not CHART_PATH.exists() or not SUMMARY_PATH.exists():
        raise FileNotFoundError("请先运行 work/kv_cache_reproduction.py 生成实验结果。")
    build_docx()
    build_pdf()
    build_markdown()
    print(json.dumps({"docx": str(DOCX_PATH), "pdf": str(PDF_PATH), "markdown": str(MARKDOWN_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
