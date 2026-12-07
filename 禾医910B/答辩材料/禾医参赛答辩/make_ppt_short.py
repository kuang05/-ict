# 生成「禾医」简短版答辩 PPT（10 页，16:9 可编辑）
# 所有数字取自 new/results/*.json 与 new/docs/09、19；不引入无据数字。
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

DARK = RGBColor(0x0E, 0x3F, 0x8C)
MID = RGBColor(0x1E, 0x4F, 0xA8)
LIGHT = RGBColor(0xE8, 0xEF, 0xF8)
INK = RGBColor(0x1A, 0x22, 0x2E)
GREY = RGBColor(0x5A, 0x66, 0x75)
GREEN = RGBColor(0x0F, 0x7A, 0x4F)
RED = RGBColor(0xB4, 0x2B, 0x2B)
FONT = "Microsoft YaHei"

W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
blank = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(blank)


def rect(s, x, y, w, h, fill=None, line=None, lw=1.0):
    from pptx.enum.shapes import MSO_SHAPE
    sp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sp.fill.solid() if fill else sp.fill.background()
    if fill:
        sp.fill.fore_color.rgb = fill
    if line:
        sp.line.color.rgb = line
        sp.line.width = Pt(lw)
    else:
        sp.line.fill.background()
    sp.shadow.inherit = False
    return sp


def text(s, x, y, w, h, runs, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         line=1.25, anchor=MSO_ANCHOR.TOP, space_after=6):
    """runs: str 或 [(txt, {size,color,bold,italic}), ...] 列表（每项一段）"""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    items = runs if isinstance(runs, list) else [runs]
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        p.space_after = Pt(space_after)
        parts = item if isinstance(item, list) else [item]
        for part in parts:
            if isinstance(part, tuple):
                txt, st = part
            else:
                txt, st = part, {}
            r = p.add_run()
            r.text = txt
            f = r.font
            f.name = FONT
            f.size = Pt(st.get("size", size))
            f.bold = st.get("bold", bold)
            f.italic = st.get("italic", False)
            f.color.rgb = st.get("color", color)
    return tb


def header(s, kicker, title, note=None):
    rect(s, 0, 0, W, Inches(1.18), fill=DARK)
    rect(s, Inches(0.55), Inches(0.42), Inches(0.055), Inches(0.42), fill=LIGHT)
    text(s, Inches(0.75), Inches(0.28), Inches(9.6), Inches(0.3),
         kicker, size=12, color=LIGHT)
    text(s, Inches(0.75), Inches(0.55), Inches(10.2), Inches(0.5),
         title, size=25, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    if note:
        text(s, Inches(10.4), Inches(0.55), Inches(2.4), Inches(0.4),
             note, size=11, color=LIGHT, align=PP_ALIGN.RIGHT)


def footer(s, txt):
    text(s, Inches(0.55), Inches(6.98), Inches(12.2), Inches(0.3),
         txt, size=10, color=GREY)


def est_lines(txt, width_in, size):
    """按 CJK≈1em、ASCII≈0.55em 估算换行后的行数。"""
    per_line = max(1.0, (width_in * 72.0) / size)
    units = sum(1.0 if ord(ch) > 0x2E00 else 0.55 for ch in txt)
    import math
    return max(1, math.ceil(units / per_line))


def bullets(s, x, y, w, items, size=15, gap=10, tick_color=MID):
    top = y
    for head, body in items:
        rect(s, x, Emu(int(top) + Emu(Pt(6).emu)), Inches(0.09), Inches(0.09), fill=tick_color)
        text(s, x + Inches(0.26), top, w - Inches(0.26), Inches(0.5),
             [[(head + "  ", {"bold": True, "size": size, "color": INK}),
               (body, {"size": size - 1, "color": GREY})]], space_after=0)
        lines = est_lines(head + "  " + body, (w - Inches(0.26)) / 914400, size - 1)
        top = Emu(int(top) + Emu(Pt(lines * size * 1.45 + gap).emu))
    return top


def statcards(s, x, y, items, w_each=Inches(2.9), h=Inches(1.5), num_size=32, lab_size=12):
    for i, (num, lab, col) in enumerate(items):
        cx = Emu(int(x) + i * Emu(w_each + Inches(0.16)))
        rect(s, cx, y, w_each, h, fill=LIGHT)
        rect(s, cx, y, Inches(0.05), h, fill=col)
        text(s, cx + Inches(0.2), y + Inches(0.16), w_each - Inches(0.35), Inches(0.6),
             num, size=num_size, bold=True, color=col)
        text(s, cx + Inches(0.2), y + Inches(0.86), w_each - Inches(0.35), Inches(0.55),
             lab, size=lab_size, color=GREY, line=1.2, space_after=0)


# ---------------------------------------------------------------- 1 封面
s = slide()
rect(s, 0, 0, W, H, fill=DARK)
rect(s, 0, 0, W, Inches(0.12), fill=MID)
rect(s, Inches(0.85), Inches(2.1), Inches(0.7), Inches(0.05), fill=LIGHT)
text(s, Inches(0.85), Inches(2.35), Inches(9.2), Inches(0.35),
     "华为 ICT 大赛 2026-2027 创新赛 · 赛题二（AgentArts 智能体）", size=15, color=LIGHT)
text(s, Inches(0.85), Inches(2.85), Inches(10.5), Inches(1.1),
     "禾医 HeYi", size=64, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
text(s, Inches(0.85), Inches(4.05), Inches(11.4), Inches(0.6),
     "拍照即诊断，开方可溯源 —— 会守门、能溯源的农事决策智能体",
     size=23, color=LIGHT)
text(s, Inches(0.85), Inches(4.72), Inches(11.4), Inches(0.5),
     [[("HeYi: a traceable agri-decision agent — photo in, prescription out, "
        "uncertainty escalated.", {"italic": True, "size": 14, "color": LIGHT})]])
rect(s, Inches(0.85), Inches(5.42), Inches(6.0), Inches(0.04), fill=MID)
text(s, Inches(0.85), Inches(5.66), Inches(11.6), Inches(1.0),
     [[("识别只是感官，决策才是价值：", {"bold": True, "size": 15, "color": RGBColor(0xFF, 0xFF, 0xFF)}),
       ("田间识别 28.32% → 73.01%（三路异质融合），高危漏诊 6.14% → 3.51%（人工复核仅 2.65%），"
        "处方 100% 来自 51 条结构化知识库。", {"size": 15, "color": LIGHT})]])

# ---------------------------------------------------------------- 2 背景与问题
s = slide()
header(s, "01 背景与问题", "农户面对病害的三重困境：缺的不是识别，是能负责的决策")
bullets(s, Inches(0.7), Inches(1.5), Inches(6.5), [
    ("看不懂", "早疫/晚疫在同作物上高度相似，高危病害 top1 召回仅 59.65%（田间实测）"),
    ("不会治", "知道药名不等于会用：剂量、安全间隔期、防治窗口期错了就是真实损失"),
    ("怕用错", "短视频与流动推销的“特效药”泛滥，AI 若照单推荐等于为假药背书"),
], size=16, gap=12)
text(s, Inches(0.7), Inches(4.25), Inches(6.4), Inches(1.2),
     [[("我们的判断：", {"bold": True, "size": 16, "color": DARK}),
       ("农业植保的错误信息有真实代价。系统必须同时做到三件事——"
        "说得出依据、承认没把握、拒绝为未核实信息背书。", {"size": 15, "color": INK})]])
rect(s, Inches(7.5), Inches(1.5), Inches(5.25), Inches(5.0), fill=LIGHT)
text(s, Inches(7.8), Inches(1.7), Inches(4.7), Inches(0.4),
     "官方口径的问题量级（2025）", size=15, bold=True, color=DARK)
statcards(s, Inches(7.8), Inches(2.2),
          [("45.0%", "三大粮食作物农药利用率\n《中国农业绿色发展报告2025》", MID),
           ("47.3%", "统防统治覆盖率\n2030 目标 ≥50%", MID)],
          w_each=Inches(2.25), h=Inches(1.55), num_size=26)
statcards(s, Inches(7.8), Inches(3.95),
          [("1亿吨", "植保措施每年减少的粮食损失\n（占产量 15% 以上）", GREEN),
           ("≈4成", "仍凭经验判断病虫害的农户\n（地方调研口径）", RED)],
          w_each=Inches(2.25), h=Inches(1.55), num_size=26)
footer(s, "数据来源：《中国农业绿色发展报告2025》、全国农技推广中心公开数据；完整测算见 docs/09-社会效益量化测算.md")

# ---------------------------------------------------------------- 3 做什么
s = slide()
header(s, "02 我们做了什么", "从一张照片到一次可复核的处置：四步闭环")
steps = [
    ("拍照", "手机上传 / 端侧推理\nCPU 中位 259 ms（balanced）；best 三路 ~5.5 s", MID),
    ("诊断", "27 类田间识别底座\n三档置信 + GradCAM 热力图", MID),
    ("开方", "51 条 × 6 字段知识库\n药名/剂量/间隔期 + 来源标注", DARK),
    ("留痕", "区域-作物-病害-时间落库\n可导出，反哺测报与知识库", GREEN),
]
for i, (t, d, c) in enumerate(steps):
    x = Emu(int(Inches(0.7)) + i * Emu(Inches(3.16)))
    rect(s, x, Inches(1.6), Inches(2.9), Inches(2.1), fill=LIGHT)
    rect(s, x, Inches(1.6), Inches(2.9), Inches(0.55), fill=c)
    text(s, x + Inches(0.2), Inches(1.72), Inches(2.5), Inches(0.4),
         f"{i+1}  {t}", size=19, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
    text(s, x + Inches(0.2), Inches(2.35), Inches(2.5), Inches(1.2),
         d, size=13, color=INK, line=1.35)
    if i < 3:
        text(s, Emu(int(x) + Emu(Inches(2.9))), Inches(2.4), Inches(0.3), Inches(0.4),
             "→", size=22, bold=True, color=GREY)
bullets(s, Inches(0.7), Inches(4.05), Inches(11.9), [
    ("高危不走开方流程", "晚疫病、黄龙病、病毒病等暴发性/无特效药病害 → 强制出升级卡（隔离病株 + 植保站指引），不做无效承诺"),
    ("没把握就转人工", "低置信或健康门判疑 → 标注“建议人工复核”，而不是硬猜一个药方"),
    ("假药直接拒答", "问题里出现知识库外的药名 → 拒绝给用法配比，提示核实登记信息"),
], size=16, gap=12)
footer(s, "闭环让误诊可回流：留痕数据既复诊对比疗效，也作为知识库补充候选的输入（docs/19 §2）")

# ---------------------------------------------------------------- 4 技术架构
s = slide()
header(s, "03 技术构成", "四层架构：四层里三层不是模型")
layers = [
    ("识别层", "ResNet50 跨域底座 + DINOv2/PlantNet 异质融合（27 类）· 端侧 ONNX→Ascend310B4 OM 已编译", "73.01% / 99.31%", MID),
    ("决策层", "知识库唯一事实源 + 确定性剂量计算 + 高危代价敏感升级卡", "8 个 MCP 工具", DARK),
    ("守门层", "三档置信（0.78/0.15）+ 2048 维健康门 + VLM 第二意见仲裁（只复核不决策）", "复核 2.65%", GREEN),
    ("进化层", "幻觉信号→知识库体检：59 候选经护栏收敛为 2 项真缺口（未验证不入库）+ 复诊时序疗效判定", "152 项测试守护", GREEN),
]
y = Inches(1.55)
for name, desc, badge, c in layers:
    rect(s, Inches(0.7), y, Inches(8.6), Inches(1.12), fill=LIGHT)
    rect(s, Inches(0.7), y, Inches(0.07), Inches(1.12), fill=c)
    text(s, Inches(0.95), y + Inches(0.14), Inches(1.5), Inches(0.4),
         name, size=17, bold=True, color=c)
    text(s, Inches(2.5), y + Inches(0.16), Inches(6.6), Inches(0.9),
         desc, size=13, color=INK, line=1.3)
    rect(s, Inches(9.5), y, Inches(3.15), Inches(1.12), fill=RGBColor(0xFF, 0xFF, 0xFF), line=c)
    text(s, Inches(9.6), y + Inches(0.3), Inches(2.95), Inches(0.5),
         badge, size=20, bold=True, color=c, align=PP_ALIGN.CENTER)
    y = Emu(int(y) + Emu(Inches(1.28)))
footer(s, "设计原则：事实与语言分离——大模型只做通俗化改写，任何药名/剂量必须落地于知识库给定事实")

# ---------------------------------------------------------------- 5 平台落地
s = slide()
header(s, "04 平台落地 · 赛题二硬性要求", "平台侧四类资产已就绪；实跑留证只差一个公测资格")
statcards(s, Inches(0.7), Inches(1.55),
          [("5", "Agent 编排\n分诊/识别/处方/审计/升级", DARK),
           ("2", "业务工作流\n文字问诊 / 图像诊断", MID),
           ("8", "MCP 工具\nstdio / SSE / REST", MID),
           ("51", "知识库条目 ×6 字段\n平台 RAG 唯一事实源", GREEN)],
          w_each=Inches(2.9), h=Inches(1.5), num_size=38)
bullets(s, Inches(0.7), Inches(3.4), Inches(6.6), [
    ("运行时", "AgentArtsRuntimeApp 模式（/invocations）+ 本地对照实现，无平台账号也能复现"),
    ("MaaS", "OpenAI 兼容接口接入，语言组织与 VLM 复核；环境变量即接，不锁定供应商"),
    ("昇腾全链", "ModelArts 910B 真训（v3 65.93% 可复现）→ ONNX → ATC → Ascend310B4 OM 47.7MB"),
], size=16, gap=12)
rect(s, Inches(7.6), Inches(3.4), Inches(5.1), Inches(3.1), fill=LIGHT)
text(s, Inches(7.85), Inches(3.6), Inches(4.6), Inches(0.4),
     "交付形态", size=15, bold=True, color=DARK)
text(s, Inches(7.85), Inches(4.0), Inches(4.6), Inches(2.4),
     [[("✓ ", {"color": GREEN, "bold": True}), ("平台侧：Agent/工作流/知识库/工具配置 + 构建部署手册（docs/03）\n", {"size": 13}),
       ("✓ ", {"color": GREEN, "bold": True}), ("本地侧：FastAPI + Web UI + MCP Server，一条命令起服务\n", {"size": 13}),
       ("✓ ", {"color": GREEN, "bold": True}), ("证据侧：每个数字对应 results/*.json，测试与评测可复跑\n", {"size": 13}),
       ("⚠ ", {"color": RED, "bold": True}), ("平台实跑截图待公测资格（docs/13 §A，进行中）", {"size": 13})]],
     size=13, color=INK, line=1.4)
footer(s, "本地对照实现的意义：评委不申请华为云账号，也能在本地把全链路跑通")

# ---------------------------------------------------------------- 6 防幻觉
s = slide()
header(s, "05 创新一 · 可信", "四道防幻觉护栏：LLM 只做语言组织，事实不出库")
guards = [
    ("事实层", "知识库唯一事实源，输出强制携带「来源: KB:类ID」"),
    ("输入层", "假药名识别：不在药名词表 → 拒绝给用法与配比（不回显药名）"),
    ("编排层", "Prompt 铁律 + 工具调用约束，禁止模型自行补充剂量"),
    ("输出层", "确定性事实过滤器：数字+药名必须落地于给定事实，违规整段回退模板"),
]
y = Inches(1.55)
for i, (n, d) in enumerate(guards):
    rect(s, Inches(0.7), y, Inches(7.4), Inches(0.92), fill=LIGHT)
    rect(s, Inches(0.7), y, Inches(1.35), Inches(0.92), fill=MID if i % 2 == 0 else DARK)
    text(s, Inches(0.78), y + Inches(0.28), Inches(1.2), Inches(0.4),
         n, size=14, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.CENTER)
    text(s, Inches(2.2), y + Inches(0.18), Inches(5.8), Inches(0.7),
         d, size=13, color=INK, line=1.3)
    y = Emu(int(y) + Emu(Inches(1.06)))
statcards(s, Inches(8.4), Inches(1.55),
          [("44/44", "功能回归全绿\n含 10 条虚构农药诱导负例，零外溢", GREEN),
           ("152", "项 pytest 用例\n148 通过 · 4 跳过", GREEN)],
          w_each=Inches(2.15), h=Inches(1.6), num_size=30)
rect(s, Inches(8.4), Inches(3.4), Inches(4.25), Inches(2.6), fill=RGBColor(0xFF, 0xFF, 0xFF), line=RED)
text(s, Inches(8.6), Inches(3.55), Inches(3.9), Inches(0.4),
     "我们连 LLM 裁判都不信", size=15, bold=True, color=RED)
text(s, Inches(8.6), Inches(4.0), Inches(3.9), Inches(1.9),
     "实测同一份代码连续两次 LLM-Judge 评审，WRONG 数 3→10（7 个用例翻转）——"
     "裁判本身不可复现。因此把主指标改为确定性校验通过率，LLM-Judge 降为辅助信号。",
     size=12.5, color=INK, line=1.35)
footer(s, "证据：tests/test_agent.py::test_anti_hallucination、results/EVIDENCE.md；方法论说明 docs/19 §3")

# ---------------------------------------------------------------- 7 守门
s = slide()
header(s, "06 创新二 · 守门", "把「没把握」变成可量化的安全，也把代价一起交出来")
text(s, Inches(0.7), Inches(1.5), Inches(6.4), Inches(0.6),
     [[("6.14%", {"size": 54, "bold": True, "color": RED}),
       ("  →  ", {"size": 30, "color": GREY}),
       ("3.51%", {"size": 54, "bold": True, "color": GREEN})]])
text(s, Inches(0.7), Inches(2.75), Inches(6.4), Inches(0.4),
     "高危病害「判成健康」的漏诊率（test 452，114 个高危样本）", size=15, color=INK)
bullets(s, Inches(0.7), Inches(3.35), Inches(6.4), [
    ("三档置信", "τ_high=0.78 / τ_review=0.15，只在中间档自动开方"),
    ("健康门", "冻结 ResNet50 的 2048 维特征 + 线性探针，专查「病叶判成健康」"),
    ("协议纪律", "阈值在 val(1714) 上选点，test(452) 只评一次——不留挑数的空间"),
], size=15, gap=11)
rect(s, Inches(7.5), Inches(1.5), Inches(5.25), Inches(5.0), fill=LIGHT)
text(s, Inches(7.75), Inches(1.68), Inches(4.8), Inches(0.4),
     "代价前沿（我们两个数一起给）", size=15, bold=True, color=DARK)
rows = [
    ("策略", "复核率", "高危漏诊", True),
    ("τ=0.78 一刀切", "60.18%", "0.00%", False),
    ("τ=0.15 + 健康门（线上）", "2.65%", "3.51%", False),
    ("零漏诊最省点", "47.12%", "0.00%", False),
    ("App 发版链路（无 TTA）", "2.43%", "7.02%→3.51%", False),
]
yy = Inches(2.2)
for name, a, b, is_head in rows:
    size = 12.5
    color = DARK if is_head else INK
    text(s, Inches(7.72), yy, Inches(2.62), Inches(0.32), name, size=size, bold=is_head, color=color)
    text(s, Inches(10.34), yy, Inches(0.95), Inches(0.32), a, size=size, bold=is_head, color=color)
    text(s, Inches(11.32), yy, Inches(1.35), Inches(0.32), b, size=size, bold=is_head, color=color)
    if not is_head:
        rect(s, Inches(7.75), Emu(int(yy) + Emu(Inches(0.34))), Inches(4.85), Inches(0.012), fill=RGBColor(0xC5, 0xD2, 0xE6))
    yy = Emu(int(yy) + Emu(Inches(0.5)))
text(s, Inches(7.75), Inches(4.9), Inches(4.8), Inches(1.5),
     [[("读法：", {"bold": True, "size": 13, "color": INK}),
       ("零漏诊不是做不到，真实代价是 47.12% 的人工复核——农户端不可接受。"
        "我们选择把整条前沿摊开，而不是只报一个漂亮数字。", {"size": 13, "color": GREY})]])
footer(s, "证据：results/policy_v7_online.json、app_pipeline_452.json；完整论证 docs/20-安全策略与代价前沿.md")

# ---------------------------------------------------------------- 8 识别底座诚实评测
s = slide()
header(s, "07 技术底座 · 诚实评测", "跨域 +44.0pp：口径、泄漏与协议差异一起交出来")
head = ["口径", "top1", "top3", "说明"]
rows = [
    ("PlantDoc 零样本基线", "28.32%", "—", "实验室→田间跨域起点"),
    ("强增强域泛化（MixStyle）", "32.52%", "—", "域泛化路线，非最终口径"),
    ("三路异质融合（对外主口径）", "73.01%", "—", "v7+DINOv2+PlantNet（0.3/0.4/0.3）；5 种子稳健，交付路径实测"),
    ("自建同协议基线·ResNet50", "63.94%", "—", "仅 PlantDoc train 6,720 张、同划分同脚本同 TTA → 我方 +9.07pp"),
    ("自建同协议最强基线·MobileNetV2", "67.48%", "—",
     "配对 McNemar b54/c29、p=0.008、CI[+1.55,+9.51] → 融合 +5.53pp 是显著的，不只是点差"),
    ("公开纯跨域 SOTA（ViT+MoE）", "68.00%", "—", "Frontiers 2025 PV→PlantDoc 跨域；我方 +5.01pp（我方有目标域标签）"),
    ("随仓 v7 单模型（TTA）", "69.03%", "85.40%", "融合成员之一；含目标域数据规模化 +3.10pp"),
    ("v7 权重 · 无泄漏 444 子集", "68.69%", "85.14%", "自查剔除 8 张与 test 重复图后复核"),
    ("v7c 无泄漏重训（pd_v3）", "66.37%", "86.50%", "干净数据重训，未挑 seed，作参照"),
    ("App 发版链路（单视图无 TTA）", "66.81%", "83.41%", "线上真实前处理，复核 2.43%"),
    ("PlantVillage 同分布（39 类）", "99.31%", "—", "受控实验室分布，不代表田间"),
]
y = Inches(1.5)
widths = [Inches(4.1), Inches(1.35), Inches(1.35), Inches(4.9)]
xs = [Inches(0.7)]
for wv in widths[:-1]:
    xs.append(Emu(int(xs[-1]) + Emu(wv)))
for j, cell in enumerate(head):
    rect(s, xs[j], y, widths[j], Inches(0.34), fill=DARK)
    text(s, Emu(int(xs[j]) + Emu(Inches(0.12))), y + Inches(0.05), Emu(int(widths[j]) - Emu(Inches(0.2))),
         Inches(0.26), cell, size=12, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
y = Emu(int(y) + Emu(Inches(0.34)))
for name, a, b, note in rows:
    hl = name.startswith("随仓 v7")
    rect(s, xs[0], y, Inches(11.7), Inches(0.31),
         fill=LIGHT if hl else RGBColor(0xF6, 0xF8, 0xFC))
    for j, cell in enumerate([name, a, b, note]):
        text(s, Emu(int(xs[j]) + Emu(Inches(0.12))), y + Inches(0.045),
             Emu(int(widths[j]) - Emu(Inches(0.2))), Inches(0.24), cell,
             size=10.5, bold=hl and j in (0, 1), color=DARK if hl else INK)
    y = Emu(int(y) + Emu(Inches(0.31)))
rect(s, Inches(0.7), Inches(5.45), Inches(5.7), Inches(1.42), fill=RGBColor(0xFF, 0xFF, 0xFF), line=RED)
text(s, Inches(0.9), Inches(5.56), Inches(5.3), Inches(0.4),
     "数据泄漏自查与更正", size=14, bold=True, color=RED)
text(s, Inches(0.9), Inches(5.92), Inches(5.3), Inches(0.95),
     "发现 pd_v2 的 train/val 有 8 张与 test 逐字节相同（其中 5 张属高危 TYLCV）→ 重建 pd_v3 "
     "并复验交集为 0 + 无泄漏重训。三口径同时披露，不把 69.03% 说成无泄漏结论。",
     size=11.5, color=INK, line=1.25)
rect(s, Inches(6.7), Inches(5.45), Inches(5.9), Inches(1.45),
     fill=RGBColor(0xFF, 0xFF, 0xFF), line=MID)
text(s, Inches(6.9), Inches(5.52), Inches(5.5), Inches(0.34),
     "协议边界：已核实 794 篇被引文献，不作「世界顶级」宣称", size=12, bold=True, color=MID)
text(s, Inches(6.9), Inches(5.80), Inches(5.5), Inches(1.12),
     "· 第三方去重审计 PlantDoc 仅 30.34%（Agriculture 2026, 10.3390/agriculture16161790）\n"
     "· 公开纯跨域 SOTA：ViT+MoE 68%（Frontiers 2025, 10.3389/fpls.2025.1522985）\n"
     "· 文献中 84~93%/96% 高分出自同域训练或「种+病」层次任务，不可比\n"
     "· 我方 supervised DA 用 PlantDoc train 6,720 标签 → 高于上述，但非严格同协议",
     size=8.2, color=INK, line=1.14)
footer(s, "检索层另计：Recall@3=1.0 / MRR=0.9833（四通道 RRF，51 条知识库，evaluation/retrieval_eval_result.json）")

# ---------------------------------------------------------------- 8 方法与边界
s = slide()
header(s, "08 方法与边界", "先写判据、再看数字：41 条候选全部证伪，交付口径一次没改")
bullets(s, Inches(0.7), Inches(1.5), Inches(6.2), [
    ("判据在看到结果之前就登记", "A 官方跨域 Δtest≥1.5pp 且配对 CI 下界>0；B 8,886 张 5 折 OOF 同判据、"
     "且权重也必须 out-of-fold 拟合；C 两者必须同向。门槛不许被数字挪动。"),
    ("比两个模型用不一致对，不用准确率差", "同协议最强基线上我们 +5.53pp（b54/c29，p=0.008）；"
     "而候选「加两路 MLP 头」只有 b11/c5、p=0.21——先报 b/c 与 p，再报 Δ 与 CI。"),
    ("「选组合」这一层被随机对照判死", "16 成员 val 贪心：val +1.70pp → test +0.00pp（CI[−1.99,+1.99]），"
     "而随机抽 3~6 成员的 p95 是 73.90%，比贪心更高。"),
    ("域内有功效 ≠ 交付能改", "8,886 张 CV 上把探针头换成 MLP 是 +2.63pp（b406/c172，p<1e-6），"
     "搬回官方 452 张只剩 +0.00~+0.44pp；均匀权重与交付权重同为 330/452 → 权重层零增益。"),
], size=13.5, gap=8)
rect(s, Inches(7.15), Inches(1.5), Inches(5.45), Inches(2.28),
     fill=RGBColor(0xFF, 0xFF, 0xFF), line=RED)
text(s, Inches(7.4), Inches(1.62), Inches(5.0), Inches(0.36),
     "为什么我们不夸「还有空间」", size=13.5, bold=True, color=RED)
text(s, Inches(7.4), Inches(2.0), Inches(5.0), Inches(1.7),
     "· 官方 452 张确认 1.5pp 的功效只有 0.307（McNemar 配对 + 蒙特卡洛，解析式互验）\n"
     "· CV 的 8,886 张里 95% 是 train+val：同协议下比 test 段高 4.81pp，折内还多训 1,371 张 val（+5.53pp）\n"
     "· 四成员全部 15 个子集无一过判据，≥2 成员 test 全距只有 1.99pp < 自身噪声",
     size=10.5, color=INK, line=1.2)
rect(s, Inches(7.15), Inches(3.95), Inches(5.45), Inches(1.6),
     fill=RGBColor(0xFF, 0xFF, 0xFF), line=GREEN)
text(s, Inches(7.4), Inches(4.06), Inches(5.0), Inches(0.36),
     "所以下一步在相机里，不在训练脚本里", size=13.5, bold=True, color=GREEN)
text(s, Inches(7.4), Inches(4.44), Inches(5.0), Inches(1.05),
     "把 1.5pp 变成「可确认」需要约 1,233 张确证标签的田间难人群照片（高危 5 类各 ≥60 张）；"
     "采集口径、去重与评测命令已写成 docs/21，接入管线已自测通过。",
     size=11, color=INK, line=1.25)
footer(s, "证据：STATS_APPENDIX.md（证伪台账 41 行）· population_gap / power_required / "
           "ablate_members / baseline_significance · docs/21")

# ---------------------------------------------------------------- 9 社会效益
s = slide()
header(s, "09 社会效益", "四个可说清链条的效益，加一条诚实边界")
items = [
    ("对症处方 → 减药", "处方与剂量来自 51 条×6 字段权威方案，把「凭经验打药」变为「对症开方」，"
      "指向农药利用率 45.0% 的无效投放压缩", GREEN),
    ("高危升级 → 减损窗口", "晚疫病类从显症到毁产 3~7 天；秒级诊断 + 当日处置指引，"
      "压缩「发现→确诊→处置」窗口（植保每年减损约 1 亿吨）", GREEN),
    ("假药拒绝 → 减少受骗", "10 条虚构农药负例零外溢；不为未核实农药背书——在农药这类"
      "错误信息有真实代价的领域，「敢说不知道」本身就是社会价值", MID),
    ("留痕数据 → 测报资产", "每次诊断沉淀区域-作物-病害-时间四元组，可对接县级植保测报，"
      "用众包数据降低统防统治（47.3%）的组织成本", MID),
]
y = Inches(1.5)
for i, (n, d, c) in enumerate(items):
    xx = Inches(0.7) if i % 2 == 0 else Inches(6.75)
    rect(s, xx, y, Inches(5.85), Inches(1.85), fill=LIGHT)
    rect(s, xx, y, Inches(0.07), Inches(1.85), fill=c)
    text(s, xx + Inches(0.25), y + Inches(0.15), Inches(5.4), Inches(0.4),
         n, size=16, bold=True, color=c)
    text(s, xx + Inches(0.25), y + Inches(0.6), Inches(5.4), Inches(1.1),
         d, size=12.5, color=INK, line=1.3)
    if i % 2 == 1:
        y = Emu(int(y) + Emu(Inches(2.0)))
rect(s, Inches(0.7), Inches(5.55), Inches(11.9), Inches(1.05), fill=RGBColor(0xFF, 0xFF, 0xFF), line=RED)
text(s, Inches(0.9), Inches(5.68), Inches(11.5), Inches(0.9),
     [[("边界声明（评委可直接追问）：", {"bold": True, "size": 13, "color": RED}),
       ("以上为机制性测算框架，不是已完成的田间 A/B 结果；品种与区域差异未标定；"
        "自采田间验证集与合作社试点在执行路线上（工具链 ingest_field_data.py 已就绪）。", {"size": 13, "color": INK})]])
footer(s, "数据来源见 docs/09-社会效益量化测算.md；成本侧：CPU 可推理、MaaS 免费额度覆盖，边际成本趋近于零，适合对小农户免费")

# ---------------------------------------------------------------- 10 结尾
s = slide()
rect(s, 0, 0, W, H, fill=DARK)
rect(s, 0, 0, W, Inches(0.12), fill=MID)
text(s, Inches(0.85), Inches(1.35), Inches(11.6), Inches(0.4),
     "一句话定位", size=14, color=LIGHT)
text(s, Inches(0.85), Inches(1.85), Inches(11.6), Inches(1.6),
     "禾医不是一个识病工具，\n而是一套可验证、可复核、可进化的农事决策系统。",
     size=30, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), line=1.25)
words = [("可追溯", "每个药名与剂量都有 KB 来源标注"),
         ("可复核", "152 项测试 + 每个数字一条 JSON 证据"),
         ("可进化", "幻觉信号反哺 KB：59 候选收敛为 2 项真缺口，验证前不入库"),
         ("可负责", "没把握转人工：漏诊 3.51% @复核 2.65%")]
for i, (w1, d1) in enumerate(words):
    x = Emu(int(Inches(0.85)) + i * Emu(Inches(3.0)))
    rect(s, x, Inches(3.85), Inches(2.8), Inches(1.5), fill=RGBColor(0xFF, 0xFF, 0xFF))
    text(s, x + Inches(0.2), Inches(4.0), Inches(2.4), Inches(0.5),
         w1, size=22, bold=True, color=DARK)
    text(s, x + Inches(0.2), Inches(4.55), Inches(2.4), Inches(0.7),
         d1, size=12, color=GREY, line=1.3)
text(s, Inches(0.85), Inches(5.75), Inches(11.6), Inches(0.6),
     "识别决定下限 · 决策决定价值 · 守门决定安全 · 进化决定壁垒",
     size=20, bold=True, color=LIGHT)
text(s, Inches(0.85), Inches(6.4), Inches(11.6), Inches(0.5),
     "谢谢观看 · 欢迎评委从 MODEL_CARD.md 与 results/EVIDENCE.md 任一条数字开始复核",
     size=14, color=LIGHT)

out = "禾医-简短版.pptx"
prs.save(out)
print("saved", out, "slides=", len(prs.slides.__iter__.__self__._sldIdLst))
