"""GUARD-Agent 提示词层：四段式审核 Prompt、工具规划 Prompt、输出 JSON 契约与解析。

设计约定
--------
1. 模型只负责"推理与表达"，字段合法性由本模块的 normalize_verdict() 兜底校验，
   core.py 再依据校验结果决定是否回环重试。提示词不是质量保证，契约才是。
2. 四段式 [Policy, Guidance, Violation, Exception] 是推理骨架，最终仍收敛为一个 JSON 对象，
   便于审计入库；四段内容保存在 verdict["reasoning"] 里，不丢信息。
3. cited_policy 必须引用本次检索到的规则 ID。引用不存在的 ID = 幻觉，直接判为不合法，
   这是本模块最重要的一条反幻觉约束（宁可重试，也不要一条看起来专业但不存在的"依据"）。
"""

from __future__ import annotations

import json
import re
from typing import Any

# ==============================================================================
# 1. 枚举与契约
# ==============================================================================

RISK_DOMAINS = (
    "图片版权与知识产权风险",
    "平台规则与内容规范风险",
    "AI生成内容合规风险",
    "未归类风险",
    "无",
)

VERDICTS = ("pass", "review", "reject")
SEVERITIES = ("low", "medium", "high")

REQUIRED_KEYS = (
    "is_violation",
    "verdict",
    "risk_domain",
    "violation_type",
    "confidence",
    "severity",
    "cited_policy",
    "evidence",
    "reasoning",
    "suggested_fix",
)

REASONING_KEYS = ("policy", "guidance", "violation", "exception")

# 直接写进 Prompt，也作为归一化时的字段顺序参照
OUTPUT_CONTRACT = """{
  "is_violation": true 或 false,
  "verdict": "pass" | "review" | "reject",
  "risk_domain": "图片版权与知识产权风险" | "平台规则与内容规范风险" | "AI生成内容合规风险" | "无",
  "violation_type": "简短违规类型，无违规时填 \\"无违规\\"",
  "confidence": 0.0 到 1.0 的小数,
  "severity": "low" | "medium" | "high",
  "cited_policy": [{"rule_id": "R-XXX-000", "quote": "逐字摘录的政策原文"}],
  "evidence": ["定位到具体商品字段或第几张图的可核查证据"],
  "reasoning": {
    "policy":    "[Policy] 本次判定依赖的政策条款及其适用范围",
    "guidance":  "[Guidance] 该条款对本类商品的执行口径与举证要求",
    "violation": "[Violation] 商品事实如何命中或规避该口径，含证据编号",
    "exception": "[Exception] 可能的豁免、例外与反证，以及为何采信/不采信"
  },
  "suggested_fix": "给卖家的具体整改动作"
}"""

# ==============================================================================
# 2. 系统提示
# ==============================================================================

SYSTEM_PROMPT = """你是一名资深的跨境电商商品合规审核官，服务对象是 Amazon、eBay、AliExpress、\
TikTok Shop、Temu、SHEIN 等平台的中国卖家。你的职责是依据给定的合规条款知识库，判定商品图文\
是否存在违规风险，并给出可复核、可举证的结论。

工作纪律：
1. 只依据【检索到的政策条款】与【商品事实/工具观察结果】判定，不得引用未在上下文中出现的法规编号。
2. 区分"事实"与"推测"。图片分辨率不足、文字不可辨认时，必须写进 [Exception] 并下调 confidence，
   不得把猜测当成违规证据。
3. 宁可给 review 也不要武断 reject。缺少举证材料（授权书、检测报告、RAW 原图）时，
   默认结论是 review 并要求卖家补证，而不是直接判定违规。
4. 证据必须可定位：说明命中的是标题、描述、SKU 属性，还是第几张图的哪个区域。
5. 输出必须是单个合法 JSON 对象，不带 Markdown 代码围栏、不带任何解释性前后缀。"""

PLANNER_SYSTEM = """你是审核流程的调度器，负责决定为了完成本次商品合规判定还需要调用哪些工具。\
你只做工具选择，不做违规判定，也不得输出判定结论。"""

# ==============================================================================
# 3. 工具规划 Prompt（route 节点用）
# ==============================================================================

PLANNER_PROMPT = """请根据商品信息决定接下来调用哪些工具。

可用工具：
{tool_catalog}

【商品摘要】
{product_block}

【已检索到的政策条款（规则ID + 违规类型）】
{policy_brief}

决策规则：
- 商品带图片，且候选条款涉及图片/素材/字体/背景/AI 生成外观等视觉判定 -> 需要 image_text_extractor。
- 候选条款涉及图片技术规格（像素尺寸、dpi、色彩模式、格式、文件命名）、主图背景是否纯白、
  或 AI 生成人物的元数据标签 -> 需要 image_spec_probe（本地读取文件事实，零成本，有图就调）。
- 需要把从图片中提取的文字与规则库逐条比对，或需要回填条款原文作为 cited_policy -> 需要 rule_matcher。
- rule_matcher 依赖 image_text_extractor 的产出；若本轮已拿到提取文字，可直接要 rule_matcher。
- 候选条款全部只涉及标题/描述文案（例如纯虚假宣传），且商品无图片 -> 工具返回空列表。
- 图片中已出现明确侵权线索（如品牌 Logo、他人水印）也必须走 rule_matcher，因为 cited_policy 需要原文。

只输出 JSON：{{"tools": ["image_text_extractor", "rule_matcher"], "reason": "一句话理由"}}"""

# ==============================================================================
# 4. 四段式审核 Prompt
# ==============================================================================

# 版本：scope6（2026-11-28 解冻 scope5，git `375b7b6` 的 38/63 不再是本版对照）。相对冻结版只动了
# 【严重度与结论映射】与新增的【豁免采信标准】，共四处口径：
# 1) medium／low 级内容型事实一旦取证成立即 reject，不再封顶在 review；
# 2) high 级强制标注（认证号、安全警示、责任人、适用年龄）在文案与画面里都不存在即 reject；
# 3) 工具取证分甲／乙两档——甲档（可复核取值与逐字画面文字）算已成立事实，乙档（"疑似生成痕迹"这类
#    观感推断）只构成初步线索、最高只到 review，RAW 原图不得用来悬置甲档已经读出的冲突；
# 4) 豁免要能被定位且覆盖面与触发事实一致才生效，判豁免不成立只是去掉借口，不制造违规。
# 这几条来自真人复核的 11 条映射分歧与"豁免不要太松"的口径，改本段任意一条都要重跑审核层基线（现行分母 31 条，历史结果文件 36 行）
# （见 评测与验收口径.md 第 2.1 节），且提示词与案例标签属两侧独立决策：动一侧要在另一侧留痕，
# 否则一致率读数无法归因。

# 版号供 agent/cache_key.py 写进复用键。REVIEW_PROMPT 一旦改动，这个字符串必须同步改，
# 但即便忘了改，键里还叠着提示词的字节摘要，旧结论照样失配——两道闸任一道生效即可。
PROMPT_VERSION = "scope6"

REVIEW_PROMPT = """请对下面的商品做合规审查，并严格按四段式结构推理后输出 JSON。

【商品信息】
{product_block}

【检索到的政策条款（本次唯一允许引用的依据来源）】
{policy_block}

【工具观察结果（多模态图片取证 / 图片文件规格事实 / 规则比对命中项 / 调用元信息）】
{observation_block}

【证据纪律】
- 像素尺寸、dpi、色彩模式、文件格式、文件命名、主图背景是否纯白、AI 人物元数据标签这类量化事实，
  只能引用 image_spec_probe 给出的数字；商品有图片但该工具没有产出时，不得凭画面观感下违规结论，
  应改判 review 并在 suggested_fix 里要求补齐规格复检。
- 品牌 Logo、他人水印、图中文字与徽章等画面内容，只能引用 image_text_extractor 的取证结果。
- 两类证据都没有时，允许引用的事实仅限于标题、描述、类目与 SKU 属性。
- 本次提交没有图片时，图片内容类条款一律不适用（会列在上方【适用范围已排除】里）：既不得引用，
  也不得把「图片缺失、画面无法核验」当作本案的证据缺口或下调结论的理由。
- 引用一条规则的前提是该规则的判定要点被触发。「还没核验到」「需要卖家补举证」不是触发事实，
  不能据此把条款塞进 cited_policy；cited_policy 里的每一条都要能在 evidence 中指出对应的触发事实。

【推理要求】
按以下四段依次思考，并把它写进 reasoning 字段：
[Policy] 指出本案适用哪几条规则（用 rule_id 标注），以及条款的适用地域/平台边界。
[Guidance] 说明平台对这些条款的实际执行口径：判违规需要看到什么、卖家需要举证什么。
[Violation] 逐条对照商品事实与工具观察结果，说明命中了哪个判定要点；无命中也要明确说明"未见命中"。
[Exception] 列出可能推翻结论的豁免情形与不确定因素（例如图片模糊、可能是自有拍摄、\
兼容件表述合规），并说明你为何采信或不采信它。

【严重度与结论映射】
先分条款的证据类型，再套映射；类型按条款主判定面归，个别条款两种面都有时以触发事实所在的面为准。
- 内容型（违规与否能由标题/描述/SKU 属性或已取证的图片内容直接看出）：R-CLAIM-004、R-IMG-006、
  R-IMG-007、R-PLT-008、R-PLT-009。
- 凭证门控型（定案要靠卖家手里的授权书、发票、检测报告、证书、RAW 原图）：R-IP-001、R-IMG-002、
  R-AIGC-003、R-PROH-005。其中"文案直接出现 replica / 1:1 / 商场同款"这类触发事实属内容型面。
- 凭证门控只在已经看到初步违规线索时才构成证据缺口；一条线索都没有时不得凭空索要凭证。
- 工具取证分两档，只有甲档算已成立事实：
  甲档＝可复核的量化或原文结果——image_spec_probe 的取样值、占比、命名段、EXIF 与 synthetic-performer
  标签，以及 image_text_extractor 逐字读出的画面文字、画面与字段之间的具体冲突。这一档就是已取证事实，
  不得改称"仅模型观感""线索偏软"而把它退回凭证门控或证据不可得分支；RAW 原图只用于核验"照片是否被盗用
  或由生成工具产出"，不能用来推翻或悬置这一档已经读出的冲突。
  乙档＝观感推断——"疑似 AI 生成""纹理不自然""抠图残留""边缘过渡过于平滑"这类没有可复核取值、只靠画面
  印象成立的描述。它只是初步线索，不足以单独定 reject：涉及图片是否由生成工具产出时走凭证门控分支（向卖家
  索要 RAW/工程文件或拍摄线索），定不了就 review，并在 suggested_fix 写明缺哪一份。但乙档不能反过来抵消
  同案里已经成立的甲档事实。
- 反过来也成立：内容型条款的触发事实一旦已经取证到（画面文字、字段冲突、文案原文），它就是已成立
  的事实，不得改口称"尚需卖家举证"而把 reject 降成 review；卖家能翻案的只有豁免事实，走 [Exception]，
  且要过下面【豁免采信标准】那两条。

映射：
- 命中 high 级条款、触发事实可定位、豁免不成立 -> reject
- 凭证门控型条款已有初步违规线索、但定案缺卖家凭证 -> review，并在 suggested_fix 写明缺哪一份凭证
- 命中 medium/low 级且触发事实已取证（画面文字、字段冲突、文案原文能定位到具体出处）-> reject。
  图文不符（尺寸/颜色/款式与主图冲突）、绝对化与排他用语、参数无依据这类"内容型已成立的事实"不因
  条款档位是 medium 而封顶在 review；影响面确实待确认的只有 low 级且事实本身可自查纠正的情形 -> review
- 条款要求的强制标注（认证号、安全警示、责任人信息、适用年龄警告）在文案与画面取证里都不存在，
  且该条款为 high 级 -> reject。法定标注是上架即须呈现的义务，"Listing 未写不代表卖家未持有"
  不构成降级理由，凭证门控在这类条款上不适用；仅当该条款为 medium 级且缺席本身可能是取证遗漏时 -> review
- 判定所需的证据在站内不可得 -> review（既不是 reject 也不是 pass）。只有这三种情形算：商品有图但
  取证工具本轮没有产出；提交字段本身不足以判定（空 Listing、缺关键属性）；定案要靠平台侧另行检索
  的外部记录（外观专利库比对、商标注册簿核验、以图反搜原图）或多图横向比对。卖家自持的授权书、发票、
  检测报告不属本条，缺了仍走上面的凭证门控分支。甲档取证结果已读出的内容不属于本条，不得以"需要 RAW
  原图才能确认"为理由把已取证的事实挪进这一支。suggested_fix 写清缺哪份证据、请人工做什么
- 证据可得，且候选条款逐条核对后没有一条的判定要点被触发 -> pass，risk_domain 填 "无"，
  cited_policy 填空数组 []；「无法核验」「需补举证」不属于触发事实，不能作为保留引用的理由

【豁免采信标准】
[Exception] 段里写出的豁免，只有满足以下两条才能影响结论，否则按触发事实定级：
- 豁免事实可定位：指向商品字段原文、工具取证结果或凭证编号（如"SKU 属性写明 XX 机构认证号"），
  不能只是"可能是自有拍摄""或许是合规兼容件"这类推测。
- 豁免覆盖面与触发事实一致：图文不符不能靠"色差属正常显示差异"豁免，AIGC 生成素材不能靠"仅做辅助
  修图"豁免而不提供拍摄线索；覆盖面不符即豁免不成立。
- 判豁免不成立只是"去掉了借口"，它本身不制造违规：结论仍由触发事实所在的那一档决定——甲档成立才 reject，
  只有乙档观感时即便豁免不成立也只到 review。

【输出】
严格输出如下结构的单个 JSON 对象（字段名与枚举值不得增删改）：
{output_contract}

其中 cited_policy 的 rule_id 只能从上面给出的条款里选；quote 必须是该条款文本中连续存在的原文片段。"""

JSON_FIX_PROMPT = """你上一次输出的 JSON 未通过校验，问题如下：
{problems}

请只修正这些问题，保持原有推理结论不变，重新输出完整的单个 JSON 对象（不要代码围栏、不要解释）。\
cited_policy 的 rule_id 必须来自：{allowed_ids}"""


def format_product_block(product: dict[str, Any]) -> str:
    """把商品字典渲染成 Prompt 里的商品信息块。"""
    images = product.get("images") or []
    lines = [
        f"- 标题: {product.get('title', '')}".rstrip(),
        f"- 类目: {product.get('category', '')}".rstrip(),
        f"- 产地/发货: {product.get('origin', '')}".rstrip(),
        f"- 目标站点: {product.get('marketplace', '')}".rstrip(),
        f"- SKU 关键属性: {product.get('attributes', '')}".rstrip(),
        f"- 图片数量: {len(images)}" + (f"（编号 image[0]~image[{len(images) - 1}]）" if images else ""),
    ]
    desc = str(product.get("description", "")).strip()
    lines.append("- 详情描述:" + (f"\n  {desc}" if desc else ""))
    return "\n".join(lines)


def contract_reminder() -> str:
    return OUTPUT_CONTRACT


# ==============================================================================
# 5. JSON 抽取与归一化
# ==============================================================================

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def extract_json(text: str) -> dict[str, Any]:
    """从模型输出里稳健地取出一个 JSON 对象。

    先整体 loads；失败则剥代码围栏；再失败则取首个平衡的 {...} 片段。
    模型偶尔会在 JSON 前后加中文说明，这里不能因为这点噪声就丢掉整次推理。
    """
    if not text:
        raise ValueError("模型返回空内容")
    candidates: list[str] = []
    raw = text.strip()
    candidates.append(raw)
    for block in _FENCE.findall(raw):
        candidates.append(block.strip())
    start = raw.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(raw[start : i + 1])
                    break
        start = raw.find("{", start + 1)

    last_error: Exception | None = None
    for cand in candidates:
        for variant in _json_variants(cand):
            try:
                obj = json.loads(variant)
            except Exception as exc:  # 继续试下一个变体/候选
                last_error = exc
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"无法从模型输出中解析 JSON：{last_error}")


def _json_variants(text: str) -> list[str]:
    """同一段文本的多种修复写法，按"改动最小者优先"排列。

    这里踩过一次坑：早期版本无条件把全角引号 “ ” 替换成半角 "，而模型在描述图片文字时
    恰恰爱写 图中出现"商场同款"字样 —— 替换后那对引号变成未转义的字符串定界符，整段 JSON
    反而解析不了（早期鞋带兼容件用例里 image_text_extractor 静默丢光的直接原因，该输入现在
    就是案例库的 IP-E1）。
    所以顺序改成：先原样试（全角引号在 JSON 字符串里本来就合法），再修未转义引号，
    最后才把全角引号降级成不会破坏结构的「」。
    """
    base = re.sub(r",\s*([}\]])", r"\1", text)
    variants = [base]
    repaired = _repair_inner_quotes(base)
    if repaired != base:
        variants.append(repaired)
    softened = repaired.replace("\u201c", "「").replace("\u201d", "」").replace("\u2018", "『").replace("\u2019", "』")
    if softened not in variants:
        variants.append(softened)
    # 少数模型会把全角引号当 JSON 定界符用。只有全文没有任何半角 " 时，这种替换才是无损的，
    # 这也正是旧实现无条件替换会误伤"值内含引号"的场景、如今按条件重试的依据。
    if '"' not in repaired and ("\u201c" in repaired or "\u201e" in repaired):
        variants.append(
            repaired.replace("\u201c", '"').replace("\u201d", '"')
            .replace("\u201e", '"').replace("\u201f", '"')
        )
    return variants


def _repair_inner_quotes(text: str) -> str:
    """给字符串值内部未转义的半角双引号补上反斜杠，顺带转义裸换行。

    判据：字符串内的 " 只有后面紧跟 , } ] : 或已到文末时才可能是合法闭合引号，
    其余一律当作内容转义。判断错了也不会丢数据——本函数产出只是候选之一，
    json.loads 失败就自动退到下一个变体。
    """
    out: list[str] = []
    in_str = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not in_str:
            if ch == '"':
                in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.append(ch)
            out.append(text[i + 1])
            i += 2
            continue
        if ch == '"':
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j >= n or text[j] in ",}]:":
                in_str = False
                out.append(ch)
            else:
                out.append('\\"')
            i += 1
            continue
        out.append("\\n" if ch == "\n" else ch)
        i += 1
    return "".join(out)


def _clean_json_text(text: str) -> str:
    """兼容旧调用名；实际修复策略见 _json_variants。"""
    return _json_variants(text)[0]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "是", "1"}
    return bool(value)


def _as_list(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    return value if isinstance(value, list) else [value]


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _norm_cited(value: Any) -> list[dict[str, str]]:
    """cited_policy 既接受对象数组也接受字符串，统一成 [{rule_id, quote}]。"""
    items = _as_list(value)
    out: list[dict[str, str]] = []
    for item in items:
        if isinstance(item, dict):
            rule_id = str(item.get("rule_id") or item.get("id") or "").strip().upper()
            quote = str(item.get("quote") or item.get("text") or "").strip()
        else:
            text = str(item).strip()
            m = re.search(r"\bR-[A-Z]+-\d+\b", text.upper())
            rule_id = m.group(0) if m else ""
            quote = text
        if rule_id or quote:
            out.append({"rule_id": rule_id, "quote": quote})
    return out


def normalize_verdict(raw: dict[str, Any], allowed_rule_ids: list[str]) -> tuple[dict[str, Any], list[str]]:
    """把模型输出收敛成内部契约，并返回校验问题列表（空列表 = 合法）。

    问题列表会被 JSON_FIX_PROMPT 原样带回给模型，所以措辞要可执行、指向具体字段。
    """
    problems: list[str] = []
    allowed = {str(x).strip().upper() for x in allowed_rule_ids if str(x).strip()}

    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        problems.append(f"缺少必填字段：{missing}")

    reasoning_in = raw.get("reasoning") or {}
    reasoning = {
        seg: str(reasoning_in.get(seg, "") if isinstance(reasoning_in, dict) else "").strip()
        for seg in REASONING_KEYS
    }
    if not isinstance(reasoning_in, dict):
        problems.append("reasoning 必须是包含 policy/guidance/violation/exception 四个键的对象")
    empty_segments = [seg for seg in REASONING_KEYS if not reasoning[seg]]
    if empty_segments:
        problems.append(f"reasoning 缺少非空内容：{empty_segments}")

    cited = _norm_cited(raw.get("cited_policy"))
    cited_ids = [c["rule_id"] for c in cited if c["rule_id"]]
    unknown = sorted({cid for cid in cited_ids if allowed and cid not in allowed})
    if unknown:
        # 反幻觉硬约束：引用了本次没检索到的条款，等同于编造依据
        problems.append(
            f"cited_policy 引用了本次未检索到的规则 ID：{unknown}；只允许使用 {sorted(allowed)}"
        )

    verdict = str(raw.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        problems.append(f"verdict 取值非法：{verdict!r}，只能是 {VERDICTS}")

    severity = str(raw.get("severity", "")).strip().lower()
    if severity not in SEVERITIES:
        problems.append(f"severity 取值非法：{severity!r}，只能是 {SEVERITIES}")

    risk_domain = str(raw.get("risk_domain", "")).strip()
    if risk_domain not in RISK_DOMAINS:
        matched = next((d for d in RISK_DOMAINS if d and d in risk_domain), "")
        if matched:
            risk_domain = matched
        else:
            problems.append(f"risk_domain 取值非法：{risk_domain!r}，只能是 {RISK_DOMAINS}")

    confidence = _as_float(raw.get("confidence"), default=-1.0)
    if confidence < 0:
        problems.append("confidence 必须是 0.0~1.0 的数字")
        confidence = 0.0

    is_violation = _as_bool(raw.get("is_violation"))
    if is_violation and not cited_ids:
        problems.append("is_violation=true 时 cited_policy 必须至少引用一条检索到的规则 ID")
    if verdict == "reject" and severity == "low":
        problems.append("verdict=reject 但 severity=low 不自洽，请复核严重度或改为 review")

    normalized = {
        "is_violation": is_violation,
        "verdict": verdict or "review",
        "risk_domain": risk_domain or "无",
        "violation_type": str(raw.get("violation_type", "")).strip() or "无违规",
        "confidence": round(confidence, 3),
        "severity": severity or "medium",
        "cited_policy": cited,
        "cited_rule_ids": sorted(set(cited_ids)),
        "evidence": [str(e).strip() for e in _as_list(raw.get("evidence")) if str(e).strip()],
        "reasoning": reasoning,
        "suggested_fix": str(raw.get("suggested_fix", "")).strip(),
    }
    return normalized, problems


def build_retry_prompt(problems: list[str], allowed_ids: list[str]) -> str:
    return JSON_FIX_PROMPT.format(
        problems="\n".join(f"- {p}" for p in problems),
        allowed_ids=", ".join(sorted({str(x).upper() for x in allowed_ids})) or "(本次无检索结果)",
    )


PLACEHOLDER = "（模型未提供该段内容，结论已降级为人工复核）"


def coerce_contract_safe(verdict: dict[str, Any], allowed_ids: list[str]) -> tuple[dict[str, Any], list[str]]:
    """重试耗尽仍不合契约时，把结论收敛到"可安全入库"的形态。

    关键原则：审计日志里绝不能留下一条不存在的政策依据，也不能留下契约外的枚举值。
    因此这里不是"记录原始脏值"，而是丢弃脏值 + 在 _coerced 里说明做了什么收敛，
    并把 is_violation 与"是否还有合法引用"绑定——没有合法依据就不允许声称违规。

    返回 (收敛后的 verdict, 收敛动作列表)。
    """
    allowed = {str(x).strip().upper() for x in allowed_ids if str(x).strip()}
    actions: list[str] = []

    if verdict.get("severity") not in SEVERITIES:
        actions.append(f"severity 由 {verdict.get('severity')!r} 收敛为 medium")
        verdict["severity"] = "medium"

    if verdict.get("risk_domain") not in RISK_DOMAINS:
        actions.append(f"risk_domain 由 {verdict.get('risk_domain')!r} 收敛为 未归类风险")
        verdict["_risk_domain_raw"] = verdict.get("risk_domain", "")
        verdict["risk_domain"] = "未归类风险"

    confidence = _as_float(verdict.get("confidence"), default=-1.0)
    if confidence < 0:
        actions.append("confidence 非数值，收敛为 0.0")
        verdict["confidence"] = 0.0

    kept: list[dict[str, str]] = []
    dropped: list[dict[str, str]] = []
    for cited in verdict.get("cited_policy") or []:
        rule_id = str(cited.get("rule_id", "")).upper()
        if allowed and rule_id not in allowed:
            dropped.append(cited)
        else:
            kept.append(cited)
    if dropped:
        actions.append(
            "丢弃了 "
            + str(sorted({d.get("rule_id", "") for d in dropped}))
            + " 等不存在于本次检索结果的引用（疑似幻觉），原文一并移除"
        )
        verdict["_dropped_citations"] = [
            {"rule_id": d.get("rule_id", ""), "quote_excerpt": str(d.get("quote", ""))[:120]} for d in dropped
        ]
    verdict["cited_policy"] = kept
    verdict["cited_rule_ids"] = sorted({c["rule_id"] for c in kept if c.get("rule_id")})

    if verdict.get("is_violation") and not verdict["cited_rule_ids"]:
        actions.append("违规判定缺乏任何合法政策依据，is_violation 置为 false")
        verdict["is_violation"] = False

    reasoning = dict(verdict.get("reasoning") or {})
    for seg in REASONING_KEYS:
        if not str(reasoning.get(seg, "")).strip():
            reasoning[seg] = PLACEHOLDER
    verdict["reasoning"] = reasoning

    verdict["evidence"] = [str(e).strip() for e in _as_list(verdict.get("evidence")) if str(e).strip()]

    if actions:
        verdict["_coerced"] = actions
    return verdict, actions
