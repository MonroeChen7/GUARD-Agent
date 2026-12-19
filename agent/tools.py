"""GUARD-Agent 工具层：模型客户端工厂 + 三个 Agent 工具。

工具清单
--------
1. image_text_extractor：用配置的多模态模型（默认 qwen3-vl-plus）真实读取商品图片里的文字与视觉线索（OCR 升级版）。
   为什么不只做 OCR：合规判定需要的不只是"图里有什么字"，还有"字体是不是商用、背景里有没有
   他人 IP、结构有没有 AI 生成破绽"，这些必须在同一次多模态调用里一起取出来，否则要重复传图，
   token 成本直接翻倍。
2. rule_matcher：把提取到的文字与合规规则库逐条比对，产出命中项 + 条款原文回填。
   纯本地计算，不调用任何 API，因此演示模式下也能真实工作（这是两个工具能力不对称的原因）。
3. image_spec_probe：读图片文件本身的规格事实（尺寸/dpi/色彩模式/格式/命名/EXIF/背景取色）。
   为什么要单独一个工具：像素尺寸与 dpi 不在画面里，让多模态"目测"只能得到自信的猜测；
   R-IMG-007 与 R-IMG-006 的量化阈值必须有可复现的数字来源。同样纯本地、零 API。

模型工厂放在本模块，是因为 core.py 与 tools.py 都要用，放 core.py 会造成循环导入。
若你希望拆成 agent/llm.py，改动很小，说一声即可。
"""

from __future__ import annotations

import base64
import io
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from config import SETTINGS
from rag import retriever

# ==============================================================================
# 1. 模型客户端工厂
# ==============================================================================


@lru_cache(maxsize=1)
def get_reasoning_llm() -> Any:
    """DeepSeek：Agent 决策、工具规划与四段式推理。"""
    from langchain_openai import ChatOpenAI

    if not SETTINGS.has_deepseek:
        raise RuntimeError("缺少可用的 DEEPSEEK_API_KEY（真实模式必需；演示模式请设 GUARD_DEMO_MODE=true）")
    return ChatOpenAI(
        model=SETTINGS.reasoning_model,
        api_key=SETTINGS.deepseek_api_key,
        base_url=SETTINGS.deepseek_base_url,
        temperature=0.1,
        timeout=120,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_vision_llm() -> Any:
    """通义千问 VL 系列（模型名取 LLM_VISION_MODEL）：图文审核与图片文字提取。"""
    from langchain_openai import ChatOpenAI

    if not SETTINGS.has_dashscope:
        raise RuntimeError("缺少可用的 DASHSCOPE_API_KEY（qwen-vl 必需；演示模式请设 GUARD_DEMO_MODE=true）")
    return ChatOpenAI(
        model=SETTINGS.vision_model,
        api_key=SETTINGS.dashscope_api_key,
        base_url=SETTINGS.dashscope_base_url,
        temperature=0.0,
        timeout=120,
        max_retries=2,
    )


def _invoke_vision(messages: list[Any]) -> tuple[Any, str]:
    """调用多模态模型，优先要求服务端直接吐 JSON。

    response_format=json_object 让服务端约束解码，比事后用正则修引号可靠得多；但它是
    较新的参数，个别模型/域名会回 400，所以失败时退回普通调用而不是让整个工具挂掉。
    返回值第二项告诉审计日志这次走的是哪条路。
    """
    from langchain_openai import ChatOpenAI

    try:
        client = ChatOpenAI(
            model=SETTINGS.vision_model,
            api_key=SETTINGS.dashscope_api_key,
            base_url=SETTINGS.dashscope_base_url,
            temperature=0.0,
            timeout=120,
            max_retries=1,
            model_kwargs={"response_format": {"type": "json_object"}},
        )
        return client.invoke(messages), "json_object"
    except Exception:
        return get_vision_llm().invoke(messages), "plain"


def llm_text(response: Any) -> str:
    """把 LangChain 响应统一成纯文本。"""
    content = getattr(response, "content", response)
    if isinstance(content, list):  # 多模态返回的分块内容
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


def llm_usage(response: Any) -> dict[str, int]:
    """采集 token 用量，供审计日志核算成本。字段缺失时返回 0 而不是报错。"""
    meta = getattr(response, "usage_metadata", None) or {}
    if not isinstance(meta, dict):
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    return {
        "input_tokens": int(meta.get("input_tokens", 0) or 0),
        "output_tokens": int(meta.get("output_tokens", 0) or 0),
        "total_tokens": int(meta.get("total_tokens", 0) or 0),
    }


# ==============================================================================
# 2. 图片引用处理
# ==============================================================================

_MAX_IMAGE_SIDE = 1024  # 送多模态前的最长边；合规判定不需要 4K 原图，但文字要够清晰
_MAX_IMAGE_BYTES = 4_000_000  # 单次调用的图片负载上限，防止大图把请求打爆
_URL_RE = re.compile(r"^https?://", re.I)


def to_image_payload(ref: str) -> dict[str, str]:
    """把本地路径转成 data URL（等比压缩 + JPEG 重编码），URL 原样透传。

    DashScope 兼容模式对 http(s) 图片要求公网可访问；本地上传的图片必须走 base64，
    所以 Streamlit 上传的文件在 app.py 里会先落盘成临时文件，再传路径进来。
    """
    ref = (ref or "").strip()
    if not ref:
        raise ValueError("图片引用为空")
    if _URL_RE.match(ref):
        return {"kind": "url", "value": ref}

    path = Path(ref)
    if not path.exists():
        raise FileNotFoundError(f"图片文件不存在：{path}")

    try:
        from PIL import Image

        with Image.open(path) as img:
            img = img.convert("RGB")
            if max(img.size) > _MAX_IMAGE_SIDE:
                ratio = _MAX_IMAGE_SIDE / max(img.size)
                img = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))))
            buf = io.BytesIO()
            quality = 85
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            while buf.tell() > _MAX_IMAGE_BYTES and quality > 45:
                quality -= 10
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality, optimize=True)
            data = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"kind": "data_url", "value": f"data:image/jpeg;base64,{data}"}
    except ImportError:
        # Pillow 不可用时退回原图直传，牺牲体积保证功能
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        suffix = (path.suffix.lstrip(".") or "jpeg").lower()
        mime = {"jpg": "jpeg", "png": "png", "webp": "webp"}.get(suffix, suffix or "jpeg")
        return {"kind": "data_url", "value": f"data:image/{mime};base64,{data}"}


# ==============================================================================
# 3. 工具一：image_text_extractor
# ==============================================================================

VISION_OCR_PROMPT = """你是跨境电商图片合规取证员。请逐张查看商品图片，只做客观取证，不要下合规结论。

对每张图片输出以下五类观察，全部基于图中确实可见的内容：
1. visible_texts：图中所有可读文字（含水印、角标、包装文字、证书/报告编号、截图 UI 文案），
   逐条列出，标注它出现在哪张图（image[0]、image[1]…）。无法辨认的文字不要编造。
2. brand_or_logo_clues：疑似第三方品牌 Logo、商标、店铺名、平台水印、二维码等标识线索。
3. font_or_material_clues：疑似商业字体的字形特征、疑似他人美术作品/影视形象、
   可识别的品牌门店或艺术装置背景。
4. ai_generation_artifacts：疑似 AI 生成或 AI 重度编辑的痕迹，例如手指/螺丝/接缝畸变、
   文字呈伪字符、光影矛盾、同商品不同图细节不一致、材质纹理过度平滑。
5. scene_facts：客观场景事实（背景颜色是否纯白、商品占画面比例是否偏低、主图是否含叠加文字或
   拼接小图、是否有证书/检测报告类画面）。

只输出 JSON：
{"images": [{"index": 0, "visible_texts": [...], "brand_or_logo_clues": [...],
  "font_or_material_clues": [...], "ai_generation_artifacts": [...], "scene_facts": [...]}],
  "overall_note": "一句话说明图片整体质量与取证局限"}"""


def image_text_extractor_impl(images: list[str], focus: str = "") -> dict[str, Any]:
    """真实调用多模态模型（SETTINGS.vision_model）提取图片文字与视觉线索。

    单次调用传入全部图片（最多 4 张）：一次调用完成多图取证，模型还能横向比对同商品
    不同图的细节一致性——这正是识别 AI 生成素材的关键信号，拆成 N 次调用就丢了。
    """
    refs = [r for r in (images or []) if str(r).strip()]
    if not refs:
        return {
            "tool": "image_text_extractor",
            "mode": "skipped",
            "extracted_texts": [],
            "observations": {},
            "note": "商品无图片，未执行图片取证",
            "images_reviewed": 0,
            "latency_ms": 0,
        }

    if SETTINGS.demo_mode or not SETTINGS.has_dashscope:
        return {
            "tool": "image_text_extractor",
            "mode": "demo",
            "extracted_texts": [],
            "observations": {},
            "images_reviewed": len(refs),
            "note": "演示模式：未调用 qwen-vl，图片文字与视觉线索缺失，"
            "本次判定只能依据标题与描述，confidence 应显著下调。",
            "latency_ms": 0,
        }

    from agent.prompts import extract_json

    payloads = []
    failed: list[str] = []
    for idx, ref in enumerate(refs[:4]):
        try:
            payloads.append((idx, to_image_payload(ref)))
        except Exception as exc:
            failed.append(f"image[{idx}]: {exc}")

    if not payloads:
        return {
            "tool": "image_text_extractor",
            "mode": "error",
            "extracted_texts": [],
            "observations": {},
            "images_reviewed": 0,
            "note": f"全部图片读取失败：{failed}",
            "latency_ms": 0,
        }

    content: list[dict[str, Any]] = [
        {"type": "text", "text": (focus.strip() + "\n\n" if focus else "") + VISION_OCR_PROMPT}
    ]
    for idx, payload in payloads:
        content.append({"type": "text", "text": f"以下依次为 image[{idx}]："})
        content.append({"type": "image_url", "image_url": {"url": payload["value"]}})

    started = time.perf_counter()
    messages = [
        SystemMessage(content="你是严谨的图片取证助手，只描述确实可见的内容，禁止推测与编造。"),
        HumanMessage(content=content),
    ]
    response, json_mode = _invoke_vision(messages)
    latency_ms = int((time.perf_counter() - started) * 1000)
    text = llm_text(response)

    plain_fallback = ""
    try:
        parsed = extract_json(text)
        per_image = parsed.get("images") or []
        note = str(parsed.get("overall_note", "")).strip()
        if not per_image and parsed:
            # 模型把字段拍平到顶层（少境但真实存在）：按单张图处理，别把已经拿到的线索丢掉
            per_image = [dict(parsed, index=0)]
            note = note or "模型未按 images 数组分层，已按单图结构回填"
    except Exception as exc:
        # 解析失败不等于取证失败：原文仍要给审核模型看，否则这张图就白传了（token 也花了）
        parsed, per_image = {}, []
        plain_fallback = text.strip()[:2000]
        note = f"多模态输出无法解析为 JSON（{exc}）；已把模型原始描述作为非结构化证据保留。"

    extracted: list[str] = []
    buckets = {
        "brand_or_logo_clues": [],
        "font_or_material_clues": [],
        "ai_generation_artifacts": [],
        "scene_facts": [],
    }
    for item in per_image:
        if not isinstance(item, dict):
            continue
        idx = item.get("index", "?")
        for raw in item.get("visible_texts") or []:
            extracted.append(f"image[{idx}]: {raw}")
        for key in buckets:
            for raw in item.get(key) or []:
                buckets[key].append(f"image[{idx}]: {raw}")

    return {
        "tool": "image_text_extractor",
        "mode": "live",
        "engine": SETTINGS.vision_model,
        "extracted_texts": extracted,
        "observations": buckets,
        "images_reviewed": len(payloads),
        "images_failed": failed,
        "note": note,
        "json_mode": json_mode,
        "plain_observation": plain_fallback,
        "raw_preview": text[:400],
        "latency_ms": latency_ms,
        "usage": llm_usage(response),
    }


# ==============================================================================
# 4. 工具二：rule_matcher
# ==============================================================================

# 触发词来源：规则ID + 违规类型分词 + 判定要点/规则描述里的引号字面量与短句。
# 注意 豁免情形 不参与"命中"计分：那段写的是合规表述（"compatible with / for""示意图"），
# 拿它当违规触发词方向就是反的——上一版就是靠它误炸出 'Comfortable' 里含 "for" 这种命中。
# 豁免词单独收集为 exemption_cues，作为"可能免责"的反向信号给审核模型。
_PHRASE_SPLIT = re.compile(r"[、,，;；\n/]|  +|\(\d+\)|（\d+）")
_QUOTED = re.compile(r"[「\"'“]([^」\"'”]{2,24})[」\"'”]")
_RULE_TERM_CACHE: dict[str, tuple[list[dict[str, str]], list[dict[str, str]]]] = {}
_ASCII_ONLY = re.compile(r"^[\x00-\x7F]+$")
# 纯英文命中一律走词边界；再排除一批 OCR/文案里到处是的高频虚词
_EN_STOPWORDS = {
    "for", "and", "the", "with", "that", "this", "from", "your", "you", "are",
    "new", "hot", "all", "or", "of", "to", "in", "on", "at", "as", "be", "a", "an", "it",
}


def _rule_terms(doc: Any) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """构建一条规则的可匹配短语集合，并记录来源（带进程内缓存）。

    返回 (违规触发词, 豁免线索词)。来源决定匹配门槛：条款里用引号特意标出来的词
    （"实拍""永不""100%天然"）是人工写下的高信号触发词，2 字即可命中；从判定要点/规则描述
    切出的普通短词（"材质""尺寸"）几乎出现在所有条款里，必须 >=3 字才算命中。
    """
    cached = _RULE_TERM_CACHE.get(doc.rule_id)
    if cached is not None:
        return cached

    def _collect(sources: list[str]) -> tuple[list[str], list[str]]:
        derived: list[str] = []
        quoted: list[str] = []
        for src in sources:
            for seg in _PHRASE_SPLIT.split(str(src)):
                seg = re.sub(r"^\s*(?:\(\d+\)|[^:：]{0,12}[:：])\s*", "", seg).strip(" 。.（）()「」\"'；;，,")
                if 2 <= len(seg) <= 24:
                    derived.append(seg)
            for literal in _QUOTED.findall(str(src)):
                for part in re.split(r"\s*/\s*", literal):
                    part = part.strip(" 。.「」\"'")
                    if 2 <= len(part) <= 24:
                        quoted.append(part)
        return quoted, derived

    quoted, derived = _collect(
        [doc.rule_id, doc.name, doc.violation_type]
        + [doc.fields.get(key, "") for key in ("判定要点", "规则描述")]
    )
    ex_quoted, ex_derived = _collect([doc.fields.get("豁免情形", "")])

    def _dedupe(pairs: list[tuple[str, str]]) -> list[dict[str, str]]:
        seen: set[str] = set()
        out: list[dict[str, str]] = []
        for phrase, origin in pairs:
            key = _norm(phrase).lower()
            if not key or re.fullmatch(r"[\W_]+", phrase) or key in seen:
                continue
            seen.add(key)
            out.append({"phrase": phrase, "origin": origin})
        out.sort(key=lambda t: (t["origin"] != "quoted", -len(_norm(t["phrase"]))))
        return out

    terms = _dedupe([(p, "quoted") for p in quoted] + [(p, "derived") for p in derived])
    exemption_terms = _dedupe([(p, "quoted") for p in ex_quoted] + [(p, "derived") for p in ex_derived])

    _RULE_TERM_CACHE[doc.rule_id] = (terms, exemption_terms)
    return terms, exemption_terms


def _term_acceptable(term: dict[str, str]) -> bool:
    phrase = term["phrase"]
    if phrase.upper().startswith("R-"):
        return True
    length = len(_norm(phrase))
    if _ASCII_ONLY.match(phrase):
        # 英文子串匹配会误炸（"for" 落在 "Comfortable" 里），所以门槛更高：≥4 字且非虚词，
        # 且实际匹配时走词边界（见 _term_hit）
        return length >= 4 and _norm(phrase).lower() not in _EN_STOPWORDS
    return length >= 2 if term["origin"] == "quoted" else length >= 3


def _term_hit(phrase: str, haystack: str, hay_norm: str) -> bool:
    """短语是否命中：中文按去空白子串，英文按词边界。"""
    if _ASCII_ONLY.match(phrase):
        return bool(re.search(r"(?<![0-9A-Za-z])" + re.escape(phrase.strip()) + r"(?![0-9A-Za-z])", haystack, re.I))
    return _norm(phrase).lower() in hay_norm


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")



def rule_matcher_impl(
    extracted_texts: list[str] | None = None,
    product_text: str = "",
    candidate_rule_ids: list[str] | None = None,
) -> dict[str, Any]:
    """将图片提取文字 + 商品文案与规则库比对，回填命中条款原文。纯本地，零 API 调用。

    打分口径：命中短语按长度加权计数，引号触发词命中即算，普通短词需 >=3 字；
    至少命中 1 个 >=4 字短语，或 2 个以上短语才视为命中。bigram 重叠仅在字面完全无命中时
    作为弱信号补位，阈值更高且单独标注 match_basis，避免把"词面有点象"包装成"精确命中"。
    """
    haystack_parts = [str(x) for x in (extracted_texts or [])]
    if product_text:
        haystack_parts.append(str(product_text))
    haystack = "\n".join(haystack_parts)
    hay_norm = _norm(haystack).lower()

    docs = retriever.load_policy_documents()
    restrict = {str(x).strip().upper() for x in (candidate_rule_ids or []) if str(x).strip()}
    scoped = [d for d in docs if d.rule_id in restrict] if restrict else list(docs)

    matches: list[dict[str, Any]] = []
    for doc in scoped:
        hits: list[str] = []
        hit_origins: dict[str, str] = {}
        terms, exemption_terms = _rule_terms(doc)
        for term in terms:
            if not _term_acceptable(term):
                continue
            if _term_hit(term["phrase"], haystack, hay_norm):
                hits.append(term["phrase"])
                hit_origins[term["phrase"]] = term["origin"]
        cues = [
            t["phrase"]
            for t in exemption_terms
            if _term_acceptable(t) and _term_hit(t["phrase"], haystack, hay_norm)
        ]
        quoted_hits = [h for h in hits if hit_origins[h] == "quoted"]
        weight = sum(min(len(_norm(h)), 12) * (2 if hit_origins[h] == "quoted" else 1) for h in hits)
        strong = [h for h in hits if len(_norm(h)) >= 4]
        basis = []
        if hits and (quoted_hits or strong or len(hits) >= 2):
            basis.append("literal")

        overlap = 0.0
        if not basis:
            from rag.retriever import _tokens

            h_tokens, d_tokens = set(_tokens(haystack)), set(_tokens(f"{doc.name} {doc.violation_type} {doc.fields.get('判定要点','')}"))
            overlap = round(len(h_tokens & d_tokens) / max(1, len(d_tokens)) ** 0.5, 3) if d_tokens else 0.0
            if overlap >= 0.25:
                basis.append("bigram")

        if basis:
            matches.append(
                {
                    "rule_id": doc.rule_id,
                    "name": doc.name,
                    "violation_type": doc.violation_type,
                    "severity": doc.severity,
                    "matched_phrases": hits[:8],
                    "quoted_phrases": quoted_hits[:8],
                    "exemption_cues": cues[:6],
                    "match_basis": "+".join(basis),
                    "match_weight": weight,
                    "overlap_score": overlap,
                    "clause_text": doc.raw_text,
                    "exemption": doc.fields.get("豁免情形", ""),
                }
            )

    matches.sort(
        key=lambda m: (
            m["match_basis"].startswith("literal"),
            len(m["quoted_phrases"]),
            m["match_weight"],
            m["severity"] == "high",
        ),
        reverse=True,
    )
    return {
        "tool": "rule_matcher",
        "mode": "local",
        "query_preview": haystack[:200],
        "rules_scanned": len(scoped),
        "match_count": len(matches),
        "matches": matches,
        "note": "命中项需由审核模型结合商品事实与豁免情形确认最终适用性"
        if matches
        else "未在规则库中匹配到任何条款，可能因商品描述过短或图片取证缺失",
        "latency_ms": 0,
    }


# ==============================================================================
# 5. 工具三：image_spec_probe（本地图片规格取证，零 API）
# ==============================================================================

_ALLOWED_IMAGE_FORMATS = ("JPEG", "PNG", "TIFF", "GIF")
_MIN_LONGEST_SIDE = 500  # R-IMG-007：低于此值无法上传
_MAX_LONGEST_SIDE = 10_000
_ZOOM_LONGEST_SIDE = 1_000  # R-IMG-007：达到此值才可用缩放（Zoom）
_MIN_DPI = 72
_MAX_SPEC_IMAGES = 6
_MAX_FETCH_BYTES = 8_000_000
_NAME_IDENTIFIER = re.compile(r"^(?:[A-Z0-9]{8,14}|\d{10,14})$")
_SYNTHETIC_MARKERS = (b"contains-synthetic-performer", b"syntheticperformer", b"algorithmic")
_PROVENANCE_EXIF_TAGS = {271: "make", 272: "model", 305: "software", 306: "datetime"}


def _read_image_bytes(ref: str) -> tuple[bytes, str]:
    """本地文件直接读；URL 读到内存（只为取规格，不送多模态）。"""
    ref = (ref or "").strip()
    if not ref:
        raise ValueError("图片引用为空")
    if _URL_RE.match(ref):
        import urllib.request

        with urllib.request.urlopen(ref, timeout=10) as resp:  # noqa: S310（仅读取公网图片规格）
            data = resp.read(_MAX_FETCH_BYTES + 1)
        name = ref.rstrip("/").split("/")[-1][:80] or ref[:80]
        return data, name
    path = Path(ref)
    if not path.exists():
        raise FileNotFoundError(f"图片文件不存在：{path}")
    return path.read_bytes(), path.name


def _read_dpi(img: Any) -> int | None:
    """dpi 只有文件里真的记了才有；缺失或明显失真时如实返回 None，不猜 72。

    JPEG 的 JFIF unit=0 表示那对数字是宽高比（大量相机与图库写 1:1），不是分辨率；
    小于 12 的读数同样不可能是真实导出分辨率，两者都按"未记录"处理，避免误判低于 72dpi。
    """
    info = img.info or {}
    if str(img.format or "").upper() == "JPEG":
        try:
            if int(info.get("jfif_unit", 1) or 1) == 0:
                return None
        except (TypeError, ValueError):
            return None
    for key in ("dpi", "jfif_density"):
        value = info.get(key)
        dpi: int | None = None
        if isinstance(value, (tuple, list)) and value:
            try:
                dpi = int(round(float(value[0])))
            except (TypeError, ValueError):
                dpi = None
        elif isinstance(value, (int, float)):
            dpi = int(round(float(value)))
        if dpi and dpi >= 12:
            return dpi
    return None


def _read_exif(img: Any) -> dict[str, str]:
    try:
        exif = img.getexif()
    except Exception:
        return {}
    out: dict[str, str] = {}
    for tag_id, label in _PROVENANCE_EXIF_TAGS.items():
        try:
            value = exif.get(tag_id)
        except Exception:
            value = None
        if value:
            out[label] = str(value).strip()[:80]
    return out


def _sample_background(img: Any) -> dict[str, Any]:
    """按 R-IMG-006 的纯白要求做客观取样，免得让多模态用目测回答"是不是 RGB 255"。

    取四角与四边中点八个点；JPEG 压缩 ringing 允许 ±1 容差。
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    points = [
        (2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3),
        (w // 2, 2), (w // 2, h - 3), (2, h // 2), (w - 3, h // 2),
    ]
    samples = [rgb.getpixel(p) for p in points]
    lowest = min(min(s) for s in samples)
    if lowest >= 254:
        verdict = "pure_white"
    elif lowest >= 235:
        verdict = "near_white"
    else:
        verdict = "not_white"
    return {
        "edge_samples": [list(s) for s in samples[:4]],
        "min_channel_value": lowest,
        "background_verdict": verdict,
    }


def _subject_bbox_ratio(img: Any) -> dict[str, int] | None:
    """商品主体外接框两口径估算，仅在背景接近纯白时有意义，给不出结论只给线索。

    area_pct 是外接框面积占画面比；max_fill_pct 是外接框长边占画面对应边比。
    平台「主体应占画面约 85%」对花瓶、模特图这类细长构图指的是较长边的填充度，
    只看面积会让合规的细长商品永远触发线索，所以两个口径一起给。
    """
    from PIL import Image, ImageChops, ImageOps

    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in (img.info or {}))
    if has_alpha:
        alpha = img.convert("RGBA").getchannel("A")
        bbox = alpha.point(lambda v: 255 if v > 8 else 0).getbbox()
    else:
        rgb = img.convert("RGB")
        diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, (255, 255, 255))).convert("L")
        bbox = diff.point(lambda v: 255 if v > 12 else 0).getbbox()
    if not bbox:
        return None
    box_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    w, h = img.size
    return {
        "area_pct": round(100 * box_area / max(1, w * h)),
        "max_fill_pct": round(100 * max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(w, h)),
    }


def _name_parts(filename: str) -> dict[str, Any]:
    """解析 B000123456.MAIN.jpg 这类三段式命名；平台标注为可选项，不作为违规依据。"""
    stem, _, ext = filename.rpartition(".")
    segments = stem.split(".") if stem else [filename]
    return {
        "ext": ext.lower(),
        "segments": segments[:3],
        "identifier_like": bool(segments and _NAME_IDENTIFIER.match(segments[0])),
        "variant_code": segments[1] if len(segments) > 1 else None,
    }


def _scan_synthetic_label(raw: bytes) -> bool:
    blob = raw[:4_000_000].lower()
    return any(marker in blob for marker in _SYNTHETIC_MARKERS)


def _spec_flags(one: dict[str, Any]) -> list[str]:
    """把事实对照成可引用的线索，只写"文件里是什么"，不写结论。"""
    flags: list[str] = []
    fmt = str(one.get("format") or "")
    longest = int(one.get("longest_side") or 0)
    dpi = one.get("dpi")
    if longest and longest < _MIN_LONGEST_SIDE:
        flags.append(f"R-IMG-007(1) 最长边 {longest}px 低于平台 500px 下限，无法上传")
    if longest and longest > _MAX_LONGEST_SIDE:
        flags.append(f"R-IMG-007 最长边 {longest}px 超过 10,000px 上限")
    if fmt and fmt not in _ALLOWED_IMAGE_FORMATS:
        flags.append(f"R-IMG-007(2) 格式 {fmt} 不在 JPEG/TIFF/PNG/非动画 GIF 允许清单内")
    if one.get("animated"):
        flags.append(f"R-IMG-007(2) 动画 GIF（{one.get('frames')} 帧），平台不允许")
    if dpi is None:
        flags.append("R-IMG-007(3) 文件未记录 dpi，无法核实 72dpi 下限，需人工确认导出设置")
    elif dpi < _MIN_DPI:
        flags.append(f"R-IMG-007(3) 记录分辨率 {dpi}dpi 低于 72dpi")
    mode = str(one.get("color_mode") or "")
    # 平台要求 RGB 的实际风险是印刷色（CMYK）与灰度导致的色差；
    # P/RGBA 是 GIF 与 PNG 的固有存储模式，不能据此报违规，只在字段里如实呈现。
    if mode in ("CMYK", "L", "I", "LA", "1"):
        flags.append(f"R-IMG-007(4) 色彩模式 {mode}，非平台要求的 RGB，存在色差与灰度风险")
    if longest and longest < _ZOOM_LONGEST_SIDE:
        flags.append(f"R-IMG-007(5) 最长边 {longest}px 不足 1,000px，消费者无法使用缩放查看细节")
    bg = one.get("background") or {}
    if bg.get("background_verdict") == "not_white":
        flags.append(
            f"R-IMG-006(6) 主图边缘取样最低通道值 {bg.get('min_channel_value')}，非纯白 RGB 255,255,255"
        )
    elif bg.get("background_verdict") == "near_white":
        flags.append(
            f"R-IMG-006(6) 边缘取样最低通道值 {bg.get('min_channel_value')}，接近但未达纯白（235~253）"
        )
    ratio = one.get("subject_bbox_ratio_pct") or {}
    area, fill = ratio.get("area_pct"), ratio.get("max_fill_pct")
    if isinstance(area, int) and isinstance(fill, int) and area < 70 and fill < 70:
        flags.append(
            f"R-IMG-006(1) 主体外接框面积估算约 {area}%、长边填充仅 {fill}%，两个口径都明显低于约 85% 的要求"
            "（背景非纯白时该估算不可靠）"
        )
    if not (one.get("name") or {}).get("identifier_like"):
        flags.append("R-IMG-007 文件命名不符合「标识符.变体代码.扩展名」（平台标注为可选项，本身不构成违规）")
    if one.get("synthetic_performer_label") is False and one.get("generator_hints"):
        flags.append(
            "R-AIGC-003(6) 文件元数据未见 contains-synthetic-performer 标签，但存在生成软件痕迹 "
            + "、".join(str(x) for x in one["generator_hints"][:3])
        )
    return flags


def image_spec_probe_impl(images: list[str]) -> dict[str, Any]:
    """读取图片文件规格事实：尺寸、dpi、色彩模式、格式、动画帧数、命名、EXIF 溯源、背景取样。

    纯本地计算（Pillow），演示模式下同样真实工作，因此图片技术规格类条款不必一律转人工。
    """
    started = time.perf_counter()
    refs = [r for r in (images or []) if str(r).strip()]
    if not refs:
        return {
            "tool": "image_spec_probe",
            "mode": "skipped",
            "specs": [],
            "flags": [],
            "images_reviewed": 0,
            "note": "商品无图片引用，未执行规格取证",
            "latency_ms": 0,
        }

    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        return {
            "tool": "image_spec_probe",
            "mode": "error",
            "specs": [],
            "flags": [],
            "images_reviewed": 0,
            "note": "Pillow 未安装，无法读取图片规格；请执行 pip install -r requirements.txt",
            "latency_ms": 0,
        }

    specs: list[dict[str, Any]] = []
    failed: list[str] = []
    for idx, ref in enumerate(refs[:_MAX_SPEC_IMAGES]):
        try:
            raw, filename = _read_image_bytes(ref)
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                fmt = (img.format or "").upper()
                w, h = img.size
                frames = int(getattr(img, "n_frames", 1) or 1)
                exif = _read_exif(img)
                one: dict[str, Any] = {
                    "index": idx,
                    "ref": str(ref)[:160],
                    "name": _name_parts(filename),
                    "format": fmt,
                    "width": w,
                    "height": h,
                    "longest_side": max(w, h),
                    "color_mode": img.mode,
                    "dpi": _read_dpi(img),
                    "frames": frames,
                    "animated": fmt == "GIF" and frames > 1,
                    "file_bytes": len(raw),
                    "icc_profile_present": bool((img.info or {}).get("icc_profile")),
                    "background": _sample_background(img),
                    "subject_bbox_ratio_pct": _subject_bbox_ratio(img),
                    "exif": exif,
                    "synthetic_performer_label": _scan_synthetic_label(raw),
                    "generator_hints": [v for k, v in exif.items() if k in ("software", "make", "model")],
                }
            one["flags"] = _spec_flags(one)
            specs.append(one)
        except Exception as exc:
            failed.append(f"image[{idx}]: {exc}")

    flags = [f"{s['index']}:: {f}" for s in specs for f in s.get("flags", [])]
    return {
        "tool": "image_spec_probe",
        "mode": "local",
        "engine": "local",
        "specs": specs,
        "flags": flags,
        "images_reviewed": len(specs),
        "images_failed": failed,
        "note": (
            "以上数字来自文件本身，不是模型目测结果；判定图片技术规格（尺寸/dpi/色彩模式/格式/命名）"
            "与主图背景是否纯白时必须引用这些数字，缺少本工具产出不得就像素规格下违规结论。"
            "subject_bbox_ratio_pct 给出面积占比与长边填充两个口径，仅在背景接近纯白时可作为主体占比线索，不能单独定违规。"
        ),
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


# ==============================================================================
# 6. LangChain 工具封装（供规划 Prompt 展示与后续扩展）
# ==============================================================================


@tool
def image_text_extractor(images: list[str], focus: str = "") -> dict[str, Any]:
    """提取商品图片中的可见文字与视觉合规线索（品牌标识、字体痕迹、AI 生成破绽、主图场景事实）。

    当候选条款涉及图片版权、素材授权、背景侵权、外观专利或 AI 生成内容真实性时必须调用。
    images 传图片引用列表（本地路径或公网 URL），focus 可传本次取证的侧重点。
    """
    return image_text_extractor_impl(images, focus)


@tool
def rule_matcher(
    extracted_texts: list[str] | None = None,
    product_text: str = "",
    candidate_rule_ids: list[str] | None = None,
) -> dict[str, Any]:
    """把图片提取文字与商品文案同跨境电商合规规则库逐条比对，返回命中条款及其原文与豁免情形。

    需要 cited_policy 的政策原文、或想确认某类风险对应哪条规则时调用。
    """
    return rule_matcher_impl(extracted_texts, product_text, candidate_rule_ids)


@tool
def image_spec_probe(images: list[str]) -> dict[str, Any]:
    """读取商品图片文件的规格事实：像素尺寸、dpi、色彩模式、格式、动画帧数、文件命名、背景取色、EXIF 溯源。

    候选条款涉及图片技术规格（R-IMG-007）、主图背景是否纯白或主体占比（R-IMG-006）、
    或 AI 生成人物元数据标签（R-AIGC-003）时必须调用；纯本地计算、零 API、结果可复现。
    images 传图片引用列表（本地路径或公网 URL）。
    """
    return image_spec_probe_impl(images)


TOOLS = (image_text_extractor, rule_matcher, image_spec_probe)

TOOL_CATALOG = "\n".join(
    f"- {t.name}: {t.description.splitlines()[0]}"
    for t in TOOLS
)
