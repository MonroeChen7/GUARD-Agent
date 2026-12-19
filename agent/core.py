"""GUARD-Agent 编排层：LangGraph 显式状态图 + 审核入口。

图结构
------
START
  -> load_product      归一化商品输入、判定运行模式、初始化审计步骤
  -> retrieve_policy   用商品文案做第一轮条款检索（先拿到允许引用的规则 ID 集合）
  -> plan_tools        DeepSeek 依据商品 + 候选条款自主决定调用哪些工具
  -> run_tools         执行 image_text_extractor / image_spec_probe / rule_matcher，收尾补一步本地
                       spec_reconciler（申报数字 与 画面逐字读数 的量化对照），记录调用与返回摘要
  -> refine_policy     把取证文字与规格线索并入 query 做第二轮检索并合并去重
  -> reason            四段式推理产出 JSON（DeepSeek；演示模式走本地推断）
  -> validate_json     契约校验，不合规则带着具体错误回环 reason（最多 2 次）
  -> finalize_audit    组装 run_record / step_records 供上层入库
END

两个设计取舍：

1. 为什么多一个 refine_policy：只按标题描述检索时，"图片里有商用字体水印"这类线索压根进不了
   query，第一轮召回容易漏掉真正该引用的条款。取证后再检一次并去重合并，cited_policy 才引得到
   正确条款；代价是每单多一次 embedding 调用（关键词兜底模式下零成本）。

2. 审计入库不在本模块做：core 只产出 run_record + step_records 两个纯数据结构，
   第四步的 db/database.py 通过 run_audit(product, audit_sink=...) 挂进去。
   好处是 agent 层可以脱离 SQLite 单测，也能在 UI 之外用命令行直接跑审核。
"""

from __future__ import annotations

import json
import operator
import re
import time
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Callable, TypedDict

# langgraph 1.0.1 导入期会打一条与本项目无关的 allowed_objects 待废弃提示，屏蔽噪音
warnings.filterwarnings("ignore", message=r".*allowed_objects.*")

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402

from agent import prompts, tools  # noqa: E402
from agent import spec_reconcile as spec_recon  # noqa: E402
from agent.cache_key import content_key, reuse_allowed, reuse_candidate  # noqa: E402
from agent.intake_gate import REASON_TEXT, check_intake  # noqa: E402
from config import PROJECT_ROOT, SETTINGS  # noqa: E402

# 链路版本标识：每次改变"同一条商品会不会进链路、进了按什么口径判"的动作都在这里加一段，
# 让记录之间可比。scope6 = 提示词判定口径（2026-11-28 解冻 scope5，见 agent/prompts.py:118）；
# intake1 = 提交前置校验层接入 run_audit；intake2 = 必备要素清单接入拦截（成因 MISSING_MANDATORY_CLAIM，
# 只拦已申报材料清单却缺 material 档的实体商品）；intake3 = 同清单的 statement 档也参与拦截
# （新成因 MISSING_MANDATORY_STATEMENT，2026-11-29 裁定）。intake2 在既有 65 条上增量拦截 0 条，
# intake3 增量拦 5 条（`-m agent.intake_gate` 第 [1]／[6] 段），拦截集合随之变化 → 63／36 两套分母
# 重述为 63／31（同一批结果文件换分母，判定层没重跑）。历史结果文件里的 scope6+intake1/intake2
# 属同一判定口径，判定层读数可跨段比较，只有"哪些条进了链路"这一事实按段不同。
# 版本列写进 audit_runs 是阶段B 缓存前置字段之一；拦截留痕（intake_blocks）已接入，此前被拦
# 提交在任何库里都不留行，"谁被拦、因哪一条被拦"只能现算。留痕不改判定也不改 audit_runs 的
# 行形状，所以不再另加版本段——加了反而会把同一判定口径的两次跑批切成两个版本号。
# 需要按版本区分的是库侧：本段之前提交的被拦 Listing 在 intake_blocks 里没有行，
# 要历史读数就走 `agent/block_report.py --backfill`（从结果文件重建，带 source=batch）。
# seller1 = 卖家档案引用与复用键入库（agent/cache_key.py）：seller_ref 不进 _product_text、
# 不进 format_product_block，模型看到的一个字没变，所以那一版的 63／36 两套基线读数全部沿用、不需重跑
# （审核层分母后来随 intake3 的前置判据变成 31，见上面 intake3 那段与 `评测与验收口径.md` 第 2.1 节）。
# reuse1 = 查键短路从"接缝"变成"能命中"：`reuse_candidate` 不再恒返回 None，命中时链路不进图、
# 不调模型，直接返回历史结论并写一行 `mode="reused"`＋`reused_from` 的留痕。默认仍关（开关见
# `agent/cache_key.reuse_allowed`），关掉时逐条出口与上一段完全相同，所以 63／31 两套分母的实测
# 读数继续沿用；但只要它可能命中，"这次拿到的到底是实审结论还是复用结论"就成了链路属性，
# 必须体现在版本串上——跑批要基线就得显式 `--no-cache`。
# spec1 = 编排里多一步本地量化对照（agent/spec_reconcile.py）：图片取证的逐字读数与申报字段里的
# 数字归一后逐条比对，冲突项以带原文的线索进证据块。它改的是**送进模型的字节**（有逐字读数时），
# 不改 REVIEW_PROMPT（仍 scope6）、不改 Layer-0 判据、不新增条款，所以判定层要重新跑一次才有效；
# 对照器本身零 API，画面侧没有逐字读数时出 mode=skipped，证据块与接入前逐字相同。
PIPELINE_VERSION = "scope6+intake3+seller1+reuse1+spec1"

MAX_JSON_RETRIES = 2
MAX_POLICY_HITS = 6
# 首轮检索 k：原先取 4，实测早期"AI 精修女包"样例里 R-AIGC-003 排在第 5，靠二次检索才捞回来。
# k=6 是九条条款库里的前 6 条候选，反幻觉白名单也因此更稳；规则继续扩充时同步重估，
# 案例库全量跑批（第八步）时再看一次各条款的首轮召回排名是否仍在 k 内。
RETRIEVE_K_FIRST_PASS = 6
# 依赖图片引用的工具：没有图片时必须在规划层直接剔除，不给模型犯错的机会。
IMAGE_TOOLS = ("image_text_extractor", "image_spec_probe")

# ------------------------------------------------------------------------------
# 适用范围闸门（第一层）：先判"这条规则对本次提交有没有资格被引用"，再判"有没有违规"。
# 依据是条款的判定要点取证面：下面 5 条的要点全部落在"图片里有什么"或"图片文件本身"，
# 本次提交一张图都没有时既无法取证、也不该出现在引用里。第八步跑批 115 处多余引用里
# 有 64 处来自这 5 条，其中 7 条 pass 案例的理由直接写成了"图片缺失无法核验"。
# 两点刻意留白：
#   1) R-IMG-002 不在表内——它的第 (4) 项外观专利相似可以从描述文字取证（见 IM2-B1）；
#   2) 不做类目门与条款级细分——R-PLT-009 的 (1) 不当内容对所有类目成立，按类目关键词
#      整条排除会瞎掉，类目/条款级判定属于下一层。
IMAGE_BOUND_RULES = frozenset({"R-AIGC-003", "R-IMG-006", "R-IMG-007", "R-PLT-008", "R-PLT-009"})
SCOPE_NO_IMAGE_REASON = "本次提交没有图片，该条款的判定要点全部依赖图片取证，按适用范围排除"


def _scope_filter(product: dict[str, Any], hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """返回 (可引用条款, 被排除条款)。排除项带 rule_id/name/reason，供审计与提示词说明。"""
    has_images = bool(product.get("images"))
    kept: list[dict[str, Any]] = []
    dropped: dict[str, dict[str, Any]] = {}
    for hit in hits:
        rule_id = str(hit.get("rule_id") or "").upper()
        if not has_images and rule_id in IMAGE_BOUND_RULES:
            dropped[rule_id] = {
                "rule_id": rule_id,
                "name": hit.get("name", ""),
                "reason": SCOPE_NO_IMAGE_REASON,
            }
            continue
        kept.append(hit)
    return kept, sorted(dropped.values(), key=lambda x: x["rule_id"])


def _merge_scope_excluded(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """两轮检索都会产生排除项，按 rule_id 合并，保留一条理由即可。"""
    merged = {str(e.get("rule_id")): e for e in (existing or [])}
    for e in new or []:
        merged.setdefault(str(e.get("rule_id")), e)
    return [merged[k] for k in sorted(merged)]

EVENT_TYPES = (
    "input",
    "retrieval",
    "plan",
    "tool_call",
    "tool_result",
    "llm_call",
    "validation",
    "output",
    "error",
)

# ==============================================================================
# 1. 状态定义
# ==============================================================================


class GuardState(TypedDict, total=False):
    run_id: str
    started_at: str
    mode: str  # "live" | "demo"
    product: dict[str, Any]

    policy_hits: list[dict[str, Any]]
    scope_excluded: list[dict[str, Any]]
    tool_plan: dict[str, Any]
    tool_records: list[dict[str, Any]]
    extracted_texts: list[str]
    rule_matches: list[dict[str, Any]]

    verdict: dict[str, Any]
    problems: list[str]
    fix_prompt: str
    retries: int
    llm_failed: bool

    # reducer：节点只返回增量，追加与合并交给 LangGraph
    audit_steps: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]

    metrics: dict[str, Any]
    run_record: dict[str, Any]


# ==============================================================================
# 2. 审计步骤写入器与通用工具
# ==============================================================================


class StepWriter:
    """按当前状态里已有的步骤数续编 step_no，保证重试回环下编号仍单调唯一。"""

    def __init__(self, existing: list[dict[str, Any]] | None) -> None:
        self._records: list[dict[str, Any]] = []
        self._next = len(existing or []) + 1

    def add(self, event_type: str, node: str, content: Any, latency_ms: int = 0) -> "StepWriter":
        if event_type not in EVENT_TYPES:
            raise ValueError(f"未知审计事件类型：{event_type}")
        self._records.append(
            {
                "step_no": self._next,
                "event_type": event_type,
                "node": node,
                "content": to_jsonable(content),
                "latency_ms": int(latency_ms or 0),
                "at": now_iso(),
            }
        )
        self._next += 1
        return self

    def result(self) -> list[dict[str, Any]]:
        return self._records


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def resolve_mode() -> tuple[str, str]:
    """这一次提交按当前配置算得出什么模式，以及依据。

    抽出来是因为前置校验层在 `build_graph()` 之前就返回了，拿不到 `node_load_product` 写进
    state 的 mode，而退回流水要区分"无凭证环境的退回"与"真实链路的退回"——两者判据相同、
    含义不同（demo 的退回只验机制，live 的退回才是业务读数）。两处共用一份判据，
    省得模式口径在图前图后漂移。
    """
    if SETTINGS.demo_mode:
        return "demo", "GUARD_DEMO_MODE=true"
    if SETTINGS.full_api_mode:
        return "live", "凭证齐全"
    return "demo", f"凭证不足自动降级，缺失：{SETTINGS.missing_credentials()}"


def to_jsonable(value: Any) -> Any:
    """审计内容必须能塞进 SQLite 的 TEXT(JSON) 字段，这里做一次安全降维。"""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return str(value)


def _trim(payload: Any, limit: int) -> Any:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return payload
    return {"_truncated": True, "preview": text[:limit]}


def tool_brief(result: dict[str, Any], limit: int = 1200) -> dict[str, Any]:
    """工具返回摘要：审计日志存要点与命中项，条款原文不入库（可从规则库复原，省空间）。"""
    brief = {k: v for k, v in result.items() if k not in ("matches", "raw_preview")}
    matches = result.get("matches")
    if isinstance(matches, list):
        brief["matches"] = [{kk: vv for kk, vv in m.items() if kk != "clause_text"} for m in matches[:8]]
    if "observations" in brief and brief["observations"] is result.get("observations"):
        brief["observations"] = {k: v[:12] for k, v in (brief["observations"] or {}).items() if isinstance(v, list)}
    return _trim(to_jsonable(brief), limit)


def tool_evidence(result: dict[str, Any]) -> dict[str, Any]:
    """给审核 Prompt 用的完整证据视图（区别于 tool_brief：只限条数/单条长度，绝不整块截断）。

    tool_brief 超 1200 字符会退化成 {"_truncated": true, "preview": "..."}，那是给人看日志的
    形状；喂给模型时这种退化等于把整张图的取证结果丢掉，图片取证就白花钱了。所以证据走独立字段。
    """
    view = {k: v for k, v in result.items() if k not in ("matches", "usage", "latency_ms", "raw_preview")}
    matches = result.get("matches")
    if isinstance(matches, list):
        view["matches"] = [
            {kk: (vv[:400] if isinstance(vv, str) else vv) for kk, vv in m.items() if kk != "clause_text"}
            for m in matches[:8]
        ]
    if isinstance(view.get("observations"), dict):
        view["observations"] = {k: [str(x)[:300] for x in v[:12]] for k, v in view["observations"].items() if isinstance(v, list)}
    if isinstance(view.get("extracted_texts"), list):
        view["extracted_texts"] = [str(t)[:300] for t in view["extracted_texts"][:20]]
    if isinstance(view.get("plain_observation"), str):
        view["plain_observation"] = view["plain_observation"][:2000]
    return view


def _merge_metrics(base: dict[str, Any] | None, usage: dict[str, Any] | None, latency_ms: int = 0) -> dict[str, Any]:
    metrics = dict(base or {})
    merged = {k: int(metrics.get(k, 0) or 0) for k in ("llm_calls", "input_tokens", "output_tokens", "total_tokens", "latency_ms")}
    if usage:
        merged["llm_calls"] += 1
        merged["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
        merged["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
        merged["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
    merged["latency_ms"] += int(latency_ms or 0)
    return merged


def _product_text(product: dict[str, Any]) -> str:
    return " ".join(
        str(product.get(key, ""))
        for key in ("title", "category", "description", "attributes", "origin", "marketplace")
    ).strip()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


# ==============================================================================
# 3. 检索封装
# ==============================================================================


def _retrieve(query: str, k: int) -> list[dict[str, Any]]:
    from rag.retriever import retrieve_rules

    return [hit.as_dict() for hit in retrieve_rules(query, k=k)]


def _merge_hits(existing: list[dict[str, Any]], new: list[dict[str, Any]], limit: int = MAX_POLICY_HITS) -> list[dict[str, Any]]:
    """按 rule_id 去重（同一条款保留分数更高的那次命中），再按相关度排序截断。"""
    merged: dict[str, dict[str, Any]] = {}
    for hit in list(existing) + list(new):
        rule_id = str(hit.get("rule_id") or "").upper()
        if not rule_id:
            continue
        hit = {**hit, "rule_id": rule_id}
        prev = merged.get(rule_id)
        if prev is None or float(hit.get("score", 0) or 0) > float(prev.get("score", 0) or 0):
            merged[rule_id] = hit
    return sorted(merged.values(), key=lambda h: float(h.get("score", 0) or 0), reverse=True)[:limit]


def _clause_hits_from_matches(hits: list[dict[str, Any]], matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 rule_matcher 命中的条款也变成"允许引用"的依据。

    否则会出现很别扭的局面：工具明明比对出了 R-IMG-002，但因为第一轮检索分数低没进候选，
    模型引用它就被反幻觉校验判成幻觉。
    """
    from rag.retriever import find_rule

    known = {h["rule_id"] for h in hits}
    extra: list[dict[str, Any]] = []
    for match in matches:
        rule_id = str(match.get("rule_id") or "").upper()
        if not rule_id or rule_id in known:
            continue
        doc = find_rule(rule_id)
        if doc is None:
            continue
        # 字面命中的条款即使向量分数不高也必须"可被引用"，因此给一个不低于向量兜底命中的分数
        score = float(match.get("overlap_score", 0) or 0)
        if str(match.get("match_basis", "")).startswith("literal"):
            score = max(score, 0.6 + min(0.3, int(match.get("match_weight", 0) or 0) / 40))
        extra.append(
            {
                "rule_id": rule_id,
                "name": doc.name,
                "violation_type": doc.violation_type,
                "severity": doc.severity,
                "text": doc.raw_text,
                "score": round(score, 3),
                "mode": "rule_matcher",
            }
        )
        known.add(rule_id)
    return extra


# ==============================================================================
# 4. 节点实现
# ==============================================================================


def node_load_product(state: GuardState) -> dict[str, Any]:
    product = dict(state.get("product") or {})
    product["images"] = [str(x).strip() for x in (product.get("images") or []) if str(x).strip()]
    product.setdefault("title", "")
    for key in ("category", "description", "attributes", "origin", "marketplace"):
        product.setdefault(key, "")

    mode, reason = resolve_mode()

    if not _product_text(product):
        raise ValueError("商品标题、描述与属性全部为空，无法审核")

    updates: dict[str, Any] = {
        "run_id": state.get("run_id") or uuid.uuid4().hex[:16],
        "started_at": state.get("started_at") or now_iso(),
        "mode": mode,
        "product": product,
        "retries": 0,
        "problems": [],
        "llm_failed": False,
        "metrics": _merge_metrics(None, None, 0),
    }
    steps = StepWriter(state.get("audit_steps"))
    steps.add(
        "input",
        "load_product",
        {
            "mode": mode,
            "mode_reason": reason,
            "title": product["title"][:200],
            "category": product["category"][:80],
            "marketplace": product["marketplace"],
            "image_count": len(product["images"]),
            "desc_chars": len(product["description"]),
            "engine_reasoning": SETTINGS.reasoning_model if mode == "live" else "local-rule-fallback",
            "engine_vision": SETTINGS.vision_model if mode == "live" else "disabled",
        },
    )
    errors = [] if mode == "live" or SETTINGS.demo_mode else [f"降级为演示模式：{reason}"]
    updates["audit_steps"] = steps.result()
    if errors:
        updates["errors"] = errors
    return updates


def node_retrieve_policy(state: GuardState) -> dict[str, Any]:
    started = time.perf_counter()
    query = _product_text(state["product"])
    try:
        hits = _retrieve(query, RETRIEVE_K_FIRST_PASS)
    except Exception as exc:
        return {
            "policy_hits": [],
            "errors": [f"政策检索失败：{exc}"],
            "audit_steps": StepWriter(state.get("audit_steps")).add("error", "retrieve_policy", {"query_preview": query[:160], "exception": str(exc)}).result(),
        }
    latency = int((time.perf_counter() - started) * 1000)
    merged = _merge_hits(state.get("policy_hits") or [], hits)
    merged, dropped = _scope_filter(state["product"], merged)
    excluded = _merge_scope_excluded(state.get("scope_excluded") or [], dropped)
    steps = StepWriter(state.get("audit_steps")).add(
        "retrieval",
        "retrieve_policy",
        {
            "pass": 1,
            "query_preview": query[:200],
            "hit_count": len(merged),
            "hits": [{"rule_id": h["rule_id"], "score": h["score"], "mode": h["mode"], "severity": h["severity"]} for h in merged],
            "scope_excluded": excluded,
        },
        latency,
    )
    return {"policy_hits": merged, "scope_excluded": excluded, "audit_steps": steps.result()}


def node_plan_tools(state: GuardState) -> dict[str, Any]:
    started = time.perf_counter()
    product = state["product"]

    if state["mode"] != "live":
        plan = _heuristic_plan(product)
        return {"tool_plan": plan, "audit_steps": StepWriter(state.get("audit_steps")).add("plan", "plan_tools", plan, int((time.perf_counter() - started) * 1000)).result()}

    prompt = prompts.PLANNER_PROMPT.format(
        tool_catalog=tools.TOOL_CATALOG,
        product_block=prompts.format_product_block(product),
        policy_brief="\n".join(f"- {h['rule_id']}（{h['severity']}）: {h['violation_type']}" for h in (state.get("policy_hits") or []))
        or "- （首轮未检索到条款）",
    )
    try:
        response = tools.get_reasoning_llm().invoke(
            [SystemMessage(content=prompts.PLANNER_SYSTEM), HumanMessage(content=prompt)]
        )
        raw = prompts.extract_json(tools.llm_text(response))
        requested = [str(x).strip() for x in (raw.get("tools") or [])]
        valid = {"image_text_extractor", "rule_matcher", "image_spec_probe"}
        chosen = [name for name in requested if name in valid]
        if not product.get("images"):
            # 硬护栏：没图不许调两个图片工具，模型偶尔会犯这个错
            chosen = [name for name in chosen if name not in IMAGE_TOOLS]
        plan = {
            "tools": chosen,
            "requested": requested,
            "reason": str(raw.get("reason", ""))[:300],
            "engine": SETTINGS.reasoning_model,
        }
        metrics = _merge_metrics(state.get("metrics"), tools.llm_usage(response), int((time.perf_counter() - started) * 1000))
    except Exception as exc:
        plan = {**_heuristic_plan(product), "reason": f"模型规划失败，回落规则化编排：{exc}", "engine": "heuristic-fallback", "requested": []}
        return {
            "tool_plan": plan,
            "errors": [f"工具规划降级：{exc}"],
            "audit_steps": StepWriter(state.get("audit_steps")).add("error", "plan_tools", plan).result(),
        }

    return {
        "tool_plan": plan,
        "metrics": metrics,
        "audit_steps": StepWriter(state.get("audit_steps")).add("plan", "plan_tools", plan, int((time.perf_counter() - started) * 1000)).result(),
    }


def _heuristic_plan(product: dict[str, Any]) -> dict[str, Any]:
    plan = ([*IMAGE_TOOLS, "rule_matcher"] if product.get("images") else ["rule_matcher"])
    return {
        "tools": plan,
        "requested": plan,
        "reason": "演示模式：按『有无图片』做确定性编排；图片取证缺失会在结论置信度里体现",
        "engine": "heuristic",
    }


def node_run_tools(state: GuardState) -> dict[str, Any]:
    """按规划顺序执行工具，并落实执行依赖：rule_matcher 消费 extractor 的产出。"""
    planned = [str(name) for name in (state.get("tool_plan") or {}).get("tools", [])]
    already = {str(rec.get("name")) for rec in (state.get("tool_records") or [])}

    extracted = list(state.get("extracted_texts") or [])
    matches = list(state.get("rule_matches") or [])
    records = list(state.get("tool_records") or [])
    metrics = dict(state.get("metrics") or {})
    errors: list[str] = []
    steps = StepWriter(state.get("audit_steps"))
    # 画面侧只认真实取证的逐字读数：image_spec_probe 的规格线索也并进了 extracted 供 rule_matcher
    # 词面命中，若拿整个 extracted 去对照，等于把本地推断当成"画面上印着的数字"。
    vision_texts: list[str] = []

    for name in planned:
        if name not in {"image_text_extractor", "rule_matcher", "image_spec_probe"} or name in already:
            continue
        started = time.perf_counter()
        args = (
            {"images": state["product"].get("images") or []}
            if name in IMAGE_TOOLS
            else {"extracted_text_count": len(extracted), "candidate_rule_ids": [h["rule_id"] for h in (state.get("policy_hits") or [])]}
        )
        steps.add("tool_call", "run_tools", {"tool": name, "args": _trim(args, 300)})

        try:
            if name == "image_text_extractor":
                result = tools.image_text_extractor_impl(state["product"].get("images") or [])
                vision_texts = [str(t) for t in (result.get("extracted_texts") or [])]
                extracted = extracted + vision_texts
            elif name == "image_spec_probe":
                result = tools.image_spec_probe_impl(state["product"].get("images") or [])
                # 规格线索也进取证文本，让 rule_matcher 能把 500px/72dpi 这类词面命中 R-IMG-007
                extracted = extracted + [str(f) for f in (result.get("flags") or [])]
            else:
                result = tools.rule_matcher_impl(
                    extracted_texts=extracted,
                    product_text=_product_text(state["product"]),
                    candidate_rule_ids=[h["rule_id"] for h in (state.get("policy_hits") or [])],
                )
                matches = list(result.get("matches") or [])
            latency = int((time.perf_counter() - started) * 1000)
            usage = result.get("usage") or {}
            metrics = _merge_metrics(metrics, usage or None, latency)
            brief = tool_brief(result)
            records.append({"name": name, "mode": result.get("mode"), "engine": result.get("engine", "local"), "latency_ms": latency, "summary": brief, "evidence": tool_evidence(result)})
            steps.add("tool_result", "run_tools", {"tool": name, "mode": result.get("mode"), "result": brief}, latency)
        except Exception as exc:
            latency = int((time.perf_counter() - started) * 1000)
            errors.append(f"工具 {name} 执行失败：{exc}")
            records.append({"name": name, "mode": "error", "engine": "-", "latency_ms": latency, "summary": {"exception": str(exc)}})
            steps.add("error", "run_tools", {"tool": name, "exception": str(exc)}, latency)

    # 申报值与画面读数的量化对照（纯本地，不调模型）：把"两边数字对不对得上"从模型的临场换算里
    # 拿走，产出带原文的甲档线索。它不进 rule_matcher 的输入——对照线索里写着 R-IMG-006，
    # 喂回去会让词面匹配自己命中自己引用的条款，命中数就不再是独立信号。
    if "spec_reconciler" not in already:
        try:
            spec_started = time.perf_counter()
            spec = spec_recon.reconcile_run(state.get("product") or {}, {"extracted_texts": vision_texts})
            spec_latency = int((time.perf_counter() - spec_started) * 1000)
            spec["latency_ms"] = spec_latency
            evidence = {k: v for k, v in spec.items() if k not in ("declared_facts", "observed_facts")}
            records.append({
                "name": "spec_reconciler", "mode": spec.get("mode"), "engine": spec.get("engine", "local"),
                "latency_ms": spec_latency, "summary": tool_brief(spec), "evidence": tool_evidence(evidence),
            })
            steps.add("tool_result", "run_tools",
                      {"tool": "spec_reconciler", "mode": spec.get("mode"), "result": tool_brief(spec)}, spec_latency)
        except Exception as exc:
            errors.append(f"工具 spec_reconciler 执行失败：{exc}")
            records.append({"name": "spec_reconciler", "mode": "error", "engine": "-", "latency_ms": 0,
                            "summary": {"exception": str(exc)}})
            steps.add("error", "run_tools", {"tool": "spec_reconciler", "exception": str(exc)}, 0)

    updates: dict[str, Any] = {
        "tool_records": records,
        "extracted_texts": extracted,
        "rule_matches": matches,
        "metrics": metrics,
        "audit_steps": steps.result(),
    }
    if errors:
        updates["errors"] = errors
    return updates


def node_refine_policy(state: GuardState) -> dict[str, Any]:
    texts = state.get("extracted_texts") or []
    matches = state.get("rule_matches") or []
    if not texts and not matches:
        return {"audit_steps": StepWriter(state.get("audit_steps")).add("retrieval", "refine_policy", {"skipped": True, "reason": "无提取文字且无规则命中，无需二次检索"}).result()}

    started = time.perf_counter()
    hits: list[dict[str, Any]] = []
    errors: list[str] = []
    if texts:
        query = _product_text(state["product"]) + "\n" + "\n".join(texts[:20])
        try:
            hits = _retrieve(query, MAX_POLICY_HITS)
        except Exception as exc:
            errors.append(f"二次检索失败（保留首轮结果）：{exc}")
    merged = _merge_hits(state.get("policy_hits") or [], hits)
    merged = _merge_hits(merged, _clause_hits_from_matches(merged, matches))
    merged, dropped = _scope_filter(state["product"], merged)
    excluded = _merge_scope_excluded(state.get("scope_excluded") or [], dropped)
    latency = int((time.perf_counter() - started) * 1000)

    steps = StepWriter(state.get("audit_steps")).add(
        "retrieval",
        "refine_policy",
        {
            "pass": 2,
            "injected_text_count": len(texts),
            "added_by_matcher": sorted({m["rule_id"] for m in matches} - {h["rule_id"] for h in (state.get("policy_hits") or [])}),
            "hit_count": len(merged),
            "hits": [{"rule_id": h["rule_id"], "score": h["score"], "mode": h["mode"]} for h in merged],
            "scope_excluded": excluded,
        },
        latency,
    )
    updates: dict[str, Any] = {"policy_hits": merged, "scope_excluded": excluded, "audit_steps": steps.result()}
    if errors:
        updates["errors"] = errors
    return updates


def node_reason(state: GuardState) -> dict[str, Any]:
    started = time.perf_counter()
    policy_block = _policy_block(state.get("policy_hits") or [])
    excluded = state.get("scope_excluded") or []
    if excluded:
        # 排除项必须写进提示词：只从候选里删掉，模型会当成"缺证据"往 review 推；
        # 明确告诉它这些条款不适用、且不得以无法核验为由下调，才是收口。
        policy_block += (
            "\n\n【适用范围已排除】以下条款对本次提交不适用，禁止引用，"
            "也不得以其「无法核验」为由下调结论：\n"
            + "\n".join(f"- {e['rule_id']}（{e['name']}）：{e['reason']}" for e in excluded)
        )
    observation_block = _observation_block(state)

    if state["mode"] != "live":
        raw = _demo_verdict(state)
        steps = StepWriter(state.get("audit_steps")).add(
            "llm_call",
            "reason",
            {"engine": "local-rule-fallback", "note": "演示模式：未经大模型推理，由本地条款命中生成，仅用于联调，不可作为合规结论", "observation_chars": len(observation_block)},
            int((time.perf_counter() - started) * 1000),
        )
        return {"verdict": raw, "llm_failed": False, "metrics": _merge_metrics(state.get("metrics"), None, int((time.perf_counter() - started) * 1000)), "audit_steps": steps.result()}

    prompt = prompts.REVIEW_PROMPT.format(
        product_block=prompts.format_product_block(state["product"]),
        policy_block=policy_block,
        observation_block=observation_block,
        output_contract=prompts.contract_reminder(),
    )
    messages = [SystemMessage(content=prompts.SYSTEM_PROMPT), HumanMessage(content=prompt)]
    if state.get("fix_prompt"):
        # 把上一次输出原样带回，模型才知道要改的是自己那段 JSON 而不是重新推理一遍
        messages.append(AIMessage(content=json.dumps(state.get("verdict") or {}, ensure_ascii=False)))
        messages.append(HumanMessage(content=state["fix_prompt"]))

    try:
        response = tools.get_reasoning_llm().invoke(messages)
        text = tools.llm_text(response)
        raw = prompts.extract_json(text)
    except Exception as exc:
        latency = int((time.perf_counter() - started) * 1000)
        return {
            "verdict": {},
            "llm_failed": True,
            "problems": [f"模型调用或 JSON 解析失败：{exc}"],
            "errors": [f"审核推理异常：{exc}"],
            "audit_steps": StepWriter(state.get("audit_steps")).add("error", "reason", {"exception": str(exc), "retry": state.get("retries", 0)}, latency).result(),
        }

    latency = int((time.perf_counter() - started) * 1000)
    steps = StepWriter(state.get("audit_steps")).add(
        "llm_call",
        "reason",
        {
            "engine": SETTINGS.reasoning_model,
            "prompt_chars": len(prompt),
            "observation_chars": len(observation_block),
            "policy_block_chars": len(policy_block),
            "output_chars": len(text),
            "usage": tools.llm_usage(response),
            "retry": state.get("retries", 0),
            "raw_preview": _trim(text, 500),
        },
        latency,
    )
    return {"verdict": raw, "llm_failed": False, "metrics": _merge_metrics(state.get("metrics"), tools.llm_usage(response), latency), "audit_steps": steps.result()}


def _policy_block(hits: list[dict[str, Any]]) -> str:
    from rag.retriever import RuleHit, format_rules_for_prompt

    rebuilt = [
        RuleHit(
            rule_id=h["rule_id"],
            name=h.get("name", ""),
            violation_type=h.get("violation_type", ""),
            severity=h.get("severity", "medium"),
            text=h.get("text", ""),
            score=float(h.get("score", 0) or 0),
            mode=h.get("mode", "semantic"),
        )
        for h in hits
    ]
    return format_rules_for_prompt(rebuilt)


def node_validate_json(state: GuardState) -> dict[str, Any]:
    allowed_ids = [h["rule_id"] for h in (state.get("policy_hits") or [])]
    raw = state.get("verdict") or {}
    retries = int(state.get("retries", 0))
    steps = StepWriter(state.get("audit_steps"))

    if not raw:
        problems = state.get("problems") or ["模型未产出结论"]
        if state.get("llm_failed") and retries < MAX_JSON_RETRIES:
            # 调用本身失败时也要重试，但重试的是"重新推理"而不是"改 JSON"
            return {
                "retries": retries + 1,
                "problems": problems,
                "fix_prompt": "上一次调用失败，请重新完成四段式推理并输出合法 JSON。",
                "llm_failed": False,
                "audit_steps": steps.add("validation", "validate_json", {"ok": False, "fatal": True, "problems": problems, "action": "重新推理"}).result(),
            }
        fallback = _failure_verdict(state, problems)
        steps.add("validation", "validate_json", {"ok": False, "fatal": True, "problems": problems, "action": "引擎不可用，结论锁定为 review 并要求人工复核"})
        return {"verdict": fallback, "problems": problems, "fix_prompt": "", "audit_steps": steps.result()}

    normalized, problems = prompts.normalize_verdict(raw, allowed_ids)
    if raw.get("_demo"):
        normalized["_demo"] = True

    if problems and retries < MAX_JSON_RETRIES:
        fix_prompt = prompts.build_retry_prompt(problems, allowed_ids)
        return {
            "verdict": normalized,
            "retries": retries + 1,
            "problems": problems,
            "fix_prompt": fix_prompt,
            "audit_steps": steps.add(
                "validation",
                "validate_json",
                {
                    "ok": False,
                    "problems": problems,
                    "retry": retries + 1,
                    "action": "带具体错误回环，要求仅修正格式/引用后重新输出",
                    "feedback_excerpt": fix_prompt[:260],
                },
            ).result(),
        }

    ok = not problems
    coerced: list[str] = []
    if not ok:
        # 重试耗尽仍不合契约：先做"可安全入库"收敛（非法枚举、幻觉引用一律清掉），
        # 再把结论锁成 review 并打标——绝不放行成 pass，也绝不让不存在的依据进审计日志。
        normalized, coerced = prompts.coerce_contract_safe(normalized, allowed_ids)
        normalized["verdict"] = "review"
        normalized["_contract_broken"] = True

    _verify_quotes(normalized, state.get("policy_hits") or [])
    steps.add(
        "validation",
        "validate_json",
        {
            "ok": ok,
            "cited_rule_ids": normalized.get("cited_rule_ids"),
            "quote_verified": [c["rule_id"] for c in normalized.get("cited_policy") or [] if c.get("quote_verified")],
            "residual_problems": problems,
            "coercions": coerced,
        },
    )
    updates: dict[str, Any] = {"verdict": normalized, "problems": problems, "fix_prompt": "", "audit_steps": steps.result()}
    if not ok:
        updates["errors"] = [f"JSON 契约重试 {retries} 次后仍不合规：{problems}", f"入库前收敛动作：{coerced}"]
    return updates


def _verify_quotes(verdict: dict[str, Any], hits: list[dict[str, Any]]) -> None:
    """引用原文逐字校验：只标注 verified，不否决结论。

    模型常把条款原文轻度转述后引用，直接判失败会引发无意义回环；但审计必须看得见
    "这条引用是逐字摘录还是近似转述"，人工复核时这就是优先抽查项。
    """
    by_id = {h["rule_id"]: h.get("text", "") for h in hits}
    for cited in verdict.get("cited_policy") or []:
        source = by_id.get(str(cited.get("rule_id", "")).upper(), "")
        quote = str(cited.get("quote", ""))
        verified = bool(source and quote and _norm_ws(quote) in _norm_ws(source))
        cited["quote_verified"] = verified
        cited["quote_source"] = "retrieved_clause" if verified else ("not_in_retrieved_clause" if source else "unknown_rule_id")


def _failure_verdict(state: GuardState, problems: list[str]) -> dict[str, Any]:
    """引擎不可用时的保守兜底：不判 pass、不判 reject，只判 review 并说明原因。"""
    hits = state.get("policy_hits") or []
    return {
        "is_violation": False,
        "verdict": "review",
        "risk_domain": "无",
        "violation_type": "未能完成判定",
        "confidence": 0.0,
        "severity": "medium",
        "cited_policy": [{"rule_id": h["rule_id"], "quote": "", "quote_verified": False} for h in hits[:2]],
        "cited_rule_ids": [h["rule_id"] for h in hits[:2]],
        "evidence": [],
        "reasoning": {
            "policy": "已完成条款检索，但未取得模型推理结论。",
            "guidance": "证据链不完整时平台审核应转人工，不允许自动放行。",
            "violation": "无（本次判定未完成）。",
            "exception": f"推理或工具链路异常：{problems}",
        },
        "suggested_fix": "检查 DEEPSEEK_API_KEY 可用性与网络连通后重跑；如持续失败请人工复核。",
        "_engine_failed": True,
    }


def _demo_verdict(state: GuardState) -> dict[str, Any]:
    """本地推断版结论（演示模式）。

    刻意保守：演示模式没有多模态取证，证据链天然不完整，因此
    (a) 置信度封顶 0.45，(b) 不产出 reject，最高只到 review。
    否则演示模式会给出一条看起来很有底气的驳回结论，这正是合规场景最不该出现的假信号。
    """
    hits = state.get("policy_hits") or []
    matches = state.get("rule_matches") or []
    has_image_gap = bool(state["product"].get("images")) and not (state.get("extracted_texts") or [])

    picked = [
        {
            "rule_id": m["rule_id"],
            "name": m.get("name", ""),
            "severity": m.get("severity", "medium"),
            "clause_text": m.get("clause_text", ""),
            "violation_type": m.get("violation_type", ""),
            "basis": m.get("match_basis", "literal"),
            "phrases": m.get("matched_phrases") or [],
        }
        for m in matches[:2]
    ] or [
        {
            "rule_id": h["rule_id"],
            "name": h.get("name", ""),
            "severity": h.get("severity", "medium"),
            "clause_text": h.get("text", ""),
            "violation_type": h.get("violation_type", ""),
            "basis": "semantic",
            "phrases": [],
        }
        for h in hits[:1]
    ]
    strong = [p for p in picked if p["basis"].startswith("literal") and p["phrases"]]
    high = any(p["severity"] == "high" for p in strong)

    if not picked:
        verdict, severity, confidence = "pass", "low", 0.25
    elif high and not has_image_gap:
        verdict, severity, confidence = "review", "high", 0.45
    elif high:
        verdict, severity, confidence = "review", "high", 0.35
    elif strong:
        verdict, severity, confidence = "review", strong[0]["severity"], 0.4
    else:
        verdict, severity, confidence = "review", picked[0]["severity"], 0.3

    risk_domain = "无"
    if verdict != "pass" and picked:
        blob = picked[0]["violation_type"] + picked[0]["name"] + picked[0]["clause_text"]
        risk_domain = next((d for d in prompts.RISK_DOMAINS if d != "无" and d[:6] in blob), "平台规则与内容规范风险")

    cited = [
        {"rule_id": p["rule_id"], "quote": _trim_quote(p["clause_text"]), "quote_verified": False, "quote_source": "demo_excerpt"}
        for p in picked
    ]
    evidence = [
        f"本地匹配命中 {p['rule_id']}（依据 {p['basis']}，短语 {'、'.join(p['phrases'][:5]) or '无'}）"
        for p in picked
    ] if picked else ["本地关键词与语义检索均无命中"]
    if has_image_gap:
        evidence.append("商品含图片但演示模式未做图片取证，视觉证据链缺失")

    return {
        "is_violation": bool(picked) and verdict != "pass",
        "verdict": verdict,
        "risk_domain": risk_domain,
        "violation_type": (picked[0]["name"] if picked else "无违规"),
        "confidence": confidence,
        "severity": severity,
        "cited_policy": cited,
        "evidence": evidence,
        "reasoning": {
            "policy": "演示模式：仅依据本地规则库的字面/词面匹配结果，未调用任何大模型推理。",
            "guidance": "该模式只用于验证检索、工具编排与审计链路；结论上限为 review，必须转人工复核。",
            "violation": (
                "本地匹配命中条款 " + "、".join(f"{p['rule_id']}[{p['basis']}]" for p in picked)
                if picked
                else "本地规则库无命中（不代表合规，仅表示词面与语义均无信号）。"
            ),
            "exception": "无凭证环境不产出可信判定；"
            + ("图片取证缺失导致判定依据不完整。" if has_image_gap else "本次无图片输入，判定只覆盖文案维度。"),
        },
        "suggested_fix": "在 .env 配置两组真实 Key 并将 GUARD_DEMO_MODE 设为 false 后重跑，以获得真实模型判定。",
        "_demo": True,
    }


def _trim_quote(clause: str) -> str:
    lines = [ln for ln in (clause or "").splitlines() if ln.strip()]
    body = lines[1] if len(lines) > 1 else (lines[0] if lines else "")
    return body.strip()[:120]


def _observation_block(state: GuardState) -> str:
    """把工具产出渲染成审核 Prompt 里的证据块。"""
    lines: list[str] = []
    for rec in state.get("tool_records") or []:
        # evidence 是未整块截断的完整视图；老记录/异常路径没有它时退回日志摘要
        summary = rec.get("evidence") or rec.get("summary") or {}
        if rec["name"] == "spec_reconciler" and rec.get("mode") == "skipped":
            # 没做成对照就不占送审字节：这句"未对照"由上游 image_text_extractor 的状态说明
            continue
        lines.append(f"[{rec['name']}] mode={rec.get('mode')} engine={rec.get('engine')}")
        if rec["name"] == "image_text_extractor":
            texts = summary.get("extracted_texts") or []
            obs = summary.get("observations") or {}
            plain = str(summary.get("plain_observation") or "").strip()
            structured = bool(texts) or any(obs.get(k) for k in obs)
            if texts:
                lines.append("- 图中可见文字：" + "；".join(str(t) for t in texts[:12]))
            elif summary.get("mode") == "live" and not structured:
                lines.append("- 图中可见文字：（结构化字段为空，见下方原始取证）" if plain else "（本次调用未返回可读文字）")
            for key, label in (
                ("brand_or_logo_clues", "疑似品牌/Logo 线索"),
                ("font_or_material_clues", "疑似字体/素材线索"),
                ("ai_generation_artifacts", "疑似 AI 生成痕迹"),
                ("scene_facts", "主图场景事实"),
            ):
                items = obs.get(key) or []
                if items:
                    lines.append(f"- {label}：" + "；".join(str(x) for x in items[:8]))
            if plain:
                # 结构化失败时的兜底证据：让审核模型自己读这段描述，好过整张图当作没传
                lines.append(f"- 多模态原始取证文本（未按字段结构化，请自行引用其中事实）：\n{plain}")
            if summary.get("note"):
                lines.append(f"- 取证说明：{summary['note']}")
            if summary.get("images_failed"):
                lines.append(f"- 读取失败图片：{summary['images_failed']}")
        elif rec["name"] == "image_spec_probe":
            for one in (summary.get("specs") or [])[:6]:
                bg = one.get("background") or {}
                nm = one.get("name") or {}
                ratio = one.get("subject_bbox_ratio_pct") or {}
                lines.append(
                    f"- image[{one.get('index')}] {nm.get('ext', '?')} {one.get('width')}x{one.get('height')}px"
                    f"（最长边 {one.get('longest_side')}）｜mode={one.get('color_mode')}"
                    f"｜dpi={one.get('dpi')}｜格式={one.get('format')}｜帧数={one.get('frames')}"
                    f"{'（动画）' if one.get('animated') else ''}"
                    f"｜背景取样={bg.get('background_verdict')}(min {bg.get('min_channel_value')})"
                    f"｜主体占比估算=面积{ratio.get('area_pct')}%/长边填充{ratio.get('max_fill_pct')}%"
                    f"｜命名段={nm.get('segments')}"
                    f"｜EXIF={one.get('exif') or '无'}"
                    f"｜synthetic-performer 标签={one.get('synthetic_performer_label')}"
                )
            for flag in (summary.get("flags") or [])[:14]:
                lines.append(f"- 规格线索 {flag}")
            if summary.get("images_failed"):
                lines.append(f"- 规格读取失败：{summary['images_failed']}")
            if summary.get("note"):
                lines.append(f"- 规格取证说明：{summary['note']}")
        elif rec["name"] == "spec_reconciler":
            # 这条块存在的意义：把"申报数字 vs 画面印着的数字"写成模型可以直接抄的对照句，
            # 而不是让它自己去换算 cm/mm、120 颗/100 PCS——算错的冲突就成了不可复核的观感。
            for fl in (summary.get("flags") or [])[:8]:
                lines.append(f"- {fl}")
            if not (summary.get("flags") or summary.get("notes")):
                lines.append("- 申报侧与画面侧未发现可指认的量化冲突（下方同值项即全部可比对结果，无同值项即两侧无可比读数）。")
            for cmp in (summary.get("comparisons") or [])[:12]:
                rel = cmp.get("relation")
                if rel in ("conflict", "consistent"):
                    mark = "冲突" if rel == "conflict" else "同值"
                    lines.append(
                        f"- 对照[{cmp.get('cls_cn') or cmp.get('cls')}] {cmp.get('field')} 申报「{cmp.get('declared')}」"
                        f" vs 画面「{cmp.get('observed')}」→ {mark}"
                    )
            for note in (summary.get("notes") or [])[:4]:
                lines.append(f"- 对照留疑：{note}")
            if summary.get("note"):
                lines.append(f"- 对照说明：{summary['note']}")
        else:
            excluded_ids = {str(e.get("rule_id")).upper() for e in (state.get("scope_excluded") or [])}
            matches = summary.get("matches") or []
            hidden = sorted({str(m.get("rule_id", "")).upper() for m in matches} & excluded_ids)
            if hidden:
                # rule_matcher 只看词面，不知道本次提交有没有图；证据块里也得替它把不适用项压掉
                lines.append(f"- 另有 {len(hidden)} 条字面命中因适用范围不适用未列出：{'、'.join(hidden)}")
            matches = [m for m in matches if str(m.get("rule_id", "")).upper() not in excluded_ids]
            if matches:
                for m in matches[:6]:
                    phrases = "、".join(str(t) for t in (m.get("matched_phrases") or [])[:5])
                    basis = m.get("match_basis", "bigram")
                    detail = phrases if phrases else f"词面重叠度 {m.get('overlap_score', 0)}"
                    lines.append(f"- 命中 {m['rule_id']}（severity={m['severity']}｜依据 {basis}）{m['name']}｜匹配内容：{detail}")
                    cues = [str(c) for c in (m.get("exemption_cues") or [])[:5]]
                    if cues:
                        # 反向信号：商品文案里出现了条款的合规表述，可能落入豁免，不要一味往违规推
                        lines.append(f"  豁免线索：{('、'.join(cues))}")
                    if m.get("exemption"):
                        lines.append(f"  豁免情形：{str(m['exemption'])[:200]}")
            else:
                lines.append(
                    "- 适用的条款里没有字面命中。" if hidden else f"- 未命中任何条款。{summary.get('note', '')}"
                )
        lines.append("")
    return "\n".join(lines).strip() or "（本轮未调用任何工具，仅可依据标题、描述与 SKU 属性判定。）"


def node_finalize_audit(state: GuardState) -> dict[str, Any]:
    metrics = dict(state.get("metrics") or {})
    verdict = dict(state.get("verdict") or {})
    mode = state.get("mode", "demo")
    verdict.setdefault("engine", SETTINGS.reasoning_model if mode == "live" else "local-rule-fallback")
    verdict.setdefault("mode", mode)
    if state.get("errors"):
        verdict["_errors"] = list(state["errors"])

    run_id = state.get("run_id") or uuid.uuid4().hex[:16]
    product = state.get("product") or {}
    images = [str(r)[:80] for r in (product.get("images") or [])]
    snapshot = {k: str(v)[:4000] for k, v in product.items() if k != "images"}
    snapshot.update({"image_count": len(images), "image_refs": images})

    steps = StepWriter(state.get("audit_steps"))
    steps.add(
        "output",
        "finalize_audit",
        {
            "run_id": run_id,
            "verdict": verdict.get("verdict"),
            "severity": verdict.get("severity"),
            "confidence": verdict.get("confidence"),
            "cited_rule_ids": verdict.get("cited_rule_ids") or [c.get("rule_id") for c in (verdict.get("cited_policy") or [])],
            "tools_used": [rec["name"] for rec in (state.get("tool_records") or [])],
            "duration_ms": metrics.get("latency_ms", 0),
            "total_tokens": metrics.get("total_tokens", 0),
        },
    )

    run_record = {
        "run_id": run_id,
        "started_at": state.get("started_at") or now_iso(),
        "finished_at": now_iso(),
        "mode": mode,
        "status": "error" if state.get("errors") and verdict.get("_engine_failed") else "done",
        "product_snapshot": to_jsonable(snapshot),
        # snapshot 故意不含 images（文本字段各截 4000 字），复用键要按图片字节摘要，故单独带引用列表。
        "image_refs": to_jsonable([str(x) for x in ((state.get("product") or {}).get("images") or [])]),
        "models_used": to_jsonable(
            {
                "reasoning": SETTINGS.reasoning_model if mode == "live" else "local-rule-fallback",
                "vision": SETTINGS.vision_model if mode == "live" else "disabled",
                "embedding": SETTINGS.embedding_model if mode == "live" else "keyword-fallback",
            }
        ),
        "tools_used": to_jsonable([rec["name"] for rec in (state.get("tool_records") or [])]),
        "cited_rule_ids": to_jsonable(verdict.get("cited_rule_ids") or [c.get("rule_id") for c in (verdict.get("cited_policy") or [])]),
        "verdict": verdict.get("verdict", "review"),
        "severity": verdict.get("severity", "medium"),
        "confidence": float(verdict.get("confidence", 0.0) or 0.0),
        "result_json": to_jsonable(verdict),
        "llm_calls": metrics.get("llm_calls", 0),
        "json_retries": int(state.get("retries", 0) or 0),
        "input_tokens": metrics.get("input_tokens", 0),
        "output_tokens": metrics.get("output_tokens", 0),
        "total_tokens": metrics.get("total_tokens", 0),
        "duration_ms": metrics.get("latency_ms", 0),
        "errors": to_jsonable(state.get("errors") or []),
    }
    # 注意：audit_steps 带 operator.add 归并器，节点只能返回增量，
    # 返回完整列表会让审计步骤在库里成倍重复。
    return {"verdict": verdict, "run_record": run_record, "audit_steps": steps.result(), "metrics": metrics}


# ==============================================================================
# 5. 图装配
# ==============================================================================


def route_after_plan(state: GuardState) -> str:
    return "run_tools" if (state.get("tool_plan") or {}).get("tools") else "reason"


def route_after_validate(state: GuardState) -> str:
    return "reason" if (state.get("problems") and state.get("fix_prompt")) else "finalize_audit"


@lru_cache(maxsize=1)
def build_graph() -> Any:
    # 必须在 langchain 全家导入完成之后再注册，否则 langchain_core 导入时把自己那条
    # always 过滤器插到警告链首位，本项目的 ignore 就被压到后面失效了。
    try:
        from langchain_core._api.deprecation import LangChainPendingDeprecationWarning

        warnings.filterwarnings(
            "ignore", category=LangChainPendingDeprecationWarning, message=r".*allowed_objects.*"
        )
    except Exception:
        warnings.filterwarnings("ignore", message=r".*allowed_objects.*")

    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(GuardState)
    for name, fn in (
        ("load_product", node_load_product),
        ("retrieve_policy", node_retrieve_policy),
        ("plan_tools", node_plan_tools),
        ("run_tools", node_run_tools),
        ("refine_policy", node_refine_policy),
        ("reason", node_reason),
        ("validate_json", node_validate_json),
        ("finalize_audit", node_finalize_audit),
    ):
        graph.add_node(name, fn)

    graph.add_edge(START, "load_product")
    graph.add_edge("load_product", "retrieve_policy")
    graph.add_edge("retrieve_policy", "plan_tools")
    graph.add_conditional_edges("plan_tools", route_after_plan, {"run_tools": "run_tools", "reason": "reason"})
    graph.add_edge("run_tools", "refine_policy")
    graph.add_edge("refine_policy", "reason")
    graph.add_edge("reason", "validate_json")
    graph.add_conditional_edges("validate_json", route_after_validate, {"reason": "reason", "finalize_audit": "finalize_audit"})
    graph.add_edge("finalize_audit", END)
    return graph.compile()


# ==============================================================================
# 6. 对外入口
# ==============================================================================


@dataclass
class AuditResult:
    run_id: str
    mode: str
    verdict: dict[str, Any]
    policy_hits: list[dict[str, Any]]
    tool_records: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    run_record: dict[str, Any]
    metrics: dict[str, Any]
    errors: list[str] = field(default_factory=list)
    # 提交前置校验层的判定。blocked=True 时链路根本没跑，verdict 是空的，不是"没判出来"。
    intake: dict[str, Any] = field(default_factory=dict)
    pipeline_version: str = PIPELINE_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "verdict": self.verdict,
            "policy_hits": self.policy_hits,
            "tool_records": self.tool_records,
            "steps": self.steps,
            "run_record": self.run_record,
            "metrics": self.metrics,
            "errors": self.errors,
            "intake": self.intake,
            "pipeline_version": self.pipeline_version,
        }


def run_audit(
    product: dict[str, Any],
    audit_sink: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None = None,
    max_iterations: int = 32,
    allow_reuse: bool | None = None,
    trace: dict[str, Any] | None = None,
) -> AuditResult:
    """审核一个商品，返回结构化结论与完整审计步骤。

    audit_sink(run_record, step_records)：第四步 db/database.py 在此落库。
    max_iterations：LangGraph 递归上限，覆盖"校验回环 2 次"的最坏路径（约 14 个超步）。
    allow_reuse：这一次是否允许查键短路。None＝跟随 `GUARD_REUSE_ENABLED`（默认关），
    False＝硬关闭（评测跑批用 `--no-cache` 传进来），True＝显式允许，能否命中由
    `agent/cache_key.py:reuse_candidate` 的准入条件决定。命中时不进图、不调模型，
    写一行 `mode="reused"`＋`reused_from` 的留痕记录。
    trace：留痕用的来源标注 `{"source": "ui|batch|cli", "case_id": ...}`。只进退回流水，
    不参与任何判定输入；不传则来源记为 `unspecified`。

    提交前置校验（Layer-0）在图之前：材料不全的商品拿到一个看起来完整的结论，比退回补材料
    更糟，所以这一层不给它进 `build_graph()` 的机会——被拦提交零 API 调用、不产生 verdict。
    它同样不写 `audit_runs`（该表 verdict 是 NOT NULL 枚举，写进去等于伪造一个合规结论），
    而是经同一个 sink 转交 `db.save_block` 落进 `intake_blocks`：成因码、商品摘要、时间戳、
    链路版本都在，唯独没有结论。读数见 `python -m agent.block_report`。
    """
    intake = check_intake(product or {})
    if intake["blocked"]:
        reasons = "、".join(intake["reasons"])
        at = now_iso()
        refs = [str(x) for x in ((product or {}).get("images") or []) if str(x).strip()]
        # 快照形状与 node_finalize_audit 一致（文本字段各截 4000 字、图片只留引用列表），
        # 两张表才算得出同一套版本与摘要字段；form 补进快照是因为被拦的提交没进图，
        # 事后复原"当次按哪种形态拦的"只能靠这一格。
        snapshot = {k: str(v)[:4000] for k, v in (product or {}).items() if k != "images"}
        snapshot["form"] = intake["form"]
        snapshot.update({"image_count": len(refs), "image_refs": refs})
        block_record = {
            "status": "intake_blocked",
            "block_id": uuid.uuid4().hex[:16],
            "at": at,
            "started_at": at,
            "mode": resolve_mode()[0],
            "source": str((trace or {}).get("source") or "unspecified"),
            "case_id": str((trace or {}).get("case_id") or ""),
            "intake": to_jsonable(intake),
            "product_snapshot": to_jsonable(snapshot),
            "image_refs": to_jsonable(refs),
            "pipeline_version": PIPELINE_VERSION,
            "return_text": "；".join(REASON_TEXT[r] for r in intake["reasons"] if r in REASON_TEXT),
            "errors": [f"intake_blocked:{reasons}"],
        }
        if audit_sink is not None:
            audit_sink(block_record, [])
        return AuditResult(
            run_id="",
            mode="intake-blocked",
            verdict={},
            policy_hits=[],
            tool_records=[],
            steps=[],
            run_record=block_record,
            metrics={},
            errors=[f"intake_blocked:{reasons}"],
            intake=intake,
        )

    # 查键短路的接缝（默认关）。`allow_reuse=False` 是跑批端的硬覆盖，环境变量说了不算；
    # 关掉时连键都不算，零额外开销。命中与否由 `agent/cache_key.reuse_candidate` 一处决定：
    # 它只认同一条复用键下的 live／done／真调用过模型／无致命报错／非复用行，且优先人审改判那条。
    reuse = reuse_allowed(allow_reuse)
    reuse_check: dict[str, Any] = {"allowed": reuse, "consulted": False, "hit": False, "key": ""}
    if reuse:
        refs = [str(x) for x in ((product or {}).get("images") or []) if str(x).strip()]
        key = content_key(product or {}, refs)
        hit = reuse_candidate(key)
        reuse_check = {"allowed": True, "consulted": True, "hit": hit is not None, "key": key,
                       "reused_from": str((hit or {}).get("run_id") or ""),
                       "from_pipeline_version": str((hit or {}).get("pipeline_version") or ""),
                       "human_override": bool((hit or {}).get("overridden"))}
        if hit is not None:
            # 命中写一行 `mode="reused"` 的留痕：`reused_from` 指回真审那条，成本列全 0。
            # 于是"真审过的"与"复用回来的"在库里分得开（`aggregate` 的成本与分布只算非 reused 行，
            # 复用条数单独一格），步骤不抄——历史 run 的 audit_steps 还在库里，重复写只会灌水。
            at = now_iso()
            snapshot = {k: str(v)[:4000] for k, v in (product or {}).items() if k != "images"}
            snapshot.update({"image_count": len(refs), "image_refs": [r[:80] for r in refs]})
            verdict = dict(hit.get("verdict") or {})
            reuse_record = {
                "run_id": uuid.uuid4().hex[:16],
                "started_at": at,
                "finished_at": at,
                "mode": "reused",
                "status": "done",
                "verdict": verdict.get("verdict", "review"),
                "severity": verdict.get("severity", "medium"),
                "confidence": float(verdict.get("confidence", 0.0) or 0.0),
                "cited_rule_ids": to_jsonable(verdict.get("cited_rule_ids")
                                              or [c.get("rule_id") for c in (verdict.get("cited_policy") or [])]),
                "tools_used": [],
                "models_used": {"reasoning": "reused-from-history", "vision": "disabled", "embedding": "not-called"},
                "product_snapshot": to_jsonable(snapshot),
                "image_refs": to_jsonable(refs),
                "result_json": to_jsonable(verdict),
                "errors": [],
                "llm_calls": 0, "json_retries": 0, "input_tokens": 0, "output_tokens": 0,
                "total_tokens": 0, "duration_ms": 0,
                "reused_from": str(hit.get("run_id") or ""),
                "pipeline_version": PIPELINE_VERSION,
                "intake": intake,
                "reuse_check": reuse_check,
            }
            if audit_sink is not None:
                audit_sink(reuse_record, [])
            return AuditResult(
                run_id=reuse_record["run_id"],
                mode="reused",
                verdict=verdict,
                policy_hits=hit.get("policy_hits") or [],
                tool_records=[],
                steps=hit.get("steps") or [],
                run_record=reuse_record,
                metrics={},
                errors=[],
                intake=intake,
            )

    initial: GuardState = {"product": dict(product or {}), "audit_steps": [], "errors": []}
    final_state = build_graph().invoke(initial, {"recursion_limit": max_iterations})

    run_record = final_state.get("run_record") or {}
    run_record["intake"] = intake                      # 放行也要留下清单核验结果
    run_record["reuse_check"] = reuse_check            # 这一次有没有被允许复用、有没有查过键
    run_record.setdefault("pipeline_version", PIPELINE_VERSION)
    step_records = [{**s, "run_id": s.get("run_id") or run_record.get("run_id", "")} for s in (final_state.get("audit_steps") or [])]
    if audit_sink is not None:
        audit_sink(run_record, step_records)

    return AuditResult(
        run_id=run_record.get("run_id", ""),
        mode=final_state.get("mode", "demo"),
        verdict=final_state.get("verdict") or {},
        policy_hits=final_state.get("policy_hits") or [],
        tool_records=final_state.get("tool_records") or [],
        steps=step_records,
        run_record=run_record,
        metrics=final_state.get("metrics") or {},
        errors=final_state.get("errors") or [],
        intake=intake,
    )


def graph_info() -> dict[str, Any]:
    """给 UI 与自检看的图结构描述。"""
    return {
        "pipeline_version": PIPELINE_VERSION,
        "entry_gate": "agent.intake_gate.check_intake（图之前；被拦提交不进链路、零 API，"
                      "经同一 sink 转交 db.save_block 落 intake_blocks，不写 audit_runs）",
        "reuse_gate": "agent.cache_key.reuse_allowed（图之前、入口闸门之后；默认关，--no-cache 硬关闭）"
                      " → 命中判据 agent.cache_key.reuse_candidate（键相等 ∧ live ∧ done ∧ 真调用 ∧ 无致命报错"
                      " ∧ 非复用行，人审改判优先）；命中不进图，写一行 mode=reused＋reused_from",
        "nodes": ["load_product", "retrieve_policy", "plan_tools", "run_tools", "refine_policy", "reason", "validate_json", "finalize_audit"],
        "conditional_edges": {
            "plan_tools": {"run_tools": "有工具规划", "reason": "无工具（纯文案即可判定）"},
            "validate_json": {"reason": "契约不合且未超重试上限", "finalize_audit": "契约通过或重试耗尽"},
        },
        "event_types": list(EVENT_TYPES),
        "max_json_retries": MAX_JSON_RETRIES,
        "max_policy_hits": MAX_POLICY_HITS,
    }


# ==============================================================================
# 5.5 案例库：data/cases.jsonl 是演示模板与评估集的唯一来源
# ==============================================================================
# 一行一条 JSON。字段约定（写错就在导入期报错，不留到跑批时才炸）：
#   case_id / kind(violation|exemption|boundary|noise|gap) / usage(demo|eval)
#   layer(L1|L2|L3) / rule(主考条款) / tier(A|B|C 证据档位) / injection(注入项说明)
#   product(送进 run_audit 的商品字段) / expected(期望结论，gap 行为 null)
# product.images 里写相对项目根的路径（samples/IM6-V1.png）或公网 URL，
# 由 _resolve_images 拼成绝对路径，因此无论从哪个目录启动 Streamlit 都能读到图。

PRODUCT_FIELDS = ("title", "category", "marketplace", "origin", "attributes", "description", "images")
CASE_KINDS = ("violation", "exemption", "boundary", "noise", "gap")
CASE_USAGES = ("demo", "eval")
_URL_PREFIX_RE = re.compile(r"^https?://", re.I)


def _resolve_images(images: Any, case_id: str) -> list[str]:
    """把案例里的图片引用换成可打开的绝对路径；URL 原样保留。

    这里不校验文件是否存在：N3 这类噪声案例就是要喂一个不存在的路径，
    看链路会不会诚实地把取证失败记成 error 并转人工，而不是凭空想象画面。
    """
    resolved: list[str] = []
    for raw in images or []:
        ref = str(raw).strip()
        if not ref:
            continue
        if _URL_PREFIX_RE.match(ref):
            resolved.append(ref)
        elif ref.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", ref):
            resolved.append(ref.replace("\\", "/"))
        else:
            resolved.append((PROJECT_ROOT / ref).as_posix())
    return resolved


@lru_cache(maxsize=4)
def _read_cases_cached(cases_path: str, mtime_ns: int) -> tuple[dict[str, Any], ...]:
    """按 (路径, mtime) 缓存：改完案例文件不必重启进程即可生效，读一次也只解一次 JSON。"""
    path = Path(cases_path)
    out: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"案例库 {path.name} 第 {lineno} 行不是合法 JSON：{exc}") from exc
        case_id = str(case.get("case_id") or "").strip()
        if not case_id:
            raise ValueError(f"案例库 {path.name} 第 {lineno} 行缺 case_id")
        if case_id in seen:
            raise ValueError(f"case_id 重复：{case_id}（第 {seen[case_id]} 行与第 {lineno} 行）")
        seen[case_id] = lineno
        if case.get("kind") not in CASE_KINDS:
            raise ValueError(f"{case_id} 的 kind={case.get('kind')!r} 不在 {CASE_KINDS}")
        if case.get("usage") not in CASE_USAGES:
            raise ValueError(f"{case_id} 的 usage={case.get('usage')!r} 不在 {CASE_USAGES}")

        product = case.get("product")
        expected = case.get("expected")
        if case["kind"] == "gap":
            if product is not None or expected is not None:
                raise ValueError(f"{case_id} 是 gap 行，product 与 expected 必须为 null")
        else:
            if not isinstance(product, dict) or not isinstance(expected, dict):
                raise ValueError(f"{case_id} 需要同时给出 product 与 expected（只有 gap 行可以省略）")
            missing = [k for k in PRODUCT_FIELDS if k not in product]
            if missing:
                raise ValueError(f"{case_id} 的 product 缺字段 {missing}")
            for key in PRODUCT_FIELDS[:-1]:
                product[key] = str(product.get(key) or "")
            product["images"] = _resolve_images(product.get("images"), case_id)
            if expected.get("verdict") not in prompts.VERDICTS:
                raise ValueError(f"{case_id} 的 expected.verdict={expected.get('verdict')!r} 不在契约枚举里")
        out.append(case)
    return tuple(out)


def load_cases(usage: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
    """读案例库，可按 usage / kind 过滤。gap 行保留，评估报告要靠它写覆盖率。"""
    path = SETTINGS.cases_path
    if not path.exists():
        raise FileNotFoundError(f"案例库缺失：{path}（应由 data/cases.jsonl 提供）")
    cases = list(_read_cases_cached(path.as_posix(), path.stat().st_mtime_ns))
    if usage is not None:
        cases = [c for c in cases if c.get("usage") == usage]
    if kind is not None:
        cases = [c for c in cases if c.get("kind") == kind]
    return cases


def get_case(case_id: str) -> dict[str, Any]:
    for case in load_cases():
        if case.get("case_id") == case_id:
            return case
    raise KeyError(f"案例不存在：{case_id}。用 --list-cases 查看全部 case_id。")


def case_product(case_id: str) -> dict[str, Any]:
    """取某条案例的商品字段，可直接交给 run_audit。gap 行没有商品输入。"""
    case = get_case(case_id)
    if not case.get("product"):
        raise ValueError(f"{case_id} 是不覆盖/不可构造的缺口行，没有可运行的商品输入")
    return json.loads(json.dumps(case["product"], ensure_ascii=False))  # 深拷贝，跑批不污染缓存


def case_expected(case_id: str) -> dict[str, Any] | None:
    return get_case(case_id).get("expected")


def demo_cases() -> list[dict[str, Any]]:
    """UI 下拉只列这几条：字段齐、结论一眼能讲清，其余案例走 CLI 与跑批。"""
    return load_cases(usage="demo")


def _probe_vision() -> None:
    """诊断 DashScope 多模态链路：区分"Key/域名不对"与"该模型未开通"。

    用 32x32 纯色小图，单次调用几个 token，成本可忽略；不上传用户的真实商品图。
    """
    import base64
    import io

    from openai import OpenAI

    tiny = ""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (255, 255, 255)).save(buf, format="PNG")
        tiny = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:
        print(f"[warn] 生成测试小图失败，将只做文本探测：{exc}")

    combos = [
        ("文本基线 qwen-plus / 当前域名", SETTINGS.dashscope_base_url, "qwen-plus", False),
        ("qwen-vl-plus / 当前域名", SETTINGS.dashscope_base_url, "qwen-vl-plus", True),
        ("qwen-vl-max / 当前域名", SETTINGS.dashscope_base_url, "qwen-vl-max", True),
        ("qwen3-vl-plus / 当前域名", SETTINGS.dashscope_base_url, "qwen3-vl-plus", True),
    ]
    seen = {c[2] for c in combos}
    if SETTINGS.vision_model not in seen:
        combos.append(
            (f"{SETTINGS.vision_model} / 当前配置", SETTINGS.dashscope_base_url, SETTINGS.vision_model, True)
        )
    if not SETTINGS.dashscope_base_url.startswith("https://dashscope-intl"):
        combos.append(
            ("qwen-vl-plus / 国际站域名", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen-vl-plus", True)
        )

    print(f"base_url(当前)={SETTINGS.dashscope_base_url}")
    print(f"vision_model(当前)={SETTINGS.vision_model} | key 前缀={SETTINGS.dashscope_api_key[:6]}...\n")
    text_ok = False
    vision_ok: list[str] = []
    for label, base, model, use_image in combos:
        if use_image and not tiny:
            continue
        content: list[dict[str, Any]] = [{"type": "text", "text": "只回答两个字：收到"}]
        if use_image:
            content.append({"type": "image_url", "image_url": {"url": tiny}})
        try:
            client = OpenAI(api_key=SETTINGS.dashscope_api_key, base_url=base, timeout=45, max_retries=0)
            resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": content}], max_tokens=16)
            print(f"[OK]   {label:<34} -> {str(resp.choices[0].message.content)[:24]!r}")
            if not use_image:
                text_ok = True
            elif base == SETTINGS.dashscope_base_url:
                vision_ok.append(model)
        except Exception as exc:
            print(f"[FAIL] {label:<34} -> {type(exc).__name__}: {str(exc)[:150]}")

    print("\n判读：")
    if not text_ok:
        print("  文本基线也 FAIL => Key 或 DASHSCOPE_BASE_URL 不对（国际站 Key 要用 dashscope-intl 域名）。")
    elif not vision_ok:
        print("  文本通、VL 全 FAIL => 该业务空间未开通任何视觉模型，去百炼控制台开通后再试。")
    else:
        print(f"  可用的视觉模型：{', '.join(vision_ok)}")
        if SETTINGS.vision_model in vision_ok:
            print(f"  当前 LLM_VISION_MODEL={SETTINGS.vision_model} 可用，无需改动。")
        else:
            print(f"  当前 LLM_VISION_MODEL={SETTINGS.vision_model} 不可用 => 在 .env 改这一行：LLM_VISION_MODEL={vision_ok[0]}")
            print("  （404 model_not_found 多为模型名/权限问题，不必改代码；改 .env 后重跑即可）")


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="GUARD-Agent Agent 自检（不经 UI 直接跑审核链路）")
    parser.add_argument("--case", default=None, help="data/cases.jsonl 里的 case_id，例如 IP-V1 / IM6-V1")
    parser.add_argument("--list-cases", action="store_true", help="列出案例库（case_id / kind / usage / 期望结论）后退出")
    parser.add_argument("--image", action="append", default=[], help="追加图片引用（本地路径或公网URL），可多次")
    parser.add_argument("--demo", action="store_true", help="强制演示模式（等价于 GUARD_DEMO_MODE=true）")
    parser.add_argument("--full", action="store_true", help="打印完整审计步骤")
    parser.add_argument("--probe-vision", action="store_true", help="诊断 DashScope 多模态模型可用性（低成本）")
    parser.add_argument("--no-cache", action="store_true", help="本次提交禁止查键短路（等价 allow_reuse=False）")
    args = parser.parse_args()

    if args.list_cases:
        cases = load_cases()
        runnable = [c for c in cases if c["kind"] != "gap"]
        print(f"案例库 {SETTINGS.cases_path}：共 {len(cases)} 行，可跑 {len(runnable)} 条，缺口 {len(cases) - len(runnable)} 条")
        for c in cases:
            exp = c.get("expected") or {}
            print(
                f"  {c['case_id']:<12} {c['kind']:<10} {c['usage']:<5} 档{c.get('tier', '-'):<2} "
                f"{c.get('rule', '-'):<12} 期望={exp.get('verdict', 'n/a')}/{exp.get('severity', '-')}"
            )
        return

    if args.probe_vision:
        _probe_vision()
        return

    if not args.case:
        parser.error("需要 --case <case_id>（--list-cases 可查全部案例）")

    if args.demo:
        from config import set_demo_mode

        set_demo_mode(True)

    print("=" * 78)
    print(SETTINGS.masked_summary())
    info = graph_info()
    print("图节点：", " -> ".join(info["nodes"]))
    print("条件边：", json.dumps(info["conditional_edges"], ensure_ascii=False))
    print("=" * 78)

    product = case_product(args.case)
    if args.image:
        product["images"] = args.image
    expected = case_expected(args.case) or {}
    print(
        f"案例 {args.case}｜档位 {get_case(args.case).get('tier')}｜期望 "
        f"{expected.get('verdict', '-')}/{expected.get('severity', '-')} "
        f"{expected.get('rule_ids', [])}"
    )
    started = time.perf_counter()
    try:
        result = run_audit(product, allow_reuse=(False if args.no_cache else None), trace={"source": "cli"})
    except ValueError as exc:  # 空商品这类输入问题应在入口就被挡下，不该走完整链路
        print(f"输入被拒绝：{exc}")
        return
    wall = int((time.perf_counter() - started) * 1000)

    verdict = result.verdict
    print(f"样例[{args.case}] mode={result.mode} run_id={result.run_id} 实际耗时={wall}ms")
    print(
        f"结论: verdict={verdict.get('verdict')} severity={verdict.get('severity')} "
        f"confidence={verdict.get('confidence')} risk_domain={verdict.get('risk_domain')} "
        f"violation_type={verdict.get('violation_type')}"
    )
    if expected:
        same = verdict.get("verdict") == expected.get("verdict")
        print(f"对照期望: {expected.get('verdict')} -> {'一致' if same else '不一致'}（{expected.get('note', '')}）")
    print(f"引用条款: {verdict.get('cited_rule_ids') or [c.get('rule_id') for c in (verdict.get('cited_policy') or [])]}")
    for cited in verdict.get("cited_policy") or []:
        print(
            f"  - {cited.get('rule_id')} verified={cited.get('quote_verified')} "
            f"source={cited.get('quote_source')} :: {str(cited.get('quote'))[:60]}"
        )
    print("工具调用:", "; ".join(f"{rec['name']}({rec['mode']})" for rec in result.tool_records) or "（本轮未调用工具）")
    print("检索候选:", [(h["rule_id"], h["score"], h["mode"]) for h in result.policy_hits])
    print(
        f"引擎统计: llm_calls={result.metrics.get('llm_calls')} tokens={result.metrics.get('total_tokens')} "
        f"agent_ms={result.metrics.get('latency_ms')}"
    )
    for flag in ("_demo", "_contract_broken", "_engine_failed"):
        if verdict.get(flag):
            print(f"结论标记: {flag} —— 该结论不可作为合规判定直接使用")
    if result.errors:
        print(f"告警/错误: {result.errors}")
    reasoning = verdict.get("reasoning") or {}
    for seg in ("policy", "guidance", "violation", "exception"):
        print(f"  [{seg:<11}] {str(reasoning.get(seg))[:150]}")
    print("整改建议:", verdict.get("suggested_fix"))
    print(f"\n审计步骤 {len(result.steps)} 条：")
    clip = 10**9 if args.full else 150
    for s in result.steps:
        body = json.dumps(s["content"], ensure_ascii=False)
        print(f"  #{s['step_no']:>2} [{s['event_type']:<11}] {s['node']:<16} {body[:clip]}")


if __name__ == "__main__":
    _cli()
