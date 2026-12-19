"""复用键（content_key）与版本指纹：把缓存上线的三项前置字段落成一处实现。

本模块只回答"这两次提交是不是同一件事"，绝不回答"这条 Listing 合不合规"。
使用人群是 Listing 审核员：`seller_ref` 是审核员手里的卖家档案引用（同一卖家名下多条
Listing 归到一个档案），不是卖家自助填写的表单字段，也不参与任何判定输入。

安全边界（与 Layer-0 同一条纪律）
--------------------------------
1. **缺数据只能让复用变难，不能变易。** 卖家档案引用为空、图片字节取不到（路径不存在、
   远程未核验、解码失败）这三种情况，一律判为"不可复用"，即使两次的其余内容逐字相同。
   理由：按路径判等会被"换图不换名"绕过，而跨卖家复用会把 A 卖家的授权凭证套到 B 卖家身上
   （R-IP-001 的豁免条件写在"该卖家有无授权凭证"上）。
2. **版本必须进键。** `policy_version` 取 `data/policies.txt` 的字节摘要，`prompt_version`
   取 `REVIEW_PROMPT` 的字节摘要加人工声明的版号。条款或提示词一改，旧键立即失配，
   已废弃的判定不会被当成新结论复用。
3. **判定输入不受影响。** `seller_ref` 不在 `agent.core._product_text` 的取键列表里，也不在
   `agent.prompts.format_product_block` 的渲染字段里，因此加这个字段不改变模型看到的一个字。
   这是本次数据面改造不推翻 63／审核层两套基线读数的依据（审核层分母随前置判据变化，见 `评测与验收口径.md` 第 2.1 节）。

回填（`--backfill`）
--------------------
审计库历史行没有卖家引用，按文案摘要回指 `data/cases.jsonl` 唯一匹配的 `seller_ref`；
匹配不到或一对多的行留空。回填出来的键带 `bf|` 前缀，与运行期算出的 `live|` 键天然分组隔离，
所以历史重放率与上线后的重放率不会互相污染——引用时必须点明是哪一类。

短路（`reuse_allowed` ＋ `reuse_candidate`）
------------------------------------------
默认关：`allow_reuse=None` 时才看 `GUARD_REUSE_ENABLED`，跑批传 `--no-cache` 即硬关闭。
命中条件集中在 `db.database.find_reuse_candidate` 一条 SQL 里（键相等 ∧ live ∧ done ∧ 真调用过
模型 ∧ 置信>0 ∧ 无致命报错 ∧ 自己不是复用行），本模块再加两把自己的锁（空键／`reuse=no` 键不查库、
人审改判优先）。命中时 `agent/core.run_audit` 不进图、不调模型，写一行 `mode="reused"` 且
`reused_from` 指回真审那条，成本列全 0；统计侧（`aggregate`／`cost_model`／本模块 `replay_rate`）
都按 `mode<>'reused'` 过滤，否则重放率会把自己算成收益。

用法：
    python -m agent.cache_key              # 版本读数 + 靶子判分 + 变异自检 + 案例集分组 + 回填预演
    python -m agent.cache_key --copy-check # 在主库的一份临时副本上重跑复用读数（原库只读，不写一行）
    python -m agent.cache_key --backfill --db <副本路径>   # 真写入（默认只读预演）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_FIELDS = ("title", "category", "marketplace", "origin", "description", "attributes")
KEY_VERSION = "ck1"


def _short(*parts: str, width: int = 16) -> str:
    return hashlib.sha1("\x01".join(parts).encode("utf-8")).hexdigest()[:width]


# ==============================================================================
# 版本读数
# ==============================================================================


def policy_version(policies_path: Path | None = None) -> str:
    """条款库版本＝文件字节摘要。改一个字即换版，无需人工维护。"""
    path = policies_path or PROJECT_ROOT / "data" / "policies.txt"
    try:
        return "pol-" + hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    except OSError:
        return "pol-missing"


def prompt_version() -> str:
    """判定口径版本＝人工声明的版号 + 提示词字节摘要。

    版号给人读，摘要防"改了提示词忘了改版号"：两者任一变动，键即失配。
    """
    try:
        from agent import prompts  # noqa: PLC0415  延迟导入，避免 db 侧为取版本拉起提示词依赖

        return f"{getattr(prompts, 'PROMPT_VERSION', 'unlabeled')}-{_short(prompts.REVIEW_PROMPT, width=10)}"
    except Exception:  # 提示词不可导入时宁可让键不可用，也不给一个假稳定值
        return "prompt-unknown"


# ==============================================================================
# 商品侧摘要
# ==============================================================================


def seller_ref_of(product: dict[str, Any]) -> str:
    return str((product or {}).get("seller_ref") or "").strip()


def text_digest(product: dict[str, Any]) -> str:
    return _short(*(str((product or {}).get(k) or "").strip() for k in TEXT_FIELDS))


def _resolve(ref: str) -> tuple[str, str]:
    """返回 (kind, 摘要)。kind ∈ {bytes, miss, remote, err}。"""
    raw = str(ref or "").strip()
    if not raw:
        return "miss", "empty"
    if raw.startswith(("http://", "https://")):
        return "remote", _short(raw, width=10)          # 离线不可核验，线上换 HEAD 后仍应保守
    path = PROJECT_ROOT / raw.replace("\\", "/")
    if not path.exists():
        return "miss", _short(raw, width=10)
    try:
        return "bytes", hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return "err", _short(raw, width=10)


def image_digest(refs: list[str] | None) -> tuple[str, bool]:
    """按字节摘要图片引用列表，顺序敏感（换主图位置即换键）。

    第二个返回值表示是否全部取到真实字节；有任一未取到即整个键不参与复用。
    """
    parts = []
    solid = True
    for ref in (refs or []):
        kind, token = _resolve(str(ref))
        parts.append(f"{kind}:{token}")
        solid = solid and kind == "bytes"
    if not parts:
        # 空列表是"这条 Listing 没有图"这一申报状态（虚拟/服务型），与"有图但取不到字节"不同，
        # 后者才需要保守；前者两次相同即可复用。实体无图由 Layer-0 在入口退回，走不到这里。
        return "noimg", True
    return _short(*parts, width=12), solid


def content_key(
    product: dict[str, Any],
    images: list[str] | None = None,
    *,
    policy_v: str | None = None,
    prompt_v: str | None = None,
    image_v: str | None = None,
    origin: str = "live",
) -> str:
    """整条提交的可复用键。任一边界不满足即写入不可复用标记，而不是写一个宽松的键。"""
    seller = seller_ref_of(product)
    imgs = [str(x) for x in ((images if images is not None else (product or {}).get("images")) or [])]
    img_digest, solid = (image_v, True) if image_v is not None else image_digest(imgs)
    bits = [
        KEY_VERSION,
        origin,
        f"seller={seller or 'MISSING'}",
        f"text={text_digest(product)}",
        f"img={img_digest}",
        f"policy={policy_v or policy_version()}",
        f"prompt={prompt_v or prompt_version()}",
    ]
    if not seller or not solid:
        bits.append("reuse=no")                          # 缺卖家或缺字节 → 永不与另一条相等
    return "|".join(bits)


def reusable(a: str, b: str) -> bool:
    return bool(a) and bool(b) and a == b and "reuse=no" not in a and "reuse=no" not in b


# ==============================================================================
# 复用开关与查键短路的落点
# ==============================================================================

REUSE_ENV = "GUARD_REUSE_ENABLED"
_TRUTHY = {"1", "true", "yes", "y", "on"}


def reuse_allowed(override: bool | None = None) -> bool:
    """这一次提交允不允许走"查键命中即短路"。

    `override` 显式给值时它一定说了算——评测跑批传 `False`（`--no-cache`）就意味着无论环境里
    开了什么都不会复用；没给值才看 `GUARD_REUSE_ENABLED`。默认关：开着就会把"新提交"和
    "历史同一条"混成同一个出口，练习库里 demo／live／reused 三类记录本就并存，不敢默认复用。
    这个函数是**唯一**的判定入口，别处不许另开一条读环境变量的路。
    """
    if override is not None:
        return bool(override)
    return (os.getenv(REUSE_ENV, "") or "").strip().lower() in _TRUTHY


def _hits_from_history(row: dict[str, Any]) -> list[dict[str, Any]]:
    """把历史行的引用条款还原成 UI 要的 `policy_hits` 形状（本地解析条款库，零 API）。

    只还原到"引用了哪几条、原文是什么"，不还原当次检索的相似度分数——复用行没有检索这件事，
    造一个分数等于伪造证据。`mode` 写 `reuse-catalog`，UI 据此知道这几条不是本次检索来的。
    """
    verdict = row.get("result_json") or {}
    quotes = {str(c.get("rule_id")): str(c.get("quote") or "") for c in (verdict.get("cited_policy") or [])}
    ids = [str(r) for r in (row.get("cited_rule_ids") or []) if str(r).strip()]
    ids += [r for r in quotes if r not in ids]
    if not ids:
        return []
    try:
        from rag.retriever import load_policy_documents  # noqa: PLC0415  只在命中时才需要条款名目

        docs = {d.rule_id: d for d in load_policy_documents()}
    except Exception:
        docs = {}
    out = []
    for rid in ids:
        doc = docs.get(rid)
        out.append({
            "rule_id": rid,
            "name": doc.name if doc else rid,
            "violation_type": doc.violation_type if doc else "",
            "severity": doc.severity if doc else "",
            "text": doc.raw_text if doc else quotes.get(rid, ""),
            "score": 0.0,
            "mode": "reuse-catalog",
        })
    return out


def reuse_candidate(key: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """短路的落点：命中返回一条历史结论，否则返回 None。

    能不能命中由 `db.database.find_reuse_candidate` 的准入四条决定，一处入口、别处不另拼条件：
    键逐字相等 ∧ 历史行是 `mode=live`／`status=done`／真调用过大模型／置信>0 ∧ 没有 402／401／
    鉴权这类致命报错 ∧ 它自己不是复用行。demo 的硬编码结论与额度挂了时的兜底结论都不是结论；
    复用行不被复用，免得一次审核链式放大成 N 次。

    本函数再加两把自己的锁：
    1. **空键与 `reuse=no` 键不查库。** 缺审核端档案引用或图片字节取不到的提交，键尾带
       `reuse=no`；两条这样的提交键会相等，恰恰是因为它们都缺信息，对上了就等于把
       "都查不到"当成"是同一条 Listing"。
    2. **人审改判优先于模型原判。** 同一份材料被真人改过判，复用的是改后口径（与审计页
       `effective_verdict` 同一规则）；`find_reuse_candidate` 的排序把改过判的行排在前面。

    返回结构：`{"run_id", "verdict", "policy_hits", "steps", "overridden"}`。
    `verdict` 是历史行 `result_json` 的副本，`verdict` 一格按改判覆盖，并标 `engine=reused-from-history`
    与 `_reused_from`——复用回来的结论要一眼看得出它不是本次实审。
    """
    if not key or "reuse=no" in key:
        return None
    from db import database as _db  # noqa: PLC0415  延迟导入：只算键时不必把库拉起来

    row = _db.find_reuse_candidate(key, db_path=db_path)
    if not row:
        return None
    verdict = dict(row.get("result_json") or {})
    effective = str(row.get("human_verdict") or row.get("verdict") or "")
    if effective:
        verdict["verdict"] = effective
    verdict["engine"] = "reused-from-history"
    verdict["_reused_from"] = str(row.get("run_id") or "")
    verdict["_reused_pipeline_version"] = str(row.get("pipeline_version") or "")
    return {
        "run_id": str(row.get("run_id") or ""),
        "verdict": verdict,
        "policy_hits": _hits_from_history(row),
        "steps": _db.get_steps(str(row.get("run_id") or ""), db_path=db_path),
        "overridden": bool(row.get("human_verdict")) and row["human_verdict"] != row.get("verdict"),
        "pipeline_version": str(row.get("pipeline_version") or ""),
    }


# ==============================================================================
# 靶子判分（复用判定本身要能被证伪）
# ==============================================================================


def score_targets(path: Path | None = None) -> list[dict[str, Any]]:
    """按 `data/cases_seller.jsonl` 的 `expect` 判分。标签由本模块的边界写出，用途是防回退。"""
    file = path or PROJECT_ROOT / "data" / "cases_seller.jsonl"
    out = []
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        a, b = rec.get("a") or {}, rec.get("b") or {}
        ov = rec.get("override") or {}
        ka = content_key(a, a.get("images"), policy_v=ov.get("policy_v"), prompt_v=ov.get("prompt_v"))
        kb = content_key(b, b.get("images"), policy_v=ov.get("policy_v2"), prompt_v=ov.get("prompt_v2"))
        got = "reusable" if reusable(ka, kb) else "not-reusable"
        out.append({"case_id": rec["case_id"], "expect": rec.get("expect"), "got": got, "ok": got == rec.get("expect")})
    return out


def selftest() -> list[dict[str, Any]]:
    """静态靶子表达不了的攻击面：换图不换名、版本改版、图片未取到、复用开关被绕过、未接入即命中。"""
    base = {"seller_ref": "S-A", "title": "t", "category": "c", "marketplace": "Amazon US",
            "origin": "中国", "attributes": "a", "description": "d"}
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "main.png"
        p.write_bytes(b"\x89PNG-v1")
        digest_before, _ = image_digest([str(p)])
        p.write_bytes(b"\x89PNG-v2")                        # 同路径换字节
        digest_after, _ = image_digest([str(p)])
        rows.append({"id": "SK-M1 换图不换名", "ok": digest_before != digest_after})

    k1 = content_key(base, [], image_v="imgfixed", policy_v="pol-x", prompt_v="scope6-aa")
    k2 = content_key(base, [], image_v="imgfixed", policy_v="pol-y", prompt_v="scope6-aa")
    rows.append({"id": "SK-M2 条款库改版", "ok": not reusable(k1, k2)})

    k3 = content_key(base, [], image_v="imgfixed", policy_v="pol-x", prompt_v="scope6-aa")
    k4 = content_key(base, [], image_v="imgfixed", policy_v="pol-x", prompt_v="scope7-aa")
    rows.append({"id": "SK-M3 提示词改版", "ok": not reusable(k3, k4)})

    k5 = content_key(base, ["samples/不存在的图.png"], policy_v="pol-x", prompt_v="scope6-aa")
    k6 = content_key(base, ["samples/不存在的图.png"], policy_v="pol-x", prompt_v="scope6-aa")
    rows.append({"id": "SK-M4 取不到字节仍判可复用", "ok": not reusable(k5, k6)})

    k7 = content_key({k: v for k, v in base.items() if k != "seller_ref"}, [], image_v="imgfixed",
                     policy_v="pol-x", prompt_v="scope6-aa")
    rows.append({"id": "SK-M5 缺卖家档案引用", "ok": not reusable(k7, k1)})

    with_bytes = content_key(base, ["samples/IM6-V1.png"], policy_v="pol-x", prompt_v="scope6-aa")
    rows.append({"id": "SK-M6 本地可读图应可复用", "ok": reusable(with_bytes, with_bytes)})

    saved = os.environ.get(REUSE_ENV)
    try:
        os.environ[REUSE_ENV] = "1"
        rows.append({"id": "SK-M7 跑批 --no-cache 压过环境开关", "ok": reuse_allowed(False) is False})
        rows.append({"id": "SK-M8 无显式覆盖时才读环境变量", "ok": reuse_allowed(None) is True})
        os.environ[REUSE_ENV] = ""
        rows.append({"id": "SK-M9 环境变量为空即默认关", "ok": reuse_allowed(None) is False})
    finally:
        if saved is None:
            os.environ.pop(REUSE_ENV, None)
        else:
            os.environ[REUSE_ENV] = saved
    # 短路接入后，"恒不命中"不再是断言对象：下面六条改成攻命中判据本身，
    # 全部走临时库（`db_path` 显式传入），一次都不碰主库。
    rows.extend(_shortcircuit_mutations(base))
    return rows


def _shortcircuit_mutations(base: dict[str, Any]) -> list[dict[str, Any]]:
    """针对"命中判据本身"的变异：在临时库里造出各类历史行，看短路会不会认错结论。

    临时库路径显式传入，绝不碰主库；跑完随 `TemporaryDirectory` 一起删。
    """
    from db import database as _db  # noqa: PLC0415

    out: list[dict[str, Any]] = []
    prod = {**base, "images": ["samples/IM6-V1.png"]}
    refs = ["samples/IM6-V1.png"]
    key = content_key(prod, refs)

    def mk(run_id: str, started: str, **over: Any) -> dict[str, Any]:
        rec = {
            "run_id": run_id, "started_at": started, "finished_at": started,
            "mode": "live", "status": "done", "verdict": "reject", "severity": "high",
            "confidence": 0.9, "llm_calls": 3, "total_tokens": 9000, "duration_ms": 12000,
            "errors": [], "cited_rule_ids": ["R-IMG-006"], "image_refs": refs,
            "product_snapshot": prod,
            "result_json": {"verdict": "reject", "severity": "high", "confidence": 0.9,
                            "risk_domain": "图片与内容规范", "violation_type": "主图不符",
                            "suggested_fix": "换图", "cited_policy": [{"rule_id": "R-IMG-006", "quote": "主图"}]},
        }
        rec.update(over)
        return rec

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "reuse.db"
        _db.init_db(tmp)
        # 只有一条可命中的 live 历史行时，短路应该命中
        _db.save_run(mk("r-live", "2026-11-29T10:00:00+08:00"), [], db_path=tmp)
        hit = reuse_candidate(key, db_path=tmp)
        out.append({"id": "SK-M10 该命中时没命中（live∧done∧真调用）", "ok": bool(hit) and hit["run_id"] == "r-live"})
        out.append({"id": "SK-M11 命中不带 reused_from 留痕", "ok": bool(hit) and hit["verdict"].get("_reused_from") == "r-live"})
        # 空键与 reuse=no 键连库都不必查
        bad = content_key({k: v for k, v in prod.items() if k != "seller_ref"}, refs)
        out.append({"id": "SK-M12 空键／缺档案引用的键也能命中", "ok": reuse_candidate("", db_path=tmp) is None
                    and "reuse=no" in bad and reuse_candidate(bad, db_path=tmp) is None})
        # demo 行、降级行（0 调用／0 置信／402）都不是结论
        _db.delete_run("r-live", db_path=tmp)
        _db.save_run(mk("r-demo", "2026-11-29T10:00:00+08:00", mode="demo"), [], db_path=tmp)
        _db.save_run(mk("r-zero", "2026-11-29T10:30:00+08:00", llm_calls=0, confidence=0.0), [], db_path=tmp)
        _db.save_run(mk("r-402", "2026-11-29T11:00:00+08:00", errors=["llm_402:Insufficient Balance"]), [], db_path=tmp)
        out.append({"id": "SK-M13 demo／零调用／402 兜底行被当成结论",
                    "ok": reuse_candidate(key, db_path=tmp) is None})
        # 人审改判优先，且优先于"更新的未改判行"
        _db.delete_run("r-demo", db_path=tmp)
        _db.delete_run("r-zero", db_path=tmp)
        _db.delete_run("r-402", db_path=tmp)
        _db.save_run(mk("r-old", "2026-11-29T09:00:00+08:00"), [], db_path=tmp)
        _db.save_run(mk("r-new", "2026-11-29T15:00:00+08:00"), [], db_path=tmp)
        _db.set_human_review("r-old", "review", "复核：证据不足以直接下架", db_path=tmp)
        pick = reuse_candidate(key, db_path=tmp)
        out.append({"id": "SK-M14 改过判的旧行没赢过未改判的新行",
                    "ok": bool(pick) and pick["run_id"] == "r-old" and pick["verdict"]["verdict"] == "review"})
        # 链式复用：单独隔离 `reused_from` 这一格——把上面两条真审行删掉，只留一条
        # "mode=live、各项都达标、但 reused_from 非空"的行。若短路还认它，一次审核就会被
        # 链式复制成 N 条"看起来审过"的记录。
        _db.delete_run("r-old", db_path=tmp)
        _db.delete_run("r-new", db_path=tmp)
        _db.save_run({**mk("r-chain", "2026-11-29T16:00:00+08:00"), "reused_from": "r-old"}, [], db_path=tmp)
        out.append({"id": "SK-M15 复用行又被复用（链式放大）", "ok": reuse_candidate(key, db_path=tmp) is None})
    return out


# ==============================================================================
# 审计库回填
# ==============================================================================


def case_index() -> dict[str, str]:
    """文案摘要 → 卖家档案引用。一对多的摘要丢弃（宁可留空也不猜卖家）。"""
    buckets: dict[str, set[str]] = {}
    for line in (PROJECT_ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        product = rec.get("product") or {}
        seller = seller_ref_of(product)
        if seller:
            buckets.setdefault(text_digest(product), set()).add(seller)
    return {digest: next(iter(sellers)) for digest, sellers in buckets.items() if len(sellers) == 1}


def backfill(db_path: Path, apply: bool = False) -> dict[str, Any]:
    """给历史行补 content_key（只补空值，带 `bf|` 前缀）。默认只读预演。"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    have = {r["name"] for r in conn.execute("PRAGMA table_info(audit_runs)")}
    if "content_key" not in have:
        conn.close()
        return {"error": "表尚无 content_key 列，先让 db.init_db 迁移后再回填"}
    index = case_index()
    rows = conn.execute(
        "SELECT run_id, product_snapshot FROM audit_runs WHERE content_key = '' OR content_key IS NULL"
    ).fetchall()
    images_by_case = {}
    for line in (PROJECT_ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            p = rec.get("product") or {}
            images_by_case[text_digest(p)] = [str(x) for x in (p.get("images") or [])]

    matched, updated = 0, []
    for row in rows:
        try:
            snap = json.loads(row["product_snapshot"] or "{}")
        except json.JSONDecodeError:
            continue
        digest = text_digest(snap)
        seller = seller_ref_of(snap) or index.get(digest, "")
        if not seller:
            continue
        matched += 1
        img_digest, _ = image_digest(images_by_case.get(digest) or [])
        key = content_key({**snap, "seller_ref": seller}, image_v=img_digest, origin="bf")
        updated.append((key, seller, img_digest, policy_version(), prompt_version(), row["run_id"]))
    if apply and updated:
        conn.executemany(
            "UPDATE audit_runs SET content_key=?, seller_ref=?, image_digest=?, policy_version=?, prompt_version=? WHERE run_id=?",
            updated,
        )
        conn.commit()
    conn.close()
    return {"scanned": len(rows), "matched": matched, "written": len(updated) if apply else 0, "apply": apply}


def replay_rate(db_path: Path) -> dict[str, Any]:
    """按存储键统计重放率，live 与 bf 两类分开给，不合并成一个数。

    `mode='reused'` 的行不参与：那是短路省下的一次审核，把它算进"可复用条数"等于
    用自己造的重复去证明重复率，数字会自我放大。真审行才构成分母。
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = [r for r in conn.execute("SELECT content_key, total_tokens, mode FROM audit_runs").fetchall()
                if str(r["mode"] or "") != "reused"]
    except sqlite3.OperationalError:
        # 库还没迁移就没有新口径读数——报实情，不让只读的成本模型脚本整体崩掉。
        conn.close()
        return {"error": "audit_runs 尚无 content_key 列（库未迁移），先跑一次链路或 db.init_db 后统计",
                "live": {"rows": 0}, "backfilled": {"rows": 0}, "without_key": 0}
    conn.close()
    out: dict[str, Any] = {}
    for klass, prefix in (("live", "ck1|live|"), ("backfilled", "ck1|bf|")):
        groups: dict[str, list[int]] = {}
        for r in rows:
            key = str(r["content_key"] or "")
            if key.startswith(prefix):
                groups.setdefault(key, []).append(int(r["total_tokens"] or 0))
        reusable_rows = sum(len(v) - 1 for v in groups.values())
        tok_all = sum(sum(v) for v in groups.values())
        tok_reuse = sum(sum(v[1:]) for v in groups.values())
        out[klass] = {"rows": sum(len(v) for v in groups.values()), "groups": len(groups), "reusable_rows": reusable_rows,
                      "replay_rate": round(reusable_rows / sum(len(v) for v in groups.values()), 3) if groups else None,
                      "token_ceiling": round(tok_reuse / tok_all, 3) if tok_all else None}
    out["without_key"] = sum(1 for r in rows if not str(r["content_key"] or "").strip())
    return out


# ==============================================================================
# 主库副本上的复用读数
# ==============================================================================

_FATAL_MARKERS = ("402", "401", "Insufficient Balance", "insufficient_balance", "Authentication")


def row_is_eligible(row: dict[str, Any]) -> bool:
    """`db.database.find_reuse_candidate` 那条 SQL 的 Python 侧同判据，用来对照 SQL。

    两处各写一份的意义在于"对不上就是其中一份写错了"：SQL 里少一个条件、或 LIKE 漏一种错误
    标记，都会让短路认错结论；只有一种实现时这类错只能靠线上事故发现。
    """
    blob = " ".join(str(e) for e in json.loads(row.get("errors") or "[]"))
    key = str(row.get("content_key") or "")
    return (bool(key) and "reuse=no" not in key
            and row.get("mode") == "live" and row.get("status") == "done"
            and int(row.get("llm_calls") or 0) > 0 and float(row.get("confidence") or 0) > 0
            and not str(row.get("reused_from") or "")
            and not any(m in blob for m in _FATAL_MARKERS))


def copy_check(db_path: Path) -> dict[str, Any]:
    """在审计库的一份一致性副本上重跑复用读数：键的分段、五态准入重算、复用行不进统计。

    原库始终以 `mode=ro` 打开，只用 sqlite3 的 backup 取快照，所有写都落在临时副本里，
    跑完随目录删除——所以这条命令对真实审计历史是零改动，可以随时对主库跑。
    不覆盖"命中时不进图"那一格：端到端要碰 `agent/core.py`，那一次是拿 `build_graph` 打桩现场做的，
    记录见 `分流与成本模型.md` 第 9 节（桩子未触发＝零 API 的证据，命令重跑不了）。
    """
    import tempfile  # noqa: PLC0415

    from db import database as _db  # noqa: PLC0415

    db_path = Path(db_path)
    if not db_path.exists():
        return {"error": f"库不存在：{db_path}"}
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        copy = Path(td) / "copy.db"
        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        dst = sqlite3.connect(copy)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        _db.init_db(copy)  # 老库补 reused_from 走的就是 init_db 的 ALTER 路径
        con = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT * FROM audit_runs ORDER BY started_ts, run_id")]
        con.close()

        checks.append({"id": "CC-1 补列后没有历史行凭空带上 reused_from",
                       "ok": all(str(r.get("reused_from") or "") == "" or r["mode"] == "reused" for r in rows)})
        live_keys = sorted({str(r["content_key"]) for r in rows if str(r["content_key"]).startswith("ck1|live|")})
        bf_keys = sorted({str(r["content_key"]) for r in rows if str(r["content_key"]).startswith("ck1|bf|")})
        stray = sorted({str(r["content_key"]) for r in rows
                        if r["content_key"] and not str(r["content_key"]).startswith(("ck1|live|", "ck1|bf|"))})
        checks.append({"id": "CC-2 键只有 live／bf 两段，无第三种前缀", "ok": not stray, "stray": stray[:3]})
        checks.append({"id": "CC-3 运行期键与回填键互斥（回填行不会被新提交误取）",
                       "ok": not (set(live_keys) & set(bf_keys))})

        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            if r["content_key"]:
                groups.setdefault(str(r["content_key"]), []).append(r)
        drift = []
        for key, rs in groups.items():
            got = _db.find_reuse_candidate(key, db_path=copy)
            want = [x for x in rs if row_is_eligible(x)]
            if bool(got) != bool(want) or (want and got["run_id"] not in {x["run_id"] for x in want}):
                drift.append(key[:24])
        checks.append({"id": "CC-4 SQL 命中与逐条重算一致（五态准入在主库数据上成立）",
                       "ok": not drift, "drift": drift[:3]})

        excl = Counter()
        for r in rows:
            if not r["content_key"]:
                excl["无键"] += 1
            elif row_is_eligible(r):
                excl["合格"] += 1
            elif r["mode"] == "reused":
                excl["复用行"] += 1
            elif r["mode"] != "live":
                excl["非 live"] += 1
            elif "reuse=no" in str(r["content_key"]):
                excl["reuse=no"] += 1
            elif r["status"] != "done":
                excl["未完成"] += 1
            elif int(r["llm_calls"] or 0) <= 0:
                excl["零调用"] += 1
            elif float(r["confidence"] or 0) <= 0:
                excl["零置信"] += 1
            elif any(m in " ".join(str(e) for e in json.loads(r["errors"] or "[]")) for m in _FATAL_MARKERS):
                excl["额度/鉴权"] += 1
            else:
                excl["其它"] += 1

        # 复用行的污染面：写一行 mode=reused 的假留痕，看三处读数是否纹丝不动
        target = next((r for r in rows if str(r["content_key"]).startswith("ck1|live|") and row_is_eligible(r)),
                      next((r for r in rows if row_is_eligible(r)), None))
        agg0 = _db.aggregate(db_path=copy)
        rate0 = replay_rate(copy)
        if target is None:
            checks.append({"id": "CC-5 副本内至少有一条可复用的真审行（否则后三格无从验起）", "ok": False})
        else:
            snap = json.loads(target["product_snapshot"] or "{}")
            refs = [str(x) for x in (snap.get("image_refs") or snap.get("images") or []) if str(x).strip()]
            fake = "copycheck" + "0" * 7
            _db.save_run({"run_id": fake, "started_at": target["started_at"], "finished_at": target["finished_at"],
                          "mode": "reused", "status": "done", "verdict": target["verdict"],
                          "severity": target["severity"], "confidence": target["confidence"], "llm_calls": 0,
                          "json_retries": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                          "duration_ms": 0, "errors": [], "step_count": 0, "reused_from": target["run_id"],
                          "image_refs": refs, "product_snapshot": snap,
                          "result_json": json.loads(target["result_json"] or "{}"),
                          "intake": {"blocked": False, "form": "physical", "reasons": []}}, [], db_path=copy)
            agg1 = _db.aggregate(db_path=copy)
            rate1 = replay_rate(copy)
            same = (agg1["runs"] == agg0["runs"] and agg1["total_tokens"] == agg0["total_tokens"]
                    and agg1["avg_duration_ms"] == agg0["avg_duration_ms"]
                    and agg1["avg_confidence"] == agg0["avg_confidence"]
                    and agg1["verdicts"] == agg0["verdicts"] and agg1["intake_states"] == agg0["intake_states"])
            checks.append({"id": "CC-5 复用行不进成本／分布／闸门统计，只多一格 reused",
                           "ok": same and agg1["reused"] == agg0["reused"] + 1})
            checks.append({"id": "CC-6 复用行不改重放率（不用自己造的重复自证）", "ok": rate1 == rate0})
            checks.append({"id": "CC-7 复用行不会被再次复用（reused_from 非空即出局）",
                           "ok": _db.find_reuse_candidate(str(target["content_key"]), db_path=copy)["run_id"]
                           == target["run_id"]})
            _db.delete_run(fake, db_path=copy)
            checks.append({"id": "CC-8 撤掉复用行后 aggregate 逐字段回到基线",
                           "ok": _db.aggregate(db_path=copy) == agg0})
        return {"rows": len(rows), "keys": len(groups), "live_keys": len(live_keys), "bf_keys": len(bf_keys),
                "excluded": dict(excl), "checks": checks, "target_run": (target or {}).get("run_id", "")}


# ==============================================================================
# CLI
# ==============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="复用键与卖家维度自检")
    ap.add_argument("--backfill", action="store_true", help="真正写入审计库（缺省只读预演）")
    ap.add_argument("--copy-check", action="store_true",
                    help="把 --db 指到一份临时副本上重跑复用读数（原库全程只读，不写一行）")
    ap.add_argument("--db", default=str(PROJECT_ROOT / "data" / "guard_agent.db"))
    args = ap.parse_args()

    print("[1] 版本读数（这两值进键，改版即失配）")
    print(f"  policy_version = {policy_version()}")
    print(f"  prompt_version = {prompt_version()}")

    print("\n[2] 复用靶子判分（data/cases_seller.jsonl）")
    targets = score_targets()
    for t in targets:
        print(f"  {'OK ' if t['ok'] else 'FAIL'} {t['case_id']:<8} 期望={t['expect']:<12} 实判={t['got']}")
    print(f"  小结：{sum(1 for t in targets if t['ok'])}/{len(targets)}")

    print("\n[3] 变异自检（攻击面：换图不换名 / 版本改版 / 取不到字节 / 缺卖家 / 跑批开关被绕过 / 命中判据六格）")
    muts = selftest()
    for m in muts:
        print(f"  {'被抓' if m['ok'] else '漏抓'}  {m['id']}")
    print(f"  小结：{sum(1 for m in muts if m['ok'])}/{len(muts)}")

    print("\n[4] 案例集卖家分组（seller_ref = S-<case 前缀>，19 个卖家 / 65 条 Listing）")
    rows = [json.loads(l) for l in (PROJECT_ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sellers = {}
    for r in rows:
        sellers.setdefault(seller_ref_of(r.get("product") or {}), []).append(r["case_id"])
    missing = sellers.pop("", [])
    print(f"  卖家数 {len(sellers)}；单卖家最多 Listing {max((len(v) for v in sellers.values()), default=0)} 条；"
          f"无 seller_ref 的行 {len(missing)} 条（{', '.join(missing) or '—'}，即无商品字段的声明缺口行，不参与跑批）")
    print("  分布：" + ", ".join(f"{k}×{len(v)}" for k, v in sorted(sellers.items(), key=lambda kv: -len(kv[1]))[:6]))

    print("\n[5] 审计库回填")
    db = Path(args.db)
    if not db.exists():
        print(f"  库不存在：{db}（跳过）")
        return
    dry = backfill(db, apply=False)
    if dry.get("error"):
        print(f"  预演跳过：{dry['error']}")
    else:
        print(f"  预演：空键 {dry['scanned']} 行 → 能唯一匹配到卖家档案的 {dry['matched']} 行（一对多与匹配不上的留空）")
        if args.backfill:
            res = backfill(db, apply=True)
            print(f"  已写入 {res['written']} 行，键前缀 ck1|bf|，与运行期的 ck1|live| 天然分组隔离")
        else:
            print("  未写入（缺省只读预演）。加 --backfill --db <路径> 才落库，建议先对副本做。")
    print("  当前按存储键的重放率：" + json.dumps(replay_rate(db), ensure_ascii=False))
    print("  注意：`agent.cost_model` 第 [2] 段的旧口径重放率只按文案字段归组，未含卖家与版本维度，"
          "与本节的存储键不是一个口径，引用时必须分开标注。")

    if args.copy_check:
        print("\n[6] 副本检查（把库复制到临时目录后重跑，原库全程只读）")
        res = copy_check(db)
        if res.get("error"):
            print(f"  跳过：{res['error']}")
            return
        print(f"  {res['rows']} 行 / {res['keys']} 个键（live {res['live_keys']}、bf {res['bf_keys']}）"
              f"；按准入条件逐条归类：" + "、".join(f"{k} {v}" for k, v in sorted(res["excluded"].items(),
                                                                                key=lambda kv: -kv[1])))
        for c in res["checks"]:
            print(f"  {'√' if c['ok'] else '×'} {c['id']}")
        bad = [c["id"] for c in res["checks"] if not c["ok"]]
        print(f"  小结：{len(res['checks']) - len(bad)}/{len(res['checks'])}"
              + (f"，未过：{bad}" if bad else "；副本随目录删除，主库一行未改")
              + f"；样本行 run={res['target_run'] or '—'}")


if __name__ == "__main__":
    main()
