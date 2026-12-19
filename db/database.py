"""GUARD-Agent 持久层：一次审核 = 一行 run + N 行 step；一次退回 = 一行 block。

三张表的分工
------------
audit_runs  ：一次审核的"结论面"。商品快照、模型与工具、引用条款、结构化结论、
              token/耗时成本，以及人工复核回写的 human_verdict / human_note。
audit_steps ：一次审核的"过程面"。Agent 每一步在干什么——检索到什么、为什么调这个工具、
              工具回了什么、模型原始输出长什么样、契约校验为何打回。出错时要能复盘，
              靠的就是这张表，所以步骤内容整体存 JSON 而不拆字段。
intake_blocks：被提交前置校验层（Layer-0）退回的提交流水。**这张表没有 verdict / severity /
              confidence / result_json 列**——结构上就存不下一个合规结论，所以"退回补材料"
              永远不可能被误读成"审过了"。audit_runs 的 verdict 是 NOT NULL 枚举，
              拦截事件没有 run_id 也没有结论，因此它不进 audit_runs，改进这里。
              设计细节与判读口径见 `agent/block_report.py` 的模块文档字符串。

设计约束
--------
1. 只用标准库 sqlite3，不引入 ORM：审核量级下 SQL 更透明，部署少一个依赖。
2. 每次操作开新连接，不做长连接单例。Streamlit 每次交互都重跑脚本，长连接在
   rerun 模型下比"按需短连接"更容易出问题；WAL 让并发的读和单写不打架。
3. 所有函数可传 db_path，默认 SETTINGS.sqlite_path。这样自检能打到临时库，
   不会污染你真实的审计历史。
4. human_verdict 优先于模型 verdict 呈现：人工改判是最终口径，但不覆盖模型原判——
   模型原判要留着做准确率回归。
5. 一条提交要么拿到结论（audit_runs），要么被退回（intake_blocks），不会同时占两行：
   `save_run` 收到 `status="intake_blocked"` 的记录就转交 `save_block`，
   audit_runs 的行数因此始终等于"真的进过链路"的提交数。放行的那一半也在 audit_runs 里留痕
   （`intake_state='pass'` + `intake_claims` 存清单读数），历史行为 ''＝"留痕接入前"而非"没走闸门"。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from config import SETTINGS

# 与 agent.core.EVENT_TYPES 对齐；库层只做 CHECK 约束，不接受来路不明的类型写进日志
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
VERDICTS = ("pass", "review", "reject")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_runs (
    run_id            TEXT PRIMARY KEY,
    started_at        TEXT NOT NULL DEFAULT '',
    finished_at       TEXT NOT NULL DEFAULT '',
    started_ts        REAL NOT NULL DEFAULT 0,
    mode              TEXT NOT NULL DEFAULT 'live',
    status            TEXT NOT NULL DEFAULT 'done',
    verdict           TEXT NOT NULL DEFAULT 'review',
    severity          TEXT NOT NULL DEFAULT 'medium',
    confidence        REAL NOT NULL DEFAULT 0,
    risk_domain       TEXT NOT NULL DEFAULT '',
    violation_type    TEXT NOT NULL DEFAULT '',
    suggested_fix     TEXT NOT NULL DEFAULT '',
    cited_rule_ids    TEXT NOT NULL DEFAULT '[]',
    tools_used        TEXT NOT NULL DEFAULT '[]',
    models_used       TEXT NOT NULL DEFAULT '{}',
    product_snapshot  TEXT NOT NULL DEFAULT '{}',
    result_json       TEXT NOT NULL DEFAULT '{}',
    errors            TEXT NOT NULL DEFAULT '[]',
    llm_calls         INTEGER NOT NULL DEFAULT 0,
    json_retries      INTEGER NOT NULL DEFAULT 0,
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER NOT NULL DEFAULT 0,
    step_count        INTEGER NOT NULL DEFAULT 0,
    human_verdict     TEXT CHECK (human_verdict IS NULL OR human_verdict IN ('pass','review','reject')),
    human_note        TEXT NOT NULL DEFAULT '',
    reviewed_at       TEXT NOT NULL DEFAULT '',
    seller_ref        TEXT NOT NULL DEFAULT '',
    pipeline_version  TEXT NOT NULL DEFAULT '',
    policy_version    TEXT NOT NULL DEFAULT '',
    prompt_version    TEXT NOT NULL DEFAULT '',
    image_digest      TEXT NOT NULL DEFAULT '',
    content_key       TEXT NOT NULL DEFAULT '',
    reused_from       TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS audit_steps (
    run_id     TEXT NOT NULL,
    step_no    INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    node       TEXT NOT NULL DEFAULT '',
    content    TEXT NOT NULL DEFAULT '{}',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    at         TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, step_no),
    FOREIGN KEY (run_id) REFERENCES audit_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runs_started ON audit_runs (started_ts DESC);
CREATE INDEX IF NOT EXISTS idx_runs_verdict ON audit_runs (verdict);
CREATE INDEX IF NOT EXISTS idx_runs_mode    ON audit_runs (mode);
CREATE INDEX IF NOT EXISTS idx_steps_run    ON audit_steps (run_id, step_no);

-- 退回流水：一次被拦提交 = 一行，追加为主（同一 block_id 重复写才覆盖）。
-- 这一张表刻意没有 verdict / severity / confidence / result_json / total_tokens 列：
-- 拦截不产出结论，也不消耗 token，字段不存在比"留空"更难被下游误用。
CREATE TABLE IF NOT EXISTS intake_blocks (
    block_id                TEXT PRIMARY KEY,
    at                      TEXT NOT NULL DEFAULT '',
    ts                      REAL NOT NULL DEFAULT 0,
    source                  TEXT NOT NULL DEFAULT '',
    mode                    TEXT NOT NULL DEFAULT '',
    case_id                 TEXT NOT NULL DEFAULT '',
    reasons                 TEXT NOT NULL DEFAULT '[]',
    form                    TEXT NOT NULL DEFAULT '',
    form_basis              TEXT NOT NULL DEFAULT '',
    missing_fields          TEXT NOT NULL DEFAULT '[]',
    image_state             TEXT NOT NULL DEFAULT '',
    image_refs              TEXT NOT NULL DEFAULT '[]',
    claim_elements          TEXT NOT NULL DEFAULT '[]',
    claim_missing_materials TEXT NOT NULL DEFAULT '[]',
    claim_missing_statements TEXT NOT NULL DEFAULT '[]',
    claim_documents_state   TEXT NOT NULL DEFAULT '',
    claim_applicability     TEXT NOT NULL DEFAULT '',
    product_digest          TEXT NOT NULL DEFAULT '',
    product_snapshot        TEXT NOT NULL DEFAULT '{}',
    seller_ref              TEXT NOT NULL DEFAULT '',
    pipeline_version        TEXT NOT NULL DEFAULT '',
    policy_version          TEXT NOT NULL DEFAULT '',
    prompt_version          TEXT NOT NULL DEFAULT '',
    image_digest            TEXT NOT NULL DEFAULT '',
    content_key             TEXT NOT NULL DEFAULT '',
    note                    TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_blocks_ts     ON intake_blocks (ts DESC);
CREATE INDEX IF NOT EXISTS idx_blocks_digest ON intake_blocks (product_digest);
"""

# 复用键的索引单独建：老库里 content_key 是 ALTER 出来的，跟在 CREATE TABLE 同一段脚本里
# 会先于加列执行而报 no such column。
_KEY_INDEX = "CREATE INDEX IF NOT EXISTS idx_runs_key ON audit_runs (content_key);"

# 老库补列：建库早于这些字段出现的库，`CREATE TABLE IF NOT EXISTS` 不会动已有表，
# 所以必须逐列 ALTER。加列都是 NOT NULL DEFAULT ''，历史行留空串即"该键未参与复用判定"，
# 由 agent/cache_key.py --backfill 按文案摘要回指卖家档案引用补上（补出的键带 bf| 前缀）。
_ADDED_COLUMNS = (
    "seller_ref TEXT NOT NULL DEFAULT ''",
    "pipeline_version TEXT NOT NULL DEFAULT ''",
    "policy_version TEXT NOT NULL DEFAULT ''",
    "prompt_version TEXT NOT NULL DEFAULT ''",
    "image_digest TEXT NOT NULL DEFAULT ''",
    "content_key TEXT NOT NULL DEFAULT ''",
    "intake_state TEXT NOT NULL DEFAULT ''",
    "intake_claims TEXT NOT NULL DEFAULT ''",
    # 复用留痕：非空＝这一行不是真审出来的，值是被复用那条的 run_id。
    # 有这一列，`audit_runs` 才装得下"复用回来的一次提交"；成本列（token／llm_calls／
    # duration_ms）在复用行上一律写 0，所以按 mode<>'reused' 过滤即可还原真实审核量。
    "reused_from TEXT NOT NULL DEFAULT ''",
)


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else SETTINGS.sqlite_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # WAL：写审计日志时不阻塞 UI 的读；NORMAL 同步换取吞吐，本机库丢了可重跑
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """建表建索引并补列；幂等，可每次交互都调。"""
    conn = _connect(db_path)
    try:
        conn.executescript(_SCHEMA)
        have = {str(r["name"]) for r in conn.execute("PRAGMA table_info(audit_runs)")}
        for ddl in _ADDED_COLUMNS:
            column = ddl.split()[0]
            if column not in have:
                conn.execute(f"ALTER TABLE audit_runs ADD COLUMN {ddl}")
        conn.execute(_KEY_INDEX)
        conn.commit()
    finally:
        conn.close()


# ==============================================================================
# 写入
# ==============================================================================


def _dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False, default=str)


def _loads(value: Any, fallback: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value) if value else fallback
    except (TypeError, ValueError):
        return fallback


def _to_ts(iso: str) -> float:
    """把 core.now_iso() 的本地带偏移时间转成 epoch，用于排序与时间窗过滤。"""
    try:
        return datetime.fromisoformat(str(iso)).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _reuse_fields(run: dict[str, Any]) -> dict[str, str]:
    """算复用键的五个字段。失败一律退化成空串——审计落库不能因为缓存字段算不出来而丢一条记录。

    空 `content_key` 的语义是"这一行不参与复用判定"，与"算出的键别人对不上"是两件事，
    所以 agent/cache_key.py 的回填与统计都把空键行单列，不计入重放率。
    """
    try:
        from agent.cache_key import content_key, image_digest, policy_version, prompt_version, seller_ref_of  # noqa: PLC0415

        snapshot = run.get("product_snapshot") or {}
        if not isinstance(snapshot, dict):
            snapshot = {}
        refs = [str(x) for x in (run.get("image_refs") or snapshot.get("images") or []) if str(x).strip()]
        img_digest, _ = image_digest(refs)
        return {
            "seller_ref": seller_ref_of(snapshot),
            "policy_version": policy_version(),
            "prompt_version": prompt_version(),
            "image_digest": img_digest,
            "content_key": content_key(snapshot, refs),
        }
    except Exception:
        return {"seller_ref": "", "policy_version": "", "prompt_version": "", "image_digest": "", "content_key": ""}


def save_run(run_record: dict[str, Any], step_records: Iterable[dict[str, Any]] | None = None, db_path: Path | None = None) -> str:
    """落库一次审核；签名与 agent.core.run_audit(audit_sink=...) 完全一致，可直接挂。

    重复 run_id 走覆盖（INSERT OR REPLACE + 先删旧步骤）：UI 上对同一商品重跑是正常操作，
    留多份会让统计里的 confidence/duration 被同一次审核反复计入。

    `status="intake_blocked"` 的记录在这里转交 `save_block`，不写 audit_runs——前置层拦下的
    提交没有 run_id 也没有结论，写进结论表等于伪造一个合规判定。挂的是本函数的调用方
    （UI / 跑批）因此不需要为拦截留痕多接一个 sink。
    """
    init_db(db_path)
    run = dict(run_record or {})
    if str(run.get("status") or "") == "intake_blocked":
        return save_block(run, db_path=db_path)
    steps = [s for s in (step_records or []) if isinstance(s, dict)]
    run_id = str(run.get("run_id") or "")
    if not run_id:
        return ""

    result = _loads(run.get("result_json"), {})
    started = str(run.get("started_at") or "")
    # 闸门留痕随结论行一起落。被拦的提交不进这张表（save_run 早早在 status 处分流给 save_block），
    # 所以这里的取值只有两类：''＝留痕接入之前的历史行，'pass'＝这次确实过了前置校验。
    # 没有这一格，audit_runs 既看不出拦截也看不出放行，"放行批里有多少条清单适用却凭证未设定"
    # 就查不了库；有了它，两张表合起来才是完整的一次提交记录。
    gate = run.get("intake") if isinstance(run.get("intake"), dict) else {}
    gate_state = "" if not gate else ("blocked" if gate.get("blocked") else "pass")
    gate_claims = gate.get("claims") if isinstance(gate.get("claims"), dict) else {}
    row = {
        "run_id": run_id,
        "started_at": started,
        "finished_at": str(run.get("finished_at") or ""),
        "started_ts": _to_ts(started),
        "mode": str(run.get("mode") or "live"),
        "status": str(run.get("status") or "done"),
        "verdict": str(run.get("verdict") or "review"),
        "severity": str(run.get("severity") or "medium"),
        "confidence": float(run.get("confidence") or 0.0),
        # 结论面里高频要筛的三个字段拍平成列，其余留在 result_json 里不拆
        "risk_domain": str(result.get("risk_domain") or ""),
        "violation_type": str(result.get("violation_type") or ""),
        "suggested_fix": str(result.get("suggested_fix") or ""),
        "cited_rule_ids": _dumps(run.get("cited_rule_ids") or []),
        "tools_used": _dumps(run.get("tools_used") or []),
        "models_used": _dumps(run.get("models_used") or {}),
        "product_snapshot": _dumps(run.get("product_snapshot") or {}),
        "result_json": _dumps(result),
        "errors": _dumps(run.get("errors") or []),
        "llm_calls": int(run.get("llm_calls") or 0),
        "json_retries": int(run.get("json_retries") or 0),
        "input_tokens": int(run.get("input_tokens") or 0),
        "output_tokens": int(run.get("output_tokens") or 0),
        "total_tokens": int(run.get("total_tokens") or 0),
        "duration_ms": int(run.get("duration_ms") or 0),
        "step_count": len(steps),
        "pipeline_version": str(run.get("pipeline_version") or ""),
        "intake_state": gate_state,
        "intake_claims": _dumps({k: gate_claims.get(k) for k in
                                 ("elements", "missing_materials", "missing_statements",
                                  "documents_state", "applicability")}) if gate_claims else "",
        "reused_from": str(run.get("reused_from") or ""),
    }
    row.update(_reuse_fields(run))
    cols = ", ".join(row)
    marks = ", ".join("?" * len(row))
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM audit_steps WHERE run_id = ?", (run_id,))
        conn.execute(f"INSERT OR REPLACE INTO audit_runs ({cols}) VALUES ({marks})", list(row.values()))
        conn.executemany(
            "INSERT OR REPLACE INTO audit_steps (run_id, step_no, event_type, node, content, latency_ms, at) VALUES (?,?,?,?,?,?,?)",
            [
                (
                    run_id,
                    int(s.get("step_no") or i),
                    str(s.get("event_type") or "output"),
                    str(s.get("node") or ""),
                    _dumps(s.get("content") or {}),
                    int(s.get("latency_ms") or 0),
                    str(s.get("at") or ""),
                )
                for i, s in enumerate(steps, start=1)
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return run_id


# ==============================================================================
# 写入：前置校验层的退回流
# ==============================================================================

# 拦截事件里成套出现、只整体读不单独筛的字段——存 JSON 文本，读时还原成 list。
_BLOCK_JSON_FIELDS = ("reasons", "missing_fields", "image_refs", "claim_elements",
                      "claim_missing_materials", "claim_missing_statements")


def _text_digest(snapshot: dict[str, Any]) -> str:
    """文案摘要（与复用键的 text 段同一算法），用来数"同一份材料被退回几次"。

    走 `agent/cache_key.text_digest` 是为了和复用键同源：两处各算一份迟早对不上，
    报表里"重复提交"和"可复用"就成了两个互不相干的概念。不可导入时退回本地 sha1，
    只保证同库内可比。
    """
    try:
        from agent.cache_key import text_digest  # noqa: PLC0415

        return text_digest(snapshot or {})
    except Exception:
        import hashlib

        joined = "\x01".join(str((snapshot or {}).get(k) or "") for k in
                             ("title", "category", "marketplace", "origin", "description", "attributes"))
        return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def _block_row(record: dict[str, Any]) -> dict[str, Any]:
    """把 core 递来的拦截 run_record 摊成一行。

    两种入参形态都要吃得下：`run_audit` 递的是 `{"status": ..., "intake": {...}, ...}`，
    历史回填递的是"一条记录本身带 blocked=True"且没有嵌套 intake——所以判定条件写成
    「blocked 为真 或 status 是 intake_blocked 或 reasons 非空」，缺字段一律退化成空值而不抛错，
    留痕这件事不能因为某一条记录形状不齐就整个丢掉。
    """
    rec = dict(record or {})
    intake = rec.get("intake") if isinstance(rec.get("intake"), dict) else {}
    claims = intake.get("claims") if isinstance(intake.get("claims"), dict) else {}
    snapshot = rec.get("product_snapshot")
    if not isinstance(snapshot, dict):
        snapshot = {}
    at = str(rec.get("at") or rec.get("started_at") or intake.get("at") or "")
    reasons = [str(r) for r in (intake.get("reasons") or rec.get("reasons") or []) if str(r).strip()]
    row = {
        "block_id": str(rec.get("block_id") or uuid.uuid4().hex[:16]),
        "at": at,
        "ts": _to_ts(at),
        "source": str(rec.get("source") or intake.get("source") or ""),
        "mode": str(rec.get("mode") or ""),
        "case_id": str(rec.get("case_id") or ""),
        "reasons": _dumps(reasons),
        "form": str(intake.get("form") or rec.get("form") or ""),
        "form_basis": str(intake.get("form_basis") or ""),
        "missing_fields": _dumps([str(x) for x in (intake.get("missing_fields") or [])]),
        "image_state": str(intake.get("image_state") or ""),
        "image_refs": _dumps([str(x) for x in (rec.get("image_refs") or snapshot.get("image_refs") or [])]),
        "claim_elements": _dumps([str(x) for x in (claims.get("elements") or [])]),
        "claim_missing_materials": _dumps([str(x) for x in (claims.get("missing_materials") or [])]),
        "claim_missing_statements": _dumps([str(x) for x in (claims.get("missing_statements") or [])]),
        "claim_documents_state": str(claims.get("documents_state") or ""),
        "claim_applicability": str(claims.get("applicability") or ""),
        "product_digest": _text_digest(snapshot),
        "product_snapshot": _dumps(snapshot),
        "pipeline_version": str(rec.get("pipeline_version") or ""),
        "note": str(rec.get("note") or rec.get("return_text") or ""),
    }
    # 版本与键字段与 audit_runs 同一套算法：两条链路上的"同一份提交"要能对上，
    # 否则拦截表里的键和结论表里的键就成了两套编号。算不出来时留空，不阻断留痕。
    try:
        from agent.cache_key import content_key, image_digest, policy_version, prompt_version, seller_ref_of  # noqa: PLC0415

        refs = [str(x) for x in json.loads(row["image_refs"]) if str(x).strip()]
        img_digest, _ = image_digest(refs)
        row["seller_ref"] = seller_ref_of(snapshot)
        row["policy_version"] = policy_version()
        row["prompt_version"] = prompt_version()
        row["image_digest"] = img_digest
        row["content_key"] = content_key(snapshot, refs)
    except Exception:
        row.update({"seller_ref": "", "policy_version": "", "prompt_version": "", "image_digest": "", "content_key": ""})
    return row


def is_block_record(record: dict[str, Any]) -> bool:
    """这条记录是不是"被前置层退回"——判据只有一条：blocked 为真。

    刻意不看 status：core 侧写的是 `status="intake_blocked"`，历史回填侧只有 `blocked=True`。
    两个来源共用一个谓词，转交逻辑才只有一处。
    """
    rec = record or {}
    intake = rec.get("intake") if isinstance(rec.get("intake"), dict) else {}
    return bool(rec.get("blocked") or intake.get("blocked") or str(rec.get("status") or "") == "intake_blocked")


def save_block(record: dict[str, Any], db_path: Path | None = None) -> str:
    """落一条退回流水，返回 block_id。不写 audit_runs，也不产生任何结论字段。

    非拦截记录会被拒写（抛 ValueError）：这张表的边界就是"这里没有结论"，
    如果任何带 verdict 的记录都能塞进来，它很快就变成第二张结论表。
    """
    if not is_block_record(record):
        raise ValueError("save_block 只收前置校验层拦下的提交（blocked=True / status=intake_blocked）")
    init_db(db_path)
    row = _block_row(record)
    cols = ", ".join(row)
    marks = ", ".join("?" * len(row))
    conn = _connect(db_path)
    try:
        conn.execute(f"INSERT OR REPLACE INTO intake_blocks ({cols}) VALUES ({marks})", list(row.values()))
        conn.commit()
    finally:
        conn.close()
    return row["block_id"]


def set_human_review(
    run_id: str,
    human_verdict: str | None,
    note: str = "",
    db_path: Path | None = None,
) -> bool:
    """人工改判回写。human_verdict 传 None/"" 表示撤销改判，回到模型原判。"""
    init_db(db_path)
    verdict = (human_verdict or "").strip().lower()
    if verdict and verdict not in VERDICTS:
        raise ValueError(f"human_verdict 只能是 {VERDICTS} 之一，或空值表示撤销改判")
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "UPDATE audit_runs SET human_verdict = ?, human_note = ?, reviewed_at = ? WHERE run_id = ?",
            (verdict or None, str(note or ""), datetime.now().astimezone().isoformat(timespec="seconds"), run_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def delete_run(run_id: str, db_path: Path | None = None) -> int:
    conn = _connect(db_path)
    try:
        cur = conn.execute("DELETE FROM audit_runs WHERE run_id = ?", (run_id,))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


# ==============================================================================
# 读取
# ==============================================================================

_JSON_RUN_FIELDS = ("cited_rule_ids", "tools_used", "models_used", "product_snapshot", "result_json", "errors",
                    "intake_claims")


def _hydrate(row: sqlite3.Row) -> dict[str, Any]:
    item = {k: row[k] for k in row.keys()}
    for field in _JSON_RUN_FIELDS:
        item[field] = _loads(item.get(field), [] if field in ("cited_rule_ids", "tools_used", "errors") else {})
    item["effective_verdict"] = item.get("human_verdict") or item.get("verdict") or "review"
    item["overridden"] = bool(item.get("human_verdict")) and item["human_verdict"] != item.get("verdict")
    return item


def list_runs(
    limit: int = 50,
    verdict: str | None = None,
    mode: str | None = None,
    keyword: str | None = None,
    since_ts: float | None = None,
    only_reviewed: bool = False,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """按条件倒序取审核历史（列表页只回结论面，步骤另取）。"""
    init_db(db_path)
    clause, args = _build_where(verdict, mode, keyword, since_ts, only_reviewed)
    sql = "SELECT * FROM audit_runs" + clause + " ORDER BY started_ts DESC, run_id DESC LIMIT ?"
    args.append(int(limit))

    conn = _connect(db_path)
    try:
        return [_hydrate(r) for r in conn.execute(sql, args).fetchall()]
    finally:
        conn.close()


def _build_where(
    verdict: str | None = None,
    mode: str | None = None,
    keyword: str | None = None,
    since_ts: float | None = None,
    only_reviewed: bool = False,
) -> tuple[str, list[Any]]:
    """列表与统计共用同一套过滤条件。

    两边各写一份 WHERE 迟早会漂移：UI 上表格只剩 live 记录、指标卡却把 demo 的平均置信度
    算进去，用户看到的就是"数字和列表对不上"。所以条件只在这里拼一次。
    """
    where: list[str] = []
    args: list[Any] = []
    if verdict:
        # 筛选口径跟展示口径一致：有人工改判就按改判算
        where.append("COALESCE(human_verdict, verdict) = ?")
        args.append(verdict)
    if mode:
        where.append("mode = ?")
        args.append(mode)
    if only_reviewed:
        where.append("human_verdict IS NOT NULL AND human_verdict <> ''")
    if since_ts:
        where.append("started_ts >= ?")
        args.append(float(since_ts))
    if keyword:
        like = f"%{keyword.strip()}%"
        where.append("(run_id LIKE ? OR risk_domain LIKE ? OR violation_type LIKE ? OR suggested_fix LIKE ?)")
        args += [like, like, like, like]
    return (" WHERE " + " AND ".join(where) if where else ""), args


def _with_extra(clause: str, extra: str) -> str:
    """把额外条件并进 _build_where 产出的 WHERE 片段（没有 WHERE 时补 WHERE）。"""
    return clause + (f" AND {extra}" if clause else f" WHERE {extra}")


def get_run(run_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM audit_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _hydrate(row) if row else None
    finally:
        conn.close()


def get_steps(run_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM audit_steps WHERE run_id = ? ORDER BY step_no", (run_id,)).fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        item = {k: r[k] for k in r.keys()}
        item["content"] = _loads(item.get("content"), {})
        out.append(item)
    return out


# 复用短路的准入条件全写在这一条 SQL 里——判"能不能把这条历史结论直接给新提交"只有一处入口，
# UI、跑批、自检都从这里读，别处不许另拼一份 WHERE（两套条件迟早漂移）。
# 四条缺一不可，方向都是"宁可重审一次，不可复用错一条"：
#   1. `content_key` 逐字相等：键里已含审核端档案引用、文案摘要、图片字节摘要、条款库与提示词版本；
#   2. `mode='live'` ∧ `status='done'` ∧ `llm_calls>0` ∧ `confidence>0`：demo 的硬编码结论
#      与额度挂了时的兜底结论都不是结论（对应 `agent/evaluate.py:_health` 的 ok 一档）；
#   3. `errors` 里没有 402／401／鉴权这类致命标记（与 `agent/evaluate.py:_is_fatal_llm_error` 同一组词）；
#   4. `reused_from` 为空：复用行不再被复用，免得一次审核链式放大成 N 次。
# 排序取"改过判的优先，其次最近一次"：人工改判是这件事的最终口径，同一份材料被真人改过判，
# 复用的就该是改过的那版；都没改过才按时间取最近。
_FATAL_ERROR_MARKERS = ("402", "401", "Insufficient Balance", "insufficient_balance", "Authentication")

_ELIGIBLE_SQL = """
SELECT * FROM audit_runs
 WHERE content_key = ?
   AND mode = 'live' AND status = 'done'
   AND llm_calls > 0 AND confidence > 0
   AND COALESCE(reused_from, '') = ''
   AND {no_fatal}
 ORDER BY (COALESCE(human_verdict, '') <> '') DESC, started_ts DESC, run_id DESC
 LIMIT 1
"""


def find_reuse_candidate(key: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """按复用键查一条可复用的历史结论；不满足准入四条就返回 None。

    空键、带 `reuse=no` 的键（缺审核端档案引用或图片字节取不到）在这里直接拒掉，
    不进 SQL——这类键两次相同恰恰是因为它们都缺信息，对上了等于把"都查不到"当"是同一条"。
    """
    if not key or "reuse=no" in key:
        return None
    init_db(db_path)
    no_fatal = " AND ".join("errors NOT LIKE ?" for _ in _FATAL_ERROR_MARKERS)
    sql = _ELIGIBLE_SQL.format(no_fatal=no_fatal)
    args = [key] + [f"%{m}%" for m in _FATAL_ERROR_MARKERS]
    conn = _connect(db_path)
    try:
        row = conn.execute(sql, args).fetchone()
        return _hydrate(row) if row else None
    finally:
        conn.close()


def aggregate(
    verdict: str | None = None,
    mode: str | None = None,
    keyword: str | None = None,
    since_ts: float | None = None,
    only_reviewed: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """概览统计，供 UI 首屏；过滤条件与 list_runs 完全一致（共用 _build_where）。

    口径说明：
    - 结论分布用 effective_verdict（人工改判优先），这是给业务看的真实分布；
    - 成本与重试次数用模型原始字段，这是给工程看的链路健康度；
    - 以上都只算真审过的那批（`mode<>'reused'`）。复用行是"没花成本的一次提交"，
      token／耗时／置信度都是抄来的，混进去会把平均成本压低、把审核量抬高。
      复用了几条单独给 `reused` 一格，与 `intake_blocks` 的退回条数合看才是提交总量。
    """
    init_db(db_path)
    clause, args = _build_where(verdict, mode, keyword, since_ts, only_reviewed)
    real = _with_extra(clause, "COALESCE(mode,'') <> 'reused'")
    conn = _connect(db_path)
    try:
        totals = conn.execute(
            f"""SELECT COUNT(*) AS runs,
                      COALESCE(SUM(total_tokens), 0) AS tokens,
                      COALESCE(SUM(duration_ms), 0) AS ms,
                      COALESCE(AVG(confidence), 0) AS avg_conf,
                      COALESCE(SUM(CASE WHEN human_verdict IS NOT NULL AND human_verdict <> '' THEN 1 ELSE 0 END), 0) AS reviewed,
                      COALESCE(SUM(CASE WHEN json_retries > 0 THEN 1 ELSE 0 END), 0) AS retried
               FROM audit_runs{real}""",
            args,
        ).fetchone()
        reused = conn.execute(
            "SELECT COUNT(*) AS n FROM audit_runs" + _with_extra(clause, "mode = 'reused'"), args
        ).fetchone()
        verdicts = {r["v"]: r["c"] for r in conn.execute(
            f"SELECT COALESCE(human_verdict, verdict) AS v, COUNT(*) AS c FROM audit_runs{real} GROUP BY v", args
        ).fetchall()}
        domains = [
            dict(r) for r in conn.execute(
                f"SELECT COALESCE(NULLIF(risk_domain, ''), '(未填)') AS domain, COUNT(*) AS count "
                f"FROM audit_runs{real} GROUP BY domain ORDER BY count DESC LIMIT 8", args
            ).fetchall()
        ]
        rules = [
            dict(r) for r in conn.execute(
                "SELECT cited_rule_ids FROM audit_runs"
                + _with_extra(real, "cited_rule_ids IS NOT NULL AND cited_rule_ids <> '[]'")
                + " ORDER BY started_ts DESC LIMIT 200",
                args,
            ).fetchall()
        ]
        # 闸门留痕分布：与 intake_blocks 的行数合看才是"提交总数"。
        # 历史行留 '' 是"当时没留痕"，不是"没走闸门"——两种解释差一整批提交，必须分开显示。
        intake_states = {str(r["s"] or "(未留痕)"): int(r["n"]) for r in conn.execute(
            f"SELECT intake_state AS s, COUNT(*) AS n FROM audit_runs{real} GROUP BY s", args).fetchall()}
    finally:
        conn.close()

    rule_counts: dict[str, int] = {}
    for raw in rules:
        for rid in _loads(raw["cited_rule_ids"], []):
            rid = str(rid)
            if rid:
                rule_counts[rid] = rule_counts.get(rid, 0) + 1
    return {
        "runs": int(totals["runs"] or 0),
        "reused": int(reused["n"] or 0),
        "reviewed": int(totals["reviewed"] or 0),
        "retried": int(totals["retried"] or 0),
        "total_tokens": int(totals["tokens"] or 0),
        "avg_duration_ms": int((totals["ms"] or 0) / max(1, totals["runs"] or 1)),
        "avg_confidence": round(float(totals["avg_conf"] or 0.0), 3),
        "verdicts": verdicts,
        "intake_states": intake_states,
        "top_domains": domains,
        "top_rules": sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True)[:8],
    }


# ==============================================================================
# 读取：退回流水
# ==============================================================================


def _hydrate_block(row: sqlite3.Row) -> dict[str, Any]:
    item = {k: row[k] for k in row.keys()}
    for field in _BLOCK_JSON_FIELDS:
        item[field] = _loads(item.get(field), [])
    item["product_snapshot"] = _loads(item.get("product_snapshot"), {})
    item["reason_count"] = len(item["reasons"])
    return item


def _block_where(
    reason: str | None = None,
    source: str | None = None,
    case_id: str | None = None,
    since_ts: float | None = None,
) -> tuple[str, list[Any]]:
    where: list[str] = []
    args: list[Any] = []
    if reason:
        # reasons 存 JSON 数组文本，按成因筛就是一次子串匹配；成因码是有限枚举，
        # 不带分隔符匹配不会误伤（MISSING_REQUIRED_FIELD 不是别的码的子串）。
        where.append("reasons LIKE ?")
        args.append(f'%"{reason.strip()}"%')
    if source:
        where.append("source = ?")
        args.append(source)
    if case_id:
        where.append("case_id = ?")
        args.append(case_id)
    if since_ts:
        where.append("ts >= ?")
        args.append(float(since_ts))
    return (" WHERE " + " AND ".join(where) if where else ""), args


def list_blocks(
    limit: int = 50,
    reason: str | None = None,
    source: str | None = None,
    case_id: str | None = None,
    since_ts: float | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """按条件倒序取退回流水；重复提交要看得出一行属于哪一堆，所以顺手带上同摘要的命中次数。"""
    init_db(db_path)
    clause, args = _block_where(reason, source, case_id, since_ts)
    sql = "SELECT * FROM intake_blocks" + clause + " ORDER BY ts DESC, block_id DESC LIMIT ?"
    conn = _connect(db_path)
    try:
        rows = [_hydrate_block(r) for r in conn.execute(sql, args + [int(limit)]).fetchall()]
        counts = {r["product_digest"]: int(r["n"]) for r in conn.execute(
            "SELECT product_digest, COUNT(*) AS n FROM intake_blocks GROUP BY product_digest").fetchall()}
    finally:
        conn.close()
    for item in rows:
        item["same_text_submissions"] = counts.get(item["product_digest"], 1)
    return rows


def get_block(block_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM intake_blocks WHERE block_id = ?", (block_id,)).fetchone()
        return _hydrate_block(row) if row else None
    finally:
        conn.close()


def block_stats(
    source: str | None = None,
    since_ts: float | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """退回流水的聚合读数：条数、成因分布、重复提交、按类目 Top、多成因条数。

    `repeat_rows` 的口径要说清：同一份文案摘要（`product_digest`，只覆盖六个文本字段，
    不含图片与卖家引用）在退回流水里出现 ≥2 次时，计入"重复提交"的行数是 n-1。
    """
    init_db(db_path)
    clause, args = _block_where(None, source, None, since_ts)
    conn = _connect(db_path)
    try:
        totals = conn.execute(
            f"""SELECT COUNT(*) AS blocks,
                      MIN(at) AS first_at,
                      MAX(at) AS last_at,
                      COALESCE(SUM(CASE WHEN pipeline_version = '' THEN 1 ELSE 0 END), 0) AS no_version
               FROM intake_blocks{clause}""",
            args,
        ).fetchone()
        rows = conn.execute("SELECT reasons, product_digest FROM intake_blocks" + clause, args).fetchall()
        cats = conn.execute(
            "SELECT product_snapshot, COUNT(*) AS n FROM intake_blocks" + clause + " GROUP BY product_digest", args
        ).fetchall()
        by_source = {str(r["source"] or "(未标注)"): int(r["n"]) for r in conn.execute(
            "SELECT source, COUNT(*) AS n FROM intake_blocks GROUP BY source ORDER BY n DESC", args).fetchall()}
    finally:
        conn.close()

    reasons: dict[str, int] = {}
    multi = 0
    digests: dict[str, int] = {}
    for row in rows:
        for code in _loads(row["reasons"], []):
            reasons[str(code)] = reasons.get(str(code), 0) + 1
        if len(_loads(row["reasons"], [])) > 1:
            multi += 1
        digests[str(row["product_digest"])] = digests.get(str(row["product_digest"]), 0) + 1

    return {
        "blocks": int(totals["blocks"] or 0),
        "first_at": str(totals["first_at"] or ""),
        "last_at": str(totals["last_at"] or ""),
        "rows_without_version": int(totals["no_version"] or 0),
        "reasons": dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        "multi_reason_rows": multi,
        "distinct_texts": len(digests),
        "repeat_rows": sum(n - 1 for n in digests.values()),
        "max_repeats": max(digests.values(), default=0),
        "by_source": by_source,
    }


def delete_blocks(source: str | None = None, db_path: Path | None = None) -> int:
    """按来源清理退回流水（自检与演示跑批用完的回撤）。不传 source 就全清。"""
    init_db(db_path)
    conn = _connect(db_path)
    try:
        if source:
            cur = conn.execute("DELETE FROM intake_blocks WHERE source = ?", (source,))
        else:
            cur = conn.execute("DELETE FROM intake_blocks")
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


# ==============================================================================
# 自检
# ==============================================================================


def _selftest() -> None:
    """不依赖 agent、不碰真实库的建表/读写/改判闭环验证（用临时文件）。"""
    import tempfile

    from agent.core import EVENT_TYPES as CORE_EVENT_TYPES

    assert set(EVENT_TYPES) == set(CORE_EVENT_TYPES), "db.database 与 agent.core 的事件类型清单不一致"

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.db"
        run = {
            "run_id": "deadbeef00000001",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mode": "demo",
            "status": "done",
            "verdict": "review",
            "severity": "high",
            "confidence": 0.45,
            "cited_rule_ids": ["R-AIGC-003"],
            "tools_used": ["rule_matcher"],
            "models_used": {"reasoning": "local-rule-fallback"},
            "product_snapshot": {"title": "自检商品"},
            "result_json": {"risk_domain": "AI生成内容合规风险", "violation_type": "自检", "suggested_fix": "无"},
            "errors": [],
            "llm_calls": 0,
            "json_retries": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "duration_ms": 12,
            # 放行的那一半也要留痕：闸门结论不落库，audit_runs 就只剩结论、看不出这次提交经过校验
            "intake": {"blocked": False, "form": "physical", "reasons": [], "missing_fields": [],
                       "image_state": "present", "image_detail": [],
                       "claims": {"elements": ["CPC"], "missing_materials": [], "missing_statements": ["责任人"],
                                  "documents_state": "declared", "applicability": "清单内", "blocked": False}},
        }
        steps = [
            {"step_no": 1, "event_type": "input", "node": "load_product", "content": {"title": "自检商品"}, "latency_ms": 1, "at": run["started_at"]},
            {"step_no": 2, "event_type": "output", "node": "finalize_audit", "content": {"verdict": "review"}, "latency_ms": 1, "at": run["started_at"]},
        ]
        assert save_run(run, steps, db_path=path) == run["run_id"]
        assert save_run(run, steps, db_path=path) == run["run_id"], "重复 run_id 应覆盖而不是报错或翻倍"
        assert len(get_steps(run["run_id"], db_path=path)) == 2
        assert get_run(run["run_id"], db_path=path)["effective_verdict"] == "review"

        assert set_human_review(run["run_id"], "reject", "自检改判", db_path=path) is True
        after = get_run(run["run_id"], db_path=path)
        assert after["effective_verdict"] == "reject" and after["overridden"] is True, "人工改判应优先于模型原判"
        assert after["verdict"] == "review", "模型原判必须保留，用于准确率回归"
        assert list_runs(verdict="reject", db_path=path) and not list_runs(verdict="pass", db_path=path)
        stats = aggregate(db_path=path)
        assert stats["runs"] == 1 and stats["reviewed"] == 1 and stats["verdicts"].get("reject") == 1
        assert stats["top_rules"] == [("R-AIGC-003", 1)]
        # 放行留痕：改判后仍是 pass，且清单读数按 JSON 还原
        assert stats["intake_states"] == {"pass": 1}, f"闸门留痕分布不对：{stats['intake_states']}"
        traced = get_run(run["run_id"], db_path=path)
        assert traced["intake_state"] == "pass" and traced["intake_claims"]["elements"] == ["CPC"]

        assert delete_run(run["run_id"], db_path=path) == 1
        assert get_run(run["run_id"], db_path=path) is None
        assert get_steps(run["run_id"], db_path=path) == [], "级联删除应清掉步骤"

        # ---- 退回流水：经 audit_sink 同一路口进来，只能落 intake_blocks ----
        blocked = {
            "status": "intake_blocked", "source": "selftest", "mode": "demo", "case_id": "ST-B1",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "block_id": "blockselftest001",
            "product_snapshot": {"title": "木质拼图", "category": "玩具/拼图", "description": "d", "attributes": "a"},
            "image_refs": [],
            "pipeline_version": "scope6+intake3+seller1+reuse1",
            "intake": {
                "blocked": True, "form": "physical", "form_basis": "无形态字段，按实体处理（图片为必录项）",
                "reasons": ["NO_MAIN_IMAGE", "MISSING_MANDATORY_CLAIM", "MISSING_MANDATORY_STATEMENT"],
                "missing_fields": [],
                "image_state": "absent", "image_detail": [],
                "claims": {"elements": ["CPC", "小零件警告"], "missing_materials": ["CPC"],
                           "missing_statements": ["小零件警告"], "block_causes": ["MISSING_MANDATORY_CLAIM", "MISSING_MANDATORY_STATEMENT"],
                           "documents_state": "declared", "applicability": "清单内"},
            },
        }
        assert save_run(blocked, [], db_path=path) == "blockselftest001"
        assert aggregate(db_path=path)["runs"] == 0, "被拦提交不得写进结论表（此时 audit_runs 应为空）"
        conn = _connect(path)
        try:
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(intake_blocks)")}
        finally:
            conn.close()
        leaked = {"verdict", "severity", "confidence", "result_json", "total_tokens", "run_id"} & cols
        assert not leaked, f"退回表出现了结论面字段：{sorted(leaked)}"

        same_text = {**blocked, "block_id": "blockselftest002", "source": "selftest2"}
        assert save_block(same_text, db_path=path) == "blockselftest002"
        got = list_blocks(db_path=path)
        assert len(got) == 2 and all(g["reason_count"] == 3 for g in got)
        assert got[0]["same_text_submissions"] == 2, "同一份文案被退回两次要能被看出来"
        assert list_blocks(reason="MISSING_MANDATORY_CLAIM", db_path=path)
        assert list_blocks(reason="MISSING_MANDATORY_STATEMENT", db_path=path), "文字档成因要能单独筛出来"
        assert list_blocks(source="selftest2", db_path=path) and not list_blocks(case_id="NOPE", db_path=path)
        st = block_stats(db_path=path)
        assert st["blocks"] == 2 and st["distinct_texts"] == 1 and st["repeat_rows"] == 1 and st["max_repeats"] == 2
        assert st["multi_reason_rows"] == 2 and st["reasons"]["NO_MAIN_IMAGE"] == 2
        assert get_block("blockselftest001", db_path=path)["image_state"] == "absent"
        for bad in ({"verdict": "pass", "run_id": "x"}, {"status": "done", "blocked": False}):
            try:
                save_block(bad, db_path=path)
            except ValueError:
                pass
            else:
                raise AssertionError("带结论的记录不该写进退回表")
        assert delete_blocks(source="selftest", db_path=path) == 1
        assert block_stats(db_path=path)["blocks"] == 1

        # ---- 复用短路的库侧：命中判据、reused_from 留痕、复用行不进统计 ----
        def mk_live(rid: str, started: str, **over: Any) -> dict[str, Any]:
            rec = {
                "run_id": rid, "started_at": started, "finished_at": started,
                "mode": "live", "status": "done", "verdict": "reject", "severity": "high",
                "confidence": 0.9, "llm_calls": 3, "json_retries": 0, "input_tokens": 6000,
                "output_tokens": 3000, "total_tokens": 9000, "duration_ms": 12000, "errors": [],
                "cited_rule_ids": ["R-IMG-006"], "image_refs": [],
                # 无图 + 有档案引用 → 键里既有卖家又不会被判 reuse=no，自检不依赖磁盘上的图片文件
                "product_snapshot": {"title": "复用自检商品", "seller_ref": "S-SELFTEST", "images": []},
                "result_json": {"verdict": "reject", "risk_domain": "图片与内容规范"},
                "intake": {"blocked": False, "form": "physical", "reasons": []},
            }
            rec.update(over)
            return rec

        base = mk_live("deadbeef000000a1", "2026-11-29T09:00:00+08:00")
        assert save_run(base, [], db_path=path) == base["run_id"]
        key = str(get_run(base["run_id"], db_path=path)["content_key"])
        assert key and "reuse=no" not in key, f"自检行本该可复用，键却成了：{key!r}"
        assert find_reuse_candidate(key, db_path=path)["run_id"] == base["run_id"], "该命中时没命中"
        assert find_reuse_candidate("", db_path=path) is None
        assert find_reuse_candidate("ck1|live|reuse=no", db_path=path) is None, "缺信息的键不该进库比对"

        # 更新的未改判行胜出；一旦旧行被真人改过判，改判行胜出（口径＝人工结论优先）
        newer = mk_live("deadbeef000000a2", "2026-11-29T15:00:00+08:00")
        assert save_run(newer, [], db_path=path) == newer["run_id"]
        assert find_reuse_candidate(key, db_path=path)["run_id"] == newer["run_id"], "没改判时应取最近一次"
        assert set_human_review(base["run_id"], "review", "自检：复用应带上人审口径", db_path=path)
        assert find_reuse_candidate(key, db_path=path)["run_id"] == base["run_id"], "改过判的旧行必须优先"

        # 五种不合格的历史行逐个单独验：每种都得让命中落空
        for i, (tag, over) in enumerate({
            "demo 结论": {"mode": "demo"},
            "零调用兜底": {"llm_calls": 0},
            "零置信兜底": {"confidence": 0.0},
            "额度挂了的 live": {"errors": ["llm_402:Insufficient Balance"]},
            "本身就是复用行": {"reused_from": base["run_id"]},
        }.items()):
            save_run(mk_live(f"deadbeef000000e{i}", "2026-11-29T16:00:00+08:00", **over), [], db_path=path)
        conn = _connect(path)
        try:
            conn.execute("DELETE FROM audit_runs WHERE run_id IN (?, ?)", (base["run_id"], newer["run_id"]))
            conn.commit()
        finally:
            conn.close()
        assert find_reuse_candidate(key, db_path=path) is None, "demo／零调用／零置信／402／复用行都被当成了结论"
        for i in range(5):
            delete_run(f"deadbeef000000e{i}", db_path=path)

        # 非致命错误（图片抓取超时）不影响复用：只挡额度与鉴权这一类
        save_run(mk_live("deadbeef000000a3", "2026-11-29T17:00:00+08:00",
                         errors=["image_fetch_timeout: samples/x.png"]), [], db_path=path)
        assert find_reuse_candidate(key, db_path=path)["run_id"] == "deadbeef000000a3", "非致命告警把复用误杀了"

        # 复用行落库：零成本、带 reused_from、不进任何成本统计
        save_run({"run_id": "deadbeef000000b1", "started_at": "2026-11-29T17:30:00+08:00",
                  "finished_at": "2026-11-29T17:30:00+08:00", "mode": "reused", "status": "done",
                  "verdict": "review", "severity": "medium", "confidence": 0.9, "llm_calls": 0,
                  "json_retries": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                  "duration_ms": 0, "errors": [], "reused_from": base["run_id"], "step_count": 0,
                  "image_refs": [], "cited_rule_ids": ["R-IMG-006"],
                  "product_snapshot": base["product_snapshot"],
                  "result_json": {"verdict": "review"},
                  "intake": {"blocked": False, "form": "physical", "reasons": []}}, [], db_path=path)
        agg = aggregate(db_path=path)
        assert agg["runs"] == 1 and agg["reused"] == 1, f"复用行混进了真审统计：{agg['runs']}/{agg['reused']}"
        assert agg["total_tokens"] == 9000, f"成本只该算真审那一条：{agg['total_tokens']}"
        assert agg["intake_states"] == {"pass": 1}, f"闸门分布被复用行污染：{agg['intake_states']}"
        assert "deadbeef000000b1" not in {r["run_id"] for r in list_runs(limit=50, mode="live", db_path=path)}
        assert [r["run_id"] for r in list_runs(limit=50, mode="reused", db_path=path)] == ["deadbeef000000b1"]

        print("[OK] db.database 自检通过：建表 / 幂等写入 / 人工改判优先 / 筛选 / 统计 / 级联删除 / "
              "拦截只落 intake_blocks（结论表零行、无结论字段、重复提交可查） / "
              "复用短路五格准入 + reused_from 留痕 + 复用行不进成本统计")


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="GUARD-Agent 审计库自检")
    parser.add_argument("--selftest", action="store_true", help="临时库闭环验证（不碰真实数据）")
    parser.add_argument("--stats", action="store_true", help="打印真实库概览")
    parser.add_argument("--tail", type=int, default=0, help="列出最近 N 条审核")
    parser.add_argument("--show", metavar="RUN_ID", help="打印某次审核的全部步骤")
    parser.add_argument("--blocks", type=int, default=0, help="列出最近 N 条前置校验退回")
    parser.add_argument("--block-stats", action="store_true", help="打印退回流水的聚合读数")
    args = parser.parse_args()

    print(f"sqlite={SETTINGS.sqlite_path}")
    if args.selftest or not (args.stats or args.tail or args.show or args.blocks or args.block_stats):
        _selftest()
    if args.stats:
        for key, value in aggregate().items():
            print(f"{key:<16}: {value}")
    if args.block_stats:
        for key, value in block_stats().items():
            print(f"{key:<20}: {value}")
    if args.blocks:
        for item in list_blocks(limit=args.blocks):
            print(f"  {item['at']}  {item['block_id']}  [{item['source'] or '-'}]  "
                  f"{'/'.join(item['reasons'])}  同文案累计 {item['same_text_submissions']} 次")
    if args.tail:
        for item in list_runs(limit=args.tail):
            print(f"  {item['started_at']}  {item['run_id']}  [{item['mode']}]  "
                  f"{item['effective_verdict']}{'(改判)' if item['overridden'] else ''} "
                  f"{item['severity']} conf={item['confidence']} {item['risk_domain'][:24]}")
    if args.show:
        for step in get_steps(args.show):
            print(f"  #{step['step_no']:>2} [{step['event_type']:<11}] {step['node']:<16} {str(step['content'])[:110]}")


if __name__ == "__main__":
    _cli()
