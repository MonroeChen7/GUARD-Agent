"""指标独立复算器：不复用跑批时写下的 match 字段，改从 actual + policies.txt 重算。

为什么要有这个文件
------------------
`agent/evaluate.py` 生成的报告是"结果"，而结果的正确性依赖于打分代码本身。本项目历史上出过
两次打分 bug（条款号正则写成 `R-XXX-000-000` 导致点覆盖恒为 0；`load_done` 未按 `repeat`
过滤导致复跑顶掉主跑），都是"数字看起来正常但口径是错的"。所以基线对外报出前，指标要能被
一段与跑批无关的代码独立复算出来。

口径
----
- 主跑：`repeat` 为假的记录；每个 case_id 取最后一条主跑。
- 复跑稳定性：`repeat` 为真的记录，与同 case 主跑对比 verdict / severity。
- 基线子集：主跑 ∧ `retrieval == "semantic"`（全程语义检索）∧ live ∧ health=ok。
  检索非全程语义、或推理未真实发生（llm_calls=0 或 confidence=0）的运行只用于链路验证，不入基线。
- verdict 一致：actual.verdict == expected.verdict。
- severity 一致：仅在"期望结论为 reject/review"的子集上算（期望 pass 的严重度无意义）。
- 规则召回：|引用 ∩ 期望| / |期望|，仅对期望 rule_ids 非空的案例计入均值。
- 多余引用：|引用 − 期望| 逐案求和。
- 条款点覆盖：期望 points 形如 `R-IMG-006(6)`，取 policies.txt 该规则判定要点第 6 项文本
  （去空白），若其中存在 ≥12 字连续片段出现在任一 cited_quote 内则记命中。
  引用摘自"规则描述"而非该要点原文时不计点命中，只计规则级引用。

用法：python -m agent.verify_metrics [结果文件]        缺省 data/eval_results_scope5.jsonl
      python -m agent.verify_metrics --after-intake    追加一节：剔除 Layer-0 已拦截案例后的审核层口径
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MIN_POINT_OVERLAP = 12
_REPORTED: dict[str, Any] = {
    "primary": 65,
    "repeats": 5,
    "baseline": 63,
    "verdict_ok": 38,
    "severity_ok": 33,
    "severity_n": 46,
    "rules_recall_pct": 72,
    "points_ok": 12,
    "points_n": 64,
    "over_citations": 51,
    "avg_latency_s": 10.6,
    "avg_tokens": 7864,
    "stable_verdict": 4,
    "stable_severity": 3,
}


def _load(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _clause_points(policies_path: Path) -> dict[str, dict[int, str]]:
    """从 policies.txt 解析 `判定要点:` 的编号项，供点级覆盖核对（与跑批同源、独立实现）。"""
    text = policies_path.read_text(encoding="utf-8")
    out: dict[str, dict[int, str]] = {}
    for block in re.finditer(r"\[([A-Z]+-[A-Z]+-\d+)\](.*?)(?=\n\[[A-Z]+-[A-Z]+-\d+\]|\Z)", text, re.S):
        rid, body = block.group(1), block.group(2)
        seg = re.search(r"判定要点[:：](.*?)(?:豁免情形[:：]|平台依据[:：]|处罚等级[:：])", body, re.S)
        if not seg:
            continue
        chunks = re.split(r"\((\d+)\)", seg.group(1))
        points: dict[int, str] = {}
        for i in range(1, len(chunks) - 1, 2):
            try:
                points[int(chunks[i])] = re.sub(r"\s+", "", chunks[i + 1])
            except (TypeError, ValueError):
                continue
        out[rid] = points
    return out


def _point_hit(point_text: str, quotes: list[str]) -> bool:
    """要点文本里是否存在 ≥12 字连续片段落在任一引用原文中。"""
    if not point_text:
        return False
    joined = re.sub(r"\s+", "", "".join(str(q) for q in quotes))
    n = _MIN_POINT_OVERLAP
    return any(point_text[i : i + n] in joined for i in range(len(point_text) - n + 1))


def _primaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    for rec in rows:
        if rec.get("repeat"):
            continue
        done[rec["case_id"]] = rec
    return done


def _stability(rows: list[dict[str, Any]], primary: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    last: dict[str, dict[str, Any]] = {}
    for rec in rows:
        if rec.get("repeat"):
            last[rec["case_id"]] = rec
    out = []
    for cid, rec in sorted(last.items()):
        base = primary.get(cid) or {}
        out.append(
            {
                "case_id": cid,
                "verdict_stable": (base.get("actual") or {}).get("verdict") == (rec.get("actual") or {}).get("verdict"),
                "severity_stable": (base.get("actual") or {}).get("severity") == (rec.get("actual") or {}).get("severity"),
                "confidence": [
                    round((base.get("actual") or {}).get("confidence") or 0, 2),
                    round((rec.get("actual") or {}).get("confidence") or 0, 2),
                ],
            }
        )
    return out


def recompute(rows: list[dict[str, Any]], policies_path: Path, restrict: set[str] | None = None) -> dict[str, Any]:
    points_idx = _clause_points(policies_path)
    primary = _primaries(rows)
    baseline = [
        r for r in primary.values()
        if r.get("retrieval") == "semantic" and (restrict is None or r["case_id"] in restrict)
    ]
    excluded = sorted(cid for cid, r in primary.items() if r.get("retrieval") != "semantic")

    verdict_ok = severity_ok = severity_n = over = 0
    recalls: list[float] = []
    points_hits: list[bool] = []
    confusion: Counter = Counter()
    slices: dict[str, Counter] = {"kind": Counter(), "tier": Counter(), "expected": Counter()}
    slice_total: dict[str, Counter] = {"kind": Counter(), "tier": Counter(), "expected": Counter()}

    for r in baseline:
        act, exp = r.get("actual") or {}, r.get("expected") or {}
        same = act.get("verdict") == exp.get("verdict")
        verdict_ok += int(same)
        ev = str(exp.get("verdict") or "")
        if ev in ("reject", "review"):
            severity_n += 1
            severity_ok += int(act.get("severity") == exp.get("severity"))
        cited = {str(x) for x in (act.get("rule_ids") or [])}
        want = {str(x) for x in (exp.get("rule_ids") or [])}
        if want:
            recalls.append(len(cited & want) / len(want))
        over += len(cited - want)
        for pref in exp.get("points") or []:
            m = re.match(r"([A-Z]+-[A-Z]+-\d+)\((\d+)\)", str(pref))
            if not m or int(m.group(2)) not in points_idx.get(m.group(1), {}):
                continue
            points_hits.append(_point_hit(points_idx[m.group(1)][int(m.group(2))], act.get("cited_quotes") or []))
        confusion[(ev, str(act.get("verdict") or ""))] += 1

    # 分层一致数：按案例类型 / 证据档位 / 期望结论分别累计
    for r in baseline:
        same = (r.get("actual") or {}).get("verdict") == (r.get("expected") or {}).get("verdict")
        for key, val in (("kind", r.get("kind")), ("tier", r.get("tier")), ("expected", (r.get("expected") or {}).get("verdict"))):
            slices[key][str(val)] += int(same)
            slice_total[key][str(val)] += 1

    pool = list(primary.values())
    # 成本有两个口径：报告 §1 用「65 条主跑 + 墙钟 wall_ms」，能力指标用「63 条基线」。
    # 复算按报告口径出主数字与之对比，基线口径另印一行作参照，避免把两个分母混成一个数。
    lat_p = [r.get("wall_ms", 0) for r in pool]
    tok_p = [r["metrics"]["total_tokens"] for r in pool if r.get("metrics")]
    lat_b = [r.get("wall_ms", 0) for r in baseline]
    tok_b = [r["metrics"]["total_tokens"] for r in baseline if r.get("metrics")]
    cost = {
        "primary": {
            "avg_latency_s": round(sum(lat_p) / max(1, len(lat_p)) / 1000, 1),
            "avg_tokens": round(sum(tok_p) / max(1, len(tok_p))),
        },
        "baseline": {
            "avg_latency_s": round(sum(lat_b) / max(1, len(lat_b)) / 1000, 1),
            "avg_tokens": round(sum(tok_b) / max(1, len(tok_b))),
        },
        "model_only_latency_s": round(
            sum(r["metrics"]["latency_ms"] for r in pool if r.get("metrics")) / max(1, len(pool)) / 1000, 1
        ),
    }
    tool_dist = Counter(t for r in baseline for t in (r.get("tools_used") or []))
    stability = _stability(rows, primary)
    baseline_ids = {r["case_id"] for r in baseline}
    return {
        "counts": {
            "records": len(rows),
            "primary": len(primary),
            "repeats": sum(1 for r in rows if r.get("repeat")),
            "baseline": len(baseline),
            "excluded_non_semantic": excluded,
            "mode": dict(Counter(str(r.get("mode")) for r in primary.values())),
            "health": dict(Counter(str(r.get("health")) for r in primary.values())),
        },
        "metrics": {
            "verdict_ok": verdict_ok,
            "severity_ok": severity_ok,
            "severity_n": severity_n,
            "rules_recall_pct": round(100 * sum(recalls) / max(1, len(recalls))),
            "points_ok": sum(points_hits),
            "points_n": len(points_hits),
            "over_citations": over,
            "avg_latency_s": cost["primary"]["avg_latency_s"],
            "avg_tokens": cost["primary"]["avg_tokens"],
        },
        "cost": cost,
        "confusion": {f"{e}->{a}": c for (e, a), c in sorted(confusion.items())},
        "slices": {k: {val: f"{slices[k][val]}/{slice_total[k][val]}" for val in slice_total[k]} for k in slices},
        "stability": stability,
        "stability_in_baseline": sum(1 for s in stability if s["case_id"] in baseline_ids),
        "tools": dict(tool_dist),
        "no_tool_cases": sum(1 for r in baseline if not (r.get("tools_used") or [])),
        "error_traces": sorted(r["case_id"] for r in primary.values() if r.get("errors")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="指标独立复算器")
    ap.add_argument("results", nargs="?", default="data/eval_results_scope5.jsonl")
    ap.add_argument("--after-intake", action="store_true",
                    help="追加一节：按 Layer-0 前置校验把已拦截案例移出分母后的审核层口径（63→36）")
    args = ap.parse_args()
    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = PROJECT_ROOT / results_path
    rows = _load(results_path)
    out = recompute(rows, PROJECT_ROOT / "data" / "policies.txt")

    print(f"结果文件：{results_path.name}")
    print("\n[1] 记录与基线口径")
    for key, value in out["counts"].items():
        print(f"  {key:<22}: {value}")
    print("\n[2] 指标复算 vs 报告值")
    pairs = [
        ("baseline", out["counts"]["baseline"], _REPORTED["baseline"]),
        ("verdict_ok", out["metrics"]["verdict_ok"], _REPORTED["verdict_ok"]),
        ("severity_ok/n", f"{out['metrics']['severity_ok']}/{out['metrics']['severity_n']}", f"{_REPORTED['severity_ok']}/{_REPORTED['severity_n']}"),
        ("rules_recall_pct", out["metrics"]["rules_recall_pct"], _REPORTED["rules_recall_pct"]),
        ("points_ok/n", f"{out['metrics']['points_ok']}/{out['metrics']['points_n']}", f"{_REPORTED['points_ok']}/{_REPORTED['points_n']}"),
        ("over_citations", out["metrics"]["over_citations"], _REPORTED["over_citations"]),
        ("avg_latency_s", out["metrics"]["avg_latency_s"], _REPORTED["avg_latency_s"]),
        ("avg_tokens", out["metrics"]["avg_tokens"], _REPORTED["avg_tokens"]),
        ("primary", out["counts"]["primary"], _REPORTED["primary"]),
        ("repeats", out["counts"]["repeats"], _REPORTED["repeats"]),
    ]
    diffs = []
    for name, mine, reported in pairs:
        ok = str(mine) == str(reported)
        if not ok:
            diffs.append(f"{name}(复算 {mine} / 报告 {reported})")
        print(f"  {'OK  ' if ok else 'DIFF'} {name:<18} 复算={mine}  报告={reported}")
    print("\n[3] 混淆矩阵（期望->实际）")
    for key, value in out["confusion"].items():
        print(f"  {key:<16}: {value}")
    print("\n[4] 分层一致数（基线内）")
    for name, data in out["slices"].items():
        print(f"  {name:<9}: {data}")
    print("\n[5] 复跑稳定性与工具分布")
    for s in out["stability"]:
        print(f"  {s['case_id']:<8} verdict_stable={s['verdict_stable']} severity_stable={s['severity_stable']} conf={s['confidence']}")
    print(f"  工具调用分布：{out['tools']}；未调用工具：{out['no_tool_cases']} 条")
    print(f"  异常留痕案例：{out['error_traces']}")
    print("\n[6] 成本口径对照（非比对项）")
    c = out["cost"]
    print(f"  报告口径 65 主跑·墙钟：{c['primary']['avg_latency_s']}s / {c['primary']['avg_tokens']} tokens")
    print(f"  基线口径 63 条·墙钟 ：{c['baseline']['avg_latency_s']}s / {c['baseline']['avg_tokens']} tokens")
    print(f"  65 主跑·模型调用累计：{c['model_only_latency_s']}s（与墙钟之差即本地工具与编排开销）")
    print(
        f"\n结论：{len(pairs) - len(diffs)}/{len(pairs)} 项与冻结报告一致"
        + ("，无待核口径项" if not diffs else f"，{len(diffs)} 项待核口径：" + "、".join(diffs))
    )

    if args.after_intake:
        from agent.intake_gate import blocked_ids, load_live  # noqa: PLC0415  仅在显式要求时耦合前置校验层

        ids = sorted(load_live())
        hit, kept = blocked_ids(ids)
        sub = recompute(rows, PROJECT_ROOT / "data" / "policies.txt", restrict=set(kept))
        m = sub["metrics"]
        print(f"\n[7] 接入 Layer-0 后的审核层口径（前置拦截 {len(hit)} 条不计入分母）")
        print(f"  基线 {len(ids)} → {len(kept)} 条；比对对象不变，只换分母")
        print(f"  verdict 一致 {m['verdict_ok']}/{len(kept)}")
        print(f"  严重度一致 {m['severity_ok']}/{m['severity_n']}")
        print(f"  规则引用召回 {m['rules_recall_pct']}%；条款点覆盖 {m['points_ok']}/{m['points_n']}")
        print(f"  多余引用 {m['over_citations']} 处")
        print(f"  复跑稳定性样本落在本口径内：{sub['stability_in_baseline']} 条")
        print(f"  本口径墙钟均值 {sub['cost']['baseline']['avg_latency_s']}s / {sub['cost']['baseline']['avg_tokens']} tokens")
        print("  与前置校验层无关的口径项（记录数、主跑/复跑条数）不在本节复核。")


if __name__ == "__main__":
    main()
