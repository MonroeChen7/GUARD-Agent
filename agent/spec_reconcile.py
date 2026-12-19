"""申报字段事实 与 主图逐字读数 的量化对照（取证层，零 API、纯标准库）。

为什么需要这一格
----------------
判定层的证据纪律把"画面与字段之间的具体冲突"算甲档（`REVIEW_PROMPT` scope6 原文），但要让模型
真的引用得上，得有人在送审前把两边的数字对齐：图片取证只负责逐字列出画面可见文字，申报侧只有
自由文本，两者之间的单位差（cm／mm、ml／l、颗粒／pcs）、写法差（30x22x12 与 22×30×12）、
区间与单值差全靠模型临场换算，一旦算错就成了不可复核的"观感"。本模块把这段确定性工作从模型手里
拿走，产出可逐字回溯的对照结果：每条冲突都带着申报原文与画面原文。

保守方向是设计的一部分
----------------------
只有"申报侧该格只有一个取值"且"画面侧读数不含糊"时才允许出 `conflict`。画面里同时印着
30/35/40 三种规格、或申报写的是区间而画面给了另一个区间，一律判 `ambiguous`／`not_comparable`，
只提示不指认——图文不符一旦被判成甲档就是 reject 级事实，宁可少判也不能造出复核不了的数字。
尺寸多边形按**不计顺序**的元组比：被套 150x200 与画面 200×150 是同一件商品。

与 `agent/intake_gate.check_claims` 的分工
-----------------------------------------
清单核验器查的是"该写的标注有没有写进提交文字"（Layer-0，不经模型、只拦不判）；本模块查的是
"写进去的数字与画面上印着的数字对不对得上"（判定层取证，经 OCR 但对照本身零模型调用）。
两者都只产事实，不产结论。

复算：`venv\Scripts\python.exe -m agent.spec_reconcile`
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------
# 1. 单位表：按"量纲"分组，每组选一个基准单位，因子用于归一
# ----------------------------------------------------------------------------

_COUNT_UNITS = {
    "颗粒": 1, "颗": 1, "粒": 1, "片": 1, "件": 1, "个": 1, "只": 1, "支": 1, "张": 1,
    "组": 1, "套": 1, "枚": 1, "副": 1, "pcs": 1, "pc": 1, "piece": 1, "pieces": 1,
    "pack": 1, "pax": 1, "pairs": 2, "pair": 2, "双": 2,
}
_LENGTH_UNITS = {
    "mm": 1, "毫米": 1, "cm": 10.0, "厘米": 10.0, "dm": 100.0, "m": 1000.0, "米": 1000.0,
    "in": 25.4, "inch": 25.4, "inches": 25.4, "英寸": 25.4, "ft": 304.8, "feet": 304.8,
    "foot": 304.8, "英尺": 304.8,
}
_VOLUME_UNITS = {"ml": 1.0, "毫升": 1.0, "cc": 1.0, "cl": 10.0, "l": 1000.0, "升": 1000.0, "加仑": 3785.4}
_MASS_UNITS = {"mg": 0.001, "g": 1.0, "克": 1.0, "kg": 1000.0, "千克": 1000.0, "公斤": 1000.0, "oz": 28.35, "盎司": 28.35, "lb": 453.6, "lbs": 453.6, "磅": 453.6}
_POWER_UNITS = {"mw": 0.001, "w": 1.0, "瓦": 1.0, "kw": 1000.0, "千瓦": 1000.0}
_VOLT_UNITS = {"mv": 0.001, "v": 1.0, "伏": 1.0, "kv": 1000.0}
_CHARGE_UNITS = {"mah": 1.0, "ah": 1000.0}
_DURATION_UNITS = {
    "分钟": 1 / 1440, "min": 1 / 1440, "mins": 1 / 1440, "小时": 1 / 24, "hour": 1 / 24,
    "hours": 1 / 24, "hr": 1 / 24, "h": 1 / 24, "天": 1.0, "日": 1.0, "day": 1.0, "days": 1.0,
    "周": 7.0, "week": 7.0, "weeks": 7.0,
}
_AGE_UNITS = {"个月": 1 / 12, "月龄": 1 / 12, "岁": 1.0, "yr": 1.0, "yrs": 1.0, "year": 1.0, "years": 1.0}

# 量纲 → (中文名, 基准单位, 单位表)
_CLASSES: dict[str, tuple[str, str, dict[str, float]]] = {
    "count": ("数量", "pcs", _COUNT_UNITS),
    "length": ("尺寸", "mm", _LENGTH_UNITS),
    "volume": ("容量", "ml", _VOLUME_UNITS),
    "mass": ("净含量", "g", _MASS_UNITS),
    "power": ("功率", "w", _POWER_UNITS),
    "voltage": ("电压", "v", _VOLT_UNITS),
    "charge": ("电池容量", "mAh", _CHARGE_UNITS),
    "duration": ("时长", "天", _DURATION_UNITS),
    "age": ("适用年龄", "岁", _AGE_UNITS),
}

# 字段名 → 量纲提示，只用于给读数起名，不参与判定
_FIELD_HINTS = [
    (("适用年龄", "年龄段"), "age"),
    (("零件尺寸", "尺寸", "规格", "长宽高", "高度", "长度", "宽度", "厚度", "直径"), "length"),
    (("净含量", "重量", "净重"), "mass"),
    (("容量", "容积"), "volume"),
    (("功率",), "power"),
    (("电压",), "voltage"),
    (("电池容量", "续航"), "duration"),
    (("数量", "件数", "片数"), "count"),
]

_ASCII_ONLY = re.compile(r"^[0-9A-Za-z]+$")
_NUM = r"\d+(?:[.,]\d+)?"
_XSEP = r"[x×*X]"
_RSEP = r"[-~–—至到]"


def _unit_alt(units: Any) -> str:
    """把单位拼成 alternation：长词优先（"个月"要先于"个"、"毫升"先于"升"），
    ASCII 单位要求后面不接字母数字（免得 "50ml" 里的 "l" 或 "100 lines" 被当成单位）。"""
    keys = sorted(units, key=lambda u: (-len(u), u))
    out = []
    for k in keys:
        esc = re.escape(k)
        out.append(esc + r"(?![0-9A-Za-z])" if _ASCII_ONLY.match(k) else esc)
    return "|".join(out)


_LENGTH_ALT = _unit_alt(_LENGTH_UNITS)
# 区间与单值走"全量纲合并、最长单位优先"的一条 alternation：分组跑的话，"3 个月"会先被
# 数量档的"个"吃掉（"个"后面接中文不触发 ASCII 边界），适用年龄这一档就永远读不出事实。
_ALL_UNIT_ALT = _unit_alt([u for table in _CLASSES.values() for u in table[2]])
_UNIT_CLS: dict[str, str] = {}
for _cls, (_cn, _base, _table) in _CLASSES.items():
    for _u in _table:
        _UNIT_CLS.setdefault(_u.lower(), _cls)


def _to_float(token: str | None) -> float | None:
    t = str(token or "").strip()
    if not t:
        return None
    if "," in t and re.fullmatch(r"\d{1,3}(?:,\d{3})+", t):  # 1,000 / 12,500 这类千分位
        t = t.replace(",", "")
    elif "," in t:  # 1,5 这类欧式小数
        t = t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def _cls_of_unit(unit: str) -> str | None:
    return _UNIT_CLS.get(str(unit).lower()) or _UNIT_CLS.get(str(unit))


def _factor(cls: str, unit: str) -> float:
    table = _CLASSES[cls][2]
    return table.get(unit, table.get(unit.lower(), 1.0))


def parse_facts(text: str, field: str = "") -> list[dict[str, Any]]:
    """从一段文字里解析量化事实。同一文本上按 多边形 → 区间 → 单值 依次消化，已吃掉的片段打掩码。"""
    blob = str(text or "")
    if not blob.strip():
        return []
    facts: list[dict[str, Any]] = []
    mask = [False] * len(blob)

    def _span_free(a: int, b: int) -> bool:
        return not any(mask[a:b])

    def _consume(a: int, b: int) -> None:
        for i in range(a, b):
            mask[i] = True

    # 1) 多边形尺寸：30x22x12cm / 80×40 厘米
    for m in re.finditer(rf"({_NUM})\s*{_XSEP}\s*({_NUM})(?:\s*{_XSEP}\s*({_NUM}))?\s*({_LENGTH_ALT})", blob, re.IGNORECASE):
        if not _span_free(m.start(), m.end()):
            continue
        nums = [_to_float(m.group(i)) for i in (1, 2, 3)]
        vals = [v for v in nums if v is not None]
        unit = m.group(4)
        facts.append({
            "cls": "length", "kind": "tuple", "raw": m.group(0).strip(), "field": field,
            "unit": unit, "values": [round(v * _factor("length", unit), 4) for v in vals],
        })
        _consume(m.start(), m.end())

    # 2) 区间：1-2cm / 30~50ml / 12-24 个月
    for m in re.finditer(rf"({_NUM})\s*{_RSEP}\s*({_NUM})\s*({_ALL_UNIT_ALT})", blob, re.IGNORECASE):
        if not _span_free(m.start(), m.end()):
            continue
        a, b = _to_float(m.group(1)), _to_float(m.group(2))
        unit = m.group(3)
        cls = _cls_of_unit(unit)
        if a is None or b is None or cls is None:
            continue
        lo, hi = sorted((a * _factor(cls, unit), b * _factor(cls, unit)))
        facts.append({
            "cls": cls, "kind": "range", "raw": m.group(0).strip(), "field": field,
            "unit": unit, "values": [round(lo, 4), round(hi, 4)],
        })
        _consume(m.start(), m.end())

    # 3) 单值：400ml / 120 颗粒 / 3 岁以上
    for m in re.finditer(rf"({_NUM})\s*({_ALL_UNIT_ALT})", blob, re.IGNORECASE):
        if not _span_free(m.start(), m.end()):
            continue
        v = _to_float(m.group(1))
        unit = m.group(2)
        cls = _cls_of_unit(unit)
        if v is None or cls is None:
            continue
        facts.append({
            "cls": cls, "kind": "single", "raw": m.group(0).strip(), "field": field,
            "unit": unit, "values": [round(v * _factor(cls, unit), 4)],
        })
        _consume(m.start(), m.end())

    for f in facts:
        f["cls_cn"] = _CLASSES[f["cls"]][0]
        f["base"] = _CLASSES[f["cls"]][1]
    facts.sort(key=lambda f: blob.find(f["raw"]))
    return facts


def declared_facts(product: dict[str, Any]) -> list[dict[str, Any]]:
    """申报侧：只读显式字段清单（与 `agent/core._product_text` 同一批字段），不碰 seller_ref。"""
    out: list[dict[str, Any]] = []
    for field, label in (("title", "标题"), ("description", "详情描述"), ("category", "类目")):
        out += parse_facts(str(product.get(field) or ""), label)
    attrs = product.get("attributes")
    segs: list[tuple[str, str]] = []
    if isinstance(attrs, dict):
        segs = [(str(k), str(v)) for k, v in attrs.items()]
    elif isinstance(attrs, str) and attrs.strip():
        for seg in re.split(r"[;；\n]", attrs):
            if not seg.strip():
                continue
            k, sep, v = seg.partition(":")
            if not sep:
                k, sep, v = seg.partition("：")
            segs.append((k.strip() if sep else "", seg.strip()))
    for key, val in segs:
        named = parse_facts(val, f"SKU属性·{key or '未命名'}")
        if not named and not key:
            named = parse_facts(val, "SKU属性")
        out += named
        # 属性名里的量纲提示（如"净含量:30"没带单位）——有单位时上面已解析，无单位时按提示补齐
        if not named and key:
            hint = next((c for keys, c in _FIELD_HINTS if any(k2 in key for k2 in keys)), None)
            for num in re.findall(_NUM, val):
                v = _to_float(num)
                if hint and v is not None:
                    out.append({
                        "cls": hint, "cls_cn": _CLASSES[hint][0], "base": _CLASSES[hint][1],
                        "kind": "single", "raw": f"{key}:{num}", "field": f"SKU属性·{key}",
                        "unit": _CLASSES[hint][1], "values": [v], "unit_from_hint": True,
                    })
    return out


def _split_image_prefix(line: str) -> tuple[str | None, str]:
    m = re.match(r"^\s*image\[(\d+)\]\s*[:：]\s*(.*)$", str(line or ""), re.DOTALL)
    return (m.group(1), m.group(2)) if m else (None, str(line or ""))


def observed_facts(visible_texts: list[str]) -> list[dict[str, Any]]:
    """画面侧：只吃 image_text_extractor 逐字读出的行，来源与序号原样保留。"""
    out: list[dict[str, Any]] = []
    for line in visible_texts or []:
        idx, body = _split_image_prefix(line)
        for f in parse_facts(body, f"画面 image[{idx}]" if idx is not None else "画面"):
            f["image_index"] = idx
            f["source_line"] = body.strip()[:200]
            out.append(f)
    return out


# ----------------------------------------------------------------------------
# 对照
# ----------------------------------------------------------------------------

# 容差与保守开关。selftest 的定向变异就是逐条改这些值，证明判据可被判错。
_CFG: dict[str, Any] = {
    "len_abs_mm": 0.5,       # 尺寸允许的绝对误差（mm）
    "len_rel": 0.01,         # 尺寸允许的相对误差
    "num_rel": 0.0,          # 数量／净含量等计数型要求同值；>0 即允许按比例偏差
    "order_insensitive": True,   # 多边形尺寸不计顺序
    "ambiguous_blocks": True,    # 画面给出多个不同取值时不指认冲突
    "range_inside_ok": True,     # 单值落在画面区间内算一致
    "cross_unit_ok": True,       # 跨单位换算（cm↔mm、ml↔l）；关掉即按原单位面值比
}


def _within(a: float, b: float, cls: str, cfg: dict[str, Any]) -> bool:
    if cls == "length":
        tol = max(float(cfg.get("len_abs_mm", 0.0)), abs(a) * float(cfg.get("len_rel", 0.0)))
    else:
        tol = abs(a) * float(cfg.get("num_rel", 0.0))
    return abs(a - b) <= tol + 1e-9


def _cmp_pair(d: dict[str, Any], o: dict[str, Any], cfg: dict[str, Any]) -> str:
    """两个同量纲事实的比对结论。"""
    if not cfg.get("cross_unit_ok", True) and (d.get("unit", "").lower() != o.get("unit", "").lower()):
        return "not_comparable"
    if d["kind"] == "tuple" or o["kind"] == "tuple":
        if d["kind"] != "tuple" or o["kind"] != "tuple" or len(d["values"]) != len(o["values"]):
            return "not_comparable"
        dv, ov = list(d["values"]), list(o["values"])
        if cfg.get("order_insensitive", True):
            dv, ov = sorted(dv), sorted(ov)
        ok = all(_within(a, b, "length", cfg) for a, b in zip(dv, ov))
        return "consistent" if ok else "conflict"
    if d["kind"] == "range" or o["kind"] == "range":
        if d["kind"] == "range" and o["kind"] == "range":
            same = _within(d["values"][0], o["values"][0], d["cls"], cfg) and _within(d["values"][1], o["values"][1], d["cls"], cfg)
            return "consistent" if same else "conflict"
        rng, single = (d, o) if d["kind"] == "range" else (o, d)
        inside = rng["values"][0] - 1e-9 <= single["values"][0] <= rng["values"][1] + 1e-9
        return "consistent" if (inside and cfg.get("range_inside_ok", True)) else "conflict"
    return "consistent" if _within(d["values"][0], o["values"][0], d["cls"], cfg) else "conflict"


def _delta_note(d: dict[str, Any], o: dict[str, Any]) -> str:
    try:
        if d["kind"] == "tuple" and o["kind"] == "tuple":
            return "各边" + "、".join(f"{a:g}vs{b:g}{_CLASSES['length'][1]}" for a, b in zip(sorted(d["values"]), sorted(o["values"])))
        a, b = d["values"][0], o["values"][0]
        base = _CLASSES[d["cls"]][1]
        pct = (b - a) / a * 100 if a else 0.0
        return f"{a:g}{base} vs {b:g}{base}（差 {pct:+.1f}%）"
    except Exception:
        return ""


def reconcile(product: dict[str, Any], visible_texts: list[str], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """一次对照的全部产出：事实清单 + 逐条结论 + 可引用的甲档线索。"""
    started = time.perf_counter()
    cfg = {**_CFG, **(cfg or {})}
    dec = declared_facts(product or {})
    obs = observed_facts(visible_texts or [])
    comparisons: list[dict[str, Any]] = []
    flags: list[str] = []
    notes: list[str] = []
    groups: dict[tuple, dict[str, Any]] = {}

    by_cls: dict[str, list[dict[str, Any]]] = {}
    for o in obs:
        by_cls.setdefault(o["cls"], []).append(o)

    for d in dec:
        cands = by_cls.get(d["cls"]) or []
        if not cands:
            comparisons.append({"cls": d["cls"], "cls_cn": d["cls_cn"], "declared": d["raw"],
                                "relation": "no_reading", "field": d["field"]})
            continue
        results = [(_cmp_pair(d, o, cfg), o) for o in cands]
        rels = {r for r, _ in results}
        distinct_obs = {tuple(sorted(o["values"])) for o in cands}
        if "consistent" in rels:
            hit = next(o for r, o in results if r == "consistent")
            comparisons.append({
                "cls": d["cls"], "cls_cn": d["cls_cn"], "field": d["field"], "declared": d["raw"],
                "observed": hit["raw"],
                "image_index": hit.get("image_index"), "relation": "consistent",
            })
            continue
        if cfg.get("ambiguous_blocks", True) and len(distinct_obs) > 1:
            comparisons.append({
                "cls": d["cls"], "cls_cn": d["cls_cn"], "field": d["field"], "declared": d["raw"],
                "relation": "ambiguous",
                "observed": "、".join(o["raw"] for o in cands[:6]),
                "note": f"画面给出 {len(distinct_obs)} 个不同{d['cls_cn']}取值，不指认冲突",
            })
            notes.append(f"{d['field']} 申报「{d['raw']}」，但画面有 {len(distinct_obs)} 个不同{d['cls_cn']}读数，按不可判定处理")
            continue
        o = cands[0]
        relation = next(r for r, _ in results if r != "consistent") if rels - {"consistent"} else "not_comparable"
        item = {
            "cls": d["cls"], "cls_cn": d["cls_cn"], "field": d["field"], "declared": d["raw"],
            "observed": o["raw"],
            "image_index": o.get("image_index"), "source_quote": o.get("source_line", ""),
            "relation": relation, "delta": _delta_note(d, o) if relation == "conflict" else "",
        }
        comparisons.append(item)
        if relation == "conflict":
            # 同一个数字往往在标题与 SKU 属性里各写一遍，那是一次冲突不是两次：按（量纲，申报值，
            # 画面读数，图序）归组，线索里列出全部出处，免得证据块把一条不符写成几条吓模型。
            key = (d["cls"], d["raw"], o["raw"], o.get("image_index"))
            grp = groups.get(key)
            if grp is None:
                groups[key] = {"cls_cn": d["cls_cn"], "declared": d["raw"], "observed": o["raw"],
                               "image_index": o.get("image_index"), "delta": item["delta"],
                               "quote": item["source_quote"][:80], "fields": [d["field"]]}
            elif d["field"] not in grp["fields"]:
                grp["fields"].append(d["field"])
        elif relation == "not_comparable":
            notes.append(f"{d['field']} 申报「{d['raw']}」与画面「{o['raw']}」形态不同（单值/区间/多边形不匹配），不判定")

    for grp in groups.values():
        flags.append(
            f"R-IMG-006({grp['cls_cn']}) 申报「{grp['declared']}」（出处：{'、'.join(grp['fields'])}）"
            f"与主图逐字读数「{grp['observed']}」不一致"
            f"（image[{grp['image_index']}]，{grp['delta']}；可复核：画面原文「{grp['quote']}」）"
        )

    conflict = sum(1 for c in comparisons if c["relation"] == "conflict")
    consistent = sum(1 for c in comparisons if c["relation"] == "consistent")
    return {
        "tool": "spec_reconciler",
        "mode": "local",
        "engine": "local",
        "declared_count": len(dec),
        "observed_count": len(obs),
        "conflicts": conflict,
        "consistent": consistent,
        "declared_facts": [{"cls": f["cls"], "field": f["field"], "raw": f["raw"], "kind": f["kind"]} for f in dec[:12]],
        "observed_facts": [{"cls": f["cls"], "raw": f["raw"], "image_index": f.get("image_index"), "kind": f["kind"]} for f in obs[:12]],
        "comparisons": comparisons[:16],
        "flags": flags[:12],
        "notes": notes[:6],
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "note": (
            f"零模型调用：申报侧解析到 {len(dec)} 项量化事实，画面侧 {len(obs)} 项，"
            f"逐条比对得 {conflict} 项冲突／{consistent} 项同值，同一数字在多个字段重复出现已归组，线索共 {len(flags)} 条。"
        ),
    }


def reconcile_run(product: dict[str, Any], extractor_result: dict[str, Any] | None) -> dict[str, Any]:
    """编排层入口：只在图片取证真的有产出时才对照，否则给一条 skipped。"""
    texts = [str(t) for t in ((extractor_result or {}).get("extracted_texts") or [])]
    if not texts:
        return {
            "tool": "spec_reconciler", "mode": "skipped", "engine": "local",
            "flags": [], "notes": [], "comparisons": [], "latency_ms": 0,
            "note": "画面侧没有逐字可读文字（无图／取证未产出／解析失败），未做申报值对照",
        }
    return reconcile(product or {}, texts)


# ----------------------------------------------------------------------------
# 自有回归集与定向变异
# ----------------------------------------------------------------------------

_CASES_FILE = PROJECT_ROOT / "data" / "cases_spec.jsonl"


def _expected_relations(row: dict[str, Any]) -> dict[str, str]:
    return dict((row.get("expected") or {}).get("relations") or {})


def score_cases(cases: list[dict[str, Any]], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """按量纲取该量纲下最"强"的一条结论参与判分：conflict > ambiguous > not_comparable > consistent > no_reading。"""
    rank = {"conflict": 4, "ambiguous": 3, "not_comparable": 2, "consistent": 1, "no_reading": 0}
    detail, ok = [], 0
    for row in cases:
        got = reconcile(row.get("product") or {}, row.get("visible_texts") or [], cfg)
        best: dict[str, tuple[int, str]] = {}
        for c in got["comparisons"]:
            cls = c["cls"]
            r = rank.get(c["relation"], -1)
            if cls not in best or r > best[cls][0]:
                best[cls] = (r, c["relation"])
        exp = _expected_relations(row)
        bad = [f"{cls}:{exp[cls]}≠{best.get(cls, (0, 'missing'))[1]}" for cls in exp if best.get(cls, (0, "missing"))[1] != exp[cls]]
        flag_min = int((row.get("expected") or {}).get("flags_min", 0))
        if flag_min and len(got["flags"]) < flag_min:
            bad.append(f"flags:{len(got['flags'])}<{flag_min}")
        flag_max = (row.get("expected") or {}).get("flags_max")
        if flag_max is not None and len(got["flags"]) > int(flag_max):
            bad.append(f"flags:{len(got['flags'])}>{flag_max}")
        if bad:
            detail.append(f"  ✗ {row['id']} {row.get('desc', '')}｜" + "；".join(bad))
        else:
            ok += 1
            detail.append(f"  √ {row['id']} {row.get('desc', '')}")
    return {"passed": ok, "total": len(cases), "detail": detail}


# 定向变异：每条只改一个开关，期望"判分不再全对"——它证明用例真在考这条判据
_MUTATIONS: list[tuple[str, str, dict[str, Any]]] = [
    ("SP-M1", "取消跨单位换算（cm 与 mm 按面值比）", {"cross_unit_ok": False}),
    ("SP-M2", "多边形尺寸按写死顺序比（换序即判冲突）", {"order_insensitive": False}),
    ("SP-M3", "画面多个读数时照样指认冲突", {"ambiguous_blocks": False}),
    ("SP-M4", "尺寸容差放到 5mm/20%（该冲突的判成同值）", {"len_abs_mm": 5.0, "len_rel": 0.2}),
    ("SP-M5", "单值落在画面区间内也算冲突", {"range_inside_ok": False}),
    ("SP-M6", "计数型允许 5% 偏差（120 vs 100 判成同值）", {"num_rel": 0.05}),
]


def selftest() -> dict[str, Any]:
    cases = [json.loads(l) for l in _CASES_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = score_cases(cases)
    for line in base["detail"]:
        print(line)
    print(f"  用例判分：{base['passed']}/{base['total']}")

    caught = []
    for code, desc, cfg in _MUTATIONS:
        mut = score_cases(cases, cfg)
        broke = mut["passed"] < base["total"]
        print(f"  {'被抓' if broke else '漏抓'}  {code} {desc}（变异后 {mut['passed']}/{mut['total']}）")
        if broke:
            caught.append(code)
    print(f"  变异自检：{len(caught)}/{len(_MUTATIONS)} 被抓")
    return {"cases": base, "mutations_caught": caught, "mutation_total": len(_MUTATIONS)}


def entry_states() -> list[tuple[str, bool, str]]:
    """编排入口的四种上游状态：只在该工具拿到逐字读数时才出对照。"""
    product = {"title": "手工拼豆 120 颗粒", "attributes": ""}
    checks: list[tuple[str, bool, str]] = []

    def _check(name: str, want_mode: str, want_flags: int, res: dict[str, Any]) -> None:
        got = (str(res.get("mode")), len(res.get("flags") or []))
        ok = got[0] == want_mode and got[1] == want_flags
        checks.append((name, ok, f"mode={got[0]} 冲突线索 {got[1]} 条（期望 {want_mode}/{want_flags}）"))

    _check("无图片（extractor 未调用）", "skipped", 0, reconcile_run(product, None))
    _check("演示模式（qwen-vl 未调用）", "skipped", 0,
           reconcile_run(product, {"mode": "demo", "extracted_texts": [], "observations": {}}))
    _check("取证有产出但画面无文字", "skipped", 0,
           reconcile_run(product, {"mode": "live", "extracted_texts": [], "observations": {"scene_facts": ["白色背景"]}}))
    _check("结构化失败只剩非结构化描述", "skipped", 0,
           reconcile_run(product, {"mode": "live", "extracted_texts": [],
                                   "plain_observation": "image[0]: 包装盒上印着 100 PCS"}))
    _check("画面有逐字读数", "local", 1,
           reconcile_run(product, {"mode": "live", "extracted_texts": ["image[0]: 100 PCS"]}))
    return checks


# 历史真实取证里"画面侧有没有可解析的读数"——决定接入后对照器实际能开口多少次。
# audit_steps.content 是截断存储的（列长上限），所以这里的读数是下限。
_VERBATIM = re.compile(r"image\[(\d+)\][:：]\s*([^\"\\]{1,120})")


def coverage() -> dict[str, Any]:
    out: dict[str, Any] = {"declared": None, "observed": None, "notes": []}
    cases_file = PROJECT_ROOT / "data" / "cases.jsonl"
    if cases_file.exists():
        rows = [json.loads(l) for l in cases_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        prods = [r.get("product") for r in rows if isinstance(r.get("product"), dict)]
        dist: dict[str, int] = {}
        with_fact = 0
        for p in prods:
            fs = declared_facts(p)
            if fs:
                with_fact += 1
            for f in fs:
                dist[f["cls_cn"]] = dist.get(f["cls_cn"], 0) + 1
        out["declared"] = {"rows": len(prods), "with_fact": with_fact,
                           "by_cls": dict(sorted(dist.items(), key=lambda kv: -kv[1]))}
    db = PROJECT_ROOT / "data" / "guard_agent.db"
    if db.exists():
        import sqlite3  # noqa: PLC0415

        try:
            with sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) as con:
                runs: dict[str, int] = {}
                for (run_id, content) in con.execute(
                    "SELECT run_id, content FROM audit_steps WHERE node='run_tools' AND content LIKE '%image_text_extractor%'"
                ):
                    hits = [f"image[{m.group(1)}]: {m.group(2)}" for m in _VERBATIM.finditer(str(content))]
                    if not hits:
                        continue
                    n = len(observed_facts(hits))
                    runs[run_id] = max(n, runs.get(run_id, 0))
                readable = sum(1 for v in runs.values() if v)
                out["observed"] = {
                    "runs_with_verbatim": len(runs), "runs_with_fact": readable,
                    "pct": round(readable / len(runs) * 100, 1) if runs else 0.0,
                }
        except Exception as exc:
            out["notes"].append(f"审计库不可读，未测得画面侧覆盖率：{exc}")
    else:
        out["notes"].append("审计库不存在，未测得画面侧覆盖率")
    return out


def wiring_check() -> list[tuple[str, bool, str]]:
    """接线自检（离线、零 API）：证明编排里那一步真挂上了，且没做成对照时不新增送审字节。

    延迟导入 `agent.core`：core 在模块级 import 本文件，反向必须放在函数里。
    """
    from agent import core, tools  # noqa: PLC0415

    checks: list[tuple[str, bool, str]] = []
    product = {"title": "手工拼豆 120 颗粒", "description": "", "category": "", "attributes": "", "images": []}
    base_records = [{
        "name": "image_text_extractor", "mode": "live", "engine": "qwen3-vl-plus", "latency_ms": 800,
        "summary": {"extracted_texts": ["image[0]: 100 PCS"]},
        "evidence": {"extracted_texts": ["image[0]: 100 PCS"], "observations": {}, "mode": "live"},
    }]
    without = core._observation_block({"tool_records": base_records})
    skipped = base_records + [{"name": "spec_reconciler", "mode": "skipped", "engine": "local", "latency_ms": 0,
                              "evidence": {"tool": "spec_reconciler", "mode": "skipped", "flags": [], "notes": []}}]
    with_skip = core._observation_block({"tool_records": skipped})
    checks.append(("未对照时送审字节逐字不变", without == with_skip,
                  f"加入 mode=skipped 的记录后证据块长度 {len(without)}→{len(with_skip)}"))

    ran = reconcile_run(product, {"mode": "live", "extracted_texts": ["image[0]: 100 PCS"]})
    local = base_records + [{"name": "spec_reconciler", "mode": ran["mode"], "engine": "local",
                             "latency_ms": 0, "evidence": {k: v for k, v in ran.items()
                                                           if k not in ("declared_facts", "observed_facts")}}]
    block = core._observation_block({"tool_records": local})
    ok = "R-IMG-006" in block and "对照[数量]" in block and "120 颗粒" in block
    checks.append(("对照产出进证据块且可逐字引用", ok,
                   (block.splitlines()[-4:] if ok else block[:200])))

    original = tools.image_text_extractor_impl
    tools.image_text_extractor_impl = lambda images, focus="": {
        "tool": "image_text_extractor", "mode": "live", "engine": "stub",
        "extracted_texts": ["image[0]: 100 PCS"], "observations": {}, "images_reviewed": 1,
        "note": "接线自检桩", "latency_ms": 0,
    }
    try:
        state = {
            "product": product, "tool_plan": {"tools": ["image_text_extractor"]},
            "tool_records": [], "extracted_texts": [], "rule_matches": [], "metrics": {},
            "policy_hits": [], "audit_steps": [],
        }
        out = core.node_run_tools(state)
        names = [r["name"] for r in out["tool_records"]]
        spec_rec = next((r for r in out["tool_records"] if r["name"] == "spec_reconciler"), {})
        ok = (names == ["image_text_extractor", "spec_reconciler"]
              and spec_rec.get("mode") == "local"
              and len(((spec_rec.get("evidence") or {}).get("flags")) or []) == 1
              and out["metrics"].get("llm_calls", 0) == 0)
        checks.append(("run_tools 收尾自动补一步本地对照且不增模型调用", ok,
                       f"tool_records={names} mode={spec_rec.get('mode')} "
                       f"flags={len(((spec_rec.get('evidence') or {}).get('flags')) or [])} "
                       f"llm_calls={out['metrics'].get('llm_calls', 0)} "
                       f"steps={len(out['audit_steps'])}"))
    finally:
        tools.image_text_extractor_impl = original
    return checks


def main() -> int:
    print("=" * 78)
    print("申报值 与 主图读数 的量化对照器（agent/spec_reconcile.py）")
    print("=" * 78)
    print(f"\n[1] 自有回归集（{_CASES_FILE.name}，不进 65 条评测基线）")
    res = selftest()

    print("\n[2] 编排入口的上游状态（画面侧没逐字读数就不开口）")
    checks = entry_states()
    ok = 0
    for name, passed, detail in checks:
        print(f"  {'√' if passed else '✗'} {name}：{detail}")
        ok += int(passed)
    print(f"  入口状态：{ok}/{len(checks)}")

    print("\n[3] 覆盖率（只读现有资产，决定接入后对照器能参与多少次判定）")
    cov = coverage()
    if cov["declared"]:
        d = cov["declared"]
        print(f"  申报侧：{d['rows']} 条 Listing 里 {d['with_fact']} 条至少解析出一项量化事实"
              f"（量纲分布 {d['by_cls']}）")
    if cov["observed"]:
        o = cov["observed"]
        print(f"  画面侧：历史真实取证 {o['runs_with_verbatim']} 个 run 里有逐字读数，"
              f"其中 {o['runs_with_fact']} 个（{o['pct']}%）至少解析出一项量化事实"
              f"——audit_steps 按列长截断，此读数为下限")
    for n in cov["notes"]:
        print(f"  · {n}")

    print("\n[4] 编排接线（离线桩，不调模型）")
    wires = wiring_check()
    wok = 0
    for name, passed, detail in wires:
        print(f"  {'√' if passed else '✗'} {name}：{str(detail)[:170]}")
        wok += int(passed)
    print(f"  接线自检：{wok}/{len(wires)}")

    print("\n小结：用例 {}/{}、变异 {}/{} 被抓、入口状态 {}/{}、接线 {}/{}。本模块零 API，"
          "接入编排后仍需重跑放行集才能声称判定收益。".format(
              res["cases"]["passed"], res["cases"]["total"],
              len(res["mutations_caught"]), res["mutation_total"], ok, len(checks), wok, len(wires)))
    return 0 if (res["cases"]["passed"] == res["cases"]["total"]
                 and len(res["mutations_caught"]) == res["mutation_total"]
                 and ok == len(checks) and wok == len(wires)) else 1


if __name__ == "__main__":
    sys.exit(main())
