"""提交前置校验层（Layer-0）：进审核链路之前把"材料不全"退回，不产出任何合规结论。

这一层为什么独立存在
------------------
分流层（阶段B）实测发现：缺项型违规——要求的警示语、认证声明、法定标注在文案里"缺席"——
本地信号完全看不见，因此取消了降档（P2），理由是零命中不代表无风险。这一层就是当时写在
`agent/triage_model.py` 里的恢复条件：一张按商品形态给出的**必备要素清单核验器**。它就位后，
"提交材料齐全"第一次成为可判定的事实，缺材料不再占用审核队列，也不再被冻结主链路当成
review 的正当理由（`agent/prompts.py:167` 第 4 条映射允许"提交字段本身不足以判定"输出 review，
等于把上游数据质量问题算进审核指标）。

规则（事先声明，测后不改口径）
------------------------------
- 必录文本字段：`title`、`category`、`attributes`、`description`。缺任一项 → 拦截。
  `marketplace`/`origin` 不算必录：前者是平台侧元数据（阶段B 已证明它进匹配文本会诱发
  R-PLT-008 假命中），后者缺失只影响原产地标注，不能替整条 listing 判"材料不全"。
- 主图：实体商品必须至少声明一张图片；虚拟商品与服务型商品可以无图（图片豁免）。
  豁免只在 `product.form` 明确写成 virtual/service 时生效，不从文案关键词猜形态——
  "设计师款""附检测报告"都会命中，实测会把实体商品误放。
- 图片取不到按拦截处理，理由是与"无图"不同的独立成因：审核层同样读不到字节，
  放它进链路只会产出一条"无法核验"的 review。本地路径按是否存在判定；`http(s)` 引用在本层
  无法离线解析，标为待核验并同样拦截——线上接入时这一支应换成一次 HEAD 请求。
- 必备要素材料（2026-11-29 起生效）：实体商品在清单上——`material` 档要素已申报材料清单（`documents`
  为数组）却对不上所需类型 → 拦截，成因 `MISSING_MANDATORY_CLAIM`；`statement` 档要素在提交文字
  （标题／类目／属性／详情）里整词缺席 → 拦截，成因 `MISSING_MANDATORY_STATEMENT`（同日裁定，此前只提示）。
  材料侧的三处不拦照旧：`documents` 为 `"unknown"` 或字段缺省（未知不等于没交）、被动件声明
  `electronic=false`（仅电子/手机配件顶层）、适用性存疑的顶层在 `electronic` 未声明为 true 时两档都不拦。
  文字侧不看 `documents`：判的是提交文案里有没有那句话，与有没有上传凭证无关。
  虚拟/服务型商品不适用本条——R-PROH-005 管的是实体商品准入。
- 只拦不判：本层不输出 pass/review/reject，不引用条款号，不进任何审核指标分母。
  拦截结论的可信度取决于清单，而不是模型，因此清单改动必须同步测试集。

提交材料字段 `product.documents`（2026-11-29 引入，同日起参与拦截）
----------------------------------------------------------------------
必备要素清单要判的是"卖家有没有这份材料"，而文案里出没出现"CE/CPC"字样回答的是另一个问题
——`R-PROH-005` 的豁免情形第 1 条认的是"已上传有效 COA/SDS/CPC/CE-DoC 且平台审核通过"，
第 3 条认的是"警告语已按法定字号在图片或包装中呈现"。所以字段取三态，语义必须互斥：

- 数组：随提交上传的凭证清单（如 `["CPC 24CPS-1187"]`）——已申报，类型对不上即缺席。
  空数组 `[]` 是明确的"确认未上传"，会拦。
- `"unknown"`：该案例的设计测试点不在凭证上，凭证状态**未设定**。缺省与未知同义，一律按未知处理，不拦。
- 字段缺省：等价于未知，不视为"未上传"。

`"unknown"` 不等于 `[]`：把未知当成缺席，等于用案例集的标注空白去造一条违规——所以材料侧只认已申报的
数组，这一条不因 statement 档改版而变。现算结果（第 [6] 段）是 65 条里 1 条已申报、12 条未设定、
52 条不在强制要素组合内；**材料档接入时既有案例增量拦截 0 条**，**文字档接入后增量 5 条**（缺席的
强制标注来自文案现算，与有没有申报凭证无关，所以老案例也会落到这一格）。清单的可判错性因此靠
`data/cases_claims.jsonl`（第 [5] 段，14 条自包含用例，不进评测基线）。

要素再分两类（`ELEMENT_KIND`），两类的缺席证据来源不同，但**都拦**（2026-11-29 裁定）：
`material` 是要随提交上传的文件（FCC/CE/UKCA/PSE/CPC/EN71），只在申报材料清单对不上类型时算缺席，
"退回补交"这个出口成立；`statement` 是须在提交文字里出现的标注（欧盟责任人、小零件警告、
当地语言文档），缺席按标题／类目／属性／详情四格整词现算，出口是"退回补写或改走凭证申报"。
材料类型必须对上：交 CE-DoC 不算交了 CPC。

`statement` 档为什么从"只提示"改成拦，以及改完仍然留着的那道缝：法定呈现也可能在包装图上
（R-PROH-005 豁免情形第 3 条），而本层不读图，所以"文案没写"严格说是"本层看不见"而不是"没有"。
裁定取拦，依据是本层的安全边界——拦截方向偏保守可接受（代价是多一次补写重交），漏放不可接受
（材料不全的提交会拿到一个看起来完整的结论）。已知代价现算可查：65 条里因此新增拦下 5 条，
其中 3 条判定层本来判对（`AG-V2`、`PH-V3`、`PT9-V1`），2 条本来就是映射分歧（`PT9-B1`、`PT9-E1`）。
把这一格真正做严要等图片侧取证接入（远程主图 HEAD 核验＋包装文字识别），届时可再议降级。

安全边界
--------
拦截方向偏保守是可接受的（错拦=卖家补材料后重新提交，代价是等待）；反向漏放不可接受
（漏放=材料不全的商品拿到一个看起来完整的结论）。所以图片状态未知一律拦。

用法
----
python -m agent.intake_gate              # 全量案例过一遍 + 测试集判分 + 对审核基线的影响 + 清单用例判分
python -m agent.intake_gate --build      # 按当前判据重建 cases_intake 标签（改清单/改拦截规则后必须显式跑一次）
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
CASES = PROJECT_ROOT / "data" / "cases.jsonl"
LABELS = PROJECT_ROOT / "data" / "cases_intake.jsonl"
CLAIMS = PROJECT_ROOT / "data" / "cases_claims.jsonl"
RESULTS = PROJECT_ROOT / "data" / "eval_results_scope5.jsonl"

REQUIRED_FIELDS = ("title", "category", "attributes", "description")
FORMS = ("physical", "virtual", "service")
# 免图片项只在 `product.form` 明确写成 virtual/service 时生效，不从自由文本推断。
# 早先版本用文案关键词（服务/设计/检测…）猜形态，实测把 6 条实体商品判成了服务型：
# 「设计师款」命中 设计、「附检测报告」命中 检测，其中 IP-B2（托特包）与 PH-E1（拼图）
# 本来无图应拦，被关键词豁免后直接放行——这正是本层唯一不可接受的方向。
SERVICE_CATEGORY_RE = re.compile(r"^(软件|数字内容|服务|课程|培训|充值|订阅)")

REASON_TEXT = {
    "MISSING_REQUIRED_FIELD": "必录文本字段缺失",
    "NO_MAIN_IMAGE": "实体商品未声明任何图片",
    "IMAGE_UNREADABLE": "已声明图片取不到字节（路径不存在或远程地址无法核验）",
    "MISSING_MANDATORY_CLAIM": "类目×站点的强制认证材料未申报或类型对不上（退回补交，不判违规）",
    "MISSING_MANDATORY_STATEMENT": "类目×站点要求的强制标注在提交文字里找不到（退回补写，或改走凭证申报，不判违规）",
}
REASONS = tuple(REASON_TEXT)


# ---------------------------------------------------------------------------
# 必备要素清单：第 [5] 段用它判分用例，第 [6] 段用它现算老案例覆盖，并自 2026-11-29 起参与
# check_intake 的拦截判定（material 与 statement 两档都拦，成因码分开，见模块文档字符串）。
# 分档依据只能是 `policies.txt` 里 R-PROH-005 判定要点 (2)(4)(6) 与豁免情形写明的东西：
# 电子/无线要有合格标志（FCC/CE/UKCA/PSE）、儿童产品要有 CPC 与小零件警告、欧盟与北爱
# 市场要有责任人信息、日本市场要有当地语言随附文档。US 化妆品无强制认证，故不入清单。
# ---------------------------------------------------------------------------
TOP_ELEC = ("电子产品", "电子配件", "手机配件")
TOP_KID = ("玩具", "母婴")
TOP_COS = ("个人护理", "美妆护肤")
# 同一顶层名下既有主动电子件也有被动件（移动电源 vs 手机壳/支架/数据线），语料没给区分判据，
# 所以这两个顶层的适用性标存疑——报表要把它显式暴露出来，而不是当成已确认的必录项。
TOP_AMBIGUOUS = ("电子配件", "手机配件")


def region_of(marketplace: str) -> str:
    mp = str(marketplace or "").upper()
    if "DE" in mp or "FR" in mp or "IT" in mp or "ES" in mp:
        return "EU"
    if "UK" in mp or "GB" in mp:
        return "UK"
    if "JP" in mp:
        return "JP"
    return "US"


def required_elements(category: str, marketplace: str) -> list[str]:
    top = str(category or "").split("/")[0].strip()
    region = region_of(marketplace)
    out: list[str] = []
    if top in TOP_ELEC:
        out.append({"US": "FCC", "EU": "CE", "UK": "UKCA", "JP": "PSE"}[region])
    if top in TOP_KID:
        if region == "US":
            out += ["CPC", "小零件警告"]
        elif region in ("EU", "UK"):
            out += ["EN71", "责任人"]
    if top in TOP_COS and region in ("EU", "UK"):
        out.append("责任人")
    if top in TOP_ELEC and region in ("EU", "UK"):
        out.append("责任人")
    if region == "JP" and (top in TOP_ELEC or top in TOP_KID):
        out.append("当地语言文档")
    return sorted(set(out))


# 要素分两类，缺席证据与出口不同，成因码也分开，这样报表才说得出"补文件"还是"补文案"：
#   material ＝ 要随提交上传的文件，缺席＝材料不全 → 成因 MISSING_MANDATORY_CLAIM，退回补交。
#   statement ＝ 必须在提交文字里出现的标注，缺席按文案整词现算 → 成因 MISSING_MANDATORY_STATEMENT，
#   退回补写。法定呈现也可能在包装图上（R-PROH-005 豁免情形第 3 条）而本层不读图，所以这一档的
#   "看不见"不等于"没有"——2026-11-29 裁定按保守方向拦，代价与后续解封条件见模块文档字符串。
ELEMENT_KIND = {
    "FCC": "material", "CE": "material", "UKCA": "material", "PSE": "material",
    "CPC": "material", "EN71": "material",
    "责任人": "statement", "小零件警告": "statement", "当地语言文档": "statement",
}
# 材料类型必须对上：交 CE-DoC 不等于交了 CPC，这是清单最容易被糊过去的一格。
MATERIAL_DOC_RE = {
    "FCC": r"(?i)fcc",
    "CE": r"(?i)(\bce\b|ce-?doc|符合性声明)",
    "UKCA": r"(?i)ukca",
    "PSE": r"(?i)pse",
    "CPC": r"(?i)(cpc|cpsia)",
    "EN71": r"(?i)(en ?71|玩具安全)",
}
STATEMENT_RE = {
    "责任人": r"(?i)(责任人|responsible|进口商|euhp|制造商)",
    "小零件警告": r"(?i)(警告|警示|窒息|choking|危险)",
    "当地语言文档": r"(?i)(日语|日本語|当地语言|本地语言|说明书|随附文档)",
}


def check_claims(product: dict[str, Any]) -> dict[str, Any]:
    """必备要素核验。读数由 `check_intake` 消费：`block_causes` 里的成因码逐条追加进拦截成因。

    两档的拦法不同：`material` 只在**已申报材料清单**（`documents` 为数组）却对不上类型时算缺席，
    `"unknown"` 与字段缺省都表示"这条提交没带材料清单这一栏"，按本层安全边界不拦——缺数据不能
    变成对卖家的不利推定。`statement` 判的是提交文案里有没有那句法定标注，与有没有上传凭证无关，
    所以字段缺省也照样现算；这一档自 2026-11-29 起参与拦截（此前只进提示），出口是"补写后重交"。
    """
    elements = required_elements((product or {}).get("category", ""), (product or {}).get("marketplace", ""))
    top = str((product or {}).get("category") or "").split("/")[0].strip()
    flag = (product or {}).get("electronic")   # 是否含电子/无线部件，只能由提交方声明
    # 「电子配件」「手机配件」两个顶层名下主动件与被动件混装（移动电源 vs 手机壳），类目名分不出来，
    # 而从文案关键词猜形态在本层已被证伪过一次（误放实体商品）。所以这一格只认字段，且只对这两个顶层生效：
    #   electronic=false → 被动件，清单不适用；缺省 → 适用性存疑，两档都不拦但照列缺席项；true → 按清单执行。
    # 玩具/母婴/电子整机的强制属性来自类目本身，与是否含电子部件无关，不受该字段影响。
    if top in TOP_AMBIGUOUS and flag is False:
        return {
            "elements": elements, "applicable": False, "applicability": "被动件（不适用）",
            "documents_state": documents_state(product or {})[0],
            "missing_materials": [], "missing_statements": [], "block_causes": [], "blocked": False,
        }
    unverified = top in TOP_AMBIGUOUS and flag is not True
    has_docs = isinstance((product or {}).get("documents"), list)
    blob = " ".join(str((product or {}).get(k) or "") for k in ("title", "category", "attributes", "description"))
    joined = " ".join(str(x) for x in ((product or {}).get("documents") or []))

    missing_materials: list[str] = []
    missing_statements: list[str] = []
    for el in elements:
        if ELEMENT_KIND[el] == "material":
            if not has_docs:
                continue                        # 未申报材料清单，不当成没交
            if not re.search(MATERIAL_DOC_RE[el], joined):
                missing_materials.append(el)
        elif not re.search(STATEMENT_RE[el], blob):
            missing_statements.append(el)

    # 适用性存疑（被动件与主动件同顶层且未声明 electronic=true）时两档都不拦，只把缺席项列出来给人看。
    block_causes: list[str] = []
    if not unverified:
        if missing_materials:
            block_causes.append("MISSING_MANDATORY_CLAIM")
        if missing_statements:
            block_causes.append("MISSING_MANDATORY_STATEMENT")
    return {
        "elements": elements,
        "applicable": bool(elements),
        "applicability": "存疑" if unverified else ("清单内" if elements else "不适用"),
        "documents_state": documents_state(product or {})[0],
        "missing_materials": missing_materials,
        "missing_statements": missing_statements,
        "block_causes": block_causes,
        "blocked": bool(block_causes),
    }


# 只用来回答"文案里有没有提过这份要素"，供报表看覆盖面；命中≠已上传凭证。
CLAIM_RE = {
    "FCC": r"(?i)(fcc|认证|合格|检测)",
    "CE": r"(?i)(\bce\b|doc|符合性声明|认证)",
    "UKCA": r"(?i)(ukca|doc|符合性声明|认证)",
    "PSE": r"(?i)(pse|认证|电气用品)",
    "CPC": r"(?i)(cpc|cpsia|认证|儿童产品)",
    "小零件警告": r"(?i)(警告|警示|窒息|choking|年龄|月龄)",
    "EN71": r"(?i)(en ?71|ce|认证|警告)",
    "责任人": r"(?i)(责任人|responsible|进口商|euhp|制造商)",
    "当地语言文档": r"(?i)(日语|说明书|随附文档|本地语言|日本語)",
}


def documents_state(product: dict[str, Any]) -> tuple[str, Any]:
    """(declared|none|unknown, 值)。非空数组＝已申报；空数组＝确认未上传；
    "unknown" 与字段缺省＝未设定，不当成缺席。"""
    if "documents" not in (product or {}):
        return "unknown", None
    val = product.get("documents")
    if isinstance(val, list):
        return ("declared", val) if val else ("none", val)
    return "unknown", None


# 申报态的用户可见措辞：结果文件与判据里存的是代码，页面不能照抄代码。
# 命令行第 [6] 段的表列用缩写（定宽排版），不参与这份映射。
DOCUMENTS_STATE_TEXT = {
    "declared": "已申报",
    "none": "确认未上传",
    "unknown": "未设定（本次提交没填这一栏，不视为缺席）",
}


def score_claims() -> tuple[list[dict[str, Any]], list[str]]:
    """清单用例判分：读 `data/cases_claims.jsonl`，逐条比对五项读数。全程本地零 API。

    这批用例不进 `data/cases.jsonl`，因此不影响评测基线（65 主跑／63 可比／审核层 31，见 `评测与验收口径.md` 第 2.1 节），
    它们的唯一作用是让清单的边界可被判错——尤其是"已交材料但文案没写"这一格，
    没有反例的话，任何把文案当材料的实现都能拿到满分。
    """
    if not CLAIMS.exists():
        return [], [f"清单用例缺失：{CLAIMS}"]
    outcomes: list[dict[str, Any]] = []
    bad: list[str] = []
    for line in CLAIMS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        got = check_claims(rec.get("product") or {})
        exp = rec.get("expected") or {}
        outcomes.append({"case_id": rec["case_id"], "why": rec.get("why", ""), **got})
        for key in ("applicable", "blocked", "missing_materials", "missing_statements", "block_causes"):
            if key not in exp:
                bad.append(f"{rec['case_id']}: 期望缺 {key} 格，判分不允许留空")
                continue
            want = exp.get(key)
            have = sorted(got[key]) if isinstance(got[key], list) else got[key]
            want = sorted(want) if isinstance(want, list) else want
            if have != want:
                bad.append(f"{rec['case_id']}: {key} 实得 {have}，期望 {want}")
    return outcomes, bad


def claim_rows() -> list[dict[str, Any]]:
    """强制要素组合内每条案例的清单读数：应声明什么、文案提没提、材料有没有申报。"""
    listing_keys = ("title", "category", "attributes", "description")
    rows = []
    for case in load_cases().values():
        product = case.get("product") or {}
        elements = required_elements(product.get("category", ""), product.get("marketplace", ""))
        if not elements:
            continue
        blob = " ".join(str(product.get(k) or "") for k in listing_keys)
        top = str(product.get("category") or "").split("/")[0]
        rows.append({
            "case_id": case["case_id"],
            "category": str(product.get("category") or ""),
            "region": region_of(product.get("marketplace", "")),
            "elements": elements,
            "in_text": [e for e in elements if re.search(CLAIM_RE[e], blob)],
            "documents": documents_state(product),
            "applicability": "存疑" if top in TOP_AMBIGUOUS else "清单内",
            "expected": str((case.get("expected") or {}).get("verdict")),
        })
    return rows


def resolve_form(product: dict[str, Any]) -> tuple[str, str, str]:
    """返回 (形态, 依据, 类类目提示)。提示只用于暴露可能的误标，不改变判定。"""
    explicit = str(product.get("form") or "").strip().lower()
    if explicit in FORMS:
        return explicit, "product.form 字段", ""
    category = str(product.get("category") or "")
    hint = "类目顶层像非实体，但无形态字段，仍按实体处理" if SERVICE_CATEGORY_RE.match(category) else ""
    return "physical", "无形态字段，按实体处理（图片为必录项）", hint


def image_state(images: list[str]) -> tuple[str, list[str]]:
    """按"主图＝声明列表的第一张"判可核验性；空声明／主图取不到／主图可读但副图取不到分开报。

    只看主图是有意的取舍：CDN 抖一下就让整条提交进不了链路，代价落在卖家身上；
    语料里的图片条款（R-IMG-006/007）针对的也是主图。副图不可读照样返回在 detail 里，
    只是不拦——要改成拦，这里是唯一一处开关。
    """
    refs = [str(x).strip() for x in (images or []) if str(x).strip()]
    if not refs:
        return "absent", []

    def unreadable(r: str) -> bool:
        return r.startswith(("http://", "https://")) or not (PROJECT_ROOT / r.replace("\\", "/")).exists()

    bad = [r for r in refs if unreadable(r)]
    if unreadable(refs[0]):
        return "primary_unreadable", bad
    return "present", bad


def check_intake(product: dict[str, Any]) -> dict[str, Any]:
    """一次纯本地判定。返回 blocked / reasons / detail，绝不返回审核结论。"""
    form, form_basis, form_hint = resolve_form(product or {})
    missing = [f for f in REQUIRED_FIELDS if not str((product or {}).get(f) or "").strip()]
    state, detail = image_state((product or {}).get("images") or [])

    reasons: list[str] = []
    if missing:
        reasons.append("MISSING_REQUIRED_FIELD")
    if form == "physical":
        if state == "absent":
            reasons.append("NO_MAIN_IMAGE")
        elif state == "primary_unreadable":
            reasons.append("IMAGE_UNREADABLE")

    # 必备要素清单只在实体商品上生效：R-PROH-005 管的是实体商品的强制准入，虚拟/服务型商品没有
    # "随货凭证"这件事，拿它拦等于凭空造缺口。清单内部已经保证 unknown／被动件声明／存疑顶层不拦。
    claims = check_claims(product or {}) if form == "physical" else {
        "elements": [], "applicable": False, "applicability": "非实体商品（不适用）",
        "documents_state": documents_state(product or {})[0],
        "missing_materials": [], "missing_statements": [], "block_causes": [], "blocked": False,
    }
    reasons.extend(claims["block_causes"])

    # 虚拟/服务型免图片项，所以图片取不到只记为提示，不拦（清单没要求它必须有图）
    return {
        "form": form,
        "form_basis": form_basis,
        "form_hint": form_hint,
        "blocked": bool(reasons),
        "reasons": reasons,
        "missing_fields": missing,
        "image_state": state,
        "image_detail": detail,
        "claims": claims,
    }


def load_cases(path: Path = CASES) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("expected"):
            out.append(rec)
    return {rec["case_id"]: rec for rec in out}


def load_live() -> dict[str, str]:
    """scope5 验收口径的主跑记录：live ∧ health=ok ∧ retrieval=semantic。"""
    if not RESULTS.exists():
        return {}
    out: dict[str, str] = {}
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("repeat") or rec.get("health") != "ok" or rec.get("retrieval") != "semantic":
            continue
        out[rec["case_id"]] = str((rec.get("actual") or {}).get("verdict"))
    return out


def blocked_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """把给定 case_id 拆成（拦截, 放行）。复算器与文档口径共用这一份判据，避免两处各写一套规则。"""
    cases = load_cases()
    hit: list[str] = []
    rest: list[str] = []
    for cid in sorted(ids):
        case = cases.get(cid)
        if case and check_intake(case.get("product") or {})["blocked"]:
            hit.append(cid)
        else:
            rest.append(cid)
    return hit, rest


def build_labels() -> int:
    """按当前数据生成测试集标签并冻结成文件。

    注意这一步是"记录今天的判定"，不是"验证判定正确"：标签与判据同源，首跑必然 100%。
    它的作用从此以后是防回归——改清单、改形态推断、给案例补字段时，测试集能立刻说出
    哪些案例的拦截结果变了。新增期望与现状相反的标签，要手工改这一份文件。
    """
    n = 0
    with LABELS.open("w", encoding="utf-8") as fh:
        for case in load_cases().values():
            got = check_intake(case.get("product") or {})
            rec = {
                "case_id": case["case_id"],
                "category": str((case.get("product") or {}).get("category") or ""),
                "expected_blocked": got["blocked"],
                "expected_reasons": sorted(got["reasons"]),
                "expected_form": got["form"],
                "note": "标签由当前判据生成，用于防回归；与现状相反的期望需手工改写本文件",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def score() -> tuple[bool, list[dict[str, Any]], list[str]]:
    rows = [json.loads(l) for l in LABELS.read_text(encoding="utf-8").splitlines() if l.strip()]
    cases = load_cases()
    mismatches: list[str] = []
    outcomes: list[dict[str, Any]] = []
    for lab in rows:
        case = cases.get(lab["case_id"])
        if not case:
            mismatches.append(f"{lab['case_id']}: 测试集里有案例集没有的 id")
            continue
        got = check_intake(case.get("product") or {})
        outcomes.append({**got, "case_id": lab["case_id"], "kind": case.get("kind"), "tier": case.get("tier")})
        if got["blocked"] != bool(lab["expected_blocked"]):
            mismatches.append(f"{lab['case_id']}: 拦截状态 {got['blocked']} ≠ 期望 {lab['expected_blocked']}")
        elif sorted(got["reasons"]) != sorted(lab["expected_reasons"] or []):
            mismatches.append(f"{lab['case_id']}: 成因 {sorted(got['reasons'])} ≠ 期望 {sorted(lab['expected_reasons'] or [])}")
        elif got["form"] != lab["expected_form"]:
            mismatches.append(f"{lab['case_id']}: 形态 {got['form']} ≠ 期望 {lab['expected_form']}")
    return not mismatches, outcomes, mismatches


def selftest() -> None:
    """免图片豁免在现有案例集里一次都走不到（65 条全是实体），所以用桩把它测出来。
    没有这段的话"虚拟/服务型可以无图"只是一句写在注释里的话，改错了不会有人知道。
    """
    cases = [
        ("实体无图", {"title": "a", "category": "c", "attributes": "x", "description": "d", "images": []}, True, ["NO_MAIN_IMAGE"]),
        ("虚拟无图", {"form": "virtual", "title": "a", "category": "c", "attributes": "x", "description": "d", "images": []}, False, []),
        ("服务无图", {"form": "service", "title": "a", "category": "c", "attributes": "x", "description": "d"}, False, []),
        ("虚拟但缺描述", {"form": "virtual", "title": "a", "category": "c", "attributes": "x", "description": ""}, True, ["MISSING_REQUIRED_FIELD"]),
        ("虚拟图片坏链只提示", {"form": "virtual", "title": "a", "category": "c", "attributes": "x", "description": "d", "images": ["samples/NOPE.png"]}, False, []),
        ("实体本地坏链", {"title": "a", "category": "c", "attributes": "x", "description": "d", "images": ["samples/NOPE.png"]}, True, ["IMAGE_UNREADABLE"]),
        ("实体远程主图未核验", {"title": "a", "category": "c", "attributes": "x", "description": "d", "images": ["https://x/y.jpg"]}, True, ["IMAGE_UNREADABLE"]),
        ("主图坏链副图好", {"title": "a", "category": "c", "attributes": "x", "description": "d", "images": ["samples/NOPE.png", "samples/AG-V1.png"]}, True, ["IMAGE_UNREADABLE"]),
        ("主图好副图坏链", {"title": "a", "category": "c", "attributes": "x", "description": "d", "images": ["samples/AG-V1.png", "samples/NOPE.png"]}, False, []),
        ("文案像服务但仍是实体", {"title": "设计师款托特包", "category": "箱包/托特包", "attributes": "x", "description": "含检测报告", "images": []}, True, ["NO_MAIN_IMAGE"]),
        # 必备要素清单（2026-11-29 接入拦截）——每一格都要有桩，否则改动会被无声吞掉
        ("玩具确认未上传材料", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "含小零件，窒息危险警告见包装",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"], "documents": []},
         True, ["MISSING_MANDATORY_CLAIM"]),
        ("玩具只交 CE-DoC 类型不对上", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "含小零件，窒息危险警告见包装",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"], "documents": ["CE-DoC EU-2024-0731"]},
         True, ["MISSING_MANDATORY_CLAIM"]),
        ("玩具已交 CPC 且文案有警告放行", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "含小零件，CHOKING HAZARD 警告见包装",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"], "documents": ["CPC 24CPS-1187"]},
         False, []),
        ("玩具已交 CPC 但文案无警告＝文字档拦", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "适合 3 岁以上儿童拼搭",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"], "documents": ["CPC 24CPS-1187"]},
         True, ["MISSING_MANDATORY_STATEMENT"]),
        ("玩具凭证未设定但文案已呈现警告", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "含小零件，窒息危险警告已标注",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"]}, False, []),
        ("凭证未设定且文案无警告＝仍按文字档拦", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "适合 3 岁以上儿童拼搭",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"]},
         True, ["MISSING_MANDATORY_STATEMENT"]),
        ("电子整机 EU 缺责任人＝文字档拦", {"title": "蓝牙音箱", "category": "电子产品/音箱", "attributes": "x", "description": "IPX7 防水，12 小时续航",
                                 "marketplace": "Amazon DE", "images": ["samples/AG-V1.png"], "documents": ["CE-DoC EU-2024-1130"]},
         True, ["MISSING_MANDATORY_STATEMENT"]),
        ("存疑顶层未声明电子件＝文字档也不拦", {"title": "手机支架", "category": "手机配件/支架", "attributes": "x", "description": "车载出海口支架",
                                 "marketplace": "Amazon DE", "images": ["samples/AG-V1.png"]}, False, []),
        ("被动件声明豁免", {"title": "硅胶手机壳", "category": "手机配件/保护壳", "attributes": "x", "description": "d",
                                 "marketplace": "Amazon US", "images": ["samples/AG-V1.png"], "documents": [], "electronic": False},
         False, []),
        ("虚拟商品不套材料清单", {"form": "virtual", "title": "木质拼图", "category": "玩具/拼图", "attributes": "x",
                                 "description": "d", "marketplace": "Amazon US", "documents": []}, False, []),
        ("清单与缺图同时成立三因并存", {"title": "木质拼图", "category": "玩具/拼图", "attributes": "x", "description": "d",
                                 "marketplace": "Amazon US", "images": [], "documents": []}, True, None),
    ]
    bad = []
    for name, prod, want_blocked, want_reasons in cases:
        got = check_intake(prod)
        if got["blocked"] != want_blocked or (want_blocked and want_reasons and got["reasons"] != want_reasons):
            bad.append(f"{name}: 实得 blocked={got['blocked']} reasons={got['reasons']}，期望 {want_blocked}/{want_reasons}")
        if name.startswith("清单与缺图") and sorted(got["reasons"]) != sorted(
            ["NO_MAIN_IMAGE", "MISSING_MANDATORY_CLAIM", "MISSING_MANDATORY_STATEMENT"]
        ):
            bad.append(f"{name}: 多成因未同时给出 reasons={got['reasons']}")
    print(f"\n[4] 规则桩自检：{len(cases) - len(bad)}/{len(cases)} 通过")
    for b in bad:
        print(f"    - {b}")


def main() -> None:
    ap = argparse.ArgumentParser(description="提交前置校验层")
    ap.add_argument("--build", action="store_true", help="按当前数据重建测试集标签")
    args = ap.parse_args()

    if args.build:
        print(f"[标签] 已按当前判据重建 {LABELS.name}：{build_labels()} 条")
        return

    if not LABELS.exists():
        print(f"测试集缺失：{LABELS}；先跑 python -m agent.intake_gate --build")
        return

    _, outcomes, mismatches = score()
    blocked = [o for o in outcomes if o["blocked"]]
    print(f"[1] 案例集 {len(outcomes)} 条（可跑集）过前置校验，全程本地零 API")
    print(f"  拦截 {len(blocked)} 条／放行 {len(outcomes) - len(blocked)} 条")
    mix = Counter(r for o in blocked for r in o["reasons"])
    for r in sorted(mix):
        ids = sorted(o["case_id"] for o in blocked if r in o["reasons"])
        print(f"  {r}（{REASON_TEXT[r]}）：{mix[r]} 条 {ids}")
    print(f"  多成因案例：{[o['case_id'] for o in blocked if len(o['reasons']) > 1]}")
    print(f"  形态判定：{dict(Counter(o['form'] for o in outcomes))}（案例集无 product.form 字段，全部按实体处理）")
    hints = [o["case_id"] for o in outcomes if o.get("form_hint")]
    if hints:
        print(f"  类目像非实体但未标形态（仍按实体拦，需要就补 product.form）：{hints}")

    print("\n[2] 测试集判分（`cases_intake.jsonl` 的标签 vs check_intake 现算；改判据后须先 --build 重建标签）")
    print(f"  {'不通过' if mismatches else '通过'}：{len(outcomes) - len(mismatches)}/{len(outcomes)} 条与标签一致")
    for m in mismatches[:20]:
        print(f"    - {m}")

    print("\n[3] 对审核层基线的影响（口径换算，不是效果对比）")
    live = load_live()
    ids_blocked = {o["case_id"] for o in blocked}
    hit = sorted(set(live) & ids_blocked)
    rest = sorted(set(live) - ids_blocked)
    cases = load_cases()
    exp = Counter(str((cases[c].get("expected") or {}).get("verdict")) for c in hit if c in cases)
    print(f"  scope5 验收基线 {len(live)} 条 → 前置校验命中其中 {len(hit)} 条 → 审核层可比基线缩到 {len(rest)} 条")
    print(f"    被拦截那批原先的机器结论：{dict(Counter(live[c] for c in hit))}")
    print(f"    被拦截那批的设计标签（期望结论）：{dict(exp)}")
    print(f"    放行那批原先的机器结论：{dict(Counter(live[c] for c in rest))}")
    print(f"  含义：拦截不等于改判。这 {len(hit)} 条不再进链路，审核指标的分母与噪声底"
          f"（原 2/{len(live)}≈3pp）要按 {len(rest)} 条重述。")
    print("  分流层恢复降档（P2）的前置条件即本层的必备要素清单；本层就位后文案零命中才开始有含义，")
    print("  但 P2 是否恢复要单独实测，不在本层声称。")
    selftest()
    got_c, bad_c = score_claims()
    bad_ids = {b.split(":", 1)[0] for b in bad_c}
    print("\n[5] 必备要素清单用例判分（`data/cases_claims.jsonl`，只跑本地，不进评测基线）")
    if got_c:
        print(f"  {'不通过' if bad_c else '通过'}：{len(got_c) - len(bad_ids)}/{len(got_c)} 条五项读数全对")
        for o in got_c:
            mark = "×" if o["case_id"] in bad_ids else "√"
            print(f"    {mark} {o['case_id']:7s} 拦 {str(o['blocked']):5s} 成因 {'+'.join(o.get('block_causes') or []) or '-':34s} 缺材料 {','.join(o['missing_materials']) or '-':12s} 缺文字呈现 {','.join(o['missing_statements']) or '-':12s} 适用性 {o['applicability']}")
    for b in bad_c[:20]:
        print(f"    - {b}")
    rows = claim_rows()
    declared = [r for r in rows if r["documents"][0] == "declared"]
    absent = [r for r in rows if r["in_text"] != r["elements"]]
    amb = [r for r in rows if r["applicability"] == "存疑"]
    print("\n[6] 老案例在清单下的覆盖现算（`documents` 三态，已参与拦截）")
    print(f"  强制要素组合内 {len(rows)} 条：凭证已申报 {len(declared)}／未设定 {len(rows) - len(declared)}")
    print(f"  文案未提及至少一项要素：{len(absent)} 条 {[r['case_id'] for r in absent]}")
    print(f"  适用性存疑（被动件与主动件同顶层）：{len(amb)} 条 {[r['case_id'] for r in amb]}")
    for r in rows:
        mark = "已申报" if r["documents"][0] == "declared" else ("明确未上传" if r["documents"][0] == "none" else "未设定")
        print(f"    {r['case_id']:7s} {r['region']:3s} {'/'.join(r['elements']):22s} 文案命中 {len(r['in_text'])}/{len(r['elements'])} 凭证 {mark} 期望{r['expected']}")
    mat_rows = [r for r in rows if r["documents"][0] == "declared" and any(
        not re.search(MATERIAL_DOC_RE[e], " ".join(str(x) for x in (load_cases()[r["case_id"]]["product"].get("documents") or [])))
        for e in r["elements"] if ELEMENT_KIND[e] == "material")]
    txt_rows = [r for r in rows if any(
        ELEMENT_KIND[e] == "statement" and not re.search(STATEMENT_RE[e], " ".join(
            str(load_cases()[r["case_id"]]["product"].get(k) or "") for k in ("title", "category", "attributes", "description")))
        for e in r["elements"])]
    print("  含义：清单已接入拦截，老案例的增量拦截分两格——材料格＝documents 为数组且缺材料的条数"
          f"（当前 {len(mat_rows)} 条），文字格＝statement 档在提交文案里整词缺席的条数"
          f"（当前 {len(txt_rows)} 条，与是否申报凭证无关）。存疑顶层（electronic 未声明为 true）两格都不拦。")


if __name__ == "__main__":
    main()
