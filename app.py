"""GUARD-Agent Web UI（Streamlit）。

三页职责
--------
商品审核      ：填单条商品 -> 跑 LangGraph 链路 -> 结构化结论 + 完整过程回放。
知识库        ：看 policies.txt 条款、重建 ChromaDB 索引、单独试检索命中效果。
审计查询与复核：查历史、看步骤、人工改判回写（改判优先展示，模型原判保留）。

关于运行模式单选：选项在「商品审核」页内（侧栏只留功能页选择和当前模式回显），因为模式改变的
就是这一页的链路行为；知识库的 embedding 重建也受它影响，所以那里给的是"切到真实模式"的跳转
按钮而不是第二个选择器。这里调的是 config.set_demo_mode()，它写的是进程内运行时覆盖，优先级高于
.env 里的 GUARD_DEMO_MODE；选"默认模式"时传 None，把判断权交回环境变量。
Streamlit 每次交互都会重跑本脚本，且控件不在当前页时它自身的状态会被丢弃，所以模式一律存在
非控件键 mode_choice 里，并在每次 rerun 开头重新落一次覆盖，不能只在回调里设一次。

严格报错只加在 UI 层（真实模式：预检不过禁止提交 + 跑完复查是否降级），core.py 的降级
兜底保持原样——链路韧性归链路，用户意图归界面，命令行跑不该被网页的开关影响。
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
from config import SETTINGS
from db import database as db

st.set_page_config(page_title="GUARD-Agent 跨境商品合规审核", page_icon="🛡", layout="wide")

VERDICT_LABELS = {
    "pass": "✅ 通过",
    "review": "⚠️ 待人工复核",
    "reject": "⛔ 驳回",
}
SEVERITY_LABELS = {"low": "低", "medium": "中", "high": "高", "critical": "严重"}
# 单选文案 -> config.set_demo_mode 的入参。None 表示"不设覆盖"，把判断权交回 .env；
# True/False 是 UI 强制覆盖，优先级高于 .env 里的 GUARD_DEMO_MODE。
MODE_OPTIONS = {
    "默认模式（Default）": None,
    "演示模式（Demo）": True,
    "真实模式（Live）": False,
}
MODE_HELP = {
    "默认模式（Default）": "不覆盖任何东西，行为完全由 .env 的 GUARD_DEMO_MODE 与凭证齐不齐决定。",
    "演示模式（Demo）": "强制零 API 调用：RAG 走本地关键词兜底，图片不取证，结论上限 review。",
    "真实模式（Live）": "强制走真实模型，并开启严格报错：预检不过直接禁止提交，跑出降级也会报错。",
}
# MODE_HELP 只在「系统信息」折叠面板里显示：侧栏常驻位置不放模式说明，避免和主区域提示条重复。
DEFAULT_MODE = "默认模式（Default）"


def current_mode() -> str:
    """当前运行模式文案；模式选择器只存在于「商品审核」页，其他页靠这个键回显。"""
    choice = st.session_state.get("mode_choice", DEFAULT_MODE)
    return choice if choice in MODE_OPTIONS else DEFAULT_MODE


def apply_mode_choice(choice: str) -> None:
    """把模式写进 session_state 并立刻落到运行时覆盖上（幂等，可反复调）。"""
    st.session_state["mode_choice"] = choice
    config.set_demo_mode(MODE_OPTIONS[choice])


def render_mode_selector() -> str:
    """「商品审核」页的模式次选控件：横向单选，选中即生效并触发重跑刷新提示条。"""
    names = list(MODE_OPTIONS)
    choice = st.radio(
        "运行模式",
        names,
        index=names.index(current_mode()),
        horizontal=True,
        key="mode_radio",
        help="只影响本页链路；知识库的向量索引重建同样受它约束，切页后可在侧栏看到当前模式。",
        # on_change 在脚本主体之前执行，侧栏的模式回显才不会落后一次交互；
        # 下面的 apply_mode_choice 负责首次渲染（回调没触发时）把状态补齐。
        on_change=lambda: apply_mode_choice(st.session_state.get("mode_radio", DEFAULT_MODE)),
    )
    apply_mode_choice(choice)
    return choice

# ==============================================================================
# 侧边栏：模式与凭证状态（每次 rerun 都要重设，见模块开头说明）
# ==============================================================================


def render_sidebar() -> str:
    st.sidebar.title("🛡 GUARD-Agent")
    # 运行模式选择器已挪到「商品审核」页：它改变的是那一页的链路，放在侧栏会让人以为
    # 三个功能页各有一套模式。这里只回显当前模式，避免切页后看不出正在跑什么。
    st.sidebar.caption(f"当前运行模式：{current_mode()}（在「商品审核」页切换）")

    # 凭证只在"会真调用"且确实缺的时候打扰用户；配置详情一律收进下面的折叠面板
    if SETTINGS.missing_credentials() and not SETTINGS.demo_mode:
        st.sidebar.error("缺少凭证：" + "、".join(SETTINGS.missing_credentials()) + "\n请填 .env，或到「商品审核」页切到演示模式")

    page = st.sidebar.radio("功能", ["商品审核", "知识库", "审计查询与人工复核"], label_visibility="collapsed")
    with st.sidebar.expander("系统信息", expanded=False):
        override = config.get_demo_override()
        choice = current_mode()
        st.caption(SETTINGS.masked_summary())
        st.caption(
            f"演示模式来源：{'UI 单选覆盖（' + choice + '）' if override is not None else '.env 的 GUARD_DEMO_MODE'}\n\n"
            f"当前模式说明：{MODE_HELP[choice]}\n\n"
            f"规则库：`{SETTINGS.policies_path}`\n\n"
            f"审计库：`{SETTINGS.sqlite_path}`\n\n"
            f"Chroma：`{SETTINGS.chroma_dir}` / 集合 `{SETTINGS.chroma_collection}`\n\n"
            f"Embedding：`{SETTINGS.embedding_model}`（维度参数当前未透传，属预留）"
        )
    return page


def mode_badge() -> str:
    if SETTINGS.demo_mode:
        return "演示模式 · 零 API 调用，结论不可作为合规判定"
    return "真实模型链路 · 会消耗 DeepSeek / DashScope 额度"


def render_mode_banner() -> bool:
    """主区域表单上方的模式提示；返回 True 表示当前允许提交审核。

    真实模式在这里做"严格预检"：缺 Key 或向量索引没就绪就直接禁止提交并说明补救入口。
    之所以放在 UI 层而不是往 core.py 加开关——core 的降级逻辑是链路韧性，UI 的严格是
    用户意图，两者不该互相污染：命令行跑还是照常降级，只有这个页面按你说的不降级。
    """
    choice = current_mode()
    if choice == "演示模式（Demo）":
        st.info("当前处于沙盒演示模式，不消耗API额度。正在使用本地预设数据与规则匹配。")
        return True
    if choice == "真实模式（Live）":
        blockers = []
        missing = SETTINGS.missing_credentials()
        if missing:
            blockers.append("缺少凭证：" + "、".join(missing) + "（请填 .env）")
        from rag import retriever

        if not retriever.vectorstore_ready():
            blockers.append("ChromaDB 向量索引缺失或条数与规则库不符（请到「知识库」页点「重建 ChromaDB 索引」）")
        if blockers:
            st.error("当前处于全链路实盘模式，正在强制调用真实大模型。\n\n" + "\n".join(f"- {b}" for b in blockers))
            st.warning("严格模式已生效：以上问题会导致链路降级为本地兜底，因此本次提交已被禁止。")
            return False
        st.success("当前处于全链路实盘模式，正在强制调用真实大模型。")
        return True
    st.info("当前处于默认配置模式，系统将自动读取环境变量运行。")
    return True


def strict_postcheck(data: dict[str, Any], has_images: bool = False) -> list[str]:
    """真实模式跑完后检查有没有偷偷降级；返回问题清单，UI 层报错而不是静默显示 success。"""
    if current_mode() != "真实模式（Live）":
        return []
    if str((data.get("run_record") or {}).get("mode") or data.get("mode") or "") == "reused":
        # 命中复用短路时这里看的每一项都是设计行为：条款名目从本地条款库还原（mode=reuse-catalog）、
        # 工具记录为空、成本列全 0、结论来自历史那一条真审。报成"链路降级，不可当实盘结果"
        # 会让人以为实盘跑坏了；正确的说明是"本次没有重新审核，结论复用自 run X"，
        # 那句由 result_notices 的第一条给出，不在这里重复。
        return []
    problems: list[str] = []
    verdict = data.get("verdict") or {}
    if verdict.get("_demo") or str(verdict.get("engine", "")).startswith("local"):
        problems.append("结论由本地规则兜底生成，未经大模型推理")
    hits = data.get("policy_hits") or []
    fb = sorted({h.get("mode") for h in hits if h.get("mode") != "semantic"})
    if fb:
        problems.append(f"条款检索走了兜底通道：{', '.join(str(x) for x in fb)}（向量索引或 embedding Key 不可用）")
    for rec in data.get("tool_records") or []:
        if rec.get("name") != "image_text_extractor":
            continue
        # 没图时规划节点本来就会跳过取证，这不算降级
        if not has_images and rec.get("mode") == "skipped":
            continue
        if rec.get("mode") in ("error", "demo", "skipped"):
            problems.append(f"图片取证未完成：mode={rec.get('mode')}")
    if data.get("errors"):
        problems.append("链路告警：" + json.dumps(data["errors"], ensure_ascii=False)[:300])
    return problems


# ==============================================================================
# 页一：商品审核
# ==============================================================================

# 演示模板不再在本文件里手写第二份：唯一来源是 data/cases.jsonl 的 usage=demo 子集。
# 案例库里的 product.images 已被 core 解析成绝对路径，套模板时直接落到图片引用输入框。
def _demo_templates() -> tuple[dict[str, dict[str, Any]], str]:
    """返回 {下拉标签: 商品字段} 与一条告警文案（案例库读不出来时给 UI 看）。

    下拉标签用商品标题：injection 是「这条案例注入了什么违规」，属于标注口径，
    套模板的人要看的是标题本身长什么样；case_id 前缀保留，便于回查案例库。
    """
    templates: dict[str, dict[str, Any]] = {"空白": {}}
    try:
        from agent.core import demo_cases

        for case in demo_cases():
            product = case["product"]
            name = str(product.get("title") or "").strip() or str(case.get("category") or "").strip()
            if len(name) > 34:
                name = name[:34] + "…"
            label = f"{case['case_id']}｜{name}"
            templates[label] = product
    except Exception as exc:
        return {"空白": {}}, f"案例库读取失败，演示模板只剩「空白」：{exc}"
    return templates, ""


def render_audit_page() -> None:
    st.title("商品合规审核")
    render_mode_selector()
    can_submit = render_mode_banner()

    templates, template_error = _demo_templates()
    if template_error:
        st.warning(template_error)

    # 模板选择放在表单外：表单内的控件只在点「开始审核」时才回传，
    # 放在表单里换模板不会立刻重跑，字段就填不上。
    tpl = st.selectbox("套用样例模板（来自案例库 usage=demo）", list(templates))
    preset = templates[tpl]
    # 字段 key 带模板名：换模板等于换控件，Streamlit 才会用新的 value 重建输入框；
    # 同一模板内的手工修改在重跑之间照常保留。
    key_suffix = f"::{tpl}"
    # 素材在第 7 步才生成；模板里的图片路径已解析成绝对路径，这里提前点名缺失文件，
    # 免得跑出"取证失败"却看不出是缺图还是链路问题。
    missing_assets = [
        ref for ref in (preset.get("images") or [])
        if not str(ref).startswith(("http://", "https://")) and not Path(str(ref)).exists()
    ]
    if missing_assets:
        st.warning(
            f"该样例的 {len(missing_assets)} 个本地素材尚未生成，本轮图片取证会失败并转人工："
            + "、".join(Path(str(p)).name for p in missing_assets[:4])
            + ("…" if len(missing_assets) > 4 else "")
        )

    with st.form("product_form"):
        c1, c2 = st.columns(2)
        title = c1.text_input("标题 *", value=preset.get("title", ""), placeholder="商品完整标题", key="f_title" + key_suffix)
        category = c2.text_input("类目", value=preset.get("category", ""), placeholder="如 箱包/女士手袋", key="f_category" + key_suffix)
        c3, c4 = st.columns(2)
        marketplace = c3.text_input("目标站点", value=preset.get("marketplace", ""), placeholder="如 Amazon US / Amazon DE / Amazon UK", key="f_marketplace" + key_suffix)
        origin = c4.text_input("产地/发货", value=preset.get("origin", ""), placeholder="如 中国 广东", key="f_origin" + key_suffix)
        c5, _ = st.columns(2)
        # 使用人群是审核员：这个字段是审核员手里的卖家档案引用，不是卖家自填项。
        # 留空 = 这一条没有可比对的档案 → 结论不参与复用（不是"该卖家没有凭证"）。
        seller_ref = c5.text_input(
            "卖家档案引用（选填，用于同一卖家多条 Listing 归队与结论复用）",
            value=preset.get("seller_ref", ""), placeholder="如 S-IM6 / 店铺编号", key="f_seller" + key_suffix,
            help="R-IP-001 的豁免看的是该卖家有无授权凭证，所以同内容跨卖家不得复用结论。"
                 "留空即按不可复用处理；它不进商品文案匹配、不进提示词，不影响判定结果。",
        )
        description = st.text_area(
            "详情描述", value=preset.get("description", ""), height=110, key="f_description" + key_suffix,
            placeholder="卖点、材质、认证、售后承诺等文案（虚假宣传与 AI 素材判定的主要输入）",
        )
        attributes = st.text_input("SKU 关键属性", value=preset.get("attributes", ""), placeholder="材质:头层牛皮; 五金:金色; 尺寸:28x18x10cm", key="f_attributes" + key_suffix)
        images = st.text_area(
            "图片引用（每行一个：本地路径或公网 URL，最多取前 4 张）",
            value="\n".join(preset.get("images") or []),
            height=80, key="f_images" + key_suffix,
            placeholder="D:/Qoder/GUARD-Agent/samples/IM6-V1.png\nhttps://example.com/main.jpg",
            help="一次调用送全部图片，模型才能横向比对同商品不同图的细节一致性——这是识别 AI 生成素材的关键信号",
        )
        # 凭证申报三态：未设定 / 已上传（带清单）/ 确认未上传。语义必须互斥，
        # 否则前置层会把"卖家没填这一栏"读成"卖家没交材料"，等于用空白造一条违规。
        doc_opts = ["不清楚／稍后补", "已上传（逐行列出编号或文件名）", "确认未上传"]
        preset_docs = preset.get("documents")
        if isinstance(preset_docs, list):
            doc_index = 1 if preset_docs else 2
            preset_doc_text = "\n".join(str(d) for d in preset_docs)
        else:
            doc_index = 0
            preset_doc_text = ""
        doc_state = st.radio(
            "强制认证材料申报（玩具、电子等类目的准入凭证）", doc_opts, index=doc_index,
            key="f_docstate" + key_suffix,
            help="选「不清楚」＝未申报，前置层不会据此拦你；选「已上传」要逐行列出，"
                 "选「确认未上传」＝明确没有。除证书外，类目×站点还要求在文案里写出强制标注"
                 "（如小零件警告、欧盟责任人），文案里没有同样会被退回补写。这一层只退回补材料，不出任何合规结论。",
        )
        doc_list = st.text_area(
            "凭证清单（每行一份：证书名 + 编号）", value=preset_doc_text, height=70, key="f_docs" + key_suffix,
            placeholder="CPC 24CPS-1187\nFCC ID 2AXXX-YYYY",
            help="材料类型要对得上清单要求：交 CE-DoC 不等于交了 CPC，对不上仍算缺材料。",
        )
        elec_opts = ["不确定", "含电子／无线部件", "不含电子／无线部件"]
        elec_index = {True: 1, False: 2}.get(preset.get("electronic"), 0)
        electronic = st.radio(
            "是否含电子／无线部件（仅影响 电子配件／手机配件 类目的清单适用性）", elec_opts,
            index=elec_index, horizontal=True, key="f_elec" + key_suffix,
            help="移动电源、蓝牙耳机算「含」；手机壳、支架、数据线算「不含」，不含即不要求 FCC/CE 合格标志。",
        )
        submitted = st.form_submit_button("开始审核", type="primary", width="stretch", disabled=not can_submit)

    if not submitted:
        _show_last_result()
        return
    if not title.strip() and not description.strip():
        st.error("标题与详情描述至少填一项，否则没有任何可判定的信息。")
        return

    product = {
        "title": title.strip(),
        "category": category.strip(),
        "marketplace": marketplace.strip(),
        "origin": origin.strip(),
        "description": description.strip(),
        "attributes": attributes.strip(),
        "seller_ref": seller_ref.strip(),
        "images": [line.strip() for line in images.splitlines() if line.strip()],
    }
    docs = [line.strip() for line in doc_list.splitlines() if line.strip()]
    if doc_state.startswith("已上传"):
        if not docs:
            st.error("选了「已上传」就要逐行列出至少一份凭证；一份都没有请改选「确认未上传」。")
            return
        product["documents"] = docs
    elif doc_state.startswith("确认未上传"):
        product["documents"] = []
    else:
        product["documents"] = "unknown"
    if electronic.startswith("不含"):
        product["electronic"] = False
    elif electronic.startswith("含"):
        product["electronic"] = True

    started = datetime.now()
    try:
        with st.spinner(f"链路执行中（真实模式通常 10~30 秒）… 当前模式：{mode_badge()}"):
            from agent.core import run_audit

            result = run_audit(product, audit_sink=db.save_run, trace={"source": "ui"})
    except Exception as exc:
        st.error(f"审核链路异常中断：{exc}")
        with st.expander("堆栈", expanded=False):
            st.code(traceback.format_exc())
        return

    st.session_state["last_audit"] = {
        "product": product,
        "data": result.to_dict(),
        "wall_clock_s": round((datetime.now() - started).total_seconds(), 1),
        "at": datetime.now().isoformat(timespec="seconds"),
    }
    if (result.intake or {}).get("blocked"):
        _show_intake_block(result.intake, (result.run_record or {}).get("block_id", ""))
        return
    _show_result(result.to_dict())


def _show_intake_block(intake: dict, block_id: str = "") -> None:
    """提交前置校验（Layer-0）的拦截面板：只说缺什么、怎么补，不出任何合规结论。

    这里刻意不给 verdict 也不给"可能违规/可能合规"的措辞——这一层的判定依据是清单，
    不是模型，写成审核结论会让人以为系统看过了商品内容。
    """
    from agent.intake_gate import DOCUMENTS_STATE_TEXT, REASON_TEXT

    st.error("提交前置校验未通过：本次提交没有进入审核链路，未调用模型，也没有产生合规结论。")
    st.caption(
        "消耗：0 次模型调用。本次退回已作为一条流水写入 `intake_blocks`"
        + (f"（block `{block_id}`）" if block_id else "")
        + "，不进 `audit_runs`——材料不全的提交不构成一次审核。"
    )
    for r in intake.get("reasons") or []:
        st.markdown(f"- **{REASON_TEXT.get(r, r)}**")
    if intake.get("missing_fields"):
        st.markdown(f"  缺失字段：{'、'.join(f'`{f}`' for f in intake['missing_fields'])}")
    if intake.get("image_detail") and intake.get("image_state") == "primary_unreadable":
        st.markdown(f"  取不到字节的图片引用：{'、'.join(f'`{p}`' for p in intake['image_detail'][:4])}")
    claims = intake.get("claims") or {}
    if claims.get("elements"):
        st.markdown(
            f"  本类目×站点要求：**{'、'.join(claims['elements'])}**"
            f"（适用性 {claims.get('applicability')}，凭证申报"
            f" {DOCUMENTS_STATE_TEXT.get(claims.get('documents_state'), claims.get('documents_state'))}）"
        )
    if claims.get("missing_materials"):
        st.markdown(f"  缺的材料：**{'、'.join(claims['missing_materials'])}**——补交后这一格即清，本层不判违规")
    if claims.get("missing_statements"):
        st.markdown(
            f"  文案里找不到的强制标注（本层不读图，按缺席处理）：{'、'.join(claims['missing_statements'])}"
            "——把标注写进标题／属性／详情，或随凭证申报后重新提交"
        )
    st.markdown(
        f"商品形态判定：**{intake.get('form')}**（{intake.get('form_basis')}）"
        + (f"　⚠️ {intake['form_hint']}" if intake.get("form_hint") else "")
    )
    st.info("补全后重新提交即可正常进入审核。图片必填只针对实体商品；虚拟商品与服务型商品请在 `product.form` 里标注形态。")


def _show_last_result() -> None:
    last = st.session_state.get("last_audit")
    if last:
        data = last["data"]
        if (data.get("intake") or {}).get("blocked"):
            st.caption(f"上次提交：{last['at']} · 前置校验拦截，未进入审核链路")
            _show_intake_block(data["intake"])
            return
        st.caption(f"上次审核：{last['at']} · 墙钟 {last['wall_clock_s']}s · run_id `{data.get('run_id', '')}`")
        _show_result(data)
    else:
        st.info("填写左侧/上方表单后点击「开始审核」。结果会自动写入审计库，可在「审计查询与人工复核」页回看与改判。")


def _confidence_label(value: Any) -> str:
    """对外只说高/中/低：0.82 这种小数会被读成概率承诺，对复核决策没有增益。"""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—"
    return "高" if x >= 0.85 else ("中" if x >= 0.6 else "低")


def _rule_names(data: dict[str, Any]) -> dict[str, str]:
    """rule_id -> 规则名。引用条款由检索命中白名单约束，所以这里必然查得到。"""
    return {
        str(h.get("rule_id")): str(h.get("name") or h.get("rule_id") or "")
        for h in data.get("policy_hits") or []
    }


def result_notices(data: dict[str, Any], has_images: bool = False) -> list[str]:
    """把降级信号翻译成人话。

    判定条件与 strict_postcheck 一致，但不像它那样只在真实模式生效：数据可信度是受众问题
    不是模式问题，演示/默认模式下同样得让复核的人当场看见。
    """
    verdict = data.get("verdict") or {}
    notices: list[str] = []
    reused_from = str((data.get("run_record") or {}).get("reused_from") or "")
    if reused_from:
        notices.append(
            f"本次未重新审核：结论复用自 run `{reused_from}`"
            f"（复用键逐字相同＝同一审核端档案、同一文案、同一图片字节、同一条款与提示词版本；"
            "若那条记录后来被人审改过判，这里给的是改后口径）。要重新实审就改动任一进键的字段"
            "（文案一字之差即换键），或关掉环境里的 `GUARD_REUSE_ENABLED` 再提交"
            "（跑批端的等价开关是 `--no-cache`）。"
        )
    if verdict.get("_demo"):
        notices.append("演示模式下结论由本地规则命中生成，未经大模型推理，不可作为合规判定直接使用。")
    elif str(verdict.get("engine", "")).startswith("local"):
        notices.append("结论由本地规则兜底生成（未调用大模型），只能当作初筛结果。")
    if not reused_from and any(h.get("mode") != "semantic" for h in data.get("policy_hits") or []):
        # 复用行的条款名目来自本地条款库（mode=reuse-catalog），不是"检索降级"，别报错误的告警
        notices.append("条款检索走了本地关键词兜底：表述与规则原文差异较大的条款可能没被召回，请人工确认适用规则是否齐全。")
    for rec in data.get("tool_records") or []:
        if rec.get("name") != "image_text_extractor":
            continue
        mode = rec.get("mode")
        if not has_images and mode == "skipped":
            continue
        if mode == "skipped":
            notices.append("本次未对主图取证：图中文字、品牌标识、AI 生成痕迹均未核查。")
        elif mode == "demo":
            notices.append("图片取证用的是本地预设结果，未真实读图。")
        elif mode == "error":
            notices.append("图片取证调用失败，主图内容未核实。")
    unverified = [c for c in verdict.get("cited_policy") or [] if not c.get("quote_verified")]
    if unverified:
        ids = "、".join(str(c.get("rule_id")) for c in unverified[:6])
        notices.append(f"有 {len(unverified)} 处引用未能在规则库原文中核对（{ids}），该依据建议人工复核。")
    if data.get("errors"):
        notices.append("链路告警：" + json.dumps(data["errors"], ensure_ascii=False)[:300])
    return notices


def _show_result(data: dict[str, Any]) -> None:
    verdict = data.get("verdict") or {}
    errors = data.get("errors") or []
    is_demo = bool(verdict.get("_demo"))
    names = _rule_names(data)

    intake = data.get("intake") or {}
    if intake:
        st.caption(f"链路版本 `{data.get('pipeline_version', '未标注')}` · 前置校验通过（形态 {intake.get('form')}，必录项齐全）")

    headline = VERDICT_LABELS.get(str(verdict.get("verdict", "review")), str(verdict.get("verdict")))
    line = f"结论：{headline} ｜ 严重度：{SEVERITY_LABELS.get(str(verdict.get('severity')), verdict.get('severity'))} ｜ 置信度：{_confidence_label(verdict.get('confidence'))}"
    if is_demo:
        st.warning(line)
    elif errors:
        st.error(f"{line}（链路存在告警）｜ {json.dumps(errors, ensure_ascii=False)}")
    else:
        st.success(line)
    st.markdown(f"**风险域**：{verdict.get('risk_domain', '—')} ｜ **违规类型**：{verdict.get('violation_type', '—')}")

    # 真实模式下把静默降级显式化：链路本身为了鲁棒会兜底，但用户选了三档里的"实盘"就该知道有没有真调用
    snapshot = (data.get("run_record") or {}).get("product_snapshot") or {}
    has_images = bool(int(snapshot.get("image_count") or 0)) or bool(snapshot.get("image_refs"))
    problems = strict_postcheck(data, has_images=has_images)
    if problems:
        st.error("严格模式（真实）检测到链路降级，本结论不可当作实盘结果使用：\n\n" + "\n".join(f"- {p}" for p in problems))
    else:
        for notice in result_notices(data, has_images=has_images):
            st.warning(notice)

    # 两个视图共用同一次运行结果，只是排的深浅不同；技术视图是原样保留的过程回放。
    tab_biz, tab_tech = st.tabs(["🧾 审核视图", "🔧 技术视图"])
    with tab_biz:
        _render_business_view(data, verdict, names)
    with tab_tech:
        _render_technical_view(data)

    st.download_button(
        "下载本次审核完整 JSON",
        data=json.dumps(data, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        file_name=f"guard_{data.get('run_id', 'run')}.json",
        mime="application/json",
    )


def _render_business_view(data: dict[str, Any], verdict: dict[str, Any], names: dict[str, str]) -> None:
    """复核决策真正要看的东西：怎么改 -> 依据哪条 -> 看到了什么 -> 完整推理。"""
    if verdict.get("suggested_fix"):
        st.markdown("**整改建议**")
        st.markdown(str(verdict["suggested_fix"]))
    else:
        st.caption("本次未给出具体整改动作。")

    cited = verdict.get("cited_policy") or []
    if cited:
        st.markdown(f"**判定依据（{len(cited)} 条规则）**")
        for c in cited:
            rid = str(c.get("rule_id"))
            label = f"{names[rid]}（{rid}）" if names.get(rid) else rid
            if not c.get("quote_verified"):
                label += " ｜⚠️ 原文未核对"
            st.markdown(f"- {label}")
        with st.expander("查看引用到的条款原文", expanded=False):
            for c in cited:
                quote = str(c.get("quote") or "").strip()
                rid = str(c.get("rule_id"))
                st.markdown(f"**{names.get(rid, rid)}（{rid}）**")
                st.markdown(quote[:1200] + "…" if len(quote) > 1200 else (quote or "（本次未带回原文片段）"))
                st.divider()

    if verdict.get("evidence"):
        with st.expander(f"取证要点（{len(verdict['evidence'])} 条）", expanded=False):
            for line in verdict["evidence"]:
                st.markdown(f"- {line}")

    reasoning = verdict.get("reasoning") or {}
    for key, label in (
        ("policy", "① 适用条款 Policy"),
        ("guidance", "② 平台执行口径 Guidance"),
        ("violation", "③ 违规认定 Violation"),
        ("exception", "④ 豁免与反证 Exception"),
    ):
        if reasoning.get(key):
            with st.expander(label, expanded=key in ("policy", "violation")):
                st.markdown(str(reasoning[key]))


def _render_technical_view(data: dict[str, Any]) -> None:
    """工程侧口径：成本与耗时指标、契约核验、检索候选、工具调用、按步编号的审计流水。"""
    verdict = data.get("verdict") or {}
    m = data.get("metrics") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM 调用", m.get("llm_calls", 0))
    c2.metric("Token 用量", m.get("total_tokens", 0))
    c3.metric("链路耗时", f"{m.get('latency_ms', 0)} ms")
    c4.metric("契约重试", data.get("run_record", {}).get("json_retries", 0))
    st.caption(f"判定引擎：{verdict.get('engine', '—')} ｜ 是否违规：{verdict.get('is_violation')}")

    cited = verdict.get("cited_policy") or []
    if cited:
        tech_names = _rule_names(data)
        st.markdown(f"**引用条款核验（{len(cited)} 处）**")
        st.dataframe(
            pd.DataFrame([
                {
                    "规则ID": c.get("rule_id"),
                    "名称": tech_names.get(str(c.get("rule_id")), ""),
                    "核验": "✅" if c.get("quote_verified") else "❌",
                    "来源": c.get("quote_source", ""),
                    "条款原文片段": str(c.get("quote", ""))[:90],
                }
                for c in cited
            ]),
            hide_index=True, width="stretch",
        )

    hits = data.get("policy_hits") or []
    if hits:
        with st.expander(f"检索到的候选条款（{len(hits)}）", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"规则ID": h.get("rule_id"), "名称": h.get("name"), "相似度": h.get("score"),
                     "检索方式": h.get("mode"), "严重度": h.get("severity")} for h in hits
                ]),
                hide_index=True, width="stretch",
            )

    records = data.get("tool_records") or []
    if records:
        with st.expander(f"工具调用（{len(records)}）", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"工具": r.get("name"), "模式": r.get("mode"), "引擎": r.get("engine"),
                     "耗时ms": r.get("latency_ms")} for r in records
                ]),
                hide_index=True, width="stretch",
            )
            for rec in records:
                st.caption(f"{rec.get('name')} → {rec.get('mode')}")
                st.json(rec.get("evidence") or rec.get("summary") or {}, expanded=False)

    steps = data.get("steps") or []
    if steps:
        # 复用行的步骤属于被复用那条 run（本条 run 一步没写），标题要写明出处，否则读成"这次跑出来的"
        _from = str((data.get("run_record") or {}).get("reused_from") or "")
        _label = f"来自 run `{_from}`，本次零步骤" if _from else "已入库"
        with st.expander(f"审计步骤流水（{len(steps)} 步，{_label}）", expanded=False):
            table = pd.DataFrame([
                {"#": s.get("step_no"), "事件": s.get("event_type"), "节点": s.get("node"),
                 "耗时ms": s.get("latency_ms"), "时间": s.get("at"),
                 "内容摘要": json.dumps(s.get("content"), ensure_ascii=False, default=str)[:160]}
                for s in steps
            ])
            st.dataframe(table, hide_index=True, width="stretch")
            pick = st.selectbox("查看某一步的完整内容", [f"#{s['step_no']} {s['event_type']}" for s in steps], index=None, placeholder="选择步骤…")
            if pick:
                target = next((s for s in steps if f"#{s['step_no']}" == pick), None)
                if target:
                    st.json(target.get("content"), expanded=True)


# ==============================================================================
# 页二：知识库
# ==============================================================================


def render_kb_page() -> None:
    from rag import retriever

    st.title("合规知识库")
    st.caption(f"来源文件：{SETTINGS.policies_path} ｜ Chroma 目录：{SETTINGS.chroma_dir} ｜ 集合：{SETTINGS.chroma_collection}")
    st.caption(
        f"当前运行模式：{current_mode()}（选择器在「商品审核」页）。本页受它影响的两处："
        "检索试跑的通道（演示模式必走关键词兜底）与向量索引重建（演示模式不允许调用 embedding）。"
    )

    docs = retriever.load_policy_documents()
    st.metric("已解析条款数", len(docs))
    if not docs:
        st.error("policies.txt 里没有解析到任何 [R-XXX-000] 条款块。")
        return

    st.dataframe(
        pd.DataFrame([
            {"规则ID": d.rule_id, "名称": d.name, "风险域": d.risk_domain,
             "严重度": d.severity, "违规类型": d.violation_type} for d in docs
        ]),
        hide_index=True, width="stretch",
    )
    pick = st.selectbox("查看条款原文", [f"{d.rule_id} {d.name}" for d in docs])
    if pick:
        doc = next(d for d in docs if f"{d.rule_id} {d.name}" == pick)
        st.code(doc.raw_text, language="markdown")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("**检索试跑**")
        query = st.text_area("试跑查询（可粘贴商品文案）", height=90, placeholder="头层牛皮 商场同款 支持专柜验货 AI精修实拍图 SGS检测报告")
        k = st.slider("返回条数 k", 1, min(10, len(docs)), min(5, len(docs)))
        if st.button("试检索", type="primary") and query.strip():
            with st.spinner("检索中…"):
                hits = retriever.retrieve_rules(query.strip(), k=k)
            st.dataframe(
                pd.DataFrame([
                    {"规则ID": h.rule_id, "相似度": round(h.score, 4), "检索方式": h.mode,
                     "名称": h.name, "严重度": h.severity} for h in hits
                ]),
                hide_index=True, width="stretch",
            )
            modes = {h.mode for h in hits}
            if modes == {"keyword-fallback"}:
                st.info("本次走的是关键词兜底：说明当前为演示模式，或向量索引不可用（可在右侧重建）。")
    with right:
        st.markdown("**向量索引**")
        st.write("索引就绪：" + ("是" if retriever.vectorstore_ready() else "否"))
        st.caption("cosine 距离只在集合创建时生效；改了相似度口径或新增了条款，需要重建。")
        # 演示模式下重建按钮直接置灰：按钮只在被点击的那一次 rerun 返回 True，
        # 把"切换模式"的按钮嵌在它下面会永远点不到，所以跳转入口平铺在外面。
        if SETTINGS.demo_mode:
            st.caption("当前为演示模式，重建会调用 embedding API，按钮已置灰。")
            if st.button("切到真实模式（Live）", key="kb_switch_live"):
                apply_mode_choice("真实模式（Live）")
                st.rerun()
        if st.button("重建 ChromaDB 索引（需 DASHSCOPE Key）", disabled=SETTINGS.demo_mode):
            with st.spinner("逐条写入向量库…"):
                try:
                    vs = retriever.build_vectorstore(force_rebuild=True)
                    try:
                        # 文档数只是确认信号，读不到不该让整个重建按钮报错
                        count = vs._collection.count()
                    except Exception:
                        count = None
                    st.success("重建完成" + (f"，集合内文档数：{count}" if count is not None else "（文档数未读出，可用左侧试检索验证）"))
                except Exception as exc:
                    st.error(f"重建失败：{exc}")


# ==============================================================================
# 页三：审计查询与人工复核
# ==============================================================================

_WINDOW_DAYS = {"近 24 小时": 1, "近 7 天": 7, "近 30 天": 30, "全部": 3650}


def render_block_trace() -> None:
    """退回流水面板（intake_blocks）：被前置校验拦下的提交在这里查，不在下面的审核列表里。

    这张表刻意没有结论字段，所以面板也不写"该商品是否违规"；它能回答的只有三件事：
    谁被拦（商品摘要）、因哪一条成因被拦、同一份材料被退回了几次。
    """
    stats = db.block_stats()
    with st.expander(f"前置校验退回流水（{stats['blocks']} 条 · 成因 {len(stats['reasons'])} 类 · 重复提交 {stats['repeat_rows']} 条）", expanded=False):
        if not stats["blocks"]:
            st.caption("库里没有退回记录。注意这不等于「没有材料不全的提交」：拦截留痕接入之前的被拦提交在库里没有行，"
                       "要历史读数跑 `python -m agent.block_report --backfill`（从既有结果文件重建，只读预演，加 --apply 才写库）。")
            return
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("退回条数", stats["blocks"])
        c2.metric("去重后提交", stats["distinct_texts"])
        c3.metric("同一文案重复", stats["repeat_rows"])
        c4.metric("多成因条数", stats["multi_reason_rows"])
        if stats["reasons"]:
            st.caption("成因分布（一条提交可有多个成因，故合计可大于条数）")
            st.bar_chart(dict(stats["reasons"]))
        rows = db.list_blocks(limit=50)
        st.dataframe(
            pd.DataFrame([
                {
                    "block_id": r["block_id"], "时间": r["at"], "来源": r["source"] or "—",
                    "模式": r["mode"] or "—", "案例": r["case_id"] or "—",
                    "成因": " / ".join(r["reasons"]), "形态": r["form"] or "—",
                    "缺失字段": ", ".join(r["missing_fields"]) or "—", "图片状态": r["image_state"] or "—",
                    "缺的材料": ", ".join(r["claim_missing_materials"]) or "—",
                    "同文案退回次数": r["same_text_submissions"],
                } for r in rows
            ]),
            hide_index=True, width="stretch",
        )
        states = db.aggregate()["intake_states"]
        st.caption(f"最早 {stats['first_at']} ｜ 最近 {stats['last_at']} ｜ 来源分布 {stats['by_source']}")
        st.caption(
            f"合看两张表：库里放行 {states.get('pass', 0)} 条（audit_runs.intake_state='pass'）／退回 {stats['blocks']} 条"
            f"（本表），未留痕的历史行 {states.get('(未留痕)', 0)} 条。"
            "　本表无结论字段：退回不等于违规，补材料后重新提交才进审核。"
        )


def render_history_page() -> None:
    st.title("审计查询与人工复核")
    render_block_trace()
    if not db.aggregate()["runs"]:
        st.info("审计库还没有审核结论。先到「商品审核」页跑一次，结果会自动落库。")
        return

    # 筛选条件先定义、再算指标：demo 与 live 混在一起统计会把平均置信度和结论分布拉歪，
    # 表格却按筛选显示，用户看到的就是"数字和列表对不上"。指标卡与图表共用同一组条件。
    f1, f2, f3, f4, f5 = st.columns([1, 1, 1, 2, 1])
    window = f1.selectbox("时间窗", list(_WINDOW_DAYS), index=1)
    verdict_filter = f2.selectbox("结论", ["全部", "pass", "review", "reject"], format_func=lambda v: "全部" if v == "全部" else VERDICT_LABELS.get(v, v))
    mode_filter = f3.selectbox(
        "模式", ["全部", "live", "demo", "reused"],
        format_func=lambda m: {"全部": "全部", "live": "仅真实链路", "demo": "仅演示模式",
                               "reused": "仅复用短路"}[m])
    keyword = f4.text_input("关键词（run_id / 风险域 / 违规类型 / 整改建议）")
    only_reviewed = f5.checkbox("仅看已改判", value=False)

    flt = {
        "verdict": None if verdict_filter == "全部" else verdict_filter,
        "mode": None if mode_filter == "全部" else mode_filter,
        "keyword": keyword or None,
        "since_ts": (datetime.now(timezone.utc) - timedelta(days=_WINDOW_DAYS[window])).timestamp(),
        "only_reviewed": only_reviewed,
    }
    stats = db.aggregate(**flt)
    rows = db.list_runs(limit=200, **flt)
    if not rows:
        st.warning("当前条件下没有记录（放宽时间窗，或把模式筛选切回「全部」）。")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("审核总数", stats["runs"])
    c2.metric("已人工改判", stats["reviewed"])
    c3.metric("触发契约重试", stats["retried"])
    c4.metric("平均置信度", stats["avg_confidence"])
    c5.metric("平均耗时", f"{stats['avg_duration_ms']} ms")
    if stats["reused"]:
        # 复用行是"没真审的一次提交"：token／耗时／置信度全是抄来的，混进指标卡会把平均成本压低。
        # 所以它们不进上面五个数，只在下面单独报一笔，并与退回流水合看才是提交总量。
        st.caption(
            f"另有 {stats['reused']} 条走复用短路（mode=reused，零调用、结论抄自历史行），"
            "未计入审核总数、平均置信度与平均耗时。"
        )
    r1, r2 = st.columns(2)
    with r1:
        st.caption(f"结论分布（人工改判优先｜{mode_filter}｜{window}）")
        st.bar_chart({VERDICT_LABELS.get(k, k): v for k, v in stats["verdicts"].items()})
    with r2:
        st.caption("命中最多的条款")
        if stats["top_rules"]:
            st.bar_chart(dict(stats["top_rules"]))
        else:
            st.caption("（当前筛选下没有引用条款）")

    st.divider()

    table_rows = [
        {
            "run_id": r["run_id"], "时间": r["started_at"], "模式": r["mode"],
            "模型结论": VERDICT_LABELS.get(r["verdict"], r["verdict"]),
            "人工结论": VERDICT_LABELS.get(r["human_verdict"], "—") if r.get("human_verdict") else "—",
            "最终": VERDICT_LABELS.get(r["effective_verdict"], r["effective_verdict"]),
            "严重度": r["severity"], "置信": r["confidence"],
            "风险域": r["risk_domain"], "引用": ", ".join(r["cited_rule_ids"][:4]),
            "token": r["total_tokens"], "重试": r["json_retries"],
        } for r in rows
    ]
    # 只有真出现复用行时才多这一列：常态下库里全是 live 行，凭空留一格空列反而像缺数据
    if any(str(r.get("reused_from") or "") for r in rows):
        for tr, r in zip(table_rows, rows):
            tr["复用自"] = r.get("reused_from") or "—"
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    st.download_button(
        "导出当前筛选结果 CSV",
        data=pd.DataFrame([{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows]).to_csv(index=False).encode("utf-8-sig"),
        file_name=f"guard_runs_{datetime.now():%Y%m%d_%H%M%S}.csv",
        mime="text/csv",
    )

    pick = st.selectbox("选择一条记录查看详情", [f"{r['started_at']}  {r['run_id']}  [{r['effective_verdict']}]" for r in rows])
    if not pick:
        return
    run_id = pick.split()[1]
    detail = db.get_run(run_id)
    if not detail:
        st.error("记录读取失败。")
        return
    render_run_detail(detail)


def render_run_detail(detail: dict[str, Any]) -> None:
    st.divider()
    st.subheader(f"run `{detail['run_id']}`")
    st.caption(f"模式：{detail['mode']} ｜ 状态：{detail['status']} ｜ 步骤数：{detail['step_count']} ｜ 开始：{detail['started_at']} → 结束：{detail['finished_at']}")
    if str(detail.get("reused_from") or ""):
        # 复用行没有步骤、没有成本，详情页要说清"这条不是审出来的"，否则人审会在一条抄来的结论上改判
        st.info(
            f"本条为复用短路记录：结论抄自 run `{detail['reused_from']}`，本次未调用模型（0 token／0 步骤）。"
            "要改口径请到原 run 上改判——复用行本身不再被复用（`reused_from` 非空即被准入条件排除），"
            "在这里改判不会影响下一次同内容提交拿到什么结论。"
        )
        st.json({"复用自": detail["reused_from"], "键": detail.get("content_key") or "(未落键)"}, expanded=False)

    d1, d2 = st.columns([2, 3])
    with d1:
        st.markdown("**送审商品信息**")
        st.json(detail.get("product_snapshot") or {}, expanded=False)
        st.markdown("**模型与工具**")
        st.json({"models": detail.get("models_used"), "tools": detail.get("tools_used")}, expanded=False)
        if detail.get("errors"):
            st.error("告警：" + json.dumps(detail["errors"], ensure_ascii=False))
    with d2:
        st.markdown("**结构化结论**")
        st.json(detail.get("result_json") or {}, expanded=True)

    with st.expander(f"审计步骤（{len(db.get_steps(detail['run_id']))}）", expanded=False):
        steps = db.get_steps(detail["run_id"])
        st.dataframe(
            pd.DataFrame([
                {"#": s["step_no"], "事件": s["event_type"], "节点": s["node"], "耗时ms": s["latency_ms"],
                 "内容摘要": json.dumps(s["content"], ensure_ascii=False, default=str)[:180]} for s in steps
            ]),
            hide_index=True, width="stretch",
        )
        for s in steps:
            with st.expander(f"#{s['step_no']} [{s['event_type']}] {s['node']}", expanded=False):
                st.json(s["content"], expanded=True)

    st.divider()
    st.subheader("人工复核")
    model_v = detail.get("verdict", "review")
    st.write(f"模型原判：**{VERDICT_LABELS.get(model_v, model_v)}**（置信度 {detail.get('confidence')}）")
    options = ["（不改判）", "pass", "review", "reject"]
    default_idx = options.index(detail["human_verdict"]) if detail.get("human_verdict") in options else 0
    new_verdict = st.radio(
        "人工结论（改判后成为最终口径，模型原判仍保留用于准确率回归）",
        options, index=default_idx, horizontal=True,
        format_func=lambda v: "（不改判）" if v == "（不改判）" else VERDICT_LABELS.get(v, v),
    )
    note = st.text_input("复核意见", value=detail.get("human_note") or "", placeholder="如：已核验品牌授权书扫描件，判定通过")
    c_save, c_clear = st.columns(2)
    if c_save.button("保存人工结论", type="primary"):
        try:
            if db.set_human_review(detail["run_id"], None if new_verdict == "（不改判）" else new_verdict, note):
                st.success("已回写。")
                st.rerun()
            else:
                st.error("未找到该 run_id。")
        except Exception as exc:
            st.error(f"回写失败：{exc}")
    if c_clear.button("撤销改判（清空人工结论）"):
        db.set_human_review(detail["run_id"], None, "")
        st.success("已撤销，恢复展示模型原判。")
        st.rerun()
    if detail.get("reviewed_at"):
        st.caption(f"上次复核：{detail['reviewed_at']}")


# ==============================================================================
# 路由
# ==============================================================================


def main() -> None:
    db.init_db()
    # 每次 rerun 开头重新落一次运行时覆盖：模式选择器只在「商品审核」页渲染，
    # 停在知识库或审计页时控件本身不存在，只能靠 session_state 里留存的 mode_choice。
    apply_mode_choice(current_mode())
    page = render_sidebar()
    if page == "商品审核":
        render_audit_page()
    elif page == "知识库":
        render_kb_page()
    else:
        render_history_page()


main()
