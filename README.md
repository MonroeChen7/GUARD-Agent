# GUARD-Agent

跨境电商商品 Listing 合规审核 Agent：LLM + RAG 判定，输出可回溯到条款原文与工具读数的结构化结论，并把每一步思考与工具调用落库留痕。

> 项目性质：独立练习项目。无真实业务数据与线上流量；条款库为公开平台条款摘录，案例标签由构造侧注入并自证来源，因此所有指标衡量的是"与自建标签的一致性"，不是业务准确率。

## 功能

- **四档出口**：一次提交得到 放行 / 退回补材料 / 转人工 / 驳回。
- **提交前置校验（Layer-0，零模型调用）**：必录字段、实体商品主图在场与可读、类目×站点的强制认证材料与强制标注清单。只拦不判，退回面板逐条说明缺什么、怎么补。
- **判定层**：四段式提示词（Policy / Guidance / Violation / Exception）+ 严格 JSON 契约，不合规由模型重试；引用条款逐条回原文核验。
- **取证工具**：多模态抄回画面文字与观感线索、Pillow 实测图片规格（尺寸/dpi/色彩模式/背景取样）、申报字段数字与主图读数的量化对照。
- **审计留痕**：一行一次审核、一行一个决策步（节点、事件类型、内容、耗时、token、模型）；人工复核可改判回写，模型原判保留。
- **零 API 的复算入口**：指标复算器与前置校验判据回归都不调用外部模型，改完判据可立刻自检。

## 环境要求

- Python 3.10+（开发环境为 3.11）
- 两个模型服务的 API Key：DeepSeek（文本推理）、阿里云百炼 DashScope（多模态与 embedding）
- 演示模式与两条复算入口不需要任何 Key

## 部署

```powershell
git clone https://github.com/MonroeChen7/GUARD-Agent.git
cd GUARD-Agent
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，至少填 `DEEPSEEK_API_KEY` 与 `DASHSCOPE_API_KEY`。macOS / Linux 下把 `venv\Scripts\` 换成 `venv/bin/`。

若多模态调用返回 `404 model_not_found`，说明该百炼业务空间未开通 `.env` 里默认的视觉模型名。探测可用名后改 `LLM_VISION_MODEL` 这一行即可，不需要改代码：

```powershell
venv\Scripts\python.exe -m agent.core --probe-vision
```

## 启动界面

```powershell
venv\Scripts\python.exe -m streamlit run app.py
```

浏览器打开 `http://localhost:8501`。三个页面：商品审核、知识库、审计查询与人工复核。

运行模式在「商品审核」页内切换，不在侧栏：

| 模式 | 行为 |
| --- | --- |
| 默认模式 | 不覆盖任何设置，行为由 `.env` 里的 `GUARD_DEMO_MODE` 决定（`true` 走演示、`false` 走真实） |
| 演示模式 | 不调用任何外部 API，链路结构与审计留痕照常，用于看界面与流程 |
| 真实模式 | DeepSeek + 多模态 + 语义检索全链路；单条约 13–20 秒、约 1 万 tokens |

侧栏只回显当前模式，不提供第二个选择器；「知识库」页给的是"切到真实模式"的跳转按钮。

首次真实运行会自动把 `data/policies.txt` 切块并向量化建库（ChromaDB，落 `data/chroma/`，需要 embedding 调用）。

## 命令行

```powershell
venv\Scripts\python.exe -m agent.core --list-cases          # 案例库一览（65 条可跑 + 2 条缺口）
venv\Scripts\python.exe -m agent.core --case IM6-V1 --demo  # 单条案例走演示模式，零 API
venv\Scripts\python.exe -m agent.core --case IM6-V1 --full  # 真实模式跑单条并打印完整审计步骤
venv\Scripts\python.exe -m agent.verify_metrics             # 指标独立复算，与内置基线常量逐项比对
venv\Scripts\python.exe -m agent.verify_metrics data/eval_results_scope6_relabel.jsonl --after-intake   # 前置校验后的审核层口径读数
venv\Scripts\python.exe -m agent.intake_gate                # 前置校验判据、回归集与清单用例（零 API）
venv\Scripts\python.exe -m db.database --selftest           # 三表断言（写临时库，不动主库）
```

## 数据与素材

| 路径 | 内容 |
| --- | --- |
| `data/policies.txt` | 9 条合规条款，按 `[R-XXX-NNN]` 分块，带平台依据字段；文件头写明格式约定 |
| `data/cases.jsonl` | 65 条可跑案例 + 2 条覆盖缺口，含期望结论、期望条款、证据档位标注 |
| `data/cases_intake.jsonl`、`data/cases_claims.jsonl` | 前置校验层的回归标签与清单用例 |
| `data/eval_results_scope5.jsonl`、`data/eval_results_scope6_relabel.jsonl` | 两条复算入口的输入样本 |
| `samples/` | 案例引用的商品图素材（成品图，不含派生底图） |
| `data/guard_agent.db` | 审计库（`audit_runs` / `audit_steps` / `intake_blocks`），运行时自动创建，不入库 |

## 换成自己的条款库

本仓库自带的 9 条条款只覆盖 Amazon 一个平台，把它换成你自己的规则集是三步：

1. 按 `data/policies.txt` 文件头注释的格式改写内容：每块以 `[R-XXX-NNN]` 独占一行开头，下面是 `字段名: 字段值`，把风险域关键词写进「违规类型」、把可判定的具体线索写进「判定要点」。格式不符的块会被解析器跳过。
2. 删掉 `data/chroma/` 目录，或在「知识库」页点强制重建。注意：索引就绪判定比较的是"向量条数是否等于条款条数"，如果你改完条款但条数没变，不会自动重建。
3. 同步检查 `agent/prompts.py` 里的严重度映射与豁免采信标准——它们是照着这 9 条条款的等级与豁免情形写的，换库不调整口径会出现"条款齐了但结论口径不对"。

改完用 `python -m agent.core --case IM6-V1 --demo` 或界面表单验证一次即可，不需要重跑评测。

## 已知限制

- 条款库只覆盖 Amazon 一个平台，地区维度做到美国／欧盟／英国，无跨平台对照样本。
- 前置校验层不读图：法定标注只印在包装实物上的商品会被保守退回。
- 结论复用（查键短路）默认关闭，缺真实流量的重提交率与结论新鲜度判据。
- 样本量下多数单格差异不可测（噪声底约 3 个百分点），只值 1–2 条的改动不宣称收益。

## 许可

代码按 MIT 授权，见 `LICENSE`（该文件只放标准正文，便于平台识别许可证）。`NOTICE` 另说明授权范围与免责：`data/policies.txt` 是公开平台条款的摘录改写、`samples/` 与案例标签是构造的演示素材，这部分不在 MIT 授权范围内，也不构成任何平台规则的有效副本；输出结论仅供演示，真实业务须人工复核。
