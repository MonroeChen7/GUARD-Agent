"""GUARD-Agent RAG 层：policies.txt -> 切块 -> DashScope Embedding -> ChromaDB -> 检索。

设计要点
--------
1. 一条规则 = 一个向量块（不按字符数硬切）。这样命中后可以把整条条款原文完整交给
   四段式 Prompt 作为 cited_policy 引用，避免切块导致引用断句失真。
2. Embedding 使用 langchain_community 的 DashScopeEmbeddings（text-embedding-v3）。
   该封装依赖官方 `dashscope` SDK，因此 requirements.txt 需要 dashscope 包。
   注意：DashScope embedding 走的是原生 SDK 通道，读取 DASHSCOPE_API_KEY，
   与 qwen-vl 用的 OpenAI 兼容 base_url 是两条不同链路，不要混用。
3. 演示模式（GUARD_DEMO_MODE=true 或缺 Key）不触网，改用本地 bigram 关键词兜底检索，
   返回结果里显式标注 mode="keyword-fallback"，保证链路可跑通且结论可辨识来源。

对外接口（供 agent/ 与 app.py 调用）
-----------------------------------
- load_policy_documents()            -> list[PolicyDoc]   全量规则（rule_matcher 工具用）
- build_vectorstore(force_rebuild)   -> Chroma | None     建库/重建
- retrieve_rules(query, k)           -> list[RuleHit]     语义检索（自动降级）
- format_rules_for_prompt(hits)      -> str               拼成 Prompt 里的条款上下文

命令行自检（不装 LangChain 也能验证解析与兜底检索）：
    python -m rag.retriever                 # 解析统计 + 兜底检索样例
    python -m rag.retriever --rebuild       # 真实建库到 ChromaDB（需 Key 与依赖）
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from config import SETTINGS

# ==============================================================================
# 1. 解析 policies.txt
# ==============================================================================

_BLOCK_START = re.compile(r"^\[([A-Za-z0-9][A-Za-z0-9\-]*)\]\s*$")
_BLOCK_END = re.compile(r"^\[/([A-Za-z0-9][A-Za-z0-9\-]*)\]\s*$")
# 字段行：中文/英文字段名 + 中英文冒号
_FIELD = re.compile(r"^([^\s:：]{1,24})\s*[:：]\s*(.*)$")

# 参与检索文本渲染的字段顺序（也是 cited_policy 的可读顺序）
_DISPLAY_FIELDS = [
    "规则名称",
    "违规类型",
    "风险域",
    "适用平台与地区",
    "规则描述",
    "判定要点",
    "豁免情形",
    "平台依据",
    "处罚等级",
]


@dataclass
class PolicyDoc:
    """一条结构化合规规则。"""

    rule_id: str
    fields: dict[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.fields.get("规则名称", "")

    @property
    def violation_type(self) -> str:
        return self.fields.get("违规类型", "")

    @property
    def risk_domain(self) -> str:
        return self.fields.get("风险域", "")

    @property
    def severity(self) -> str:
        return self.fields.get("处罚等级", "medium").strip().lower() or "medium"

    @property
    def raw_text(self) -> str:
        """送 Embedding 与直接引用的完整条款文本。"""
        lines = [f"[{self.rule_id}] {self.name}"]
        for key in _DISPLAY_FIELDS:
            if key in ("规则名称",):
                continue
            value = self.fields.get(key, "").strip()
            if value:
                lines.append(f"{key}: {value}")
        return "\n".join(lines)

    def metadata(self) -> dict[str, Any]:
        """Chroma metadata 只能是标量，这里做一层收敛。"""
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "violation_type": self.violation_type,
            "risk_domain": self.risk_domain,
            "severity": self.severity,
            "platforms": self.fields.get("适用平台与地区", "")[:200],
            "source": SETTINGS.policies_path.name,
        }


def parse_policies(text: str) -> list[PolicyDoc]:
    """解析规则文本；无法识别的块直接跳过，保证脏数据不影响整体建库。"""
    docs: list[PolicyDoc] = []
    current_id: str | None = None
    fields: dict[str, str] = {}
    last_field: str | None = None

    def flush(rule_id: str | None) -> None:
        nonlocal fields, last_field
        if rule_id and fields:
            docs.append(
                PolicyDoc(
                    rule_id=rule_id,
                    fields={k: " ".join(v.split()) for k, v in fields.items() if v.strip()},
                )
            )
        fields = {}
        last_field = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            if current_id is not None:
                flush(current_id)
                current_id = None
            continue

        if stripped.startswith("#"):
            continue

        end = _BLOCK_END.match(stripped)
        if end:
            flush(end.group(1) or current_id)
            current_id = None
            continue

        start = _BLOCK_START.match(stripped)
        if start:
            if current_id is not None and fields:
                flush(current_id)
            current_id = start.group(1).upper()
            last_field = None
            continue

        if current_id is None:
            continue  # 块外的散行忽略

        m = _FIELD.match(stripped)
        if m and len(stripped) - len(stripped.lstrip()) <= 1:
            key, value = m.group(1).strip(), m.group(2).strip()
            fields[key] = value
            last_field = key
        elif last_field:
            # 续行：并入上一个字段
            fields[last_field] = f"{fields[last_field]} {stripped}"

    if current_id is not None:
        flush(current_id)
    return docs


@lru_cache(maxsize=1)
def load_policy_documents(force_reload: bool = False) -> list[PolicyDoc]:
    """读取并解析 policies.txt（进程内缓存，UI 可传 force_reload 重建）。"""
    if force_reload:
        load_policy_documents.cache_clear()
    path = SETTINGS.policies_path
    if not path.exists():
        raise FileNotFoundError(
            f"合规规则文件不存在：{path}\n"
            f"请确认 .env 里的 POLICIES_PATH，或先补齐 data/policies.txt"
        )
    docs = parse_policies(path.read_text(encoding="utf-8"))
    if not docs:
        raise ValueError(f"{path} 解析结果为空，请检查 [规则ID] / [/规则ID] 块格式")
    return docs


# ==============================================================================
# 2. Embedding：DashScopeEmbeddings（text-embedding-v3）
# ==============================================================================

# DashScope text-embedding-v3 单批条数上限较小，超限时 SDK 会直接报错，这里做分批。
_EMBED_BATCH = 10


class _BatchedEmbeddings:
    """把 DashScopeEmbeddings 的 embed_documents 包装成分批调用，其余接口透传。"""

    def __init__(self, inner: Any, batch: int = _EMBED_BATCH) -> None:
        self._inner = inner
        self._batch = max(1, batch)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            out.extend(self._inner.embed_documents(texts[i : i + self._batch]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)

    def __getattr__(self, name: str) -> Any:  # langchain 内部探测字段时用
        return getattr(self._inner, name)


def build_embeddings(text_type: str = "document") -> Any:
    """初始化 DashScopeEmbeddings。text_type: 'document'（建库）| 'query'（检索）。"""
    try:
        from langchain_community.embeddings import DashScopeEmbeddings
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "无法导入 langchain_community.embeddings.DashScopeEmbeddings。"
            "请先执行: pip install -r requirements.txt（含 dashscope、langchain-community）"
        ) from exc

    if not SETTINGS.has_dashscope:
        raise RuntimeError(
            "缺少可用的 DASHSCOPE_API_KEY。请在 .env 填入真实 Key，"
            "或将 GUARD_DEMO_MODE=true 走本地兜底检索。"
        )

    kwargs: dict[str, Any] = {
        "model": SETTINGS.embedding_model,
        "dashscope_api_key": SETTINGS.dashscope_api_key,
    }
    try:
        fields = set(getattr(DashScopeEmbeddings, "model_fields", None) or DashScopeEmbeddings.__fields__)
    except Exception:  # pragma: no cover
        fields = set()
    if not fields or "text_type" in fields:
        # 该封装支持 text_type 时，document/query 区分能提升召回质量
        kwargs["text_type"] = text_type

    return _BatchedEmbeddings(DashScopeEmbeddings(**kwargs))


# ==============================================================================
# 3. ChromaDB 向量库
# ==============================================================================

_vs_lock = threading.Lock()
_vectorstore_cache: dict[str, Any] = {}


def _chroma_class() -> Any:
    """取 Chroma 封装类。

    langchain_community.vectorstores.Chroma 自 LangChain 0.2.9 起废弃（1.0 移除），
    官方替代是独立的 langchain-chroma 包。优先用它，未安装时回落到旧实现并提示一次，
    保证老环境不改依赖也能跑。
    """
    global _chroma_fallback_warned
    try:
        from langchain_chroma import Chroma

        return Chroma
    except ImportError:
        if not _chroma_fallback_warned:
            print(
                "[rag] 提示：未安装 langchain-chroma，回落到已废弃的 "
                "langchain_community.vectorstores.Chroma。建议 pip install -U langchain-chroma"
            )
            _chroma_fallback_warned = True
        from langchain_community.vectorstores import Chroma

        return Chroma


_chroma_fallback_warned = False


def _chroma_kwargs(embedding: Any) -> dict[str, Any]:
    return {
        "collection_name": SETTINGS.chroma_collection,
        "persist_directory": str(SETTINGS.chroma_dir),
        "embedding_function": embedding,
        # 显式声明 cosine 空间：Chroma 默认 L2，会把语义相关度整体压低、
        # 名次间距变小（实测 Top-1 仅 0.51）；text-embedding-v3 用 cosine 排序更稳，
        # 也让 similarity_search_with_relevance_scores 返回真正可比的分值。
        "collection_metadata": {"hnsw:space": "cosine"},
    }


def _reset_collection() -> None:
    """重建前删掉同名 collection，避免旧规则残留导致检索到已删除条款。"""
    try:
        import chromadb
    except ImportError as exc:  # pragma: no cover
        raise ImportError("未安装 chromadb，请先 pip install -r requirements.txt") from exc

    client = chromadb.PersistentClient(path=str(SETTINGS.chroma_dir))
    try:
        client.delete_collection(SETTINGS.chroma_collection)
    except Exception:
        pass  # collection 尚不存在


def build_vectorstore(force_rebuild: bool = True) -> Any:
    """构建 / 加载 ChromaDB 向量库，返回 langchain Chroma 实例。

    force_rebuild=True：清空 collection 后按当前 policies.txt 重新写入（幂等，用 rule_id 作向量 id）。
    force_rebuild=False：库已存在且条数一致时直接复用，跳过 Embedding 调用（省 token）。
    """
    Chroma = _chroma_class()  # 延迟解析，演示模式完全不触达向量库
    SETTINGS.ensure_dirs()
    docs = load_policy_documents()
    texts = [d.raw_text for d in docs]
    metadatas = [d.metadata() for d in docs]
    ids = [d.rule_id for d in docs]

    with _vs_lock:
        embed_store = build_embeddings("document")
        vs = Chroma(**_chroma_kwargs(embed_store))

        existing = 0
        try:
            existing = vs._collection.count()
        except Exception:  # pragma: no cover
            existing = 0

        if force_rebuild or existing == 0 or existing != len(texts):
            if force_rebuild and existing:
                del vs
                _reset_collection()
                vs = Chroma(**_chroma_kwargs(embed_store))
            vs.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        # 否则复用已持久化的 collection

        _vectorstore_cache["vs"] = vs
        _vectorstore_cache["count"] = len(texts)
        return vs


def vectorstore_ready() -> bool:
    """ChromaDB 里是否已有与规则数一致的向量。"""
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(SETTINGS.chroma_dir))
        col = client.get_collection(SETTINGS.chroma_collection)
        return col.count() == len(load_policy_documents())
    except Exception:
        return False


# ==============================================================================
# 4. 检索（语义 + 本地兜底）
# ==============================================================================


@dataclass
class RuleHit:
    rule_id: str
    name: str
    violation_type: str
    severity: str
    text: str
    score: float
    mode: str  # "semantic" | "keyword-fallback"

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "violation_type": self.violation_type,
            "severity": self.severity,
            "text": self.text,
            "score": round(self.score, 4),
            "mode": self.mode,
        }


def _use_api() -> bool:
    return (not SETTINGS.demo_mode) and SETTINGS.full_api_mode


_ASCII_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]{2,}")


def _tokens(text: str) -> list[str]:
    """ASCII 词 + 中文 bigram，够关键词兜底打分用，不引入额外分词依赖。"""
    lowered = text.lower()
    ascii_tokens = _ASCII_TOKEN.findall(lowered)
    cjk = re.findall(r"[\u4e00-\u9fff]", lowered)
    bigrams = ["".join(pair) for pair in zip(cjk, cjk[1:])]
    return ascii_tokens + bigrams


def keyword_fallback_retrieve(query: str, k: int = 3) -> list[RuleHit]:
    """无网络时的兜底：按字段加权词频重叠打分。"""
    q_tokens = set(_tokens(query))
    if not q_tokens:
        return []
    scored: list[tuple[float, PolicyDoc]] = []
    for doc in load_policy_documents():
        weight = 0.0
        for boost, content in (
            (3.0, f"{doc.name} {doc.violation_type} {doc.risk_domain}"),
            (2.0, doc.fields.get("判定要点", "")),
            (1.0, doc.raw_text),
        ):
            d_tokens = set(_tokens(content))
            if d_tokens:
                weight += boost * (len(q_tokens & d_tokens) / (len(q_tokens) ** 0.5))
        scored.append((weight, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = []
    top = max(scored[0][0], 1e-6)
    for weight, doc in scored[:k]:
        if weight <= 0:
            continue
        hits.append(
            RuleHit(
                rule_id=doc.rule_id,
                name=doc.name,
                violation_type=doc.violation_type,
                severity=doc.severity,
                text=doc.raw_text,
                score=weight / top,
                mode="keyword-fallback",
            )
        )
    return hits


def semantic_retrieve(query: str, k: int = 3) -> list[RuleHit]:
    """走 ChromaDB + DashScope embedding 的语义检索。"""
    vs = _vectorstore_cache.get("vs")
    if vs is None:
        vs = build_vectorstore(force_rebuild=not vectorstore_ready())

    results: list[RuleHit] = []
    try:
        pairs = vs.similarity_search_with_relevance_scores(query, k=k)
    except Exception:
        pairs = [(doc, 1.0 - float(score)) for doc, score in vs.similarity_search_with_score(query, k=k)]

    for doc, score in pairs:
        meta = doc.metadata or {}
        results.append(
            RuleHit(
                rule_id=str(meta.get("rule_id", "")),
                name=str(meta.get("name", "")),
                violation_type=str(meta.get("violation_type", "")),
                severity=str(meta.get("severity", "medium")),
                text=doc.page_content,
                score=float(score),
                mode="semantic",
            )
        )
    return results


def retrieve_rules(query: str, k: int = 3) -> list[RuleHit]:
    """统一入口：真实模式语义检索，失败或演示模式自动降级为关键词兜底。

    降级不静默——命中结果里的 mode 字段会告诉上层这条依据从哪来，
    审计日志与 UI 都能据此标注"非语义检索"。
    """
    query = (query or "").strip()
    if not query:
        return []
    if _use_api():
        try:
            hits = semantic_retrieve(query, k=k)
            if hits:
                return hits
        except Exception as exc:  # 网络/额度/依赖问题都不能让审核流程中断
            print(f"[rag] 语义检索失败，降级为关键词兜底：{exc}")
    return keyword_fallback_retrieve(query, k=k)


def format_rules_for_prompt(hits: list[RuleHit]) -> str:
    """把检索到的条款拼成 Prompt 里的知识库上下文。"""
    if not hits:
        return "（未检索到相关条款。请仅依据商品事实谨慎判定，并在 Exception 段说明知识库缺口。）"
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(
            f"依据 {i}（相关度 {hit.score:.2f} / 检索方式 {hit.mode}）\n"
            f"<rule id=\"{hit.rule_id}\" severity=\"{hit.severity}\">\n{hit.text}\n</rule>"
        )
    return "\n\n".join(blocks)


def find_rule(rule_id: str) -> PolicyDoc | None:
    """按规则 ID 精确取条款（rule_matcher 工具回填原文用）。"""
    wanted = (rule_id or "").strip().upper()
    for doc in load_policy_documents():
        if doc.rule_id == wanted:
            return doc
    return None


# ==============================================================================
# 5. 命令行自检
# ==============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GUARD-Agent RAG 自检")
    parser.add_argument("--rebuild", action="store_true", help="真实构建 ChromaDB 向量库")
    parser.add_argument("--query", default="主图用了别人拍的图和商用字体，还写了100%有效", help="检索测试串")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    documents = load_policy_documents()
    print(f"配置：{SETTINGS.masked_summary()}")
    print(f"解析到规则 {len(documents)} 条：")
    for d in documents:
        print(f"  - {d.rule_id:<12} [{d.severity:<6}] {d.name}（字段 {len(d.fields)} 个，文本 {len(d.raw_text)} 字）")

    print(f"\n检索测试（query={args.query!r}）")
    if args.rebuild:
        vs = build_vectorstore(force_rebuild=True)
        print(f"ChromaDB 建库完成：collection={SETTINGS.chroma_collection}, 条数={vs._collection.count()}")
    for hit in retrieve_rules(args.query, k=args.k):
        print(f"  {hit.rule_id} score={hit.score:.4f} mode={hit.mode} :: {hit.name}")
    if not SETTINGS.demo_mode and not SETTINGS.full_api_mode:
        print(f"\n注意：缺少 {SETTINGS.missing_credentials()}，本次走的是关键词兜底而非语义检索。")
