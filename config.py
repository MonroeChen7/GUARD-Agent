"""GUARD-Agent 全局配置。

职责：读取 .env，集中暴露模型参数与本地路径。本模块不包含任何 Agent / RAG 业务逻辑。

约定：
- 环境变量优先级高于 .env 文件（python-dotenv 默认不覆盖已存在的进程环境变量）。
- 所有相对路径都相对本文件所在目录（项目根）解析，因此在任意 CWD 下启动 Streamlit 都能工作。
- 演示模式（GUARD_DEMO_MODE=true）下不应当出现任何真实 Key，代码路径也不应触达网络。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

# Windows 控制台在非交互场景（管道、重定向到文件、部分 IDE 面板）会退回 cp1252，
# 一打中文就抛 UnicodeEncodeError。config 是全项目公共依赖，在这里统一把输出流切到 UTF-8。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 显式指向项目根的 .env，避免依赖启动目录
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _str(name: str, default: str = "") -> str:
    raw = os.getenv(name, default)
    return (raw or default).strip()


def _bool(name: str, default: bool = False) -> bool:
    raw = _str(name, "true" if default else "false").lower()
    return raw in {"1", "true", "yes", "y", "on"}


def _int(name: str, default: int) -> int:
    raw = _str(name, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _path(name: str, default: str) -> Path:
    raw = _str(name, default)
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


# 运行时演示模式开关（None = 跟随环境变量）。
# 各模块都通过 SETTINGS.demo_mode 属性读取，因此 CLI 的 --demo 与 UI 上的演示模式复选框
# 能在导入之后实时切换全局行为；若改成普通字段，from config import SETTINGS 会在导入期
# 绑定旧值，开关就失效了。
_RUNTIME: dict[str, bool | None] = {"demo_override": None}


def set_demo_mode(value: bool | None) -> None:
    """程序内切换演示模式：True 强制离线，False 强制真实链路，None 恢复跟随 .env。"""
    _RUNTIME["demo_override"] = value


def get_demo_override() -> bool | None:
    return _RUNTIME["demo_override"]


@dataclass(frozen=True)
class Settings:
    """运行期配置快照（不可变，便于在各模块间安全传递）。"""

    # --- 纯文本推理链路：DeepSeek ---
    deepseek_api_key: str
    deepseek_base_url: str
    reasoning_model: str

    # --- 多模态图文 + Embedding 链路：阿里云通义 DashScope ---
    dashscope_api_key: str
    dashscope_base_url: str
    vision_model: str
    embedding_model: str
    embedding_dimensions: int

    # --- 运行模式（.env 里的初始值；运行时可被 set_demo_mode 覆盖）---
    demo_mode_from_env: bool

    # --- 本地路径 ---
    policies_path: Path
    cases_path: Path
    sqlite_path: Path
    chroma_dir: Path
    chroma_collection: str

    # ------------------------------------------------------------------ #
    # 可用性判断
    # ------------------------------------------------------------------ #
    @property
    def demo_mode(self) -> bool:
        override = get_demo_override()
        return self.demo_mode_from_env if override is None else override
    @staticmethod
    def _looks_like_key(value: str) -> bool:
        """过滤 .env.example 里的占位 Key，防止误把模板值当真 Key 用。"""
        if not value or len(value) < 12:
            return False
        lowered = value.lower()
        if lowered.startswith("sk-xxx") or "xxxx" in lowered or "your-" in lowered:
            return False
        return True

    @property
    def has_deepseek(self) -> bool:
        return self._looks_like_key(self.deepseek_api_key)

    @property
    def has_dashscope(self) -> bool:
        return self._looks_like_key(self.dashscope_api_key)

    @property
    def full_api_mode(self) -> bool:
        """真实链路要求两条 API 都可用。"""
        return self.has_deepseek and self.has_dashscope

    def missing_credentials(self) -> list[str]:
        missing = []
        if not self.has_deepseek:
            missing.append("DEEPSEEK_API_KEY")
        if not self.has_dashscope:
            missing.append("DASHSCOPE_API_KEY")
        return missing

    # ------------------------------------------------------------------ #
    # 辅助
    # ------------------------------------------------------------------ #
    def ensure_dirs(self) -> None:
        """确保本地存储位置存在（SQLite 父目录、Chroma 持久化目录）。"""
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

    def masked_summary(self) -> str:
        """给日志/UI 展示用的单行摘要，绝不回显完整 Key。"""
        def mask(key: str) -> str:
            if not self._looks_like_key(key):
                return "<未配置>"
            return f"{key[:6]}...{key[-4:]}"

        return (
            f"mode={'demo' if self.demo_mode else 'live'} | "
            f"reasoning={self.reasoning_model}({mask(self.deepseek_api_key)}) | "
            f"vision={self.vision_model} embedding={self.embedding_model}({mask(self.dashscope_api_key)}) | "
            f"chroma={self.chroma_dir} | sqlite={self.sqlite_path}"
        )


def load_settings() -> Settings:
    """从当前进程环境构建配置快照。"""
    return Settings(
        deepseek_api_key=_str("DEEPSEEK_API_KEY"),
        deepseek_base_url=_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        reasoning_model=_str("LLM_REASONING_MODEL", "deepseek-chat"),
        dashscope_api_key=_str("DASHSCOPE_API_KEY"),
        dashscope_base_url=_str(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        # 实测：部分百炼业务空间 Key 未开通旧 qwen-vl-plus/-max（404 model_not_found），
        # 但已开通新代际 qwen3-vl-plus，故默认用后者；仍不可用时用 --probe-vision 换名。
        vision_model=_str("LLM_VISION_MODEL", "qwen3-vl-plus"),
        embedding_model=_str("EMBEDDING_MODEL", "text-embedding-v3"),
        embedding_dimensions=_int("EMBEDDING_DIMENSIONS", 1024),
        demo_mode_from_env=_bool("GUARD_DEMO_MODE", False),
        policies_path=_path("POLICIES_PATH", "data/policies.txt"),
        cases_path=_path("CASES_PATH", "data/cases.jsonl"),
        sqlite_path=_path("SQLITE_PATH", "data/guard_agent.db"),
        chroma_dir=_path("CHROMA_DIR", "data/chroma"),
        chroma_collection=_str("CHROMA_COLLECTION", "guard_compliance_policies")
        or "guard_compliance_policies",
    )


# 模块级单例：其他模块 `from config import SETTINGS` 即可
SETTINGS = load_settings()


if __name__ == "__main__":
    # 自检：python config.py —— 只读本地配置，不发网络请求
    print("PROJECT_ROOT :", PROJECT_ROOT)
    print("配置摘要     :", SETTINGS.masked_summary())
    print("policies.txt :", SETTINGS.policies_path, "存在" if SETTINGS.policies_path.exists() else "缺失")
    missing = SETTINGS.missing_credentials()
    if missing and not SETTINGS.demo_mode:
        print(f"提示：真实模式缺少 {missing}，请填入 .env 或将 GUARD_DEMO_MODE 设为 true")
    elif missing and SETTINGS.demo_mode:
        print(f"演示模式运行中，忽略缺失凭证：{missing}")
    else:
        print("凭证齐全，可走真实 API 链路")
