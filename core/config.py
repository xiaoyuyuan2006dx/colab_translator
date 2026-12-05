"""Core configuration, model registry, decoding baseline, and naming policy definitions."""

from __future__ import annotations

import dataclasses
import enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class NamingPolicy(str, enum.Enum):
    """Three-tier Japanese character naming and honorific preservation policy."""

    KEEP_JP_NAMES_AND_HONORIFICS = "keep_jp_names_and_honorifics"
    KEEP_JP_NAMES_ONLY = "keep_jp_names_only"
    ZH_LOCALIZED = "zh_localized"


DEFAULT_NAMING_POLICY: NamingPolicy = NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS

NAMING_POLICY_LABELS: Dict[NamingPolicy, str] = {
    NamingPolicy.KEEP_JP_NAMES_AND_HONORIFICS: "保留日文原名与称呼",
    NamingPolicy.KEEP_JP_NAMES_ONLY: "仅保留日文人名",
    NamingPolicy.ZH_LOCALIZED: "常规中文汉化",
}


def parse_naming_policy(
    raw_value: Optional[str | NamingPolicy],
    default: NamingPolicy = DEFAULT_NAMING_POLICY,
) -> NamingPolicy:
    """Normalize raw string or UI label into a valid NamingPolicy enum."""
    if isinstance(raw_value, NamingPolicy):
        return raw_value
    if not raw_value:
        return default
    cleaned = str(raw_value).strip()
    if not cleaned:
        return default

    # Match prefix before Chinese/ASCII parenthesis if UI choice string was passed
    head = cleaned.split("（", 1)[0].split("(", 1)[0].strip().lower()
    for policy in NamingPolicy:
        if head == policy.value:
            return policy
        if cleaned == NAMING_POLICY_LABELS[policy]:
            return policy
    return default


def format_naming_policy_choice(policy: NamingPolicy | str) -> str:
    """Format naming policy into UI display label."""
    norm = parse_naming_policy(policy)
    return f"{norm.value}（{NAMING_POLICY_LABELS[norm]}）"


NAMING_POLICY_UI_CHOICES: List[str] = [
    format_naming_policy_choice(p) for p in NamingPolicy
]


def resolve_runtime_dir(custom_dir: Optional[Path | str] = None) -> Path:
    """Resolve ephemeral runtime directory for binaries, GGUF cache, and server logs."""
    if custom_dir is not None:
        return Path(custom_dir)
    if Path("/content").exists():
        return Path("/content/acgn_runtime")
    return Path("./.acgn_runtime")


RUNTIME_DIR: Path = resolve_runtime_dir()
BIN_CACHE_DIR: Path = RUNTIME_DIR / "bin"
MODEL_CACHE_DIR: Path = RUNTIME_DIR / "models"
LLAMA_RAW_LOG_PATH: Path = RUNTIME_DIR / "llama_server.log"
APP_EVENT_LOG_PATH: Path = RUNTIME_DIR / "app_events.log"
LLAMA_PID_FILE: Path = RUNTIME_DIR / "llama_server.pid"


# Honorific suffixes & standalone Japanese titles (longest-first to avoid partial prefix match)
JP_HONORIFIC_SUFFIXES: Tuple[str, ...] = (
    "せんぱい",
    "せんせい",
    "ちゃん",
    "先輩",
    "先生",
    "さん",
    "くん",
    "さま",
    "様",
    "殿",
    "氏",
)

JP_STANDALONE_TITLES: Tuple[str, ...] = (
    "お姉さま",
    "お姉様",
    "お姉ちゃん",
    "お姉さん",
    "姉さま",
    "姉様",
    "姉さん",
    "お兄さま",
    "お兄様",
    "お兄ちゃん",
    "お兄さん",
    "兄さま",
    "兄様",
    "兄さん",
    "お嬢さま",
    "お嬢様",
    "せんぱい",
    "せんせい",
    "先輩",
    "先生",
)


@dataclasses.dataclass(frozen=True)
class ModelTierSpec:
    """Specification of a supported GGUF translation model tier."""

    tier_id: str
    family: str  # "murasaki" | "sakura" | "hymt"
    repo_id: str
    filename: str
    fallback_candidates: Tuple[Tuple[str, str], ...]
    parallel: int
    ctx_size: int
    description: str


MODEL_REGISTRY: Dict[str, ModelTierSpec] = {
    "murasaki-4b": ModelTierSpec(
        tier_id="murasaki-4b",
        family="murasaki",
        repo_id="mradermacher/Murasaki-4B-v0.3-GGUF",
        filename="Murasaki-4B-v0.3.IQ4_XS.gguf",
        fallback_candidates=(
            ("mradermacher/Murasaki-4B-v0.3-i1-GGUF", "Murasaki-4B-v0.3.i1-IQ4_XS.gguf"),
            ("mradermacher/Murasaki-4B-v0.3-GGUF", "Murasaki-4B-v0.3.Q4_K_M.gguf"),
            ("mradermacher/Murasaki-4B-v0.3-i1-GGUF", "Murasaki-4B-v0.3.i1-Q4_K_M.gguf"),
        ),
        parallel=10,
        ctx_size=15360,
        description="极速 5 秒档，ACGN 特化",
    ),
    "sakura-7b": ModelTierSpec(
        tier_id="sakura-7b",
        family="sakura",
        repo_id="SakuraLLM/Sakura-7B-Qwen2.5-v1.0-GGUF",
        filename="sakura-7b-qwen2.5-v1.0-iq4xs.gguf",
        fallback_candidates=(
            ("SakuraLLM/Sakura-7B-Qwen2.5-v1.0-GGUF", "sakura-7b-qwen2.5-v1.0-q4km.gguf"),
        ),
        parallel=8,
        ctx_size=12288,
        description="均衡主力档，原生支持 [Glossary]",
    ),
    "sakura-14b": ModelTierSpec(
        tier_id="sakura-14b",
        family="sakura",
        repo_id="SakuraLLM/Sakura-14B-Qwen2.5-v1.0-GGUF",
        filename="sakura-14b-qwen2.5-v1.0-iq4xs.gguf",
        fallback_candidates=(
            ("SakuraLLM/Sakura-14B-Qwen2.5-v1.0-GGUF", "sakura-14b-qwen2.5-v1.0-q4km.gguf"),
        ),
        parallel=6,
        ctx_size=9216,
        description="高文笔精翻档",
    ),
    "hymt-1.8b": ModelTierSpec(
        tier_id="hymt-1.8b",
        family="hymt",
        repo_id="mradermacher/HY-MT1.5-1.8B-GGUF",
        filename="HY-MT1.5-1.8B.Q4_K_M.gguf",
        fallback_candidates=(
            ("mradermacher/HY-MT1.5-1.8B-i1-GGUF", "HY-MT1.5-1.8B.i1-Q4_K_M.gguf"),
            ("tencent/HY-MT1.5-1.8B-GGUF", "HY-MT1.5-1.8B-Q4_K_M.gguf"),
        ),
        parallel=8,
        ctx_size=12288,
        description="通用翻译对照评测档",
    ),
}


@dataclasses.dataclass(frozen=True)
class DecodeConfig:
    """Baseline decoding and retry sampling parameters."""

    temperature: float = 0.12
    top_p: float = 0.60
    frequency_penalty: float = 0.0
    retry_temperature: float = 0.16
    retry_top_p: float = 0.65
    retry_frequency_penalty: float = 0.32
    stop_sequences: Tuple[str, ...] = (
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "</s>",
        "<end_of_turn>",
        "\n【待翻译日文】",
        "\n【前文语境",
        "\n【前文参考语境",
        "\n[Glossary]",
        "\n根据以下术语表",
    )


DECODE_BASELINE = DecodeConfig()
