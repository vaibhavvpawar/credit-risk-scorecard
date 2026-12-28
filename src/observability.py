from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol, Sequence, TextIO

import tiktoken
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.explain_shap import BorrowerExplanation
from src.memo_guard import (
    GuardedMemoResult,
    LLMClient,
    MemoGuardConfig,
    generate_guarded_memo,
    scrub_pii,
)

RunStatus = Literal["ok", "abstained", "error"]

_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{16,64}$")
_SAFE_METADATA_FIELDS = (
    "tenant_id",
    "model",
    "prompt_version",
    "abstention_reason",
)


class TokenCounter(Protocol):
    """Provider-agnostic interface for exact token counting."""

    def count_tokens(self, text: str) -> int: ...


class TiktokenCounter:
    """Lazy-cached tiktoken counter with safe handling for special-token literals."""

    def __init__(
        self,
        model: str,
        *,
        fallback_encoding: str = "o200k_base",
    ) -> None:
        self.model = model
        self.fallback_encoding = fallback_encoding
        self._encoding: tiktoken.Encoding | None = None
        self._lock = threading.Lock()

    def _get_encoding(self) -> tiktoken.Encoding:
        if self._encoding is None:
            with self._lock:
                if self._encoding is None:
                    try:
                        self._encoding = tiktoken.encoding_for_model(self.model)
                    except KeyError:
                        self._encoding = tiktoken.get_encoding(self.fallback_encoding)
        return self._encoding

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        # disallowed_special=() prevents ValueError if untrusted text holds literal control tokens.
        return len(self._get_encoding().encode(text, disallowed_special=()))


class ModelPricing(BaseModel):
    """Per-1M-token USD pricing configuration (populate from active provider billing rates)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_usd_per_1m_tokens: float = Field(ge=0.0)
    output_usd_per_1m_tokens: float = Field(ge=0.0)

    @field_validator("input_usd_per_1m_tokens", "output_usd_per_1m_tokens")
    @classmethod
    def _validate_finite_rate(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Pricing rate must be finite.")
        return v


class TelemetryConfig(BaseModel):
    """Pinned telemetry metadata for drift correlation and unit-economics tracking."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    model: str = Field(min_length=1, max_length=128)
    prompt_version: str = Field(min_length=1, max_length=64)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    message_overhead_tokens: int = Field(default=8, ge=0, le=200)
    pricing: ModelPricing
    hash_salt: str = Field(default="credit-risk-observability", min_length=1, max_length=128)

    @field_validator("temperature")
    @classmethod
    def _validate_finite_temp(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("temperature must be finite.")
        return v


class TelemetryRecord(BaseModel):
    """Strict, PII-free single-line JSON telemetry event emitted per memo request."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    trace_id: str = Field(min_length=8, max_length=64)
    timestamp_utc: str = Field(min_length=10, max_length=64)
    tenant_id: str = Field(min_length=1, max_length=64)
    applicant_id_hash: str | None = None
    model: str = Field(min_length=1, max_length=128)
    prompt_version: str = Field(min_length=1, max_length=64)
    temperature: float = Field(ge=0.0, le=2.0)
    latency_ms: float = Field(ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    llm_call_count: int = Field(ge=0)
    retry_count: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    est_cost_usd: float = Field(ge=0.0)
    cache_hit: bool = False
    abstained: bool
    abstention_reason: str = Field(min_length=1, max_length=64)
    guardrail_triggered: bool
    grounding_verified: bool
    pii_redacted_count: int = Field(ge=0)
    redacted_categories: list[str]
    status: RunStatus

    @field_validator("temperature", "latency_ms", "est_cost_usd")
    @classmethod
    def _validate_finite_float(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Numeric telemetry fields must be finite.")
        return v

    @field_validator("ttft_ms")
    @classmethod
    def _validate_optional_finite_ttft(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("ttft_ms must be finite or null.")
        return v

    @field_validator("applicant_id_hash")
    @classmethod
    def _validate_hash_format(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_DIGEST_RE.match(v):
            raise ValueError("applicant_id_hash must be a lowercase hex digest (16-64 chars).")
        return v

    @model_validator(mode="after")
    def _validate_consistency_and_no_pii(self) -> "TelemetryRecord":
        if self.total_tokens != self.prompt_tokens + self.completion_tokens:
            raise ValueError("total_tokens must equal prompt_tokens + completion_tokens.")

        for field_name in _SAFE_METADATA_FIELDS:
            value = getattr(self, field_name)
            if scrub_pii(value).redaction_count > 0:
                raise ValueError(f"Potential PII detected in telemetry field '{field_name}'.")

        for category in self.redacted_categories:
            if scrub_pii(category).redaction_count > 0:
                raise ValueError("Potential PII detected in redacted_categories.")

        return self


class BatchTelemetrySummary(BaseModel):
    """Portfolio-level cost, latency, and safety summary projected per 1,000 applications."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_applications: int = Field(ge=1)
    llm_invoked_apps: int = Field(ge=0)
    total_llm_calls: int = Field(ge=0)
    total_retries: int = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    avg_prompt_tokens: float = Field(ge=0.0)
    avg_completion_tokens: float = Field(ge=0.0)
    avg_total_tokens: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    avg_cost_per_app_usd: float = Field(ge=0.0)
    cost_per_1000_apps_usd: float = Field(ge=0.0)
    cost_per_1000_llm_calls_usd: float = Field(ge=0.0)
    latency_mean_ms: float = Field(ge=0.0)
    latency_p50_ms: float = Field(ge=0.0)
    latency_p95_ms: float = Field(ge=0.0)
    latency_p99_ms: float = Field(ge=0.0)
    abstention_rate: float = Field(ge=0.0, le=1.0)
    guardrail_trigger_rate: float = Field(ge=0.0, le=1.0)
    grounding_verified_rate: float = Field(ge=0.0, le=1.0)
    cache_hit_rate: float = Field(ge=0.0, le=1.0)
    abstention_breakdown: dict[str, int]


def hash_identifier(raw_id: str | int, *, salt: str, digest_length: int = 16) -> str:
    """Create a deterministic HMAC-SHA256 hex digest so raw IDs are never written to logs."""
    if not (16 <= digest_length <= 64):
        raise ValueError("digest_length must be between 16 and 64.")
    digest = hmac.new(
        salt.encode("utf-8"),
        str(raw_id).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:digest_length]


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    pricing: ModelPricing,
) -> float:
    """Compute estimated USD cost from token counts and per-1M-token rates."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    prompt_cost = (prompt_tokens * pricing.input_usd_per_1m_tokens) / 1_000_000.0
    completion_cost = (completion_tokens * pricing.output_usd_per_1m_tokens) / 1_000_000.0
    return float(round(prompt_cost + completion_cost, 10))


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile without external numeric dependencies."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    low_idx = math.floor(pos)
    high_idx = math.ceil(pos)
    if low_idx == high_idx:
        return float(sorted_vals[low_idx])
    weight = pos - low_idx
    return float(sorted_vals[low_idx] * (1.0 - weight) + sorted_vals[high_idx] * weight)


class StructuredJsonLogger:
    """Thread-safe JSON Lines (JSONL) emitter writing strictly validated TelemetryRecord lines."""

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        stream: TextIO | None = None,
    ) -> None:
        if log_path is None and stream is None:
            raise ValueError("Provide at least one of log_path or stream.")
        self.log_path = log_path
        self.stream = stream
        self._lock = threading.Lock()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, record: TelemetryRecord) -> str:
        """Serialize and write one strict JSONL line (no NaN literals, zero raw payloads)."""
        line = json.dumps(
            record.model_dump(mode="json"),
            separators=(",", ":"),
            allow_nan=False,
        )
        with self._lock:
            if self.log_path is not None:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            if self.stream is not None:
                self.stream.write(line + "\n")
                self.stream.flush()
        return line


@dataclass
class _CallAccumulator:
    llm_call_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _wrap_metered_client(
    llm_client: LLMClient,
    token_counter: TokenCounter,
    message_overhead_tokens: int,
    acc: _CallAccumulator,
) -> LLMClient:
    """Wrap an LLMClient to count tokens across retries and failed provider calls."""

    def _metered_call(system_prompt: str, user_prompt: str) -> str:
        acc.llm_call_count += 1
        acc.prompt_tokens += (
            token_counter.count_tokens(system_prompt)
            + token_counter.count_tokens(user_prompt)
            + message_overhead_tokens
        )
        raw_output = llm_client(system_prompt, user_prompt)
        acc.completion_tokens += token_counter.count_tokens(raw_output)
        return raw_output

    return _metered_call


def run_observed_guarded_memo(
    explanation: BorrowerExplanation,
    llm_client: LLMClient,
    *,
    telemetry_config: TelemetryConfig,
    logger: StructuredJsonLogger | None = None,
    token_counter: TokenCounter | None = None,
    applicant_notes: str | None = None,
    applicant_id: str | int | None = None,
    guard_config: MemoGuardConfig | None = None,
    trace_id: str | None = None,
    cache_hit: bool = False,
    ttft_ms: float | None = None,
) -> tuple[GuardedMemoResult, TelemetryRecord]:
    """Execute generate_guarded_memo with monotonic timing, retry-aware token tracking, and logging."""
    counter = token_counter or TiktokenCounter(telemetry_config.model)
    acc = _CallAccumulator()
    metered_client = _wrap_metered_client(
        llm_client,
        counter,
        telemetry_config.message_overhead_tokens,
        acc,
    )

    resolved_trace_id = trace_id or str(uuid.uuid4())
    timestamp_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    applicant_id_hash = (
        hash_identifier(applicant_id, salt=telemetry_config.hash_salt)
        if applicant_id is not None
        else None
    )

    start_ns = time.perf_counter_ns()
    result = generate_guarded_memo(
        explanation,
        metered_client,
        applicant_notes=applicant_notes,
        config=guard_config,
    )
    latency_ms = float(round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4))

    est_cost = estimate_cost_usd(
        acc.prompt_tokens,
        acc.completion_tokens,
        telemetry_config.pricing,
    )
    status: RunStatus = "abstained" if result.abstained else "ok"

    record = TelemetryRecord(
        trace_id=resolved_trace_id,
        timestamp_utc=timestamp_utc,
        tenant_id=telemetry_config.tenant_id,
        applicant_id_hash=applicant_id_hash,
        model=telemetry_config.model,
        prompt_version=telemetry_config.prompt_version,
        temperature=telemetry_config.temperature,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        llm_call_count=acc.llm_call_count,
        retry_count=result.retry_count,
        prompt_tokens=acc.prompt_tokens,
        completion_tokens=acc.completion_tokens,
        total_tokens=acc.prompt_tokens + acc.completion_tokens,
        est_cost_usd=est_cost,
        cache_hit=cache_hit,
        abstained=result.abstained,
        abstention_reason=result.abstention_reason,
        guardrail_triggered=result.guardrail_triggered,
        grounding_verified=result.grounding_verified,
        pii_redacted_count=result.pii_redacted_count,
        redacted_categories=list(result.redacted_categories),
        status=status,
    )

    if logger is not None:
        logger.emit(record)

    return result, record


def load_telemetry_jsonl(log_path: Path) -> list[TelemetryRecord]:
    """Load and validate structured telemetry records from a JSONL file."""
    if not log_path.exists():
        raise FileNotFoundError(f"Telemetry log not found: {log_path}")

    records: list[TelemetryRecord] = []
    for line_no, raw_line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            records.append(TelemetryRecord.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"Invalid telemetry record on line {line_no}: {type(exc).__name__}") from exc
    return records


def summarize_telemetry(records: Sequence[TelemetryRecord]) -> BatchTelemetrySummary:
    """Aggregate cost, latency percentiles, and safety rates projected per 1,000 applications."""
    if not records:
        raise ValueError("Cannot summarize an empty sequence of telemetry records.")

    n_apps = len(records)
    llm_invoked_apps = sum(1 for r in records if r.llm_call_count > 0)
    total_llm_calls = sum(r.llm_call_count for r in records)
    total_retries = sum(r.retry_count for r in records)
    total_prompt = sum(r.prompt_tokens for r in records)
    total_completion = sum(r.completion_tokens for r in records)
    total_cost = sum(r.est_cost_usd for r in records)

    latencies_sorted = sorted(r.latency_ms for r in records)
    breakdown = dict(sorted(Counter(r.abstention_reason for r in records).items()))

    avg_cost_per_app = total_cost / n_apps
    cost_per_1000_apps = avg_cost_per_app * 1000.0
    cost_per_1000_llm_calls = (
        (total_cost / total_llm_calls) * 1000.0 if total_llm_calls > 0 else 0.0
    )

    return BatchTelemetrySummary(
        total_applications=n_apps,
        llm_invoked_apps=llm_invoked_apps,
        total_llm_calls=total_llm_calls,
        total_retries=total_retries,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        avg_prompt_tokens=float(total_prompt / n_apps),
        avg_completion_tokens=float(total_completion / n_apps),
        avg_total_tokens=float((total_prompt + total_completion) / n_apps),
        total_cost_usd=float(round(total_cost, 8)),
        avg_cost_per_app_usd=float(round(avg_cost_per_app, 8)),
        cost_per_1000_apps_usd=float(round(cost_per_1000_apps, 6)),
        cost_per_1000_llm_calls_usd=float(round(cost_per_1000_llm_calls, 6)),
        latency_mean_ms=float(sum(latencies_sorted) / n_apps),
        latency_p50_ms=_percentile(latencies_sorted, 50.0),
        latency_p95_ms=_percentile(latencies_sorted, 95.0),
        latency_p99_ms=_percentile(latencies_sorted, 99.0),
        abstention_rate=float(sum(1 for r in records if r.abstained) / n_apps),
        guardrail_trigger_rate=float(sum(1 for r in records if r.guardrail_triggered) / n_apps),
        grounding_verified_rate=float(sum(1 for r in records if r.grounding_verified) / n_apps),
        cache_hit_rate=float(sum(1 for r in records if r.cache_hit) / n_apps),
        abstention_breakdown=breakdown,
    )


def format_batch_summary_markdown(summary: BatchTelemetrySummary) -> str:
    """Format a BatchTelemetrySummary into a concise Markdown table."""
    lines = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Applications observed | {summary.total_applications} |",
        f"| LLM-invoked applications | {summary.llm_invoked_apps} ({summary.total_llm_calls} total calls, {summary.total_retries} retries) |",
        f"| Avg tokens / app (prompt / completion / total) | {summary.avg_prompt_tokens:.1f} / {summary.avg_completion_tokens:.1f} / {summary.avg_total_tokens:.1f} |",
        f"| Est. cost per 1,000 applications (USD) | ${summary.cost_per_1000_apps_usd:.4f} |",
        f"| Est. cost per 1,000 LLM calls (USD) | ${summary.cost_per_1000_llm_calls_usd:.4f} |",
        f"| Latency mean / p50 / p95 / p99 (ms) | {summary.latency_mean_ms:.2f} / {summary.latency_p50_ms:.2f} / {summary.latency_p95_ms:.2f} / {summary.latency_p99_ms:.2f} |",
        f"| Abstention rate | {summary.abstention_rate * 100:.1f}% |",
        f"| Guardrail trigger rate | {summary.guardrail_trigger_rate * 100:.1f}% |",
        f"| Grounding verified rate | {summary.grounding_verified_rate * 100:.1f}% |",
        f"| Cache hit rate | {summary.cache_hit_rate * 100:.1f}% |",
    ]
    return "\n".join(lines)
