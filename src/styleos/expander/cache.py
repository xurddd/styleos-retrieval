"""Namespaced SQLite grounding cache and bounded two-pass expander orchestration."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from styleos.expander.contract import (
    ExpanderDecision,
    GroundingState,
    LookupRequest,
    ValidationReport,
    validate_decision_against_query,
)
from styleos.expander.cultural_glossary import (
    CulturalStyleCard,
    format_runtime_glossary_context,
    match_cultural_glossary_cards,
)
from styleos.expander.guardrails import GuardrailReport, apply_serving_guardrails
from styleos.expander.prompts import format_v2_user_message


@dataclass(frozen=True, slots=True)
class CacheEntry:
    namespace: str
    cache_key: str
    lookup_query: str
    entity_type: str
    retrieved_context: str
    source: str
    created_at: str
    hits: int


class StyleCache:
    """Persistent entity evidence isolated by namespace; reads increment hit counts."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        negative_ttl_seconds: float | None = 3600.0,
    ) -> None:
        if negative_ttl_seconds is not None and negative_ttl_seconds < 0:
            raise ValueError("negative_ttl_seconds must be non-negative or None")
        self.negative_ttl_seconds = negative_ttl_seconds
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(db_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._connection:
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS style_cache (
                    namespace TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    lookup_query TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    retrieved_context TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0 CHECK (hits >= 0),
                    PRIMARY KEY (namespace, cache_key)
                )"""
            )

    @staticmethod
    def normalize_key(key: str) -> str:
        """Normalize human labels to bounded ASCII snake_case entity keys."""

        decomposed = unicodedata.normalize("NFKD", key.casefold())
        ascii_key = decomposed.encode("ascii", "ignore").decode("ascii")
        normalized = re.sub(r"[^a-z0-9]+", "_", ascii_key).strip("_")
        if not 2 <= len(normalized) <= 80 or not re.fullmatch(
            r"[a-z0-9]+(?:_[a-z0-9]+)*", normalized
        ):
            raise ValueError("cache key must normalize to a 2-80 character ASCII slug")
        return normalized

    @staticmethod
    def _namespace(namespace: str) -> str:
        if not namespace.strip():
            raise ValueError("namespace must be non-empty")
        return namespace

    @staticmethod
    def _entry(row: sqlite3.Row) -> CacheEntry:
        return CacheEntry(
            namespace=row["namespace"],
            cache_key=row["cache_key"],
            lookup_query=row["lookup_query"],
            entity_type=row["entity_type"],
            retrieved_context=row["retrieved_context"],
            source=row["source"],
            created_at=row["created_at"],
            hits=row["hits"],
        )

    def get(
        self, cache_key: str, *, namespace: str = "default", now: float | None = None
    ) -> CacheEntry | None:
        key = self.normalize_key(cache_key)
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT * FROM style_cache WHERE namespace = ? AND cache_key = ?",
                (self._namespace(namespace), key),
            ).fetchone()
            if (
                row is not None
                and row["retrieved_context"].strip().upper() == "NO_RESULTS"
                and self.negative_ttl_seconds is not None
            ):
                created_epoch = datetime.fromisoformat(row["created_at"]).timestamp()
                if (
                    time.time() if now is None else now
                ) - created_epoch > self.negative_ttl_seconds:
                    self.delete(key, namespace=namespace)
                    return None
            row = self._connection.execute(
                """UPDATE style_cache SET hits = hits + 1
                   WHERE namespace = ? AND cache_key = ? RETURNING *""",
                (self._namespace(namespace), key),
            ).fetchone()
        return None if row is None else self._entry(row)

    def put(
        self,
        cache_key: str,
        *,
        retrieved_context: str,
        lookup_query: str = "",
        entity_type: str = "person",
        source: str = "web",
        namespace: str = "default",
    ) -> CacheEntry:
        """Replace evidence and reset its creation time and hit count."""

        entry = CacheEntry(
            namespace=self._namespace(namespace),
            cache_key=self.normalize_key(cache_key),
            lookup_query=lookup_query,
            entity_type=entity_type,
            retrieved_context=retrieved_context,
            source=source,
            created_at=datetime.now(UTC).isoformat(),
            hits=0,
        )
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO style_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(namespace, cache_key) DO UPDATE SET
                       lookup_query = excluded.lookup_query,
                       entity_type = excluded.entity_type,
                       retrieved_context = excluded.retrieved_context,
                       source = excluded.source,
                       created_at = excluded.created_at, hits = 0""",
                (
                    entry.namespace,
                    entry.cache_key,
                    entry.lookup_query,
                    entry.entity_type,
                    entry.retrieved_context,
                    entry.source,
                    entry.created_at,
                    entry.hits,
                ),
            )
        return entry

    def delete(self, cache_key: str, *, namespace: str = "default") -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM style_cache WHERE namespace = ? AND cache_key = ?",
                (self._namespace(namespace), self.normalize_key(cache_key)),
            )
        return cursor.rowcount > 0

    def list_entries(
        self, *, namespace: str = "default", limit: int = 100
    ) -> list[CacheEntry]:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM style_cache WHERE namespace = ?
                   ORDER BY created_at DESC, cache_key LIMIT ?""",
                (self._namespace(namespace), limit),
            ).fetchall()
        return [self._entry(row) for row in rows]

    def stats(self, *, namespace: str | None = None) -> dict[str, int]:
        """Return entry and cumulative hit counts globally or for one namespace."""

        where = "" if namespace is None else " WHERE namespace = ?"
        params = () if namespace is None else (self._namespace(namespace),)
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS hits "
                f"FROM style_cache{where}",
                params,
            ).fetchone()
        assert row is not None
        return {"entries": int(row["entries"]), "hits": int(row["hits"])}

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@dataclass(frozen=True, slots=True)
class OrchestratorResult:
    decision: ExpanderDecision | None
    validation_report: ValidationReport
    passes: int
    cache_hit: bool
    lookup_executed: bool
    cache_key: str | None
    retrieved_context: str | None
    guardrail_reports: tuple[GuardrailReport, ...] = ()


def _merge_guardrail_validation(
    report: ValidationReport,
    gr: GuardrailReport | None,
) -> ValidationReport:
    if gr is None or gr.final_valid:
        return report
    merged_errors = list(report.errors)
    for err in gr.final_errors:
        if err not in merged_errors:
            merged_errors.append(err)
    if not merged_errors:
        merged_errors.append("guardrail_validation_failed")
    return ValidationReport(
        valid=False,
        decision=report.decision,
        errors=tuple(merged_errors),
        constraint_checks=report.constraint_checks,
        constraints_preserved=report.constraints_preserved,
    )


class ExpanderOrchestrator:
    """Execute at most two inference calls and one optional evidence lookup.

    Inference and web adapters own their network timeouts and retry policies. Errors
    propagate; invalid decisions return the full report without further tool calls.
    """

    def __init__(
        self,
        infer_fn: Callable[[str], str],
        cache: StyleCache | None = None,
        web_lookup_fn: Callable[[LookupRequest], str | None] | None = None,
        namespace: str = "default",
        *,
        apply_guardrails: bool = False,
        use_external_glossary: bool = False,
        glossary_cards: Sequence[CulturalStyleCard] | None = None,
        retry_infer_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.infer_fn = infer_fn
        self.cache = cache if cache is not None else StyleCache()
        self.web_lookup_fn = web_lookup_fn
        self.namespace = StyleCache._namespace(namespace)
        self.apply_guardrails = apply_guardrails
        self.use_external_glossary = use_external_glossary
        self.glossary_cards = (
            tuple(glossary_cards) if glossary_cards is not None else None
        )
        self.retry_infer_fn = retry_infer_fn

    def _run_pass_guardrails(
        self,
        raw: str,
        query: str,
        *,
        user_msg: str,
        allowed_categories: Sequence[str] | None,
        user_taste_summary: str | None,
        grounding_state: GroundingState,
    ) -> tuple[str, GuardrailReport | None]:
        if not self.apply_guardrails:
            return raw, None
        active_retry = self.retry_infer_fn or self.infer_fn
        guarded_raw, gr = apply_serving_guardrails(
            raw,
            query,
            allowed_categories=allowed_categories,
            grounding_state=grounding_state,
            user_taste_summary=user_taste_summary,
            retry_fn=lambda: (active_retry(user_msg), None),
        )
        return guarded_raw, gr

    def run(
        self,
        query: str,
        *,
        allowed_categories: Sequence[str] | None = None,
        user_taste_summary: str | None = None,
    ) -> OrchestratorResult:
        glossary_context: str | None = None
        if self.use_external_glossary:
            matched_cards = match_cultural_glossary_cards(query, self.glossary_cards)
            if matched_cards:
                glossary_context = format_runtime_glossary_context(
                    matched_cards,
                    query=query if self.apply_guardrails else None,
                )
        pass1_msg = format_v2_user_message(
            query,
            allowed_categories,
            retrieved_context=glossary_context,
            user_taste_summary=user_taste_summary,
        )
        pass1_grounding: GroundingState = (
            "evidence" if glossary_context is not None else "none"
        )
        raw = self.infer_fn(pass1_msg)
        gr_reports: list[GuardrailReport] = []
        raw, gr1 = self._run_pass_guardrails(
            raw,
            query,
            user_msg=pass1_msg,
            allowed_categories=allowed_categories,
            user_taste_summary=user_taste_summary,
            grounding_state=pass1_grounding,
        )
        if gr1 is not None:
            gr_reports.append(gr1)
        report = validate_decision_against_query(
            raw,
            query,
            allowed_categories=allowed_categories,
            contract_version="v2",
            grounding_state=pass1_grounding,
        )
        report = _merge_guardrail_validation(report, gr1)
        decision = report.decision
        if not report.valid or decision is None or decision.lookup is None:
            return OrchestratorResult(
                decision,
                report,
                1,
                False,
                False,
                None,
                glossary_context,
                tuple(gr_reports),
            )

        lookup = decision.lookup
        entry = self.cache.get(lookup.cache_key, namespace=self.namespace)
        cache_hit = entry is not None
        lookup_executed = False
        if entry is not None:
            context = entry.retrieved_context
        else:
            context = "NO_RESULTS"
            if self.web_lookup_fn is not None:
                lookup_executed = True
                found = self.web_lookup_fn(lookup)
                context = found if found and found.strip() else "NO_RESULTS"
                self.cache.put(
                    lookup.cache_key,
                    retrieved_context=context,
                    lookup_query=lookup.lookup_query,
                    entity_type=lookup.entity_type,
                    namespace=self.namespace,
                )
        pass2_msg = format_v2_user_message(
            query,
            allowed_categories,
            retrieved_context=context,
            user_taste_summary=user_taste_summary,
        )
        raw = self.infer_fn(pass2_msg)
        grounding_state: GroundingState = (
            "no_results" if context.strip().upper() == "NO_RESULTS" else "evidence"
        )
        raw, gr2 = self._run_pass_guardrails(
            raw,
            query,
            user_msg=pass2_msg,
            allowed_categories=allowed_categories,
            user_taste_summary=user_taste_summary,
            grounding_state=grounding_state,
        )
        if gr2 is not None:
            gr_reports.append(gr2)
        report = validate_decision_against_query(
            raw,
            query,
            allowed_categories=allowed_categories,
            contract_version="v2",
            grounding_state=grounding_state,
        )
        report = _merge_guardrail_validation(report, gr2)
        return OrchestratorResult(
            report.decision,
            report,
            2,
            cache_hit,
            lookup_executed,
            lookup.cache_key,
            context,
            tuple(gr_reports),
        )
