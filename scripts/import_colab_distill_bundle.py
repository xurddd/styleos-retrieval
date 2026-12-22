"""Pack checksummed Colab distillation bundles and verify/import them locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any


def _resolve_repo_root() -> Path:
    candidate = Path(__file__).resolve().parents[1]
    if (candidate / "src" / "styleos").is_dir():
        return candidate
    colab_default = Path("/content/styleos")
    if (colab_default / "src" / "styleos").is_dir():
        return colab_default
    return candidate


ROOT = _resolve_repo_root()
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.prompts import EXPANDER_V2_SYSTEM_PROMPT

ARTIFACT_FILENAMES: tuple[str, ...] = (
    "accepted.jsonl",
    "rejected.jsonl",
    "runtime.json",
    "run-meta.json",
    "progress.json",
    "vllm-server.log",
)
DEFAULT_SEEDS_MANIFEST = ROOT / "data/derived/expander-v2/seeds/manifest.json"
MANIFEST_FILENAME = "bundle-sha256.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_sha_prefix(value: str) -> str:
    return value.strip().removeprefix("sha256:").casefold()


def pack_distill_bundle(run_dir: Path, bundle_path: Path) -> dict[str, Any]:
    """Bundle distillation artifacts from run_dir into bundle_path with SHA-256 manifest."""

    resolved_run = run_dir.resolve()
    if not resolved_run.is_dir():
        raise FileNotFoundError(f"Run directory not found: {resolved_run}")
    if not (resolved_run / "run-meta.json").is_file():
        raise FileNotFoundError(
            f"Cannot pack distillation bundle without run-meta.json in {resolved_run}"
        )
    if not any(
        (resolved_run / name).is_file() for name in ("runtime.json", "accepted.jsonl")
    ):
        raise FileNotFoundError(
            f"Run directory requires runtime.json or accepted.jsonl: {resolved_run}"
        )

    files_meta: dict[str, dict[str, Any]] = {}
    included_paths: list[tuple[str, Path]] = []
    for name in ARTIFACT_FILENAMES:
        candidate = resolved_run / name
        if candidate.is_file():
            files_meta[name] = {
                "sha256": _sha256_file(candidate),
                "bytes": candidate.stat().st_size,
            }
            included_paths.append((name, candidate))

    manifest: dict[str, Any] = {
        "schema_version": "1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "files": files_meta,
    }
    manifest_path = resolved_run / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    bundle_path = bundle_path.resolve()
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tar:
        for name, file_path in included_paths:
            tar.add(file_path, arcname=name)
        tar.add(manifest_path, arcname=MANIFEST_FILENAME)
    return manifest


def _safe_extract_tar(bundle_path: Path, stage_dir: Path) -> None:
    with tarfile.open(bundle_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            rel = PurePosixPath(member.name)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or member.issym()
                or member.islnk()
                or not (member.isreg() or member.isdir())
            ):
                raise ValueError(f"Unsafe tar member in bundle: {member.name}")
        tar.extractall(stage_dir, members=members, filter="data")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _extract_assistant_payload(row: dict[str, Any]) -> dict[str, Any] | None:
    raw = row.get("assistant_json")
    if not isinstance(raw, str):
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            last = msgs[-1]
            if isinstance(last, dict):
                raw = last.get("content")
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            return None
    return None


def _build_audit_summary(
    dest_dir: Path,
    *,
    run_meta: dict[str, Any],
    runtime_meta: dict[str, Any],
) -> dict[str, Any]:
    accepted_rows = _load_jsonl(dest_dir / "accepted.jsonl")
    rejected_rows = _load_jsonl(dest_dir / "rejected.jsonl")

    accepted_total = len(accepted_rows)
    rejected_total = len(rejected_rows)
    processed_total = accepted_total + rejected_total
    accept_rate = accepted_total / processed_total if processed_total else 0.0

    by_expected_kind = dict(
        sorted(Counter(str(r.get("expected_kind", "unknown")) for r in accepted_rows).items())
    )
    by_slice = dict(
        sorted(Counter(str(r.get("slice", "unknown")) for r in accepted_rows).items())
    )

    rejection_counts: Counter[str] = Counter()
    for row in rejected_rows:
        errors = row.get("errors") or ["validation_failed"]
        for err in errors:
            rejection_counts[str(err)] += 1

    cultural_es_previews: list[dict[str, Any]] = []
    lookup_previews: list[dict[str, Any]] = []
    for row in accepted_rows:
        payload = _extract_assistant_payload(row)
        if (
            row.get("slice") == "core_cultural_es_global"
            and row.get("language") == "es"
            and len(cultural_es_previews) < 3
        ):
            plan = (payload or {}).get("plan") or {}
            branches = plan.get("searches") or []
            cultural_es_previews.append(
                {
                    "seed_id": row.get("seed_id"),
                    "query": row.get("query"),
                    "kind": (payload or {}).get("kind"),
                    "interpretation": plan.get("interpretation"),
                    "branch_descriptions": [
                        b.get("description") for b in branches if isinstance(b, dict)
                    ],
                }
            )
        if row.get("slice") == "entity_lookup_pass1" and len(lookup_previews) < 2:
            lookup_previews.append(
                {
                    "seed_id": row.get("seed_id"),
                    "query": row.get("query"),
                    "kind": (payload or {}).get("kind"),
                    "lookup": (payload or {}).get("lookup"),
                }
            )

    prompt_tokens = int(
        runtime_meta.get("prompt_tokens")
        if runtime_meta.get("prompt_tokens") is not None
        else sum(int(r.get("prompt_tokens") or 0) for r in (*accepted_rows, *rejected_rows))
    )
    completion_tokens = int(
        runtime_meta.get("completion_tokens")
        if runtime_meta.get("completion_tokens") is not None
        else sum(
            int(r.get("completion_tokens") or 0) for r in (*accepted_rows, *rejected_rows)
        )
    )

    return {
        "dest_dir": str(dest_dir),
        "teacher_model": runtime_meta.get("teacher_model") or run_meta.get("teacher_model"),
        "fake": bool(run_meta.get("fake")),
        "gpu": runtime_meta.get("gpu"),
        "status": runtime_meta.get("status"),
        "accepted_total": accepted_total,
        "rejected_total": rejected_total,
        "accept_rate": accept_rate,
        "by_expected_kind": by_expected_kind,
        "by_slice": by_slice,
        "top_rejection_reasons": [
            {"reason": reason, "count": count}
            for reason, count in rejection_counts.most_common(10)
        ],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": runtime_meta.get("elapsed_seconds"),
        "cultural_es_previews": cultural_es_previews,
        "lookup_previews": lookup_previews,
    }


def import_distill_bundle(
    bundle_path: Path,
    dest_dir: Path,
    *,
    expected_seeds_sha256: str | None = None,
    allow_fake: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256 manifest & metadata from bundle_path, import into dest_dir, summarize."""

    resolved_bundle = bundle_path.resolve()
    if not resolved_bundle.is_file():
        raise FileNotFoundError(f"Distillation bundle not found: {resolved_bundle}")

    if expected_seeds_sha256 is None and DEFAULT_SEEDS_MANIFEST.is_file():
        local_manifest = json.loads(DEFAULT_SEEDS_MANIFEST.read_text(encoding="utf-8"))
        if isinstance(local_manifest.get("seeds_sha256"), str):
            expected_seeds_sha256 = local_manifest["seeds_sha256"]

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp)
        _safe_extract_tar(resolved_bundle, stage_dir)

        manifest_path = stage_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise ValueError(f"Missing {MANIFEST_FILENAME} inside {resolved_bundle}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError(f"Invalid or empty files manifest in {MANIFEST_FILENAME}")

        for name, meta in files.items():
            if not isinstance(name, str) or "/" in name or "\\" in name or ".." in name:
                raise ValueError(f"Invalid filename in bundle manifest: {name!r}")
            staged_file = stage_dir / name
            if not staged_file.is_file():
                raise ValueError(f"Listed manifest file missing from bundle: {name}")
            if not isinstance(meta, dict):
                raise TypeError(f"Invalid metadata entry for {name}")
            actual_bytes = staged_file.stat().st_size
            actual_sha = _sha256_file(staged_file)
            if actual_bytes != meta.get("bytes"):
                raise ValueError(
                    f"Byte size mismatch for {name}: expected {meta.get('bytes')}, got {actual_bytes}"
                )
            if actual_sha != meta.get("sha256"):
                raise ValueError(
                    f"SHA-256 checksum mismatch for {name}: expected {meta.get('sha256')}, got {actual_sha}"
                )

        run_meta_path = stage_dir / "run-meta.json"
        if not run_meta_path.is_file():
            raise ValueError("Missing run-meta.json inside distillation bundle")
        run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        runtime_path = stage_dir / "runtime.json"
        runtime_meta = (
            json.loads(runtime_path.read_text(encoding="utf-8"))
            if runtime_path.is_file()
            else {}
        )

        is_fake = (
            bool(run_meta.get("fake"))
            or run_meta.get("teacher_model") == "fake-simulator"
            or bool(runtime_meta.get("fake"))
            or runtime_meta.get("teacher_model") == "fake-simulator"
        )
        if is_fake and not allow_fake:
            raise ValueError(
                "Refusing simulated fake-teacher bundle without --allow-fake"
            )

        if run_meta.get("contract_version") != "v2":
            raise ValueError(
                f"Expected contract_version='v2', got {run_meta.get('contract_version')!r}"
            )
        expected_prompt_sha = hashlib.sha256(
            EXPANDER_V2_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest()
        if run_meta.get("system_prompt_sha256") != expected_prompt_sha:
            raise ValueError(
                "system_prompt_sha256 mismatch against local prompts/expander_v2_system.txt"
            )
        if expected_seeds_sha256 is not None:
            actual_seeds_sha = _strip_sha_prefix(str(run_meta.get("seeds_sha256") or ""))
            if actual_seeds_sha != _strip_sha_prefix(expected_seeds_sha256):
                raise ValueError(
                    f"seeds_sha256 mismatch: expected {_strip_sha_prefix(expected_seeds_sha256)}, got {actual_seeds_sha}"
                )

        dest_resolved = dest_dir.resolve()
        dest_resolved.mkdir(parents=True, exist_ok=True)
        for name in (*files.keys(), MANIFEST_FILENAME):
            shutil.copy2(stage_dir / name, dest_resolved / name)

    return _build_audit_summary(
        dest_resolved, run_meta=run_meta, runtime_meta=runtime_meta
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack_parser = subparsers.add_parser("pack", help="Pack run artifacts with SHA-256.")
    pack_parser.add_argument("--run-dir", type=Path, required=True)
    pack_parser.add_argument("--bundle", type=Path, required=True)

    import_parser = subparsers.add_parser(
        "import", help="Verify checksums/metadata and import bundle locally."
    )
    import_parser.add_argument("--bundle", type=Path, required=True)
    import_parser.add_argument("--dest", type=Path, required=True)
    import_parser.add_argument("--expected-seeds-sha256", type=str, default=None)
    import_parser.add_argument("--allow-fake", action="store_true")

    args = parser.parse_args()
    if args.command == "pack":
        manifest = pack_distill_bundle(args.run_dir, args.bundle)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    summary = import_distill_bundle(
        args.bundle,
        args.dest,
        expected_seeds_sha256=args.expected_seeds_sha256,
        allow_fake=args.allow_fake,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
