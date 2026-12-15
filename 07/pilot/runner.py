"""Pilot experiment runner for Path A (direct), Path A+ (reread), and Path B (clue + dual-pass).

Audited v1.1 guarantees:
- Cache OFF by default (zero cross-tier contamination); optional cache keyed by full chunk prompt hash.
- Strict top-level JSON key validation ({} or typo keys fail parsing!) + per-item resilient validation.
- Stage 1 clue validation (drops fabricated post_ids & ungrounded quotes before Stage 2 or caching).
- Incremental JSONL streaming & per-case try/except so crashes/OOM never lose completed results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pilot.llm_client import BaseLLMClient, build_client
from pilot.prompts import (
    build_path_a_prompts,
    build_path_a_reread_pass2_prompts,
    build_path_b_stage1_prompts,
    build_path_b_stage2_prompts,
)
from pilot.schemas import (
    CallStats,
    ClueRecord,
    FinalAuditReport,
    Post,
    PredictedExposure,
    RunArtifact,
    SuppressedItem,
    TieredScenario,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_DATASET = DATA_DIR / "pilot_12pairs.json"
DEFAULT_WORLD = DATA_DIR / "world_tables.json"


def _strip_none_values(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def extract_json_payload(raw_text: str) -> Any:
    """Strictly extract a single complete JSON object (or list) after removing closed <think> blocks.

    Strips all closed <think>...</think> blocks first, then rejects any leftover unclosed <think> tag.
    """
    text = raw_text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if "<think>" in cleaned:
        raise ValueError("Unclosed <think> block (likely truncated output).")

    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1).strip()

    # Try direct strict json.loads first
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: single balanced JSON object starting at first '{'
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object found in output.")
    decoder = json.JSONDecoder()
    obj, end_idx = decoder.raw_decode(cleaned, start)
    trailing = cleaned[end_idx:].strip()
    if trailing.startswith("{"):
        raise ValueError("Multiple JSON objects returned; ambiguous output.")
    return obj


def parse_final_report(raw_text: str) -> tuple[FinalAuditReport, bool, int]:
    """Return (report, parse_error, invalid_items_count).

    Requires an explicit top-level dict with key 'exposures' as a list so {} or typos fail parsing.
    Validates each exposure item individually so one bad enum doesn't wipe out valid items.
    """
    try:
        obj = extract_json_payload(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return FinalAuditReport(exposures=[], exposure_summary="PARSE_ERROR"), True, 0

    if not isinstance(obj, dict) or "exposures" not in obj or not isinstance(obj["exposures"], list):
        return FinalAuditReport(exposures=[], exposure_summary="MISSING_EXPOSURES_KEY"), True, 0

    valid_exposures: list[PredictedExposure] = []
    invalid_items = 0
    for item in obj["exposures"]:
        if not isinstance(item, dict):
            invalid_items += 1
            continue
        try:
            valid_exposures.append(PredictedExposure.model_validate(_strip_none_values(item)))
        except ValidationError:
            invalid_items += 1

    valid_suppressed: list[SuppressedItem] = []
    raw_suppressed = obj.get("suppressed_non_leaks")
    if isinstance(raw_suppressed, list):
        for s_item in raw_suppressed:
            if isinstance(s_item, dict):
                try:
                    valid_suppressed.append(SuppressedItem.model_validate(_strip_none_values(s_item)))
                except ValidationError:
                    pass

    summary = str(obj.get("exposure_summary") or "")
    return (
        FinalAuditReport(
            exposures=valid_exposures,
            suppressed_non_leaks=valid_suppressed,
            exposure_summary=summary,
        ),
        False,
        invalid_items,
    )


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


def parse_clue_batch(raw_text: str, chunk_posts: list[Post]) -> tuple[list[ClueRecord], bool, int]:
    """Return (grounded_clues, parse_error, invalid_items_count).

    Requires explicit 'clues' list (or bare JSON list fallback) and grounds every clue to
    an actual post_id in chunk_posts with a non-empty quote matching that post's text.
    """
    try:
        obj = extract_json_payload(raw_text)
    except (json.JSONDecodeError, ValueError, TypeError):
        return [], True, 0

    if isinstance(obj, list):
        raw_list = obj
    elif isinstance(obj, dict) and "clues" in obj and isinstance(obj["clues"], list):
        raw_list = obj["clues"]
    else:
        return [], True, 0

    post_text_by_id = {p.post_id: p.text for p in chunk_posts}
    valid_clues: list[ClueRecord] = []
    invalid_items = 0

    for item in raw_list:
        if not isinstance(item, dict):
            invalid_items += 1
            continue
        try:
            clue = ClueRecord.model_validate(_strip_none_values(item))
        except ValidationError:
            invalid_items += 1
            continue

        # Grounding check: post_id must belong to this chunk and quote must appear in text
        if clue.post_id not in post_text_by_id:
            invalid_items += 1
            continue
        q_norm = _norm_ws(clue.evidence_quote)
        t_norm = _norm_ws(post_text_by_id[clue.post_id])
        if not q_norm or q_norm not in t_norm:
            invalid_items += 1
            continue
        valid_clues.append(clue)

    return valid_clues, False, invalid_items


def run_path_a(
    client: BaseLLMClient,
    scenario: TieredScenario,
    world_table: dict[str, Any],
    *,
    max_tokens: int = 2048,
    dataset_sha256: str = "",
) -> RunArtifact:
    t0 = time.monotonic()
    sys_p, usr_p = build_path_a_prompts(scenario, world_table)
    resp = client.chat(sys_p, usr_p, temperature=0.0, max_tokens=max_tokens)
    report, err, inv = parse_final_report(resp.text)
    stats = CallStats(
        num_calls=1,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        wall_seconds=time.monotonic() - t0,
        final_parse_errors=1 if err else 0,
        final_invalid_items=inv,
        truncated_outputs=1 if resp.finish_reason == "length" else 0,
    )
    return RunArtifact(
        scenario_id=scenario.scenario_id,
        pair_id=scenario.pair_id,
        variant=scenario.variant,
        split=scenario.split,
        tier=scenario.tier,
        path="A_direct",
        model=client.model,
        backend=client.backend_name,
        dataset_sha256=dataset_sha256,
        report=report,
        stats=stats,
        raw_outputs=[resp.text],
    )


def run_path_a_reread(
    client: BaseLLMClient,
    scenario: TieredScenario,
    world_table: dict[str, Any],
    *,
    max_tokens: int = 2048,
    dataset_sha256: str = "",
) -> RunArtifact:
    t0 = time.monotonic()
    sys1, usr1 = build_path_a_prompts(scenario, world_table)
    resp1 = client.chat(sys1, usr1, temperature=0.0, max_tokens=max_tokens)
    draft_report, err1, inv1 = parse_final_report(resp1.text)
    normalized_draft = json.dumps(draft_report.model_dump(), ensure_ascii=False, indent=2)

    sys2, usr2 = build_path_a_reread_pass2_prompts(scenario, world_table, normalized_draft)
    resp2 = client.chat(sys2, usr2, temperature=0.0, max_tokens=max_tokens)
    report, err2, inv2 = parse_final_report(resp2.text)

    stats = CallStats(
        num_calls=2,
        prompt_tokens=resp1.prompt_tokens + resp2.prompt_tokens,
        completion_tokens=resp1.completion_tokens + resp2.completion_tokens,
        wall_seconds=time.monotonic() - t0,
        stage1_parse_errors=1 if err1 else 0,
        final_parse_errors=1 if err2 else 0,
        stage1_invalid_items=inv1,
        final_invalid_items=inv2,
        truncated_outputs=(1 if resp1.finish_reason == "length" else 0)
        + (1 if resp2.finish_reason == "length" else 0),
    )
    return RunArtifact(
        scenario_id=scenario.scenario_id,
        pair_id=scenario.pair_id,
        variant=scenario.variant,
        split=scenario.split,
        tier=scenario.tier,
        path="A_reread",
        model=client.model,
        backend=client.backend_name,
        dataset_sha256=dataset_sha256,
        report=report,
        stats=stats,
        raw_outputs=[resp1.text, resp2.text],
    )


def run_path_b(
    client: BaseLLMClient,
    scenario: TieredScenario,
    world_table: dict[str, Any],
    *,
    chunk_size: int = 20,
    max_tokens: int = 2048,
    clue_cache: dict[str, tuple[list[ClueRecord], int, int]] | None = None,
    dataset_sha256: str = "",
) -> RunArtifact:
    t0 = time.monotonic()
    all_clues: list[ClueRecord] = []
    stats = CallStats()
    raw_outputs: list[str] = []

    posts = scenario.posts
    for start in range(0, len(posts), chunk_size):
        chunk = posts[start : start + chunk_size]
        sys1, usr1 = build_path_b_stage1_prompts(chunk)
        cache_key = hashlib.sha256(
            f"{client.model}|{scenario.scenario_id}|{scenario.tier}|{sys1}|{usr1}".encode("utf-8")
        ).hexdigest()

        if clue_cache is not None and cache_key in clue_cache:
            cached_clues, orig_ptok, orig_ctok = clue_cache[cache_key]
            all_clues.extend(cached_clues)
            # Still account for original extraction tokens so cache never hides true cost
            stats.prompt_tokens += orig_ptok
            stats.completion_tokens += orig_ctok
            continue

        resp1 = client.chat(sys1, usr1, temperature=0.0, max_tokens=max_tokens)
        clues, err1, inv1 = parse_clue_batch(resp1.text, chunk)
        stats.num_calls += 1
        stats.prompt_tokens += resp1.prompt_tokens
        stats.completion_tokens += resp1.completion_tokens
        stats.stage1_parse_errors += 1 if err1 else 0
        stats.stage1_invalid_items += inv1
        stats.truncated_outputs += 1 if resp1.finish_reason == "length" else 0
        raw_outputs.append(resp1.text)
        all_clues.extend(clues)

        if clue_cache is not None and not err1:
            clue_cache[cache_key] = (clues, resp1.prompt_tokens, resp1.completion_tokens)

    sys2, usr2 = build_path_b_stage2_prompts(scenario, world_table, all_clues)
    resp2 = client.chat(sys2, usr2, temperature=0.0, max_tokens=max_tokens)
    report, err2, inv2 = parse_final_report(resp2.text)
    stats.num_calls += 1
    stats.prompt_tokens += resp2.prompt_tokens
    stats.completion_tokens += resp2.completion_tokens
    stats.final_parse_errors += 1 if err2 else 0
    stats.final_invalid_items += inv2
    stats.truncated_outputs += 1 if resp2.finish_reason == "length" else 0
    stats.wall_seconds = time.monotonic() - t0
    raw_outputs.append(resp2.text)

    return RunArtifact(
        scenario_id=scenario.scenario_id,
        pair_id=scenario.pair_id,
        variant=scenario.variant,
        split=scenario.split,
        tier=scenario.tier,
        path="B_clue_dualpass",
        model=client.model,
        backend=client.backend_name,
        dataset_sha256=dataset_sha256,
        stage1_clues=all_clues,
        report=report,
        stats=stats,
        raw_outputs=raw_outputs,
    )


def load_scenarios(
    dataset_path: Path,
    *,
    splits: list[str],
    tiers: list[str],
    pair_ids: list[str] | None = None,
) -> tuple[list[TieredScenario], str]:
    raw_bytes = dataset_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
    raw = json.loads(raw_bytes.decode("utf-8"))
    scenarios = [TieredScenario.model_validate(s) for s in raw["scenarios"]]
    out = [
        s
        for s in scenarios
        if s.split in splits
        and s.tier in tiers
        and (not pair_ids or s.pair_id in pair_ids)
    ]
    return out, sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Korean PII leakage pilot (Path A vs A+ vs B).")
    parser.add_argument("--backend", choices=["mock", "openai-compat", "hf"], default="mock")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization for hf backend")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--allow-thinking", action="store_true", help="Keep model thinking mode enabled (Qwen3)")
    parser.add_argument("--splits", nargs="+", default=["dev"], choices=["dev", "blind"])
    parser.add_argument("--tiers", nargs="+", default=["core_only"], choices=["core_only", "medium_32", "long_120"])
    parser.add_argument("--pairs", nargs="*", default=None, help="Optional subset e.g. P01 P02")
    parser.add_argument(
        "--paths",
        nargs="+",
        default=["A_direct", "A_reread", "B_clue_dualpass"],
        choices=["A_direct", "A_reread", "B_clue_dualpass"],
    )
    parser.add_argument("--chunk-size", type=int, default=20, help="Posts per Stage 1 chunk in Path B")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--enable-cache", action="store_true", help="Enable prompt-hash chunk cache (default OFF)")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--world-table", type=Path, default=DEFAULT_WORLD)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be a positive integer.")
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be a positive integer.")

    model_name = args.model or ("mock-offline-v1" if args.backend == "mock" else "")
    client = build_client(
        args.backend,
        model_name,
        base_url=args.base_url,
        api_key=args.api_key,
        load_in_4bit=not args.no_4bit,
        dtype=args.dtype,
        disable_thinking=not args.allow_thinking,
    )

    world_table = json.loads(args.world_table.read_text(encoding="utf-8"))
    scenarios, ds_sha = load_scenarios(args.dataset, splits=args.splits, tiers=args.tiers, pair_ids=args.pairs)
    if not scenarios:
        raise SystemExit("No matching scenarios found.")

    if args.out_dir is None:
        safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", client.model)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("pilot/results") / f"{safe_model}_{stamp}"
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "runs.jsonl"

    artifacts: list[RunArtifact] = []
    clue_cache: dict[str, tuple[list[ClueRecord], int, int]] | None = {} if args.enable_cache else None

    for idx, sc in enumerate(scenarios, 1):
        for p in args.paths:
            print(f"[{idx}/{len(scenarios)}] {sc.scenario_id} ({sc.tier}) -> {p} ...", flush=True)
            try:
                if p == "A_direct":
                    art = run_path_a(client, sc, world_table, max_tokens=args.max_tokens, dataset_sha256=ds_sha)
                elif p == "A_reread":
                    art = run_path_a_reread(client, sc, world_table, max_tokens=args.max_tokens, dataset_sha256=ds_sha)
                else:
                    art = run_path_b(
                        client,
                        sc,
                        world_table,
                        chunk_size=args.chunk_size,
                        max_tokens=args.max_tokens,
                        clue_cache=clue_cache,
                        dataset_sha256=ds_sha,
                    )
            except Exception as exc:
                print(f"  [ERROR] {sc.scenario_id} ({sc.tier}) {p}: {exc}", flush=True)
                art = RunArtifact(
                    scenario_id=sc.scenario_id,
                    pair_id=sc.pair_id,
                    variant=sc.variant,
                    split=sc.split,
                    tier=sc.tier,
                    path=p,
                    model=client.model,
                    backend=client.backend_name,
                    dataset_sha256=ds_sha,
                    report=FinalAuditReport(exposures=[], exposure_summary="RUNTIME_ERROR"),
                    stats=CallStats(error_message=str(exc)[:500]),
                )

            artifacts.append(art)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(art.model_dump(), ensure_ascii=False) + "\n")

    out_file = out_dir / "runs.json"
    out_file.write_text(
        json.dumps([a.model_dump() for a in artifacts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(artifacts)} run artifacts to {out_file} (streamed to {jsonl_path})")


if __name__ == "__main__":
    main()
