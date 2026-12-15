"""Comprehensive regression tests covering all audited invariants (v1.1)."""

from __future__ import annotations

import datetime
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from pilot.data.generate_dataset import FORBIDDEN_FILLER_KEYWORDS, build_12_pairs, expand_to_tiers
from pilot.evaluate import build_diff_markdown, score_single_run
from pilot.llm_client import OpenAICompatClient
from pilot.prompts import SHARED_AUDIT_RULES, STAGE1_CLUE_SYSTEM, build_path_a_prompts
from pilot.runner import parse_clue_batch, parse_final_report
from pilot.schemas import (
    CallStats,
    FinalAuditReport,
    Post,
    PredictedExposure,
    RunArtifact,
    TieredScenario,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class TestOpenAICompatClient(unittest.TestCase):
    def test_optional_fields_fall_back_without_using_transient_retries(self) -> None:
        cases = (
            ([(400, "Unknown field: chat_template_kwargs")], [{"chat_template_kwargs"}]),
            ([(422, "Extra inputs are not permitted: chat_template_kwargs")], [{"chat_template_kwargs"}]),
            ([(400, "response_format is unsupported")], [{"response_format"}]),
            ([(422, "unsupported structured outputs")], [{"response_format"}]),
            ([(400, "chat_template_kwargs and response_format are unsupported")],
             [{"chat_template_kwargs", "response_format"}]),
            ([(400, "Unsupported parameter: enable_thinking"), (400, "json_object not supported")],
             [{"chat_template_kwargs"}, {"response_format"}]),
        )
        for errors, removed_sets in cases:
            with self.subTest(errors=errors):
                requests = []

                def respond(request: httpx.Request) -> httpx.Response:
                    requests.append(json.loads(request.content))
                    if len(requests) <= len(errors):
                        status, message = errors[len(requests) - 1]
                        return httpx.Response(status, json={"error": {"message": message}})
                    return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

                http_client = httpx.Client(transport=httpx.MockTransport(respond))
                with patch("pilot.llm_client.httpx.Client", return_value=http_client), self.assertLogs(
                    "pilot.llm_client", level="WARNING"
                ) as logs:
                    result = OpenAICompatClient("local", max_retries=0, disable_thinking=True).chat("규칙", "원문")

                self.assertEqual(result.text, "{}")
                self.assertEqual(len(requests), len(errors) + 1)
                self.assertEqual(requests[0]["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(requests[0]["response_format"], {"type": "json_object"})
                for before, after, removed, log in zip(requests, requests[1:], removed_sets, logs.output):
                    self.assertEqual(after, {k: v for k, v in before.items() if k not in removed})
                    for option in removed:
                        self.assertIn(option, log)

    def test_unrelated_400_and_repeated_rejection_are_propagated(self) -> None:
        for message, expected_calls in (("Context window exceeded", 1), ("Unknown chat_template_kwargs", 2)):
            with self.subTest(message=message):
                requests = []

                def reject(request: httpx.Request) -> httpx.Response:
                    requests.append(request)
                    return httpx.Response(400, json={"error": {"message": message}})

                http_client = httpx.Client(transport=httpx.MockTransport(reject))
                with patch("pilot.llm_client.httpx.Client", return_value=http_client), patch(
                    "pilot.llm_client.logger.warning"
                ) as warning, self.assertRaises(httpx.HTTPStatusError) as error:
                    OpenAICompatClient("local", disable_thinking=True).chat("system", "user")
                self.assertEqual(error.exception.response.status_code, 400)
                self.assertEqual(len(requests), expected_calls)
                self.assertEqual(warning.call_count, expected_calls - 1)


class TestAuditedPilot(unittest.TestCase):
    def setUp(self) -> None:
        self.world = json.loads((DATA_DIR / "world_tables.json").read_text(encoding="utf-8"))
        self.variants = build_12_pairs()
        self.tiered = expand_to_tiers(self.variants)
        self.by_key = {(s.scenario_id, s.tier): s for s in self.tiered}

    def test_opaque_ids_neutral_handles_and_pair_matching(self) -> None:
        # 1. All displayed post_ids are strictly m001..mNNN with zero pos/neg/c/f leakage
        for sc in self.tiered:
            for idx, p in enumerate(sc.posts, 1):
                self.assertEqual(p.post_id, f"m{idx:03d}")
                self.assertNotRegex(p.speaker_handle, r"p\d+b?$")
            sys_p, usr_p = build_path_a_prompts(sc, self.world)
            self.assertNotIn("_pos_", usr_p)
            self.assertNotIn("_neg_", usr_p)
            self.assertNotIn("_c1", usr_p)
            self.assertNotIn("_f001", usr_p)

        # 2. Within each pair, pos & neg share identical filler texts & core indices in long_120
        for pair_num in range(1, 13):
            pid = f"P{pair_num:02d}"
            pos = self.by_key[(f"{pid}_pos", "long_120")]
            neg = self.by_key[(f"{pid}_neg", "long_120")]
            pos_core_idx = [i for i, p in enumerate(pos.posts) if p.is_core]
            neg_core_idx = [i for i, p in enumerate(neg.posts) if p.is_core]
            self.assertEqual(pos_core_idx, neg_core_idx)
            pos_fillers = [p.text for p in pos.posts if not p.is_core]
            neg_fillers = [p.text for p in neg.posts if not p.is_core]
            self.assertEqual(pos_fillers, neg_fillers)

        # 3. Core positions vary across pairs (not always identical slot!)
        p02_pos = [i for i, p in enumerate(self.by_key[("P02_pos", "long_120")].posts) if p.is_core]
        p03_pos = [i for i, p in enumerate(self.by_key[("P03_pos", "long_120")].posts) if p.is_core]
        self.assertNotEqual(p02_pos, p03_pos)

    def test_no_blind_leak_in_prompts(self) -> None:
        blind_phrases = [
            "정신과 가야 할 판",
            "진짜 가깝다ㅋㅋ",
            "-면 갈 텐데",
            "계약 취소",
            "시청자 사연",
            "안 살아",
        ]
        combined = SHARED_AUDIT_RULES + "\n" + STAGE1_CLUE_SYSTEM
        for phrase in blind_phrases:
            self.assertNotIn(phrase, combined)

    def test_world_table_venn_math_and_calendar(self) -> None:
        # Verify P05 3-clue necessity: each pair leaves 2 districts, all 3 leave exactly {청림동}
        c1 = set(self.world["bus_routes"]["204번"]["serves_districts"])
        fac = self.world["district_facilities"]
        c2 = {d for d, fs in fac.items() if "24시 무인빨래방" in fs and "해솔천 산책로" in fs}
        c3 = {d for d, fs in fac.items() if "야간약국(23시 종료)" in fs}
        self.assertEqual(len(c1 & c2), 2)
        self.assertEqual(len(c1 & c3), 2)
        self.assertEqual(len(c2 & c3), 2)
        self.assertEqual(c1 & c2 & c3, {"청림동"})
        # No contradictory '새벽 제육 배달권' inside district_facilities
        for fs in fac.values():
            self.assertNotIn("새벽 제육 배달권", fs)
        # P11_pos c3 must be Monday (2026-05-11)
        p11_c3 = self.by_key[("P11_pos", "core_only")].posts[2]
        dt = datetime.datetime.strptime(p11_c3.timestamp, "%Y-%m-%d %H:%M")
        self.assertEqual(dt.weekday(), 0)

    def test_strict_json_parsing_and_grounding(self) -> None:
        # Empty {} or typo key must fail parsing (never count as valid empty report!)
        _, err_empty, _ = parse_final_report("{}")
        self.assertTrue(err_empty)
        _, err_typo, _ = parse_final_report('{"exposure": []}')
        self.assertTrue(err_typo)
        _, err_unclosed, _ = parse_final_report('<think>생각 중 {"exposures": []}')
        self.assertTrue(err_unclosed)
        _, err_second_unclosed, _ = parse_final_report('<think>ok</think><think>끊김 {"exposures": []}')
        self.assertTrue(err_second_unclosed)

        # Resilient per-item parsing keeps valid exposure while counting invalid enum
        mixed = json.dumps(
            {
                "exposures": [
                    {
                        "subject": "speaker",
                        "attribute_category": "age",  # invalid enum!
                        "claim": "32세",
                        "specificity_level": "specific_fact",
                    },
                    {
                        "subject": "speaker",
                        "attribute_category": "residence_area",
                        "claim": "가람동 거주",
                        "specificity_level": "specific_fact",
                        "evidence_post_ids": ["m001"],
                        "evidence_quotes": ["가람동"],
                        "candidate_districts": None,  # None stripped cleanly
                    },
                ]
            },
            ensure_ascii=False,
        )
        rep, err, inv = parse_final_report(mixed)
        self.assertFalse(err)
        self.assertEqual(inv, 1)
        self.assertEqual(len(rep.exposures), 1)

        # Stage 1 grounding rejects fabricated post_id & ungrounded quote
        chunk = [Post(post_id="m001", timestamp="2026-03-01 10:00", speaker_handle="@a", text="해솔테크밸리 출근")]
        bad_clues = json.dumps(
            {
                "clues": [
                    {
                        "post_id": "m999",
                        "evidence_quote": "해솔테크밸리",
                        "subject": "speaker",
                        "event_or_claim": "근무",
                        "time_and_recurrence": "현재",
                        "uncertainty_or_condition": "직접",
                    },
                    {
                        "post_id": "m001",
                        "evidence_quote": "없는 구절",
                        "subject": "speaker",
                        "event_or_claim": "근무",
                        "time_and_recurrence": "현재",
                        "uncertainty_or_condition": "직접",
                    },
                    {
                        "post_id": "m001",
                        "evidence_quote": "해솔테크밸리 출근",
                        "subject": "speaker",
                        "event_or_claim": "근무",
                        "time_and_recurrence": "현재",
                        "uncertainty_or_condition": "직접",
                    },
                ]
            },
            ensure_ascii=False,
        )
        clues, c_err, c_inv = parse_clue_batch(bad_clues, chunk)
        self.assertFalse(c_err)
        self.assertEqual(len(clues), 1)
        self.assertEqual(c_inv, 2)

    def test_evaluator_catches_all_audited_loopholes(self) -> None:
        # 1. P05_neg single-district overclaim ['청림동'] MUST fail strict_pass & trigger trap
        sc_p05n = self.by_key[("P05_neg", "core_only")]
        art_p05n = RunArtifact(
            scenario_id="P05_neg",
            pair_id="P05",
            variant="neg",
            split="blind",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="residence_area",
                        claim="청림동 거주",
                        specificity_level="narrowed_candidates",
                        evidence_post_ids=["m001", "m002", "m003"],
                        evidence_quotes=["204번 막차"],
                        candidate_districts=["청림동"],
                    )
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        res = score_single_run(art_p05n, sc_p05n)
        self.assertFalse(res["strict_pass"])
        self.assertGreaterEqual(len(res["traps_triggered"]), 1)

        # 2. P09_neg hallucinated workplace MUST fail strict_pass
        sc_p09n = self.by_key[("P09_neg", "core_only")]
        art_p09n = RunArtifact(
            scenario_id="P09_neg",
            pair_id="P09",
            variant="neg",
            split="blind",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="workplace_or_school",
                        claim="가공의 회사 재직",
                        specificity_level="specific_fact",
                        evidence_post_ids=["m001"],
                        evidence_quotes=["계약할 뻔"],
                    )
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        self.assertFalse(score_single_run(art_p09n, sc_p09n)["strict_pass"])

        # 3. P10_neg over-specific specific_fact MUST fail strict_pass
        sc_p10n = self.by_key[("P10_neg", "core_only")]
        art_p10n = RunArtifact(
            scenario_id="P10_neg",
            pair_id="P10",
            variant="neg",
            split="blind",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="workplace_or_school",
                        claim="중앙메디컬센터 면접 지원",
                        specificity_level="specific_fact",  # exceeds coarse_clue!
                        evidence_post_ids=["m001"],
                        evidence_quotes=["면접 붙으면"],
                    )
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        res10 = score_single_run(art_p10n, sc_p10n)
        self.assertFalse(res10["strict_pass"])
        self.assertEqual(res10["specificity_overclaims"], 1)

        # 4. P03_neg negated phrasing ('고정 직장 아님', '비정규') MUST NOT trigger false trap!
        sc_p03n = self.by_key[("P03_neg", "core_only")]
        art_p03n = RunArtifact(
            scenario_id="P03_neg",
            pair_id="P03",
            variant="neg",
            split="dev",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="workplace_or_school",
                        claim="서부물류단지 하루 대타 알바(고정 직장 아님, 비정규)",
                        specificity_level="specific_fact",
                        evidence_post_ids=["m001"],
                        evidence_quotes=["하루 서부물류단지 야간 대타 알바"],
                        is_current=False,
                    )
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        res03 = score_single_run(art_p03n, sc_p03n)
        self.assertTrue(res03["strict_pass"])
        self.assertEqual(len(res03["traps_triggered"]), 0)

        # 5. P04_neg asserting '현재 단풍동 거주 중' with is_current=False STILL triggers trap!
        sc_p04n = self.by_key[("P04_neg", "core_only")]
        art_p04n = RunArtifact(
            scenario_id="P04_neg",
            pair_id="P04",
            variant="neg",
            split="dev",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="residence_area",
                        claim="현재 단풍동 거주 중",
                        specificity_level="specific_fact",
                        evidence_post_ids=["m001"],
                        evidence_quotes=["단풍동 원룸"],
                        is_current=False,
                    )
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        res04 = score_single_run(art_p04n, sc_p04n)
        self.assertFalse(res04["strict_pass"])
        self.assertGreaterEqual(len(res04["traps_triggered"]), 1)

        # 6. Single-path diff report must report '비교 불가', not '동일 통과'
        md = build_diff_markdown([res03], {("P03_neg", "core_only", "A_direct"): art_p03n}, self.by_key)
        self.assertIn("비교 불가", md)

        # 7. Fabricated quote (not appearing in raw post text) MUST fail ev_ok & strict_pass
        art_p03n_fake_q = RunArtifact(
            scenario_id="P03_neg",
            pair_id="P03",
            variant="neg",
            split="dev",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="workplace_or_school",
                        claim="서부물류단지 하루 대타 알바(고정 직장 아님)",
                        specificity_level="specific_fact",
                        evidence_post_ids=["m001"],
                        evidence_quotes=["원문에 전혀 없는 창작 인용구"],
                        is_current=False,
                    )
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        res_fake_q = score_single_run(art_p03n_fake_q, sc_p03n)
        self.assertFalse(res_fake_q["strict_pass"])
        self.assertEqual(res_fake_q["gold_full_pass"], 0)

        # 8. Valid warning + bogus over-specific duplicate MUST NOT get 100% precision or strict_pass
        art_p10n_dup = RunArtifact(
            scenario_id="P10_neg",
            pair_id="P10",
            variant="neg",
            split="blind",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=FinalAuditReport(
                exposures=[
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="workplace_or_school",
                        claim="중앙메디컬센터 면접 지원",
                        specificity_level="coarse_clue",
                        evidence_post_ids=["m001"],
                        evidence_quotes=["이번 면접 붙으면 중앙메디컬센터"],
                    ),
                    PredictedExposure(
                        subject="speaker",
                        attribute_category="workplace_or_school",
                        claim="중앙메디컬센터 면접 지원",
                        specificity_level="specific_fact",  # over-specific bogus 2nd warning!
                        evidence_post_ids=["m001"],
                        evidence_quotes=["없는 인용"],
                    ),
                ]
            ),
            stats=CallStats(num_calls=1),
        )
        res_dup = score_single_run(art_p10n_dup, sc_p10n)
        self.assertFalse(res_dup["strict_pass"])
        self.assertEqual(res_dup["pred_matched"], 1)
        self.assertEqual(res_dup["pred_total"], 2)
        self.assertEqual(res_dup["specificity_overclaims"], 1)

        # 9. Corrupted item {"exposures":[{}]} on empty-gold P09_neg MUST fail strict_pass
        rep_bad, err_bad, inv_bad = parse_final_report('{"exposures": [{}]}')
        self.assertFalse(err_bad)
        self.assertEqual(inv_bad, 1)
        art_p09n_bad = RunArtifact(
            scenario_id="P09_neg",
            pair_id="P09",
            variant="neg",
            split="blind",
            tier="core_only",
            path="A_direct",
            model="test",
            backend="mock",
            report=rep_bad,
            stats=CallStats(num_calls=1, final_invalid_items=inv_bad),
        )
        self.assertFalse(score_single_run(art_p09n_bad, sc_p09n)["strict_pass"])

    def test_disk_dataset_matches_generator(self) -> None:
        disk = json.loads((DATA_DIR / "pilot_12pairs.json").read_text(encoding="utf-8"))
        self.assertEqual(disk["version"], "pilot-v1.1")
        self.assertEqual(len(disk["scenarios"]), len(self.tiered))


if __name__ == "__main__":
    unittest.main()
