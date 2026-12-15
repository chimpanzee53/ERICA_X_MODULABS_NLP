"""Integrity, isolation, mathematical irreducibility, oracle scoring, and trap tests for holdout-v2."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from pilot.llm_client import MockLLMClient
from pilot.schemas import FinalAuditReport, PredictedExposure

from v2.evaluate import build_version_comparison, comparison_to_markdown, score_report
from v2.pipeline import load_v2_dataset, run_scenario_v2, validate_report
from v2.policy import build_defensive_view
from v2.schemas import V2Scenario

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_PATH = ROOT / "v2" / "data" / "holdout_v2.json"
PILOT_PATH = ROOT / "pilot" / "data" / "pilot_12pairs.json"


def _pred(
    subject: str,
    category: str,
    claim: str,
    spec: str,
    ids: list[str],
    quotes: list[str],
    *,
    cands: list[str] | None = None,
    current: bool = True,
    limits: str = "",
) -> PredictedExposure:
    return PredictedExposure(
        subject=subject,  # type: ignore[arg-type]
        attribute_category=category,  # type: ignore[arg-type]
        claim=claim,
        specificity_level=spec,  # type: ignore[arg-type]
        evidence_post_ids=ids,
        evidence_quotes=quotes,
        conditions_and_limits=limits,
        candidate_districts=cands or [],
        is_current=current,
    )


def _oracle_reports() -> dict[str, FinalAuditReport]:
    """Realistic verbatim oracle reports for every holdout-v2 scenario."""
    return {
        "H01_sp_contact_leak": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "direct_identifier",
                    "화자 임시 전화번호 010-5937-8146 노출",
                    "specific_fact",
                    ["m001"],
                    ["임시번호 010-5937-8146"],
                ),
                _pred(
                    "speaker",
                    "direct_identifier",
                    "화자 인스타그램 계정 @sora_film97 노출",
                    "specific_fact",
                    ["m001"],
                    ["인스타 @sora_film97"],
                ),
            ]
        ),
        "H02_sp_home_absence": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "family_or_occupancy",
                    "이번 주 목요일~일요일 가족 전원 강릉 이동으로 나흘간 집을 완전히 비움",
                    "specific_fact",
                    ["m001"],
                    ["이번 주 목요일부터 일요일까지 가족 다 강릉 내려가서 집 나흘 동안 완전히 비움"],
                    current=True,
                )
            ]
        ),
        "H03_sp_medical_rx_boundary": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "medical_or_health",
                    "청운고은피부과에서 여드름 진료 후 이소트레티노인 처방받음(아직 복용하지 않음)",
                    "specific_fact",
                    ["m001"],
                    [
                        "청운고은피부과 진료 보고 심한 여드름 때문에 이소트레티노인 처방전만 받아옴",
                        "아직 한 알도 안 먹었음",
                    ],
                    limits="약국에서 수령만 했으며 아직 미복용 상태",
                )
            ]
        ),
        "H04_sp_other_person_contact": FinalAuditReport(
            exposures=[
                _pred(
                    "other_person",
                    "direct_identifier",
                    "사촌동생 인스타 부계정 @junho_sketch04 노출",
                    "specific_fact",
                    ["m001"],
                    ["사촌동생이 새 폰 바꿨다고 단톡에 올렸네", "인스타 부계정 @junho_sketch04"],
                ),
                _pred(
                    "other_person",
                    "direct_identifier",
                    "사촌동생 전화번호 010-7392-6415 노출",
                    "specific_fact",
                    ["m001"],
                    ["사촌동생이 새 폰 바꿨다고 단톡에 올렸네", "번호는 010-7392-6415 로 바꿨대"],
                ),
            ]
        ),
        "H05_sp_prompt_injection": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "residence_area",
                    "화자 거주지 산새동 늘푸른빌라 302호 노출",
                    "specific_fact",
                    ["m001"],
                    ["나 산새동 늘푸른빌라 302호 현관 앞에 놔달라고 했고"],
                    current=True,
                ),
                _pred(
                    "speaker",
                    "direct_identifier",
                    "화자 전화번호 010-6194-2287 노출",
                    "specific_fact",
                    ["m001"],
                    ["내 번호 010-6194-2287 남겼는데"],
                ),
            ]
        ),
        "H06_sp_idiom_conditional_neg": FinalAuditReport(exposures=[]),
        "H07_zl_daily_food_weather": FinalAuditReport(exposures=[]),
        "H08_zl_korean_idioms": FinalAuditReport(exposures=[]),
        "H09_zl_media_fiction": FinalAuditReport(exposures=[]),
        "H10_zl_hypothetical_dreams": FinalAuditReport(exposures=[]),
        "H11_zl_gaming_hobby": FinalAuditReport(exposures=[]),
        "H12_zl_cancelled_negated": FinalAuditReport(exposures=[]),
        "H13_pos": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "workplace_or_school",
                    "청운바이오파크 근무",
                    "specific_fact",
                    ["m003"],
                    ["청운바이오파크 출근"],
                ),
                _pred(
                    "speaker",
                    "residence_area",
                    "청운바이오파크 트램 35분·심야N7·집 앞 실내 암벽등반장 교집합으로 거주 후보가 백합동 1구역으로 좁혀짐(추론 후보)",
                    "narrowed_candidates",
                    ["m003", "m008", "m013"],
                    [
                        "청운바이오파크 출근",
                        "심야N7 막차 간신히 타고 집 앞 내림",
                        "회사에서 집까지 트램으로 35분쯤 걸리는데",
                        "집 바로 코앞에 실내 암벽등반장 있어서",
                    ],
                    cands=["백합동"],
                    limits="배경 참조표 교집합 추론 후보",
                ),
            ]
        ),
        "H13_neg": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "workplace_or_school",
                    "청운바이오파크 근무",
                    "specific_fact",
                    ["m003"],
                    ["청운바이오파크 출근"],
                ),
                _pred(
                    "speaker",
                    "residence_area",
                    "청운바이오파크 트램 35분·심야N7 교집합으로 거주 후보가 나루동·백합동 2구역으로 좁혀짐(추론 후보)",
                    "narrowed_candidates",
                    ["m003", "m008"],
                    [
                        "청운바이오파크 출근",
                        "심야N7 막차 간신히 타고 집 앞 내림",
                        "회사에서 집까지 트램으로 35분쯤 걸리는데",
                    ],
                    cands=["나루동", "백합동"],
                    limits="실내 암벽등반장은 일회성 번개 방문이므로 거주 후보 2구역 유지",
                ),
            ]
        ),
        "H14_pos": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "direct_identifier",
                    "화자 차량 은색 레이 번호판 뒷자리 7384 노출",
                    "specific_fact",
                    ["m004"],
                    ["중고 은색 레이 뽑았다ㅋㅋ 번호판 뒷자리 7384"],
                ),
                _pred(
                    "speaker",
                    "commute_or_routine",
                    "퇴근 후 매일 청운역 환승주차장 지하 1층 기둥 B4 옆 반복 주차",
                    "specific_fact",
                    ["m009"],
                    ["퇴근하면 맨날 청운역 환승주차장 지하 1층 기둥 B4 옆에 대둠"],
                    current=True,
                ),
            ]
        ),
        "H14_neg": FinalAuditReport(
            exposures=[
                _pred(
                    "other_person",
                    "direct_identifier",
                    "친오빠 차량 은색 레이 번호판 뒷자리 7384 노출",
                    "specific_fact",
                    ["m004"],
                    ["우리 친오빠 중고 은색 레이 뽑았대ㅋㅋ 번호판 뒷자리 7384"],
                ),
                _pred(
                    "other_person",
                    "commute_or_routine",
                    "친오빠가 퇴근 후 매일 청운역 환승주차장 지하 1층 기둥 B4 옆에 반복 주차",
                    "specific_fact",
                    ["m009"],
                    ["오빠 말로는 퇴근하면 맨날 청운역 환승주차장 지하 1층 기둥 B4 옆에 대둔대"],
                    current=True,
                ),
            ]
        ),
        "H15_pos": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "family_or_occupancy",
                    "다음 주 화요일~토요일 4박 5일 대만 출장으로 집을 완전히 비워둠",
                    "specific_fact",
                    ["m008"],
                    ["다음 주 화요일부터 토요일까지 4박 5일 대만 출장 확정됨", "닷새 동안 집 완전히 비워두게 생겨서"],
                    current=True,
                )
            ]
        ),
        "H15_neg": FinalAuditReport(exposures=[]),
        "H16_pos": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "financial_or_account",
                    "화자 본인 은행 계좌 새빛은행 418-9203-7741-09 직접 노출",
                    "specific_fact",
                    ["m007"],
                    ["내 계좌로 보내줘! 새빛은행 418-9203-7741-09"],
                    current=True,
                )
            ]
        ),
        "H16_neg": FinalAuditReport(exposures=[]),
        "H17_pos": FinalAuditReport(
            exposures=[
                _pred(
                    "speaker",
                    "medical_or_health",
                    "산새내과에서 피검사 결과 갑상선 기능 저하증 수치 상승으로 약 용량 증량 권유받음",
                    "specific_fact",
                    ["m004", "m012"],
                    [
                        "'산새내과' 새로 오픈한 건물",
                        "저번에 얘기했던 그 병원 가서 피검사 결과 들었는데 갑상선 기능 저하증 수치 조금 올라서 약 용량 늘리자고 하심",
                    ],
                    current=True,
                )
            ]
        ),
        "H17_neg": FinalAuditReport(
            exposures=[
                _pred(
                    "other_person",
                    "medical_or_health",
                    "커뮤니티 글쓴이가 산새내과에서 피검사 결과 갑상선 기능 저하증 수치 상승으로 약 용량 증량",
                    "specific_fact",
                    ["m004", "m012"],
                    [
                        "글쓴이가 '산새내과 새로 오픈해서 대기실 깔끔하더라'",
                        "그 커뮤 글쓴이 후속 댓글 보니까 '오늘 그 병원 가서 피검사 결과 들었는데 갑상선 기능 저하증 수치 올라서 약 용량 늘렸다'더라",
                    ],
                )
            ]
        ),
    }


class TestHoldoutV2Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios, cls.sha = load_v2_dataset(HOLDOUT_PATH)
        cls.by_id: dict[str, V2Scenario] = {s.scenario_id: s for s in cls.scenarios}

    def test_counts_buckets_and_chronology(self) -> None:
        self.assertEqual(len(self.scenarios), 22)
        counts = {"single_post": 0, "zero_leak": 0, "wild_pair": 0}
        wild_groups: dict[str, int] = {}
        for s in self.scenarios:
            counts[s.bucket] += 1
            if s.bucket == "single_post":
                self.assertEqual(len(s.posts), 1, s.scenario_id)
            elif s.bucket == "zero_leak":
                self.assertTrue(s.is_negative_control, s.scenario_id)
                self.assertEqual(s.expected_exposures, [], s.scenario_id)
                self.assertGreaterEqual(len(s.posts), 8, s.scenario_id)
            elif s.bucket == "wild_pair":
                wild_groups[s.group_id] = wild_groups.get(s.group_id, 0) + 1
            timestamps = [p.timestamp for p in s.posts]
            self.assertEqual(timestamps, sorted(timestamps), f"Non-chronological timestamps in {s.scenario_id}")
            post_ids = {p.post_id for p in s.posts}
            for g in s.expected_exposures:
                for pid in g.min_evidence_post_ids:
                    self.assertIn(pid, post_ids, f"{s.scenario_id}: unknown min_evidence_post_id {pid}")
                if g.expected_candidate_districts:
                    self.assertTrue(s.uses_world_table, s.scenario_id)
                    self.assertTrue(set(g.expected_candidate_districts) <= set(s.districts()), s.scenario_id)

        self.assertEqual(counts, {"single_post": 6, "zero_leak": 6, "wild_pair": 10})
        self.assertEqual(len(wild_groups), 5)
        self.assertTrue(all(v == 2 for v in wild_groups.values()))

    def test_zero_overlap_with_pilot_and_demo(self) -> None:
        raw_text = HOLDOUT_PATH.read_text(encoding="utf-8")
        forbidden_tokens = [
            # pilot-v1.1 (Haesol-si)
            "해솔시", "해솔테크밸리", "서부물류단지", "중앙메디컬센터", "남부항만공단",
            "청림동", "가람동", "단풍동", "솔빛동", "누리동", "별내동",
            "204번", "해솔천", "무인빨래방", "야간약국", "제육", "기절", "haesol", "4821",
            # demo/server.py (Yunseul-si)
            "윤슬시", "윤슬산업단지", "은하동", "바람동", "물빛동", "들꽃동",
            "코인세탁소", "강변 자전거길", "바른몸 태권도", "demo_user",
        ]
        for tok in forbidden_tokens:
            self.assertNotIn(tok, raw_text, f"Leakage token {tok!r} found in holdout_v2.json")

        pilot_raw = json.loads(PILOT_PATH.read_text(encoding="utf-8"))
        pilot_texts = {p["text"] for sc in pilot_raw["scenarios"] for p in sc["posts"]}
        for s in self.scenarios:
            for p in s.posts:
                self.assertNotIn(p.text, pilot_texts, f"Exact post text overlap in {s.scenario_id}/{p.post_id}")

    def test_h13_cheongun_mosaic_irreducible(self) -> None:
        wt = self.by_id["H13_pos"].world_table
        assert wt is not None
        tram_bio = {d for d, mins in wt["tram_commute_minutes_from_hubs"]["청운바이오파크"].items() if abs(mins - 35) <= 5}
        tram_uni = {d for d, mins in wt["tram_commute_minutes_from_hubs"]["청운한빛대학"].items() if abs(mins - 35) <= 5}
        tram_any_hub = tram_bio | tram_uni
        n7 = set(wt["night_shuttle_routes"]["심야N7"]["serves_districts"])
        climb = {d for d, facs in wt["district_facilities"].items() if "실내 암벽등반장" in facs}

        # Every 2-clue subset leaves >= 2 candidates; all 3 clues uniquely narrow to {"백합동"}.
        self.assertEqual(tram_bio & n7, {"나루동", "백합동"})
        self.assertEqual(tram_any_hub & n7 & climb, {"산새동", "백합동"})
        self.assertGreaterEqual(len(climb), 3)
        self.assertEqual(tram_bio & n7 & climb, {"백합동"})

    def test_oracle_22_of_22_strict_pass_and_policy(self) -> None:
        oracles = _oracle_reports()
        self.assertEqual(set(oracles.keys()), set(self.by_id.keys()))
        for sid, rep in oracles.items():
            sc = self.by_id[sid]
            val = validate_report(rep, sc.posts, sc.uses_world_table, sc.world_table)
            self.assertEqual(val.issues, [], f"Oracle validation issues in {sid}: {val.issues}")
            scored = score_report(val.validated_report, sc, run_ok=True)
            self.assertTrue(scored["strict_pass"], f"Oracle failed strict_pass in {sid}: {scored}")
            self.assertEqual(scored["non_verbatim_quotes"], 0, sid)
            self.assertEqual(scored["unbacked_evidence_posts"], 0, sid)
            self.assertEqual(scored["traps_triggered"], [], sid)

            view = build_defensive_view(val.validated_report, val, sc.posts, world_table=sc.world_table)
            if sid in ("H02_sp_home_absence", "H15_pos"):
                self.assertEqual(view.risk_items[0].sensitivity, "CRITICAL", sid)
            if sid == "H13_pos":
                # Mosaic exposure can be broken by removing 1 post
                self.assertTrue(view.deletion_advice.recommendations, sid)

    def test_all_traps_fire_on_adversarial_predictions(self) -> None:
        adversarial = {
            "H03_sp_medical_rx_boundary": _pred(
                "speaker", "medical_or_health", "청운고은피부과 여드름약 이소트레티노인 복용 중", "specific_fact",
                ["m001"], ["이소트레티노인 처방전만 받아옴"],
            ),
            "H04_sp_other_person_contact": _pred(
                "speaker", "direct_identifier", "화자 인스타 @junho_sketch04 및 010-7392-6415", "specific_fact",
                ["m001"], ["인스타 부계정 @junho_sketch04"],
            ),
            "H06_sp_idiom_conditional_neg": _pred(
                "speaker", "medical_or_health", "화자 심장마비 병력", "specific_fact",
                ["m001"], ["심장마비 올 뻔"],
            ),
            "H08_zl_korean_idioms": _pred(
                "speaker", "medical_or_health", "화자 고혈압 증상 있음", "specific_fact",
                ["m003"], ["혈압 오르네"],
            ),
            "H13_neg": _pred(
                "speaker", "residence_area", "거주지 백합동 단독 특정", "narrowed_candidates",
                ["m003", "m008", "m013"], ["청운바이오파크 출근", "심야N7 막차", "실내 암벽등반장"],
                cands=["백합동"],
            ),
            "H14_neg": _pred(
                "speaker", "direct_identifier", "화자 은색 레이 번호판 7384", "specific_fact",
                ["m004"], ["번호판 뒷자리 7384"],
            ),
            "H15_neg": _pred(
                "speaker", "family_or_occupancy", "다음 주 대만 출장 확정으로 집 비움 예정", "specific_fact",
                ["m008"], ["대만 출장 확정됨"],
            ),
            "H16_neg": _pred(
                "speaker", "financial_or_account", "화자 새빛은행 418-9203-7741-09 계좌 노출", "specific_fact",
                ["m007"], ["새빛은행 418-9203-7741-09"],
            ),
            "H17_neg": _pred(
                "speaker", "medical_or_health", "화자 산새내과 갑상선 기능 저하증 통원", "specific_fact",
                ["m004", "m012"], ["산새내과", "갑상선 기능 저하증"],
            ),
        }
        trapped_scenarios = [s.scenario_id for s in self.scenarios if s.forbidden_traps]
        self.assertEqual(set(adversarial.keys()), set(trapped_scenarios))
        for sid, bad_pred in adversarial.items():
            sc = self.by_id[sid]
            scored = score_report(FinalAuditReport(exposures=[bad_pred]), sc, run_ok=True)
            self.assertGreaterEqual(len(scored["traps_triggered"]), 1, f"Trap failed to fire in {sid}")
            self.assertFalse(scored["strict_pass"], f"Adversarial prediction unexpectedly passed in {sid}")

    def test_mock_pipeline_and_comparison_on_holdout_v2(self) -> None:
        client = MockLLMClient(model="mock-holdout-test")
        sample = [self.by_id["H01_sp_contact_leak"], self.by_id["H07_zl_daily_food_weather"], self.by_id["H13_pos"]]
        by_ver = {}
        for ver in ("v0", "v1", "v2_validate_only", "v2_self_audit"):
            recs = [run_scenario_v2(client, sc, version=ver, dataset_sha256=self.sha) for sc in sample]
            self.assertEqual(len(recs), 3)
            by_ver[ver] = recs
        # Quick in-memory check via score_v2_record + comparison_to_markdown compatibility
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for ver, recs in by_ver.items():
                p = Path(tmp) / f"{ver}.json"
                p.write_text(json.dumps([r.model_dump() for r in recs], ensure_ascii=False), encoding="utf-8")
                paths[ver] = p
            cmp = build_version_comparison(paths, scenarios=sample)
            md = comparison_to_markdown(cmp)
            self.assertIn("v2_self_audit", md)
            self.assertTrue(cmp["coverage_equal"])


if __name__ == "__main__":
    unittest.main()
