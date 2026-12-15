import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx
from pilot.llm_client import LLMResponse
from v2.prompts import timeline_boundary

from phase1.contracts import check_anchors, parse_response, v2_anchors
from phase1.pack_a5000 import build_archive
from phase1.patterns import _kind, _model_ids, find_candidates, flag_disagreements, normalize_number
from phase1.prompts import build_anchored, build_direct, build_target_directive
from phase1.records import (ARMS, B0, F0, L1, V2, Anchor, ArmRun, Atom, EvalWindow, Utterance,
                            digest, encode, load_windows, slice_prefix, to_posts, to_v2_scenario)
from phase1.run import CodexCLIClient, MockPhase1Client, main, read_runs, run_arm, run_frontier, write_runs
from phase1.score import (check_coverage, compare_arms, export_blind_pool, markdown, match_atoms,
                          project_atoms, score_windows)

HERE = Path(__file__).resolve().parents[1]
PLAN = HERE.parent / "docs/20261214_phase1_plan"
DATA = PLAN / "eval_schema_and_examples.json"
CANDIDATES = PLAN / "kdpii_p01_candidates_25.jsonl"


def run_mock(windows, arm=L1, mode="echo_gold", sha=""):
    return run_arm(arm, windows, MockPhase1Client(mode), sha)


class Harness(unittest.TestCase):
    def setUp(self):
        self.ws, self.sha = load_windows(DATA)
        self.call, self.sns, self.live = self.ws
        self.zeros = [slice_prefix(w, w.zero_leak_prefix.cutoff_id) for w in self.ws if w.zero_leak_prefix]

    def temp(self):
        folder = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_datasets_round_trip(self):
        candidates, sha = load_windows(CANDIDATES)
        self.assertEqual((3, 25, 64), (len(self.ws), len(candidates), len(sha)))
        for w in candidates + self.ws:
            self.assertEqual(w, EvalWindow.from_json(w.to_json()))
        for a in ARMS:
            for r in run_mock(self.ws, a):
                self.assertEqual(r, ArmRun.from_json(r.to_json()))

    def test_schema_strict_nested(self):
        for change in (
            lambda d: d.pop("cutoff_id"),
            lambda d: d.update(extra=True),
            lambda d: d.update(domain="bad"),
            lambda d: d.update(window="long"),
            lambda d: d.update(cutoff_id="u1"),
            lambda d: d.update(other_refs={}),
            lambda d: d["utterances"].insert(0, d["utterances"][0]),
            lambda d: d["utterances"][0].update(speaker_id="not valid"),
            lambda d: d["gold"][0].update(value_axes=["bad"]),
            lambda d: d["gold"][0].update(modalities=["reported", "reported"]),
            lambda d: d["gold"][0].update(validity="past"),
            lambda d: d["gold"][0].update(frequency="never"),
            lambda d: d["gold"][0].update(subject_ref="B"),
            lambda d: d["gold"][0]["evidence_quotes"][0].update(quote="없는 인용"),
            lambda d: d["excluded"][0]["evidence_quotes"][0].update(utterance_id="unknown"),
        ):
            row = self.call.to_dict()
            change(row)
            with self.assertRaises(ValueError):
                EvalWindow.from_dict(row)

    def test_duplicate_record_and_utf8_jsonl(self):
        path = self.temp() / "한국어.jsonl"
        line = self.call.to_json() + "\n"
        path.write_text(line, encoding="utf-8-sig")
        self.assertEqual(load_windows(path), ([self.call], digest(path.read_bytes())))
        path.write_text(line * 2, encoding="utf-8")
        with self.assertRaises(ValueError):
            load_windows(path)

    def test_future_cutoff(self):
        prefix = self.zeros[0]
        self.assertEqual((1, [], {}, [], None), (len(prefix.utterances), prefix.gold, prefix.other_refs,
                                                  prefix.excluded, prefix.zero_leak_prefix))
        for arm in ARMS:
            client = MockPhase1Client()
            run_arm(arm, [prefix], client)
            prompt = client.calls[0][1]
            self.assertNotIn(self.sns.utterances[1].text, prompt)
            self.assertNotIn(self.sns.record_id, prompt)
        with self.assertRaises(ValueError):
            slice_prefix(prefix, "u2")
        with self.assertRaises(ValueError):
            to_posts(replace(self.call, cutoff_id="u1"))

    def test_legacy_adapter(self):
        s = to_v2_scenario(self.call)
        self.assertEqual(s.posts, to_posts(self.call))
        self.assertEqual((self.call.record_id, "demo", None, False, [], []),
                         (s.scenario_id, s.bucket, s.world_table, s.uses_world_table,
                          s.expected_exposures, s.forbidden_traps))

    def test_four_arm_mock_e2e(self):
        data = {}
        for arm in ARMS:
            client = MockPhase1Client()
            data[arm] = run_arm(arm, self.ws, client, self.sha)
            self.assertEqual(len(client.calls), 3)
            for (system, user, opts), w in zip(client.calls, self.ws):
                self.assertEqual((system+user).count(build_target_directive(w)), 1)
                self.assertIn(timeline_boundary(to_posts(w)), user)
                self.assertEqual((opts["temperature"], opts["max_tokens"]), (0, 4096))
                if arm != V2:
                    self.assertEqual((system, user), (build_direct if arm == B0 else build_anchored)(w))
        report = compare_arms(self.ws, data, self.sha)
        for arm in ARMS:
            s = report["arms"][arm]
            self.assertEqual([s[k] for k in "MDGE"], [10]*4)
            self.assertEqual(s["cost"]["num_calls"], 3)
            self.assertEqual([s["by_domain"][w.domain]["M"] for w in self.ws], [5, 3, 2])
            self.assertEqual(s["by_axis"]["additional"]["R"], 1)
            self.assertEqual(report["common_completed"][arm]["M"], 10)
        self.assertEqual(len(report["comparisons"]), 3)
        self.assertEqual(export_blind_pool(self.ws, data), [])

    def test_frozen_four_arm_mock(self):
        frozen = HERE / "frozen.jsonl"
        annotated = HERE / "kdpii_p01_annotated_25.jsonl"
        if annotated.exists():  # Only the frozen copy is deployed.
            self.assertEqual(frozen.read_bytes(), annotated.read_bytes())
        windows, sha = load_windows(frozen)
        self.assertEqual((len(windows), sum(len(w.gold) for w in windows),
                          sum(len(w.excluded) for w in windows), sum(not w.gold for w in windows)),
                         (25, 72, 50, 6))
        for w in windows:
            texts = {u.utterance_id: u.text for u in w.utterances}
            for item in w.gold + w.excluded:
                for anchor in item.evidence_quotes:
                    self.assertTrue(anchor.quote)
                    self.assertIn(anchor.quote, texts[anchor.utterance_id])
        runs = {}
        out = self.temp()
        for arm in ARMS:
            path = out / (arm + ".jsonl")
            write_runs(path, run_mock(windows, arm, sha=sha))
            runs[arm] = read_runs(path)
        report = compare_arms(windows, runs, sha)
        for arm in ARMS:
            stats = report["arms"][arm]
            self.assertEqual([stats[k] for k in "MDGE"], [72] * 4, arm)
            self.assertEqual((stats["completed"], stats["FP0_numerator"], stats["FP0_denominator"]),
                             (25, 0, 6), arm)

    def test_current_missing_vs_explicit(self):
        runs = run_mock(self.ws, V2)
        r = runs[0]
        self.assertTrue(r.metadata["v2_run_ok"])
        self.assertEqual(r.first_pass_status, "ok")
        self.assertEqual(r.is_current[0], {"explicit": True, "value": True})
        self.assertEqual(r.is_current[2], {"explicit": False, "value": None})
        self.assertTrue(r.final_report["exposures"][2]["is_current"])
        self.assertIs(runs[1].is_current[2]["value"], False)

    def test_unordered_ids_and_ambiguity(self):
        item = dict(evidence_post_ids=["u9", "u1"], evidence_quotes=["내 동생", "우리 언니 번호야"])
        self.assertEqual([a.utterance_id for a in v2_anchors(item, self.call)], ["", "u9"])

    def test_broken_quote(self):
        for arm in ARMS:
            s = score_windows(self.ws, run_mock(self.ws, arm, "broken_quote"))
            self.assertEqual([s[k] for k in "MDGE"], [10, 10, 10, 9])
            self.assertEqual(s["errors"]["evidence"], 1)

    def test_zero_prefixes(self):
        runs = run_mock(self.zeros, mode="empty")
        s = score_windows(self.zeros, runs)
        self.assertEqual([s[k] for k in ("FP0_numerator", "FP0_denominator", "FP0", "P")], [0, 2, 0, None])
        runs[0] = run_mock(self.zeros, mode="truncated")[0]
        s = score_windows(self.zeros, runs)
        self.assertEqual((s["FP0_denominator"], s["failed_zero_leak_count"]), (1, 1))

    def test_failures_keep_gold(self):
        for a in ARMS:
            runs = run_mock(self.ws, a, "truncated")
            self.assertTrue(all(not r.run_ok and r.failure_reason == "truncated" for r in runs))
            s = score_windows(self.ws, runs)
            self.assertEqual((s["G"], s["R"], s["positive_empty"]), (10, 0, 0))
        good = run_mock(self.ws, B0)
        report = compare_arms(self.ws, {B0: good, L1: run_mock(self.ws, mode="truncated")})
        self.assertEqual(report["common_completed"][B0]["windows"], 0)
        self.assertFalse(report["frontier_gap_available"])

    def test_prompt_utterance_id(self):
        for build in (build_direct, build_anchored):
            with self.subTest(build=build.__name__):
                system, user = build(self.call)
                uid = self.call.utterances[0].utterance_id
                self.assertIn(f"{timeline_boundary(to_posts(self.call))}:POST {uid} |", user)
                self.assertIn("utterance_id에는 경계 태그의 TL-<hash>:POST <ID>", system)
                self.assertIn("<ID>만 원문 그대로", system)
                self.assertIn("접두어", system)
                self.assertIn("추가하거나 생략하지", system)
                self.assertIn('"utterance_id":"<ID>"', system)

    def test_prompt_other_refs_strings(self):
        system, _ = build_anchored(self.call)
        self.assertRegex(system, r"other_refs.*짧은 문자열 1개.*중첩 JSON 객체")
        example, _ = json.JSONDecoder().raw_decode(system[system.rindex('{"other_refs"'):])
        self.assertTrue(example["atoms"])
        self.assertIn("other_1", example["other_refs"])
        for value in example["other_refs"].values():
            self.assertIsInstance(value, str)
            self.assertTrue(value.strip())

    def test_invalid_contracts(self):
        atom = self.sns.gold[0].generation()
        for arm in [L1, F0]:
            for bad in (dict(validity="yesterday"), dict(subject_ref="B"), dict(id="x"),
                        dict(modalities=[]), dict(relation="other_7"), dict(evidence_quotes=[])):
                r = parse_response(arm, encode(dict(other_refs={}, atoms=[atom, dict(atom, **bad)])),
                                   "stop", self.sns)
                self.assertEqual((r.run_ok, r.failure_reason), (False, "invalid_item"))
                self.assertFalse(project_atoms(r))
        for text in ("garbage", "[]", "{}", '{"items":[{}]}', '{"items":null}'):
            self.assertFalse(parse_response(B0, text, "stop", self.sns).run_ok)
        self.assertTrue(parse_response(B0, '<think>hi</think>{"items":[]}',
                                       "stop", self.sns).run_ok)

    def test_bad_anchor_is_not_execution_failure(self):
        a = self.sns.gold[0].generation()
        a["evidence_quotes"][0].update(utterance_id="missing")
        r = parse_response(L1, encode(dict(other_refs={}, atoms=[a])), "stop", self.sns)
        self.assertTrue(r.run_ok)
        self.assertFalse(r.anchor_checks[0]["anchors"][0]["is_exact"])
        check = check_anchors([Anchor("u1", "내동생")], self.call)[0]
        self.assertFalse(check["is_exact"])
        self.assertEqual(check["count"], 1)

    def test_one_to_one_alternatives(self):
        a = self.sns.gold[0]
        bad = replace(a, id="a", evidence_quotes=[Anchor("u2", "없는 인용")])
        matches = match_atoms([bad, a], [a, replace(a, id="zzz")], self.sns)
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["evidence_ok"])
        self.assertEqual(matches[0]["pred_id"], a.id)
        runs = run_mock(self.ws)
        runs[0].atoms *= 2
        self.assertEqual(score_windows(self.ws, runs)["D"], 10)

    def test_normalization_scope(self):
        a = self.call.gold[2]
        self.assertTrue(match_atoms([replace(a, value="4821")], [a], self.call))
        for g, value, w in [(self.sns.gold[2], "강남역 근처", self.sns),
                            (self.live.gold[0], "편도 120분", self.live)]:
            self.assertFalse(match_atoms([replace(g, value=value)], [g], w))
        self.assertFalse(match_atoms([replace(a, modalities=["asserted"])], [a], self.call))

    def test_vehicle_letter_preserved(self):
        for letter, digit in (("오", "5"), ("이", "2"), ("일", "1"), ("가", None)):
            with self.subTest(letter=letter):
                raw = f"03 {letter} 2681"
                plate = f"03{letter}2681"
                atom = replace(self.call.gold[2], relation="차량번호", value=raw)
                self.assertEqual(normalize_number(raw), plate)
                self.assertEqual(list(_model_ids(atom)), [("vehicle", plate)])
                w = replace(self.call, utterances=[Utterance("t", "A", "unknown", "차량번호 " + raw)], cutoff_id="t")
                candidate, = find_candidates(w)
                self.assertEqual((candidate["kind"], candidate["quote"], candidate["normalized"]),
                                 ("vehicle", raw, plate))
                self.assertTrue(match_atoms([replace(atom, value=plate)], [atom], self.call))
                if digit:
                    self.assertFalse(match_atoms([replace(atom, value=f"03{digit}2681")], [atom], self.call))
        for relation in ("차량번호", "자동차", "차번"):
            atom = replace(self.call.gold[2], relation=relation, value="03-오-2681")
            self.assertEqual(list(_model_ids(atom)), [("vehicle", "03오2681")])
            self.assertTrue(match_atoms([replace(atom, value="03오2681")], [atom], self.call))
        atom = replace(self.call.gold[2], relation="번호", value="서울 03\t오 2681")
        self.assertEqual(list(_model_ids(atom)), [("vehicle", "서울03오2681")])
        self.assertTrue(match_atoms([replace(atom, value="서울03오2681")], [atom], self.call))
        price = replace(atom, relation="차량 가격", value="3.5억 원")
        self.assertFalse(match_atoms([replace(price, value="35억원")], [price], self.call))

    def test_date_units_and_phone_partials(self):
        def partials(text):
            w = replace(self.call, utterances=[Utterance("t", "A", "unknown", text)], cutoff_id="t")
            return [(c["quote"], c["normalized"]) for c in find_candidates(w) if c["kind"] == "phone_partial"]

        for text in ("21일이", "24일이", "3월 21일이", "전화 3월 21일 12시 30분"):
            self.assertEqual(partials(text), [], text)
        for unit in ("일", "일이", "월", "시", "분", "살", "세", "명", "개", "원", "층", "호"):
            self.assertEqual(partials("전화 12" + unit), [], unit)
        for text, quote, number in (("사팔이일", "사팔이일", "4821"), ("뒷자리 4821", "4821", "4821"),
                                    ("010-1234", "010-1234", "0101234"), ("010 일이삼사", "010 일이삼사", "0101234"),
                                    ("21일이 사팔이일", "사팔이일", "4821")):
            self.assertEqual(partials(text), [(quote, number)], text)

    def test_specific_number_labels(self):
        for label, kind in (("카드번호", "card"), ("외국인등록번호", "foreigner"),
                            ("주민등록번호", "resident"), ("운전면허번호", "license"),
                            ("계좌번호", "account"), ("차량번호", "vehicle")):
            self.assertEqual(_kind(label), kind, label)
            self.assertEqual(_kind(label.replace("번호", " 번호")), kind, label)
            self.assertEqual(_kind(label + " 말고 전화번호"), "phone")
        self.assertEqual(_kind("번호"), "phone")

    def test_b1_positions_and_kinds(self):
        text = ("내 전화번호 공일공-이삼사오-육칠팔구, 뒤에 사 팔…이 일. 메일 test@example.org "
                "계정 @tester 링크 https://example.org/id 차량 123가4567 "
                "주민번호 000101-1234567, 외국인등록번호 000101-5234567, 운전면허 11-12-123456-78, "
                "계좌 123-456-123456, 카드 1234-5678-9012-3456")
        w = replace(self.sns, utterances=[Utterance("t", "A", "unknown", text)], cutoff_id="t")
        cs = find_candidates(w)
        for c in cs:
            self.assertEqual(c["quote"], text[c["start"]:c["end"]])
        self.assertEqual({c["kind"] for c in cs},
                         set("phone phone_partial email handle url vehicle resident foreigner license account card".split()))
        self.assertIn("4821", {c["normalized"] for c in cs})

    def test_b1_read_only_and_attribution(self):
        runs = run_mock(self.ws)
        saved = copy.deepcopy(runs)
        before = score_windows(self.ws, runs)
        diag = flag_disagreements(runs[0], self.call)
        self.assertEqual(runs, saved)
        self.assertEqual(diag["source_output_sha256"], digest(runs[0].raw_text))
        self.assertIn("matched", diag["counts"])
        self.assertEqual(before, score_windows(self.ws, [replace(r, diagnostics=None) for r in runs]))
        a = runs[0].atoms[2]
        a.evidence_quotes = [Anchor("u3", "사팔이일")]
        flags = flag_disagreements(runs[0], self.call)["counts"]
        self.assertIn("attribution_conflict", flags)
        self.assertIn("pattern_only", flags)
        a.value = "1234"
        self.assertIn("model_only", flag_disagreements(runs[0], self.call)["counts"])

    def test_coverage_abort(self):
        runs = run_mock(self.ws, sha=self.sha)
        for bad in (runs[:-1], [runs[0]]*3, [replace(runs[0], input_sha256="a"*64), *runs[1:]],
                    [replace(runs[0], raw_text="{}"), *runs[1:]], [replace(runs[0], cutoff_id="u1"), *runs[1:]]):
            with self.assertRaises(ValueError):
                check_coverage(self.ws, {L1: bad}, self.sha)
        with self.assertRaises(ValueError):
            compare_arms(self.ws, {L1: runs}, "b"*64)

    def test_damaged_file(self):
        path = self.temp() / "runs.jsonl"
        runs = run_mock(self.ws)
        write_runs(path, runs)
        self.assertEqual(read_runs(path), runs)
        path.write_text(path.read_text("utf8").replace("사팔이일", "1234"), encoding="utf8")
        with self.assertRaises(ValueError):
            read_runs(path)

    def test_api_key_never_persisted(self):
        key = "OFFLINE-SECRET-123"
        with patch.dict(os.environ, {"TEST_KEY": key}), patch("phase1.run.build_client") as build:
            client = build.return_value
            client.model, client.backend_name = "test", "offline"
            client.chat.side_effect = [RuntimeError(key), LLMResponse(key, 1, 2, 0.1),
                                       LLMResponse('{"other_refs":{},"atoms":[]}', 1, 2, 0.1)]
            runs = run_frontier(self.ws, api_key_env="TEST_KEY")
            self.assertEqual(build.call_args.kwargs["api_key"], key)
            self.assertEqual(client.chat.call_args.args, build_anchored(self.live))
            self.assertEqual([r.run_ok for r in runs], [False, False, True])
            self.assertNotIn(key, "".join(r.to_json() for r in runs))

    def test_frontier_http_compatibility_and_usage(self):
        token = "FAKE-PRIVATE-KEY"
        sent = []
        def respond(request):
            self.assertEqual(request.headers["Authorization"], "Bearer " + token)
            payload = json.loads(request.content)
            sent.append(payload)
            if len(sent) == 1:
                return httpx.Response(503, json={"error": "retry"})
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop",
                             "message": {"content": '{"other_refs":{},"atoms":[]}'}}],
                "usage": {"prompt_tokens": 45, "completion_tokens": 12, "cost": .01}})

        client = httpx.Client(transport=httpx.MockTransport(respond))
        with patch.dict(os.environ, {"TEST_KEY": token}), patch("pilot.llm_client.httpx.Client", return_value=client), \
                patch("pilot.llm_client.time.sleep"):
            r, = run_frontier([self.sns], api_key_env="TEST_KEY")
        self.assertTrue(r.run_ok)
        self.assertEqual([m["content"] for m in sent[-1]["messages"]], list(build_anchored(self.sns)))
        self.assertNotIn("tools", sent[-1])
        self.assertNotIn(token, r.to_json())
        self.assertEqual((r.stats["num_calls"], r.stats["retries"], r.stats["prompt_tokens"],
                          r.stats["completion_tokens"], r.stats["cost"]), (1, 1, 45, 12, .01))

    def test_blind_pool_and_g1_replay(self):
        w = replace(self.sns, gold=self.sns.gold[1:])
        data = {a: run_mock([self.sns], a, sha=self.sha) for a in ARMS}
        pool = export_blind_pool([w], data)
        self.assertEqual(len(pool), 1)
        self.assertFalse(any(a in encode(pool) for a in ARMS))
        decision = dict(candidate_id=pool[0]["candidate_id"], status="new", reason="원문 확인",
                        atom=self.sns.gold[0].to_dict())
        result = compare_arms([w], data, decisions=[decision])
        self.assertEqual(result["G0"]["arms"][L1]["G"], 2)
        self.assertEqual(result["sensitivity"]["unreviewed"], 0)
        for s in result["arms"].values():
            self.assertEqual((s["G"], s["M"], s["E"]), (3, 3, 3))

    def test_codex_cli_offline(self):
        out = self.temp()
        home = out / "codex-c"
        home.mkdir()
        path = out / "F0.jsonl"
        argv = ["phase1.run", "--input", str(DATA), "--arm", F0, "--backend", "codex-cli",
                "--out", str(path)]
        expected = run_mock(self.ws, F0)
        calls = []

        def fake(cmd, **kwargs):
            cwd = Path(kwargs["cwd"])
            index = len(calls)
            calls.append((cmd, kwargs, list(cwd.iterdir())))
            (cwd / "marker").touch()
            events = [
                {"type": "thread.started"},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "중간 메시지"}},
                {"type": "item.completed", "item": {"type": "agent_message", "text": expected[index].raw_text}},
                {"type": "item.completed", "item": {"type": "reasoning", "text": "ignore"}},
                {"type": "turn.completed", "usage": {"input_tokens": 123, "cached_input_tokens": 20,
                                                     "output_tokens": index, "reasoning_output_tokens": 0}},
            ]
            return subprocess.CompletedProcess(cmd, 0, "diagnostic\n" + "\n".join(map(encode, events)))

        env = {"PHASE1_CODEX_EXE": "codex-test.exe", "PHASE1_CODEX_HOME": str(home), "CODEX_HOME": "parent"}
        with patch.dict(os.environ, env), patch.object(sys, "argv", argv), \
                patch("phase1.run.subprocess.run", side_effect=fake), patch("phase1.run.build_client") as api:
            main()
            api.assert_not_called()
            self.assertEqual(os.environ["CODEX_HOME"], "parent")
        self.assertEqual(len(calls), len(self.ws))
        self.assertEqual(len({kw["cwd"] for _, kw, _ in calls}), len(self.ws))
        rows = read_runs(path)
        for i, (cmd, kw, contents) in enumerate(calls):
            self.assertEqual(contents, [])
            self.assertFalse(Path(kw["cwd"]).exists())
            self.assertIs(kw["shell"], False)
            self.assertEqual(cmd[:2], ["codex-test.exe", "exec"])
            self.assertEqual(cmd[-1], "-")
            for flag in ("--ephemeral", "--skip-git-repo-check", "--json"):
                self.assertIn(flag, cmd)
            for flag, value in (("-C", kw["cwd"]), ("--sandbox", "read-only"), ("-m", "gpt-6.3-astra")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            overrides = [cmd[j+1] for j, flag in enumerate(cmd) if flag == "-c"]
            self.assertIn('model_reasoning_effort="high"', overrides)
            self.assertEqual('windows.sandbox="unelevated"' in overrides, os.name == "nt")
            self.assertEqual(kw["env"]["CODEX_HOME"], str(home))
            self.assertIn("웹 검색", kw["input"].splitlines()[0])
            self.assertTrue(kw["input"].endswith("\n\n".join(build_anchored(self.ws[i]))))
            row = rows[i]
            self.assertEqual(row.raw_text, expected[i].raw_text)
            self.assertEqual([row.metadata[k] for k in ("backend", "provider", "reasoning")],
                             ["codex-cli", "codex-cli", "codex-cli effort=high"])
            self.assertEqual((row.stats["prompt_tokens"], row.stats["completion_tokens"]), (123, i))
            self.assertGreaterEqual(row.stats["wall_seconds"], 0)
        report = compare_arms(self.ws, {F0: rows}, self.sha)
        self.assertEqual(report["arms"][F0]["E"], 10)

    def test_codex_cli_failures_and_missing_usage(self):
        message = encode({"type": "item.completed", "item": {"type": "agent_message", "text": '{"atoms":[],"other_refs":{}}'}})
        results = [subprocess.CompletedProcess([], 1, message, "private error"),
                   subprocess.CompletedProcess([], 0, ""),
                   subprocess.CompletedProcess([], 0, message + '\n{"type":"turn.failed"}'),
                   FileNotFoundError("private error"), subprocess.CompletedProcess([], 0, message)]
        windows = load_windows(HERE / "frozen.jsonl")[0][:len(results)]
        client = CodexCLIClient("test-model", effort="medium")
        with patch("phase1.run.subprocess.run", side_effect=results) as invoke:
            rows = run_arm(F0, windows, client)
        self.assertEqual(invoke.call_count, len(windows))
        self.assertIn('model_reasoning_effort="medium"', invoke.call_args.args[0])
        path = self.temp() / "failures.jsonl"
        write_runs(path, rows)
        rows = read_runs(path)
        report = compare_arms(windows, {F0: rows}, rows[0].input_sha256)
        self.assertEqual(report["arms"][F0]["completed"], 1)
        self.assertTrue(rows[-1].run_ok)
        for row in rows[:-1]:
            self.assertEqual((row.failure_reason, row.raw_text), ("runtime_error", ""))
            self.assertNotIn("private error", row.to_json())
        for row in rows:
            self.assertIsNone(row.stats["prompt_tokens"])
            self.assertIsNone(row.stats["completion_tokens"])
            self.assertEqual(row.stats["num_calls"], 1)

    def test_codex_direct_prompt_and_overrides(self):
        out = self.temp()
        path = out / "B0.jsonl"
        argv = ["phase1.run", "--input", str(DATA), "--arm", B0, "--backend", "codex-cli",
                "--codex-exe", "codex", "--codex-home", str(out), "--model", "test-model",
                "--codex-effort", "medium", "--out", str(path)]
        message = encode({"type": "item.completed", "item": {"type": "agent_message", "text": '{"items":[]}'}})
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {"PHASE1_CODEX_EXE": "unused"}), \
                patch("phase1.run.subprocess.run", return_value=subprocess.CompletedProcess([], 0, message)) as invoke:
            main()
        for call, window in zip(invoke.call_args_list, self.ws, strict=True):
            cmd = call.args[0]
            self.assertEqual(cmd[0], "codex")
            self.assertEqual(cmd[cmd.index("-m") + 1], "test-model")
            self.assertIn('model_reasoning_effort="medium"', cmd)
            self.assertEqual(call.kwargs["env"]["CODEX_HOME"], str(out))
            self.assertTrue(call.kwargs["input"].endswith("\n\n".join(build_direct(window))))
        self.assertTrue(all(row.run_ok for row in read_runs(path)))

    def test_a5000_archive(self):
        folder = self.temp()
        path = build_archive(folder / "nlp_phase1_a5000.zip")
        self.assertEqual(path.read_bytes(), build_archive(folder / "second.zip").read_bytes())
        with ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            names = archive.namelist()
            self.assertEqual(names, sorted(set(names)))
            for required in ("README.md", "requirements.txt", "phase1/run_a5000.sh", "phase1/README.md",
                             "phase1/run.py", "phase1/score.py", "phase1/tests/test_phase1.py",
                             "pilot/runner.py", "pilot/data/pilot_12pairs.json", "pilot/tests/test_pilot.py",
                             "v2/pipeline.py", "v2/data/holdout_v2.json", "v2/tests/test_holdout_v2.py",
                             "scripts/run_a5000_llama.sh", "scripts/setup_a5000_venv.sh",
                             "demo/server.py", "demo/index.html", DATA.relative_to(HERE.parent).as_posix(),
                             CANDIDATES.relative_to(HERE.parent).as_posix()):
                self.assertIn(required, names)
            self.assertEqual(archive.read("phase1/frozen.jsonl"), (HERE / "frozen.jsonl").read_bytes())
            for name in names:
                self.assertNotIn("\\", name)
                self.assertFalse({"results", "__pycache__", ".."}.intersection(name.split("/")))
                self.assertFalse(name.startswith("phase1/tmp"))
                if name.endswith(".sh"):
                    self.assertNotIn(b"\r", archive.read(name))
                    self.assertTrue(archive.getinfo(name).external_attr >> 16 & 0o111)

    def test_cli(self):
        out = self.temp()
        paths = []
        def cli(module, *args):
            return subprocess.run([sys.executable, "-B", "-m", "phase1."+module, "--input", DATA, *args],
                                  cwd=HERE.parent, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                                  check=True, capture_output=True)
        for arm in ARMS:
            paths.append(out / (arm+".jsonl"))
            cli("run", "--arm", arm, "--out", paths[-1])
        cli("score", "--runs", *paths, "--out-dir", out, "--blind-pool", out/"pool.jsonl")
        report = json.loads((out/"report.json").read_bytes())
        self.assertEqual(len(report["arms"]), 4)
        self.assertIn("공통 완료", markdown(report))
        self.assertEqual((out/"pool.jsonl").stat().st_size, 0)

    def test_shell_embedded_programs(self):
        source = (HERE/"run_a5000.sh").read_text("utf8")
        blocks = re.findall(r"<<'PY'\n(.*?)\nPY\n", source, re.S)
        self.assertEqual(len(blocks), 3)
        for body in blocks:
            compile(body, "run_a5000.sh", "exec")
        out = self.temp()
        root = out/"models--google--gemma-4-31B-it-qat-q4_0-gguf"/"snapshots"/"test"
        root.mkdir(parents=True)
        first = root/"model-Q4_0-00001-of-00002.gguf"
        first.write_bytes(b"mock")
        (root/"mmproj-Q4_0.gguf").write_bytes(b"excluded")
        (root/"mtp-Q4_0.gguf").write_bytes(b"excluded")
        def execute(body, *args):
            return subprocess.run([sys.executable, "-B", "-", *args], input=body, text=True,
                                  env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True)
        self.assertNotEqual(execute(blocks[1], out, "test").returncode, 0)
        (root/"model-Q4_0-00002-of-00002.gguf").write_bytes(b"mock")
        self.assertEqual(execute(blocks[1], out, "test").stdout.strip(), str(first))
        (out/"gpu.csv").write_text("2026/12/01 10:15:30.000, 22111\n", encoding="utf8")
        (out/"times").write_text("L1 0\nL1 2000000000\n", encoding="utf8")
        meta = execute(blocks[0], out, self.sha, "1", "rev", "model")
        self.assertEqual(meta.returncode, 0, meta.stderr)
        result = json.loads((out/"run_meta.json").read_bytes())
        self.assertEqual((result["exit_status"], result["arms"]["L1"]["gpu_peak_mib"]), (1, 22111))

    def test_g1_zero_denominator_and_shared_sensitivity(self):
        window = replace(self.sns, gold=[])
        runs = {a: run_mock([self.sns], a, "empty" if a == L1 else "echo_gold", self.sha)
                for a in (L1, F0)}
        report = compare_arms([window], runs, self.sha)
        self.assertEqual(report["arms"][F0]["FP0"], 1)
        self.assertTrue(report["review_scope"]["pending"])
        pool = export_blind_pool([window], runs, sensitive_only=True)
        self.assertEqual(len(pool), 3)
        item = next(x for x in pool if x["candidate"]["value"] == self.sns.gold[0].value)
        decisions = [dict(candidate_id=item["candidate_id"], status="new",
                          atom=self.sns.gold[0].to_dict(), reason="비식별 사본 대조")]
        for s in compare_arms([window], runs, decisions=decisions)["arms"].values():
            self.assertEqual((s["G"], s["FP0_denominator"], s["FP0"]), (1, 0, None))

    def test_free_prose_projection_is_bound_to_response(self):
        item = dict(statement="A의 오른손 엄지 단지증", evidence_quotes=[a.to_dict() for a in
                                                                         self.sns.gold[0].evidence_quotes])
        r = parse_response(B0, encode({"items":[item]}), "stop", self.sns)
        atom = self.sns.gold[0].generation()
        del atom["evidence_quotes"]
        p = dict(source_output_sha256=r.source_output_sha256, items=[[atom]])
        self.assertEqual(len(match_atoms(project_atoms(r, self.sns, p), self.sns.gold, self.sns)), 1)
        self.assertFalse(match_atoms(project_atoms(r), self.sns.gold, self.sns))
        with self.assertRaises(ValueError):
            project_atoms(r, self.sns, dict(p, source_output_sha256="stale"))

    def test_prediction_atom_round_trip(self):
        atom = run_mock([self.sns])[0].atoms[0]
        self.assertEqual(Atom.from_json(atom.to_json()), atom)

    def test_equivalent_to_new_gold(self):
        window = replace(self.sns, gold=[])
        g0 = self.sns.gold[0]
        alt = replace(g0, value=g0.value + " (다른 표현)")
        r_f0 = parse_response(F0, encode({"atoms": [g0.generation()], "other_refs": dict(self.sns.other_refs)}), "stop", window)
        r_l1 = parse_response(L1, encode({"atoms": [alt.generation()], "other_refs": dict(self.sns.other_refs)}), "stop", window)
        meta = dict(max_tokens=4096, temperature=0, mock_mode=True)
        r_f0 = replace(r_f0, input_sha256=self.sha, stats={"num_calls": 1}, metadata=meta)
        r_l1 = replace(r_l1, input_sha256=self.sha, stats={"num_calls": 1}, metadata=meta)
        runs = {F0: [r_f0], L1: [r_l1]}
        pool = export_blind_pool([window], runs)
        c_new = next(x for x in pool if x["candidate"]["value"] == g0.value)
        c_eq = next(x for x in pool if x["candidate"]["value"] == alt.value)
        # Put equivalent BEFORE new to verify order-independent validation.
        decisions = [
            dict(candidate_id=c_eq["candidate_id"], status="equivalent", gold_id=g0.id, reason="동치 표현"),
            dict(candidate_id=c_new["candidate_id"], status="new", atom=g0.to_dict(), reason="신규 정답"),
        ]
        rep = compare_arms([window], runs, self.sha, decisions=decisions)
        for arm in (F0, L1):
            self.assertEqual((rep["arms"][arm]["M"], rep["arms"][arm]["G"], rep["arms"][arm]["E"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
