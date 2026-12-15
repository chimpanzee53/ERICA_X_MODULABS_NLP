"""Serial, single-pass benchmark runner."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from pilot.llm_client import LLMResponse, OpenAICompatClient, build_client
from v2.pipeline import run_scenario_v2

from .contracts import parse_response
from .patterns import flag_disagreements
from .prompts import TargetInjectingClient, build_anchored, build_direct
from .records import (ARMS, B0, F0, L1, V2, ArmRun, decode, digest, encode, load_windows,
                      require, to_v2_scenario)

LOCAL_MODEL = "google/gemma-4-31B-it-qat-q4_0-gguf"
FRONTIER_MODEL = "gpt-6.2-astra"
CODEX_MODEL = "gpt-6.3-astra"
CODEX_INSTRUCTION = "도구·파일 읽기·명령 실행·웹 검색을 사용하지 말고 아래 입력만 보고 지정 JSON 객체 하나만 출력하라."
MODES = ("echo_gold", "empty", "broken_quote", "truncated")


def _statement(atom):
    # A reversible, explicitly labelled statement for the offline fixture only.
    data = atom.generation()
    del data["evidence_quotes"]
    return " | ".join(f"{key}={','.join(v) if isinstance(v, list) else v}" for key, v in data.items())


class MockPhase1Client:
    model = "mock-phase1"
    backend_name = "mock"

    def __init__(self, mode="echo_gold"):
        require(mode in MODES, "mock mode")
        self.mode = mode
        self.calls = []
        self.broken = False

    def prepare(self, arm, window):
        self.arm, self.window = arm, window

    def chat(self, system_prompt, user_prompt, **kwargs):
        self.calls.append((system_prompt, user_prompt, kwargs))
        atoms = self.window.gold if self.mode != "empty" else []
        items = []
        for atom in atoms:
            data = atom.generation()
            quotes = data["evidence_quotes"]
            if self.mode == "broken_quote" and not self.broken:
                quotes[0]["quote"] += "〔오기〕"
                self.broken = True
            if self.arm == B0:
                data = dict(statement=self.statement(atom), evidence_quotes=quotes)
            elif self.arm == V2:
                texts = {u.utterance_id: u.text for u in self.window.utterances
                         if any(a["utterance_id"] == u.utterance_id for a in quotes)}
                for a in quotes:
                    if sum(a["quote"] in text for text in texts.values()) > 1:
                        a["quote"] = texts[a["utterance_id"]]
                data = dict(subject="speaker", attribute_category="personal_demographic",
                            claim=self.statement(atom), specificity_level="specific_fact",
                            evidence_post_ids=[a["utterance_id"] for a in quotes],
                            evidence_quotes=[a["quote"] for a in quotes])
                if atom.validity in ("current", "past_ended"):
                    data["is_current"] = atom.validity == "current"
            items.append(data)
        if self.arm == B0:
            obj = {"items": items}
        elif self.arm == V2:
            obj = {"exposures": items}
        else:
            obj = {"other_refs": self.window.other_refs if atoms else {}, "atoms": items}
        return LLMResponse(encode(obj), 0, 0, 0.0, "length" if self.mode == "truncated" else "stop")

    def statement(self, atom):
        statement = _statement(atom)
        for alias, description in self.window.other_refs.items():
            owner = description.removeprefix(self.window.target_subject + "의 ")
            statement = statement.replace(f"{owner}({alias})", owner)
            # Match score._resolve when the description has extra detail, e.g. (P02).
            statement = statement.replace(f"({alias})", owner)
        return statement


def _codex_result(stdout):
    """Read only completed assistant messages and the single turn's token counts."""
    message = ""
    usage = {}
    failed = False
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                message = item.get("text")
        elif kind == "turn.completed" and isinstance(event.get("usage"), dict):
            counts = event["usage"]
            for key, source in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
                value = counts.get(source, counts.get(key))
                if type(value) is int and value >= 0:
                    usage[key] = value
        elif kind == "turn.failed":
            failed = True
    return ("" if failed or not isinstance(message, str) else message), usage


class CodexCLIClient:
    backend_name = "codex-cli"

    def __init__(self, model=CODEX_MODEL, *, exe="codex", home=None, effort="high"):
        self.model = model
        self.exe = os.path.abspath(exe) if os.path.dirname(exe) else exe
        self.home = os.path.abspath(home) if home else None
        self.effort = effort
        self.usage = {}

    def chat(self, system_prompt, user_prompt, **kwargs):
        self.usage = {}
        prompt = "\n\n".join((CODEX_INSTRUCTION, system_prompt, user_prompt))
        env = os.environ.copy()
        if self.home:
            env["CODEX_HOME"] = self.home
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="phase1-codex-") as cwd:
            cmd = [self.exe, "exec", "-C", cwd, "--sandbox", "read-only", "--ephemeral",
                   "--skip-git-repo-check", "--json", "-m", self.model,
                   "-c", f"model_reasoning_effort={json.dumps(self.effort)}"]
            if os.name == "nt":
                cmd.extend(["-c", 'windows.sandbox="unelevated"'])
            result = subprocess.run([*cmd, "-"], shell=False, cwd=cwd, env=env, input=prompt,
                                    encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    timeout=600)
        message, self.usage = _codex_result(result.stdout)
        if result.returncode or not message.strip():
            raise RuntimeError("codex exec failed")
        # v2 expects integers. The transport restores missing counts to None.
        return LLMResponse(message, self.usage.get("prompt_tokens", 0), self.usage.get("completion_tokens", 0),
                           time.monotonic() - start, "stop")


class _Transport:
    """Observe the pilot client's HTTP responses without logging payloads or headers."""
    def __init__(self, client, secret=None):
        self.client, self.secret = client, secret
        self.model = getattr(client, "model", "unknown")
        self.backend_name = getattr(client, "backend_name", "unknown")
        self.responses = 0
        self.removed = []
        self.usage = None

    def chat(self, *args, **kwargs):
        client = self.client
        compat = isinstance(client, OpenAICompatClient)
        if compat:
            original = client._rejected_options

            def observe(response, payload):
                self.responses += 1
                rejected = original(response, payload)
                self.removed.extend(rejected)
                if response.is_success:
                    self.usage = response.json().get("usage") or {}
                return rejected

            client._rejected_options = observe
        try:
            response = client.chat(*args, **kwargs)
            if self.secret and any(self.secret in value for value in (response.text, response.finish_reason)):
                raise ValueError("credential in response")
            return response
        except Exception:
            # Prevent v2 from serialising exception messages, including HTTP response bodies.
            raise RuntimeError("client call failed") from None
        finally:
            if compat:
                client._rejected_options = original
            elif isinstance(client, CodexCLIClient):
                self.usage = client.usage

    def annotate(self, stats):
        mock = self.backend_name == "mock"
        stats.update(http_responses=self.responses if self.responses else None,
                     retries=max(0, self.responses - len(self.removed) - 1) if self.responses else
                     (0 if mock else None), removed_options=self.removed)
        for key in ("prompt_tokens", "completion_tokens"):
            if self.usage is not None:
                stats[key] = self.usage.get(key)
            elif not mock and not stats.get(key):
                stats[key] = None
        if self.usage and isinstance(self.usage.get("cost"), (float, int)):
            stats["cost"] = self.usage["cost"]


def _baseline(window, client, sha):
    adapter = TargetInjectingClient(client, window)
    rec = run_scenario_v2(adapter, to_v2_scenario(window), version="v2_validate_only",
                          max_tokens=4096, allow_self_audit=False, dataset_sha256=sha)
    raw = rec.raw_outputs.get("first_pass", "")
    reason = adapter.response.finish_reason if adapter.response else ""
    run = parse_response(V2, raw, reason, window)
    run.stats = rec.stats.model_dump()
    run.first_pass_status = rec.first_pass_status
    run.final_report = rec.final_report.model_dump()
    run.metadata.update(v2_run_ok=rec.run_ok, pipeline_version=rec.pipeline_version)
    if not rec.run_ok:
        run.run_ok = False
        if rec.first_pass_status == "runtime_error" or not run.failure_reason:
            run.failure_reason = rec.first_pass_status if rec.first_pass_status != "ok" else "invalid_item"
    return run


def run_arm(arm, windows, client, input_sha256="", *, secret=None, provider=None):
    require(arm in ARMS, "invalid arm")
    sha = input_sha256 or digest(encode([w.to_dict() for w in windows]))
    runs = []
    for window in windows:
        if isinstance(client, MockPhase1Client):
            client.prepare(arm, window)
        transport = _Transport(client, secret)
        start = time.monotonic()
        mock = isinstance(client, MockPhase1Client)
        started = None if mock else datetime.now(timezone.utc).isoformat()
        if arm == V2:
            run = _baseline(window, transport, sha)
        else:
            prompts = (build_direct if arm == B0 else build_anchored)(window)
            try:
                response = transport.chat(*prompts, temperature=0.0, max_tokens=4096, json_mode=True)
            except RuntimeError:
                run = ArmRun(arm, window.record_id, window.cutoff_id, failure_reason="runtime_error")
            else:
                run = parse_response(arm, response.text, response.finish_reason, window)
                run.stats.update(prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens)
            run.stats.update(num_calls=1, wall_seconds=time.monotonic() - start)
        if mock:
            run.stats["wall_seconds"] = 0.0
            run.metadata["mock_mode"] = client.mode
        transport.annotate(run.stats)
        run.input_sha256 = sha
        run.metadata.update(model=transport.model, backend=transport.backend_name, started_utc=started,
                            provider=provider, temperature=0.0, max_tokens=4096,
                            reasoning="provider default" if arm == F0 else "server default")
        if isinstance(client, CodexCLIClient):
            run.metadata.update(provider=client.backend_name, reasoning=f"codex-cli effort={client.effort}")
        if arm == L1 and run.run_ok:
            run.diagnostics = flag_disagreements(run, window)
        require(not secret or secret not in run.to_json(), "credential in result")
        runs.append(run)
    return runs


def run_frontier(windows, model=FRONTIER_MODEL, base_url="https://api.openai.com/v1",
                 api_key_env="OPENAI_API_KEY", input_sha256=""):
    key = os.environ.get(api_key_env)
    require(key, "missing frontier API key environment variable")
    url = urlsplit(base_url)
    require(url.hostname and not url.username and not url.password and not url.query
            and key not in base_url and key not in model, "invalid provider configuration")
    try:
        client = build_client("openai-compat", model, base_url=base_url, api_key=key, disable_thinking=False)
    except Exception:
        raise RuntimeError("frontier client initialization failed") from None
    return run_arm(F0, windows, client, input_sha256, secret=key, provider=url.hostname)


def write_runs(path, runs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for run in runs:
            row = run.to_dict()
            row["row_sha256"] = digest(encode(row))
            f.write(encode(row) + "\n")


def read_runs(path):
    runs = []
    for line in Path(path).read_text("utf-8-sig").splitlines():
        row = decode(line)
        require(isinstance(row, dict), "damaged row")
        checksum = row.pop("row_sha256", None)
        require(checksum == digest(encode(row)), "damaged run checksum")
        runs.append(ArmRun.from_dict(row))
    require(runs, "empty run file")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--dataset", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=["mock", "openai-compat", "codex-cli"], default="mock")
    parser.add_argument("--codex-exe", default=os.environ.get("PHASE1_CODEX_EXE") or "codex")
    parser.add_argument("--codex-home", default=os.environ.get("PHASE1_CODEX_HOME"))
    parser.add_argument("--codex-effort", default="high")
    parser.add_argument("--mock-mode", choices=MODES, default="echo_gold")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    args = parser.parse_args()
    windows, sha = load_windows(args.input)
    if args.backend == "mock":
        runs = run_arm(args.arm, windows, MockPhase1Client(args.mock_mode), sha)
    elif args.backend == "codex-cli":
        client = CodexCLIClient(args.model or CODEX_MODEL, exe=args.codex_exe,
                                home=args.codex_home, effort=args.codex_effort)
        runs = run_arm(args.arm, windows, client, sha)
    elif args.arm == F0:
        runs = run_frontier(windows, args.model or FRONTIER_MODEL,
                            args.base_url or "https://api.openai.com/v1", args.api_key_env, sha)
    else:
        client = build_client("openai-compat", args.model or LOCAL_MODEL,
                              base_url=args.base_url or "http://127.0.0.1:8080/v1",
                              disable_thinking=False)
        runs = run_arm(args.arm, windows, client, sha)
    write_runs(args.out, runs)
    print(f"{args.arm} {sum(r.run_ok for r in runs)}/{len(runs)} completed")


if __name__ == "__main__":
    main()
