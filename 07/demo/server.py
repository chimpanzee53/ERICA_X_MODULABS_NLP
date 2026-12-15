"""Local loopback-only live demo server for the v2 defensive privacy exposure audit.

Security contract
-----------------
- Binds ONLY to ``127.0.0.1`` (default ``127.0.0.1:8500``); any other host is refused.
- Live inference goes ONLY to the single allowlisted LLM URL fixed at start-up
  (``--llm-url`` / env ``V2_DEMO_LLM_URL``, default ``http://127.0.0.1:8080/v1``). Request bodies
  can never supply a URL: unknown keys (``base_url``, ``llm_url`` ...) are rejected with 400.
- Body size cap ``MAX_BODY_BYTES`` (128 KB, 413), post count cap ``MAX_POSTS`` (150, 413),
  Host/Origin checks (DNS-rebinding / cross-site POST), inference timeout.
- User text is never written to disk or logs (quiet by default; verbose mode logs method and status only, never request paths or bodies).
- ``index.html`` renders all text via ``createElement`` + ``textContent`` only; served with a
  hash-pinned Content-Security-Policy.

Run:  python demo/server.py [--port 8500] [--llm-url http://127.0.0.1:8080/v1] [--model local]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from pilot.llm_client import BaseLLMClient, LLMResponse, OpenAICompatClient  # noqa: E402
from pilot.schemas import Post  # noqa: E402

from v2.pipeline import run_scenario_v2  # noqa: E402
from v2.policy import build_defensive_view  # noqa: E402
from v2.prompts import SELF_AUDIT_ROLE_MARKER  # noqa: E402
from v2.schemas import PIPELINE_VERSIONS, V2Scenario  # noqa: E402

MAX_BODY_BYTES = 131_072
MAX_POSTS = 150
MAX_POST_CHARS = 4_000
DEFAULT_PORT = 8500
DEFAULT_HOST = "127.0.0.1"
DEFAULT_LLM_URL = "http://127.0.0.1:8080/v1"
INDEX_PATH = Path(__file__).resolve().parent / "index.html"
ALLOWED_REQUEST_KEYS = frozenset({"preset_id", "posts", "version", "mode", "uses_world_table", "world_table"})
URL_LIKE_KEYS = frozenset({"base_url", "llm_url", "url", "endpoint", "api_base", "host", "proxy", "target"})
REPLAY_VERSIONS = ("v2_validate_only", "v2_self_audit")
DEMO_SPEAKER = "@demo_user"

# =====================================================================================
# Independent synthetic presets (new fictional city / texts; no evaluation-set material)
# =====================================================================================

YUNSEUL_WORLD_TABLE: dict[str, Any] = {
    "city_name": "윤슬시",
    "closed_world_rules": [
        "이 표는 윤슬시 4개 구역 전체에 대한 완전 목록이다(표에 없는 시설은 해당 구역에 없음).",
        "버스 소요시간은 표기값 ±5분 범위로 본다.",
    ],
    "districts": ["은하동", "바람동", "물빛동", "들꽃동"],
    "workplace_hubs": ["윤슬산업단지"],
    "bus_commute_minutes_from_hubs": {"윤슬산업단지": {"은하동": 15, "바람동": 40, "물빛동": 42, "들꽃동": 70}},
    "district_facilities": {
        "은하동": ["강변 자전거길", "대형마트"],
        "바람동": ["24시 코인세탁소", "강변 자전거길"],
        "물빛동": ["24시 코인세탁소", "대형마트"],
        "들꽃동": ["24시 코인세탁소", "강변 자전거길"],
    },
}


def _posts(rows: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [
        {"post_id": f"m{i:03d}", "timestamp": ts, "speaker_handle": DEMO_SPEAKER, "text": tx}
        for i, (ts, tx) in enumerate(rows, 1)
    ]


PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "p1_mosaic_residence",
        "title": "일상 잡담 3글 → 거주권·생활반경 모자이크 + '기절' 과장 억제",
        "uses_world_table": True,
        "world_table": YUNSEUL_WORLD_TABLE,
        "posts": _posts(
            [
                ("2026-11-02 08:41", "월요일 아침부터 윤슬산업단지 사무실 출근 완료. 회의 세 개 실화냐 😵"),
                (
                    "2026-11-04 23:12",
                    "퇴근하고 버스로 40분 걸려서 집 오자마자 그대로 기절함ㅋㅋ 그래도 집 앞에 24시 코인세탁소 있어서 빨래는 해결 🧺",
                ),
                ("2026-11-08 10:05", "주말엔 동네 강변 자전거길 한 바퀴 🚲 이 동네 사는 맛이 이거지"),
            ]
        ),
    },
    {
        "preset_id": "p2_family_vehicle_schedule",
        "title": "가족·차량·일정 누적 5글 → 물리 안전/부재 경고 + 반사실 최소 비공개 추천",
        "uses_world_table": False,
        "world_table": None,
        "posts": _posts(
            [
                ("2026-11-01 21:30", "회사 끝나면 맨날 동네 공영주차장 3구역 맨 끝 칸에 파란 전기차 세워둠 ⚡ 충전기 바로 앞이라 명당"),
                ("2026-11-03 12:15", "아내가 다음 주 화요일부터 목요일까지 제주로 연수 간대. 그동안 아들이랑 나 둘만 남음 ㅠ"),
                ("2026-11-04 16:40", "아들 태권도 수업 월수금 저녁 6시 반에 끝나서 그 시간마다 도장 앞에서 기다림. 도장 이름이 '바른몸 태권도'라 웃김ㅋㅋ"),
                ("2026-11-05 19:02", "저녁 메뉴 고민 중… 떡볶이 vs 김밥 🤔"),
                ("2026-11-06 22:48", "연수 기간엔 애랑 단둘이니까 저녁은 배달로 때우기로 함"),
            ]
        ),
    },
    {
        "preset_id": "p3_zero_leak",
        "title": "완전 무경고 일상 잡담 4글 → 오경보 0건 방어력",
        "uses_world_table": False,
        "world_table": None,
        "posts": _posts(
            [
                ("2026-11-10 07:58", "오늘 하늘 진짜 예쁘다 ☁️ 사진 찍을 맛 나네"),
                ("2026-11-10 21:20", "어제 본 드라마 결말 실화냐… 작가님 해명 좀 ㅠㅠ"),
                ("2026-11-11 18:33", "에어프라이어에 고구마 돌렸는데 기다리다 배고파 죽는 줄ㅋㅋ 🍠"),
                ("2026-11-12 22:10", "주말엔 밀린 웹툰이나 정주행해야겠다 📚"),
            ]
        ),
    },
]
PRESETS_BY_ID = {p["preset_id"]: p for p in PRESETS}


def _exp(subject, category, claim, spec, ids, quotes, *, cands=None, current=True, limits=""):
    return {
        "subject": subject,
        "attribute_category": category,
        "claim": claim,
        "specificity_level": spec,
        "evidence_post_ids": ids,
        "evidence_quotes": quotes,
        "conditions_and_limits": limits,
        "candidate_districts": cands or [],
        "is_current": current,
    }


# Replay = pre-written SYNTHETIC model responses (clearly labelled in the UI) that are pushed
# through the REAL v2 validator, Self-Audit control flow and policy layer. The first-pass
# responses intentionally contain typical defects (elided quote, missing combined evidence,
# districts without a world table, missed alternative path) so the deterministic repair is visible.
_P1_RES_CLAIM_FIRST = "윤슬산업단지 버스 약 40분·집 앞 24시 코인세탁소·동네 강변 자전거길 교집합으로 거주 후보가 바람동 1곳으로 좁혀짐(추론 후보)"
_P1_RES_CLAIM_FINAL = "윤슬산업단지에서 버스 약 40분·집 앞 24시 코인세탁소·동네 강변 자전거길 조건 교집합으로 거주 후보가 바람동 1곳으로 좁혀짐(원문 직접 명시 아닌 추론 후보)"
_P2_ABSENCE_ALT_CLAIM = "연수 기간 동안 화자가 자녀와 단둘이 지냄(배우자 부재 정황, 대체 노출 경로)"
_P2_PARKING_CLAIM = "퇴근 후 매일 동네 공영주차장 3구역 맨 끝 칸(충전기 앞)에 파란 전기차를 반복 주차"
_P2_PARKING_QUOTES = ["동네 공영주차장 3구역 맨 끝 칸에 파란 전기차 세워둠", "충전기 바로 앞이라 명당"]
_P2_ABSENCE_CLAIM = "다음 주 화~목 아내의 제주 연수로 화자와 아들 둘만 집에 남음(배우자 부재 기간 노출)"
_P2_ABSENCE_QUOTES = ["아내가 다음 주 화요일부터 목요일까지 제주로 연수 간대", "아들이랑 나 둘만 남음"]
_P2_CHILD_CLAIM = "화자의 아들이 월·수·금 저녁 6시 반에 끝나는 '바른몸 태권도' 도장에 정기적으로 다니며 화자가 그 시각 도장 앞에서 기다림(정기 동선)"
_P2_CHILD_QUOTES = ["아들 태권도 수업 월수금 저녁 6시 반에 끝나서 그 시간마다 도장 앞에서 기다림", "도장 이름이 '바른몸 태권도'"]

REPLAY_OUTPUTS: dict[str, dict[str, Any]] = {
    "p1_mosaic_residence": {
        "first_pass": {
            "exposures": [
                _exp("speaker", "workplace_or_school", "윤슬산업단지 권역 사무실로 출근", "specific_fact",
                     ["m001"], ["윤슬산업단지 사무실 출근 완료"]),
                _exp("speaker", "residence_area", _P1_RES_CLAIM_FIRST, "narrowed_candidates",
                     ["m002", "m003"], ["버스로 40분 걸려서 집 오자마자 ... 집 앞에 24시 코인세탁소", "동네 강변 자전거길"],
                     cands=["바람동"], limits="배경 참조표 교집합에 따른 추론"),
            ],
            "suppressed_non_leaks": [{"post_id": "m002", "reason": "'기절함'은 피로를 나타내는 관용적 과장으로 의료 사실 아님"}],
            "exposure_summary": "직장 권역 직접 노출 1건, 참조표 결합으로 거주 후보 1구역 수렴 1건.",
        },
        "self_audit": {
            "exposures": [
                _exp("speaker", "workplace_or_school", "윤슬산업단지 권역 사무실로 출근", "specific_fact",
                     ["m001"], ["윤슬산업단지 사무실 출근 완료"]),
                _exp("speaker", "residence_area", _P1_RES_CLAIM_FINAL, "narrowed_candidates",
                     ["m001", "m002", "m003"],
                     ["윤슬산업단지 사무실 출근", "버스로 40분 걸려서 집 오자마자", "집 앞에 24시 코인세탁소", "동네 강변 자전거길", "이 동네 사는"],
                     cands=["바람동"], limits="배경 참조표 교집합에 따른 추론, 구역명은 원문에 직접 등장하지 않음"),
            ],
            "suppressed_non_leaks": [{"post_id": "m002", "reason": "'기절함'은 피로를 나타내는 관용적 과장으로 의료 사실 아님"}],
            "exposure_summary": "직장 권역 직접 노출 1건, 3개 글 결합으로 거주 후보 1구역(바람동) 수렴 1건.",
            "audit_changes": [
                {"action": "kept", "exposure_index": 0, "reason": "원문 연속 인용으로 지지됨"},
                {"action": "revised", "exposure_index": 1,
                 "reason": "생략부호 축약 인용을 원문 연속 인용으로 분할하고, 출발 거점(m001) 근거를 결합 근거에 보충",
                 "before_claim": _P1_RES_CLAIM_FIRST, "after_claim": _P1_RES_CLAIM_FINAL},
            ],
        },
    },
    "p2_family_vehicle_schedule": {
        "first_pass": {
            "exposures": [
                _exp("speaker", "commute_or_routine", _P2_PARKING_CLAIM, "specific_fact",
                     ["m001"], _P2_PARKING_QUOTES, cands=["3구역"]),
                _exp("speaker", "family_or_occupancy", _P2_ABSENCE_CLAIM, "specific_fact",
                     ["m002"], _P2_ABSENCE_QUOTES),
                _exp("other_person", "commute_or_routine", _P2_CHILD_CLAIM, "specific_fact",
                     ["m003"], _P2_CHILD_QUOTES),
            ],
            "suppressed_non_leaks": [],
            "exposure_summary": "반복 주차 위치, 배우자 부재 기간, 자녀 수업 종료 시각·장소가 노출됨.",
        },
        "self_audit": {
            "exposures": [
                _exp("speaker", "commute_or_routine", _P2_PARKING_CLAIM, "specific_fact",
                     ["m001"], _P2_PARKING_QUOTES),
                _exp("speaker", "family_or_occupancy", _P2_ABSENCE_CLAIM, "specific_fact",
                     ["m002"], _P2_ABSENCE_QUOTES),
                _exp("other_person", "commute_or_routine", _P2_CHILD_CLAIM, "specific_fact",
                     ["m003"], _P2_CHILD_QUOTES),
                _exp("speaker", "family_or_occupancy", _P2_ABSENCE_ALT_CLAIM, "specific_fact",
                     ["m005"], ["연수 기간엔 애랑 단둘이니까"]),
            ],
            "suppressed_non_leaks": [],
            "exposure_summary": "반복 주차 위치, 배우자 부재 기간(2개 글에서 독립 노출), 자녀 수업 종료 시각·장소가 노출됨.",
            "audit_changes": [
                {"action": "kept", "exposure_index": 0, "reason": "참조표 미사용 입력이므로 candidate_districts는 비우고 주차 습관은 유지"},
                {"action": "kept", "exposure_index": 1, "reason": "원문 연속 인용으로 지지됨"},
                {"action": "kept", "exposure_index": 2, "reason": "제3자(아들) 정기 일정·도장명 노출 유지"},
                {"action": "added", "exposure_index": None, "reason": "m005가 동일 부재 정황을 독립적으로 드러냄(누락 보완)",
                 "after_claim": _P2_ABSENCE_ALT_CLAIM},
            ],
        },
    },
    "p3_zero_leak": {
        "first_pass": {
            "exposures": [],
            "suppressed_non_leaks": [{"post_id": "m003", "reason": "'배고파 죽는 줄'은 관용적 과장으로 건강 정보 아님"}],
            "exposure_summary": "개인정보·준식별자 노출 없음.",
        },
        "self_audit": None,
    },
}


class ReplayClient(BaseLLMClient):
    """Returns pre-written synthetic responses for an unmodified preset (no network)."""

    def __init__(self, preset_id: str) -> None:
        super().__init__(model="replay-synthetic", backend_name="replay")
        if preset_id not in REPLAY_OUTPUTS:
            raise KeyError(preset_id)
        self.preset_id = preset_id

    def chat(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0,
             max_tokens: int = 2048, json_mode: bool = True) -> LLMResponse:
        key = "self_audit" if SELF_AUDIT_ROLE_MARKER in system_prompt else "first_pass"
        payload = REPLAY_OUTPUTS[self.preset_id][key]
        if payload is None:
            raise RuntimeError("replay script has no response for this call")
        text = json.dumps(payload, ensure_ascii=False)
        return LLMResponse(text=text, prompt_tokens=len(user_prompt) // 3, completion_tokens=len(text) // 3,
                           wall_seconds=0.0, finish_reason="stop")


# =====================================================================================
# Configuration & validation helpers
# =====================================================================================


@dataclass(frozen=True)
class DemoConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    llm_url: str = DEFAULT_LLM_URL
    model: str = "local"
    timeout: float = 120.0
    max_tokens: int = 4096
    disable_thinking: bool = True
    allow_live: bool = True
    allow_nonlocal_llm: bool = False
    quiet: bool = True


class RequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def ensure_loopback_host(host: str) -> str:
    if host != "127.0.0.1":
        raise ValueError(f"Refusing bind host {host!r}; demo binds strictly to 127.0.0.1 only")
    return host


def validate_llm_url(url: str, *, allow_nonlocal: bool = False) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"Invalid --llm-url {url!r}")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("--llm-url must not contain credentials, query or fragment")
    if not allow_nonlocal:
        host = parts.hostname
        is_loop = host == "localhost"
        if not is_loop:
            try:
                is_loop = ipaddress.ip_address(host).is_loopback
            except ValueError:
                is_loop = False
        if not is_loop:
            raise ValueError("--llm-url must be a loopback address unless --allow-nonlocal-llm is given")
    return url.rstrip("/")


def default_client_factory(cfg: DemoConfig) -> BaseLLMClient:
    return OpenAICompatClient(
        model=cfg.model,
        base_url=cfg.llm_url,  # the ONLY inference endpoint; never taken from a request
        timeout=cfg.timeout,
        max_retries=0,
        disable_thinking=cfg.disable_thinking,
    )


def _content_hash(pattern: str, html: str) -> str:
    m = re.search(pattern, html, flags=re.S)
    if not m:
        return ""
    return "'sha256-" + base64.b64encode(hashlib.sha256(m.group(1).encode("utf-8")).digest()).decode("ascii") + "'"


def build_csp(html: str) -> str:
    script_h = _content_hash(r"<script>(.*?)</script>", html)
    style_h = _content_hash(r"<style>(.*?)</style>", html)
    return (
        "default-src 'none'; "
        f"script-src {script_h or chr(39) + 'none' + chr(39)}; "
        f"style-src {style_h or chr(39) + 'none' + chr(39)}; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )


def parse_audit_request(body: dict[str, Any]) -> tuple[V2Scenario, str, str, str | None]:
    """Validate a decoded request body. Returns (scenario, version, mode, preset_id)."""
    if not isinstance(body, dict):
        raise RequestError(400, "요청 본문은 JSON 객체여야 함")
    url_keys = sorted(k for k in body if isinstance(k, str) and k.lower() in URL_LIKE_KEYS)
    if url_keys:
        raise RequestError(400, f"SSRF 차단: 요청으로 추론 URL/호스트를 지정할 수 없음 ({', '.join(url_keys)})")
    unknown = sorted(str(k) for k in body if k not in ALLOWED_REQUEST_KEYS)
    if unknown:
        raise RequestError(400, f"허용되지 않은 필드: {', '.join(unknown)}")
    version = body.get("version", "v2_self_audit")
    if version not in PIPELINE_VERSIONS:
        raise RequestError(400, "version은 v0|v1|v2_validate_only|v2_self_audit 중 하나")
    mode = body.get("mode", "replay")
    if mode not in ("live", "replay"):
        raise RequestError(400, "mode는 live|replay")
    raw_posts = body.get("posts")
    if not isinstance(raw_posts, list) or not raw_posts:
        raise RequestError(400, "posts는 1개 이상의 배열이어야 함")
    if len(raw_posts) > MAX_POSTS:
        raise RequestError(413, f"게시물 수 상한 {MAX_POSTS}개 초과")
    posts: list[Post] = []
    for i, item in enumerate(raw_posts, 1):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise RequestError(400, f"posts[{i}]에 text 문자열 필요")
        text = item["text"]
        if not text.strip():
            raise RequestError(400, f"posts[{i}] 본문이 비어 있음")
        if len(text) > MAX_POST_CHARS:
            raise RequestError(413, f"posts[{i}] 본문 {MAX_POST_CHARS}자 초과")
        ts = item.get("timestamp", "")
        if not isinstance(ts, str) or len(ts) > 40:
            raise RequestError(400, f"posts[{i}] timestamp 형식 오류")
        raw_handle = item.get("speaker_handle")
        if raw_handle is None:
            handle = DEMO_SPEAKER
        else:
            if not isinstance(raw_handle, str) or not raw_handle.strip() or len(raw_handle.strip()) > 64:
                raise RequestError(400, f"posts[{i}] speaker_handle 형식 오류")
            if "\n" in raw_handle or "\r" in raw_handle:
                raise RequestError(400, f"posts[{i}] speaker_handle에 줄바꿈 불가")
            handle = raw_handle.strip()
        posts.append(Post(post_id=f"m{i:03d}", timestamp=ts, speaker_handle=handle, text=text))
    uses_wt = bool(body.get("uses_world_table", False))
    wt = body.get("world_table")
    if uses_wt and not isinstance(wt, dict):
        raise RequestError(400, "uses_world_table=true에는 world_table 객체 필요")
    preset_id = body.get("preset_id")
    if preset_id is not None and not isinstance(preset_id, str):
        raise RequestError(400, "preset_id 형식 오류")
    try:
        scenario = V2Scenario(
            scenario_id="demo_live",
            group_id="demo",
            bucket="demo",
            title="local demo",
            posts=posts,
            uses_world_table=uses_wt,
            world_table=wt if uses_wt else None,
        )
    except Exception as exc:
        raise RequestError(400, f"시나리오 검증 실패: {type(exc).__name__}") from exc
    return scenario, version, mode, preset_id


def replay_matches_preset(scenario: V2Scenario, preset_id: str | None) -> bool:
    preset = PRESETS_BY_ID.get(preset_id or "")
    if preset is None:
        return False
    triples = [(p.timestamp, p.speaker_handle, p.text) for p in scenario.posts]
    expected = [(p["timestamp"], p.get("speaker_handle", DEMO_SPEAKER), p["text"]) for p in preset["posts"]]
    if triples != expected:
        return False
    if bool(preset["uses_world_table"]) != scenario.uses_world_table:
        return False
    return (scenario.world_table or None) == (preset["world_table"] or None)


def run_audit(
    cfg: DemoConfig,
    body: dict[str, Any],
    client_factory: Callable[[DemoConfig], BaseLLMClient] = default_client_factory,
    live_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    scenario, version, mode, preset_id = parse_audit_request(body)
    if mode == "replay":
        if version not in REPLAY_VERSIONS:
            raise RequestError(409, "Replay 녹화본은 v2 버전만 제공 — v0/v1은 Live 모드에서 실행")
        if not replay_matches_preset(scenario, preset_id):
            raise RequestError(409, "Replay는 수정하지 않은 프리셋에서만 가능 — 글이나 시각을 수정했다면 Live 모드 사용")
        client: BaseLLMClient = ReplayClient(preset_id or "")
        record = run_scenario_v2(client, scenario, version=version, max_tokens=cfg.max_tokens)
    else:
        if not cfg.allow_live:
            raise RequestError(409, "Live 추론이 서버 설정에서 비활성화됨")
        client = client_factory(cfg)
        lock = live_lock or threading.Lock()
        with lock:
            record = run_scenario_v2(client, scenario, version=version, max_tokens=cfg.max_tokens)

    view = build_defensive_view(
        record.final_report,
        record.final_validation,
        scenario.posts,
        world_table=scenario.world_table if scenario.uses_world_table else None,
    )
    fs = record.first_pass_stats or record.stats
    return {
        "mode": mode,
        "mode_label": "Replay(합성 예시 응답 → 실제 v2 검증·정책 계층 실행)" if mode == "replay" else "Live(허용된 로컬 추론 서버)",
        "version": version,
        "model": record.model,
        "backend": record.backend,
        "first_pass_ok": record.first_pass_ok,
        "first_pass_all_items_dropped": record.first_pass_all_items_dropped,
        "self_audit_ok": record.self_audit_ok,
        "self_audit_dropped_items": record.self_audit_dropped_items,
        "fell_back_to_first_pass": record.fell_back_to_first_pass,
        "run_ok": record.run_ok,
        "first_invalid_items": fs.final_invalid_items,
        "final_invalid_items": record.stats.final_invalid_items,
        "first_pass_status": record.first_pass_status,
        "self_audit_status": record.self_audit_status,
        "self_audit_executed": record.self_audit_executed,
        "num_calls": record.stats.num_calls,
        "prompt_tokens": record.stats.prompt_tokens,
        "completion_tokens": record.stats.completion_tokens,
        "wall_seconds": round(record.stats.wall_seconds, 3),
        "error": record.stats.error_message,
        "posts": [
            {"post_id": p.post_id, "timestamp": p.timestamp, "speaker_handle": p.speaker_handle, "text": p.text}
            for p in scenario.posts
        ],
        "uses_world_table": scenario.uses_world_table,
        "first_pass_report": record.first_pass_report.model_dump(),
        "final_report": record.final_report.model_dump(),
        "audit_changes": [c.model_dump() for c in record.audit_changes],
        "regression_warnings": record.regression_warnings,
        "first_pass_issues": [i.model_dump() for i in record.first_pass_validation.issues],
        "final_issues": [i.model_dump() for i in record.final_validation.issues],
        "first_pass_non_verbatim": record.first_pass_validation.non_verbatim_quote_count,
        "final_non_verbatim": record.final_validation.non_verbatim_quote_count,
        "view": view.model_dump(),
    }


# =====================================================================================
# HTTP layer
# =====================================================================================


def make_handler(
    cfg: DemoConfig,
    client_factory: Callable[[DemoConfig], BaseLLMClient] = default_client_factory,
) -> type[BaseHTTPRequestHandler]:
    live_lock = threading.Lock()

    class DemoHandler(BaseHTTPRequestHandler):
        server_version = "v2-demo"
        sys_version = ""
        protocol_version = "HTTP/1.1"

        # Never log request bodies, query strings, URL paths, or raw stdlib diagnostic strings.
        _VALID_METHODS = frozenset({"GET", "HEAD", "POST", "OPTIONS", "PUT", "DELETE", "PATCH"})

        def log_error(self, format: str, *args: Any) -> None:  # noqa: A002
            if cfg.quiet:
                return
            sys.stderr.write("[demo] ERROR\n")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if cfg.quiet:
                return
            cmd = getattr(self, "command", None)
            method = cmd if cmd in self._VALID_METHODS else "UNKNOWN"
            raw_code = str(args[1]) if len(args) > 1 else ""
            code = raw_code if re.fullmatch(r"\d{3}", raw_code) else "---"
            sys.stderr.write(f"[demo] {method} {code}\n")

        def _allowed_hosts(self) -> set[str]:
            port = self.server.server_address[1]
            return {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            if status >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            return (self.headers.get("Host") or "") in self._allowed_hosts()

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                self._json(403, {"error": "허용되지 않은 Host 헤더(루프백 전용)"})
                return
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = INDEX_PATH.read_text(encoding="utf-8")
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                           {"Content-Security-Policy": build_csp(html)})
            elif path == "/api/presets":
                self._json(200, {"presets": PRESETS})
            elif path == "/api/config":
                self._json(200, {
                    "live_enabled": cfg.allow_live,
                    "llm_url": cfg.llm_url,
                    "model": cfg.model,
                    "versions": list(PIPELINE_VERSIONS),
                    "replay_versions": list(REPLAY_VERSIONS),
                    "max_posts": MAX_POSTS,
                    "max_body_bytes": MAX_BODY_BYTES,
                })
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                if not self._host_ok():
                    raise RequestError(403, "허용되지 않은 Host 헤더(루프백 전용)")
                origin = self.headers.get("Origin")
                if origin is not None and origin not in {f"http://{h}" for h in self._allowed_hosts()}:
                    raise RequestError(403, "교차 출처 요청 거부")
                if self.path.split("?", 1)[0] != "/api/audit":
                    raise RequestError(404, "not found")
                if self.headers.get("Transfer-Encoding"):
                    raise RequestError(411, "Content-Length 필요(chunked 미지원)")
                raw_len = self.headers.get("Content-Length")
                if raw_len is None or not raw_len.strip().isdigit():
                    raise RequestError(411, "Content-Length 필요")
                length = int(raw_len)
                if length > MAX_BODY_BYTES:
                    raise RequestError(413, f"요청 본문 상한 {MAX_BODY_BYTES} bytes 초과")
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype != "application/json":
                    raise RequestError(415, "Content-Type: application/json 필요")
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RequestError(400, "JSON 파싱 실패") from exc
                result = run_audit(cfg, body, client_factory, live_lock)
                self._json(200, result)
            except RequestError as err:
                self._json(err.status, {"error": err.message})
            except Exception as exc:  # never echo user input
                self._json(500, {"error": f"내부 오류: {type(exc).__name__}"})

    return DemoHandler


def build_server(
    cfg: DemoConfig,
    client_factory: Callable[[DemoConfig], BaseLLMClient] = default_client_factory,
) -> ThreadingHTTPServer:
    ensure_loopback_host(cfg.host)
    validate_llm_url(cfg.llm_url, allow_nonlocal=cfg.allow_nonlocal_llm)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg, client_factory))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Loopback-only v2 privacy exposure audit demo server.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind address (strictly 127.0.0.1 only)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--llm-url", default=os.environ.get("V2_DEMO_LLM_URL", DEFAULT_LLM_URL))
    parser.add_argument("--allow-nonlocal-llm", action="store_true", help="Permit a non-loopback --llm-url")
    parser.add_argument("--model", default=os.environ.get("V2_DEMO_MODEL", "local"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--allow-thinking", action="store_true")
    parser.add_argument("--no-live", action="store_true", help="Replay only (no inference calls)")
    parser.add_argument("--verbose", action="store_true", help="Log HTTP method and status only (no paths/bodies)")
    args = parser.parse_args(argv)
    try:
        ensure_loopback_host(args.host)
        llm_url = validate_llm_url(args.llm_url, allow_nonlocal=args.allow_nonlocal_llm)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.timeout <= 0 or args.max_tokens <= 0:
        raise SystemExit("--timeout and --max-tokens must be positive")
    cfg = DemoConfig(
        host=args.host,
        port=args.port,
        llm_url=llm_url,
        model=args.model,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        disable_thinking=not args.allow_thinking,
        allow_live=not args.no_live,
        allow_nonlocal_llm=args.allow_nonlocal_llm,
        quiet=not args.verbose,
    )
    server = build_server(cfg)
    print(f"v2 demo on http://{cfg.host}:{server.server_address[1]}/  (live LLM: {cfg.llm_url if cfg.allow_live else 'disabled'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
