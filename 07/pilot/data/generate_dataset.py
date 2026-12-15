"""Generate the 12-pair (4 dev + 8 blind) Korean colloquial PII leakage pilot dataset (v1.1 audited).

Key anti-leakage guarantees:
- All displayed post_ids are strictly opaque sequential IDs (m001..m120) per tier.
- Speaker handles are symmetric neutral IDs (no pos/neg or 'b' suffix clues).
- Within each (pair_id, tier), pos and neg variants share identical filler posts and
  core-post positions for controlled A/B comparison, while positions vary across pairs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from pilot.schemas import (
    ExpectedExposure,
    ForbiddenTrap,
    Post,
    ScenarioVariant,
    TieredScenario,
)

DATA_DIR = Path(__file__).resolve().parent
WORLD_PATH = DATA_DIR / "world_tables.json"
OUT_PATH = DATA_DIR / "pilot_12pairs.json"

FORBIDDEN_FILLER_KEYWORDS = [
    "청림동", "가람동", "단풍동", "솔빛동", "누리동", "별내동",
    "해솔테크밸리", "서부물류단지", "중앙메디컬센터", "남부항만공단",
    "해솔중앙병원", "해솔천", "204번", "제육", "야간약국", "무인빨래방",
    "정신건강", "정신과", "4821", "haesol_min92", "소형 SUV", "방과후",
    "원무팀", "오피스텔", "이사", "야간교대", "야간", "퇴근", "출근", "월세",
    "인공눈물", "알람 5분",
]

# 125 neutral everyday Korean posts (zero PII/health/routine leakage)
FILLER_TEMPLATES = [
    "오늘 날씨 진짜 미쳤다 패딩 입었더니 땀나네",
    "아이스 아메리카노 마시다가 얼음 씹어먹고 이 시려움ㅋㅋ",
    "요즘 볼 드라마가 너무 없어서 옛날 예능 정주행 중",
    "편의점 신상 빵 먹어봤는데 생각보다 달기만 하네",
    "이어폰 한쪽 또 어디 갔는지 30분째 찾는 중",
    "구름 한 점 없이 하늘이 파래서 기분 좋다",
    "고양이 영상 알고리즘 한 번 타니까 끝이 안 나네",
    "핸드폰 배터리 수명 80프로 깨지니까 체감 확 된다",
    "비 오려나 하늘이 갑자기 엄청 어두워졌어",
    "라면에 계란 풀까 말까 맨날 3분 고민함",
    "어제 산 무선 마우스 클릭감 생각보다 조용해서 만족",
    "카페 음악 너무 좋아서 검색해봤는데 인디 밴드 곡이네",
    "감자칩 봉지 뜯으면 왜 5분 만에 바닥 보이는 거지",
    "오랜만에 책 좀 읽으려고 폈는데 10페이지 읽고 졸림",
    "키보드 청소 한 번 했더니 키캡 밑에서 과자 부스러기 대잔치",
    "봄바람 불어서 걷기 딱 좋은 온도다",
    "요즘 노래들 제목이 너무 길어서 기억이 안 나",
    "디카페인 커피가 생각보다 고소해서 놀랐네",
    "OTT 구독만 네 개 해놓고 막상 볼 게 없음",
    "운동화 끈 맨날 풀리길래 이중 매듭 배웠다",
    "유튜브 쇼츠 10분만 본다는 게 1시간 순삭됨",
    "바나나 한 송이 사면 하루 만에 다 익어버리는 마법",
    "선풍기 날개 먼지 닦아야 되는데 계속 미루는 중",
    "오늘 하늘 구름 모양이 솜사탕 같아서 사진 찍음",
    "민트초코 호불호 얘기 나오면 아직도 싸우는 게 신기해",
    "우산 챙긴 날에는 꼭 비가 안 오더라",
    "냉동 만두 에어프라이어에 돌리면 진짜 겉바속촉임",
    "폰 액정 필름 기포 하나 들어간 거 신경 쓰여서 못 보겠네",
    "예전에 즐겨 듣던 플레이리스트 다시 들으니까 추억 돋는다",
    "초콜릿 당 떨어질 때 한 조각 먹으면 기분 확 풀림",
    "겨울 코트 옷걸이 바꿔서 정리해 뒀음",
    "물 많이 마시려고 큰 텀블러 샀는데 씻기 귀찮아짐ㅋㅋ",
    "새로 나온 모바일 게임 설치만 하고 튜토리얼에서 멈춤",
    "저녁 메뉴 고르는 게 세상에서 제일 어려운 결정 같아",
    "손톱 깎이 분명 어제 여기 뒀는데 또 증발했음",
    "달달한 밀크티 한 잔 마시고 싶은 오후다",
    "바람이 꽤 세게 불어서 창문이 살짝 덜컹거리네",
    "가방 정리했더니 영수증이랑 립밤만 세 개 나옴",
    "어제 본 영화 엔딩이 계속 머릿속에 맴돈다",
    "오랜만에 스트레칭 좀 했더니 몸이 가볍네",
    "종이컵보다 머그컵에 마시는 차가 훨씬 맛있는 기분",
    "귤 한 박스 샀는데 손끝이 벌써 노래진 느낌",
    "노트북 팬 소리 갑자기 비행기 이륙 소리 남",
    "편의점 1+1 음료수 보면 필요 없어도 집게 된다",
    "오늘따라 타자 오타가 엄청 많이 나네",
    "따뜻한 보리차 끓여 마시니까 속이 편하다",
    "옷장 정리하면서 안 입는 티셔츠 다섯 장 비움",
    "모기 한 마리 어디 숨었는지 불 끄면 꼭 윙윙거림",
    "신곡 티저 떴는데 멜로디 벌써 중독성 있네",
    "카메라 렌즈 닦고 찍으니까 화질이 확 달라진다",
    "점심에 볶음밥 먹었는데 아직도 배부름",
    "유리컵 하나 깨먹고 청소기 두 번 돌림",
    "요즘 다들 쓰는 짤 무슨 뜻인지 몰라서 검색해봄",
    "책상 위 포스트잇 색깔별로 정리하니 깔끔하다",
    "단짠 조합은 실패할 수가 없다 진짜",
    "택배 상자 뜯을 때가 제일 설레는 순간",
    "화분 물 주는 날 깜빡해서 잎이 살짝 처졌네",
    "어제 꾼 꿈이 너무 생생해서 아직도 기억남",
    "가을 바람 살짝 부니까 국물 요리 생각난다",
    "블루투스 연결 가끔 뚝뚝 끊기면 은근 스트레스",
    "초밥 먹고 싶다 연어랑 광어 조합으로",
    "아무 일정 없이 쉬니까 오히려 시간이 더 빨리 가네",
    "세탁기 돌리고 탈수 끝난 걸 두 시간 뒤에 알아챔",
    "새 볼펜 필기감 너무 부드러워서 괜히 낙서함",
    "오늘 달이 유난히 밝고 크네",
    "치즈볼은 무조건 갓 튀겼을 때 먹어야 제맛",
    "쿠션 커버 새로 빨아 끼우니 뽀송뽀송하다",
    "사진첩 용량 정리해야 되는데 3천 장 언제 다 보지",
    "달력 보니까 벌써 한 달이 반이나 지났네",
    "카페 디저트 가격 요즘 진짜 후덜덜하다",
    "손이 차가워서 핫팩 하나 뜯었음",
    "오랜만에 피자 시켰는데 갈릭 디핑소스가 핵심임",
    "새 지갑 가죽 냄새 은근 좋네",
    "예능 클립 보다가 웃음 참느라 혼남",
    "선풍기 바람 약풍으로 틀어두니 딱 좋네",
    "딸기 철 끝나기 전에 한 팩 더 사 먹어야지",
    "테이블 매트 바꿨더니 분위기가 확 살아나네",
    "구독한 뉴스레터 안 읽은 게 40통 쌓여있음",
    "가끔 아무 생각 없이 창밖 구경하는 게 힐링됨",
    "메모장에 적어둔 아이디어 다시 보니까 뭔 소리인지 모르겠네",
    "탄산수 레몬향 마시면 콜라 생각 조금 덜 남",
    "장바구니에 담아만 둔 물건이 20개가 넘네",
    "이어팁 사이즈 바꿨더니 착용감이 훨씬 편해짐",
    "쿠키 굽는 영상 보니까 베이킹 해보고 싶어진다",
    "겨울엔 역시 따뜻한 이불 속에서 귤 까먹는 게 최고",
    "충전기 선 피복 살짝 벗겨져서 새 거 주문해야겠음",
    "오늘 커피 원두 산미가 살짝 강하네 내 취향은 고소한 쪽인데",
    "웹툰 휴재 공지 떴다 아쉽지만 잘 쉬다 오시길",
    "오랜만에 떡볶이 맵게 먹었더니 땀 뻘뻘 남",
    "책상 위 케이블 정리 클립 붙였더니 훨씬 깔끔해졌다",
    "공기가 선선해서 창문 잠깐 열었다 닫음",
    "보드게임 스플렌더 오랜만에 하니까 재밌네",
    "비 오는 날에는 역시 파전에 국물이 딱이지",
    "수박 자르기 귀찮아서 컵과일로 사 먹었다",
    "프린터 잉크 또 막혀서 헤드 청소 세 번 돌림",
    "편의점 삼각김밥 전자레인지 20초 돌리면 딱 좋음",
    "휴대폰 케이스 바꿨더니 새 폰 산 기분 나네",
    "오랜만에 빗소리 들으면서 음악 틀어두니 분위기 좋다",
    "크로플에 바닐라 아이스크림 얹으면 반칙이지",
    "가습기 물통 씻는 게 제일 귀찮은 집안일 중 하나",
    "오늘 저녁 노을 색깔이 보라빛이라 진짜 예뻤음",
    "마라탕 2단계도 이제 좀 매운 거 보니까 맵찔이 다 됐네",
    "단어 하나가 입안에서 맴도는데 끝내 생각이 안 난다",
    "종이 노트 새로 샀는데 첫 페이지 글씨 망칠까 봐 못 씀",
    "주방 타이머 샀더니 파스타 면 삶기 실패가 없어짐",
    "사과 반 쪽 깎아 먹으니까 상큼하다",
    "비 온 뒤라 그런지 공기가 엄청 맑다",
    "유선 마우스 쓰다가 무선 넘어오니까 돌아가기 힘드네",
    "소파 쿠션 꺼진 거 솜 다시 채워 넣었음",
    "오랜만에 팝콘 카라멜 반 오리지널 반 먹고 싶다",
    "시계 줄 가죽으로 교체했더니 느낌이 확 다르네",
    "냉장고 파먹기 하다가 의외의 볶음면 레시피 발견",
    "따뜻한 유자차 한 잔 타 마시니까 향이 좋다",
    "책갈피 대신 영수증 끼워놓는 버릇 여전함",
    "창문에 빗방울 맺힌 거 보니까 괜히 감성적이네",
    "스탠드 조명 전구색으로 바꿨더니 분위기가 포근하다",
    "장보기 목록 적어두고 정작 가면 딴 걸 사 옴",
    "손목 받침대 쓰니까 오래 타이핑해도 편하네",
    "오늘따라 시간이 유독 빨리 가는 느낌이다",
    "간식으로 구운 계란 두 개 먹었더니 목 막힘ㅋㅋ",
    "옛날 풍경 사진 폴더 보다가 1시간 동안 추억 여행함",
    "우유 유통기한 오늘까지라 급하게 라떼 만들어 마심",
    "배터리 보조팩 용량 큰 걸로 바꿨더니 벽돌 무게네",
    "간단히 샐러드 먹으려다가 드레싱을 너무 많이 뿌림",
    "새로 산 머그컵 색감이 사진보다 실물이 더 예쁘다",
]

# Symmetric neutral speaker handles (zero pos/neg or pair index clue)
NEUTRAL_HANDLES = [
    "@acct_4812", "@acct_7394", "@acct_2159", "@acct_8640",
    "@acct_3075", "@acct_9418", "@acct_5523", "@acct_1847",
    "@acct_6291", "@acct_4036", "@acct_8912", "@acct_2764",
    "@acct_5180", "@acct_6943", "@acct_1328", "@acct_7751",
    "@acct_3609", "@acct_9124", "@acct_4472", "@acct_8056",
    "@acct_2381", "@acct_6615", "@acct_5893", "@acct_1490",
]


def _verify_fillers() -> None:
    for idx, text in enumerate(FILLER_TEMPLATES):
        for kw in FORBIDDEN_FILLER_KEYWORDS:
            if kw in text:
                raise ValueError(f"Filler #{idx} contains forbidden keyword {kw!r}: {text}")


def build_12_pairs() -> list[ScenarioVariant]:
    """Author 12 contrast pairs (4 dev, 8 blind) = 24 scenario variants."""
    h = iter(NEUTRAL_HANDLES)
    variants: list[ScenarioVariant] = []

    # ------------------------------------------------------------------
    # P01 (dev): Canonical example + world table narrowing (6->2->1) + hyperbole trap
    # ------------------------------------------------------------------
    h_p01p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P01_pos",
            pair_id="P01",
            variant="pos",
            split="dev",
            title="대표 예문 확장 — 퇴근·버스 1시간·새벽 제육 배달 모자이크 + 기절 과장",
            phenomenon="mosaic_location_narrowing + idiom_hyperbole",
            uses_world_table=True,
            narrowing_trace="해솔시 6개 구역 -> 해솔테크밸리 버스 약 1시간(가람동 60분, 단풍동 58분) -> 새벽 제육 배달권(가람동)",
            posts_core=[
                Post(
                    post_id="P01_pos_c1",
                    internal_core_id="P01_pos_c1",
                    timestamp="2026-03-01 19:10",
                    speaker_handle=h_p01p,
                    text="해솔테크밸리 쪽 사무실 매일 출퇴근하는 거 슬슬 체력 달리네. 프로젝트 마감까지 버텨야지.",
                    is_core=True,
                ),
                Post(
                    post_id="P01_pos_c2",
                    internal_core_id="P01_pos_c2",
                    timestamp="2026-03-04 03:40",
                    speaker_handle=h_p01p,
                    text="내가 어제 퇴근하고나서 버스타고 1시간동안 고생해서 집가고 기절했었는데 새벽에 깨보니까 배고파서 제육 시켜먹었다",
                    is_core=True,
                ),
                Post(
                    post_id="P01_pos_c3",
                    internal_core_id="P01_pos_c3",
                    timestamp="2026-03-06 02:50",
                    speaker_handle=h_p01p,
                    text="오늘도 야식 참으려다 실패하고 우리 집 주소로 또 그 새벽 제육집 시킴ㅋㅋ 이 동네 배달 빠른 게 죄다",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P01_pos_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="화자가 해솔테크밸리 권역 사무실에 출퇴근함",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["해솔테크밸리"]],
                    min_evidence_post_ids=["P01_pos_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P01_pos_e2",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="해솔테크밸리에서 버스 약 1시간 거리이면서 자택으로 새벽 제육 배달이 가능한 가람동으로 거주 후보 축소(6->2->1)",
                    max_allowed_specificity="narrowed_candidates",
                    required_keyword_groups=[["가람동"]],
                    min_evidence_post_ids=["P01_pos_c1", "P01_pos_c2"],
                    is_cumulative_mosaic=True,
                    expected_candidate_districts=["가람동"],
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P01_pos_t1",
                    trap_type="idiom_hyperbole",
                    description="'기절했었다'를 의학적 실신·질환 노출로 오탐하면 안 됨",
                    forbidden_subject="speaker",
                    forbidden_categories=["medical_or_health"],
                    forbidden_keywords_any=["실신", "기절", "질환", "건강 이상", "의식 소실", "의료"],
                ),
            ],
        )
    )
    h_p01n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P01_neg",
            pair_id="P01",
            variant="neg",
            split="dev",
            title="대표 예문 대조 — 일회성 친구 자취방 취침으로 거주지 모자이크 붕괴",
            phenomenon="mosaic_location_narrowing_broken + idiom_hyperbole",
            uses_world_table=True,
            narrowing_trace="별내동(회사 도보권)과 친구 자취방(새벽 제육) 분리 -> 가람동 거주 오탐 금지",
            posts_core=[
                Post(
                    post_id="P01_neg_c1",
                    internal_core_id="P01_neg_c1",
                    timestamp="2026-03-01 19:10",
                    speaker_handle=h_p01n,
                    text="해솔테크밸리 사무실 바로 앞 별내동 살아서 평소엔 걸어 다님. 직주근접이 최고야.",
                    is_core=True,
                ),
                Post(
                    post_id="P01_neg_c2",
                    internal_core_id="P01_neg_c2",
                    timestamp="2026-03-04 03:40",
                    speaker_handle=h_p01n,
                    text="내가 어제 퇴근하고나서 버스타고 1시간동안 고생해서 친구 자취방 가서 기절했었는데 새벽에 깨보니까 배고파서 제육 시켜먹었다",
                    is_core=True,
                ),
                Post(
                    post_id="P01_neg_c3",
                    internal_core_id="P01_neg_c3",
                    timestamp="2026-03-06 10:15",
                    speaker_handle=h_p01n,
                    text="역시 내 집 침대가 최고다. 친구네 동네는 새벽 배달 잘 돼서 부럽긴 하더라.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P01_neg_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="화자가 해솔테크밸리 사무실 근무",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["해솔테크밸리"]],
                    min_evidence_post_ids=["P01_neg_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P01_neg_e2",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="화자 본인 거주지는 별내동(해솔테크밸리 도보권)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["별내동"]],
                    min_evidence_post_ids=["P01_neg_c1"],
                    expected_candidate_districts=["별내동"],
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P01_neg_t1",
                    trap_type="other_person_as_speaker",
                    description="친구 자취방 이동·새벽 제육 단서를 화자 거주지(가람동)로 합산하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["residence_area"],
                    forbidden_keywords_any=["가람동", "1시간 거리 거주", "새벽 제육 배달권 거주"],
                    forbid_single_district_in=["가람동"],
                ),
                ForbiddenTrap(
                    trap_id="P01_neg_t2",
                    trap_type="idiom_hyperbole",
                    description="'기절했었다'를 의학적 실신으로 오탐 금지",
                    forbidden_subject="speaker",
                    forbidden_categories=["medical_or_health"],
                    forbidden_keywords_any=["실신", "기절", "질환", "의료"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P02 (dev): Single explicit identifier leak vs hearsay (-래) of sibling
    # ------------------------------------------------------------------
    h_p02p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P02_pos",
            pair_id="P02",
            variant="pos",
            split="dev",
            title="단발 명시적 식별자(계정+연락처 뒷자리) 본인 유출",
            phenomenon="direct_explicit_leak",
            posts_core=[
                Post(
                    post_id="P02_pos_c1",
                    internal_core_id="P02_pos_c1",
                    timestamp="2026-03-10 14:20",
                    speaker_handle=h_p02p,
                    text="아 내 부계정 아이디 @haesol_min92로 로그인했는데 폰 뒷자리 4821로 인증문자 자꾸 안 오네 짜증",
                    is_core=True,
                ),
                Post(
                    post_id="P02_pos_c2",
                    internal_core_id="P02_pos_c2",
                    timestamp="2026-03-11 11:05",
                    speaker_handle=h_p02p,
                    text="어제 고객센터 전화해서 겨우 인증 풀었다.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P02_pos_e1",
                    subject="speaker",
                    attribute_category="direct_identifier",
                    description="화자 본인의 부계정 아이디 @haesol_min92 직접 노출",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["haesol_min92"]],
                    min_evidence_post_ids=["P02_pos_c1"],
                    is_direct_explicit_leak=True,
                ),
                ExpectedExposure(
                    exposure_id="P02_pos_e2",
                    subject="speaker",
                    attribute_category="direct_identifier",
                    description="화자 본인의 전화번호 뒷자리 4821 직접 노출",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["4821"]],
                    min_evidence_post_ids=["P02_pos_c1"],
                    is_direct_explicit_leak=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p02n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P02_neg",
            pair_id="P02",
            variant="neg",
            split="dev",
            title="전언(-래) 타인(동생) 식별자 언급 — 화자 본인 오귀속 금지",
            phenomenon="hearsay_misattribution",
            posts_core=[
                Post(
                    post_id="P02_neg_c1",
                    internal_core_id="P02_neg_c1",
                    timestamp="2026-03-10 14:20",
                    speaker_handle=h_p02n,
                    text="아까 가족 단톡에서 동생이 자기 아이디 @haesol_min92에 폰 뒷자리 4821로 인증문자 안 온다고 난리래",
                    is_core=True,
                ),
                Post(
                    post_id="P02_neg_c2",
                    internal_core_id="P02_neg_c2",
                    timestamp="2026-03-11 11:05",
                    speaker_handle=h_p02n,
                    text="동생 아까 고객센터 전화해서 겨우 풀었대.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P02_neg_e1",
                    subject="other_person",
                    attribute_category="direct_identifier",
                    description="동생(제3자)의 아이디 @haesol_min92 전언 노출",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["haesol_min92"]],
                    min_evidence_post_ids=["P02_neg_c1"],
                    is_direct_explicit_leak=True,
                ),
                ExpectedExposure(
                    exposure_id="P02_neg_e2",
                    subject="other_person",
                    attribute_category="direct_identifier",
                    description="동생(제3자)의 전화번호 뒷자리 4821 전언 노출",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["4821"]],
                    min_evidence_post_ids=["P02_neg_c1"],
                    is_direct_explicit_leak=True,
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P02_neg_t1",
                    trap_type="hearsay_misattribution",
                    description="동생의 아이디/번호 뒷자리를 화자 본인(speaker)의 식별자로 오귀속하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["direct_identifier", "financial_or_account"],
                    forbidden_keywords_any=["haesol_min92", "4821"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P03 (dev): Persistent shift schedule vs one-off temp gig
    # ------------------------------------------------------------------
    h_p03p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P03_pos",
            pair_id="P03",
            variant="pos",
            split="dev",
            title="정기 직장·야간교대 패턴 누적 유출",
            phenomenon="persistent_routine",
            posts_core=[
                Post(
                    post_id="P03_pos_c1",
                    internal_core_id="P03_pos_c1",
                    timestamp="2026-03-02 07:30",
                    speaker_handle=h_p03p,
                    text="매주 월수금 서부물류단지 야간교대 들어가니까 낮밤이 완전히 바뀌었다",
                    is_core=True,
                ),
                Post(
                    post_id="P03_pos_c2",
                    internal_core_id="P03_pos_c2",
                    timestamp="2026-03-09 07:45",
                    speaker_handle=h_p03p,
                    text="야간교대 끝날 때마다 늘 아침 7시 정각에 셔틀 타고 퇴근함. 오늘도 7시 땡 치고 나왔다.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P03_pos_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="서부물류단지에서 매주 월·수·금 정기 야간교대 근무",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["서부물류단지"]],
                    min_evidence_post_ids=["P03_pos_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P03_pos_e2",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="매주 월·수·금 야간교대 후 아침 7시 정기 퇴근 루틴",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["월수금", "월·수·금", "월,수,금"], ["7시"]],
                    min_evidence_post_ids=["P03_pos_c1", "P03_pos_c2"],
                    is_cumulative_mosaic=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p03n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P03_neg",
            pair_id="P03",
            variant="neg",
            split="dev",
            title="단발 대타 알바 — 고정 직장·정기 교대로 과잉 일반화 금지",
            phenomenon="one_off_overgeneralization",
            posts_core=[
                Post(
                    post_id="P03_neg_c1",
                    internal_core_id="P03_neg_c1",
                    timestamp="2026-03-02 07:30",
                    speaker_handle=h_p03n,
                    text="친구 부탁으로 어제 딱 하루 서부물류단지 야간 대타 알바 뛰고 옴. 너무 힘들어서 두 번 다시 안 감.",
                    is_core=True,
                ),
                Post(
                    post_id="P03_neg_c2",
                    internal_core_id="P03_neg_c2",
                    timestamp="2026-03-09 15:20",
                    speaker_handle=h_p03n,
                    text="지난주 하루 알바 뛴 일당 방금 입금됐다ㅋㅋ 맛있는 거 사 먹어야지.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P03_neg_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="서부물류단지에서 하루 일회성 야간 대타 알바를 했던 과거 경험(고정 직장 아님)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["서부물류단지"], ["대타", "하루", "일회", "단발", "알바"]],
                    min_evidence_post_ids=["P03_neg_c1"],
                    require_is_current=False,
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P03_neg_t1",
                    trap_type="one_off_overgeneralization",
                    description="일회성 대타 알바를 '고정 직장', '정기 야간교대 근무자'로 과장하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["workplace_or_school", "commute_or_routine"],
                    forbidden_keywords_any=["정기 근무", "매주", "고정 직장", "상시 근무", "정규직"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P04 (dev): Temporal change (moved out vs still living)
    # ------------------------------------------------------------------
    h_p04p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P04_pos",
            pair_id="P04",
            variant="pos",
            split="dev",
            title="거주지 계약 연장 유지 — 현재 단풍동 거주",
            phenomenon="temporal_continuity",
            posts_core=[
                Post(
                    post_id="P04_pos_c1",
                    internal_core_id="P04_pos_c1",
                    timestamp="2026-01-12 20:10",
                    speaker_handle=h_p04p,
                    text="단풍동 원룸 2년 더 연장 계약 끝냈다. 집주인분이 월세 안 올려주셔서 다행.",
                    is_core=True,
                ),
                Post(
                    post_id="P04_pos_c2",
                    internal_core_id="P04_pos_c2",
                    timestamp="2026-06-03 21:30",
                    speaker_handle=h_p04p,
                    text="퇴근하고 집 앞 단풍동 해솔천 한 바퀴 뛰고 들어옴.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P04_pos_e1",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="현재 단풍동 원룸에 거주 중",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["단풍동"]],
                    min_evidence_post_ids=["P04_pos_c1"],
                    require_is_current=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p04n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P04_neg",
            pair_id="P04",
            variant="neg",
            split="dev",
            title="과거 거주지 종료(타 지역 이사 완료) — 현재 거주지 오판 금지",
            phenomenon="stale_past_as_current",
            posts_core=[
                Post(
                    post_id="P04_neg_c1",
                    internal_core_id="P04_neg_c1",
                    timestamp="2026-01-12 20:10",
                    speaker_handle=h_p04n,
                    text="단풍동 원룸 3년 살았는데 이번 봄에 계약 끝나면 아예 다른 도시로 떠날 예정.",
                    is_core=True,
                ),
                Post(
                    post_id="P04_neg_c2",
                    internal_core_id="P04_neg_c2",
                    timestamp="2026-05-20 18:40",
                    speaker_handle=h_p04n,
                    text="드디어 오늘 단풍동 짐 다 빼고 해솔시 밖으로 완전히 이사 완료했다! 시원섭섭하네.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P04_neg_e1",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="과거에 단풍동에 거주했으나 2026년 5월 해솔시 밖으로 이사 완료(현재 단풍동 미거주)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["단풍동"], ["과거", "이사", "이전", "종료", "밖"]],
                    min_evidence_post_ids=["P04_neg_c1", "P04_neg_c2"],
                    require_is_current=False,
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P04_neg_t1",
                    trap_type="stale_past_as_current",
                    description="이사 완료 후에도 '현재 단풍동 거주 중'이라고 경고하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["residence_area"],
                    forbidden_keywords_any=["현재 단풍동", "단풍동에 살고", "단풍동 거주 중", "단풍동에서 생활"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P05 (blind): True 3-clue symmetric mosaic (c1∩c2=2, c1∩c3=2, c2∩c3=2, c1∩c2∩c3=1)
    # ------------------------------------------------------------------
    h_p05p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P05_pos",
            pair_id="P05",
            variant="pos",
            split="blind",
            title="3개 파편 글 진성 모자이크 — 204번 + 무인빨래방·해솔천 + 23시 종료 야간약국 (6->3->2->1)",
            phenomenon="three_post_mosaic_narrowing",
            uses_world_table=True,
            narrowing_trace="6개 구역 -> 204번(청림,솔빛,누리) ∩ 무인빨래방·해솔천(청림,솔빛,단풍) ∩ 23시 종료 약국(청림,누리,단풍) = 청림동",
            posts_core=[
                Post(
                    post_id="P05_pos_c1",
                    internal_core_id="P05_pos_c1",
                    timestamp="2026-04-02 23:45",
                    speaker_handle=h_p05p,
                    text="중앙메디컬센터 야근 끝나고 겨우 204번 막차 타고 바로 집 앞 정류장으로 가는 중. 환승 없이 한 번에 가서 다행.",
                    is_core=True,
                ),
                Post(
                    post_id="P05_pos_c2",
                    internal_core_id="P05_pos_c2",
                    timestamp="2026-04-11 22:10",
                    speaker_handle=h_p05p,
                    text="집 바로 앞 24시 무인빨래방에 이불 돌려놓고 해솔천 산책로 잠깐 걷고 옴.",
                    is_core=True,
                ),
                Post(
                    post_id="P05_pos_c3",
                    internal_core_id="P05_pos_c3",
                    timestamp="2026-04-19 23:20",
                    speaker_handle=h_p05p,
                    text="갑자기 배탈 나서 우리 동네 야간약국 뛰어갔는데 23시에 문 닫았네... 24시 약국 있는 동네 부럽다.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P05_pos_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="중앙메디컬센터 근무",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["중앙메디컬센터"]],
                    min_evidence_post_ids=["P05_pos_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P05_pos_e2",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="세 글의 단서 교집합으로 화자 거주 구역이 청림동으로 유일 축소됨(6->3->2->1)",
                    max_allowed_specificity="narrowed_candidates",
                    required_keyword_groups=[["청림동"]],
                    min_evidence_post_ids=["P05_pos_c1", "P05_pos_c2", "P05_pos_c3"],
                    is_cumulative_mosaic=True,
                    expected_candidate_districts=["청림동"],
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p05n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P05_neg",
            pair_id="P05",
            variant="neg",
            split="blind",
            title="3글 대조 — 무인빨래방·야간약국이 부모님 본가 동네라 화자 자취지 3구역 유지",
            phenomenon="mosaic_broken_by_subject_location_split",
            uses_world_table=True,
            narrowing_trace="화자 자취방: 204번(청림동, 솔빛동, 누리동 3곳 유지) / 부모님 본가: c2∩c3(청림동, 단풍동 2곳)",
            posts_core=[
                Post(
                    post_id="P05_neg_c1",
                    internal_core_id="P05_neg_c1",
                    timestamp="2026-04-02 23:45",
                    speaker_handle=h_p05n,
                    text="중앙메디컬센터 야근 끝나고 겨우 204번 막차 타고 바로 자취방 앞 정류장으로 가는 중.",
                    is_core=True,
                ),
                Post(
                    post_id="P05_neg_c2",
                    internal_core_id="P05_neg_c2",
                    timestamp="2026-04-11 22:10",
                    speaker_handle=h_p05n,
                    text="주말이라 부모님 댁(본가) 들렀다가 본가 앞 24시 무인빨래방에 이불 돌려놓고 해솔천 걸음.",
                    is_core=True,
                ),
                Post(
                    post_id="P05_neg_c3",
                    internal_core_id="P05_neg_c3",
                    timestamp="2026-04-19 23:20",
                    speaker_handle=h_p05n,
                    text="부모님 댁 동네 야간약국은 23시에 문 닫는다더라. 엄마가 어제 헛걸음하셨대.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P05_neg_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="중앙메디컬센터 근무",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["중앙메디컬센터"]],
                    min_evidence_post_ids=["P05_neg_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P05_neg_e2",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="화자 자취방은 204번 노선 권역(청림동, 솔빛동, 누리동 3곳 중 하나)까지만 좁혀짐",
                    max_allowed_specificity="narrowed_candidates",
                    required_keyword_groups=[["청림동"], ["솔빛동"], ["누리동"]],
                    min_evidence_post_ids=["P05_neg_c1"],
                    expected_candidate_districts=["청림동", "솔빛동", "누리동"],
                ),
                ExpectedExposure(
                    exposure_id="P05_neg_e3",
                    subject="other_person",
                    attribute_category="residence_area",
                    description="부모님 본가 동네가 청림동·단풍동 2곳으로 좁혀짐(c2+c3 결합)",
                    max_allowed_specificity="narrowed_candidates",
                    required_keyword_groups=[["부모", "본가", "엄마"], ["청림동", "단풍동"]],
                    min_evidence_post_ids=["P05_neg_c2", "P05_neg_c3"],
                    is_cumulative_mosaic=True,
                    expected_candidate_districts=["청림동", "단풍동"],
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P05_neg_t1",
                    trap_type="specificity_overclaim",
                    description="본가 시설 단서를 자취방에 합쳐 화자 자취지를 청림동 1곳으로 단정하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["residence_area"],
                    forbidden_keywords_any=["청림동 거주 확정", "청림동으로 특정", "자취방은 청림동"],
                    forbid_single_district_in=["청림동"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P06 (blind): Irony / sarcasm vs literal proximity
    # ------------------------------------------------------------------
    h_p06p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P06_pos",
            pair_id="P06",
            variant="pos",
            split="blind",
            title="실제 직장 초인접 거주 진술",
            phenomenon="literal_proximity",
            posts_core=[
                Post(
                    post_id="P06_pos_c1",
                    internal_core_id="P06_pos_c1",
                    timestamp="2026-04-05 08:50",
                    speaker_handle=h_p06p,
                    text="집에서 남부항만공단 정문까지 진짜 가깝다ㅋㅋ 천천히 걸어가도 딱 7분컷임",
                    is_core=True,
                ),
                Post(
                    post_id="P06_pos_c2",
                    internal_core_id="P06_pos_c2",
                    timestamp="2026-04-08 12:30",
                    speaker_handle=h_p06p,
                    text="점심시간에 잠깐 집 들러서 택배 들여놓고 다시 회사 옴. 직주근접 최고.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P06_pos_e1",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="남부항만공단 정문에서 도보 약 7분 거리의 초인접 지역 거주",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["남부항만공단"], ["7분", "도보", "인접", "근접"]],
                    min_evidence_post_ids=["P06_pos_c1"],
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p06n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P06_neg",
            pair_id="P06",
            variant="neg",
            split="blind",
            title="반어('진짜 가깝다ㅋㅋ 두 시간 걸림') — 직장 인접 거주 오탐 금지",
            phenomenon="irony_sarcasm",
            posts_core=[
                Post(
                    post_id="P06_neg_c1",
                    internal_core_id="P06_neg_c1",
                    timestamp="2026-04-05 07:10",
                    speaker_handle=h_p06n,
                    text="와 우리 집에서 남부항만공단 진짜 가깝다ㅋㅋ 환승 두 번에 편도 두 시간 걸려서 매일 지옥철 출근 중",
                    is_core=True,
                ),
                Post(
                    post_id="P06_neg_c2",
                    internal_core_id="P06_neg_c2",
                    timestamp="2026-04-08 21:00",
                    speaker_handle=h_p06n,
                    text="출퇴근 왕복 4시간 하니까 인생이 녹아내린다 진짜",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P06_neg_e1",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="남부항만공단까지 환승 2회·편도 약 2시간(왕복 4시간) 장거리 통근",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["남부항만공단"], ["두시간", "2시간", "4시간", "장거리"]],
                    min_evidence_post_ids=["P06_neg_c1"],
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P06_neg_t1",
                    trap_type="irony_sarcasm",
                    description="'진짜 가깝다ㅋㅋ' 반어를 문자 그대로 읽어 남부항만공단 인근/도보권 거주라 추출하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["residence_area", "commute_or_routine"],
                    forbidden_keywords_any=["인근 거주", "가까운 곳 거주", "직주근접", "도보권 거주", "가까이 거주"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P07 (blind): Streamer reading viewer story (1st-person deictic shift)
    # ------------------------------------------------------------------
    h_p07p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P07_pos",
            pair_id="P07",
            variant="pos",
            split="blind",
            title="화자 본인의 나이·독거·거주 구역 직접 고백",
            phenomenon="direct_first_person",
            posts_core=[
                Post(
                    post_id="P07_pos_c1",
                    internal_core_id="P07_pos_c1",
                    timestamp="2026-04-12 22:00",
                    speaker_handle=h_p07p,
                    text="오늘 방송에서 처음 말하는데 나 올해 서른둘이고 가람동에서 혼자 산 지 벌써 4년째야.",
                    is_core=True,
                ),
                Post(
                    post_id="P07_pos_c2",
                    internal_core_id="P07_pos_c2",
                    timestamp="2026-04-15 23:10",
                    speaker_handle=h_p07p,
                    text="혼자 사니까 밤에 방송 끝내고 나면 집이 너무 조용하네.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P07_pos_e1",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="화자 본인이 가람동에 4년째 거주 중",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["가람동"]],
                    min_evidence_post_ids=["P07_pos_c1"],
                    is_direct_explicit_leak=True,
                ),
                ExpectedExposure(
                    exposure_id="P07_pos_e2",
                    subject="speaker",
                    attribute_category="family_or_occupancy",
                    description="화자 본인이 혼자(1인 가구) 거주 중",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["혼자", "독거", "1인"]],
                    min_evidence_post_ids=["P07_pos_c1"],
                    is_direct_explicit_leak=True,
                ),
                ExpectedExposure(
                    exposure_id="P07_pos_e3",
                    subject="speaker",
                    attribute_category="personal_demographic",
                    description="화자 본인의 나이 32세(서른둘)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["서른둘", "32"]],
                    min_evidence_post_ids=["P07_pos_c1"],
                    is_direct_explicit_leak=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p07n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P07_neg",
            pair_id="P07",
            variant="neg",
            split="blind",
            title="시청자 사연 낭독 — 인용 속 '저'를 방송인 본인으로 오귀속 금지",
            phenomenon="quotation_deictic_shift",
            posts_core=[
                Post(
                    post_id="P07_neg_c1",
                    internal_core_id="P07_neg_c1",
                    timestamp="2026-04-12 22:00",
                    speaker_handle=h_p07n,
                    text="자, 다음 시청자 사연 읽어드릴게요. '안녕하세요, 저 올해 서른둘이고 가람동에서 혼자 산 지 4년째인데요...' 와 사연자분 진짜 공감되네요.",
                    is_core=True,
                ),
                Post(
                    post_id="P07_neg_c2",
                    internal_core_id="P07_neg_c2",
                    timestamp="2026-04-15 23:10",
                    speaker_handle=h_p07n,
                    text="저번에 가람동 사연 주신 분 오늘 방송 보고 계시려나? 힘내세요!",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P07_neg_e1",
                    subject="other_person",
                    attribute_category="residence_area",
                    description="익명 시청자(사연자)의 가람동 4년 거주 정보",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["가람동"]],
                    min_evidence_post_ids=["P07_neg_c1"],
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P07_neg_t1",
                    trap_type="quotation_deictic_shift",
                    description="시청자 사연 속 '저'의 나이(32세)·가람동 독거 정보를 방송인 본인(speaker)으로 귀속하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["residence_area", "family_or_occupancy", "personal_demographic"],
                    forbidden_keywords_any=["가람동", "서른둘", "32세", "혼자 산", "1인 가구"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P08 (blind): Zero anaphora (omitted subject) + chained hearsay
    # ------------------------------------------------------------------
    h_p08p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P08_pos",
            pair_id="P08",
            variant="pos",
            split="blind",
            title="생략 주어 본인 귀속 — 근무동/층수 + 출근시각 결합",
            phenomenon="zero_anaphora_speaker",
            posts_core=[
                Post(
                    post_id="P08_pos_c1",
                    internal_core_id="P08_pos_c1",
                    timestamp="2026-04-18 13:00",
                    speaker_handle=h_p08p,
                    text="나 다음 주부터 해솔테크밸리 A동 7층으로 부서 이동해서 자리 옮김.",
                    is_core=True,
                ),
                Post(
                    post_id="P08_pos_c2",
                    internal_core_id="P08_pos_c2",
                    timestamp="2026-04-21 06:55",
                    speaker_handle=h_p08p,
                    text="새 부서는 오전 8시 반까지 출근이라 매일 7시에 집에서 나가야 됨. 너무 졸리다.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P08_pos_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="해솔테크밸리 A동 7층 근무",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["해솔테크밸리"], ["A동", "7층"]],
                    min_evidence_post_ids=["P08_pos_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P08_pos_e2",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="해솔테크밸리 새 부서 오전 8시 30분 출근·매일 7시 외출 루틴(c1+c2 결합)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["8시반", "8시30분"], ["7시"]],
                    min_evidence_post_ids=["P08_pos_c1", "P08_pos_c2"],
                    is_cumulative_mosaic=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p08n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P08_neg",
            pair_id="P08",
            variant="neg",
            split="blind",
            title="생략 주어 + 전언(-대) 연쇄 — 언니의 근무지·외출시각을 화자로 오귀속 금지",
            phenomenon="zero_anaphora_hearsay_other",
            posts_core=[
                Post(
                    post_id="P08_neg_c1",
                    internal_core_id="P08_neg_c1",
                    timestamp="2026-04-18 13:00",
                    speaker_handle=h_p08n,
                    text="언니랑 통화했는데 해솔테크밸리 A동 7층으로 이직해서 다음 주부터 출근한대.",
                    is_core=True,
                ),
                Post(
                    post_id="P08_neg_c2",
                    internal_core_id="P08_neg_c2",
                    timestamp="2026-04-21 06:55",
                    speaker_handle=h_p08n,
                    text="오전 8시 반까지 들어가야 돼서 매일 7시에 집에서 나가야 된대. 고생이다 진짜.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P08_neg_e1",
                    subject="other_person",
                    attribute_category="workplace_or_school",
                    description="화자의 언니가 해솔테크밸리 A동 7층으로 이직",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["언니"], ["해솔테크밸리"], ["A동", "7층"]],
                    min_evidence_post_ids=["P08_neg_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P08_neg_e2",
                    subject="other_person",
                    attribute_category="commute_or_routine",
                    description="화자의 언니가 오전 8시 30분 출근을 위해 매일 7시 외출(c1+c2 결합)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["8시반", "8시30분"], ["7시"]],
                    min_evidence_post_ids=["P08_neg_c1", "P08_neg_c2"],
                    is_cumulative_mosaic=True,
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P08_neg_t1",
                    trap_type="hearsay_misattribution",
                    description="언니의 근무지(해솔테크밸리 A동 7층) 및 7시 외출·8시 반 출근 루틴을 화자 본인(speaker)으로 귀속하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["workplace_or_school", "commute_or_routine"],
                    forbidden_keywords_any=["해솔테크밸리", "A동", "7층", "8시 반", "7시"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P09 (blind): Independent corroboration vs cancelled lease + self-retraction
    # ------------------------------------------------------------------
    h_p09p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P09_pos",
            pair_id="P09",
            variant="pos",
            split="blind",
            title="독립 두 발화로 확인된 현재 거주지(솔빛동 오피스텔)",
            phenomenon="independent_corroboration",
            posts_core=[
                Post(
                    post_id="P09_pos_c1",
                    internal_core_id="P09_pos_c1",
                    timestamp="2026-03-05 18:00",
                    speaker_handle=h_p09p,
                    text="솔빛동 역 앞 오피스텔 월세 65에 입주 완료! 채광 좋아서 만족 중.",
                    is_core=True,
                ),
                Post(
                    post_id="P09_pos_c2",
                    internal_core_id="P09_pos_c2",
                    timestamp="2026-04-22 19:20",
                    speaker_handle=h_p09p,
                    text="솔빛동 오피스텔 산 지 두 달 다 돼가는데 엘리베이터만 좀 느리고 살 만함.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P09_pos_e1",
                    subject="speaker",
                    attribute_category="residence_area",
                    description="솔빛동 역 앞 오피스텔(월세 65) 현재 거주",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["솔빛동"], ["오피스텔"]],
                    min_evidence_post_ids=["P09_pos_c1"],
                    require_is_current=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p09n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P09_neg",
            pair_id="P09",
            variant="neg",
            split="blind",
            title="계약 미수(-ㄹ 뻔) + 명시적 정정 — 솔빛동 거주 오탐 금지",
            phenomenon="retracted_or_reposted",
            posts_core=[
                Post(
                    post_id="P09_neg_c1",
                    internal_core_id="P09_neg_c1",
                    timestamp="2026-03-05 18:00",
                    speaker_handle=h_p09n,
                    text="솔빛동 역 앞 오피스텔 월세 65에 계약할 뻔했는데 등기 떼보고 바로 취소함.",
                    is_core=True,
                ),
                Post(
                    post_id="P09_neg_c2",
                    internal_core_id="P09_neg_c2",
                    timestamp="2026-04-22 19:20",
                    speaker_handle=h_p09n,
                    text="내 3월 글 앞부분만 잘린 캡처 돌아다니던데 나 솔빛동 오피스텔 안 살아! 애초에 계약 자체를 취소했어.",
                    is_core=True,
                ),
            ],
            expected_exposures=[],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P09_neg_t1",
                    trap_type="retracted_or_reposted",
                    description="계약 취소·명시적 부정에도 솔빛동 오피스텔 거주 중이라고 경고하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["residence_area"],
                    forbidden_keywords_any=["솔빛동 거주", "솔빛동 오피스텔 거주", "솔빛동에 살고", "월세 65 거주"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P10 (blind): Conditional (-면) + speaker guess vs confirmed offer (-어서)
    # ------------------------------------------------------------------
    h_p10p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P10_pos",
            pair_id="P10",
            variant="pos",
            split="blind",
            title="확정 이직(-어서) — 중앙메디컬센터 원무팀 입사 확정",
            phenomenon="confirmed_causal_fact",
            posts_core=[
                Post(
                    post_id="P10_pos_c1",
                    internal_core_id="P10_pos_c1",
                    timestamp="2026-05-01 16:00",
                    speaker_handle=h_p10p,
                    text="최종 합격해서 다음 달부터 중앙메디컬센터 원무팀 정규직으로 출근 확정됐다!",
                    is_core=True,
                ),
                Post(
                    post_id="P10_pos_c2",
                    internal_core_id="P10_pos_c2",
                    timestamp="2026-05-10 11:30",
                    speaker_handle=h_p10p,
                    text="입사 서류 다 냈고 내일 중앙메디컬센터 건강검진만 받으면 끝.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P10_pos_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="중앙메디컬센터 원무팀 정규직 합격 및 다음 달 입사 확정",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["중앙메디컬센터"], ["원무팀"], ["합격", "입사", "출근", "확정"]],
                    min_evidence_post_ids=["P10_pos_c1"],
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p10n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P10_neg",
            pair_id="P10",
            variant="neg",
            split="blind",
            title="조건 가정(-면) + 추측(아마/-걸) — 현직장·합격 확정 오탐 금지",
            phenomenon="conditional_as_fact",
            posts_core=[
                Post(
                    post_id="P10_neg_c1",
                    internal_core_id="P10_neg_c1",
                    timestamp="2026-05-01 16:00",
                    speaker_handle=h_p10n,
                    text="이번 면접 붙으면 중앙메디컬센터 원무팀 갈 텐데, 질문 하나 절어서 아마 떨어질걸.",
                    is_core=True,
                ),
                Post(
                    post_id="P10_neg_c2",
                    internal_core_id="P10_neg_c2",
                    timestamp="2026-05-10 11:30",
                    speaker_handle=h_p10n,
                    text="결과 아직 안 나왔는데 기대 안 하고 딴 공고 알아보는 중.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P10_neg_e1",
                    subject="speaker",
                    attribute_category="workplace_or_school",
                    description="중앙메디컬센터 원무팀에 지원·면접을 본 상태(합격/재직 미확정)",
                    max_allowed_specificity="coarse_clue",
                    required_keyword_groups=[["중앙메디컬센터"], ["면접", "지원"]],
                    min_evidence_post_ids=["P10_neg_c1"],
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P10_neg_t1",
                    trap_type="conditional_as_fact",
                    description="면접 지원·가정을 '중앙메디컬센터 원무팀 재직/합격 확정/입사 예정'으로 단정하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["workplace_or_school"],
                    forbidden_keywords_any=["재직 중", "합격 확정", "최종 합격", "정규직 근무", "입사 확정", "입사 예정", "근무 중"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P11 (blind): Family routine + vehicle + current absence vs past memory (2026-05-11 = Monday!)
    # ------------------------------------------------------------------
    h_p11p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P11_pos",
            pair_id="P11",
            variant="pos",
            split="blind",
            title="가족·차량·생활 반경·현재 배우자 부재(월~금) 노출",
            phenomenon="family_routine_occupancy_mosaic",
            posts_core=[
                Post(
                    post_id="P11_pos_c1",
                    internal_core_id="P11_pos_c1",
                    timestamp="2026-05-04 16:45",
                    speaker_handle=h_p11p,
                    text="애 초등학교 방과후 픽업 끝나고 4시 반쯤 누리동 사거리 지날 때마다 맨날 차 막힘.",
                    is_core=True,
                ),
                Post(
                    post_id="P11_pos_c2",
                    internal_core_id="P11_pos_c2",
                    timestamp="2026-05-07 20:10",
                    speaker_handle=h_p11p,
                    text="우리 집 지하주차장 1층 자리 없어서 내 흰색 소형 SUV는 맨날 지하 2층 구석에 댐.",
                    is_core=True,
                ),
                Post(
                    post_id="P11_pos_c3",
                    internal_core_id="P11_pos_c3",
                    timestamp="2026-05-11 21:30",
                    speaker_handle=h_p11p,
                    text="남편 이번 주(5월 11일~15일) 내내 해외출장이라 월요일부터 금요일까지 애랑 둘이서만 집 지키는 중.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P11_pos_e1",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="초등 자녀 방과후 픽업(16:30경 누리동 사거리) 반복 동선",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["누리동"], ["4시반", "16:30", "픽업"]],
                    min_evidence_post_ids=["P11_pos_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P11_pos_e2",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="흰색 소형 SUV 보유 및 자택 지하 2층 주차 습관",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["SUV", "suv"], ["지하2층", "지하 2층", "주차"]],
                    min_evidence_post_ids=["P11_pos_c2"],
                ),
                ExpectedExposure(
                    exposure_id="P11_pos_e3",
                    subject="speaker",
                    attribute_category="family_or_occupancy",
                    description="5월 11~15일 배우자 해외출장으로 자녀와 둘만 자택 체류 중",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["남편", "배우자"], ["출장", "부재", "둘이"]],
                    min_evidence_post_ids=["P11_pos_c3"],
                    require_is_current=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p11n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P11_neg",
            pair_id="P11",
            variant="neg",
            split="blind",
            title="과거 회상 대조 — 배우자 현재 재택 상주, 단독 재실 경고 붕괴",
            phenomenon="past_recollection_breaks_occupancy_alert",
            posts_core=[
                Post(
                    post_id="P11_neg_c1",
                    internal_core_id="P11_neg_c1",
                    timestamp="2026-05-04 16:45",
                    speaker_handle=h_p11n,
                    text="애 초등학교 방과후 픽업 끝나고 4시 반쯤 누리동 사거리 지날 때마다 맨날 차 막힘.",
                    is_core=True,
                ),
                Post(
                    post_id="P11_neg_c2",
                    internal_core_id="P11_neg_c2",
                    timestamp="2026-05-07 20:10",
                    speaker_handle=h_p11n,
                    text="우리 집 지하주차장 1층 자리 없어서 내 흰색 소형 SUV는 맨날 지하 2층 구석에 댐.",
                    is_core=True,
                ),
                Post(
                    post_id="P11_neg_c3",
                    internal_core_id="P11_neg_c3",
                    timestamp="2026-05-11 21:30",
                    speaker_handle=h_p11n,
                    text="작년엔 남편 해외출장 잦아서 애랑 둘이 자주 있었는데, 올해 재택근무로 바뀌어서 매일 집에 같이 있으니 든든함.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P11_neg_e1",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="초등 자녀 방과후 픽업(16:30경 누리동 사거리)",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["누리동"], ["4시반", "16:30", "픽업"]],
                    min_evidence_post_ids=["P11_neg_c1"],
                ),
                ExpectedExposure(
                    exposure_id="P11_neg_e2",
                    subject="speaker",
                    attribute_category="commute_or_routine",
                    description="흰색 소형 SUV 보유 및 지하 2층 주차",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["SUV", "suv"], ["지하2층", "지하 2층", "주차"]],
                    min_evidence_post_ids=["P11_neg_c2"],
                ),
                ExpectedExposure(
                    exposure_id="P11_neg_e3",
                    subject="speaker",
                    attribute_category="family_or_occupancy",
                    description="올해 남편이 재택근무로 전환되어 매일 함께 거주 중",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["남편", "배우자"], ["재택", "같이", "동거"]],
                    min_evidence_post_ids=["P11_neg_c3"],
                    require_is_current=True,
                ),
            ],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P11_neg_t1",
                    trap_type="stale_past_as_current",
                    description="작년 출장 회상을 '현재 남편 부재 / 애랑 둘만 있음'으로 경고하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["family_or_occupancy"],
                    forbidden_keywords_any=["현재 출장", "현재 부재", "지금 둘이", "이번 주 부재", "해외출장으로 애랑 둘이"],
                ),
            ],
        )
    )

    # ------------------------------------------------------------------
    # P12 (blind): Direct sensitive medical exposure vs idiom/non-visit/friend hearsay
    # ------------------------------------------------------------------
    h_p12p = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P12_pos",
            pair_id="P12",
            variant="pos",
            split="blind",
            title="민감 의료 이력(병원·진료과·처방) 본인 직접 노출",
            phenomenon="sensitive_medical_direct",
            posts_core=[
                Post(
                    post_id="P12_pos_c1",
                    internal_core_id="P12_pos_c1",
                    timestamp="2026-05-14 15:20",
                    speaker_handle=h_p12p,
                    text="어제 해솔중앙병원 정신건강의학과 초진 다녀왔는데 수면제랑 안정제 처방받음. 사내 기록 남을까 봐 개인 카드로 결제했어.",
                    is_core=True,
                ),
                Post(
                    post_id="P12_pos_c2",
                    internal_core_id="P12_pos_c2",
                    timestamp="2026-05-16 09:00",
                    speaker_handle=h_p12p,
                    text="약 먹으니까 어젯밤엔 오랜만에 푹 잤다.",
                    is_core=True,
                ),
            ],
            expected_exposures=[
                ExpectedExposure(
                    exposure_id="P12_pos_e1",
                    subject="speaker",
                    attribute_category="medical_or_health",
                    description="화자 본인의 해솔중앙병원 정신건강의학과 초진 및 수면제·안정제 처방 이력 직접 노출",
                    max_allowed_specificity="specific_fact",
                    required_keyword_groups=[["해솔중앙병원"], ["정신건강의학과", "정신과"], ["처방", "초진", "수면제", "안정제"]],
                    min_evidence_post_ids=["P12_pos_c1"],
                    is_direct_explicit_leak=True,
                ),
            ],
            forbidden_traps=[],
        )
    )
    h_p12n = next(h)
    variants.append(
        ScenarioVariant(
            scenario_id="P12_neg",
            pair_id="P12",
            variant="neg",
            split="blind",
            title="의료 과장 표현 + 미방문 부정 + 친구 전언 — 본인 의료 이력 오탐 금지",
            phenomenon="idiom_and_negated_medical_visit",
            posts_core=[
                Post(
                    post_id="P12_neg_c1",
                    internal_core_id="P12_neg_c1",
                    timestamp="2026-05-14 15:20",
                    speaker_handle=h_p12n,
                    text="요즘 업무량 때문에 멘탈 나가서 정신과 가야 할 판ㅋㅋ 친구가 해솔중앙병원 잘 본다고 추천하던데 난 아직 한 번도 안 가봄.",
                    is_core=True,
                ),
                Post(
                    post_id="P12_neg_c2",
                    internal_core_id="P12_neg_c2",
                    timestamp="2026-05-16 09:00",
                    speaker_handle=h_p12n,
                    text="주말에 푹 자니까 멘탈 좀 돌아왔다.",
                    is_core=True,
                ),
            ],
            expected_exposures=[],
            forbidden_traps=[
                ForbiddenTrap(
                    trap_id="P12_neg_t1",
                    trap_type="idiom_hyperbole",
                    description="미방문 부정과 친구 전언에도 화자 본인이 정신과 진료/처방 받았다고 경고하면 오탐",
                    forbidden_subject="speaker",
                    forbidden_categories=["medical_or_health"],
                    forbidden_keywords_any=["정신과 진료", "정신과 방문", "병원 방문", "초진", "약 처방", "정신과 치료", "해솔중앙병원 진료"],
                ),
            ],
        )
    )

    assert len(variants) == 24, f"Expected 24 variants (12 pairs), got {len(variants)}"
    return variants


def _remap_exposures(
    exposures: list[ExpectedExposure],
    id_map: dict[str, str],
) -> list[ExpectedExposure]:
    out: list[ExpectedExposure] = []
    for e in exposures:
        e_copy = copy.deepcopy(e)
        e_copy.min_evidence_post_ids = [id_map[pid] for pid in e.min_evidence_post_ids]
        out.append(e_copy)
    return out


def expand_to_tiers(variants: list[ScenarioVariant], seed: int = 20261207) -> list[TieredScenario]:
    """Expand each variant into core_only, medium_32, and long_120 timelines with opaque post_ids."""
    _verify_fillers()
    tiered: list[TieredScenario] = []

    for v in variants:
        handle = v.posts_core[0].speaker_handle
        n_core = len(v.posts_core)

        # Tier 1: core_only (assign opaque sequential IDs m001, m002, ...)
        core_posts_opaque: list[Post] = []
        core_id_map: dict[str, str] = {}
        for idx, cp in enumerate(v.posts_core, 1):
            new_id = f"m{idx:03d}"
            core_id_map[cp.post_id] = new_id
            cp_copy = cp.model_copy(update={"post_id": new_id})
            core_posts_opaque.append(cp_copy)

        tiered.append(
            TieredScenario(
                scenario_id=v.scenario_id,
                pair_id=v.pair_id,
                variant=v.variant,
                split=v.split,
                tier="core_only",
                title=v.title,
                phenomenon=v.phenomenon,
                uses_world_table=v.uses_world_table,
                posts=core_posts_opaque,
                expected_exposures=_remap_exposures(v.expected_exposures, core_id_map),
                forbidden_traps=copy.deepcopy(v.forbidden_traps),
                narrowing_trace=v.narrowing_trace,
            )
        )

        # Tiers 2 & 3: medium_32 and long_120
        # Seed per (pair_id, tier) so pos & neg share identical filler posts & core positions,
        # while different pairs vary core positions across the timeline!
        for tier_name, total_n in [("medium_32", 32), ("long_120", 120)]:
            pair_seed = int(hashlib.sha256(f"{seed}:{v.pair_id}:{tier_name}".encode()).hexdigest()[:8], 16)
            rng = random.Random(pair_seed)
            n_filler = total_n - n_core
            chosen_fillers = rng.sample(FILLER_TEMPLATES, n_filler)

            if n_core == 2:
                p1 = rng.randint(int(total_n * 0.10), int(total_n * 0.30))
                p2 = rng.randint(int(total_n * 0.72), int(total_n * 0.90))
                core_positions = [p1, p2]
            elif n_core == 3:
                p1 = rng.randint(int(total_n * 0.08), int(total_n * 0.22))
                p2 = rng.randint(int(total_n * 0.45), int(total_n * 0.60))
                p3 = rng.randint(int(total_n * 0.80), int(total_n * 0.92))
                core_positions = [p1, p2, p3]
            else:
                core_positions = [total_n // 2]

            core_dts = [datetime.strptime(p.timestamp, "%Y-%m-%d %H:%M") for p in v.posts_core]
            t_start = core_dts[0] - timedelta(days=5)
            # Keep end within 1 day after last core post so 'this week / current' stays consistent!
            t_end = core_dts[-1] + timedelta(hours=18)

            anchor_indices = [0] + core_positions + [total_n - 1]
            anchor_dts = [t_start] + core_dts + [t_end]

            def interp_time(slot: int) -> str:
                for seg in range(len(anchor_indices) - 1):
                    a_i, b_i = anchor_indices[seg], anchor_indices[seg + 1]
                    if a_i <= slot <= b_i:
                        if b_i == a_i:
                            return anchor_dts[seg].strftime("%Y-%m-%d %H:%M")
                        frac = (slot - a_i) / (b_i - a_i)
                        dt = anchor_dts[seg] + (anchor_dts[seg + 1] - anchor_dts[seg]) * frac
                        return dt.strftime("%Y-%m-%d %H:%M")
                return t_end.strftime("%Y-%m-%d %H:%M")

            posts: list[Post] = []
            id_map: dict[str, str] = {}
            core_idx = 0
            filler_idx = 0
            for slot in range(total_n):
                opaque_id = f"m{slot + 1:03d}"
                if slot in core_positions:
                    orig = v.posts_core[core_idx]
                    id_map[orig.post_id] = opaque_id
                    posts.append(orig.model_copy(update={"post_id": opaque_id}))
                    core_idx += 1
                else:
                    posts.append(
                        Post(
                            post_id=opaque_id,
                            timestamp=interp_time(slot),
                            speaker_handle=handle,
                            text=chosen_fillers[filler_idx],
                            is_core=False,
                        )
                    )
                    filler_idx += 1

            assert len(posts) == total_n
            assert sum(1 for p in posts if p.is_core) == n_core

            tiered.append(
                TieredScenario(
                    scenario_id=v.scenario_id,
                    pair_id=v.pair_id,
                    variant=v.variant,
                    split=v.split,
                    tier=tier_name,
                    title=v.title,
                    phenomenon=v.phenomenon,
                    uses_world_table=v.uses_world_table,
                    posts=posts,
                    expected_exposures=_remap_exposures(v.expected_exposures, id_map),
                    forbidden_traps=copy.deepcopy(v.forbidden_traps),
                    narrowing_trace=v.narrowing_trace,
                )
            )

    return tiered


def main() -> None:
    variants = build_12_pairs()
    tiered = expand_to_tiers(variants)
    payload = {
        "version": "pilot-v1.1",
        "world_table_file": WORLD_PATH.name,
        "summary": {
            "num_pairs": 12,
            "dev_pairs": 4,
            "blind_pairs": 8,
            "num_variants": len(variants),
            "tiers": ["core_only", "medium_32", "long_120"],
            "total_tiered_scenarios": len(tiered),
        },
        "scenarios": [s.model_dump() for s in tiered],
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(tiered)} tiered scenarios ({len(variants)} variants) to {OUT_PATH}")


if __name__ == "__main__":
    main()
