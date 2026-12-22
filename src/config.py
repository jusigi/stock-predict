import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DOCS = os.path.join(ROOT, "docs")

YEARS = 10              # 분석 기간(년)
HORIZON = 20            # 예측 기간: 20거래일 ≈ 1개월
TIME_LIMIT_MIN = 300    # 한 번 실행할 때 자료 수집 최대 시간(분) — 깃허브 제한 6시간 안쪽
SLEEP = 0.4             # 거래소 서버 부담을 줄이려고 호출 사이에 쉬는 시간(초)

# 분석 대상 걸러내기
MIN_VALUE_20D = 5e8     # 최근 20일 평균 거래대금 5억 원 이상
MIN_PRICE = 1000        # 주가 1,000원 이상
MIN_MCAP = 3e10         # 시가총액 300억 원 이상

COST = 0.003            # 사고팔 때 수수료·세금 합계 0.3% 가정
TOP_N = 10              # 안정형 추천 종목 수
TOP_A = 3               # 공격형 추천 종목 수
SIMILAR_K = 30          # 지금과 닮은 과거 주 몇 개를 볼지
