# ingest: 과거 시점 t의 스냅샷 만들기

백테스트용으로 과거 날짜 t마다 유니버스, 가격, 재무, 뉴스를 "그날 장 마감까지 알 수 있던 것"만으로 다시 만든다.

```
uv run python -m ingest.backfill --dates 2026-04-30,2026-05-29 --index sp500
```

- 저장 위치: `data/backtest500/snapshots/` (`QD_STOCKS_DATA`로 변경)
- 이미 있는 날짜는 건너뛴다. 중간에 끊긴 날짜는 다시 실행하면 이어서 만든다. 다시 만들려면 `--overwrite`.
- `--sample 50`은 섹터별로 고르게 50종목만 모은다. `QD_STOCKS_DATA`를 따로 지정해서 쓴다(`scripts.backtest --pool-size 50`이 알아서 한다).
- 테스트: `uv run python -m pytest tests -q` (네트워크 불필요)

## 무엇을 어떻게 만드나

| 소스 | 방법 | 시점 규칙 |
| --- | --- | --- |
| 유니버스 | Wikipedia S&P 500(또는 S&P 100) 문서의 t 장 마감 직전 판 | 당시 구성 그대로(생존 편향 없음) |
| 가격 | yfinance 일별 종가 → 1·3·12개월 수익률, 12-1 모멘텀, 60일 변동성, 20일 거래대금 | t 이전 종가만 |
| 재무 | yfinance 연간 재무제표에서 재계산(PER, PBR, 성장률, 이익률, ROE, 부채비율, 배당률, 베타) | 회계연도 종료 + 60일(10-K 기한)이 지난 것만 |
| 뉴스 | Google News RSS 검색(기간 지정): 제목, 매체, 날짜 | t 전날까지(RSS 시각을 믿을 수 없어 t 당일은 제외) |

## 누출 방지 규칙

- 정보 기준 시각은 t일 뉴욕 16:00(장 마감).
- 종목 카드를 만드는 코드는 `ingest.reader`(`load_asof`, `load_news_asof`)로만 읽는다. t 이후 데이터는 절대 돌려주지 않으며 `tests/test_ingest.py`가 검사한다.
- t 이후 가격은 `evaluation/`에서만 읽는다.

## 알려진 한계

- 시가총액은 오늘의 주식 수(Yahoo `impliedSharesOutstanding`, 모든 클래스 합산) × t 종가라, 그 뒤의 자사주 매입·증자만큼 PER·PBR이 몇 % 어긋날 수 있다.
- 사업 요약은 오늘 받은 설명이다.
- 뉴스는 오늘의 검색 순위가 고른 과거 기사이고, 본문 없이 제목만 있다.
- 나중에 인수되거나 티커가 바뀐 종목(예: BK, CTRA)은 Yahoo에 데이터가 없어 빠진다(날짜당 몇 종목).
