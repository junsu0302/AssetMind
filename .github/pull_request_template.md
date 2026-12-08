## 1. PR 요약 (Summary)
- **연관 이슈:** Closes #<이슈번호>
- **소속 스프린트:** [Sprint X](Sprint_Discussion_URL)
- **핵심 요약:** <작업 목적 및 핵심 변경 사항 1~2문장 요약>

## 2. 주요 변경 사항 (Changes)
- `<모듈/파일명>`: <구체적인 구현 및 수정 내용>
- `<모듈/파일명>`: <구체적인 구현 및 수정 내용>

## 3. 기술적 맥락 (Engineering Context)
<!-- 핵심 설계·정량 실험·장애 해결이 포함된 작업만 해당 항목을 남기고, 단순 작업은 N/A로 생략합니다. -->
- **[Decision]** <핵심 결정 및 트레이드오프 1줄 요약> ([상세 문서](Discussion_URL))
- **[Experiment]** <Baseline 대비 정량 결과 및 채택/기각 사유 1줄 요약> ([상세 문서](Discussion_URL))
- **[Troubleshooting]** <원인 및 해결 결과 1줄 요약> ([상세 문서](Discussion_URL))

## 4. 검증 및 테스트 결과 (Verification)
- [ ] 정적 검사 통과 (`ruff check`)
- [ ] 단위·통합 테스트 통과 (`pytest`)
- **검증 수치 / 로그:** <테스트 결과, 데이터 정합성, 모델·백테스트 지표 또는 모의투자 체결 확인 내역>

## 5. 배포·운영 안전 체크리스트 (Deployment & Ops Safety)
- [ ] API 키·시크릿·계좌번호 하드코딩 및 `.env`/대용량 아티팩트 유출 없음
- [ ] 선행 편향(Look-ahead Bias)·데이터 무결성 영향 점검 완료 *(해당 시)*
- [ ] 운용 모드(`dev`/`prod`, `PAPER`/`LIVE`) 격리 및 장애 시 롤백 영향 확인 *(해당 시)*
- [ ] 주문·외부 API 변경 시 비재시도(중복 주문 방지)·Rate Limit·예외 처리 검증 *(해당 시)*
