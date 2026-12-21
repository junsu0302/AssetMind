#!/usr/bin/env bash
# 로컬 개발 환경(Poetry 의존성 · MinIO 컨테이너 · Fast Pytest) 일괄 초기화 스크립트.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 1. CLI 인자 파싱
INSTALL_MODE="default"
SKIP_TESTS="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only-etl)
      if [[ "${INSTALL_MODE}" == "model" ]]; then
        echo "오류: --only-etl과 --with-model은 함께 지정할 수 없습니다." >&2
        exit 1
      fi
      INSTALL_MODE="etl"
      shift
      ;;
    --with-model)
      if [[ "${INSTALL_MODE}" == "etl" ]]; then
        echo "오류: --only-etl과 --with-model은 함께 지정할 수 없습니다." >&2
        exit 1
      fi
      INSTALL_MODE="model"
      shift
      ;;
    --skip-tests)
      SKIP_TESTS="true"
      shift
      ;;
    -h|--help)
      echo "사용법: $0 [--only-etl | --with-model] [--skip-tests]"
      exit 0
      ;;
    *)
      echo "오류: 알 수 없는 옵션입니다: $1" >&2
      exit 1
      ;;
  esac
done

# 2. 필수 도구 및 루트 .env 존재 검증 (Fail-Fast)
for bin in poetry docker; do
  command -v "${bin}" >/dev/null 2>&1 || {
    echo "오류: ${bin} 명령이 설치되어 있지 않습니다." >&2
    exit 1
  }
done

cd "${PROJECT_ROOT}"
if [[ ! -f "${PROJECT_ROOT}/.env" ]]; then
  echo "오류: 루트 .env 파일이 없습니다. 먼저 'cp infra/local/.env.example .env' 후 값을 설정하세요." >&2
  exit 1
fi

# 3. Poetry 가상환경 의존성 설치
POETRY_ARGS=(install --no-root --no-interaction)
if [[ "${INSTALL_MODE}" == "etl" ]]; then
  POETRY_ARGS+=(--only main)
elif [[ "${INSTALL_MODE}" == "model" ]]; then
  POETRY_ARGS+=(--with model)
fi
echo "Poetry 의존성 설치 중 (mode=${INSTALL_MODE})..."
poetry "${POETRY_ARGS[@]}"

# 4. 로컬 MinIO 컨테이너 및 버킷 초기화 기동
echo "로컬 MinIO 컨테이너 기동 중..."
docker compose --env-file "${PROJECT_ROOT}/.env" -f infra/local/compose.yaml up -d

# 5. MinIO 헬스 엔드포인트 대기 (최대 60초; curl 존재 시 호스트 루프백 응답만 인정)
echo "MinIO 헬스 상태 대기 중..."
READY="false"
if command -v curl >/dev/null 2>&1; then
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:9000/minio/health/live" >/dev/null 2>&1; then
      READY="true"
      break
    fi
    sleep 2
  done
else
  echo "안내: curl이 없어 컨테이너 내부 'mc ready local'로 확인합니다 (호스트 127.0.0.1:9000 접근성은 별도 확인 필요)."
  for _ in $(seq 1 30); do
    if docker compose --env-file "${PROJECT_ROOT}/.env" -f infra/local/compose.yaml exec -T minio mc ready local >/dev/null 2>&1; then
      READY="true"
      break
    fi
    sleep 2
  done
fi

if [[ "${READY}" != "true" ]]; then
  echo "오류: MinIO가 제한 시간 내에 정상 상태가 되지 않았습니다." >&2
  exit 1
fi
echo "MinIO 준비 완료 (Console: http://127.0.0.1:9001)."

# 6. 선택적 빠른 테스트 실행 (--only-etl 시 dev/pytest 미설치이므로 자동 생략)
if [[ "${SKIP_TESTS}" == "true" ]]; then
  echo "테스트 생략 (--skip-tests)."
  exit 0
fi

if [[ "${INSTALL_MODE}" == "etl" ]]; then
  echo "안내: --only-etl 모드에서는 dev 그룹(pytest)이 설치되지 않아 테스트를 자동 생략합니다."
  exit 0
fi

echo "Pytest 실행 중 (not slow)..."
poetry run pytest core/tests -m "not slow"
