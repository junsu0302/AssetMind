#!/usr/bin/env bash
# `python -m src.cli etl backfill` 얇은 실행 래퍼 (prod 비-dry-run 실행 시 확인 가드 포함).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 1. --dry-run / --yes 감지 및 --yes 제거 후 하위 CLI 전달 인자 조립
IS_DRY_RUN="false"
AUTO_APPROVE="false"
FORWARD_ARGS=()
for arg in "$@"; do
  case "${arg}" in
    -h|--help)
      echo "사용법: $0 [--dry-run] [--yes] [src.cli etl backfill 옵션...]"
      echo "  --dry-run  실제 쓰기 없이 실행 계획만 검증 (prod 확인 프롬프트 생략)"
      echo "  --yes      APP_ENV=prod 확인 프롬프트 생략 (하위 CLI에는 미전달)"
      echo "  전체 CLI 옵션: PYTHONPATH=core poetry run python -m src.cli etl backfill --help"
      exit 0
      ;;
    --dry-run)
      IS_DRY_RUN="true"
      FORWARD_ARGS+=("${arg}")
      ;;
    --yes)
      AUTO_APPROVE="true"
      ;;
    *)
      FORWARD_ARGS+=("${arg}")
      ;;
  esac
done

# 2. APP_ENV=prod에서 실제 쓰기 백필 실행 시 명시적 확인 프롬프트 요구
RAW_APP_ENV="${APP_ENV:-}"
TRIMMED_APP_ENV="${RAW_APP_ENV#"${RAW_APP_ENV%%[![:space:]]*}"}"
TRIMMED_APP_ENV="${TRIMMED_APP_ENV%"${TRIMMED_APP_ENV##*[![:space:]]}"}"
if [[ "${TRIMMED_APP_ENV}" == "prod" && "${IS_DRY_RUN}" == "false" && "${AUTO_APPROVE}" == "false" ]]; then
  confirm=""
  read -r -p "APP_ENV=prod 환경에서 백필을 실행합니다. 계속하려면 'yes'를 입력하세요: " confirm || true
  if [[ "${confirm}" != "yes" ]]; then
    echo "백필 실행을 취소했습니다." >&2
    exit 1
  fi
fi

# 3. .venv 우선, 미존재 시 poetry run python으로 CLI 위임
export PYTHONPATH="${PROJECT_ROOT}/core:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  exec "${PROJECT_ROOT}/.venv/bin/python" -m src.cli etl backfill ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
fi

exec poetry run python -m src.cli etl backfill ${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}
