#!/usr/bin/env bash
# 서비스별(기본: etl) arm64 컨테이너 빌드·ECR 푸시·Lambda 배포·EventBridge 스케줄 동기화 스크립트.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

# 1. CLI 인자 파싱
SERVICE="etl"
IMAGE_TAG="${IMAGE_TAG:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --service)
      SERVICE="${2:?--service 값이 필요합니다.}"
      shift 2
      ;;
    --image-tag)
      IMAGE_TAG="${2:?--image-tag 값이 필요합니다.}"
      shift 2
      ;;
    -h|--help)
      echo "사용법: APP_ENV=prod $0 [--service etl] [--image-tag <tag>]"
      exit 0
      ;;
    *)
      echo "오류: 알 수 없는 옵션입니다: $1" >&2
      exit 1
      ;;
  esac
done

# 2. 필수 도구 및 파일 검증 (Fail-Fast)
for bin in aws docker; do
  command -v "${bin}" >/dev/null 2>&1 || {
    echo "오류: ${bin} 명령이 설치되어 있지 않습니다." >&2
    exit 1
  }
done

if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  PYTHON_CMD=("${PROJECT_ROOT}/.venv/bin/python")
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD=("$(command -v python3)")
else
  echo "오류: python3 또는 .venv/bin/python이 필요합니다." >&2
  exit 1
fi

DOCKERFILE_PATH="${PROJECT_ROOT}/infra/docker/${SERVICE}.Dockerfile"
if [[ ! -f "${DOCKERFILE_PATH}" ]]; then
  echo "오류: Dockerfile을 찾을 수 없습니다: ${DOCKERFILE_PATH}" >&2
  exit 1
fi

APP_ENV="${APP_ENV:?APP_ENV 환경변수가 필요합니다 (예: dev, prod)}"
AWS_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-ap-northeast-2}}"
LAMBDA_TIMEOUT="${LAMBDA_TIMEOUT:-900}"
LAMBDA_MEMORY_SIZE="${LAMBDA_MEMORY_SIZE:-1024}"
SSM_PARAMETER_PREFIX="${SSM_PARAMETER_PREFIX:-/assetmind/${APP_ENV}/providers}"
KIS_TOKEN_CACHE_SSM_PARAM="${KIS_TOKEN_CACHE_SSM_PARAM:-/assetmind/${APP_ENV}/cache/kis_access_token}"
UPBIT_BASE_URL="${UPBIT_BASE_URL:-https://api.upbit.com}"

if [[ -z "${IMAGE_TAG}" ]]; then
  IMAGE_TAG="$(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || date -u +%Y%m%d%H%M%S)"
fi

AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
if [[ -z "${AWS_ACCOUNT_ID}" || "${AWS_ACCOUNT_ID}" == "None" ]]; then
  echo "오류: AWS_ACCOUNT_ID를 확인할 수 없습니다." >&2
  exit 1
fi
RESOURCE_PREFIX="assetmind-${APP_ENV}-${SERVICE}"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${ECR_REGISTRY}/${RESOURCE_PREFIX}:${IMAGE_TAG}"
LAMBDA_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/${RESOURCE_PREFIX}-lambda-role"
SCHEDULER_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/${RESOURCE_PREFIX}-scheduler-role"
LAMBDA_ARN="arn:aws:lambda:${AWS_REGION}:${AWS_ACCOUNT_ID}:function:${RESOURCE_PREFIX}"
SNS_TOPIC_ARN="arn:aws:sns:${AWS_REGION}:${AWS_ACCOUNT_ID}:assetmind-${APP_ENV}-alerts"

echo "배포 시작 (SERVICE=${SERVICE}, APP_ENV=${APP_ENV}, IMAGE=${IMAGE_URI})"

# 3. arm64 Lambda 컨테이너 빌드 (--provenance=false: Lambda 이미지 매니페스트 호환 필수)
docker buildx build \
  --platform linux/arm64 \
  --provenance=false \
  -f "${DOCKERFILE_PATH}" \
  -t "${IMAGE_URI}" \
  --load \
  "${PROJECT_ROOT}"

# 4. ECR 로그인 및 푸시
aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${ECR_REGISTRY}"
docker push "${IMAGE_URI}"

# 5. Lambda 환경변수 JSON 직렬화 및 생성/갱신
LAMBDA_ENV_JSON="$(
  APP_ENV="${APP_ENV}" \
  SSM_PARAMETER_PREFIX="${SSM_PARAMETER_PREFIX}" \
  KIS_TOKEN_CACHE_SSM_PARAM="${KIS_TOKEN_CACHE_SSM_PARAM}" \
  UPBIT_BASE_URL="${UPBIT_BASE_URL}" \
  "${PYTHON_CMD[@]}" - <<'PY'
import json, os

print(json.dumps({
    "Variables": {
        "APP_ENV": os.environ["APP_ENV"],
        "SSM_PARAMETER_PREFIX": os.environ["SSM_PARAMETER_PREFIX"],
        "KIS_TOKEN_CACHE_SSM_PARAM": os.environ["KIS_TOKEN_CACHE_SSM_PARAM"],
        "UPBIT_BASE_URL": os.environ["UPBIT_BASE_URL"],
    }
}))
PY
)"

if resource_exists aws lambda get-function --region "${AWS_REGION}" --function-name "${RESOURCE_PREFIX}"; then
  aws lambda update-function-code \
    --region "${AWS_REGION}" \
    --function-name "${RESOURCE_PREFIX}" \
    --image-uri "${IMAGE_URI}" >/dev/null
  aws lambda wait function-updated-v2 --region "${AWS_REGION}" --function-name "${RESOURCE_PREFIX}"

  aws lambda update-function-configuration \
    --region "${AWS_REGION}" \
    --function-name "${RESOURCE_PREFIX}" \
    --role "${LAMBDA_ROLE_ARN}" \
    --timeout "${LAMBDA_TIMEOUT}" \
    --memory-size "${LAMBDA_MEMORY_SIZE}" \
    --environment "${LAMBDA_ENV_JSON}" >/dev/null
  aws lambda wait function-updated-v2 --region "${AWS_REGION}" --function-name "${RESOURCE_PREFIX}"
  echo "  [갱신] Lambda: ${RESOURCE_PREFIX}"
else
  aws lambda create-function \
    --region "${AWS_REGION}" \
    --function-name "${RESOURCE_PREFIX}" \
    --package-type Image \
    --code "ImageUri=${IMAGE_URI}" \
    --role "${LAMBDA_ROLE_ARN}" \
    --architectures arm64 \
    --timeout "${LAMBDA_TIMEOUT}" \
    --memory-size "${LAMBDA_MEMORY_SIZE}" \
    --environment "${LAMBDA_ENV_JSON}" >/dev/null
  aws lambda wait function-active-v2 --region "${AWS_REGION}" --function-name "${RESOURCE_PREFIX}"
  echo "  [생성] Lambda: ${RESOURCE_PREFIX}"
fi

# 6. Lambda 비동기 재시도 0회로 중복 호출 방지; EventBridge Scheduler retry_policy는 전달 실패 재시도 담당
aws lambda put-function-event-invoke-config \
  --region "${AWS_REGION}" \
  --function-name "${RESOURCE_PREFIX}" \
  --maximum-retry-attempts 0 \
  --destination-config "OnFailure={Destination=${SNS_TOPIC_ARN}}" >/dev/null
echo "  [갱신] Lambda EventInvokeConfig (retry=0, OnFailure=SNS)"

# 7. schedules.yaml 파싱 및 EventBridge Scheduler 동기화
SCHEDULES_FILE="${SCRIPT_DIR}/schedules.yaml"
if [[ -f "${SCHEDULES_FILE}" ]]; then
  "${PYTHON_CMD[@]}" -c "import yaml" >/dev/null 2>&1 || {
    echo "오류: schedules.yaml 파싱을 위해 PyYAML이 필요합니다." >&2
    exit 1
  }

  TMP_SCHEDULES="$(mktemp)"
  trap 'rm -f "${TMP_SCHEDULES}"' EXIT

  "${PYTHON_CMD[@]}" - "${SCHEDULES_FILE}" "${SERVICE}" "${RESOURCE_PREFIX}" "${LAMBDA_ARN}" "${SCHEDULER_ROLE_ARN}" > "${TMP_SCHEDULES}" <<'PY'
import json
import sys
from pathlib import Path
import yaml

schedules_path, service, prefix, lambda_arn, role_arn = sys.argv[1:]
spec = yaml.safe_load(Path(schedules_path).read_text(encoding="utf-8")) or {}
if spec.get("service", "etl") != service:
    sys.exit(0)

default_ftw = spec.get("flexible_time_window") or {"mode": "OFF"}
default_retry = spec.get("retry_policy") or {}

for item in spec.get("schedules", ()):
    retry = {**default_retry, **(item.get("retry_policy") or {})}
    ftw = {**default_ftw, **(item.get("flexible_time_window") or {})}
    record = {
        "name": f"{prefix}-{item['name']}",
        "description": item.get("description", ""),
        "schedule_expression": item["schedule_expression"],
        "timezone": item["timezone"],
        "state": "ENABLED" if item.get("enabled", True) else "DISABLED",
        "flexible_time_window": json.dumps({"Mode": ftw.get("mode", "OFF")}),
        "target": json.dumps({
            "Arn": lambda_arn,
            "RoleArn": role_arn,
            "Input": json.dumps(item["payload"], ensure_ascii=False),
            "RetryPolicy": {
                "MaximumRetryAttempts": int(retry["maximum_retry_attempts"]),
                "MaximumEventAgeInSeconds": int(retry["maximum_event_age_in_seconds"]),
            },
        }, ensure_ascii=False),
    }
    print(json.dumps(record, ensure_ascii=False))
PY

  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    sched_name="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["name"])' "${line}")"
    sched_desc="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["description"])' "${line}")"
    sched_expr="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["schedule_expression"])' "${line}")"
    sched_tz="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["timezone"])' "${line}")"
    sched_state="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["state"])' "${line}")"
    sched_ftw="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["flexible_time_window"])' "${line}")"
    sched_target="$("${PYTHON_CMD[@]}" -c 'import json,sys; print(json.loads(sys.argv[1])["target"])' "${line}")"

    if resource_exists aws scheduler get-schedule --region "${AWS_REGION}" --name "${sched_name}"; then
      aws scheduler update-schedule \
        --region "${AWS_REGION}" \
        --name "${sched_name}" \
        --description "${sched_desc}" \
        --schedule-expression "${sched_expr}" \
        --schedule-expression-timezone "${sched_tz}" \
        --state "${sched_state}" \
        --flexible-time-window "${sched_ftw}" \
        --target "${sched_target}" >/dev/null
      echo "  [갱신] Scheduler: ${sched_name}"
    else
      aws scheduler create-schedule \
        --region "${AWS_REGION}" \
        --name "${sched_name}" \
        --description "${sched_desc}" \
        --schedule-expression "${sched_expr}" \
        --schedule-expression-timezone "${sched_tz}" \
        --state "${sched_state}" \
        --flexible-time-window "${sched_ftw}" \
        --target "${sched_target}" >/dev/null
      echo "  [생성] Scheduler: ${sched_name}"
    fi
  done < "${TMP_SCHEDULES}"
fi

echo "배포 완료."
