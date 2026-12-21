#!/usr/bin/env bash
# 서비스별(기본: etl) AWS 리소스 멱등 정리 스크립트 (S3 버킷은 기본 보호).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

# 1. CLI 인자 파싱 및 S3 삭제 이중 가드
SERVICE="etl"
INCLUDE_S3="false"
CONFIRM_DESTROY="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --service)
      SERVICE="${2:?--service 값이 필요합니다.}"
      shift 2
      ;;
    --include-s3)
      INCLUDE_S3="true"
      shift
      ;;
    --confirm-destroy)
      CONFIRM_DESTROY="true"
      shift
      ;;
    -h|--help)
      echo "사용법: APP_ENV=prod $0 [--service etl] [--include-s3 --confirm-destroy]"
      exit 0
      ;;
    *)
      echo "오류: 알 수 없는 옵션입니다: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "${INCLUDE_S3}" == "true" && "${CONFIRM_DESTROY}" != "true" ]]; then
  echo "오류: S3 버킷을 삭제하려면 --include-s3와 --confirm-destroy를 모두 지정해야 합니다." >&2
  exit 1
fi

command -v aws >/dev/null 2>&1 || {
  echo "오류: aws CLI가 설치되어 있지 않습니다." >&2
  exit 1
}

APP_ENV="${APP_ENV:?APP_ENV 환경변수를 지정하세요 (예: prod).}"
AWS_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-ap-northeast-2}}"
S3_BUCKET_PREFIX="${S3_BUCKET_PREFIX:-data-pipeline}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
if [[ -z "${AWS_ACCOUNT_ID}" || "${AWS_ACCOUNT_ID}" == "None" ]]; then
  echo "오류: AWS_ACCOUNT_ID를 확인할 수 없습니다." >&2
  exit 1
fi

RESOURCE_PREFIX="assetmind-${APP_ENV}-${SERVICE}"
LOG_GROUP_NAME="/aws/lambda/${RESOURCE_PREFIX}"
SNS_TOPIC_ARN="arn:aws:sns:${AWS_REGION}:${AWS_ACCOUNT_ID}:assetmind-${APP_ENV}-alerts"

delete_role() {
  local role_name="$1"
  if ! resource_exists aws iam get-role --role-name "${role_name}"; then
    return 0
  fi

  local inline_policies
  inline_policies="$(aws iam list-role-policies --role-name "${role_name}" --query "PolicyNames[]" --output text)"
  local policy_name
  for policy_name in ${inline_policies}; do
    [[ "${policy_name}" == "None" || -z "${policy_name}" ]] && continue
    aws iam delete-role-policy --role-name "${role_name}" --policy-name "${policy_name}"
  done

  local attached_policies
  attached_policies="$(aws iam list-attached-role-policies --role-name "${role_name}" --query "AttachedPolicies[].PolicyArn" --output text)"
  local policy_arn
  for policy_arn in ${attached_policies}; do
    [[ "${policy_arn}" == "None" || -z "${policy_arn}" ]] && continue
    aws iam detach-role-policy --role-name "${role_name}" --policy-arn "${policy_arn}"
  done

  aws iam delete-role --role-name "${role_name}"
  echo "  [삭제] IAM Role: ${role_name}"
}

echo "AWS 리소스 정리 시작 (SERVICE=${SERVICE}, APP_ENV=${APP_ENV}, REGION=${AWS_REGION})"

# 2. EventBridge Scheduler 정리
SCHEDULE_NAMES=()
SCHEDULES_FILE="${SCRIPT_DIR}/schedules.yaml"
PYTHON_BIN=""
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ -f "${SCHEDULES_FILE}" && -n "${PYTHON_BIN}" ]] && "${PYTHON_BIN}" -c "import yaml" >/dev/null 2>&1; then
  RAW_SCHEDULE_NAMES="$(
    "${PYTHON_BIN}" - "${SCHEDULES_FILE}" "${SERVICE}" <<'PY'
import sys
from pathlib import Path
import yaml

spec = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")) or {}
if spec.get("service", "etl") == sys.argv[2]:
    for item in spec.get("schedules", ()):
        print(item["name"])
PY
  )"
  if [[ -n "${RAW_SCHEDULE_NAMES}" ]]; then
    while IFS= read -r name; do
      [[ -n "${name}" ]] && SCHEDULE_NAMES+=("${name}")
    done <<< "${RAW_SCHEDULE_NAMES}"
  fi
elif [[ "${SERVICE}" == "etl" ]]; then
  SCHEDULE_NAMES=("bronze-silver-asia" "bronze-silver-crypto" "bronze-silver-global-gold-feature-store")
fi

for short_name in ${SCHEDULE_NAMES[@]+"${SCHEDULE_NAMES[@]}"}; do
  sched_name="${RESOURCE_PREFIX}-${short_name}"
  if resource_exists aws scheduler get-schedule --region "${AWS_REGION}" --name "${sched_name}"; then
    aws scheduler delete-schedule --region "${AWS_REGION}" --name "${sched_name}"
    echo "  [삭제] Scheduler: ${sched_name}"
  fi
done

# 3. CloudWatch 알람 정리
aws cloudwatch delete-alarms \
  --region "${AWS_REGION}" \
  --alarm-names "${RESOURCE_PREFIX}-errors" "${RESOURCE_PREFIX}-duration" "${RESOURCE_PREFIX}-throttles"
echo "  [정리] CloudWatch 알람 3종"

# 4. Lambda 함수 정리
if resource_exists aws lambda get-function --region "${AWS_REGION}" --function-name "${RESOURCE_PREFIX}"; then
  aws lambda delete-function --region "${AWS_REGION}" --function-name "${RESOURCE_PREFIX}"
  echo "  [삭제] Lambda: ${RESOURCE_PREFIX}"
fi

# 5. ECR 리포지토리 정리
if resource_exists aws ecr describe-repositories --region "${AWS_REGION}" --repository-names "${RESOURCE_PREFIX}"; then
  aws ecr delete-repository --region "${AWS_REGION}" --repository-name "${RESOURCE_PREFIX}" --force >/dev/null
  echo "  [삭제] ECR: ${RESOURCE_PREFIX}"
fi

# 6. CloudWatch Log Group 정리 (API 오류를 먼저 변수 대입으로 set -e 전파)
EXISTING_LOG_GROUPS="$(
  aws logs describe-log-groups \
    --region "${AWS_REGION}" \
    --log-group-name-prefix "${LOG_GROUP_NAME}" \
    --query "logGroups[].logGroupName" \
    --output text
)"
if printf '%s\n' "${EXISTING_LOG_GROUPS}" | tr '\t' '\n' | grep -Fx "${LOG_GROUP_NAME}" >/dev/null; then
  aws logs delete-log-group --region "${AWS_REGION}" --log-group-name "${LOG_GROUP_NAME}"
  echo "  [삭제] Log Group: ${LOG_GROUP_NAME}"
fi

# 7. IAM Role 정리
delete_role "${RESOURCE_PREFIX}-lambda-role"
delete_role "${RESOURCE_PREFIX}-scheduler-role"
delete_role "${RESOURCE_PREFIX}-github-oidc-role"

# 8. SNS 토픽 정리
if resource_exists aws sns get-topic-attributes --region "${AWS_REGION}" --topic-arn "${SNS_TOPIC_ARN}"; then
  aws sns delete-topic --region "${AWS_REGION}" --topic-arn "${SNS_TOPIC_ARN}"
  echo "  [삭제] SNS Topic: ${SNS_TOPIC_ARN}"
fi

# 9. S3 버킷 (기본 보호 — --include-s3 --confirm-destroy 모두 전달 시에만 삭제)
if [[ "${INCLUDE_S3}" == "true" && "${CONFIRM_DESTROY}" == "true" ]]; then
  if [[ "${APP_ENV}" == "prod" ]]; then
    BUCKET_BASE="${S3_BUCKET_PREFIX}"
  else
    BUCKET_BASE="${S3_BUCKET_PREFIX}-${APP_ENV}"
  fi
  for layer in bronze silver gold; do
    bucket="${BUCKET_BASE}-${layer}"
    if resource_exists aws s3api head-bucket --region "${AWS_REGION}" --bucket "${bucket}"; then
      aws s3 rb "s3://${bucket}" --force --region "${AWS_REGION}"
      echo "  [삭제] S3: s3://${bucket}"
    fi
  done
else
  echo "  [보호] S3 버킷은 삭제하지 않았습니다 (--include-s3 --confirm-destroy 미지정)."
fi

echo "AWS 리소스 정리 완료."
