#!/usr/bin/env bash
# AWS 운영 경량 배치 인프라 최초 1회 멱등 프로비저닝 스크립트.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

# 1. CLI 인자 파싱
SERVICE="etl"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --service)
      SERVICE="${2:?--service 값이 필요합니다.}"
      shift 2
      ;;
    -h|--help)
      echo "사용법: APP_ENV=prod ALERT_EMAIL=you@example.com $0 [--service etl]"
      exit 0
      ;;
    *)
      echo "오류: 알 수 없는 옵션입니다: $1" >&2
      exit 1
      ;;
  esac
done

# 2. 필수 도구 및 환경변수 검증 (Fail-Fast)
command -v aws >/dev/null 2>&1 || {
  echo "오류: aws CLI가 설치되어 있지 않습니다." >&2
  exit 1
}

if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "오류: python3 또는 .venv/bin/python이 필요합니다." >&2
  exit 1
fi

APP_ENV="${APP_ENV:?APP_ENV 환경변수를 지정하세요 (예: prod).}"
AWS_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-ap-northeast-2}}"
S3_BUCKET_PREFIX="${S3_BUCKET_PREFIX:-data-pipeline}"
ECR_KEEP_IMAGES="${ECR_KEEP_IMAGES:-10}"
LOG_RETENTION_DAYS="${LOG_RETENTION_DAYS:-30}"
LAMBDA_TIMEOUT="${LAMBDA_TIMEOUT:-900}"
ALERT_EMAIL="${ALERT_EMAIL:-}"
GITHUB_REPO="${GITHUB_REPO:-}"

LAMBDA_POLICY_TEMPLATE="${SCRIPT_DIR}/policies/${SERVICE}-lambda.json"
if [[ ! -f "${LAMBDA_POLICY_TEMPLATE}" ]]; then
  echo "오류: IAM 정책 템플릿을 찾을 수 없습니다: ${LAMBDA_POLICY_TEMPLATE}" >&2
  exit 1
fi

AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
if [[ -z "${AWS_ACCOUNT_ID}" || "${AWS_ACCOUNT_ID}" == "None" ]]; then
  echo "오류: AWS_ACCOUNT_ID를 확인할 수 없습니다." >&2
  exit 1
fi

# etl-lambda.json의 ${S3_BUCKET_PREFIX}는 prod에서 prefix, 그 외에는 prefix-env로 치환해 3버킷만 허용
if [[ "${APP_ENV}" == "prod" ]]; then
  POLICY_S3_BUCKET_PREFIX="${S3_BUCKET_PREFIX}"
  BUCKET_MISMATCHES="$(
    "${PYTHON_BIN}" - "${PROJECT_ROOT}/configs/env/prod.yaml" "${S3_BUCKET_PREFIX}" <<'PY'
import re, sys
from pathlib import Path

config_path = Path(sys.argv[1])
prefix = sys.argv[2]
layers = ("bronze", "silver", "gold")
if not config_path.is_file():
    for layer in layers:
        expected = f"data-pipeline-{layer}"
        if f"{prefix}-{layer}" != expected:
            print(f"{layer}: {prefix}-{layer} != {expected}")
    sys.exit(0)

text = config_path.read_text(encoding="utf-8")
datasets = None
try:
    import yaml

    data = yaml.safe_load(text) or {}
    datasets = data["global"]["storage"]["datasets"]
except Exception:
    datasets = None

for layer in layers:
    if isinstance(datasets, dict) and layer in datasets:
        expected = str(datasets[layer]["bucket_name"])
    else:
        match = re.search(rf"{layer}:\s*\n\s*bucket_name:\s*['\"]?([^'\"\s#]+)", text)
        expected = match.group(1) if match else f"data-pipeline-{layer}"
    actual = f"{prefix}-{layer}"
    if actual != expected:
        print(f"{layer}: {actual} != {expected}")
PY
  )"
  if [[ -n "${BUCKET_MISMATCHES}" ]]; then
    echo "경고: S3_BUCKET_PREFIX(${S3_BUCKET_PREFIX}) 기준 버킷이 configs/env/prod.yaml과 다릅니다. 런타임 불일치를 방지하려면 configs/env/prod.yaml의 bucket_name을 동기화하세요:" >&2
    while IFS= read -r mismatch; do
      [[ -n "${mismatch}" ]] && echo "  - ${mismatch}" >&2
    done <<< "${BUCKET_MISMATCHES}"
  fi
else
  POLICY_S3_BUCKET_PREFIX="${S3_BUCKET_PREFIX}-${APP_ENV}"
fi

RESOURCE_PREFIX="assetmind-${APP_ENV}-${SERVICE}"
LOG_GROUP_NAME="/aws/lambda/${RESOURCE_PREFIX}"
LAMBDA_ROLE_NAME="${RESOURCE_PREFIX}-lambda-role"
SCHEDULER_ROLE_NAME="${RESOURCE_PREFIX}-scheduler-role"
GITHUB_OIDC_ROLE_NAME="${RESOURCE_PREFIX}-github-oidc-role"
SNS_TOPIC_NAME="assetmind-${APP_ENV}-alerts"
LAMBDA_ARN="arn:aws:lambda:${AWS_REGION}:${AWS_ACCOUNT_ID}:function:${RESOURCE_PREFIX}"
DURATION_THRESHOLD_MS=$((LAMBDA_TIMEOUT * 800))

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

render_policy() {
  local template_path="$1"
  local output_path="$2"
  "${PYTHON_BIN}" - "${template_path}" "${output_path}" \
    "${AWS_ACCOUNT_ID}" "${AWS_REGION}" "${POLICY_S3_BUCKET_PREFIX}" "${APP_ENV}" <<'PY'
import sys
from pathlib import Path

template_path, output_path, account_id, region, bucket_prefix, app_env = sys.argv[1:]
content = Path(template_path).read_text(encoding="utf-8")
for key, value in (
    ("${AWS_ACCOUNT_ID}", account_id),
    ("${AWS_REGION}", region),
    ("${S3_BUCKET_PREFIX}", bucket_prefix),
    ("${APP_ENV}", app_env),
):
    content = content.replace(key, value)
Path(output_path).write_text(content, encoding="utf-8")
PY
}

ensure_role() {
  local role_name="$1"
  local trust_policy_path="$2"
  if resource_exists aws iam get-role --role-name "${role_name}"; then
    aws iam update-assume-role-policy \
      --role-name "${role_name}" \
      --policy-document "file://${trust_policy_path}"
    echo "  [갱신] IAM Role: ${role_name}"
  else
    aws iam create-role \
      --role-name "${role_name}" \
      --assume-role-policy-document "file://${trust_policy_path}" >/dev/null
    echo "  [생성] IAM Role: ${role_name}"
  fi
}

echo "AWS 부트스트랩 시작 (SERVICE=${SERVICE}, APP_ENV=${APP_ENV}, REGION=${AWS_REGION})"

# 3. S3 메달리온 3버킷 초기화 (실제 AWS 보안 설정 적용)
APP_ENV="${APP_ENV}" \
S3_BUCKET_PREFIX="${S3_BUCKET_PREFIX}" \
AWS_DEFAULT_REGION="${AWS_REGION}" \
S3_ENDPOINT_URL="" \
  "${SCRIPT_DIR}/init_s3.sh"

# 4. ECR 리포지토리 및 이미지 보존 수명주기 정책
if resource_exists aws ecr describe-repositories --region "${AWS_REGION}" --repository-names "${RESOURCE_PREFIX}"; then
  echo "  [유지] ECR: ${RESOURCE_PREFIX}"
else
  aws ecr create-repository \
    --region "${AWS_REGION}" \
    --repository-name "${RESOURCE_PREFIX}" \
    --image-scanning-configuration scanOnPush=true >/dev/null
  echo "  [생성] ECR: ${RESOURCE_PREFIX}"
fi

cat > "${TMP_DIR}/ecr-lifecycle.json" <<EOF
{"rules":[{"rulePriority":1,"description":"Keep latest ${ECR_KEEP_IMAGES} images","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":${ECR_KEEP_IMAGES}},"action":{"type":"expire"}}]}
EOF
aws ecr put-lifecycle-policy \
  --region "${AWS_REGION}" \
  --repository-name "${RESOURCE_PREFIX}" \
  --lifecycle-policy-text "file://${TMP_DIR}/ecr-lifecycle.json" >/dev/null

# 5. CloudWatch Log Group 및 보존 기간 (API 오류를 먼저 변수 대입으로 set -e 전파)
EXISTING_LOG_GROUPS="$(
  aws logs describe-log-groups \
    --region "${AWS_REGION}" \
    --log-group-name-prefix "${LOG_GROUP_NAME}" \
    --query "logGroups[].logGroupName" \
    --output text
)"
if printf '%s\n' "${EXISTING_LOG_GROUPS}" | tr '\t' '\n' | grep -Fx "${LOG_GROUP_NAME}" >/dev/null; then
  echo "  [유지] Log Group: ${LOG_GROUP_NAME}"
else
  aws logs create-log-group --region "${AWS_REGION}" --log-group-name "${LOG_GROUP_NAME}"
  echo "  [생성] Log Group: ${LOG_GROUP_NAME}"
fi
aws logs put-retention-policy \
  --region "${AWS_REGION}" \
  --log-group-name "${LOG_GROUP_NAME}" \
  --retention-in-days "${LOG_RETENTION_DAYS}"

# 6. SNS 알림 토픽 및 이메일 구독 (API 오류는 set -e 전파, Python으로 JSON 안전 판정)
SNS_TOPIC_ARN="$(aws sns create-topic --region "${AWS_REGION}" --name "${SNS_TOPIC_NAME}" --query TopicArn --output text)"
echo "  [준비] SNS Topic: ${SNS_TOPIC_ARN}"
if [[ -n "${ALERT_EMAIL}" ]]; then
  SUBS_JSON_PATH="${TMP_DIR}/sns-subscriptions.json"
  aws sns list-subscriptions-by-topic \
    --region "${AWS_REGION}" \
    --topic-arn "${SNS_TOPIC_ARN}" \
    --output json > "${SUBS_JSON_PATH}"

  IS_SUBSCRIBED="$(
    ALERT_EMAIL="${ALERT_EMAIL}" "${PYTHON_BIN}" - "${SUBS_JSON_PATH}" <<'PY'
import json, os, sys
from pathlib import Path

target_email = os.environ["ALERT_EMAIL"]
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
exists = any(
    sub.get("Protocol") == "email" and sub.get("Endpoint") == target_email
    for sub in payload.get("Subscriptions", ())
)
print("true" if exists else "false")
PY
  )"
  if [[ "${IS_SUBSCRIBED}" != "true" ]]; then
    aws sns subscribe \
      --region "${AWS_REGION}" \
      --topic-arn "${SNS_TOPIC_ARN}" \
      --protocol email \
      --notification-endpoint "${ALERT_EMAIL}" >/dev/null
    echo "  [구독] SNS 이메일 구독 요청 전송 (수신함에서 확인 링크 승인 필요)"
  fi
fi

# 7. Lambda 실행 IAM Role 및 최소 권한 정책
cat > "${TMP_DIR}/lambda-trust.json" <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
ensure_role "${LAMBDA_ROLE_NAME}" "${TMP_DIR}/lambda-trust.json"
render_policy "${LAMBDA_POLICY_TEMPLATE}" "${TMP_DIR}/lambda-policy.json"
aws iam put-role-policy \
  --role-name "${LAMBDA_ROLE_NAME}" \
  --policy-name "${RESOURCE_PREFIX}-least-privilege" \
  --policy-document "file://${TMP_DIR}/lambda-policy.json"

# 8. EventBridge Scheduler 실행 IAM Role (대상 Lambda 호출 전용)
cat > "${TMP_DIR}/scheduler-trust.json" <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"scheduler.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
ensure_role "${SCHEDULER_ROLE_NAME}" "${TMP_DIR}/scheduler-trust.json"
cat > "${TMP_DIR}/scheduler-policy.json" <<EOF
{"Version":"2012-10-17","Statement":[{"Sid":"InvokeTargetLambdaOnly","Effect":"Allow","Action":["lambda:InvokeFunction"],"Resource":"${LAMBDA_ARN}"}]}
EOF
aws iam put-role-policy \
  --role-name "${SCHEDULER_ROLE_NAME}" \
  --policy-name "${RESOURCE_PREFIX}-scheduler-invoke" \
  --policy-document "file://${TMP_DIR}/scheduler-policy.json"

# 9. CloudWatch 알람 3종 (Errors, Duration 80%, Throttles)
aws cloudwatch put-metric-alarm \
  --region "${AWS_REGION}" \
  --alarm-name "${RESOURCE_PREFIX}-errors" \
  --namespace "AWS/Lambda" \
  --metric-name "Errors" \
  --dimensions "Name=FunctionName,Value=${RESOURCE_PREFIX}" \
  --statistic Sum --period 300 --evaluation-periods 1 \
  --threshold 1 --comparison-operator GreaterThanOrEqualToThreshold \
  --treat-missing-data notBreaching \
  --alarm-actions "${SNS_TOPIC_ARN}"

aws cloudwatch put-metric-alarm \
  --region "${AWS_REGION}" \
  --alarm-name "${RESOURCE_PREFIX}-duration" \
  --namespace "AWS/Lambda" \
  --metric-name "Duration" \
  --dimensions "Name=FunctionName,Value=${RESOURCE_PREFIX}" \
  --statistic Maximum --period 300 --evaluation-periods 1 \
  --threshold "${DURATION_THRESHOLD_MS}" --comparison-operator GreaterThanOrEqualToThreshold \
  --treat-missing-data notBreaching \
  --alarm-actions "${SNS_TOPIC_ARN}"

aws cloudwatch put-metric-alarm \
  --region "${AWS_REGION}" \
  --alarm-name "${RESOURCE_PREFIX}-throttles" \
  --namespace "AWS/Lambda" \
  --metric-name "Throttles" \
  --dimensions "Name=FunctionName,Value=${RESOURCE_PREFIX}" \
  --statistic Sum --period 300 --evaluation-periods 1 \
  --threshold 1 --comparison-operator GreaterThanOrEqualToThreshold \
  --treat-missing-data notBreaching \
  --alarm-actions "${SNS_TOPIC_ARN}"
echo "  [준비] CloudWatch 알람 3종 (Errors, Duration>=${DURATION_THRESHOLD_MS}ms, Throttles)"

# 10. 선택: GitHub Actions OIDC 수동 실행 Role (main/develop 브랜치 제한)
if [[ -n "${GITHUB_REPO}" ]]; then
  OIDC_PROVIDER_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:oidc-provider/token.actions.githubusercontent.com"
  if ! resource_exists aws iam get-open-id-connect-provider --open-id-connect-provider-arn "${OIDC_PROVIDER_ARN}"; then
    aws iam create-open-id-connect-provider \
      --url "https://token.actions.githubusercontent.com" \
      --client-id-list "sts.amazonaws.com" >/dev/null
    echo "  [생성] GitHub OIDC Provider"
  fi

  cat > "${TMP_DIR}/github-oidc-trust.json" <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Federated":"${OIDC_PROVIDER_ARN}"},"Action":"sts:AssumeRoleWithWebIdentity","Condition":{"StringEquals":{"token.actions.githubusercontent.com:aud":"sts.amazonaws.com","token.actions.githubusercontent.com:sub":["repo:${GITHUB_REPO}:ref:refs/heads/main","repo:${GITHUB_REPO}:ref:refs/heads/develop"]}}}]}
EOF
  ensure_role "${GITHUB_OIDC_ROLE_NAME}" "${TMP_DIR}/github-oidc-trust.json"
  render_policy "${SCRIPT_DIR}/policies/github-oidc.json" "${TMP_DIR}/github-oidc-policy.json"
  aws iam put-role-policy \
    --role-name "${GITHUB_OIDC_ROLE_NAME}" \
    --policy-name "${RESOURCE_PREFIX}-github-oidc-invoke" \
    --policy-document "file://${TMP_DIR}/github-oidc-policy.json"
fi

echo "AWS 부트스트랩 완료."
