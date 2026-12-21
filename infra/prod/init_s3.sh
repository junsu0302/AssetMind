#!/usr/bin/env bash
# AWS S3(또는 로컬 커스텀 엔드포인트) 메달리온 3버킷(bronze/silver/gold) 멱등 초기화 스크립트.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"

# 1. 필수 도구 및 실행 환경변수 확정 (S3_ENDPOINT_URL 미설정 시 실제 AWS 사용)
command -v aws >/dev/null 2>&1 || {
  echo "오류: aws CLI가 설치되어 있지 않습니다." >&2
  exit 1
}

APP_ENV="${APP_ENV:?APP_ENV 환경변수를 지정하세요 (예: dev, prod).}"
S3_BUCKET_PREFIX="${S3_BUCKET_PREFIX:-data-pipeline}"
REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-ap-northeast-2}}"
ENDPOINT_URL="${S3_ENDPOINT_URL:-}"

AWS_ARGS=(--region "${REGION}")
if [[ -n "${ENDPOINT_URL}" ]]; then
  AWS_ARGS+=(--endpoint-url "${ENDPOINT_URL}")
fi

# 2. 환경별 버킷 네이밍 결정 (prod: prefix-{layer}, 그 외: prefix-env-{layer})
if [[ "${APP_ENV}" == "prod" ]]; then
  BUCKET_BASE="${S3_BUCKET_PREFIX}"
else
  BUCKET_BASE="${S3_BUCKET_PREFIX}-${APP_ENV}"
fi

BUCKETS=(
  "${BUCKET_BASE}-bronze"
  "${BUCKET_BASE}-silver"
  "${BUCKET_BASE}-gold"
)

echo "S3 버킷 초기화 시작 (APP_ENV=${APP_ENV}, REGION=${REGION}, ENDPOINT=${ENDPOINT_URL:-AWS})"

# 3. 버킷 멱등 생성 및 실제 AWS 대상 보안·암호화·수명주기 정책 적용
for bucket in "${BUCKETS[@]}"; do
  if resource_exists aws "${AWS_ARGS[@]}" s3api head-bucket --bucket "${bucket}"; then
    echo "  [유지] s3://${bucket}"
  else
    if [[ -z "${ENDPOINT_URL}" && "${REGION}" != "us-east-1" ]]; then
      aws "${AWS_ARGS[@]}" s3api create-bucket \
        --bucket "${bucket}" \
        --create-bucket-configuration "LocationConstraint=${REGION}" >/dev/null
    else
      aws "${AWS_ARGS[@]}" s3api create-bucket --bucket "${bucket}" >/dev/null
    fi
    echo "  [생성] s3://${bucket}"
  fi

  if [[ -z "${ENDPOINT_URL}" ]]; then
    aws "${AWS_ARGS[@]}" s3api put-public-access-block \
      --bucket "${bucket}" \
      --public-access-block-configuration \
      "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true"

    aws "${AWS_ARGS[@]}" s3api put-bucket-encryption \
      --bucket "${bucket}" \
      --server-side-encryption-configuration \
      '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'

    aws "${AWS_ARGS[@]}" s3api put-bucket-lifecycle-configuration \
      --bucket "${bucket}" \
      --lifecycle-configuration \
      '{"Rules":[{"ID":"abort-incomplete-multipart-7d","Status":"Enabled","Filter":{"Prefix":""},"AbortIncompleteMultipartUpload":{"DaysAfterInitiation":7}}]}'
  fi
done

echo "S3 버킷 초기화 완료."
