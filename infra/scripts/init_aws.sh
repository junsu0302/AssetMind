#!/usr/bin/env bash
set -euo pipefail

APP_ENV="${APP_ENV:-dev}"
ENDPOINT_URL="${S3_ENDPOINT_URL:-${LOCAL_S3_ENDPOINT:-http://localhost:9000}}"
REGION="${AWS_DEFAULT_REGION:-ap-northeast-2}"

if [[ "${APP_ENV}" == "prod" ]]; then
  BUCKETS=(
    "data-pipeline-bronze"
    "data-pipeline-silver"
    "data-pipeline-gold"
  )
else
  BUCKETS=(
    "data-pipeline-dev-bronze"
    "data-pipeline-dev-silver"
    "data-pipeline-dev-gold"
  )
fi

echo "==============================================="
echo "S3 Bucket Initialization Started (APP_ENV=${APP_ENV}, ENDPOINT=${ENDPOINT_URL}, REGION=${REGION})"
echo "==============================================="

for bucket in "${BUCKETS[@]}"; do
  if aws --endpoint-url="${ENDPOINT_URL}" --region="${REGION}" s3api head-bucket --bucket "${bucket}" >/dev/null 2>&1; then
    echo "Bucket already exists: s3://${bucket}. Skipping..."
  else
    aws --endpoint-url="${ENDPOINT_URL}" --region="${REGION}" s3 mb "s3://${bucket}"
    echo "Created bucket: s3://${bucket}"
  fi
done

echo "==============================================="
echo "S3 Bucket Initialization Completed!"
echo "==============================================="
