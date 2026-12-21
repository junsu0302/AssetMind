#!/bin/sh
# 로컬 MinIO dev 메달리온 버킷 멱등 초기화 스크립트 (BUCKET_NAMES / 단일 BUCKET_NAME 호환).
set -eu

# 1. 연결 대상 및 버킷 목록 확정
ENDPOINT_URL="${ENDPOINT_URL:-http://minio:9000}"
ACCESS_KEY="${MINIO_ROOT_USER:-${AWS_ACCESS_KEY_ID:-}}"
SECRET_KEY="${MINIO_ROOT_PASSWORD:-${AWS_SECRET_ACCESS_KEY:-}}"
DEFAULT_BUCKETS="data-pipeline-dev-bronze data-pipeline-dev-silver data-pipeline-dev-gold"
RAW_BUCKETS="${BUCKET_NAMES:-${BUCKET_NAME:-${DEFAULT_BUCKETS}}}"

if [ -z "${ACCESS_KEY}" ] || [ -z "${SECRET_KEY}" ]; then
  echo "오류: MinIO 자격증명(MINIO_ROOT_USER/PASSWORD 또는 AWS_ACCESS_KEY_ID/SECRET_ACCESS_KEY)이 필요합니다." >&2
  exit 1
fi

# 2. MinIO 서버 연결 및 mc alias 등록 대기 (최대 60초)
echo "MinIO 서버(${ENDPOINT_URL}) 연결 대기 중..."
ATTEMPT=0
until mc alias set myminio "${ENDPOINT_URL}" "${ACCESS_KEY}" "${SECRET_KEY}" >/dev/null 2>&1; do
  ATTEMPT=$((ATTEMPT + 1))
  if [ "${ATTEMPT}" -ge 30 ]; then
    echo "오류: MinIO 서버에 연결하지 못했습니다 (${ENDPOINT_URL})." >&2
    exit 1
  fi
  sleep 2
done
echo "MinIO 서버 연결 완료."

# 3. 쉼표/공백 구분 버킷 목록을 순회하며 멱등 생성
NORMALIZED_BUCKETS="$(printf '%s' "${RAW_BUCKETS}" | tr ',' ' ')"
for bucket in ${NORMALIZED_BUCKETS}; do
  [ -z "${bucket}" ] && continue
  if mc ls "myminio/${bucket}" >/dev/null 2>&1; then
    echo "  [유지] ${bucket}"
  else
    mc mb "myminio/${bucket}"
    echo "  [생성] ${bucket}"
  fi
done

echo "MinIO 버킷 초기화 완료."
