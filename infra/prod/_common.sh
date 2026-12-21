#!/usr/bin/env bash
# AWS 운영 스크립트(init_s3/bootstrap/deploy/teardown) 공용 헬퍼 (source 전용).

resource_exists() {
  local stderr_output
  local rc=0
  stderr_output="$("$@" 2>&1 >/dev/null)" || rc=$?
  if (( rc == 0 )); then
    return 0
  fi
  case "${stderr_output}" in
    *"(NoSuchEntity)"*|*"(NoSuchBucket)"*|*"(ResourceNotFoundException)"*|*"(RepositoryNotFoundException)"*|*"(NotFound)"*|*"(404)"*|*"404 Not Found"*)
      return 1
      ;;
    *)
      echo "오류: AWS 리소스 조회 실패 (exit=${rc}): $*" >&2
      [[ -n "${stderr_output}" ]] && echo "${stderr_output}" >&2
      exit 1
      ;;
  esac
}
