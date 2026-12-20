"""``python -m src.cli`` 도메인 서브커맨드 통합 CLI 진입점."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence

from src.cli.etl import register_etl_subparser
from src.common.sanitize import mask_sensitive_text


# ==============================================================================
# Public API Functions
# ==============================================================================
def main(argv: Sequence[str] | None = None) -> int:
    """도메인 서브커맨드 CLI 인자를 파싱·실행하고 JSON 결과를 stdout으로 출력한다.

    Args:
        argv (Sequence[str] | None, optional): 파싱할 CLI 인자 시퀀스. ``None``이면 ``sys.argv[1:]`` 사용.

    Returns:
        int: 정상 실행 시 ``0``, 예외 발생 시 ``1``.
    """
    # 1. 도메인 서브파서가 등록된 루트 파서 조립 및 인자 파싱
    parser = _build_root_parser()
    args = parser.parse_args(argv)

    # 2. 핸들러 실행 중 stdout 로그를 stderr로 리다이렉트(예외 시 마스킹 후 exit 1)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = args.handler(args)
    except Exception as exc:
        masked = mask_sensitive_text(f"{type(exc).__name__}: {exc}")
        sys.stderr.write(f"[ERROR] {masked}\n")
        return 1

    # 3. 실행 결과 딕셔너리를 UTF-8 JSON으로 stdout 출력 후 exit 0 반환
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _build_root_parser() -> argparse.ArgumentParser:
    """등록된 도메인 서브파서를 모두 결합한 루트 ArgumentParser를 생성한다."""
    # 1. 최상위 파서 및 필수 도메인 서브파서 컨테이너 생성
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="AssetMind 도메인별 통합 CLI",
    )
    subparsers = parser.add_subparsers(dest="domain", required=True, metavar="DOMAIN")

    # 2. 도메인 서브파서 등록(향후 mart·model·trade·agent 서브파서 추가 지점)
    register_etl_subparser(subparsers)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
