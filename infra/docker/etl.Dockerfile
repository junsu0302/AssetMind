# syntax=docker/dockerfile:1.7

# ==============================================================================
# Stage 1: Builder — Poetry로 main(ETL) 전용 의존성만 격리 /opt/venv에 설치
# ==============================================================================
FROM public.ecr.aws/lambda/python:3.12 AS builder

ENV PIP_NO_CACHE_DIR=1 \
    POETRY_VERSION=">=2.0.0,<3.0.0" \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=false

WORKDIR /build

# 1. Poetry는 시스템 Python(/var/lang)에 설치하여 런타임 /opt/venv에 혼입 차단
RUN python -m pip install --upgrade pip \
    && python -m pip install "poetry${POETRY_VERSION}" \
    && python -m venv /opt/venv

# 2. 의존성 메타데이터만 먼저 복사해 Docker 레이어 캐시 효율 극대화
COPY pyproject.toml poetry.lock ./

# 3. 격리된 /opt/venv에 main 그룹(--no-root) 패키지 설치 및 순수 Python 바이트코드 캐시 정리(AL2023 minimal find 미포함 대응)
RUN VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    poetry install --only main --no-root --no-ansi \
    && python -c "import pathlib, shutil; root = pathlib.Path('/opt/venv'); [shutil.rmtree(p, ignore_errors=True) for p in root.rglob('__pycache__')]; [p.unlink(missing_ok=True) for pat in ('*.pyc', '*.pyo') for p in root.rglob(pat)]"


# ==============================================================================
# Stage 2: Runtime — AWS Lambda(arm64 네이티브) + 로컬 CLI 공용 경량 이미지
# ==============================================================================
FROM public.ecr.aws/lambda/python:3.12 AS runtime

ENV APP_ENV=prod \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/var/task/core:/var/task:/opt/venv/lib/python3.12/site-packages

WORKDIR /var/task

# 1. builder에서 설치한 ETL 전용 가상환경 복사
COPY --from=builder /opt/venv /opt/venv

# 2. 루트 마커(pyproject.toml), 코어 코드, 설정, 메타데이터, Lambda 어댑터 복사
COPY pyproject.toml ./pyproject.toml
COPY core/src/ ./core/src/
COPY configs/ ./configs/
COPY data/metadata/ ./data/metadata/
COPY infra/prod/entrypoints/etl_lambda.py ./infra/prod/entrypoints/etl_lambda.py

CMD ["infra.prod.entrypoints.etl_lambda.handler"]
