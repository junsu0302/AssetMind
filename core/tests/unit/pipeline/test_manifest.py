"""src.pipeline.manifest(BronzeRunManifest 모델 · 결정론적 키 · 레코드 카운터 · S3ManifestStore 계약) 단위 테스트."""

import io
import json
from typing import Any

import pytest
from botocore.exceptions import ClientError

from src.config.secrets import S3Settings
from src.exceptions import ConfigErrorCode, ConfigurationError, ReaderError
from src.pipeline.manifest import (
    MANIFEST_JOB_EMPTY,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    BronzeRunManifest,
    JobRunRecord,
    S3ManifestStore,
    SourceBundleRecord,
    build_bronze_manifest_key,
    count_extracted_records,
)


def test_bronze_run_manifest_roundtrip_properties_and_invalid_status_rejection() -> None:
    # 준비 (Arrange) — 성공·휴장·실패 3상태 작업이 혼재한 BronzeRunManifest 구성
    manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T09:00:00+09:00",
        sources={
            "kis_domestic_index": SourceBundleRecord(
                source_id="kis_domestic_index",
                provider="KIS",
                s3_key="bronze/api_raw/provider=kis/source=kis_domestic_index/year=2026/month=05/day=15/kis_domestic_index_20260515.jsonl.zst",
                job_ids=("kospi", "kosdaq"),
            )
        },
        jobs={
            "kospi": JobRunRecord("kospi", "kis_domestic_index", "KIS", MANIFEST_JOB_SUCCESS, 5),
            "kosdaq": JobRunRecord("kosdaq", "kis_domestic_index", "KIS", MANIFEST_JOB_EMPTY, 0),
            "fx_fail": JobRunRecord("fx_fail", "kis_fx", "KIS", MANIFEST_JOB_FAILED, 0, "timeout"),
        },
    )

    # 실행 (Act) — JSON 직렬화 → 역직렬화 왕복 및 비허용 상태 거부
    serialized = manifest.to_dict()
    restored = BronzeRunManifest.from_dict(json.loads(json.dumps(serialized)))

    # 검증 (Assert)
    assert restored == manifest
    assert serialized["summary"] == {
        "total_jobs": 3,
        "success_jobs": 1,
        "empty_jobs": 1,
        "failed_jobs": 1,
    }
    assert restored.failed_job_ids == ["fx_fail"]
    assert restored.empty_job_ids == ["kosdaq"]
    with pytest.raises(ValueError, match="유효하지 않은 매니페스트 작업 상태"):
        JobRunRecord.from_dict(
            {
                "job_id": "j1",
                "source_id": "s1",
                "provider": "KIS",
                "status": "PARTIAL",
            }
        )


def test_build_bronze_manifest_key_handles_daily_range_and_fail_fast_guards() -> None:
    # 준비 (Arrange) — 일배치 및 구간 백필 매니페스트 키 인자
    # 실행 (Act)
    daily_key = build_bronze_manifest_key("bronze/api_raw", "Bronze_Daily_Asia", "20260515")
    range_key = build_bronze_manifest_key(
        "/bronze/api_raw/",
        "bronze_daily_crypto",
        "20261204",
        start_date="20261101",
        end_date="20261204",
    )
    rootless_key = build_bronze_manifest_key("", "bronze_daily_crypto", "20261204")

    # 검증 (Assert) — 결정론적 키 규약 및 공백/슬래시/반쪽·역전 구간 차단
    assert daily_key == "bronze/api_raw/_manifests/workflow=bronze_daily_asia/date=20260515/manifest.json"
    assert (
        range_key
        == "bronze/api_raw/_manifests/workflow=bronze_daily_crypto/date=20261204/manifest_20261101_20261204.json"
    )
    assert rootless_key == "_manifests/workflow=bronze_daily_crypto/date=20261204/manifest.json"

    with pytest.raises(ValueError, match="workflow_id"):
        build_bronze_manifest_key("bronze", "bad/wf", "20260515")
    with pytest.raises(ValueError, match="함께 지정"):
        build_bronze_manifest_key("bronze", "wf", "20260515", start_date="20260501")
    with pytest.raises(ValueError, match="늦습니다"):
        build_bronze_manifest_key(
            "bronze", "wf", "20260515", start_date="20260520", end_date="20260515"
        )


def test_count_extracted_records_distinguishes_all_providers_empty_placeholders_and_meta_dicts() -> None:
    # 준비 (Arrange) — UPBIT · KIS(유효/빈 플레이스홀더) · FRED · ECOS(임의 루트) · 메타 전용 딕셔너리
    upbit_payload = [{"market": "KRW-BTC", "trade_price": 100}, {}]
    kis_valid = {"output1": {"stck_prpr": "2500"}, "output2": [{"stck_bsop_date": "20260515"}, {}]}
    kis_holiday_placeholder = {"output1": {"stck_prpr": "2500"}, "output2": [{}]}
    fred_payload = {"observations": [{"date": "2026-05-15", "value": "4.5"}]}
    ecos_payload = {"CustomStatService": {"row": [{"TIME": "20260515", "DATA_VALUE": "3.5"}]}}
    meta_only_dict = {"rt_cd": "0", "msg1": "정상"}

    # 실행 (Act) & 검증 (Assert)
    assert count_extracted_records(upbit_payload) == 1
    assert count_extracted_records(kis_valid) == 1
    assert count_extracted_records(kis_holiday_placeholder) == 0
    assert count_extracted_records(fred_payload) == 1
    assert count_extracted_records(ecos_payload) == 1
    assert count_extracted_records(meta_only_dict) == 0
    assert count_extracted_records(None) == 0


def test_s3_manifest_store_handles_roundtrip_not_found_corrupt_json_and_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 인메모리 S3 객체 dict 기반 경량 클라이언트 더블
    objects: dict[str, bytes] = {}

    class _InMemoryS3Client:
        def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
            objects[Key] = Body

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if Key not in objects:
                raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
            return {"Body": io.BytesIO(objects[Key])}

    store = S3ManifestStore(
        bucket_name="dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk"),
    )
    monkeypatch.setattr(store, "_ensure_client", lambda: _InMemoryS3Client())
    manifest = BronzeRunManifest(
        workflow_id="bronze_daily_crypto",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T09:10:00+09:00",
        sources={},
        jobs={"btc": JobRunRecord("btc", "upbit_daily", "UPBIT", MANIFEST_JOB_SUCCESS, 1)},
    )

    # 실행 (Act) — 1) 미존재 → None  2) 저장·복원 왕복  3) 비-dict 루트 JSON → ReaderError(should_retry=False)
    missing = store.load_manifest("bronze_daily_crypto", "20260515")
    saved_key = store.save_manifest(manifest)
    loaded = store.load_manifest("bronze_daily_crypto", "20260515")

    objects[saved_key] = b"[1, 2, 3]"
    with pytest.raises(ReaderError) as exc_corrupt:
        store.load_manifest("bronze_daily_crypto", "20260515")

    # 4) 클라이언트 초기화 ConfigurationError는 LoaderError/ReaderError로 삼키지 않고 원형 재전파
    def _raise_cfg_err() -> Any:
        raise ConfigurationError("bad s3", error_code=ConfigErrorCode.SECRET_VALIDATION)

    monkeypatch.setattr(store, "_ensure_client", _raise_cfg_err)
    with pytest.raises(ConfigurationError):
        store.save_manifest(manifest)
    with pytest.raises(ConfigurationError):
        store.load_manifest("bronze_daily_crypto", "20260515")

    # 검증 (Assert)
    assert missing is None
    assert loaded == manifest
    assert exc_corrupt.value.should_retry is False
