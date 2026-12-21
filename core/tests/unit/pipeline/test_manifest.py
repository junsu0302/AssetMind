"""src.pipeline.controls.manifest(Bronze·Silver·Gold 매니페스트 모델 · 결정론적 키 · 레코드 카운터 · S3ManifestStore) 단위 테스트."""

import io
import json
from typing import Any

import pytest
from botocore.exceptions import ClientError

from src.config.secrets import S3Settings
from src.exceptions import ConfigErrorCode, ConfigurationError, LoaderError, ReaderError
from src.pipeline.controls.manifest import (
    MANIFEST_GOLD_EMPTY,
    MANIFEST_GOLD_FAILED,
    MANIFEST_GOLD_SUCCESS,
    MANIFEST_JOB_EMPTY,
    MANIFEST_JOB_FAILED,
    MANIFEST_JOB_SUCCESS,
    MANIFEST_SILVER_EMPTY,
    MANIFEST_SILVER_FAILED,
    MANIFEST_SILVER_SUCCESS,
    BronzeRunManifest,
    GoldRunManifest,
    JobRunRecord,
    S3ManifestStore,
    SilverRunManifest,
    SourceBundleRecord,
    build_bronze_manifest_key,
    build_gold_manifest_key,
    build_silver_manifest_key,
    count_extracted_records,
)


def _make_in_memory_s3_client(
    objects: dict[str, bytes],
    *,
    put_error: Exception | None = None,
    get_error: Exception | None = None,
) -> Any:
    """단일 PUT/GET 매니페스트 영속화 검증용 경량 인메모리 S3 클라이언트 더블을 생성한다."""

    class _InMemoryS3Client:
        def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
            if put_error is not None:
                raise put_error
            objects[Key] = Body

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if get_error is not None:
                raise get_error
            if Key not in objects:
                raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")
            return {"Body": io.BytesIO(objects[Key])}

    return _InMemoryS3Client()


def test_bronze_run_manifest_roundtrip_properties_and_invalid_status_rejection() -> None:
    # 준비 (Arrange) — 단일일(성공·휴장·실패 3상태) 및 백필 구간(start_date·end_date) BronzeRunManifest 구성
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
            "kospi200": JobRunRecord("kospi200", "kis_domestic_index", "KIS", MANIFEST_JOB_SUCCESS, 3),
            "kosdaq150": JobRunRecord("kosdaq150", "kis_domestic_index", "KIS", MANIFEST_JOB_SUCCESS, 2),
            "z_empty": JobRunRecord("z_empty", "kis_domestic_index", "KIS", MANIFEST_JOB_EMPTY, 0),
            "a_empty": JobRunRecord("a_empty", "kis_domestic_index", "KIS", MANIFEST_JOB_EMPTY, 0),
            "fx_fail": JobRunRecord("fx_fail", "kis_fx", "KIS", MANIFEST_JOB_FAILED, 0, "timeout"),
        },
    )
    range_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_asia",
        execution_date="20260515",
        extract_mode="RANGE",
        created_at="2026-05-15T09:05:00+09:00",
        sources={},
        jobs={"kospi": JobRunRecord("kospi", "kis_domestic_index", "KIS", MANIFEST_JOB_SUCCESS, 10)},
        start_date="20260501",
        end_date="20260515",
    )

    # 실행 (Act) — 단일일·백필 구간 JSON 직렬화 → 역직렬화 왕복 및 비허용 상태 거부
    serialized = manifest.to_dict()
    restored = BronzeRunManifest.from_dict(json.loads(json.dumps(serialized)))
    serialized_range = range_manifest.to_dict()
    restored_range = BronzeRunManifest.from_dict(json.loads(json.dumps(serialized_range)))

    # 검증 (Assert)
    assert restored == manifest
    assert restored.start_date is None and restored.end_date is None
    assert restored_range == range_manifest
    assert (serialized_range["start_date"], serialized_range["end_date"]) == ("20260501", "20260515")
    assert serialized["summary"] == {
        "total_jobs": 6,
        "success_jobs": 3,
        "empty_jobs": 2,
        "failed_jobs": 1,
    }
    assert restored.failed_job_ids == ["fx_fail"]
    assert restored.empty_job_ids == ["a_empty", "z_empty"]
    with pytest.raises(ValueError, match="유효하지 않은 매니페스트 작업 상태"):
        JobRunRecord.from_dict(
            {
                "job_id": "j1",
                "source_id": "s1",
                "provider": "KIS",
                "status": "PARTIAL",
            }
        )


def test_silver_run_manifest_contract_roundtrip_defensive_copy_and_fail_fast_guards() -> None:
    # 준비 (Arrange) — 허용 3상태(SUCCESS·EMPTY_MARKET·FAILED) 및 선택 필드 포함/생략 입력
    full_manifest = SilverRunManifest(
        workflow_id="silver_daily_asia",
        market="asia",
        execution_date="20260515",
        status=MANIFEST_SILVER_SUCCESS,
        created_at="2026-05-15T16:10:00+09:00",
        loaded_tables={"market": 12, "macro": 4},
        invalid_quality_rows=2,
        max_trade_date="20260515",
        start_date="20260501",
        end_date="20260515",
        error=None,
    )
    empty_manifest = SilverRunManifest(
        workflow_id="silver_daily_global",
        market="global",
        execution_date="20260515",
        status=MANIFEST_SILVER_EMPTY,
        created_at="2026-05-15T16:15:00+09:00",
        loaded_tables={},
    )
    failed_manifest = SilverRunManifest(
        workflow_id="silver_daily_crypto",
        market="crypto",
        execution_date="20260515",
        status=MANIFEST_SILVER_FAILED,
        created_at="2026-05-15T16:20:00+09:00",
        loaded_tables={},
        error="상류 Bronze 수집 실패 1건 감지",
    )

    # 실행 (Act) — 직렬화·역직렬화 왕복, loaded_tables 방어 복사 변이 시도, 선택 필드 누락 복원
    serialized_full = full_manifest.to_dict()
    serialized_full["loaded_tables"]["market"] = 999  # 원본 방어 복사 검증용 변이

    source_raw: dict[str, Any] = {
        "workflow_id": "silver_daily_asia",
        "market": "asia",
        "execution_date": "20260515",
        "status": MANIFEST_SILVER_SUCCESS,
        "created_at": "2026-05-15T16:10:00+09:00",
        "loaded_tables": {"market": 12, "macro": 4},
        "invalid_quality_rows": 2,
        "max_trade_date": "20260515",
        "start_date": "20260501",
        "end_date": "20260515",
        "error": None,
    }
    restored_full = SilverRunManifest.from_dict(source_raw)
    source_raw["loaded_tables"]["injected"] = 1  # 입력 딕셔너리 변이가 복원 객체에 전파되지 않아야 함

    restored_empty = SilverRunManifest.from_dict(json.loads(json.dumps(empty_manifest.to_dict())))
    restored_failed = SilverRunManifest.from_dict(json.loads(json.dumps(failed_manifest.to_dict())))
    restored_minimal = SilverRunManifest.from_dict(
        {
            "workflow_id": "silver_daily_asia",
            "market": "asia",
            "execution_date": "20260515",
            "status": MANIFEST_SILVER_EMPTY,
            "loaded_tables": None,
        }
    )

    # 검증 (Assert) — 왕복 정합성, 방어 복사 불변식, __post_init__ 상태 차단 및 loaded_tables 타입 가드
    assert full_manifest.loaded_tables == {"market": 12, "macro": 4}
    assert restored_full == full_manifest
    assert "injected" not in restored_full.loaded_tables
    assert restored_empty == empty_manifest
    assert restored_failed == failed_manifest
    assert restored_failed.error == "상류 Bronze 수집 실패 1건 감지"
    assert restored_minimal.loaded_tables == {}
    assert restored_minimal.max_trade_date is None
    assert restored_minimal.start_date is None
    assert restored_minimal.end_date is None
    assert restored_minimal.error is None
    assert restored_minimal.created_at  # created_at 누락 시 KST ISO 기본 생성

    with pytest.raises(ValueError, match="유효하지 않은 Silver 매니페스트 상태"):
        SilverRunManifest(
            workflow_id="silver_daily_asia",
            market="asia",
            execution_date="20260515",
            status="PARTIAL",
            created_at="2026-05-15T16:10:00+09:00",
            loaded_tables={},
        )
    with pytest.raises(ValueError, match="유효하지 않은 Silver 매니페스트 상태"):
        SilverRunManifest.from_dict(
            {
                "workflow_id": "silver_daily_asia",
                "market": "asia",
                "execution_date": "20260515",
                "status": "UNKNOWN",
                "loaded_tables": {},
            }
        )
    with pytest.raises(TypeError, match="loaded_tables"):
        SilverRunManifest.from_dict(
            {
                "workflow_id": "silver_daily_asia",
                "market": "asia",
                "execution_date": "20260515",
                "status": MANIFEST_SILVER_SUCCESS,
                "loaded_tables": ["market"],
            }
        )


def test_gold_run_manifest_contract_roundtrip_defensive_copy_and_fail_fast_guards() -> None:
    # 준비 (Arrange) — 단일일·백필 구간·EMPTY_MARKET·FAILED(error 포함) GoldRunManifest 및 선택 필드 생략 입력
    daily_manifest = GoldRunManifest(
        workflow_id="gold_daily_feature_store",
        execution_date="20260515",
        status=MANIFEST_GOLD_SUCCESS,
        created_at="2026-05-15T17:00:00+09:00",
        loaded_tables={"market": 12, "cross_domain": 4},
        evaluated_days=1,
        upstream_manifests={
            "silver_daily_asia": "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest.json",
        },
    )
    range_manifest = GoldRunManifest(
        workflow_id="gold_daily_feature_store",
        execution_date="20260515",
        status=MANIFEST_GOLD_SUCCESS,
        created_at="2026-05-15T17:05:00+09:00",
        loaded_tables={"market": 120},
        evaluated_days=10,
        upstream_manifests={
            "silver_daily_asia": (
                "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest_20260501_20260515.json"
            ),
        },
        start_date="20260501",
        end_date="20260515",
    )
    failed_manifest = GoldRunManifest(
        workflow_id="gold_daily_feature_store",
        execution_date="20260515",
        status=MANIFEST_GOLD_FAILED,
        created_at="2026-05-15T17:10:00+09:00",
        loaded_tables={},
        evaluated_days=0,
        upstream_manifests={},
        error="상류 Silver 매니페스트 누락",
    )

    # 실행 (Act) — JSON 왕복, to_dict/from_dict 방어 복사 변이, 선택 필드 누락 복원
    serialized_daily = daily_manifest.to_dict()
    restored_daily = GoldRunManifest.from_dict(json.loads(json.dumps(serialized_daily)))
    serialized_daily["loaded_tables"]["market"] = 999
    serialized_daily["upstream_manifests"]["silver_daily_asia"] = "tampered"

    source_raw: dict[str, Any] = {
        "workflow_id": "gold_daily_feature_store",
        "execution_date": "20260515",
        "status": MANIFEST_GOLD_SUCCESS,
        "created_at": "2026-05-15T17:05:00+09:00",
        "loaded_tables": {"market": 120},
        "evaluated_days": 10,
        "upstream_manifests": {
            "silver_daily_asia": (
                "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest_20260501_20260515.json"
            ),
        },
        "start_date": "20260501",
        "end_date": "20260515",
    }
    restored_range = GoldRunManifest.from_dict(source_raw)
    source_raw["loaded_tables"]["injected"] = 1
    source_raw["upstream_manifests"]["injected"] = "silver/bad.json"

    restored_failed = GoldRunManifest.from_dict(json.loads(json.dumps(failed_manifest.to_dict())))
    restored_minimal = GoldRunManifest.from_dict(
        {
            "workflow_id": "gold_daily_feature_store",
            "execution_date": "20260515",
            "status": MANIFEST_GOLD_EMPTY,
            "loaded_tables": None,
        }
    )

    # 검증 (Assert) — 왕복 정합성, 방어 복사 불변식, 비허용 상태 및 비매핑 타입 Fail-Fast
    assert daily_manifest.loaded_tables == {"market": 12, "cross_domain": 4}
    assert daily_manifest.upstream_manifests == {
        "silver_daily_asia": "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest.json",
    }
    assert restored_daily == daily_manifest
    assert restored_daily.start_date is None and restored_daily.end_date is None
    assert restored_range == range_manifest
    assert "injected" not in restored_range.loaded_tables
    assert "injected" not in restored_range.upstream_manifests
    assert restored_failed == failed_manifest
    assert restored_failed.error == "상류 Silver 매니페스트 누락"
    assert restored_minimal.loaded_tables == {}
    assert restored_minimal.upstream_manifests == {}
    assert restored_minimal.evaluated_days == 0
    assert restored_minimal.start_date is None and restored_minimal.end_date is None
    assert restored_minimal.error is None
    assert restored_minimal.created_at

    with pytest.raises(ValueError, match="유효하지 않은 Gold 매니페스트 상태"):
        GoldRunManifest(
            workflow_id="gold_daily_feature_store",
            execution_date="20260515",
            status="PARTIAL",
            created_at="2026-05-15T17:00:00+09:00",
            loaded_tables={},
        )
    with pytest.raises(ValueError, match="유효하지 않은 Gold 매니페스트 상태"):
        GoldRunManifest.from_dict(
            {
                "workflow_id": "gold_daily_feature_store",
                "execution_date": "20260515",
                "status": "UNKNOWN",
                "loaded_tables": {},
            }
        )
    with pytest.raises(TypeError, match="loaded_tables"):
        GoldRunManifest.from_dict(
            {
                "workflow_id": "gold_daily_feature_store",
                "execution_date": "20260515",
                "status": MANIFEST_GOLD_SUCCESS,
                "loaded_tables": ["market"],
            }
        )
    with pytest.raises(TypeError, match="upstream_manifests"):
        GoldRunManifest.from_dict(
            {
                "workflow_id": "gold_daily_feature_store",
                "execution_date": "20260515",
                "status": MANIFEST_GOLD_SUCCESS,
                "loaded_tables": {},
                "upstream_manifests": ["silver_daily_asia"],
            }
        )


def test_build_bronze_and_silver_manifest_keys_handle_daily_range_and_fail_fast_guards() -> None:
    # 준비 (Arrange) — 일배치·구간 백필·단일일 백필 경계·루트리스 매니페스트 키 인자
    bronze_prefix = "bronze/api_raw"
    silver_prefix = "/silver/"
    single_day = "20260515"
    range_start, range_end = "20261101", "20261204"

    # 실행 (Act) — 정상 키 산출(단일일·다일 구간·동일일 구간·루트리스) 및 가드 위반 포획
    bronze_daily = build_bronze_manifest_key(bronze_prefix, "Bronze_Daily_Asia", single_day)
    bronze_range = build_bronze_manifest_key(
        f"/{bronze_prefix}/",
        "bronze_daily_crypto",
        range_end,
        start_date=range_start,
        end_date=range_end,
    )
    bronze_same_day_range = build_bronze_manifest_key(
        bronze_prefix,
        "bronze_daily_asia",
        single_day,
        start_date=single_day,
        end_date=single_day,
    )
    bronze_rootless = build_bronze_manifest_key("", "bronze_daily_crypto", range_end)

    silver_daily = build_silver_manifest_key("silver", "Silver_Daily_Asia", single_day)
    silver_range = build_silver_manifest_key(
        silver_prefix,
        "silver_daily_global",
        range_end,
        start_date=range_start,
        end_date=range_end,
    )
    with pytest.raises(ValueError, match="workflow_id") as exc_slash_wf:
        build_bronze_manifest_key("bronze", "bad/wf", single_day)
    with pytest.raises(ValueError, match="workflow_id") as exc_blank_wf:
        build_silver_manifest_key("silver", "   ", single_day)
    with pytest.raises(ValueError, match="함께 지정") as exc_only_start:
        build_silver_manifest_key("silver", "wf", single_day, start_date="20260501")
    with pytest.raises(ValueError, match="함께 지정") as exc_only_end:
        build_bronze_manifest_key("bronze", "wf", single_day, start_date=None, end_date=single_day)
    with pytest.raises(ValueError, match="늦습니다") as exc_reversed_range:
        build_silver_manifest_key(
            "silver", "wf", single_day, start_date="20260520", end_date=single_day
        )

    # 검증 (Assert) — 결정론적 키 규약, 단일일 백필 경계(start==end 허용) 및 공백/슬래시/비대칭·역전 구간 차단
    assert bronze_daily == "bronze/api_raw/_manifests/workflow=bronze_daily_asia/date=20260515/manifest.json"
    assert (
        bronze_range
        == "bronze/api_raw/_manifests/workflow=bronze_daily_crypto/date=20261204/manifest_20261101_20261204.json"
    )
    assert (
        bronze_same_day_range
        == "bronze/api_raw/_manifests/workflow=bronze_daily_asia/date=20260515/manifest_20260515_20260515.json"
    )
    assert bronze_rootless == "_manifests/workflow=bronze_daily_crypto/date=20261204/manifest.json"
    assert silver_daily == "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest.json"
    assert (
        silver_range
        == "silver/_manifests/workflow=silver_daily_global/date=20261204/manifest_20261101_20261204.json"
    )
    assert exc_slash_wf.value is not None
    assert exc_blank_wf.value is not None
    assert exc_only_start.value is not None
    assert exc_only_end.value is not None
    assert exc_reversed_range.value is not None


def test_build_gold_manifest_key_handles_daily_range_and_invalid_dates() -> None:
    # 준비 (Arrange) — Gold 단일일·백필 구간 및 잘못된 날짜(형식·달력·역전 구간) 입력
    prefix = "/gold/feature_store/"
    workflow_id = "Gold_Daily_Feature_Store"

    # 실행 (Act) — 정상 키 산출 및 잘못된 날짜 거부
    daily_key = build_gold_manifest_key("gold/feature_store", workflow_id, "20260515")
    range_key = build_gold_manifest_key(
        prefix,
        workflow_id,
        "20261204",
        start_date="20261101",
        end_date="20261204",
    )
    with pytest.raises(ValueError, match="YYYYMMDD"):
        build_gold_manifest_key(prefix, workflow_id, "2026-05-15")
    with pytest.raises(ValueError):
        build_gold_manifest_key(prefix, workflow_id, "20260230")
    with pytest.raises(ValueError, match="늦습니다"):
        build_gold_manifest_key(
            prefix, workflow_id, "20260515", start_date="20260520", end_date="20260515"
        )

    # 검증 (Assert)
    assert (
        daily_key
        == "gold/feature_store/_manifests/workflow=gold_daily_feature_store/date=20260515/manifest.json"
    )
    assert (
        range_key
        == "gold/feature_store/_manifests/workflow=gold_daily_feature_store/date=20261204/manifest_20261101_20261204.json"
    )


def test_count_extracted_records_distinguishes_all_providers_empty_placeholders_and_meta_dicts() -> None:
    # 준비 (Arrange) — UPBIT · KIS(유효/빈 플레이스홀더) · FRED · ECOS(임의 루트) · 메타 전용 딕셔너리
    upbit_payload = [{"market": "KRW-BTC", "trade_price": 100}, {}]
    kis_valid = {"output1": {"stck_prpr": "2500"}, "output2": [{"stck_bsop_date": "20260515"}, {}]}
    kis_holiday_placeholder = {"output1": {"stck_prpr": "2500"}, "output2": [{}]}
    fred_payload = {"observations": [{"date": "2026-05-15", "value": "4.5"}]}
    ecos_payload = {"CustomStatService": {"row": [{"TIME": "20260515", "DATA_VALUE": "3.5"}]}}
    meta_only_dict = {"rt_cd": "0", "msg1": "정상"}

    # 실행 (Act)
    counts = (
        count_extracted_records(upbit_payload),
        count_extracted_records(kis_valid),
        count_extracted_records(kis_holiday_placeholder),
        count_extracted_records(fred_payload),
        count_extracted_records(ecos_payload),
        count_extracted_records(meta_only_dict),
        count_extracted_records(None),
    )

    # 검증 (Assert)
    assert counts == (1, 1, 0, 1, 1, 0, 0)


def test_count_extracted_records_supports_output_key_and_precedence() -> None:
    # 준비 (Arrange) — output 단독, (output2 -> output -> observations) 우선순위 및 비-리스트 output 스킵
    output_only = {"output": [1, 2]}
    output2_precedes_output = {"output2": [], "output": [1]}
    output_precedes_observations = {"output": [], "observations": [1]}
    non_list_output_falls_through = {
        "output": {"meta": "only"},
        "observations": [{"date": "2026-05-15"}],
    }

    # 실행 (Act)
    counts = (
        count_extracted_records(output_only),
        count_extracted_records(output2_precedes_output),
        count_extracted_records(output_precedes_observations),
        count_extracted_records(non_list_output_falls_through),
    )

    # 검증 (Assert)
    assert counts == (2, 0, 0, 1)


def test_s3_manifest_store_bronze_lifecycle_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 인메모리 S3 객체 dict 기반 경량 클라이언트 더블
    objects: dict[str, bytes] = {}
    store = S3ManifestStore(
        bucket_name="dev-bronze",
        region="ap-northeast-2",
        prefix="bronze/api_raw",
        s3_settings=S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk"),
    )
    monkeypatch.setattr(store, "_ensure_client", lambda: _make_in_memory_s3_client(objects))
    manifest = BronzeRunManifest(
        workflow_id="bronze_daily_crypto",
        execution_date="20260515",
        extract_mode="TODAY",
        created_at="2026-05-15T09:10:00+09:00",
        sources={},
        jobs={"btc": JobRunRecord("btc", "upbit_daily", "UPBIT", MANIFEST_JOB_SUCCESS, 1)},
    )
    range_manifest = BronzeRunManifest(
        workflow_id="bronze_daily_crypto",
        execution_date="20260515",
        extract_mode="RANGE",
        created_at="2026-05-15T09:20:00+09:00",
        sources={},
        jobs={"btc": JobRunRecord("btc", "upbit_daily", "UPBIT", MANIFEST_JOB_SUCCESS, 15)},
        start_date="20260501",
        end_date="20260515",
    )

    # 실행 (Act) — 1) 미존재 → None  2) 단일일·백필 구간 저장·복원 왕복  3) 비-dict 루트 JSON & 스키마 오염 → ReaderError(should_retry=False)
    missing = store.load_manifest("bronze_daily_crypto", "20260515")
    saved_key = store.save_manifest(manifest)
    saved_range_key = store.save_manifest(range_manifest)
    loaded = store.load_manifest("bronze_daily_crypto", "20260515")
    loaded_range = store.load_manifest(
        "bronze_daily_crypto",
        "20260515",
        start_date="20260501",
        end_date="20260515",
    )

    objects[saved_key] = b"[1, 2, 3]"
    with pytest.raises(ReaderError) as exc_non_dict:
        store.load_manifest("bronze_daily_crypto", "20260515")

    objects[saved_key] = json.dumps(
        {
            "workflow_id": "bronze_daily_crypto",
            "execution_date": "20260515",
            "extract_mode": "TODAY",
            "jobs": {"btc": {"job_id": "btc", "source_id": "u", "provider": "UPBIT", "status": "BOGUS"}},
        }
    ).encode("utf-8")
    with pytest.raises(ReaderError) as exc_bad_schema:
        store.load_manifest("bronze_daily_crypto", "20260515")

    # 4) 비-404 S3 ClientError(재시도 가능 ReaderError) 및 put_object 장애(LoaderError)
    class _FailingS3Client:
        def put_object(self, **kwargs: Any) -> None:
            raise RuntimeError("s3 put timeout")

        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject")

    monkeypatch.setattr(store, "_ensure_client", lambda: _FailingS3Client())
    with pytest.raises(LoaderError) as exc_put_fail:
        store.save_manifest(manifest)
    with pytest.raises(ReaderError) as exc_access_denied:
        store.load_manifest("bronze_daily_crypto", "20260515")

    # 5) 클라이언트 초기화 ConfigurationError는 LoaderError/ReaderError로 삼키지 않고 원형 재전파
    def _raise_cfg_err() -> Any:
        raise ConfigurationError("bad s3", error_code=ConfigErrorCode.SECRET_VALIDATION)

    monkeypatch.setattr(store, "_ensure_client", _raise_cfg_err)
    with pytest.raises(ConfigurationError):
        store.save_manifest(manifest)
    with pytest.raises(ConfigurationError):
        store.load_manifest("bronze_daily_crypto", "20260515")

    # 검증 (Assert)
    assert missing is None
    assert saved_key == "bronze/api_raw/_manifests/workflow=bronze_daily_crypto/date=20260515/manifest.json"
    assert (
        saved_range_key
        == "bronze/api_raw/_manifests/workflow=bronze_daily_crypto/date=20260515/manifest_20260501_20260515.json"
    )
    assert loaded == manifest
    assert loaded_range == range_manifest
    assert exc_non_dict.value.should_retry is False
    assert exc_bad_schema.value.should_retry is False
    assert exc_put_fail.value.should_retry is True
    assert exc_access_denied.value.should_retry is True


def test_s3_manifest_store_silver_manifest_daily_range_not_found_and_corruption_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 단일일·백필 구간 SilverRunManifest 및 인메모리 S3 저장소
    objects: dict[str, bytes] = {}
    store = S3ManifestStore(
        bucket_name="dev-silver",
        region="ap-northeast-2",
        prefix="silver",
        s3_settings=S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk"),
    )
    monkeypatch.setattr(store, "_ensure_client", lambda: _make_in_memory_s3_client(objects))

    daily_manifest = SilverRunManifest(
        workflow_id="silver_daily_asia",
        market="asia",
        execution_date="20260515",
        status=MANIFEST_SILVER_SUCCESS,
        created_at="2026-05-15T16:10:00+09:00",
        loaded_tables={"market": 10, "macro": 3},
        invalid_quality_rows=1,
        max_trade_date="20260515",
    )
    range_manifest = SilverRunManifest(
        workflow_id="silver_daily_asia",
        market="asia",
        execution_date="20260515",
        status=MANIFEST_SILVER_SUCCESS,
        created_at="2026-05-15T16:20:00+09:00",
        loaded_tables={"market": 100},
        max_trade_date="20260515",
        start_date="20260501",
        end_date="20260515",
    )

    # 실행 (Act) — 1) 미존재 → None  2) 단일일·백필 구간 독립 저장·복원  3) JSON 구문 손상·비허용 상태 차단
    missing_daily = store.load_silver_manifest("silver_daily_asia", "20260515")
    saved_daily_key = store.save_silver_manifest(daily_manifest)
    saved_range_key = store.save_silver_manifest(range_manifest)
    loaded_daily = store.load_silver_manifest("silver_daily_asia", "20260515")
    loaded_range = store.load_silver_manifest(
        "silver_daily_asia",
        "20260515",
        start_date="20260501",
        end_date="20260515",
    )

    objects[saved_daily_key] = b"{corrupt json"
    with pytest.raises(ReaderError) as exc_corrupt_json:
        store.load_silver_manifest("silver_daily_asia", "20260515")

    objects[saved_daily_key] = json.dumps(
        {
            "workflow_id": "silver_daily_asia",
            "market": "asia",
            "execution_date": "20260515",
            "status": "CORRUPTED_STATUS",
            "loaded_tables": {},
        }
    ).encode("utf-8")
    with pytest.raises(ReaderError) as exc_invalid_status:
        store.load_silver_manifest("silver_daily_asia", "20260515")

    # 검증 (Assert)
    assert missing_daily is None
    assert saved_daily_key == "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest.json"
    assert (
        saved_range_key
        == "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest_20260501_20260515.json"
    )
    assert loaded_daily == daily_manifest
    assert loaded_range == range_manifest
    assert exc_corrupt_json.value.should_retry is False
    assert exc_invalid_status.value.should_retry is False


def test_s3_manifest_store_gold_manifest_prefix_roundtrip_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 준비 (Arrange) — 정규화 대상 prefix를 가진 S3ManifestStore 및 단일일·백필 구간 GoldRunManifest
    objects: dict[str, bytes] = {}
    store = S3ManifestStore(
        bucket_name="dev-gold",
        region="ap-northeast-2",
        prefix="/gold/feature_store/",
        s3_settings=S3Settings(AWS_ACCESS_KEY_ID="ak", AWS_SECRET_ACCESS_KEY="sk"),
    )
    monkeypatch.setattr(store, "_ensure_client", lambda: _make_in_memory_s3_client(objects))

    daily_manifest = GoldRunManifest(
        workflow_id="gold_daily_feature_store",
        execution_date="20260515",
        status=MANIFEST_GOLD_SUCCESS,
        created_at="2026-05-15T17:00:00+09:00",
        loaded_tables={"market": 10, "cross_domain": 4},
        evaluated_days=1,
        upstream_manifests={
            "silver_daily_asia": "silver/_manifests/workflow=silver_daily_asia/date=20260515/manifest.json",
        },
    )
    range_manifest = GoldRunManifest(
        workflow_id="gold_daily_feature_store",
        execution_date="20260515",
        status=MANIFEST_GOLD_SUCCESS,
        created_at="2026-05-15T17:10:00+09:00",
        loaded_tables={"market": 100},
        evaluated_days=10,
        start_date="20260501",
        end_date="20260515",
    )

    # 실행 (Act) — 1) prefix 읽기 전용  2) NoSuchKey -> None 및 왕복  3) 손상 JSON/스키마 -> ReaderError  4) ClientError/put 실패
    with pytest.raises(AttributeError):
        store.prefix = "other"  # type: ignore[misc]

    missing_daily = store.load_gold_manifest("gold_daily_feature_store", "20260515")
    saved_daily_key = store.save_gold_manifest(daily_manifest)
    saved_range_key = store.save_gold_manifest(range_manifest)
    loaded_daily = store.load_gold_manifest("gold_daily_feature_store", "20260515")
    loaded_range = store.load_gold_manifest(
        "gold_daily_feature_store",
        "20260515",
        start_date="20260501",
        end_date="20260515",
    )

    objects[saved_daily_key] = b"{corrupt json"
    with pytest.raises(ReaderError) as exc_corrupt_json:
        store.load_gold_manifest("gold_daily_feature_store", "20260515")

    objects[saved_daily_key] = json.dumps(
        {
            "workflow_id": "gold_daily_feature_store",
            "execution_date": "20260515",
            "status": "INVALID",
            "loaded_tables": {},
        }
    ).encode("utf-8")
    with pytest.raises(ReaderError) as exc_invalid_status:
        store.load_gold_manifest("gold_daily_feature_store", "20260515")

    failing_client = _make_in_memory_s3_client(
        {},
        put_error=RuntimeError("s3 put timeout"),
        get_error=ClientError({"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject"),
    )
    monkeypatch.setattr(store, "_ensure_client", lambda: failing_client)
    with pytest.raises(ReaderError) as exc_access_denied:
        store.load_gold_manifest("gold_daily_feature_store", "20260515")
    with pytest.raises(LoaderError) as exc_put_fail:
        store.save_gold_manifest(daily_manifest)

    # 검증 (Assert)
    assert store.prefix == "gold/feature_store"
    assert missing_daily is None
    assert (
        saved_daily_key
        == "gold/feature_store/_manifests/workflow=gold_daily_feature_store/date=20260515/manifest.json"
    )
    assert (
        saved_range_key
        == "gold/feature_store/_manifests/workflow=gold_daily_feature_store/date=20260515/manifest_20260501_20260515.json"
    )
    assert loaded_daily == daily_manifest
    assert loaded_range == range_manifest
    assert exc_corrupt_json.value.should_retry is False
    assert exc_invalid_status.value.should_retry is False
    assert exc_access_denied.value.should_retry is True
    assert exc_put_fail.value.should_retry is True
