"""실제 configs/*.yaml 및 data/metadata/*.csv 기반 파이프라인 배선·유니버스 확장 통합 테스트."""

import pandas as pd

from src.common.dtos import ExtractedDTO, TransformedDTO
from src.config import (
    ECOSSettings,
    FREDSettings,
    KISSettings,
    S3Settings,
    UPBITSettings,
    load_config,
)
from src.loader.loader_service import LoaderService
from src.pipeline.bronze_pipeline import BronzePipeline
from src.pipeline.controls.manifest import S3ManifestStore
from src.pipeline.gold_pipeline import GoldPipeline
from src.pipeline.pipeline_factory import create_pipeline, resolve_workflow_jobs
from src.pipeline.silver_pipeline import SilverPipeline


def _build_dummy_s3_settings() -> S3Settings:
    """네트워크 호출 없이 통합 배선 검증에 사용할 더미 S3 설정을 생성한다."""
    return S3Settings(
        AWS_ACCESS_KEY_ID="test-key",
        AWS_SECRET_ACCESS_KEY="test-secret",
        S3_ENDPOINT_URL="http://localhost:4566",
    )


def test_resolve_workflow_jobs_expands_real_three_market_universes() -> None:
    # 준비 (Arrange) — 실제 configs/*.yaml 및 data/metadata/*.csv 로드
    cfg = load_config(env="dev", domains=["pipeline"])
    assert cfg.pipeline is not None

    # 실행 (Act) — 3개 시장 Bronze·Silver 및 Gold Feature Store 작업 전개
    asia_bronze = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_asia")
    global_bronze = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_global")
    crypto_bronze = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_crypto")
    asia_silver = resolve_workflow_jobs(cfg.pipeline, "silver_daily_asia")
    global_silver = resolve_workflow_jobs(cfg.pipeline, "silver_daily_global")
    crypto_silver = resolve_workflow_jobs(cfg.pipeline, "silver_daily_crypto")
    feature_store_gold = resolve_workflow_jobs(cfg.pipeline, "gold_daily_feature_store")

    # 검증 (Assert) — 182 asia + 165 global + 7 crypto = 354건 상호 배타, 선행 0·슬래시 키·instrument_type 매핑
    assert len(asia_bronze) == 182
    assert len(global_bronze) == 165
    assert len(crypto_bronze) == 7
    assert len(asia_bronze) + len(global_bronze) + len(crypto_bronze) == 354
    assert set(asia_bronze).isdisjoint(global_bronze)
    assert set(asia_bronze).isdisjoint(crypto_bronze)
    assert set(global_bronze).isdisjoint(crypto_bronze)
    assert set(asia_silver) == set(asia_bronze)
    assert set(global_silver) == set(global_bronze)
    assert set(crypto_silver) == set(crypto_bronze)
    assert feature_store_gold == {}

    assert asia_bronze["kis_kospi_daily"].params["FID_INPUT_ISCD"] == "00001"
    assert asia_bronze["kis_kospi_daily"].instrument_type == "index"
    assert asia_bronze["kis_kospi_daily"].release_lag_days == 0
    assert asia_bronze["kis_fx_krw_usd_daily"].instrument_type == "fx"
    assert asia_bronze["ecos_bok_base_rate_daily"].params["series_id"] == "722Y001/0101000"
    assert asia_bronze["ecos_bok_base_rate_daily"].instrument_type is None
    assert asia_bronze["ecos_bok_base_rate_daily"].release_lag_days == 0
    assert global_bronze["kis_nasdaq_composite_daily"].params["FID_INPUT_ISCD"] == "COMP"
    assert global_bronze["kis_nasdaq_composite_daily"].instrument_type == "index"
    assert global_bronze["fred_us_treasury_10y_daily"].release_lag_days == 1
    assert global_silver["fred_us_treasury_10y_daily"].release_lag_days == 1
    assert "kis_dow_jones_commodity_daily" not in global_bronze
    assert "kis_dow_jones_tires_daily" not in global_bronze
    assert "kis_commodity_wti_daily" not in global_bronze
    assert "kis_nasdaq_daily" not in global_bronze
    assert crypto_bronze["upbit_krw_btc_daily"].schedule_group == "crypto"
    assert crypto_bronze["upbit_krw_btc_daily"].instrument_type is None

    all_jobs = {**asia_bronze, **global_bronze, **crypto_bronze}
    assert "kis_nasdaq_daily" not in all_jobs
    for spec in all_jobs.values():
        if spec.asset_class == "market":
            assert spec.instrument_type in {"index", "fx", "etf"}
        else:
            assert spec.instrument_type is None


def test_pipeline_factory_wires_real_medallion_layers() -> None:
    # 준비 (Arrange) — 실제 dev 파이프라인 설정과 공급자 더미 시크릿 구성
    cfg = load_config(env="dev", domains=["pipeline"])
    assert cfg.pipeline is not None
    s3_settings = _build_dummy_s3_settings()
    provider_settings = {
        "KIS": KISSettings(KIS_APP_KEY="k", KIS_APP_SECRET="s", KIS_BASE_URL="https://kis.example.com"),
        "FRED": FREDSettings(FRED_API_KEY="f", FRED_BASE_URL="https://fred.example.com"),
        "ECOS": ECOSSettings(ECOS_API_KEY="e", ECOS_BASE_URL="https://ecos.example.com"),
        "UPBIT": UPBITSettings(
            UPBIT_API_KEY="uk",
            UPBIT_SECRET_KEY="us",
            UPBIT_BASE_URL="https://upbit.example.com",
        ),
    }

    # 실행 (Act) — 7개 전체 메달리온 워크플로우(Bronze 3 · Silver 3 · Gold 1) 실배선 조립
    bronze_asia = create_pipeline("bronze_daily_asia", cfg, s3_settings, provider_settings)
    bronze_global = create_pipeline("bronze_daily_global", cfg, s3_settings, provider_settings)
    bronze_crypto = create_pipeline("bronze_daily_crypto", cfg, s3_settings, provider_settings)
    silver_asia = create_pipeline("silver_daily_asia", cfg, s3_settings)
    silver_global = create_pipeline("silver_daily_global", cfg, s3_settings)
    silver_crypto = create_pipeline("silver_daily_crypto", cfg, s3_settings)
    gold_fs = create_pipeline("gold_daily_feature_store", cfg, s3_settings)

    # 검증 (Assert) — 7개 워크플로우 실배선, S3ManifestStore 체인, 도메인별 탐색 창 검증
    assert isinstance(bronze_asia, BronzePipeline)
    assert isinstance(bronze_global, BronzePipeline)
    assert isinstance(bronze_crypto, BronzePipeline)
    assert isinstance(silver_asia, SilverPipeline)
    assert isinstance(silver_global, SilverPipeline)
    assert isinstance(silver_crypto, SilverPipeline)
    assert isinstance(gold_fs, GoldPipeline)

    for bronze in (bronze_asia, bronze_global, bronze_crypto):
        assert isinstance(bronze._manifest_store, S3ManifestStore)
        assert bronze._manifest_store._prefix == "bronze/api_raw"

    assert (silver_asia._market, silver_global._market, silver_crypto._market) == (
        "asia",
        "global",
        "crypto",
    )
    for silver in (silver_asia, silver_global, silver_crypto):
        assert isinstance(silver._manifest_store, S3ManifestStore)
        assert silver._manifest_store._prefix == "bronze/api_raw"
        assert isinstance(silver._silver_manifest_store, S3ManifestStore)
        assert silver._silver_manifest_store._prefix == "silver"
        assert silver._require_manifest is True
        assert silver._partition_cols == ("year", "month")
        assert not hasattr(silver, "_indicators")

    assert gold_fs._upstream_markets == ("asia", "global", "crypto")
    assert gold_fs._market_filenames == ("asia.parquet", "global.parquet", "crypto.parquet")
    assert isinstance(gold_fs._silver_manifest_store, S3ManifestStore)
    assert gold_fs._silver_manifest_store._prefix == "silver"
    assert isinstance(gold_fs._gold_manifest_store, S3ManifestStore)
    assert gold_fs._gold_manifest_store._prefix == "gold"
    assert gold_fs._require_upstream_manifests is True
    assert gold_fs._workflow_config.target_subpath == "feature_store"
    assert gold_fs._workflow_config.max_search_days == 150
    assert gold_fs._workflow_config.resolve_search_days("macro") == 540
    assert gold_fs._workflow_config.domains == ["macro", "market", "commodity", "crypto"]
    assert gold_fs._partition_cols == ("year", "month")
    assert len(gold_fs._indicators) == 18
    assert set(gold_fs._indicators) == set(cfg.pipeline.indicators)
    assert not hasattr(gold_fs, "_preprocessor_service")


def test_storage_services_resolve_prod_catalog_layer_keys() -> None:
    # 준비 (Arrange) — 실제 prod 카탈로그 설정으로 Bronze·Silver·Gold LoaderService 키 해석 준비
    cfg = load_config(env="prod", domains=["pipeline"])
    s3_settings = _build_dummy_s3_settings()
    bronze_loader = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset="bronze",
        s3_settings=s3_settings,
    )
    silver_loader = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset="silver",
        s3_settings=s3_settings,
    )
    gold_loader = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset="gold",
        s3_settings=s3_settings,
    )
    bronze_asia_dto = ExtractedDTO(
        data=[{"job_id": "kis_asia_japan_nikkei_daily", "payload": {"output2": []}}],
        meta={
            "source": "KIS",
            "source_id": "kis_overseas_index",
            "job_id": "kis_overseas_index",
            "schedule_group": "asia",
            "execution_date": "20260514",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )
    bronze_global_dto = ExtractedDTO(
        data=[{"job_id": "kis_nasdaq_composite_daily", "payload": {"output2": []}}],
        meta={
            "source": "KIS",
            "source_id": "kis_overseas_index",
            "job_id": "kis_overseas_index",
            "schedule_group": "global",
            "execution_date": "20260514",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )
    silver_dto = TransformedDTO(
        data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": ["2026"], "month": ["05"]}),
        meta={"table_path": "market", "filename": "asia.parquet"},
    )
    gold_dto = TransformedDTO(
        data=pd.DataFrame({"trade_date": [pd.Timestamp("2026-05-14")], "year": ["2026"], "month": ["05"]}),
        meta={"table_path": "feature_store/cross_domain"},
    )

    # 실행 (Act) — 공개 API로 메달리온 3계층 S3 경로 키 조립
    bronze_asia_key = bronze_loader.resolve_target_key(bronze_asia_dto)
    bronze_global_key = bronze_loader.resolve_target_key(bronze_global_dto)
    silver_prefix = silver_loader.resolve_target_key(silver_dto)
    gold_prefix = gold_loader.resolve_target_key(gold_dto)

    # 검증 (Assert) — bronze schedule_group 물리 격리 JSONL.zst 규약 및 silver·gold 경로 일치
    assert bronze_asia_key == (
        "bronze/api_raw/provider=kis/source=kis_overseas_index/"
        "year=2026/month=05/day=14/kis_overseas_index_asia_20260514.jsonl.zst"
    )
    assert bronze_global_key == (
        "bronze/api_raw/provider=kis/source=kis_overseas_index/"
        "year=2026/month=05/day=14/kis_overseas_index_global_20260514.jsonl.zst"
    )
    assert bronze_asia_key != bronze_global_key
    assert silver_prefix == "silver/market"
    assert gold_prefix == "gold/feature_store/cross_domain"
