"""실제 configs/*.yaml 및 data/metadata/*.csv 기반 파이프라인 배선·유니버스 확장 통합 테스트."""

from src.common.dtos import ExtractedDTO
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

    # 실행 (Act) — 3개 시장 Bronze·Silver 및 통합 Gold 작업 전개
    asia_bronze = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_asia")
    global_bronze = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_global")
    crypto_bronze = resolve_workflow_jobs(cfg.pipeline, "bronze_daily_crypto")
    asia_silver = resolve_workflow_jobs(cfg.pipeline, "silver_daily_asia")
    crypto_silver = resolve_workflow_jobs(cfg.pipeline, "silver_daily_crypto")
    market_gold = resolve_workflow_jobs(cfg.pipeline, "gold_daily_market")

    # 검증 (Assert) — 112 asia + 73 global + 5 crypto = 190건 상호 배타, 선행 0 및 ECOS 슬래시 키 보존
    assert len(asia_bronze) == 112
    assert len(global_bronze) == 73
    assert len(crypto_bronze) == 5
    assert set(asia_bronze).isdisjoint(global_bronze)
    assert set(asia_bronze).isdisjoint(crypto_bronze)
    assert set(global_bronze).isdisjoint(crypto_bronze)
    assert set(asia_silver) == set(asia_bronze)
    assert set(crypto_silver) == set(crypto_bronze)
    assert market_gold == {}
    assert asia_bronze["kis_kospi_daily"].params["FID_INPUT_ISCD"] == "00001"
    assert asia_bronze["ecos_bok_base_rate_daily"].params["series_id"] == "722Y001/0101000"
    assert global_bronze["kis_commodity_wti_daily"].params["FID_INPUT_ISCD"] == "M0402"
    assert crypto_bronze["upbit_krw_btc_daily"].schedule_group == "crypto"


def test_pipeline_factory_wires_real_medallion_layers() -> None:
    # 준비 (Arrange) — 실제 dev 파이프라인 설정과 공급자 더미 시크릿 구성
    cfg = load_config(env="dev", domains=["pipeline"])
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

    # 실행 (Act) — Bronze / Silver / 통합 Gold 3계층 파이프라인 조립
    bronze_asia = create_pipeline("bronze_daily_asia", cfg, s3_settings, provider_settings)
    bronze_crypto = create_pipeline("bronze_daily_crypto", cfg, s3_settings, provider_settings)
    silver_asia = create_pipeline("silver_daily_asia", cfg, s3_settings)
    gold_market = create_pipeline("gold_daily_market", cfg, s3_settings)

    # 검증 (Assert)
    assert isinstance(bronze_asia, BronzePipeline)
    assert isinstance(bronze_crypto, BronzePipeline)
    assert isinstance(silver_asia, SilverPipeline)
    assert isinstance(gold_market, GoldPipeline)
    assert gold_market._upstream_markets == ("asia", "global", "crypto")
    assert set(gold_market._indicators) == set(cfg.pipeline.indicators)
    cross_indicator_ids = {
        ind_id for ind_id, ind in gold_market._indicators.items() if ind.scope == "cross"
    }
    assert cross_indicator_ids == {"kr_us_10y_spread", "kr_us_2y_spread"}


def test_storage_services_resolve_prod_catalog_bundle_key() -> None:
    # 준비 (Arrange) — 실제 prod 카탈로그 설정으로 LoaderService 공개 키 해석 준비
    cfg = load_config(env="prod", domains=["pipeline"])
    s3_settings = _build_dummy_s3_settings()
    loader_svc = LoaderService(
        storage_config=cfg.global_config.storage,
        target_dataset="bronze",
        s3_settings=s3_settings,
    )
    sample_dto = ExtractedDTO(
        data=[{"job_id": "kis_kospi_daily", "payload": {"output2": []}}],
        meta={
            "source": "KIS",
            "source_id": "kis_domestic_index",
            "job_id": "kis_domestic_index",
            "execution_date": "20260514",
            "partition_date": "20260514",
            "bundle_format": "jsonl",
        },
    )

    # 실행 (Act) — 공개 API로 소스 번들 S3 키 조립
    target_key = loader_svc.resolve_target_key(sample_dto)

    # 검증 (Assert) — bronze/api_raw + source 파티션 + .jsonl.zst 규약 일치
    assert target_key == (
        "bronze/api_raw/provider=kis/source=kis_domestic_index/"
        "year=2026/month=05/day=14/kis_domestic_index_20260514.jsonl.zst"
    )
