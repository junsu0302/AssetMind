import math
from typing import Any, Dict, Tuple

import numpy as np

from src.exceptions import DatasetSplitExecutionError
from src.dataset.walk_forward_splitter import DEFAULT_FORECAST_HORIZON

# ==============================================================================
# Constants & Configuration
# ==============================================================================
# [시계열 블록 부트스트랩 및 Purged OOB 분할 기본 설정]
DEFAULT_BLOCK_SIZE: int = 60  # 분기(약 3개월) 레짐 의존성을 보존하는 기본 블록 크기(영업일)
DEFAULT_BOOTSTRAP_COUNT: int = 200  # 가중치 배깅 및 신뢰구간 추정을 위한 기본 부트스트랩 반복 횟수
DEFAULT_BOOTSTRAP_METHOD: str = "mbb"  # 기본 시계열 블록 리샘플링 알고리즘(Moving Block Bootstrap)
DEFAULT_MIN_OOB_OBSERVATIONS: int = 20  # Purged OOB 검증 무결성을 위한 최소 요구 미학습 관측치 수
DEFAULT_MAX_RESAMPLE_ATTEMPTS: int = 100  # 최소 Purged OOB 미달 시 단일 분할 최대 재추출 허용 횟수
DEFAULT_RANDOM_STATE: int = 42  # 블록 리샘플링 재현성 보장을 위한 기본 난수 시드

# [블록 리샘플링 수리적 최소 규격 및 지원 알고리즘 설정]
MIN_BLOCK_SIZE: int = 2  # 시계열 연속 자기상관 보존을 위한 최소 블록 크기
SUPPORTED_BOOTSTRAP_METHODS: Tuple[str, ...] = (
    "mbb",
    "cbb",
)  # 지원 블록 부트스트랩 방식(Moving / Circular Block Bootstrap)


# ==============================================================================
# Public API Functions
# ==============================================================================
def generate_block_bootstrap_splits(
    n_observations: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    n_bootstraps: int = DEFAULT_BOOTSTRAP_COUNT,
    bootstrap_method: str = DEFAULT_BOOTSTRAP_METHOD,
    min_oob_observations: int = DEFAULT_MIN_OOB_OBSERVATIONS,
    max_resample_attempts: int = DEFAULT_MAX_RESAMPLE_ATTEMPTS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """시계열 의존성을 보존하는 In-Bag 블록 인덱스와 누수가 제거된 Purged OOB 마스크를 생성합니다.

    Moving Block Bootstrap(MBB) 또는 Circular Block Bootstrap(CBB)으로 길이 N의
    In-Bag 학습 인덱스를 복원 추출하고, T+h 누적 타깃의 일별 수익률 중첩 누수를
    원천 차단하기 위해 선택된 모든 In-Bag 시점 좌우 h-1 영업일을 물리적으로 격리(Purge)한
    순수 미학습 Purged Out-of-Bag(OOB) 불리언 마스크 행렬을 반환합니다.

    Args:
        n_observations (int): 분할 대상 전체 OOF 시계열의 관측치 행 수(N).
        block_size (int): 연속 레짐 보존을 위한 단일 블록 길이(b). 기본값은 DEFAULT_BLOCK_SIZE(60).
        forecast_horizon (int): 예측 타깃 누적 호라이즌 일수(h). 경계 좌우 h-1 영업일이
            Purge 구간으로 격리됩니다. 기본값은 DEFAULT_FORECAST_HORIZON(20).
        n_bootstraps (int): 생성할 부트스트랩 리샘플링 반복 횟수(B).
            기본값은 DEFAULT_BOOTSTRAP_COUNT(200).
        bootstrap_method (str): 블록 추출 알고리즘('mbb' 또는 'cbb').
            기본값은 DEFAULT_BOOTSTRAP_METHOD('mbb').
        min_oob_observations (int): 각 분할에서 확보해야 할 최소 Purged OOB 관측치 수.
            순수 In-Bag 차분 분포만 필요한 경우 0으로 지정할 수 있습니다.
            기본값은 DEFAULT_MIN_OOB_OBSERVATIONS(20).
        max_resample_attempts (int): 단일 분할에서 최소 Purged OOB 관측치 미달 시 허용할
            최대 재추출 시도 횟수. 기본값은 DEFAULT_MAX_RESAMPLE_ATTEMPTS(100).
        random_state (int): 재현성 보장을 위한 난수 시드. 기본값은 DEFAULT_RANDOM_STATE(42).

    Returns:
        Dict[str, Any]: 블록 부트스트랩 분할 행렬 및 감사 메타데이터 딕셔너리.
            - "in_bag_indices" (np.ndarray): (n_bootstraps, n_observations) 형태의 int64 인덱스 행렬.
            - "purged_oob_masks" (np.ndarray): (n_bootstraps, n_observations) 형태의 bool 마스크 행렬.
            - "oob_counts" (np.ndarray): 분할별 유효 Purged OOB 관측치 개수 배열(int64).
            - "metadata" (Dict[str, Any]): 블록 크기, 퍼지 일수, 평균 OOB 비율 등 요약 메타데이터.

    Raises:
        DatasetSplitExecutionError: 파라미터 타입·범위 위배, 시계열 길이 대비 과도한 블록·퍼지
            크기로 인한 OOB 생성 불가능, 또는 최대 재추출 횟수 초과 시 발생.
    """
    # 1. 입력 파라미터의 수리적 범위 및 Purged OOB 확보 가능성 선제 검증
    normalized_method, purge_length = _validate_bootstrap_parameters(
        n_observations=n_observations,
        block_size=block_size,
        forecast_horizon=forecast_horizon,
        n_bootstraps=n_bootstraps,
        bootstrap_method=bootstrap_method,
        min_oob_observations=min_oob_observations,
        max_resample_attempts=max_resample_attempts,
        random_state=random_state,
    )

    try:
        # 2. 독립 재현성을 보장하는 난수 생성기 초기화 및 출력 행렬 메모리 사전 할당
        random_generator: np.random.Generator = np.random.default_rng(
            int(random_state)
        )
        in_bag_matrix: np.ndarray = np.empty(
            shape=(n_bootstraps, n_observations),
            dtype=np.int64,
        )
        purged_oob_matrix: np.ndarray = np.empty(
            shape=(n_bootstraps, n_observations),
            dtype=bool,
        )
        oob_counts: np.ndarray = np.empty(shape=n_bootstraps, dtype=np.int64)

        # 3. 부트스트랩 반복 횟수만큼 In-Bag 블록 추출 및 경계 격리 Purged OOB 마스크 산출
        for bootstrap_index in range(n_bootstraps):
            in_bag_indices, purged_oob_mask, oob_count = (
                _sample_single_purged_split(
                    n_observations=int(n_observations),
                    block_size=int(block_size),
                    purge_length=purge_length,
                    bootstrap_method=normalized_method,
                    min_oob_observations=int(min_oob_observations),
                    max_resample_attempts=int(max_resample_attempts),
                    random_generator=random_generator,
                )
            )
            in_bag_matrix[bootstrap_index] = in_bag_indices
            purged_oob_matrix[bootstrap_index] = purged_oob_mask
            oob_counts[bootstrap_index] = oob_count

        # 4. 후속 과적합 방어 모듈 재사용 및 감사 기록을 위한 분할 패키지 반환
        return {
            "in_bag_indices": in_bag_matrix,
            "purged_oob_masks": purged_oob_matrix,
            "oob_counts": oob_counts,
            "metadata": {
                "n_observations": int(n_observations),
                "block_size": int(block_size),
                "forecast_horizon": int(forecast_horizon),
                "purge_length": purge_length,
                "n_bootstraps": int(n_bootstraps),
                "bootstrap_method": normalized_method,
                "min_oob_observations": int(min_oob_observations),
                "random_state": int(random_state),
                "mean_oob_count": float(np.mean(oob_counts)),
                "min_oob_count": int(np.min(oob_counts)),
                "mean_oob_ratio": float(
                    np.mean(oob_counts) / float(n_observations)
                ),
            },
        }
    except DatasetSplitExecutionError:
        raise
    except Exception as error:
        raise DatasetSplitExecutionError(
            message=f"시계열 블록 부트스트랩 분할 생성 중 오류 발생: {str(error)}",
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
            original_exception=error,
        ) from error


# ==============================================================================
# Internal Helper Functions
# ==============================================================================
def _validate_bootstrap_parameters(
    n_observations: int,
    block_size: int,
    forecast_horizon: int,
    n_bootstraps: int,
    bootstrap_method: str,
    min_oob_observations: int,
    max_resample_attempts: int,
    random_state: int,
) -> Tuple[str, int]:
    """블록 부트스트랩 파라미터의 정수 규격, 수리적 범위 및 Purged OOB 실현 가능성을 검증합니다."""
    # 1. 불리언(bool) 유입을 배제한 정수형 파라미터 타입 일괄 검증
    integer_parameters: Tuple[Tuple[str, Any], ...] = (
        ("n_observations", n_observations),
        ("block_size", block_size),
        ("forecast_horizon", forecast_horizon),
        ("n_bootstraps", n_bootstraps),
        ("min_oob_observations", min_oob_observations),
        ("max_resample_attempts", max_resample_attempts),
        ("random_state", random_state),
    )
    for parameter_name, parameter_value in integer_parameters:
        if isinstance(parameter_value, bool) or not isinstance(
            parameter_value, (int, np.integer)
        ):
            raise DatasetSplitExecutionError(
                message=(
                    f"블록 부트스트랩 파라미터 '{parameter_name}'은(는) "
                    f"정수형(int)이어야 합니다: {parameter_value!r}"
                ),
            )

    # 2. 지원 리샘플링 알고리즘 식별자 검증 및 소문자 정규화
    normalized_method: str = str(bootstrap_method).strip().lower()
    if normalized_method not in SUPPORTED_BOOTSTRAP_METHODS:
        raise DatasetSplitExecutionError(
            message=(
                f"지원하지 않는 블록 부트스트랩 방식입니다: '{bootstrap_method}'. "
                f"지원 방식: {SUPPORTED_BOOTSTRAP_METHODS}"
            ),
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )

    # 3. 블록 크기, 전체 관측치 수, 호라이즌 및 반복 횟수의 수리적 하한 검증
    if block_size < MIN_BLOCK_SIZE:
        raise DatasetSplitExecutionError(
            message=(
                f"block_size({block_size})는 시계열 의존성 보존을 위해 "
                f"최소 {MIN_BLOCK_SIZE} 이상이어야 합니다."
            ),
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )
    if n_observations <= block_size:
        raise DatasetSplitExecutionError(
            message=(
                f"전체 관측치 수(n_observations={n_observations})는 "
                f"block_size({block_size})보다 커야 합니다."
            ),
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )
    if forecast_horizon < 1:
        raise DatasetSplitExecutionError(
            message=f"forecast_horizon({forecast_horizon})은 최소 1 이상이어야 합니다.",
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )
    if n_bootstraps < 1:
        raise DatasetSplitExecutionError(
            message=f"n_bootstraps({n_bootstraps})는 최소 1 이상이어야 합니다.",
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )
    if min_oob_observations < 0:
        raise DatasetSplitExecutionError(
            message=f"min_oob_observations({min_oob_observations})는 0 이상이어야 합니다.",
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )
    if max_resample_attempts < 1:
        raise DatasetSplitExecutionError(
            message=f"max_resample_attempts({max_resample_attempts})는 최소 1 이상이어야 합니다.",
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )

    # 4. [설계 의도] 모든 블록이 단일 경계(0번 시점)에 중첩 추출되는 최선의 경우에도
    # 최소 (block_size + purge_length)만큼은 격리되므로, 이론적 상한 미달 구성을 선제 차단함
    purge_length: int = int(forecast_horizon) - 1
    max_possible_oob: int = int(n_observations) - (
        int(block_size) + purge_length
    )
    if min_oob_observations > 0 and max_possible_oob < min_oob_observations:
        raise DatasetSplitExecutionError(
            message=(
                f"시계열 길이(N={n_observations}) 대비 블록 크기({block_size}) 및 "
                f"경계 퍼지 일수({purge_length})가 과도하여 최소 Purged OOB 관측치"
                f"({min_oob_observations}개)를 수리적으로 확보할 수 없습니다 "
                f"(이론적 최대 가용 OOB={max_possible_oob}개)."
            ),
            split_mode=normalized_method,
            forecast_horizon=int(forecast_horizon),
        )

    return normalized_method, purge_length


def _sample_single_purged_split(
    n_observations: int,
    block_size: int,
    purge_length: int,
    bootstrap_method: str,
    min_oob_observations: int,
    max_resample_attempts: int,
    random_generator: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """단일 부트스트랩 In-Bag 인덱스와 최소 관측치 기준을 충족하는 Purged OOB 마스크를 추출합니다."""
    # 1. 지정된 블록 리샘플링 알고리즘을 호출하여 In-Bag 인덱스 추출 및 유효 OOB 수량 검증
    last_oob_count: int = 0
    for _ in range(max_resample_attempts):
        if bootstrap_method == "mbb":
            in_bag_indices: np.ndarray = _sample_moving_block_indices(
                n_observations=n_observations,
                block_size=block_size,
                random_generator=random_generator,
            )
        else:
            in_bag_indices = _sample_circular_block_indices(
                n_observations=n_observations,
                block_size=block_size,
                random_generator=random_generator,
            )

        # 2. 선택된 In-Bag 시점 경계 좌우 purge_length 영업일을 제거한 Purged OOB 마스크 생성
        purged_oob_mask: np.ndarray = _build_purged_oob_mask(
            in_bag_indices=in_bag_indices,
            n_observations=n_observations,
            purge_length=purge_length,
        )
        last_oob_count = int(np.sum(purged_oob_mask))
        if last_oob_count >= min_oob_observations:
            return in_bag_indices, purged_oob_mask, last_oob_count

    # 3. 최대 허용 재시도 횟수 동안 기준을 만족하지 못한 경우 즉시 예외 전파
    raise DatasetSplitExecutionError(
        message=(
            f"{max_resample_attempts}회 재추출 동안 최소 요구 Purged OOB 관측치 수"
            f"({min_oob_observations}개)를 확보하지 못했습니다 "
            f"(마지막 추출 OOB={last_oob_count}개, N={n_observations}, "
            f"block_size={block_size}, purge_length={purge_length})."
        ),
        split_mode=bootstrap_method,
        forecast_horizon=purge_length + 1,
    )


def _sample_moving_block_indices(
    n_observations: int,
    block_size: int,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """연속 구간 레짐을 보존하는 Moving Block Bootstrap(MBB) 알고리즘으로 In-Bag 인덱스를 추출합니다."""
    # 1. 목표 시계열 길이(N)를 채우기 위한 블록 개수 및 유효 시작 위치 상한(N - b) 산출
    required_block_count: int = math.ceil(n_observations / block_size)
    max_start_index: int = n_observations - block_size

    # 2. 복원 추출된 시작 위치들에 연속 블록 오프셋을 결합하고 정확히 길이 N으로 절삭하여 반환
    start_indices: np.ndarray = random_generator.integers(
        low=0,
        high=max_start_index + 1,
        size=required_block_count,
        dtype=np.int64,
    )
    block_offsets: np.ndarray = np.arange(block_size, dtype=np.int64)
    sampled_indices: np.ndarray = (
        start_indices[:, np.newaxis] + block_offsets[np.newaxis, :]
    ).reshape(-1)
    return sampled_indices[:n_observations].copy()


def _sample_circular_block_indices(
    n_observations: int,
    block_size: int,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """양 끝단 경계 추출 확률을 균등화하는 Circular Block Bootstrap(CBB)으로 In-Bag 인덱스를 추출합니다."""
    # 1. 전체 시점 [0, N-1] 구간에서 동일한 확률(1/N)로 블록 시작점을 복원 추출
    required_block_count: int = math.ceil(n_observations / block_size)
    start_indices: np.ndarray = random_generator.integers(
        low=0,
        high=n_observations,
        size=required_block_count,
        dtype=np.int64,
    )

    # 2. 시계열 종단을 넘어가는 인덱스를 모듈로(Modulo N) 순환 매핑한 뒤 길이 N으로 절삭하여 반환
    block_offsets: np.ndarray = np.arange(block_size, dtype=np.int64)
    circular_indices: np.ndarray = (
        (start_indices[:, np.newaxis] + block_offsets[np.newaxis, :])
        % n_observations
    ).reshape(-1)
    return circular_indices[:n_observations].copy()


def _build_purged_oob_mask(
    in_bag_indices: np.ndarray,
    n_observations: int,
    purge_length: int,
) -> np.ndarray:
    """선택된 In-Bag 시점 및 경계 좌우 purge_length 영업일을 격리한 Purged OOB 마스크를 생성합니다."""
    # 1. In-Bag 포함 시점을 불리언 배열에 기록하고 퍼지 반경이 0이면 즉시 반전하여 반환
    in_bag_mask: np.ndarray = np.zeros(n_observations, dtype=bool)
    in_bag_mask[in_bag_indices] = True
    if purge_length == 0:
        return ~in_bag_mask

    # 2. [설계 의도] T+h 누적 타깃은 달력상 인접한 h-1 영업일과 일별 수익률 구간을 공유하므로,
    # 1D 누적합(Prefix Sum) 윈도우 연산을 통해 모든 In-Bag 시점 좌우 purge_length 반경을 O(N)에 격리함
    prefix_in_bag_counts: np.ndarray = np.empty(
        n_observations + 1,
        dtype=np.int64,
    )
    prefix_in_bag_counts[0] = 0
    np.cumsum(in_bag_mask, dtype=np.int64, out=prefix_in_bag_counts[1:])

    time_positions: np.ndarray = np.arange(n_observations, dtype=np.int64)
    left_boundaries: np.ndarray = np.maximum(0, time_positions - purge_length)
    right_boundaries: np.ndarray = np.minimum(
        n_observations - 1,
        time_positions + purge_length,
    )
    window_in_bag_counts: np.ndarray = (
        prefix_in_bag_counts[right_boundaries + 1]
        - prefix_in_bag_counts[left_boundaries]
    )

    # 3. 주변 purge_length 반경 내 In-Bag 시점이 단 1건도 없는 순수 미학습 시점만 True로 반환
    return window_in_bag_counts == 0