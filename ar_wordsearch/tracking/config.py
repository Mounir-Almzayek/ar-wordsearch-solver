"""Initial tuning parameters; validate them on representative video before release."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingConfig:
    """Thresholds in raw frame pixels unless explicitly normalized."""

    max_points: int = 150
    min_points: int = 12
    feature_quality: float = 0.01
    feature_spacing: float = 5.0
    seed_tiles: int = 3
    lk_window: int = 21
    lk_levels: int = 3
    forward_backward_px: float = 1.5
    ransac_px: float = 3.0
    min_inlier_ratio: float = 0.6
    max_median_error_px: float = 2.0
    min_coverage: float = 0.12
    min_visible_fraction: float = 0.5
    min_quad_area: float = 100.0
    max_area_ratio: float = 2.5
    reseed_below: int = 35
    use_keyframe: bool = True

    def __post_init__(self) -> None:
        if not 4 <= self.min_points <= self.reseed_below <= self.max_points:
            raise ValueError("Invalid tracking point limits")
        if self.seed_tiles < 1 or self.lk_window < 3 or self.lk_window % 2 == 0:
            raise ValueError("Invalid feature or LK settings")
        if not 0 < self.feature_quality <= 1 or self.feature_spacing <= 0:
            raise ValueError("Invalid feature settings")
        if self.lk_levels < 0:
            raise ValueError("Invalid pyramid level")
        fractions = (self.min_inlier_ratio, self.min_coverage, self.min_visible_fraction)
        if any(not 0 < value <= 1 for value in fractions):
            raise ValueError("Invalid tracking fractions")
        if (
            min(
                self.forward_backward_px,
                self.ransac_px,
                self.max_median_error_px,
                self.min_quad_area,
            )
            <= 0
            or self.max_area_ratio <= 1
        ):
            raise ValueError("Invalid geometry thresholds")


@dataclass(frozen=True)
class StabilityConfig:
    """Initial thresholds for a native-resolution grayscale grid ROI."""

    min_laplacian_variance: float = 65.0
    min_relative_sharpness: float = 0.15
    sharpness_update_rate: float = 0.1
    enter_motion_px: float = 1.2
    exit_motion_px: float = 2.5
    stable_frames: int = 5
    motion_reference_fps: float = 30.0
    max_motion_scale: float = 2.5

    def __post_init__(self) -> None:
        if not 0 <= self.enter_motion_px < self.exit_motion_px:
            raise ValueError("Invalid stability hysteresis")
        if not 1 <= self.motion_reference_fps <= 120 or not 1 <= self.max_motion_scale <= 3:
            raise ValueError("Invalid timing calibration")
        if self.stable_frames < 1 or self.min_laplacian_variance < 0:
            raise ValueError("Invalid stability settings")
        if not 0 < self.min_relative_sharpness <= 1:
            raise ValueError("Invalid relative sharpness threshold")
        if not 0 < self.sharpness_update_rate <= 1:
            raise ValueError("Invalid sharpness update rate")


@dataclass(frozen=True)
class PolicyConfig:
    """Frame-based scheduling, independent from CV and display."""

    refresh_interval: int = 45
    retry_interval: int = 3
    quality_refresh_interval: int = 10
    identity_probe_interval: int = 10

    def __post_init__(self) -> None:
        intervals = (
            self.refresh_interval,
            self.retry_interval,
            self.quality_refresh_interval,
            self.identity_probe_interval,
        )
        if min(intervals) < 1:
            raise ValueError("Intervals must be positive")
        if self.quality_refresh_interval < 5 or self.refresh_interval < 5:
            raise ValueError("Valid tracking refresh must be rate-limited")


@dataclass(frozen=True)
class SessionConfig:
    """Tolerances for detector adapters and conflicting refresh observations."""

    detection_tolerance_px: float = 2.0
    refresh_min_tolerance_px: float = 4.0
    refresh_diagonal_fraction: float = 0.04
    min_reader_confidence: float = 0.35
    min_current_agreement: float = 0.95
    identity_reader_audit_interval: int = 45
    identity_skip_correlation: float = 0.97

    def __post_init__(self) -> None:
        if min(self.detection_tolerance_px, self.refresh_min_tolerance_px) <= 0:
            raise ValueError("Invalid detector tolerance")
        if not 0 < self.refresh_diagonal_fraction < 1:
            raise ValueError("Invalid refresh tolerance fraction")
        if not 0 < self.min_reader_confidence <= 1 or not 0 < self.min_current_agreement <= 1:
            raise ValueError("Invalid reader evidence thresholds")
        if self.identity_reader_audit_interval < 1:
            raise ValueError("Invalid reader audit interval")
        if not 0 < self.identity_skip_correlation <= 1:
            raise ValueError("Invalid identity skip correlation")
