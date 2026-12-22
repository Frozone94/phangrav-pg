"""Phase 1: Bayesian spatio-temporal Mahalanobis confidence gating."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Sequence

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    StaticLayer,
    TelemetryModality,
    TelemetryPing,
    WeatherGrid,
)
from phangrav.config import BayesianConfig, FeatureFlags
from phangrav.geo.h3_grid import HexGrid

_LOG_ODDS_CLIP = 30.0
_SAR_BASE_DETECTION_PROB = 0.88
_ADSB_LOW_ALT_DETECTION_PROB = 0.25
_ADSB_HIGH_ALT_DETECTION_PROB = 0.70
_FIXED_WING_RANGE_THRESHOLD_KM = 50.0
_MODALITIES: tuple[TelemetryModality, ...] = (
    TelemetryModality.THERMAL,
    TelemetryModality.SAR,
    TelemetryModality.ADSB,
)


def _logit(prob: float) -> float:
    p = min(max(float(prob), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def _sigmoid(log_odds: float) -> float:
    clipped = max(min(float(log_odds), _LOG_ODDS_CLIP), -_LOG_ODDS_CLIP)
    if clipped >= 0.0:
        exp_neg = math.exp(-clipped)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(clipped)
    return exp_pos / (1.0 + exp_pos)


@dataclass(frozen=True)
class GatedEventResult:
    """Result of Phase 1 Bayesian physical corroboration gating for one Tier 1 event."""

    event: EventRecord
    posterior_prob: float
    accepted: bool
    min_mahalanobis: float
    modality_log_likelihood_ratios: dict[str, float]


@dataclass(frozen=True)
class _IndexedPing:
    timestamp_hours: float
    x_km: float
    y_km: float
    modality: TelemetryModality
    signal_strength: float
    spatial_sigma_km: float
    temporal_sigma_hours: float


class _PingIndex:
    """Time-sorted, locally projected Tier 2 ping index supporting O(log P) window queries."""

    def __init__(self, pings: Sequence[TelemetryPing], grid: HexGrid) -> None:
        ordered = sorted(pings, key=lambda p: p.timestamp_hours)
        self.timestamps: list[float] = [float(p.timestamp_hours) for p in ordered]
        self.items: list[_IndexedPing] = []
        for ping in ordered:
            px, py = grid.latlon_to_local_km(ping.lat, ping.lon)
            self.items.append(
                _IndexedPing(
                    timestamp_hours=float(ping.timestamp_hours),
                    x_km=float(px),
                    y_km=float(py),
                    modality=ping.modality,
                    signal_strength=float(ping.signal_strength),
                    spatial_sigma_km=float(ping.spatial_sigma_km),
                    temporal_sigma_hours=float(ping.temporal_sigma_hours),
                )
            )

    def window(self, t_center: float, half_width_hours: float) -> list[_IndexedPing]:
        left = bisect.bisect_left(self.timestamps, t_center - half_width_hours)
        right = bisect.bisect_right(self.timestamps, t_center + half_width_hours)
        return self.items[left:right]


class BayesianConfidenceUpdater:
    """Corroborates Tier 1 OSINT claims against Tier 2 telemetry via exact log-odds Bayes updates.

    Models a multi-hypothesis Poisson-clutter observation likelihood per modality:
    - Thermal IR receives cloud-cover variance inflation, reliability attenuation, and
      false-alarm density boost when both ``use_cloud_cover`` and
      ``use_cloud_occlusion_penalty`` are enabled.
    - SAR backscatter is cloud-penetrating and receives no cloud penalty.
    - ADS-B tracks receive civilian airport corroboration suppression and clutter
      boost when both ``use_airports`` and ``use_airport_adsb_clutter_mask`` are enabled.

    Strictly never reads evaluation-only label metadata on events or telemetry pings.
    """

    def __init__(
        self,
        config: BayesianConfig,
        feature_flags: FeatureFlags,
        grid: HexGrid,
        static_layer: StaticLayer,
        weather_grid: WeatherGrid,
        drone_profiles: dict[DroneClass, DroneProfile],
    ) -> None:
        self.config = config
        self.feature_flags = feature_flags
        self.grid = grid
        self.static_layer = static_layer
        self.weather_grid = weather_grid
        self.drone_profiles = drone_profiles
        self._fallback_profile = DroneProfile.global_profile(drone_profiles)

    def _resolve_event_cell(self, event: EventRecord) -> str:
        if event.h3_cell is not None and event.h3_cell in self.grid.cell_to_idx:
            return event.h3_cell
        return self.grid.quantize_point(event.lat, event.lon, snap_to_grid=True)

    def _base_detection_prob(
        self,
        modality: TelemetryModality,
        profile: DroneProfile,
    ) -> float:
        if modality is TelemetryModality.SAR:
            return _SAR_BASE_DETECTION_PROB
        if modality is TelemetryModality.THERMAL:
            return float(profile.thermal_signature)
        if profile.drone_class is DroneClass.LONG_RANGE_OWA_FIXED_WING:
            return _ADSB_HIGH_ALT_DETECTION_PROB
        if profile.range_cap_km >= _FIXED_WING_RANGE_THRESHOLD_KM:
            return _ADSB_HIGH_ALT_DETECTION_PROB
        return _ADSB_LOW_ALT_DETECTION_PROB

    def _modality_parameters(
        self,
        modality: TelemetryModality,
        profile: DroneProfile,
        cloud_cover: float,
        civ_airport_prox: float,
    ) -> tuple[float, float, float, float]:
        """Return ``(q_det_miss, reliability, sigma_scale, fa_density)`` for one modality."""
        base_q = self._base_detection_prob(modality, profile)
        fa_density = float(self.config.base_false_alarm_density[modality.value])
        reliability = 1.0
        sigma_scale = 1.0
        q_det_miss = base_q

        if (
            modality is TelemetryModality.THERMAL
            and self.feature_flags.use_cloud_cover
            and self.feature_flags.use_cloud_occlusion_penalty
        ):
            c = min(max(float(cloud_cover), 0.0), 1.0)
            sigma_scale = math.sqrt(1.0 + self.config.cloud_variance_inflation * c)
            attenuation = max(1e-6, 1.0 - self.config.cloud_occlusion_strength * c)
            reliability *= attenuation
            q_det_miss = base_q * attenuation
            fa_density *= 1.0 + self.config.cloud_false_alarm_boost * c

        if (
            modality is TelemetryModality.ADSB
            and self.feature_flags.use_airports
            and self.feature_flags.use_airport_adsb_clutter_mask
        ):
            p_civ = min(max(float(civ_airport_prox), 0.0), 1.0)
            reliability *= max(1e-6, 1.0 - self.config.airport_corroboration_suppression * p_civ)
            fa_density *= 1.0 + self.config.airport_clutter_boost * p_civ

        return q_det_miss, reliability, sigma_scale, max(fa_density, 1e-12)

    def _score_event_indexed(
        self,
        event: EventRecord,
        ping_index: _PingIndex,
    ) -> GatedEventResult:
        cell = self._resolve_event_cell(event)
        weather_state = self.weather_grid.cells.get(cell)
        static_state = self.static_layer.cells.get(cell)
        cloud_cover = float(weather_state.cloud_cover) if weather_state is not None else 0.0
        civ_airport_prox = (
            float(static_state.civilian_airport_proximity) if static_state is not None else 0.0
        )
        profile = self.drone_profiles.get(event.drone_class, self._fallback_profile)

        ex, ey = self.grid.latlon_to_local_km(event.lat, event.lon)
        t_event = float(event.timestamp_hours)
        max_dt = float(self.config.max_time_window_hours)
        max_r = float(self.config.max_spatial_radius_km)

        candidates = ping_index.window(t_event, max_dt)
        mod_params = {
            mod: self._modality_parameters(mod, profile, cloud_cover, civ_airport_prox)
            for mod in _MODALITIES
        }
        assoc_sums: dict[TelemetryModality, float] = {mod: 0.0 for mod in _MODALITIES}
        min_mahalanobis = math.inf
        two_pi_32 = (2.0 * math.pi) ** 1.5

        for ping in candidates:
            dx = ping.x_km - ex
            dy = ping.y_km - ey
            if math.hypot(dx, dy) > max_r:
                continue
            dt = ping.timestamp_hours - t_event
            if abs(dt) > max_dt:
                continue

            mod = ping.modality
            if mod not in mod_params:
                continue
            _q_det_miss, reliability, sigma_scale, fa_density = mod_params[mod]
            sx_eff = ping.spatial_sigma_km * sigma_scale
            sy_eff = ping.spatial_sigma_km * sigma_scale
            st = ping.temporal_sigma_hours

            d_m_sq = (dx / sx_eff) ** 2 + (dy / sy_eff) ** 2 + (dt / st) ** 2
            d_m = math.sqrt(d_m_sq)
            if d_m < min_mahalanobis:
                min_mahalanobis = d_m

            norm_const = max(two_pi_32 * sx_eff * sy_eff * st, 1e-12)
            gauss_3d = math.exp(-0.5 * d_m_sq) / norm_const

            base_q = self._base_detection_prob(mod, profile)
            # Apply sensor reliability once (not squared) to the H1 association likelihood.
            h1_density = base_q * ping.signal_strength * reliability * gauss_3d
            assoc_sums[mod] += h1_density / fa_density

        modality_llrs: dict[str, float] = {}
        log_odds = _logit(event.prior_confidence)
        for mod in _MODALITIES:
            q_det_miss, _reliability, _sigma_scale, _fa_density = mod_params[mod]
            miss_prob = max(1.0 - q_det_miss, 1e-9)
            bayes_factor = max(miss_prob + assoc_sums[mod], 1e-12)
            llr = math.log(bayes_factor)
            modality_llrs[mod.value] = llr
            log_odds += llr

        clipped_log_odds = max(min(log_odds, _LOG_ODDS_CLIP), -_LOG_ODDS_CLIP)
        posterior = _sigmoid(clipped_log_odds)
        accepted = posterior >= float(self.config.gate_threshold)
        return GatedEventResult(
            event=event,
            posterior_prob=posterior,
            accepted=accepted,
            min_mahalanobis=min_mahalanobis,
            modality_log_likelihood_ratios=modality_llrs,
        )

    def score_event(
        self,
        event: EventRecord,
        pings: Sequence[TelemetryPing],
    ) -> GatedEventResult:
        """Score a single Tier 1 event against Tier 2 telemetry pings."""
        ping_index = _PingIndex(pings, self.grid)
        return self._score_event_indexed(event, ping_index)

    def filter_events(
        self,
        events: Sequence[EventRecord],
        pings: Sequence[TelemetryPing],
    ) -> list[GatedEventResult]:
        """Score all Tier 1 events using a single sorted ping index."""
        ping_index = _PingIndex(pings, self.grid)
        return [self._score_event_indexed(event, ping_index) for event in events]

    def accepted_events(
        self,
        events: Sequence[EventRecord],
        pings: Sequence[TelemetryPing],
    ) -> list[EventRecord]:
        """Return only Tier 1 events whose Bayesian posterior meets ``gate_threshold``."""
        return [res.event for res in self.filter_events(events, pings) if res.accepted]
