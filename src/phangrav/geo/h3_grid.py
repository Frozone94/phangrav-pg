"""H3 Resolution 8 hexagonal theater grid construction using the h3 v4 API."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import h3
import numpy as np

EARTH_RADIUS_KM = 6371.0088


def _circular_mean_deg(angles_deg: np.ndarray) -> float:
    """Return circular mean longitude in [-180, 180) degrees."""
    rad = np.radians(angles_deg)
    mean_rad = float(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad))))
    return float(np.degrees(mean_rad))


def _initial_bearing_rad(
    lat1_deg: np.ndarray,
    lon1_deg: np.ndarray,
    lat2_deg: np.ndarray,
    lon2_deg: np.ndarray,
) -> np.ndarray:
    """Compute forward azimuth clockwise from North in [0, 2*pi) radians."""
    phi1 = np.radians(lat1_deg)
    phi2 = np.radians(lat2_deg)
    dlam = np.radians(((lon2_deg - lon1_deg + 180.0) % 360.0) - 180.0)
    y = np.sin(dlam) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    bearing = np.arctan2(y, x) % (2.0 * math.pi)
    bearing = np.where(bearing >= 2.0 * math.pi, 0.0, bearing)
    return bearing.astype(np.float64, copy=False)


def _haversine_km_vec(
    lat_deg: float,
    lon_deg: float,
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
) -> np.ndarray:
    """Vectorized great-circle distance in km from one point to an array of centroids."""
    phi1 = math.radians(lat_deg)
    phi2 = np.radians(lats_deg)
    dphi = np.radians(lats_deg - lat_deg)
    dlam = np.radians(((lons_deg - lon_deg + 180.0) % 360.0) - 180.0)
    sin_dphi = np.sin(0.5 * dphi)
    sin_dlam = np.sin(0.5 * dlam)
    a = sin_dphi * sin_dphi + math.cos(phi1) * np.cos(phi2) * sin_dlam * sin_dlam
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


@dataclass
class HexGrid:
    """Directed H3 1-ring hexagonal grid with local tangent-plane geometry.

    All angles follow the PhanGrav - PG notation convention: ``edge_bearing_rad``
    is azimuth clockwise from North so that wind-to-heading angle is
    ``psi_ij = edge_bearing_rad - wind_from_rad``.
    """

    h3_cells: list[str]
    cell_to_idx: dict[str, int]
    resolution: int
    center_lat: float
    center_lon: float
    centroids_latlon: np.ndarray
    centroids_km: np.ndarray
    edge_index: np.ndarray
    edge_bearing_rad: np.ndarray
    edge_distance_km: np.ndarray

    @property
    def num_nodes(self) -> int:
        """Number of hexagonal cells N."""
        return len(self.h3_cells)

    @property
    def num_edges(self) -> int:
        """Number of directed 1-ring edges E."""
        return int(self.edge_index.shape[1])

    @classmethod
    def from_center(
        cls,
        center_lat: float,
        center_lon: float,
        k_ring: int = 3,
        resolution: int = 8,
    ) -> HexGrid:
        """Construct a k-ring hexagonal grid centered at ``(center_lat, center_lon)``."""
        lat = float(center_lat)
        lon = float(center_lon)
        if not (math.isfinite(lat) and -90.0 <= lat <= 90.0):
            raise ValueError(f"center_lat must be finite in [-90, 90], got {center_lat!r}")
        if not (math.isfinite(lon) and -180.0 <= lon <= 180.0):
            raise ValueError(f"center_lon must be finite in [-180, 180], got {center_lon!r}")
        if k_ring < 0:
            raise ValueError(f"k_ring must be >= 0, got {k_ring!r}")
        if not (0 <= resolution <= 15):
            raise ValueError(f"resolution must be in [0, 15], got {resolution!r}")

        center_cell = h3.latlng_to_cell(lat, lon, int(resolution))
        cells = list(h3.grid_disk(center_cell, int(k_ring)))
        return cls.from_cells(cells, resolution=int(resolution))

    @classmethod
    def from_cells(
        cls,
        h3_cells: Sequence[str],
        resolution: int = 8,
    ) -> HexGrid:
        """Construct a HexGrid from an arbitrary collection of H3 cell identifiers.

        Edge construction runs in O(N) via ``h3.grid_disk(cell, 1)`` and dictionary
        lookup, scaling cleanly past ``k_ring >= 19`` (>1,000 cells).
        """
        if not (0 <= resolution <= 15):
            raise ValueError(f"resolution must be in [0, 15], got {resolution!r}")

        unique_cells = sorted({str(c) for c in h3_cells})
        if not unique_cells:
            raise ValueError("h3_cells must contain at least one cell identifier")

        res_int = int(resolution)
        for cell in unique_cells:
            cell_res = h3.get_resolution(cell)
            if cell_res != res_int:
                raise ValueError(
                    f"Cell {cell!r} has resolution {cell_res}, expected {res_int}"
                )

        cell_to_idx: dict[str, int] = {cell: idx for idx, cell in enumerate(unique_cells)}
        n_nodes = len(unique_cells)

        centroids_latlon = np.empty((n_nodes, 2), dtype=np.float64)
        for idx, cell in enumerate(unique_cells):
            lat, lon = h3.cell_to_latlng(cell)
            centroids_latlon[idx, 0] = lat
            centroids_latlon[idx, 1] = lon

        center_lat = float(np.mean(centroids_latlon[:, 0]))
        lons = centroids_latlon[:, 1]
        if float(np.ptp(lons)) > 180.0:
            center_lon = _circular_mean_deg(lons)
        else:
            center_lon = float(np.mean(lons))

        dlat_rad = np.radians(centroids_latlon[:, 0] - center_lat)
        dlon_deg = ((lons - center_lon + 180.0) % 360.0) - 180.0
        dlon_rad = np.radians(dlon_deg)
        cos_lat0 = math.cos(math.radians(center_lat))

        centroids_km = np.empty((n_nodes, 2), dtype=np.float64)
        centroids_km[:, 0] = EARTH_RADIUS_KM * dlon_rad * cos_lat0
        centroids_km[:, 1] = EARTH_RADIUS_KM * dlat_rad

        # O(N) directed 1-ring edge construction with deterministic ordering.
        src_list: list[int] = []
        dst_list: list[int] = []
        dist_list: list[float] = []

        for i, cell in enumerate(unique_cells):
            lat_i = float(centroids_latlon[i, 0])
            lon_i = float(centroids_latlon[i, 1])
            nbr_indices: list[int] = []
            for nbr in h3.grid_disk(cell, 1):
                if nbr == cell:
                    continue
                j = cell_to_idx.get(nbr)
                if j is not None:
                    nbr_indices.append(j)
            nbr_indices.sort()
            for j in nbr_indices:
                lat_j = float(centroids_latlon[j, 0])
                lon_j = float(centroids_latlon[j, 1])
                src_list.append(i)
                dst_list.append(j)
                dist_list.append(
                    float(
                        h3.great_circle_distance(
                            (lat_i, lon_i),
                            (lat_j, lon_j),
                            unit="km",
                        )
                    )
                )

        if src_list:
            src_arr = np.asarray(src_list, dtype=np.int64)
            dst_arr = np.asarray(dst_list, dtype=np.int64)
            edge_index = np.stack([src_arr, dst_arr], axis=0)
            edge_bearing_rad = _initial_bearing_rad(
                centroids_latlon[src_arr, 0],
                centroids_latlon[src_arr, 1],
                centroids_latlon[dst_arr, 0],
                centroids_latlon[dst_arr, 1],
            )
            edge_distance_km = np.asarray(dist_list, dtype=np.float64)
        else:
            edge_index = np.empty((2, 0), dtype=np.int64)
            edge_bearing_rad = np.empty((0,), dtype=np.float64)
            edge_distance_km = np.empty((0,), dtype=np.float64)

        return cls(
            h3_cells=unique_cells,
            cell_to_idx=cell_to_idx,
            resolution=res_int,
            center_lat=center_lat,
            center_lon=center_lon,
            centroids_latlon=centroids_latlon,
            centroids_km=centroids_km,
            edge_index=edge_index,
            edge_bearing_rad=edge_bearing_rad,
            edge_distance_km=edge_distance_km,
        )

    def latlon_to_local_km(self, lat: float, lon: float) -> tuple[float, float]:
        """Project WGS84 coordinates onto the local East/North tangent plane in km."""
        dlat_rad = math.radians(float(lat) - self.center_lat)
        dlon_deg = ((float(lon) - self.center_lon + 180.0) % 360.0) - 180.0
        dlon_rad = math.radians(dlon_deg)
        x_km = EARTH_RADIUS_KM * dlon_rad * math.cos(math.radians(self.center_lat))
        y_km = EARTH_RADIUS_KM * dlat_rad
        return float(x_km), float(y_km)

    def quantize_point(self, lat: float, lon: float, snap_to_grid: bool = True) -> str:
        """Quantize a WGS84 point to its H3 cell, optionally snapping to the grid."""
        lat_f = float(lat)
        lon_f = float(lon)
        cell = str(h3.latlng_to_cell(lat_f, lon_f, self.resolution))
        if cell in self.cell_to_idx or not snap_to_grid:
            return cell
        dists = _haversine_km_vec(
            lat_f,
            lon_f,
            self.centroids_latlon[:, 0],
            self.centroids_latlon[:, 1],
        )
        nearest_idx = int(np.argmin(dists))
        return self.h3_cells[nearest_idx]

    def neighbors(self, cell: str) -> list[str]:
        """Return sorted in-grid 1-ring neighbor cell IDs for ``cell``."""
        if cell not in self.cell_to_idx:
            raise KeyError(f"Cell {cell!r} is not part of this HexGrid")
        result = [
            nbr
            for nbr in h3.grid_disk(cell, 1)
            if nbr != cell and nbr in self.cell_to_idx
        ]
        result.sort()
        return result

    def build_reverse_edge_map(self) -> np.ndarray:
        """Return array ``rev_idx`` of shape ``(E,)`` mapping edge ``(i->j)`` to ``(j->i)``."""
        num_edges = self.num_edges
        if num_edges == 0:
            return np.empty((0,), dtype=np.int64)

        src = self.edge_index[0]
        dst = self.edge_index[1]
        lookup: dict[tuple[int, int], int] = {
            (int(src[e]), int(dst[e])): e for e in range(num_edges)
        }
        rev_idx = np.empty(num_edges, dtype=np.int64)
        for e in range(num_edges):
            key = (int(dst[e]), int(src[e]))
            if key not in lookup:
                raise ValueError(
                    f"Missing reverse edge for ({int(src[e])} -> {int(dst[e])})"
                )
            rev_idx[e] = lookup[key]
        return rev_idx
