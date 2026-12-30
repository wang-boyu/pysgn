"""Distance calculation functions for projected and geographic coordinates."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, Literal

import geopandas as gpd
import numpy as np
from pyproj import CRS, Geod

EARTH_RADIUS_METERS: float = 6_371_008.8
"""Mean Earth radius in meters (IUGG recommendation)."""

SUPPORTED_DISTANCE_METRICS: tuple[str, ...] = (
    "euclidean",
    "haversine",
    "geodesic",
)
GEOGRAPHIC_DISTANCE_METRICS: tuple[str, ...] = ("haversine", "geodesic")

DistanceCallable = Callable[[np.ndarray, np.ndarray], np.ndarray | float]
DistanceMetric = Literal["euclidean", "haversine", "geodesic"] | str | DistanceCallable


def _validate_distance_metric(
    distance_metric: DistanceMetric,
) -> str | DistanceCallable:
    """Validate and normalize a distance metric specifier."""
    if callable(distance_metric):
        return distance_metric
    if isinstance(distance_metric, str):
        metric_name = distance_metric.lower()
        if metric_name in SUPPORTED_DISTANCE_METRICS:
            return metric_name
        raise ValueError(
            f"Unsupported distance_metric '{distance_metric}'. "
            f"Choose from {SUPPORTED_DISTANCE_METRICS} or provide a callable."
        )
    raise ValueError(
        f"distance_metric must be one of {SUPPORTED_DISTANCE_METRICS} or a callable; "
        f"got {type(distance_metric).__name__}."
    )


def _validate_crs_for_distance_metric(
    gdf: gpd.GeoDataFrame,
    distance_metric: DistanceMetric,
    *,
    stacklevel: int = 3,
) -> str | DistanceCallable:
    """Validate metric/CRS compatibility and emit appropriate CRS warnings."""
    metric = _validate_distance_metric(distance_metric)
    if metric == "euclidean":
        if gdf.crs and gdf.crs.is_geographic:
            warnings.warn(
                "Geometry is in a geographic CRS. "
                "Results from Euclidean distance calculations are likely incorrect. "
                "Use 'GeoDataFrame.to_crs()' to re-project geometries to a "
                "projected CRS, or set distance_metric='haversine' or "
                "distance_metric='geodesic'.\n",
                UserWarning,
                stacklevel=stacklevel,
            )
        if gdf.crs is None:
            warnings.warn(
                "Input GeoDataFrame has no CRS; storing crs=None. Downstream exports "
                "will produce GeoDataFrames with an undefined coordinate reference "
                "system.",
                UserWarning,
                stacklevel=stacklevel,
            )
    elif metric in GEOGRAPHIC_DISTANCE_METRICS:
        if gdf.crs is not None and not gdf.crs.is_geographic:
            raise ValueError(
                f"distance_metric='{metric}' requires a geographic CRS "
                f"(longitude/latitude in degrees), but got non-geographic CRS "
                f"'{gdf.crs}'. Reproject to a geographic CRS (e.g., 'EPSG:4326') "
                "or use distance_metric='euclidean'."
            )
        if gdf.crs is None:
            warnings.warn(
                f"Input GeoDataFrame has no CRS; assuming longitude/latitude in "
                f"degrees for distance_metric='{metric}' and storing crs=None. "
                "Downstream exports will produce GeoDataFrames with an undefined "
                "coordinate reference system.",
                UserWarning,
                stacklevel=stacklevel,
            )
    elif gdf.crs is None:
        warnings.warn(
            "Input GeoDataFrame has no CRS; storing crs=None. Downstream exports "
            "will produce GeoDataFrames with an undefined coordinate reference "
            "system.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return metric


def _get_geod(crs: Any | None = None) -> Geod:
    """Return the pyproj Geod for the given CRS ellipsoid, defaulting to WGS84."""
    if crs is not None:
        parsed_crs = crs if isinstance(crs, CRS) else CRS.from_user_input(crs)
        geod = parsed_crs.get_geod()
        if geod is not None:
            return geod
    return Geod(ellps="WGS84")


def _prepare_coordinate_arrays(
    origin: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate and broadcast origin/target coordinate arrays to shape (N, 2)."""
    orig = np.asarray(origin, dtype=float)
    targ = np.asarray(targets, dtype=float)

    if orig.ndim not in (1, 2) or orig.shape[-1] != 2:
        raise ValueError(f"origin must have shape (2,) or (n, 2); got {orig.shape}.")
    if targ.ndim not in (1, 2) or targ.shape[-1] != 2:
        raise ValueError(f"targets must have shape (2,) or (n, 2); got {targ.shape}.")

    is_scalar = orig.ndim == 1 and targ.ndim == 1
    orig_2d = np.atleast_2d(orig)
    targ_2d = np.atleast_2d(targ)

    if len(orig_2d) == 0 or len(targ_2d) == 0:
        if len(orig_2d) == 0 and len(targ_2d) > 1:
            raise ValueError(
                f"Cannot broadcast origin of length 0 with targets of length {len(targ_2d)}."
            )
        if len(targ_2d) == 0 and len(orig_2d) > 1:
            raise ValueError(
                f"Cannot broadcast origin of length {len(orig_2d)} with targets of length 0."
            )
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float), False

    if len(orig_2d) != len(targ_2d):
        if len(orig_2d) == 1:
            orig_2d = np.broadcast_to(orig_2d, targ_2d.shape)
        elif len(targ_2d) == 1:
            targ_2d = np.broadcast_to(targ_2d, orig_2d.shape)
        else:
            raise ValueError(
                f"Incompatible coordinate lengths: origin has {len(orig_2d)} points "
                f"and targets has {len(targ_2d)} points."
            )

    if not (np.isfinite(orig_2d).all() and np.isfinite(targ_2d).all()):
        raise ValueError("Coordinates must contain only finite values.")

    return orig_2d, targ_2d, is_scalar


def _validate_geographic_latitudes(coords: np.ndarray) -> None:
    """Ensure latitude values (column 1) are within [-90, 90] degrees."""
    if len(coords) == 0:
        return
    lats = coords[:, 1]
    if np.any((lats < -90.0) | (lats > 90.0)):
        raise ValueError(
            "Latitude values must be within [-90, 90] degrees for geographic "
            "distance calculations."
        )


def euclidean_distance(
    origin: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray | float:
    """Compute planar Euclidean distance between origin and target coordinates.

    Args:
        origin: Origin coordinate ``(x, y)`` of shape ``(2,)`` or array of shape ``(n, 2)``.
        targets: Target coordinate ``(x, y)`` of shape ``(2,)`` or array of shape ``(n, 2)``.

    Returns:
        Distance in the coordinate reference system's planar units. Returns a
        ``float`` when both ``origin`` and ``targets`` are 1-D single points,
        otherwise a 1-D ``numpy.ndarray`` of floats.
    """
    orig_2d, targ_2d, is_scalar = _prepare_coordinate_arrays(origin, targets)
    if len(orig_2d) == 0:
        return np.empty(0, dtype=float)
    distances = np.linalg.norm(targ_2d - orig_2d, axis=1)
    if is_scalar:
        return float(distances[0])
    return distances


def haversine_distance(
    origin: np.ndarray,
    targets: np.ndarray,
    *,
    radius: float = EARTH_RADIUS_METERS,
) -> np.ndarray | float:
    """Compute great-circle Haversine distance in meters between ``(lon, lat)`` points.

    Input coordinates follow the GeoPandas ``(x, y)`` convention of
    ``(longitude, latitude)`` in decimal degrees. Antimeridian crossings are
    handled seamlessly.

    Args:
        origin: Origin ``(lon, lat)`` in degrees of shape ``(2,)`` or ``(n, 2)``.
        targets: Target ``(lon, lat)`` in degrees of shape ``(2,)`` or ``(n, 2)``.
        radius: Sphere radius in meters. Defaults to the IUGG mean Earth radius
            (``6371008.8`` meters).

    Returns:
        Great-circle distance in meters. Returns a ``float`` when both
        ``origin`` and ``targets`` are 1-D single points, otherwise a 1-D
        ``numpy.ndarray`` of floats.

    Raises:
        ValueError: If ``radius <= 0`` or latitudes are outside ``[-90, 90]``.
    """
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("radius must be a finite positive number.")
    orig_2d, targ_2d, is_scalar = _prepare_coordinate_arrays(origin, targets)
    if len(orig_2d) == 0:
        return np.empty(0, dtype=float)
    _validate_geographic_latitudes(orig_2d)
    _validate_geographic_latitudes(targ_2d)

    lon1 = np.radians(orig_2d[:, 0])
    lat1 = np.radians(orig_2d[:, 1])
    lon2 = np.radians(targ_2d[:, 0])
    lat2 = np.radians(targ_2d[:, 1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    sin_dlat = np.sin(dlat / 2.0)
    sin_dlon = np.sin(dlon / 2.0)
    a = sin_dlat**2 + np.cos(lat1) * np.cos(lat2) * sin_dlon**2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    distances = radius * c
    if is_scalar:
        return float(distances[0])
    return distances


def geodesic_distance(
    origin: np.ndarray,
    targets: np.ndarray,
    *,
    crs: Any | None = None,
    geod: Geod | None = None,
) -> np.ndarray | float:
    """Compute ellipsoidal geodesic distance in meters using ``pyproj.Geod``.

    Input coordinates follow the GeoPandas ``(x, y)`` convention of
    ``(longitude, latitude)`` in decimal degrees. Antimeridian crossings and
    ellipsoidal flattening are handled accurately via Karney's algorithm.

    Args:
        origin: Origin ``(lon, lat)`` in degrees of shape ``(2,)`` or ``(n, 2)``.
        targets: Target ``(lon, lat)`` in degrees of shape ``(2,)`` or ``(n, 2)``.
        crs: Optional geographic CRS whose ellipsoid is used. Defaults to WGS84
            when ``crs`` and ``geod`` are both ``None``.
        geod: Optional preconstructed ``pyproj.Geod`` instance (takes precedence
            over ``crs`` to avoid repeated CRS parsing in tight loops).

    Returns:
        Ellipsoidal geodesic distance in meters. Returns a ``float`` when both
        ``origin`` and ``targets`` are 1-D single points, otherwise a 1-D
        ``numpy.ndarray`` of floats.

    Raises:
        ValueError: If latitudes are outside ``[-90, 90]``.
    """
    orig_2d, targ_2d, is_scalar = _prepare_coordinate_arrays(origin, targets)
    if len(orig_2d) == 0:
        return np.empty(0, dtype=float)
    _validate_geographic_latitudes(orig_2d)
    _validate_geographic_latitudes(targ_2d)

    active_geod = geod if geod is not None else _get_geod(crs)
    _, _, distances = active_geod.inv(
        orig_2d[:, 0],
        orig_2d[:, 1],
        targ_2d[:, 0],
        targ_2d[:, 1],
    )
    distances_arr = np.asarray(distances, dtype=float)
    if is_scalar:
        return float(distances_arr[0])
    return distances_arr


def calculate_distances(
    origin: np.ndarray,
    targets: np.ndarray,
    *,
    metric: DistanceMetric = "euclidean",
    crs: Any | None = None,
    geod: Geod | None = None,
) -> np.ndarray | float:
    """Calculate distances between origin and target coordinates using the chosen metric.

    Args:
        origin: Origin coordinate ``(x, y)`` of shape ``(2,)`` or array of shape ``(n, 2)``.
        targets: Target coordinate ``(x, y)`` of shape ``(2,)`` or array of shape ``(n, 2)``.
        metric: Distance metric to use. Supported built-in metrics are:
            - ``"euclidean"`` (default): planar Euclidean distance in CRS units.
            - ``"haversine"``: great-circle distance in meters on a sphere.
            - ``"geodesic"``: ellipsoidal geodesic distance in meters via ``pyproj.Geod``.
            A custom callable ``metric(origin, targets) -> np.ndarray | float`` may
            also be provided.
        crs: Optional CRS used to determine the ellipsoid for ``"geodesic"``.
        geod: Optional preconstructed ``pyproj.Geod`` instance for ``"geodesic"``.

    Returns:
        Distance(s) between ``origin`` and ``targets``. Returns a ``float`` when
        both inputs are 1-D single points, otherwise a 1-D ``numpy.ndarray``.

    Raises:
        ValueError: If ``metric`` is unsupported, coordinates are invalid, or a
            custom callable returns invalid/negative/non-finite distances.
    """
    resolved = _validate_distance_metric(metric)
    if resolved == "euclidean":
        return euclidean_distance(origin, targets)
    if resolved == "haversine":
        return haversine_distance(origin, targets)
    if resolved == "geodesic":
        return geodesic_distance(origin, targets, crs=crs, geod=geod)

    # Custom callable metric
    orig_2d, _targ_2d, is_scalar = _prepare_coordinate_arrays(origin, targets)
    if len(orig_2d) == 0:
        return np.empty(0, dtype=float)
    orig_in = np.asarray(origin, dtype=float)
    targ_in = np.asarray(targets, dtype=float)
    result = resolved(orig_in, targ_in)
    result_arr = np.asarray(result, dtype=float)
    if not np.isfinite(result_arr).all() or np.any(result_arr < 0):
        raise ValueError(
            "Custom distance metric must return finite non-negative distances."
        )
    if is_scalar:
        if result_arr.ndim == 0:
            return float(result_arr)
        if result_arr.shape == (1,):
            return float(result_arr[0])
        raise ValueError(
            f"Custom distance metric must return a scalar for single-point inputs; "
            f"got shape {result_arr.shape}."
        )
    if result_arr.ndim != 1 or len(result_arr) != len(orig_2d):
        raise ValueError(
            f"Custom distance metric must return a 1-D array of length {len(orig_2d)}; "
            f"got shape {result_arr.shape}."
        )
    return result_arr
