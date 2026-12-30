"""Tests for distance metrics and geographic CRS support across PySGN."""

from __future__ import annotations

import warnings

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from pyproj import CRS, Geod
from shapely.geometry import MultiPolygon, Point, Polygon

from pysgn import (
    calculate_distances,
    euclidean_distance,
    geo_barabasi_albert_network,
    geo_erdos_renyi_network,
    geo_watts_strogatz_network,
    geodesic_distance,
    haversine_distance,
)
from pysgn.distance import EARTH_RADIUS_METERS
from pysgn.utils import _find_scaling_factor


@pytest.fixture
def geographic_gdf() -> gpd.GeoDataFrame:
    """Create a geographic (EPSG:4326) GeoDataFrame of US city-scale points."""
    coords = [
        (-74.0060, 40.7128),  # New York
        (-73.9352, 40.7306),  # Brooklyn/Queens
        (-74.1724, 40.7357),  # Newark
        (-75.1652, 39.9526),  # Philadelphia
        (-71.0589, 42.3601),  # Boston
        (-77.0369, 38.9072),  # Washington, DC
        (-76.6122, 39.2904),  # Baltimore
        (-72.6734, 41.7658),  # Hartford
        (-73.7562, 42.6526),  # Albany
        (-74.7429, 40.2171),  # Trenton
    ]
    return gpd.GeoDataFrame(
        {
            "id": range(len(coords)),
            "geometry": [Point(lon, lat) for lon, lat in coords],
        },
        crs="EPSG:4326",
    )


@pytest.fixture
def antimeridian_gdf() -> gpd.GeoDataFrame:
    """Create points clustered near the antimeridian (+180 / -180 longitude)."""
    coords = [
        (179.8, 0.0),
        (-179.8, 0.0),  # 0.4 degrees across antimeridian (~44.5 km)
        (179.0, 0.5),
        (-179.0, -0.5),
        (170.0, 0.0),  # ~9.8 degrees west (~1090 km)
        (-170.0, 0.0),  # ~10.2 degrees east (~1135 km)
    ]
    return gpd.GeoDataFrame(
        {
            "id": range(len(coords)),
            "geometry": [Point(lon, lat) for lon, lat in coords],
        },
        crs="EPSG:4326",
    )


def test_euclidean_distance_scalar_and_vector() -> None:
    """euclidean_distance returns scalar for 1-D pairs and array for batches."""
    d_scalar = euclidean_distance(np.array([0.0, 0.0]), np.array([3.0, 4.0]))
    assert isinstance(d_scalar, float)
    assert d_scalar == pytest.approx(5.0)

    targets = np.array([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]])
    d_vec = euclidean_distance(np.array([0.0, 0.0]), targets)
    assert isinstance(d_vec, np.ndarray)
    np.testing.assert_allclose(d_vec, [5.0, 0.0, 10.0])

    # Pairwise (N, 2) vs (N, 2) and (N, 2) vs (2,)
    d_pair = euclidean_distance(targets, np.zeros_like(targets))
    np.testing.assert_allclose(d_pair, [5.0, 0.0, 10.0])
    d_rev = euclidean_distance(targets, np.array([0.0, 0.0]))
    np.testing.assert_allclose(d_rev, [5.0, 0.0, 10.0])


def test_haversine_distance_known_values_and_antimeridian() -> None:
    """haversine_distance matches analytical spherical arc length and wraps antimeridian."""
    # 1 degree along the equator: R * pi / 180
    expected_1deg = EARTH_RADIUS_METERS * np.pi / 180.0
    d_eq = haversine_distance(np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert isinstance(d_eq, float)
    assert d_eq == pytest.approx(expected_1deg, rel=1e-12)

    # Identical points -> 0
    assert haversine_distance(np.array([12.3, 45.6]), np.array([12.3, 45.6])) == 0.0

    # Antimeridian crossing: +179.5 to -179.5 is 1 degree along equator
    d_anti = haversine_distance(np.array([179.5, 0.0]), np.array([-179.5, 0.0]))
    assert d_anti == pytest.approx(expected_1deg, rel=1e-12)

    # Antipodal points -> pi * R
    d_antipodal = haversine_distance(np.array([0.0, 0.0]), np.array([180.0, 0.0]))
    assert d_antipodal == pytest.approx(np.pi * EARTH_RADIUS_METERS, rel=1e-12)

    # Vectorized call
    targets = np.array([[1.0, 0.0], [-179.5, 0.0], [0.0, 90.0]])
    d_vec = haversine_distance(np.array([0.0, 0.0]), targets)
    assert d_vec.shape == (3,)
    assert d_vec[0] == pytest.approx(expected_1deg, rel=1e-12)
    assert d_vec[2] == pytest.approx(0.5 * np.pi * EARTH_RADIUS_METERS, rel=1e-12)


def test_geodesic_distance_matches_pyproj_geod() -> None:
    """geodesic_distance matches pyproj.Geod on WGS84 and custom CRS ellipsoids."""
    nyc = np.array([-74.0060, 40.7128])
    london = np.array([-0.1276, 51.5072])
    tokyo = np.array([139.6917, 35.6895])

    geod_wgs84 = Geod(ellps="WGS84")
    _, _, expected_nyc_lon = geod_wgs84.inv(nyc[0], nyc[1], london[0], london[1])
    _, _, expected_nyc_tok = geod_wgs84.inv(nyc[0], nyc[1], tokyo[0], tokyo[1])

    d_scalar = geodesic_distance(nyc, london)
    assert isinstance(d_scalar, float)
    assert d_scalar == pytest.approx(expected_nyc_lon, rel=1e-12)

    d_vec = geodesic_distance(nyc, np.vstack([london, tokyo]), crs="EPSG:4326")
    np.testing.assert_allclose(d_vec, [expected_nyc_lon, expected_nyc_tok], rtol=1e-12)

    # Antimeridian crossing: +179.5 to -179.5 on equator
    _, _, expected_anti = geod_wgs84.inv(179.5, 0.0, -179.5, 0.0)
    assert geodesic_distance(
        np.array([179.5, 0.0]), np.array([-179.5, 0.0])
    ) == pytest.approx(expected_anti, rel=1e-12)

    # Custom ellipsoid CRS (NAD83 / GRS80)
    nad83 = CRS.from_epsg(4269)
    _, _, expected_nad83 = nad83.get_geod().inv(nyc[0], nyc[1], london[0], london[1])
    assert geodesic_distance(nyc, london, crs=nad83) == pytest.approx(
        expected_nad83, rel=1e-12
    )


def test_calculate_distances_dispatch_and_custom_callable() -> None:
    """calculate_distances dispatches built-in metrics and custom callables."""
    p1 = np.array([0.0, 0.0])
    p2 = np.array([3.0, 4.0])
    batch = np.array([[3.0, 4.0], [1.0, 1.0]])

    assert calculate_distances(p1, p2, metric="euclidean") == pytest.approx(5.0)
    assert calculate_distances(p1, p2, metric="HAVERSINE") == pytest.approx(
        haversine_distance(p1, p2)
    )
    assert calculate_distances(p1, p2, metric="Geodesic") == pytest.approx(
        geodesic_distance(p1, p2)
    )

    def manhattan(origin: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(targets - origin), axis=-1)

    assert calculate_distances(p1, p2, metric=manhattan) == pytest.approx(7.0)
    np.testing.assert_allclose(
        calculate_distances(p1, batch, metric=manhattan), [7.0, 2.0]
    )

    # Scalar callable returning shape (1,) array is accepted
    assert calculate_distances(
        p1, p2, metric=lambda a, b: np.array([np.sum(np.abs(b - a))])
    ) == pytest.approx(7.0)


def test_distance_empty_and_validation_errors() -> None:
    """Distance functions validate shapes, bounds, finiteness, and custom returns."""
    empty = np.empty((0, 2), dtype=float)
    p = np.array([0.0, 0.0])

    assert euclidean_distance(p, empty).shape == (0,)
    assert haversine_distance(p, empty).shape == (0,)
    assert geodesic_distance(p, empty).shape == (0,)
    assert calculate_distances(p, empty, metric=lambda a, b: np.empty(0)).shape == (0,)

    with pytest.raises(ValueError, match="Unsupported distance_metric"):
        calculate_distances(p, p, metric="manhattan")

    with pytest.raises(ValueError, match="must be one of"):
        calculate_distances(p, p, metric=123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="radius must be a finite positive"):
        haversine_distance(p, p, radius=0.0)

    with pytest.raises(ValueError, match="Latitude values must be within"):
        haversine_distance(np.array([0.0, 95.0]), p)

    with pytest.raises(ValueError, match="Latitude values must be within"):
        geodesic_distance(p, np.array([0.0, -91.0]))

    with pytest.raises(ValueError, match="origin must have shape"):
        euclidean_distance(np.array([0.0, 0.0, 0.0]), p)

    with pytest.raises(ValueError, match="targets must have shape"):
        euclidean_distance(p, np.array([0.0]))

    with pytest.raises(ValueError, match="Incompatible coordinate lengths"):
        euclidean_distance(np.zeros((2, 2)), np.zeros((3, 2)))

    with pytest.raises(ValueError, match="Cannot broadcast origin of length 0"):
        euclidean_distance(empty, np.zeros((2, 2)))

    with pytest.raises(ValueError, match="Cannot broadcast origin of length 2"):
        euclidean_distance(np.zeros((2, 2)), empty)

    with pytest.raises(ValueError, match="finite values"):
        euclidean_distance(np.array([np.nan, 0.0]), p)

    with pytest.raises(ValueError, match="finite non-negative"):
        calculate_distances(p, p, metric=lambda a, b: -1.0)

    with pytest.raises(ValueError, match="must return a scalar"):
        calculate_distances(p, p, metric=lambda a, b: np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="must return a 1-D array"):
        calculate_distances(p, np.zeros((2, 2)), metric=lambda a, b: np.array([1.0]))


def test_find_scaling_factor_geographic_and_full_globe() -> None:
    """_find_scaling_factor uses the chosen distance metric and handles 360-deg wrap."""
    gdf = gpd.GeoDataFrame(
        geometry=[Point(0.0, 0.0), Point(1.0, 0.0)],
        crs="EPSG:4326",
    )
    sf_hav = _find_scaling_factor(gdf, distance_metric="haversine")
    expected_dist = haversine_distance(np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert sf_hav == pytest.approx(20.0 / expected_dist, rel=1e-12)

    # Full-globe wrap (-180, 0) to (180, 0) should not divide by zero
    globe_gdf = gpd.GeoDataFrame(
        geometry=[Point(-180.0, 0.0), Point(0.0, 0.0), Point(180.0, 0.0)],
        crs="EPSG:4326",
    )
    sf_globe = _find_scaling_factor(globe_gdf, distance_metric="haversine")
    assert np.isfinite(sf_globe) and sf_globe > 0


@pytest.mark.parametrize("metric", ["haversine", "geodesic"])
def test_geographic_networks_no_warning_and_accurate_edge_lengths(
    geographic_gdf: gpd.GeoDataFrame, metric: str
) -> None:
    """All 3 models accept geographic CRS with haversine/geodesic without CRS warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g_er = geo_erdos_renyi_network(
            geographic_gdf, distance_metric=metric, scaling_factor=1e-6, random_state=42
        )
        g_ba = geo_barabasi_albert_network(
            geographic_gdf,
            m=2,
            distance_metric=metric,
            scaling_factor=1e-6,
            random_state=42,
        )
        g_ws = geo_watts_strogatz_network(
            geographic_gdf, k=2, p=0.2, distance_metric=metric, random_state=42
        )

    assert caught == [], (
        f"Unexpected warnings for {metric}: {[w.message for w in caught]}"
    )

    for graph in (g_er, g_ba, g_ws):
        assert isinstance(graph, nx.Graph)
        assert graph.number_of_nodes() == len(geographic_gdf)
        assert graph.number_of_edges() > 0
        for u, v, data in graph.edges(data=True):
            pos_u = np.array(graph.nodes[u]["pos"], dtype=float)
            pos_v = np.array(graph.nodes[v]["pos"], dtype=float)
            expected = calculate_distances(
                pos_u, pos_v, metric=metric, crs=geographic_gdf.crs
            )
            assert data["length"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("metric", ["haversine", "geodesic"])
def test_watts_strogatz_antimeridian_nearest_neighbors(
    antimeridian_gdf: gpd.GeoDataFrame, metric: str
) -> None:
    """Geographic Watts-Strogatz connects nodes across the antimeridian as nearest neighbors."""
    g = geo_watts_strogatz_network(
        antimeridian_gdf, k=2, p=0.0, distance_metric=metric, random_state=0
    )
    # Node 0 (179.8, 0.0) and Node 1 (-179.8, 0.0) are only ~44.5 km apart across +/-180
    assert g.has_edge(0, 1)
    assert g[0][1]["length"] < 50_000.0  # ~44.5 km, NOT ~359.6 degrees


def test_watts_strogatz_geodesic_full_query_branch() -> None:
    """Geodesic Watts-Strogatz handles small graphs where query_k == len(gdf) - 1."""
    gdf = gpd.GeoDataFrame(
        geometry=[Point(0.0, 0.0), Point(0.5, 0.0), Point(2.0, 0.0)],
        crs="EPSG:4326",
    )
    g = geo_watts_strogatz_network(
        gdf, k=2, p=0.0, distance_metric="geodesic", query_factor=2, random_state=0
    )
    assert g.has_edge(0, 1)
    expected = geodesic_distance(np.array([0.0, 0.0]), np.array([0.5, 0.0]))
    assert g[0][1]["length"] == pytest.approx(expected, rel=1e-12)


def test_watts_strogatz_geodesic_matches_exact_ellipsoidal_nearest_neighbor() -> None:
    """Geodesic k-NN distinguishes oblate WGS84 distances where sphere would rank oppositely."""
    # At the equator, 1 deg of latitude (~110.574 km) is SHORTER than 1 deg of longitude (~111.319 km)
    # on WGS84, whereas on a sphere both are equal; give latitude a slightly larger degree offset
    # (1.003 deg lat ~110.906 km vs 1.000 deg lon ~111.319 km) so haversine picks lon while geodesic picks lat!
    coords = [
        (0.0, 0.0),  # 0: origin
        (1.000, 0.0),  # 1: 1.000 deg east (shorter on sphere, LONGER on WGS84)
        (0.0, 1.003),  # 2: 1.003 deg north (longer on sphere, SHORTER on WGS84)
        (5.0, 5.0),  # 3: far point
        (-5.0, -5.0),  # 4: far point
    ]
    gdf = gpd.GeoDataFrame(
        geometry=[Point(lon, lat) for lon, lat in coords], crs="EPSG:4326"
    )
    d_lon_geod = geodesic_distance(np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    d_lat_geod = geodesic_distance(np.array([0.0, 0.0]), np.array([0.0, 1.003]))
    assert d_lat_geod < d_lon_geod

    g_geod = geo_watts_strogatz_network(
        gdf, k=2, p=0.0, distance_metric="geodesic", query_factor=1, random_state=0
    )
    assert g_geod.has_edge(0, 2)


@pytest.mark.parametrize("metric", ["haversine", "geodesic"])
def test_geographic_metric_rejects_projected_crs(metric: str) -> None:
    """Geographic distance metrics raise ValueError on projected CRS GeoDataFrames."""
    projected_gdf = gpd.GeoDataFrame(
        geometry=[Point(x * 1000, y * 1000) for x in range(3) for y in range(3)],
        crs="EPSG:3857",
    )
    with pytest.raises(ValueError, match="requires a geographic CRS"):
        geo_erdos_renyi_network(projected_gdf, distance_metric=metric)
    with pytest.raises(ValueError, match="requires a geographic CRS"):
        geo_barabasi_albert_network(projected_gdf, m=2, distance_metric=metric)
    with pytest.raises(ValueError, match="requires a geographic CRS"):
        geo_watts_strogatz_network(projected_gdf, k=2, p=0.1, distance_metric=metric)


def test_geographic_metric_with_none_crs_warns(
    geographic_gdf: gpd.GeoDataFrame,
) -> None:
    """Geographic metrics work on CRS-less degree data while emitting a warning."""
    gdf_no_crs = geographic_gdf.set_crs(None, allow_override=True)
    with pytest.warns(UserWarning, match="assuming longitude/latitude"):
        g = geo_erdos_renyi_network(
            gdf_no_crs, distance_metric="haversine", scaling_factor=1e-6, random_state=1
        )
    assert g.number_of_edges() > 0


def test_custom_callable_metric_across_all_models() -> None:
    """Custom callable distance metrics work in ER, BA, and WS networks."""
    gdf = gpd.GeoDataFrame(
        geometry=[Point(x, y) for x in range(4) for y in range(4)],
        crs="EPSG:3857",
    )

    def l1_distance(origin: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(targets - origin), axis=-1)

    g_er = geo_erdos_renyi_network(
        gdf, distance_metric=l1_distance, scaling_factor=1e-3, random_state=7
    )
    g_ba = geo_barabasi_albert_network(
        gdf, m=2, distance_metric=l1_distance, scaling_factor=1e-3, random_state=7
    )
    g_ws = geo_watts_strogatz_network(
        gdf, k=2, p=0.1, distance_metric=l1_distance, random_state=7
    )
    for graph in (g_er, g_ba, g_ws):
        assert graph.number_of_edges() > 0
        for u, v, data in graph.edges(data=True):
            pos_u = np.array(graph.nodes[u]["pos"])
            pos_v = np.array(graph.nodes[v]["pos"])
            assert data["length"] == pytest.approx(float(l1_distance(pos_u, pos_v)))


def test_custom_callable_metric_with_none_crs_warns(
    geographic_gdf: gpd.GeoDataFrame,
) -> None:
    """Custom callable metric emits the standard no-CRS warning when gdf.crs is None."""
    gdf_no_crs = geographic_gdf.head(4).set_crs(None, allow_override=True)
    with pytest.warns(UserWarning, match="Input GeoDataFrame has no CRS"):
        g = geo_erdos_renyi_network(
            gdf_no_crs,
            distance_metric=lambda a, b: np.sum(np.abs(b - a), axis=-1),
            scaling_factor=1e-3,
            random_state=1,
        )
    assert g.number_of_edges() > 0


def test_erdos_renyi_edge_length_matches_endpoint_distance() -> None:
    """Regression test: every ER edge length matches the exact distance of its endpoints."""
    gdf = gpd.GeoDataFrame(
        geometry=[Point(x, y) for x in range(6) for y in range(6)],
        crs="EPSG:3857",
    )
    g = geo_erdos_renyi_network(gdf, random_state=123)
    assert g.number_of_edges() > 0
    for u, v, data in g.edges(data=True):
        pos_u = np.array(g.nodes[u]["pos"])
        pos_v = np.array(g.nodes[v]["pos"])
        assert data["length"] == pytest.approx(euclidean_distance(pos_u, pos_v))


@pytest.mark.parametrize("metric", ["haversine", "geodesic"])
def test_full_globe_longitude_span_scaling_and_networks(metric: str) -> None:
    """Regression: full-globe [-180, 180] longitude span splits bbox via midpoint without wrapping."""
    # Equator span (-180, 0) to (180, 0): direct haversine is ~1.56e-9 m (float rounding),
    # which must NOT bypass midpoint splitting.
    eq_gdf = gpd.GeoDataFrame(
        geometry=[Point(-180.0, 0.0), Point(0.0, 0.0), Point(180.0, 0.0)],
        crs="EPSG:4326",
    )
    sf_eq = _find_scaling_factor(eq_gdf, distance_metric=metric)
    assert np.isfinite(sf_eq)
    # Full equator perimeter is ~40,075 km -> min_dist ~2,004 km -> sf = 1 / min_dist ~ 5e-7
    assert 4e-7 < sf_eq < 6e-7

    # Full-longitude non-zero-latitude span (-180, -5) to (180, 5): direct corner-to-corner
    # wraps short-way (~1,111 km N-S) instead of spanning 360 deg E-W (~40,000 km).
    band_gdf = gpd.GeoDataFrame(
        geometry=[
            Point(-180.0, -5.0),
            Point(-90.0, -2.0),
            Point(0.0, 0.0),
            Point(90.0, 2.0),
            Point(180.0, 5.0),
        ],
        crs="EPSG:4326",
    )
    sf_band = _find_scaling_factor(band_gdf, distance_metric=metric)
    assert 4e-7 < sf_band < 6e-7

    # Ensure ER and WS terminate cleanly and produce edges with default scaling_factor=None
    g_er = geo_erdos_renyi_network(band_gdf, distance_metric=metric, random_state=42)
    g_ws = geo_watts_strogatz_network(
        band_gdf, k=2, p=0.5, distance_metric=metric, random_state=42
    )
    assert g_er.number_of_nodes() == len(band_gdf)
    assert g_ws.number_of_nodes() == len(band_gdf)
    assert g_ws.number_of_edges() > 0

    # Exact equator (-180, 0)..(180, 0) span must also terminate cleanly in WS & ER
    eq_ring_gdf = gpd.GeoDataFrame(
        geometry=[
            Point(-180.0, 0.0),
            Point(-90.0, 0.0),
            Point(0.0, 0.0),
            Point(90.0, 0.0),
            Point(180.0, 0.0),
        ],
        crs="EPSG:4326",
    )
    g_eq_ws = geo_watts_strogatz_network(
        eq_ring_gdf, k=2, p=0.5, distance_metric=metric, random_state=42
    )
    assert g_eq_ws.number_of_edges() > 0


def test_watts_strogatz_geodesic_equator_oblate_radius_bound() -> None:
    """Regression: geodesic k-NN candidate expansion uses (a/b)^3 bound at the equator."""
    # At the equator on WGS84, meridional curvature radius is b^2/a while equatorial radius is a,
    # giving a local ratio of (a/b)^2 ~= 1.00674. Point(0, 1.0055) is closer to (0, 0) geodesically
    # than Point(1.0, 0) (~111.182 km vs ~111.319 km), even though its spherical angle is 1.0055x
    # larger (> a/b * 1.001 = 1.00437).
    gdf = gpd.GeoDataFrame(
        geometry=[
            Point(0.0, 0.0),
            Point(1.0, 0.0),
            Point(-1.0, 0.0),
            Point(0.0, 1.0055),
            Point(10.0, 0.0),
            Point(-10.0, 0.0),
        ],
        crs="EPSG:4326",
    )
    d_lat = geodesic_distance(np.array([0.0, 0.0]), np.array([0.0, 1.0055]))
    d_lon = geodesic_distance(np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert d_lat < d_lon

    g = geo_watts_strogatz_network(
        gdf, k=2, p=0.0, distance_metric="geodesic", query_factor=2, random_state=0
    )
    # With k=2, node 0's 1st nearest neighbor (k // 2 == 1) MUST be node 3 (0, 1.0055), not node 1.
    assert g.has_edge(0, 3)


def test_multipolygon_gdf_across_all_models() -> None:
    """Regression: MultiPolygon GeoDataFrames set centroid node positions across all models."""
    geoms = [
        MultiPolygon(
            [
                Polygon([(x, y), (x + 0.1, y), (x + 0.1, y + 0.1), (x, y + 0.1)]),
                Polygon(
                    [
                        (x + 0.2, y),
                        (x + 0.3, y),
                        (x + 0.3, y + 0.1),
                        (x + 0.2, y + 0.1),
                    ]
                ),
            ]
        )
        for x in range(3)
        for y in range(2)
    ]
    gdf = gpd.GeoDataFrame(
        {"label": range(len(geoms)), "geometry": geoms}, crs="EPSG:3857"
    )

    g_er = geo_erdos_renyi_network(gdf, scaling_factor=1.0, random_state=42)
    g_ba = geo_barabasi_albert_network(gdf, m=2, random_state=42)
    g_ws = geo_watts_strogatz_network(gdf, k=2, p=0.2, random_state=42)

    expected_centroids = [(geom.centroid.x, geom.centroid.y) for geom in gdf.geometry]
    for graph in (g_er, g_ba, g_ws):
        assert graph.number_of_nodes() == len(gdf)
        assert graph.number_of_edges() > 0
        for idx, expected_pos in enumerate(expected_centroids):
            assert graph.nodes[idx]["pos"] == pytest.approx(expected_pos)
