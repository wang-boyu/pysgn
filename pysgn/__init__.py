"""Python package for constructing synthetic geospatial networks."""

import datetime

from pysgn.distance import (
    calculate_distances,
    euclidean_distance,
    geodesic_distance,
    haversine_distance,
)
from pysgn.geo_barabasi_albert_network import geo_barabasi_albert_network
from pysgn.geo_erdos_renyi_network import geo_erdos_renyi_network
from pysgn.geo_watts_strogatz_network import geo_watts_strogatz_network
from pysgn.ordering import (
    attribute_order,
    density_order,
    density_order_kde,
    density_order_knn,
    random_order,
)
from pysgn.utils import graph_to_gdf, sample_points

__all__ = [
    "attribute_order",
    "calculate_distances",
    "density_order",
    "density_order_kde",
    "density_order_knn",
    "euclidean_distance",
    "geo_barabasi_albert_network",
    "geo_erdos_renyi_network",
    "geo_watts_strogatz_network",
    "geodesic_distance",
    "graph_to_gdf",
    "haversine_distance",
    "random_order",
    "sample_points",
]

__title__ = "pysgn"
__version__ = "0.5.1"
__license__ = "MIT"
_this_year = datetime.datetime.now(tz=datetime.timezone.utc).date().year
__copyright__ = f"Copyright {_this_year} Wang Boyu"
