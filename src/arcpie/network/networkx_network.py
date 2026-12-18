"""TODO: re-implement Spatial*Graph classes in nnetworkx"""

from .types import (
    # OID,
    # WGS84,
    # Coord,
    # EdgeID,
    LineFeatures,
    LineLike,
    LineSchema,
    # NodeID,
    PointFeatures,
    PointLike,
    PointSchema,
)

__all__ = (
    'LineFeatures',
    'LineLike',
    'LineSchema',
    'PointFeatures',
    'PointLike',
    'PointSchema',
    'SpatialDiGraph',
    'SpatialGraph',
)


class SpatialGraph[N, E]:
    def __init__(self, *args: ..., **kwargs: ...) -> None:
        raise NotImplementedError(
            '`networkx` support is not currently available, '
            'please install `rustworkx` for graphing features'
        )


class SpatialDiGraph[N, E]:
    def __init__(self, *args: ..., **kwargs: ...) -> None:
        raise NotImplementedError(
            '`networkx` support is not currently available, '
            'please install `rustworkx` for graphing features'
        )
