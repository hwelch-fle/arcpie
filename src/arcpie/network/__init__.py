try:
    from .rustworkx_network import (
        LineFeatures as LineFeatures,
        LineLike as LineLike,
        LineSchema as LineSchema,
        PointFeatures as PointFeatures,
        PointLike as PointLike,
        PointSchema as PointSchema,
        SpatialDiGraph as SpatialDiGraph,
        SpatialGraph as SpatialGraph,
    )
except ImportError:
    from .networkx_network import (
        LineFeatures as LineFeatures,
        LineLike as LineLike,
        LineSchema as LineSchema,
        PointFeatures as PointFeatures,
        PointLike as PointLike,
        PointSchema as PointSchema,
        SpatialDiGraph as SpatialDiGraph,
        SpatialGraph as SpatialGraph,
    )
