from typing import TypedDict

from arcpy import Point, PointGeometry, Polyline, SpatialReference

from arcpie.featureclass import FeatureClass

type OID = int
PointSchema = TypedDict('PointSchema', {'SHAPE@': PointGeometry, 'OID@': OID})
LineSchema = TypedDict('LineSchema', {'SHAPE@': Polyline, 'OID@': OID})
type PointFeatures[S: PointSchema = PointSchema] = FeatureClass[PointGeometry, S]
type LineFeatures[S: LineSchema = LineSchema] = FeatureClass[Polyline, S]
type Coord = tuple[float, float, float]
type PointLike = Point | PointGeometry | PointSchema
type LineLike = Polyline | LineSchema
type NodeID = int
type EdgeID = int


WGS84 = SpatialReference(4326)
