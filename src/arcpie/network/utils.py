from typing import TYPE_CHECKING, TypedDict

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
type EdgeID = int | tuple[int, int]


WGS84 = SpatialReference(4326)

if TYPE_CHECKING:
    class NodeItem(TypedDict, extra_items=str):
        id: int | str

    class EdgeItem(TypedDict, extra_items=str):
        source: int | str
        target: int | str
else:
    NodeItem = dict
    EdgeItem = dict


class NodeLink(TypedDict):
    directed: bool
    multigraph: bool
    graph: dict[str, str]
    nodes: list[NodeItem | dict[str, int | str]]
    edges: list[EdgeItem | dict[str, int | str]]


def point_coord(geo: PointLike, ref: SpatialReference = WGS84, precision: int = 7) -> Coord:
    if not isinstance(geo, Point | PointGeometry):
        geo = geo['SHAPE@']

    if isinstance(geo, PointGeometry):
        if ref and geo.spatialReference != ref:
            geo = geo.projectAs(ref or SpatialReference(WGS84))
        pt = geo.centroid
    else:
        pt = geo
    return (round(pt.X, precision), round(pt.Y, precision), round(pt.Z or 0, precision))


def point_schema(pt: PointLike, ref: SpatialReference = WGS84) -> PointSchema:
    if isinstance(pt, Point):
        pt = PointGeometry(pt, ref)
    if isinstance(pt, PointGeometry):
        pt = {'OID@': -1, 'SHAPE@': pt}
    return pt


def line_coords(ln: LineLike, ref: SpatialReference = WGS84, precision: int = 7) -> tuple[Coord, Coord]:
    if not isinstance(ln, Polyline):
        ln = ln['SHAPE@']

    if ref and ln.spatialReference != ref:
        ln = ln.projectAs(ref)
    p1 = PointGeometry(ln.firstPoint, ln.spatialReference)
    p2 = PointGeometry(ln.lastPoint, ln.spatialReference)
    return point_coord(p1, ref=ref, precision=precision), point_coord(p2, ref=ref, precision=precision)


def line_schema(ln: LineLike) -> LineSchema:
    return {'OID@': -1, 'SHAPE@': ln} if isinstance(ln, Polyline) else ln
