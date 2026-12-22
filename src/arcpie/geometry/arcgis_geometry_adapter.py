from __future__ import annotations

from collections.abc import Iterator
from typing import cast, overload

import arcgis_geometry as ageo
import arcpy as apy

_OldType = (
    apy.Polyline
    | apy.Polygon
    | apy.Point
    | apy.PointGeometry
    | apy.Multipoint
    | apy.Multipatch
)
type OldType = _OldType

_NewType = (
    ageo.Polyline
    | ageo.Point
    | ageo.Polygon
    | ageo.MultiPoint
)
type NewType = _NewType


def _old_to_new(obj: OldType) -> NewType:
    if isinstance(obj, apy.Point):
        obj = apy.PointGeometry(obj)
    try:
        return cast(NewType, ageo.geometry_from_wkt(obj.WKT))
    except Exception as e:
        raise ValueError(
            f'Cannot convert {type(obj)} to arcgis_geometry object'
        ) from e


def _new_to_old(obj: NewType) -> OldType:
    try:
        return cast(OldType, apy.FromWKT(obj.to_wkt()))
    except Exception as e:
        raise ValueError(
            f'Cannot convert {type(obj)} to arcpy Geometry object'
        ) from e


@overload
def convert_obj(obj: ageo.Polyline) -> apy.Polyline: ...
@overload
def convert_obj(obj: ageo.Point) -> apy.PointGeometry: ...
@overload
def convert_obj(obj: ageo.Polygon) -> apy.Polygon | apy.Multipatch: ...
@overload
def convert_obj(obj: ageo.MultiPoint) -> apy.Multipoint: ...
@overload
def convert_obj(obj: apy.PointGeometry | apy.Point) -> ageo.Point: ...
@overload
def convert_obj(obj: apy.Polygon | apy.Multipatch) -> ageo.Polygon: ...
@overload
def convert_obj(obj: apy.Multipoint) -> ageo.MultiPoint: ...
@overload
def convert_obj(obj: apy.Polyline) -> ageo.Polyline: ...
def convert_obj(obj: OldType | NewType | object):
    if isinstance(obj, _OldType):
        return _old_to_new(obj)
    elif isinstance(obj, _NewType):
        return _new_to_old(obj)
    else:
        raise ValueError(f'Unable to convert {type(obj)}')


def _to_point(args: list[float]) -> ageo.Point:
    keys = ['x', 'y', 'z', 'm', 'id', 'hasM']
    return cast(ageo.Point, ageo.Point(dict(zip(keys, args, strict=False))))


type Coord[T] = list[T]
type Path[T] = list[Coord[T]]
type Paths[T] = list[Path[T]]


class Point:
    def __init__(self, point: apy.PointGeometry | apy.Point | ageo.Point, *, copy: bool = False) -> None:
        if isinstance(point, apy.PointGeometry | apy.Point):
            point = convert_obj(point)
        elif copy:
            point = ageo.Point.from_wkb(point.to_wkb())
        self._geo = point
        self._ref = point.spatial_reference

    @property
    def geo(self) -> ageo.Point:
        return self._geo

    @property
    def x(self) -> float:
        return self._geo.x

    @x.setter
    def x(self, val: float) -> None:
        self._geo.x = val

    @property
    def y(self) -> float:
        return self._geo.y

    @y.setter
    def y(self, val: float) -> None:
        self._geo.y = val

    @property
    def z(self) -> float | None:
        return self._geo.z

    @z.setter
    def z(self, val: float) -> None:
        self._geo.z = val

    @property
    def m(self) -> float | None:
        return self._geo.m

    @m.setter
    def m(self, val: float) -> None:
        self._geo.m = val

    @property
    def id(self) -> int | None:
        return self._geo.id

    @id.setter
    def id(self, val: int) -> None:
        self._geo.id = val

    def to_coords(self) -> Coord[float]:
        return list(self._geo.centroid)

    @classmethod
    def from_coords(cls, coords: Coord[float]) -> Point:
        keys = ['x', 'y', 'z', 'm', 'id', 'hasM']
        return cls(cast(ageo.Point, ageo.Point(dict(zip(keys, coords, strict=False)))))


class _PointEditor:
    """Wrapper that allows modification of a Point in place

    Usage:
        ```py
        >>> pl = Polyline(polyline)
        >>> list(pl)
        [{'x': 0, 'y': 0}, {'x': 1, 'y': 1}]
        >>> for pt in pl.points:
        ...     pt.point = pt.point.move_relative(2, 2)
        >>> list(pl)
        [{'x': 2, 'y': 2}, {'x': 3, 'y': 3}]
        ```
    """

    def __init__(self, coords: Coord[float]) -> None:
        # Direct reference to a mutable point sequence/Coord object
        self.coords = coords

    @property
    def point(self) -> ageo.Point:
        return _to_point(list(self.coords))

    @point.setter
    def point(self, pt: ageo.Point) -> None:
        for attr in ['x', 'y', 'z', 'm']:
            if (pt_attr := getattr(pt, attr, None)) is not None:
                setattr(self.coords, attr, pt_attr)


class Polygon:
    def __init__(self, polygon: apy.Polygon | apy.Multipatch | ageo.Polygon, *, copy: bool = False) -> None:
        if isinstance(polygon, apy.Polygon | apy.Multipatch):
            polygon = convert_obj(polygon)
        elif copy:
            polygon = ageo.Polygon.from_wkb(polygon.to_wkb())
        self._geo = polygon
        self._ref = polygon.spatial_reference


class Polyline:
    def __init__(self, polyline: apy.Polyline | ageo.Polyline, *, copy: bool = False) -> None:
        if isinstance(polyline, apy.Polyline):
            polyline = convert_obj(polyline)
        elif copy:
            polyline = ageo.Polyline.from_wkb(polyline.to_wkb())
        self._geo = polyline
        self._ref = polyline.spatial_reference
        self._iter: Iterator[list[Point]] | None = None
        self.paths = cast(Paths[float], self._geo.paths)

    @property
    def arcpy_polyline(self) -> apy.Polyline:
        return convert_obj(self.geo)

    @property
    def geo(self) -> ageo.Polyline:
        return self._geo

    @property
    def points(self) -> Iterator[_PointEditor]:
        for path in self.paths:
            yield from map(_PointEditor, path)

    def __getitem__(self, key: int) -> Path[float]:
        return self.paths[key]

    def __len__(self) -> int:
        return len(list(self.paths))

    def __iter__(self) -> Iterator[list[ageo.Point]]:
        for path in self.paths:
            yield [_to_point(pt) for pt in path]


if __name__ == '__main__':
    pl = apy.Polyline(apy.Array(apy.Point(i, i) for i in range(10)))
    pl2 = Polyline(pl)
