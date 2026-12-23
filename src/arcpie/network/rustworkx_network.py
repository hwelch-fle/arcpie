"""SpatialGraph implementations using `rustworkx` library"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path
from typing import (
    Any,
    Literal,
    Self,
    cast,
    overload,
)

from arcpy import (
    Point,
    PointGeometry,
    Polyline,
    SpatialReference,
)

from .utils import (
    OID,
    Coord,
    EdgeID,
    LineFeatures,
    LineLike,
    LineSchema,
    NodeID,
    NodeLink,
    PointFeatures,
    PointLike,
    PointSchema,
    line_coords,
    line_schema,
    point_coord,
    point_schema,
)

try:
    from rustworkx import (
        PyDiGraph as DiGraph,
        PyGraph as Graph,
        digraph_all_shortest_paths,
        digraph_dfs_edges,
        digraph_node_link_json,
        digraph_single_source_all_shortest_paths,
        graph_all_shortest_paths,
        graph_dfs_edges,
        graph_node_link_json,
        graph_single_source_all_shortest_paths,
    )
except ImportError as e:
    raise ImportError('arcpie.network requires the `rustworkx` module') from e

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


def node_link_json[N, E](
    graph: Graph | DiGraph,
    path: Path | str | None = None,
    graph_attrs: Callable[[Any], dict[str, Any]] | None = None,
    node_attrs: Callable[[N], dict[str, Any]] | None = None,
    edge_attrs: Callable[[E], dict[str, Any]] | None = None,
) -> str | None:
    if isinstance(path, Path):
        path = str(path.resolve())
    if isinstance(graph, Graph):
        return graph_node_link_json(graph, path, graph_attrs=graph_attrs, node_attrs=node_attrs, edge_attrs=edge_attrs)
    return digraph_node_link_json(graph, path, graph_attrs=graph_attrs, node_attrs=node_attrs, edge_attrs=edge_attrs)


def all_shortest_paths[N, E](
    graph: DiGraph[N, E] | Graph[N, E],
    fr: int, to: int,
    *,
    weight_fn: Callable[[E], float] | None = None,
    default_weight: float = 1.0
) -> list[list[int]]:
    if isinstance(graph, Graph):
        return graph_all_shortest_paths(graph, fr, to, weight_fn=weight_fn, default_weight=default_weight)
    return digraph_all_shortest_paths(graph, fr, to, weight_fn=weight_fn, default_weight=default_weight)


def single_source_all_shortest_paths[N, E](
    graph: DiGraph[N, E] | Graph[N, E],
    source: int,
    *,
    weight_fn: Callable[[E], float] | None = None,
    default_weight: float = 1.0,
) -> dict[int, list[list[int]]]:

    # Handle bug in rustworkx where weight_fn is
    # called on the node data if given None
    if weight_fn is None:
        def _weight_fn(_: E):
            return default_weight
        weight_fn = _weight_fn

    if isinstance(graph, Graph):
        return graph_single_source_all_shortest_paths(graph, source, weight_fn=weight_fn, default_weight=default_weight)
    return digraph_single_source_all_shortest_paths(graph, source, weight_fn=weight_fn, default_weight=default_weight)


def dfs_edges[N, E](graph: DiGraph[N, E] | Graph[N, E], source: int) -> list[list[N]]:
    if isinstance(graph, Graph):
        edges = graph_dfs_edges(graph, source)
    else:
        edges = digraph_dfs_edges(graph, source)
    branches = list[list[N]]()
    for e in edges:
        # Root Edge
        if e[0] == source:
            branches.append([graph.get_node_data(e[0])])
        # Continue current branch until source is revisited
        branches[-1].append(graph.get_node_data(e[1]))

    # Sort the branches so the shortest branch is first
    return sorted(branches, key=lambda p: len(p))


class BaseSpatialGraph[N: PointSchema = PointSchema, E: LineSchema = LineSchema]:
    """Base Spatial Graph implementation that handles Graphs and DiGraphs"""

    def __init__(
        self,
        edges: LineFeatures[E],
        nodes: PointFeatures[N] | None = None,
        directed: bool = False,
        precision: int | None = None,
        lazy: bool = False,
    ) -> None:
        """
        Args:
            edges: ...
            nodes: ...
            precision: ...
        """
        self._node_features = nodes.copy() if nodes is not None else None
        self._edge_features = edges.copy()
        self._edge_feats_name: str | None = None
        self._node_feats_name: str | None = None
        self.precision = precision if precision is not None else self._guess_precision()
        self._pseudo_index = 0
        self._graph = DiGraph[N | None, E]() if directed else Graph[N | None, E]()
        self._node_cache = dict[Coord, NodeID]()
        self._r_node_cache = dict[NodeID, Coord]()
        self._node_collisions = dict[Coord, list[NodeID]]()
        self._ref: SpatialReference | None = None

        # OID -> Node ID
        self._edge_map = dict[OID, EdgeID]()
        self._node_map = dict[OID, NodeID]()
        self._loaded = False
        if not lazy:
            self.load()

    def _guess_precision(self, base_precision: int = 7) -> int:
        """Guess the coordinate precision needed to preserve the edges of the graph.

        Note:
            The minimum guessed precision is 0, if you want to truncate integers you need to
            explicitly pass a negative precision.

        Returns:
            A positive (or 0) rounding integer depending on the maximum number of shared numbers
            in the decimal part of the X and Y coordinates of the shortest edge feature
        """
        # Get smallest edge
        try:
            smallest_edge = min(
                (
                    # We need to filter out any circular edges since they
                    # will have the exact same start and end point and SHOULD
                    # be considered the same node.
                    s for s in self.edge_features.shapes
                    if PointGeometry(s.firstPoint).disjoint(PointGeometry(s.lastPoint))
                ),
                key=lambda e: e.length
            )
        except Exception:
            # If the edges are empty, min will see an empty iterable and raise
            # return the base precision of 7 decimal places in this case
            return base_precision

        # Generalize the edge to be 2 points
        smallest_edge = smallest_edge.generalize(smallest_edge.length)
        fp = smallest_edge.firstPoint
        lp = smallest_edge.lastPoint
        coords = (str(fp.X), str(lp.X)), (str(fp.Y), str(lp.Y))
        guessed_precisions = list[int]()

        # Check for differences in coordstrings (only checking decimal places)
        for coord1, coord2 in coords:
            print(coord1, coord2)
            guessed_precision = 0
            coord1 = coord1.split('.')[-1]
            coord2 = coord2.split('.')[-1]
            for c1, c2 in zip(coord1, coord2, strict=False):
                print(c1, c2)
                if c1 == c2:
                    guessed_precision += 1
                else:
                    guessed_precisions.append(guessed_precision)
                    break
        return max(guessed_precisions or [base_precision])

    def __repr__(self) -> str:
        if self._edge_feats_name is None:
            self._edge_feats_name = self._edge_features.name
        if self._node_feats_name is None:
            self._node_feats_name = self._node_features.name if self._node_features else '--'

        return (
            f'{type(self).__name__}('
            f'edges={self._edge_feats_name}[{len(self.edges)}], '
            f'nodes={self._node_feats_name}[{len(self.nodes)}])'
        )

    def __contains__(self, node_or_edge: PointLike | LineLike | Any) -> bool:
        node_cache = self._node_cache
        if not isinstance(node_or_edge, Point | PointGeometry | Polyline):
            try:
                node_or_edge = node_or_edge['SHAPE@']
            except Exception:
                return False

        if isinstance(node_or_edge, Polyline):
            p1, p2 = self._line_coords(node_or_edge)
            if p1 not in node_cache or p2 not in node_cache:
                return False
            return self._graph.has_edge(node_cache[p1], node_cache[p2])
        if isinstance(node_or_edge, PointGeometry | Point):
            return self._point_coord(node_or_edge) in node_cache
        return False

    @property
    def ref(self) -> SpatialReference:
        """The spatial reference of the graph."""
        # Defer reading ref so subgraphs can be built quickly
        if self._ref is None:
            self._ref = self._edge_features.spatial_reference
            if self.node_features and self.node_features.spatial_reference != self._ref:
                self.node_features.spatial_reference = self._ref
        return self._ref

    @property
    def attrs(self) -> Any:
        """Metadata/Attributes that are attached to the graph."""
        return self.graph.attrs

    @attrs.setter
    def attrs(self, attrs: Any) -> None:
        self.graph.attrs = attrs

    @property
    def node_features(self) -> PointFeatures[N] | None:
        """Get the underlying point features if they exist"""
        if self._node_features:
            return self._node_features.copy()

    @node_features.setter
    def node_features(self, nodes: PointFeatures[N]) -> None:
        self._node_features = nodes.copy()
        self.load()

    @property
    def edge_features(self) -> LineFeatures[E]:
        """Get the underlying line features"""
        return self._edge_features.copy()

    @edge_features.setter
    def edge_features(self, edges: LineFeatures[E]) -> None:
        self._edge_features = edges.copy()
        self.load()

    @property
    def graph(self) -> Graph[N | None, E] | DiGraph[N | None, E]:
        """Get the Graph or DiGraph object"""
        graph = self.pygraph or self.pydigraph
        if graph is None:
            raise ValueError('no graph')
        return graph

    @property
    def pygraph(self) -> Graph[N | None, E] | None:
        """If initialized with `directed` unset, get the Graph object"""
        if isinstance(self._graph, Graph):
            return self._graph

    @property
    def pydigraph(self) -> DiGraph[N | None, E] | None:
        """If initialized with `directed` set, get the DiGraph object"""
        if isinstance(self._graph, DiGraph):
            return self._graph

    @property
    def nodes(self) -> list[N]:
        """Nodes that are connected to at least one edge, Excludes pseudo-nodes"""
        if self.node_features is None:
            return []
        n_oids = self._node_map.keys()
        return [n for n in self.graph.nodes() if n and n['OID@'] in n_oids]

    @property
    def disconnected_nodes(self) -> list[N]:
        """Nodes that do not participate in the edge network"""
        if self.node_features is None:
            return []
        n_oids = self._node_map.keys()
        return [n for n in self.graph.nodes() if n and n['OID@'] not in n_oids]

    @property
    def edges(self) -> list[E]:
        """All edge features in the graph"""
        return self.graph.edges()

    def _point_coord(self, point: PointLike) -> Coord:
        return point_coord(point, self.ref, self.precision)

    def _line_coords(self, line: LineLike) -> tuple[Coord, Coord]:
        return line_coords(line, self.ref, self.precision)

    def clear(self) -> None:
        """Clear all nodes and edges from the graph."""
        self._node_collisions.clear()
        self._node_cache.clear()
        self._graph.clear()
        self._edge_map.clear()
        self._node_map.clear()

    def add_node(self, point: PointLike) -> None:
        """Add a node to the graph.

        Args:
            point: A Point, PointGeometry, or dict with a 'SHAPE@' key containing a Point or PointGeometry
        """

        graph = self._graph
        node_cache = self._node_cache
        r_node_cache = self._r_node_cache
        node_collisions = self._node_collisions
        node_map = self._node_map
        node = point_schema(point)
        if node['OID@'] == -1:
            self._pseudo_index += 1
            node['OID@'] = -self._pseudo_index
        node_coord = self._point_coord(node)
        node_id: NodeID = graph.add_node(node)  # type: ignore
        if node_coord in node_cache:
            node_collisions.setdefault(node_coord, [node_cache[node_coord]]).append(node_id)
        # Primary cache only shows first node at a given location
        node_cache.setdefault(node_coord, node_id)
        # Reveresed cache shows coordiantes of all nodes
        r_node_cache[node_id] = node_coord
        node_map[node['OID@']] = node_id

    def add_nodes_from(self, source: PointFeatures[PointSchema] | Iterable[PointLike] | None) -> None:
        """Add nodes from an iterable of PointLikes (or a PointFeature class)"""
        for point in source or []:
            self.add_node(point)

    def add_line(self, line: LineLike) -> None:
        """Add an edge to the graph.

        Args:
            line: A Polyline or dict with a 'SHAPE@' key containing a Polyline
        """
        graph = self._graph
        node_cache = self._node_cache
        r_node_cache = self._r_node_cache
        edge_map = self._edge_map
        edge = line_schema(line)
        fr_coord, to_coord = self._line_coords(edge)

        for coord in (fr_coord, to_coord):
            # Pseudo Nodes are collapsed and don't need an entry for every instance
            if coord in node_cache:
                continue
            n_id = graph.add_node(None)
            node_cache.setdefault(coord, n_id)
            r_node_cache[n_id] = coord

        edge_id = graph.add_edge(node_cache[fr_coord], node_cache[to_coord], edge)  # type: ignore
        edge_map[edge['OID@']] = edge_id

    def add_edges_from(self, source: LineFeatures[LineSchema] | Iterable[LineLike] | None) -> None:
        """Add nodes from an iterable of LineLikes (or a LineFeature class)"""
        for line in source or []:
            self.add_line(line)

    def load(self) -> None:
        """Call this to rebuild the graph with current data in the source feature classes"""
        self.clear()
        self.add_nodes_from(self.node_features)
        self.add_edges_from(self.edge_features)
        self._loaded = True

    def shortest_path(self, fr: PointLike, to: PointLike,
        *,
        weight_fn: Callable[[E], float] | None = None,
        default_weight: float = 1.0,
    ) -> list[E]:
        """Get the shortest path between two nodes if it exists.

        Args:
            fr: The source pointlike
            to: The target pointlike
            weight_fn: An optional function to use to weight edges
            default_weight: A default weight to assign to all edges

        Returns:
            A list of edge records that represent the shortest path
        """
        fr_node = self._node_cache.get(self._point_coord(fr))
        to_node = self._node_cache.get(self._point_coord(to))
        if fr_node is None or to_node is None or fr_node == to_node:
            return []
        graph = self.graph
        es = all_shortest_paths(graph, fr_node, to_node, weight_fn=weight_fn, default_weight=default_weight)
        es = es[0] if es else []
        path = [self.graph.get_edge_data(*edge) for edge in pairwise(es)]
        return path

    def single_source(self, source: PointLike,
        *,
        weight_fn: Callable[[E], float] | None = None,
        default_weight: float = 1.0,
    ) -> dict[int, list[E]]:
        """Get the shortest path between a source node and all other nodes in the network.

        Args:
            source: The source pointlike
            weight_fn: An optional function to use to weight edges
            default_weight: A default weight to assign to all edges

        Returns:
            A mapping of node IDs to edge lists for each path
        """
        src_node = self._node_cache.get(self._point_coord(source))
        if src_node is None:
            return {}
        graph = self.graph
        p_map = single_source_all_shortest_paths(graph, src_node, weight_fn=weight_fn, default_weight=default_weight)
        return {
            node_id: [
                graph.get_edge_data(*edge_id)
                for path in paths
                for edge_id in pairwise(path)
            ]
            for node_id, paths in p_map.items()
        }

    def copy(self) -> Self:
        """Lazily copy the Graph (prevent re-initalization with current features until load is called)"""
        graph = type(self)(
            edges=self.edge_features,
            nodes=self.node_features,
            precision=self.precision,
            lazy=True,
        )
        graph._ref = self.ref
        return graph

    def adj(self, source: PointLike, direction: Literal['inbound', 'outbound'] | None = None) -> list[N]:
        """Get the adjacent nodes to the source.

        Args:
            source: The node to check for adjacency.
            outbound_only: The direction to check for neighbors (DiGraph only).

        Returns:
            A list of all nodes that are adjacent to the source node
        """
        node_id = self._node_cache.get(self._point_coord(source))
        if node_id is None:
            return []
        if direction is not None and self.pydigraph:
            return [
                node for n_id in self.pydigraph.adj_direction(node_id, direction == 'inbound')
                if (node := self.graph.get_node_data(n_id))
            ]
        return [
            node for n_id in self.graph.adj(node_id)
            if (node := self.graph.get_node_data(n_id))
        ]

    def subgraph(self, source: PointLike) -> Self | None:
        """Create a new graph that originates from the reachable neighbors of the input point.

        Args:
            source: The root node for the subgraph

        Returns:
            A new graph with all reachable nodes from the source or `None` if the source is disconnected.
        """
        graph = self.graph
        node_cache = self._node_cache
        coord = self._point_coord(source)
        if coord not in node_cache:
            return
        node_id = node_cache[coord]
        subgraph = self.copy()
        neigborhood = single_source_all_shortest_paths(graph, node_id)
        nodes = list(neigborhood.keys())
        # Collisions with the source node have no path,
        # but should be included in the subgraph
        collisions = self._node_collisions.get(coord, [])
        nodes.extend(c for c in collisions if c not in nodes)
        if not nodes:
            return None

        subgraph._graph, sub_node_map = graph.subgraph_with_nodemap(nodes, preserve_attrs=True)
        r_map = {v: k for k, v in sub_node_map.items()}
        r_cache = self._r_node_cache

        for sub_node in filter(None, subgraph.graph.nodes()):
            n_oid = sub_node['OID@']
            p_id = self._node_map[n_oid]
            n_coord = r_cache[p_id]
            s_id = r_map[p_id]

            subgraph._node_map[n_oid] = s_id
            if n_coord in subgraph._node_cache:
                subgraph._node_collisions.setdefault(n_coord, [subgraph._node_cache[n_coord]])
                subgraph._node_collisions[n_coord].append(s_id)
            subgraph._node_cache.setdefault(n_coord, s_id)
            subgraph._r_node_cache[s_id] = n_coord

        repr(self)  # Hydrate feature names if they haven't been set
        subgraph._node_feats_name = self._node_feats_name
        subgraph._edge_feats_name = self._edge_feats_name
        return subgraph

    def subgraphs(self) -> dict[int, Self]:
        """Get all neighborhood graphs for each node in the parent graph.

        Returns:
            A mapping of node ids (in the parent graph) to their associated subgraphs.
        """
        return {
            node['OID@']: subgraph
            for node in self.nodes
            if (subgraph := self.subgraph(node))
        }

    def collisions_at(self, point: PointLike) -> list[N]:
        """Get a list of nodes that share a spatial location with the source node.

        Args:
            point: The source node to check for collisions with
        """
        return [
            node
            for n in self._node_collisions.get(self._point_coord(point), [])
            if (node := self.graph.get_node_data(n))
        ]

    def dfs_edges(self, source: PointLike) -> list[list[N | None]]:
        """Traverse the graph from the source node and find all dfs edges to every other node.

        Args:
            source: The root node for the dfs search tree.
        """
        return dfs_edges(self.graph, self._node_cache[self._point_coord(source)])

    @overload
    def to_json(self,
        *,
        path: Literal[None] = None,
        graph_attrs: Callable[[Self], dict[str, str]] | None = ...,
        node_attrs: Callable[[N], dict[str, str]] | None = ...,
        edge_attrs: Callable[[E], dict[str, str]] | None = ...,
        as_dict: Literal[False] = False,
        **kwargs: Any,
    ) -> str: ...
    @overload
    def to_json(self,
        *,
        path: Path | str,
        graph_attrs: Callable[[Self], dict[str, str]] | None = ...,
        node_attrs: Callable[[N], dict[str, str]] | None = ...,
        edge_attrs: Callable[[E], dict[str, str]] | None = ...,
        as_dict: Literal[False] = False,
        **kwargs: Any,
    ) -> Path: ...
    @overload
    def to_json(self,
        *,
        path: None = None,
        graph_attrs: Callable[[Self], dict[str, str]] | None = ...,
        node_attrs: Callable[[N], dict[str, str]] | None = ...,
        edge_attrs: Callable[[E], dict[str, str]] | None = ...,
        as_dict: Literal[True] = True,
    ) -> NodeLink: ...
    def to_json(self,
        *,
        path: Path | str | None = None,
        graph_attrs: Callable[[Any], dict[str, str]] | None = None,
        node_attrs: Callable[[N], dict[str, str]] | None = None,
        edge_attrs: Callable[[E], dict[str, str]] | None = None,
        as_dict: bool = False,
        **kwargs: Any,
    ) -> Path | str | NodeLink:
        """Export the graph to a Node Link json format.

        Args:
            path: An optional file/path to export to (if not set, json is returned as a string).
            graph_attrs: A function that takes the `graph.attrs` object and returns an option dictionary.
            node_attrs: A function that takes a Node and returns an option dictionary.
            edge_attrs: A function that takes an Edge and returns an option dictionary.
            **kwargs: Passthrough kwargs to `json.dump(s)`
        """
        res = node_link_json(
            self.graph,
            path=path,
            graph_attrs=graph_attrs,
            node_attrs=node_attrs,
            edge_attrs=edge_attrs
        )
        if path:
            return path
        res = json.loads(res or '{}')
        if as_dict:
            return res
        return json.dumps(res, **kwargs)

    def to_dot(self,
        *,
        node_attr: Callable[[N | None], dict[str, str]] | None = None,
        edge_attr: Callable[[E], dict[str, str]] | None = None,
        graph_attr: dict[str, str] | None = None,
    ) -> str:
        return self.graph.to_dot(
            node_attr=node_attr,
            edge_attr=edge_attr,
            graph_attr=graph_attr,
        )

    @classmethod
    def to_polyline(cls, path: Iterable[LineSchema]) -> Polyline | None:
        """Convert a path/edge list to a Polyline.

        Args:
            path: An iterable of Edge dicts that will be converted to a Polyline.

        Returns:
            A Polyline representing the path or None if no path exists.
        """
        path = list(path)
        if not path:
            return None
        shape = path[0]['SHAPE@']
        for other in path[1:]:
            shape |= other['SHAPE@']
        return cast(Polyline, shape) if shape.length > 0 else None


class SpatialGraph[N: PointSchema = PointSchema, E: LineSchema = LineSchema](BaseSpatialGraph[N, E]):
    """Undirected Spatial Graph"""

    def __init__(
        self,
        edges: LineFeatures[E],
        nodes: PointFeatures[N] | None = None,
        precision: int | None = None,
        lazy: bool = False,
    ) -> None:
        super().__init__(edges, nodes, False, precision, lazy)

    @property
    def graph(self) -> Graph[N | None, E]:
        return self.pygraph

    @property
    def pygraph(self) -> Graph[N | None, E]:
        graph = super().pygraph
        assert graph is not None
        return graph

    @property
    def pydigraph(self) -> None:
        digraph = super().pygraph
        assert digraph is None
        return digraph

    def adj(self, source: PointLike, direction: None = None) -> list[N]:  # type: ignore (direction is not applicable)
        return super().adj(source=source, direction=direction)

    def to_directed(self, *, lazy: bool = False) -> SpatialDiGraph[N, E]:
        """Convert the SpatialGraph to a SpatialDiGraph.

        Args:
            lazy: If set, the SpatialGraph will delay hydration until `.load()` is called

        Returns:
            A SpatialDiGraph targeting the same features as this graph
        """
        graph = SpatialDiGraph(
            edges=self.edge_features,
            nodes=self.node_features,
            precision=self.precision,
            lazy=lazy,
        )
        graph._ref = self.ref
        return graph


class SpatialDiGraph[N: PointSchema = PointSchema, E: LineSchema = LineSchema](BaseSpatialGraph[N, E]):
    """Directed Spatial Graph"""

    def __init__(
        self,
        edges: LineFeatures[E],
        nodes: PointFeatures[N] | None = None,
        precision: int | None = None,
        lazy: bool = False,
    ) -> None:
        super().__init__(edges, nodes, True, precision, lazy)

    @property
    def graph(self) -> DiGraph[N | None, E]:
        return self.pydigraph

    @property
    def pygraph(self) -> None:
        graph = super().pydigraph
        assert graph is None
        return graph

    @property
    def pydigraph(self) -> DiGraph[N | None, E]:
        digraph = super().pydigraph
        assert digraph is not None
        return digraph

    def adj(self, source: PointLike, direction: Literal['inbound', 'outbound'] | None = None) -> list[N]:
        return super().adj(source=source, direction=direction)

    def to_undirected(self, *, lazy: bool = False) -> SpatialGraph[N, E]:
        """Convert the SpatialDiGraph to a SpatialGraph.

        Args:
            lazy: If set, the SpatialDiGraph will delay hydration until `.load()` is called

        Returns:
            A SpatialGraph targeting the same features as this graph
        """
        graph = SpatialGraph(
            edges=self.edge_features,
            nodes=self.node_features,
            precision=self.precision,
            lazy=lazy,
        )
        graph._ref = self.ref
        return graph
