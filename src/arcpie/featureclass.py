from __future__ import annotations

import json
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from functools import reduce
from pprint import pformat
from string import ascii_letters, digits
from tempfile import TemporaryDirectory
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
    TypeVar,
    cast,
    overload,
)

# Typing imports
import arcpy.typing.describe as dt

# Arcpy imports
from arcpy.da import (
    Describe as Describe_da,
    Editor,
    InsertCursor,
    ListSubtypes,
    SearchCursor,
    UpdateCursor,
)

if TYPE_CHECKING:
    # Shadow cursors during type check with proper typing
    # from _types import (
    #    SearchCursor,
    #    InsertCursor,
    #    UpdateCursor,
    # )
    from arcpy.da import (
        SpatialRelationship,
    )

    from arcpie.project.elements import (
        LayerLike,
        TableLike,
    )
else:
    SpatialRelationship = None

# Standardlib imports
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from typing import (
    Unpack,
)

from arcpy import (
    Describe,  # type:ignore
    EnvManager,
    Exists,
    Extent,
    Field as FieldObject,
    Geometry,
    Index,
    ListFields,
    ListIndexes,
    ListTransformations,
    Multipatch,
    Multipoint,
    PointGeometry,
    Polygon,
    Polyline,
    SpatialReference,
)
from arcpy._mp import (
    Layer,  # noqa: PLC2701
    Map,  # Alias
)
from arcpy.analysis import (
    PairwiseBuffer,  # type: ignore
    PairwiseDissolve,  # type: ignore
)
from arcpy.management import (
    AddAttributeRule,  # type: ignore
    AddField,  # type:ignore
    AddGlobalIDs,  # type: ignore
    AlterAttributeRule,  # type: ignore
    AppendAnnotation,  # type: ignore
    AssignDefaultToField,  # type: ignore
    CopyFeatures,  # type:ignore
    Delete,  # type: ignore
    DeleteAttributeRule,  # type: ignore
    DeleteField,  # type:ignore
    DisableAttributeRules,  # type: ignore
    EnableAttributeRules,  # type: ignore
    RecalculateFeatureClassExtent,  # type:ignore
    ReorderAttributeRule,  # type: ignore
    SelectLayerByAttribute,  # type: ignore
)

# Library imports
from .cursor import (
    FeatureToken,
    FeatureTokens,
    Field,
    GeometryType,
    InsertOptions,
    SearchOptions,
    ShapeToken,
    SQLClause,
    TableToken,
    TableTokens,
    UpdateOptions,
    WhereClause,
    convert_field,
)
from .types import (
    AddRuleOpts,
    AlterRuleOpts,
    AttributeRule,
    Subtype,
    convert_dtypes,
    convert_rule,
    to_rule_add,
    to_rule_alter,
)

FieldName = str  # | FeatureToken
"""Alias for string that specifies the function needs a valid fieldname"""

_T = TypeVar('_T')


def count(it: FeatureClass[Any, Any] | Iterator[Any] | Iterable[Any]) -> int:
    """Get the record count of a FeatureClass

    Args:
        featureclass (FeatureClass | Iterator): The FeatureClass or Iterator/view to count

    Example:
        ```python
        >>> fc = FeatureClass[PointGeometry]('MyFC')
        >>> count(fc)
        1000
        >>> count(fc[where('1=0')])
        0
        >>> boundary = next(FeatureClass[Polygon]('Boundaries').shapes)
        >>> count(fc[boundary])
        325
        ```
    """
    # The __len__() method of FeatureClass only iterates
    # object ID values so this is a small optimisation we can do
    if isinstance(it, FeatureClass):
        return len(it)  # type: ignore

    return sum(1 for _ in it)


def extract_singleton(vals: Sequence[Any] | Any) -> Any | Sequence[Any]:
    """Helper function to allow passing single values to arguments that expect a tuple

    Args:
        vals (Sequence[Any] | Any): The values to normalize based on item count

    Returns:
        ( Sequence[Any] | Any  ): The normalized sequence
    """
    # String sequences are returned directly
    if isinstance(vals, str):
        return vals

    # Singleton sequences are flattened to the first value
    if len(vals) == 1:
        return vals[0]

    # Default to returning the arg
    return vals


def as_dict(cursor: SearchCursor | UpdateCursor) -> Iterator[RowRecord]:
    """Take a Cusrsor object and yield rows from it

    Args:
        cursor (SearchCursor | UpdateCursor): The cursor to convert to a RowRecord iterator

    Yields:
        Iterator[RowRecord]

    Example:
        ```python
        >>> for row in as_dict(SearchCursor('table', ['Name', 'City']))
        ...     print(f'{row["Name"]} lives in {row["City"]}')
        Dave lives in New York City
        Robert lives in Kansas City
        ...
    """
    yield from (dict(zip(cursor.fields, row, strict=False)) for row in cursor)


def format_query_list(vals: Iterable[Any]) -> str:
    """Format a list of values into a SQL list"""
    if isinstance(vals, (str, int)):
        return f"{vals}"
    return ','.join([f"{val}" for val in vals])


def norm(val: Any) -> str:
    """Normalize a value for SQL query (wrap strings in single quotes)"""
    if isinstance(val, str):
        return f"'{val}'"
    return val


def where(*clauses: str, mode: Literal['AND', 'OR'] = 'AND') -> WhereClause:
    """Wrap a string in a WhereClause object to use with indexing

    Args:
        clauses: Varargs of clause string to mark as a clause
        mode: Join statment for multiple clauses (AND/OR) (default: `AND`)

    Returns:
        WhereClause

    Example:
        ```python
        >>> for row in features[where('SHAPE_LENGTH > 10')]:
        ...     print(row)
        {'OBJECTID': 1, 'SHAPE_LENGTH': 11}
        {'OBJECTID': 2, 'SHAPE_LENGTH': 34}
        {'OBJECTID': 3, 'SHAPE_LENGTH': 78}
        ...
        ```
    """
    return WhereClause(f' {mode} '.join(filter(lambda c: bool(c), clauses)))


def filter_fields(*fields: FieldName) -> Callable[[FilterFunc[RowRecord]], FilterFunc[RowRecord]]:
    """Decorator for filter functions that limits fields checked by the SearchCursor

    Args:
        *fields (FieldName): Varargs for the fields to limit the filter to

    Returns:
        (FilterFunc): A filter function with a `fields` attribute added
         Used with FeatureClass.filter to limit columns

    Note:
        Iterating filtered rows using a decorated filter will limit available columns inside the
         context of the filter. This should only be used if you need to improve performance of a
         filter and don't care about the fields not included in the `filter_fields` decorator:

        Example:
            ```python
            >>> @filter_fields('Name', 'Age')
            >>> def age_over_21(row):
            ...     return row['Age'] > 21
            ...
            >>> for row in feature_class[age_over_21]:
            ...     print(row)
            ...
            {'Name': 'John', 'Age': 23}
            {'Name': 'Terry', 'Age': 42}
            ...
            >>> for row in feature_class:
            ...     print(row)
            ...
            {'Name': 'John', 'LastName': 'Cleese', 'Age': 23}
            {'Name': 'Graham', 'LastName': 'Chapman', 'Age': 18}
            {'Name': 'Terry', 'LastName': 'Gilliam', 'Age': 42}
            ...
            ```

    Note:
        You can achieve field filtering using the `FeatureClass.fields_as` context manager as well.
        This method adds a level of indentation and can be more extensible:

        Example:
            ```python
            >>> def age_over_21(row):
            ...     return row['Age'] > 21
            ...
            >>> with feature_class.fields_as('Name', 'Age'):
            ...     for row in feature_class[age_over_21]:
            ...         print(row)
            ...
            {'Name': 'John', 'Age': 23}
            {'Name': 'Terry', 'Age': 42}
            ```
        Since the inspected fields live in the same code block as the filter that uses them, you can
        easily add the fields in one place. This method is preferred for data manipulation operations
        while counting operations can use the decorated filter to cut down on boilerplate.
    """
    def _filter_wrapper(func: FilterFunc):
        func.fields = fields  # type: ignore (creating this attribute here)
        return func
    return _filter_wrapper


def valid_field(fieldname: FieldName) -> bool:
    """Validate a fieldname"""
    return not (
            # Has characters
            len(fieldname) == 0
            # Is under 160 characters
            or len(fieldname) > 160
            # Doesn't start with a number
            or fieldname[0] in digits
            # Only has alphanum and underscore
            or not set(fieldname).issubset(ascii_letters + digits + '_')
            # Doesn't have reserved prefix
            or any(fieldname.startswith(reserved) for reserved in ('gdb_', 'sde_', 'delta_'))
        )


RowRecord = dict[FieldName, Any]
"""Alias for a dictionary of fieldnames and field values"""
if TYPE_CHECKING:  # Using some 3.13 features here

    _GeometryType = TypeVar('_GeometryType', bound=GeometryType, default=GeometryType)
    # Optional Schema to use for typing records
    _Schema = TypeVar('_Schema', bound=Mapping[str, Any], default=RowRecord)

    FilterFunc = Callable[[_Schema], bool]
    """The expected type signature for function indexing"""
else:
    _Schema = TypeVar('_Schema')
    _GeometryType = TypeVar('_GeometryType')
    FilterFunc = Callable[[RowRecord], bool]


class Table[Schema: Mapping[Any, Any] = dict[str, Any]]:
    """A Wrapper for ArcGIS Table objects"""

    Tokens = TableTokens

    def __init__(
            self, path: str | Path,
            *,
            search_options: SearchOptions | None = None,
            update_options: UpdateOptions | None = None,
            insert_options: InsertOptions | None = None,
            clause: SQLClause | None = None,
            where: str | None = None,
        ) -> None:
        self._path = str(path)
        self._clause = clause or SQLClause(None, None)
        self._search_options = search_options or SearchOptions()
        self._insert_options = insert_options or InsertOptions()
        self._update_options = update_options or UpdateOptions()

        # Override
        if where:
            self._search_options['where_clause'] = where
            self._update_options['where_clause'] = where

        self._layer: Layer | None = None
        self._in_edit_session = False
        self._fields: tuple[TableToken | str, ...] | None = None
        self.all_fields: tuple[TableToken | str, ...] | None = None

    # rw Properties

    @property
    def search_options(self) -> SearchOptions:
        """Default SearchCursor options"""
        return self._search_options.copy()

    @search_options.setter
    def search_options(self, search_options: SearchOptions | None) -> None:
        """Default SearchCursor options setter"""
        self._search_options = search_options or SearchOptions()

    @property
    def insert_options(self) -> InsertOptions:
        """Default InsertCursor options"""
        return self._insert_options.copy()

    @insert_options.setter
    def insert_options(self, insert_options: InsertOptions | None) -> None:
        """Default InsertCursor options setter"""
        self._insert_options = insert_options or InsertOptions()

    @property
    def update_options(self) -> UpdateOptions:
        """Default UpdateCursor options"""
        return self._update_options.copy()  # pyright: ignore[reportReturnType]

    @update_options.setter
    def update_options(self, update_options: UpdateOptions | None) -> None:
        """Default UpdateCursor options setter"""
        self._update_options = update_options or UpdateOptions()

    @property
    def clause(self) -> SQLClause:
        """Default SQLClause"""
        return self._clause

    @clause.setter
    def clause(self, clause: SQLClause) -> None:
        """Set a feature level SQL clause on all Insert and Search operations

        This clause is overridden by all Option level clauses
        """
        self._clause = clause

    @property
    def layer(self) -> Layer | None:
        """A Layer object for the FeatureClass/Table if one is bound"""
        return self._layer

    @layer.setter
    def layer(self, layer: Layer) -> None:
        """Set a layer object for the Table or FeatureClass, layer datasource must be this FeatureClass!"""
        if layer.dataSource != self.path:
            raise ValueError(f'Layer: {layer.name} does not source to {self.name} Table or FeatureClass at {self.path}!')
        self._layer = layer

    # ro Properties

    @property
    def path(self) -> str:
        """The filepath of the FeatureClass/Table"""
        return self._path

    @property
    def describe(self) -> dt.Table:
        """Access the arcpy.Describe object for the `Table` or `FeatureClass`"""
        return Describe(self.path)  # type:ignore (Will be dt.Table or FeatureClass)

    @property
    def da_describe(self) -> dict[str, Any]:
        """Access the da.Describe dictionary for the `Table` or `FeatureClass`"""
        return Describe_da(self.path)

    @property
    def workspace(self) -> str:
        """Get the workspace of the `Table` or `FeatureClass`"""
        return self.describe.workspace.catalogPath

    @property
    def name(self) -> str:
        """The common name of the FeatureClass/Table"""
        try:
            return self.describe.name
        except OSError:
            # Fallback if the FeatureClass was initialized with a non
            # existent source
            return Path(self.path).name

    @property
    def parent(self) -> str:
        """The parent of the Table/FeatureClass (either a Dataset or a Database)"""
        return Path(self.path).parent.name

    @property
    def oid_field_name(self) -> str:
        """ObjectID fieldname (ususally FID or OID or ObjectID)"""
        return self.describe.OIDFieldName

    @property
    def subtype_field(self) -> str | None:
        """The Subtype field (ususally SUBTYPE or SUBTYPE_CODE, etc.)"""
        if not self.subtypes:
            return None
        return list(self.subtypes.values()).pop()['SubtypeField']

    @property
    def fields(self) -> tuple[TableToken | str, ...]:
        """Tuple of all fieldnames in the Table or FeatureClass with `OID@` as first"""
        if not self._fields:
            exclude = (self.oid_field_name)
            replace = ('OID@',)
            fields = ()
            with self.search_cursor('*') as c:
                fields = c.fields
            self._fields = replace + tuple(f for f in fields if f not in exclude)

        # Store all fields so when in limited field context we can stil validate queries
        if self.all_fields is None:
            self.all_fields = self._fields
        return self._fields

    @property
    def field_defs(self) -> dict[FieldName, Field]:
        """Get a mapping of Field properties to fieldnames"""
        return {field.baseName: convert_field(field) for field in self.da_describe['fields']}

    @property
    def field_objs(self) -> dict[str, FieldObject]:
        """Get a mapping of field names to `arcpy.Field` objects (useful for Parameter Defaults)"""
        return {f.name: f for f in ListFields(self.path)}

    @property
    def np_dtypes(self):
        """Numpy dtypes for each field"""
        return self.search_cursor(*self.fields)._dtype  # pyright: ignore[reportPrivateUsage]

    @property
    def is_web(self) -> bool:
        """Determine if the FeatureClass is pointing at a web FeatureServer"""
        return self.path.startswith('http') and 'FeatureServer' in self.path.split('/')

    @property
    def exists(self) -> bool:
        # Opening a Cursor on a FeatureServer is slow. Just assume weblayers exist
        if self.is_web:
            return True
        try:
            _ = self.search_cursor('OID@').fields
            return True
        except Exception:
            return False

    @property
    def py_types(self) -> dict[str, type]:
        """Get a mapping of fieldnames to python types for the Table"""
        return convert_dtypes(self.np_dtypes)

    @property
    def subtypes(self) -> dict[int, Subtype]:
        """Result of ListSubtypes, mapping of code to Subtype object"""
        return ListSubtypes(self.path)  # type:ignore

    @property
    def editor(self) -> Editor:
        """Get an Editor manager for the Table or FeatureClass
        Will set multiuser_mode to True if the feature can version
        """
        return Editor(self.workspace, multiuser_mode=self.describe.canVersion)

    @property
    def attribute_rules(self) -> AttributeRuleManager:
        """Get an `AttributeRuleManager` object bound to the Table/FeatureClass"""
        return AttributeRuleManager(self)

    # Option Resolvers (kwargs -> Options Object -> Table or FeatureClass Options)

    def _resolve_search_options(self, options: SearchOptions | None, overrides: SearchOptions) -> SearchOptions:
        """Combine all provided SearchOptions into one dictionary"""
        return {
            'sql_clause': self.clause or SQLClause(None, None),
            **self.search_options,
            **(options or {}),
            **overrides
        }

    def _resolve_insert_options(self, options: InsertOptions | None, overrides: InsertOptions) -> InsertOptions:
        """Combine all provided InsertOptions into one dictionary"""
        return {**self.insert_options, **(options or {}), **overrides}

    def _resolve_update_options(self, options: UpdateOptions | None, overrides: UpdateOptions) -> UpdateOptions:
        """Combine all provided UpdateOptions into one dictionary"""
        return {
            'sql_clause': self.clause or SQLClause(None, None),
            **self.update_options,
            **(options or {}),
            **overrides
        }

    # Cursor Handlers

    def search_cursor(self, *field_names: FieldName,
                      search_options: SearchOptions | None = None,
                      **overrides: Unpack[SearchOptions]) -> SearchCursor:
        """Get a `SearchCursor` for the `Table` or `FeatureClass`
        Supplied search options are resolved by updating the base `Table` or `FeatureClass` Search options in this order:

        `**overrides['kwarg'] -> search_options['kwarg'] -> self.search_options['kwarg']`

        This is implemented using unpacking operations with the lowest importance option set being unpacked first

        `{**self.search_options, **(search_options or {}), **overrides}`

        With direct key word arguments (`**overrides`) shadowing all other supplied options. This allows a FeatureClass to
        be initialized using a base set of options, then a shared SearchOptions set to be applied in some contexts,
        then a direct keyword override to be supplied while never mutating the base options of the FeatureClass.

        Args:
            field_names (str | Iterable[str]): The column names to include from the `Table` or `FeatureClass`
            search_options (SearchOptions|None): A `SeachOptions` instance that will be used to shadow
                `search_options` set on the `Table` or `FeatureClass`
            **overrides ( Unpack[SeachOptions] ): Additional keyword arguments for the cursor that shadow
                both the `seach_options` variable and the `Table` or `FeatureClass` instance `SearchOptions`

        Returns:
            ( SearchCursor ): A `SearchCursor` for the `Table` or `FeatureClass` instance that has all supplied options
                resolved and applied

        Example:
            ```python
                >>> cleese_search = SearchOptions(where_clause="NAME = 'John Cleese'")
                >>> idle_search = SearchOptions(where_clause="NAME = 'Eric Idle'")
                >>> monty = Table or FeatureClass('<path>', search_options=cleese_search)
                >>> print(list(monty.search_cursor('NAME')))
                [('John Cleese',)]
                >>> print(list(monty.search_cursor('NAME', search_options=idle_search)))
                [('Eric Idle', )]
                >>> print(list(monty.search_cursor('NAME', search_options=idle_search)), where_clause="NAME = Graham Chapman")
                [('Graham Chapman', )]
            ```
        In this example, you can see that the keyword override is the most important. The fact that the other searches are
         created outside initialization allows you to store common queries in one place and update them for all cursors using
         them at the same time, while still allowing specific instances of a cursor to override those shared/stored defaults.
        """
        return SearchCursor(self.path, field_names, **self._resolve_search_options(search_options, overrides))

    def insert_cursor(self, *field_names: FieldName,
                      insert_options: InsertOptions | None = None,
                      **overrides: Unpack[InsertOptions]) -> InsertCursor:
        """See `Table.search_cursor` doc for general info. Operation of this method is identical but returns an `InsertCursor`"""
        if overrides.get('datum_transformation') is None:
            overrides.pop('datum_transformation', None)
        if insert_options and insert_options.get('datum_transformation') is None:
            insert_options.pop('datum_transformation', None)
        return InsertCursor(self.path, field_names, **self._resolve_insert_options(insert_options, overrides))

    def update_cursor(self, *field_names: FieldName,
                    update_options: UpdateOptions | None = None,
                    **overrides: Unpack[UpdateOptions]) -> UpdateCursor:
        """See `Table.search_cursor` doc for general info. Operation of this method is identical but returns an `UpdateCursor`"""
        if overrides.get('datum_transformation') is None:
            overrides.pop('datum_transformation', None)
        if update_options and update_options.get('datum_transformation') is None:
            update_options.pop('datum_transformation', None)
        return UpdateCursor(self.path, field_names, **self._resolve_update_options(update_options, overrides))

    # TODO, Fix this
    def row_updater(self, *field_names: FieldName,
                    strict: bool = False,
                    update_options: UpdateOptions | None = None,
                    **overrides: Unpack[UpdateOptions]) -> Generator[Schema, Schema | None]:
        """A Bi-Directional generator that yields rows and updates them with the sent value

        Note:
            This method will assume the full provided schema if there is one, so make sure you keep track of
            any applied field filters.

        Args:
            field_names (FieldName|str): The fields to include in the update operation (default: All)
            strict (bool): Raise a KeyError if an invalid fieldname is passed, otherwise drop invalid updates (default: False)
            update_options (UpdateOptions): Additional context to pass to the UpdateCursor as a dictionary
            **overrides (UpdateOptions): Additional context to pass to the UpdateCursor as keyword arguments

        Example:
            ```python
            >>> updater = fc.row_updater()
            >>> for row in updater:
            ...     if row['Name'] = 'No Name':
            ...         row['Name'] = None
            ...         updater.send(row)
            ```
        """
        with self.update_cursor(*(field_names or self.fields), update_options=update_options, **overrides) as cur:
            for row in self.as_dict(cur):
                upd = yield row
                if strict and (invalid := set(upd or {}) - set(row)):
                    raise KeyError(f'{invalid} fields not found in {self.name}')
                if upd is not None:
                    cur.updateRow([upd.get(f, row[f]) for f in cur.fields])

    @contextmanager
    def updater(self, *fields: FieldName, strict: bool = False):
        """A wrapper around `row_updater` that allows use as a context manager

        This simplifies the interaction with the `row_updater` method by allowing inline declaration
        of the generator. For most simple update operations, this manager should work well.

        Args:
            fields (FieldName|str): The fields to include in the update operation (default: All)
            stict (bool): Raise a KeyError if an invalid fieldname is passed, otherwise drop invalid updates (default: False)

        Example:
            >>> with fc.editor, fc.updater() as upd:
            ...     for row in upd:
            ...         row['Name'] = 'Dave'
            ...         upd.send(row)
        """
        try:
            yield self.row_updater(*(fields or self.fields), strict=strict)
        finally:
            pass

    # Localize as_dict for internal typing of _Schema var
    def as_dict(self, cursor: SearchCursor | UpdateCursor) -> Iterator[Schema]:
        yield from as_dict(cursor)  # pyright: ignore[reportReturnType]

    if TYPE_CHECKING:
        GroupIter = Iterator[tuple[Any, ...] | Any]
        GroupIdent = tuple[Any, ...] | Any

    def group_by(self, group_fields: Sequence[FieldName] | FieldName, return_fields: Sequence[FieldName] | FieldName = '*') -> Iterator[tuple[GroupIdent, GroupIter]]:
        """Group features by matching field values and yield full records in groups

        Args:
            group_fields (FieldOpt): The fields to group the data by
            return_fields (FieldOpt): The fields to include in the output record (`'*'` means all and is default)
        Yields:
            ( Iterator[tuple[tuple[FieldName, ...], Iterator[tuple[Any, ...] | Any]]] ): A nested iterator of groups and then rows

        Example:
            ```python
            >>> # With a field group, you will be able to unpack the tuple
            >>> for group, rows in fc.group_by(['GroupField1', 'GroupField2'], ['ValueField1', 'ValueField2', ...]):
            ...     print(group)
            ...     for v1, v2 in rows:
            ...        if v1 > 10:
            ...            print(v2)
            (GroupValue1A, GroupValue1B)
            valueA
            valueB
            ...
            >>> # With a single field, you will have direct access to the field values
            >>> for group, district_populations in fc.group_by(['City', 'State'], 'Population'):
            >>>         print(f"{group}: {sum(district_populations)}")
            (New York, NY): 8260000
            (Boston, MA): 4941632
            ...
            ```
        """

        # Parameter Validations
        if isinstance(group_fields, str):
            group_fields = (group_fields,)
        if return_fields == '*':
            return_fields = self.fields
        if isinstance(return_fields, str):
            return_fields = (return_fields,)
        if len(group_fields) < 1 or len(return_fields) < 1:
            raise ValueError("Group Fields and Return Fields must be populated")

        group_fields = list(group_fields)
        return_fields = list(return_fields)
        all_fields = group_fields + return_fields
        for group in self.distinct(group_fields):
            group_key = dict(zip(group_fields, group, strict=False))
            where_clause = " AND ".join(f"{field} = {norm(value)}" for field, value in group_key.items())
            if '@' not in where_clause:  # Handle valid clause (no tokens)
                with self.search_cursor(*return_fields, where_clause=where_clause) as group_cur:
                    yield (extract_singleton(group), (extract_singleton(row) for row in group_cur))
            else:  # Handle token being passed by iterating a cursor and checking values directly
                for row in filter(lambda row: all(row[k] == group_key[k] for k in group_key), self[set(all_fields)]):
                    yield (extract_singleton(group), (row.pop(k) for k in return_fields))  # type: ignore (TypedDict Generic causes issues)

    def distinct(self, distinct_fields: Iterable[FieldName] | FieldName) -> Iterator[tuple[Any, ...]]:
        """Yield rows of distinct values

        Args:
            distinct_fields (FieldOpt): The field or fields to find distinct values for.
                Choosing multiple fields will find all distinct instances of those field combinations

        Yields:
            ( tuple[Any, ...] ): A tuple containing the distinct values (single fields will yield `(value, )` tuples)
        """
        clause = SQLClause(prefix=f'DISTINCT {format_query_list(distinct_fields)}', postfix=None)
        try:
            yield from (value for value in self.search_cursor(*distinct_fields, sql_clause=clause))
        except RuntimeError:  # Fallback when DISTINCT is not available or fails with Token input
            yield from sorted(set(self.get_tuples(distinct_fields)))

    def get_records(self, field_names: Iterable[FieldName] | FieldName, **options: Unpack[SearchOptions]) -> Iterator[Schema]:
        """Generate row dicts with in the form `{field: value, ...}` for each row in the cursor

        Args:
            field_names (str | Iterable[str]): The columns to iterate
            **options (Unpack[SearchOptions]): Additional options to pass on to the cursor

        Yields:
            ( dict[str, Any] ): A mapping of fieldnames to field values for each row
        """
        with self.search_cursor(*field_names, **options) as cur:
            yield from self.as_dict(cur)

    def get_tuples(self, field_names: Iterable[FieldName] | FieldName, **options: Unpack[SearchOptions]) -> Iterator[tuple[Any, ...]]:
        """Generate tuple rows in the for (val1, val2, ...) for each row in the cursor

        Args:
            field_names (str | Iterable[str]): The columns to iterate
            **options (SearchOptions): Additional parameters to pass to the SearchCursor
        """
        with self.search_cursor(*field_names, **options) as cur:
            yield from cur

    def insert_record(self, record: Schema | dict[str, Any], ignore_errors: bool = False) -> int | None:
        """Insert a single record into the table

        Args:
            record: A dictionary of fieldname -> value records to insert
            ignore_errors: Skip malformed records

        Returns:
            int | None: OID of the inserted record or `None` if the record is malformed or empty

        Raises:
            ValueError: `ignore_errors` is `False` and a malformed record is encountered
        """
        if (missing_fields := set(record.keys()).difference(self.fields)) or not record:
            if not record or ignore_errors:
                return None
            else:
                raise ValueError(f'{missing_fields} not in {self.fields}')
        with self.insert_cursor(*record.keys()) as cur:
            try:
                return cur.insertRow(list(record.values()))
            except Exception as e:
                if not ignore_errors:
                    raise ValueError(f'Malformed Row: {record}') from e

    def insert_records(self, records: Iterable[Schema | dict[str, Any]], ignore_errors: bool = False) -> Iterator[int]:
        """Provide an iterable of records to insert
        Args:
            records (Iterable[RowRecord]): The sequence of records to insert
            ignore_errors (bool): Ignore per-row errors and continue. Otherwise raise KeyError (default: True)

        Returns:
            ( Iterator[int] ): Returns the OIDs of the newly inserted rows

        Raises:
            ( KeyError ): If the records have varying keys or the keys are not in the Table or FeatureClass

        Example:
            ```python
            >>> new_rows = [
            ...    {'first': 'John', 'last': 'Cleese', 'year': 1939},
            ...    {'first': 'Michael', 'last': 'Palin', 'year': 1943}
            ... ]
            >>> print(fc.insert_rows(new_rows))
            (2,3)

            >>> # Insert all shapes from fc into fc2
            >>> fc2.insert_rows(fc.get_records(['first', 'last', 'year']))
            (1,2)
            ```
        """
        yield from filter(None, (self.insert_record(record, ignore_errors=ignore_errors) for record in records))

    def delete_identical(self, field_names: Iterable[FieldName] | FieldName) -> dict[int, int]:
        """Delete all records that have matching field values

        Args:
            field_names (Sequence[FieldName] | FieldName): The fields used to define an identical feature

        Returns:
            (dict[int, int]): A dictionary of count of identical features deleted per feature

        Note:
            Insertion order takes precidence unless the Table or FeatureClass is ordered. The first feature found
            by the cursor will be maintained and all subsequent matches will be removed
        """
        # All
        if isinstance(field_names, str):
            field_names = [field_names]

        unique: dict[int, tuple[Any]] = {}
        deleted: dict[int, int] = {}
        with self.update_cursor('OID@', *field_names) as cur:
            for row in cur:
                oid: int = row[0]
                row = tuple(row[1:])
                for match_id, match_row in unique.items():
                    if all(a == b for a, b in zip(row, match_row, strict=False)):
                        match = match_id
                        break
                else:
                    match = False

                if not match:
                    unique[oid] = row

                else:
                    deleted.setdefault(match, 0)
                    deleted[match] += 1
                    cur.deleteRow()
        return deleted

    def filter(self, func: FilterFunc[Schema], invert: bool = False) -> Iterator[Schema]:
        """Apply a function filter to rows in the Table or FeatureClass

        Args:
            func (Callable[[dict[str, Any]], bool]): A callable that takes a
                row dictionary and returns True or False
            invert (bool): Invert the function. Only yield rows that return `False`

        Yields:
            ( dict[str, Any] ): Rows in the Table or FeatureClass that match the filter (or inverted filter)

        Example:
            ```python
            >>> def area_filter(row: dict) -> bool:
            >>>     return row['Area'] >= 10

            >>> for row in fc:
            >>>     print(row['Area'])
            1
            2
            10
            <etc>

            >>> for row in fc.filter(area_filter):
            >>>     print(row['Area'])
            10
            11
            90
            <etc>
            ```

        """
        if hasattr(func, 'fields'):  # Allow decorated filters for faster iteration (see `filter_fields`)
            with self.fields_as(*getattr(func, 'fields', self.fields)):
                yield from (row for row in self if func(row) == (not invert))
        else:
            yield from (row for row in self if func(row) == (not invert))

    # Data Operations

    def delete(self) -> None:
        """Delete the object permanently using arcpy.management.Delete

        Note: After calling this method, the current FeatureClass object becomes unbound so `del` is called on `self`
        """
        Delete(self.path)
        del self

    def copy_to(self, workspace: str, options: bool = True) -> Self:
        """Copy this `Table` or `FeatureClass` to a new workspace

        Args:
            workspace (str): The path to the workspace
            options (bool): Copy the cursor options to the new `Table` or `FeatureClass` (default: `True`)

        Returns:
            (Table or FeatureClass): A `Table` or `FeatureClass` instance of the copied features

        Example:
            ```python
            >>> new_fc = fc.copy('workspace2')
            >>> new_fc == fc
            False
            ```
        """
        # name = Path(self.path).relative_to(Path(self.workspace))
        if Exists(copy_fc := Path(workspace) / self.name):
            raise ValueError(f'{self.name} already exists in {workspace}!')
        CopyFeatures(self.path, str(copy_fc))
        fc = self.__class__(str(copy_fc))
        if options:
            fc.search_options = self.search_options
            fc.update_options = self.update_options
            fc.insert_options = self.insert_options
            fc.clause = self.clause
        return fc

    def _exists(self) -> bool:
        """Check if the Table or FeatureClass actually exists (check for deletion or initialization with bad path)"""
        return Exists(str(self))

    def is_empty(self) -> bool:
        """Check if a Table/FeatureClass is empty"""
        for _ in self:
            return False
        else:
            return True

    def has_field(self, fieldname: str) -> bool:
        """Check if the field exists in the featureclass or is a valid Token (@[TOKEN])"""
        return fieldname in self.fields or fieldname in self.Tokens

    def add_field(self, fieldname: str, field: Field | None = None, **options: Unpack[Field]) -> None:
        """Add a new field to a Table or FeatureClass, if no type is provided, deafault of `VARCHAR(255)` is used

        Args:
            fieldname (str): The name of the new field (must not start with a number and be alphanum or underscored)
            field (Field): A Field object that contains the desired field properties
            **options (**Field): Allow passing keyword arguments for field directly (Overrides field arg)

        Example:
            ```python
            >>> new_field = Field(
            ...     field_alias='Abbreviated Month',
            ...     field_type='TEXT',
            ...     field_length='3',
            ...     field_domain='Months_ABBR',
            ... )

            >>> print(fc.fields)
            ['OID@', 'SHAPE@', 'name', 'year']

            >>> fc['month'] = new_field
            >>> fc2['month'] = new_field # Can re-use a field definition
            >>> print(fc.fields)
            ['OID@', 'SHAPE@', 'name', 'year', 'month']
            ```
        """
        if self.has_field(fieldname):
            raise ValueError(f'{self.name} already has a field called {fieldname}!')

        # Use provided field or default to 'TEXT' and override with kwargs
        field = {**(field or Field(field_type='TEXT')), **options}

        # Handle malformed Field arg
        field['field_type'] = field.get('field_type', 'TEXT')

        option_kwargs = set(Field.__optional_keys__) | set(Field.__required_keys__)
        provided = set(field.keys())

        if not provided <= option_kwargs:
            raise ValueError(f"Unknown Field properties provided: {provided - option_kwargs}")

        if not valid_field(fieldname):
            raise ValueError(
                f"{fieldname} is invalid, fieldnames must not start with a number "
                "and must only contain alphanumeric characters and underscores"
            )

        default = field.pop('field_default') if 'field_default' in field else None
        with EnvManager(workspace=self.workspace):
            AddField(self.path, fieldname, **field)  # type: ignore (field_default is popped for alteration)
            self._fields = None
            if default is not None:
                AssignDefaultToField(self.path, fieldname, default_value=default)

    def add_fields(self, fields: dict[str, Field]) -> None:
        """Provide a mapping of fieldnames to Fields

        Args:
            fields (dict[str, Field]): A mapping of fieldnames to Field objects

        Example:
            ```python
            >>> fields = {'f1': Field(...), 'f2': Field(...)}
            >>> fc.add_fields(fields)
            >>> fc.fields
            ['OID@', 'SHAPE@', 'f1', 'f2']
            ```
        """
        for fieldname, field in fields.items():
            self.add_field(fieldname, field)

    def delete_field(self, fieldname: str) -> None:
        """Delete a field from a Table or FeatureClass

        Args:
            fieldname (str): The name of the field to delete/drop

        Example:
            ```python
            >>> print(fc.fields)
            ['OID@', 'SHAPE@', 'name', 'year', 'month']
            >>> del fc['month']
            >>> print(fc.fields)
            ['OID@', 'SHAPE@', 'name', 'year']
            >>> fc.delete_field('year')
            >>> print(fc.fields)
            ['OID@', 'SHAPE@', 'name']
            ```
        """
        if fieldname in self.Tokens:
            raise ValueError(f"{fieldname} is a Token and cannot be deleted!")
        if not self.has_field(fieldname):
            raise ValueError(f"{fieldname} does not exist in {self.name}")
        with EnvManager(workspace=self.workspace):
            DeleteField(self.path, fieldname)
            self._fields = None  # Defer new field check to next access

    def delete_fields(self, fieldnames: Iterable[FieldName]) -> None:
        for fname in fieldnames:
            self.delete_field(fname)

    def clear(self) -> None:
        """Clear all records from the table"""
        with self.update_cursor(self.oid_field_name) as cur:
            for _ in cur:
                cur.deleteRow()

    def delete_where(self, clause: WhereClause | str) -> None:
        """Delete all records that match the provided where clause

        Args:
            clause (WhereClause|str): The SQL query that determines the records that will be deleted
        """
        with self.where(clause):
            self.clear()

    def add_globalids(self) -> None:
        if 'GlobalID' in self.fields:
            # Already have GlobalID field
            return
        else:
            AddGlobalIDs(str(self.path))

    # Magic Methods

    def __bool__(self) -> Literal[True]:
        # Override __bool__ to prevent fallback to __len__
        return True

    _IndexableTypes = FieldName | set[FieldName] | list[FieldName] | tuple[FieldName, ...] | WhereClause | None

    @overload
    def __getitem__(self, field: tuple[FieldName, ...]) -> Iterator[tuple[Any, ...]]: ...
    @overload
    def __getitem__(self, field: list[FieldName]) -> Iterator[list[Any]]: ...
    @overload
    def __getitem__(self, field: set[FieldName]) -> Iterator[Schema]: ...
    @overload
    def __getitem__(self, field: FieldName) -> Iterator[Any]: ...
    @overload
    def __getitem__(self, field: FilterFunc[Schema]) -> Iterator[Schema]: ...
    @overload
    def __getitem__(self, field: WhereClause) -> Iterator[Schema]: ...
    @overload
    def __getitem__(self, field: None) -> Iterator[Schema]: ...

    def __getitem__(self, field: _IndexableTypes | FilterFunc[Schema]) -> Iterator[Any]:
        """Handle all defined overloads using pattern matching syntax

        Args:
            field (str): Yield values in the specified column (values only)
            field (list[str]): Yield lists of values for requested columns (requested fields)
            field (tuple[str]): Yield tuples of values for requested columns (requested fields)
            field (set[str]): Yield dictionaries of values for requested columns (requested fields)
            field (FilterFunc): Yield rows that match function (all fields)
            field (WhereClause): Yield rows that match clause (all fields)
            field (None): Allow passing a null filter, same as `iter(table)`

        Example:
            ```python
            >>> # Single Field
            >>> print(list(fc['field']))
            [val1, val2, val3, ...]

            >>> # Field Tuple
            >>> print(list(fc[('field1', 'field2')]))
            [(val1, val2), (val1, val2), ...]

            >>> # Field List
            >>> print(list(fc[['field1', 'field2']]))
            [[val1, val2], [val1, val2], ...]

            >>> # Field Set (Row mapping limited to only requested fields)
            >>> print(list(fc[{'field1', 'field2'}]))
            [{'field1': val1, 'field2': val2}, {'field1': val1, 'field2': val2}, ...]

            >>> # Last two options always return all fields in a mapping
            >>> # Filter Function (passed to Table.filter())
            >>> print(list(fc[lambda r: r['field1'] == target]))
            [{'field1': val1, 'field2': val2, ...}, {'field1': val1, 'field2': val2, ...}, ...]

            >>> # Where Clause (Use where() helper function or a WhereClause object)
            >>> print(list(fc[where('field1 = target')]))
            [{'field1': val1, 'field2': val2, ...}, {'field1': val1, 'field2': val2, ...}, ...]

            >>> # None (Empty Iterator)
            >>> print(list(fc[None]))

            ```
        """
        match field:
            # Field Requests
            case str():
                with self.search_cursor(field) as cur:
                    yield from (val for val, in cur)
            case tuple():
                with self.search_cursor(*field) as cur:
                    yield from (row for row in cur)
            case list():
                with self.search_cursor(*field) as cur:
                    yield from (list(row) for row in cur)
            case set():
                with self.search_cursor(*field) as cur:
                    yield from (row for row in self.as_dict(cur))
            case None:
                yield from self

            # Conditional Requests
            case wc if isinstance(wc, WhereClause):
                if self.all_fields and not wc.validate(self.all_fields):
                    raise KeyError(f'Invalid Where Clause: {wc}, fields not found in {self.name}')
                with self.search_cursor(*self.fields, where_clause=wc.where_clause) as cur:
                    yield from (row for row in self.as_dict(cur))
            case func if callable(func):
                yield from (row for row in self.filter(func))
            case _:
                raise KeyError(
                    f"Invalid option: `{field}` "
                    "Must be a WhereClause, filter functon, field, set of fields, list of fields, or tuple of fields"
                )

    @overload
    def get(self, field: tuple[FieldName, ...], default: _T) -> Iterator[tuple[Any, ...]] | _T: ...
    @overload
    def get(self, field: list[FieldName], default: _T) -> Iterator[list[Any]] | _T: ...
    @overload
    def get(self, field: set[FieldName], default: _T) -> Iterator[Schema] | _T: ...
    @overload
    def get(self, field: FieldName, default: _T) -> Iterator[Any] | _T: ...
    @overload
    def get(self, field: FilterFunc[Schema], default: _T) -> Iterator[Schema] | _T: ...
    @overload
    def get(self, field: WhereClause, default: _T) -> Iterator[Schema] | _T: ...
    @overload
    def get(self, field: None, default: _T) -> Iterator[Schema] | _T: ...

    def get(self, field: _IndexableTypes | FilterFunc[Schema], default: _T = None) -> Iterator[Any] | _T:
        """Allow accessing the implemented indexes defined by `__getitem__` with a default shielding a raised `KeyError`

        Args:
            field (_Indexable_Types): The index to check (see `__getitem__` implementations)
            default (_T): A default to return when the indexing raises a `KeyError` or cursor field `RuntimeError` (default: None)

        Example:
            ```python
            >>> for name, age in fc[('Name', 'Age')]:
            >>>     print(name, age)
            ...
            KeyError "Name"
            ...

            >>> for name, age in fc.get(('Name', 'Age'), [])
            ```
        """
        try:
            return self[field]
        except (KeyError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and 'Cannot find field' not in str(e):
                raise  # Raise any non field related RuntimeErrors
            return default

    def __contains__(self, field: str) -> bool:
        """Implementation of contains that checks for a field existing in the `FeatureClass`
        """
        return field.lower() in map(str.lower, self.fields)

    def __iter__(self) -> Iterator[Schema]:
        """Iterate all rows in the Table or FeatureClass yielding mappings of field name to field value

        Note:
            It was decided to yield mappings because without specifying fields, it is up to the user
            to deal with the data as they see fit. Yielding tuples in an order that's not defined by
            the user would be confusing, so a mapping makes it clear exactly what they're accessing

        Note:
            When a single field is specified using the `fields_as` context, values will be yielded
        """
        with self.search_cursor(*self.fields) as cur:
            if len(self.fields) == 1:
                yield from (row for row, in cur)
            else:
                yield from self.as_dict(cur)

    def __len__(self) -> int:
        """Iterate all rows and count them. Only count with `self.search_options` queries.

        Note:
            The `__format__('len')` spec calls this function. So `len(fc)` and `f'{fc:len}'` are the same,
             with the caveat that the format spec option returns a string

        Warning:
            This operation will traverse the whole dataset when called! You should not use it in loops:
            ```python
            # Bad
            for i, _ in enumerate(fc):
                print(f'{i}/{len(fc)}')

            # Good
            count = len(fc)
            for i, _ in enumerate(fc):
                print(f'{i}/{count}')
            ```
        """
        # return sum(1 for _ in self['OID@'])
        return sum(1 for _ in self.search_cursor('OID@'))

    def __repr__(self) -> str:
        """Provide a constructor string e.g. `Table or FeatureClass[Polygon]('path')`"""
        return f"{type(self).__name__}({self})"

    def __str__(self) -> str:
        """Return the `Table` or `FeatureClass` path for use with other arcpy methods"""
        return self.path if self.is_web else self.__fspath__()

    def __eq__(self, other: Any) -> bool:
        """Determine if the datasource of two featureclass objects is the same"""
        return isinstance(other, self.__class__) and self.__fspath__() == other.__fspath__()

    def __format__(self, format_spec: str) -> str:
        """Implement format specs for string formatting a featureclass.

        Warning:
            The `{fc:len}` spec should only be used when needed. This spec will call `__len__` when
             used and will traverse the entire Table or FeatureClass with applied SearchOptions each time it is
             called. See: `__len__` doc for info on better ways to track counts in loops.

        Args:
            format_spec:  One of the options listed below (the `|` symbol is used to seperate aliases)

        Other Parameters:
            path|pth (str): Table or FeatureClass path
            len|length (str): Table or FeatureClass length (with applied SearchQuery)
            layer|lyr (str): Linked Table or FeatureClass layer if applicable (else `'None'`)
            shape|shp (str): Table or FeatureClass shape type
            units|unt (str): Table or FeatureClass linear unit name
            wkid|code (str): Table or FeatureClass WKID
            name|nm (str): Table or FeatureClass name
            fields|fld (str): Table or FeatureClass fields (comma seperated)

        Example:
            ```python
            >>> f'{fc:wkid}'
            '2236'
            >>> f'{fc:path}'
            'C:\\<FeaturePath>'
            >>> f'{fc:len}'
            '101'
            >>> f'{fc:shape}'
            'Polygon'
            ```
        """
        match format_spec:
            case 'path' | 'pth':
                return self.path
            case 'len' | 'length':
                return str(len(self))
            case 'layer' | 'lyr':
                return self.layer.longName if self.layer else 'None'
            case 'name' | 'nm':
                return self.name
            case 'fields' | 'flds':
                return ','.join(self.fields)
            case _:
                return str(self)

    def __fspath__(self) -> str:
        if self.is_web:
            raise AttributeError(f'{self} is a web layer and has no filesystem path representation')
        return str(Path(self.path).resolve())

    def __hash__(self) -> int:
        return hash(str(self))

    # Handle Fields

    def __delitem__(self, fieldname: str) -> None:
        self.delete_field(fieldname)

    def __setitem__(self, fieldname: str, field: Field) -> None:
        if fieldname in self.fields:
            raise ValueError(f'{fieldname} already exists in {self.name}')
        if not set(field.keys()).issubset([*Field.__optional_keys__, *Field.__required_keys__]):
            raise ValueError('Provided Field options are invalid, see `Field` from arcpie.cursor or arcpy for valid keys')
        self.add_field(fieldname, **field)

    # Context Managers

    @contextmanager
    def fields_as(self, *fields: FieldName):
        """Override the default fields for the Table or FeatureClass so all non-explicit Iterators will
        only yield these fields (e.g. `for row in fc: ...`)

        Args:
            *fields (FieldName): Varargs of the fieldnames to limit all unspecified Iterators to

        Example:
            ```python
            >>> with fc.fields_as('OID@', 'NAME'):
            ...     for row in fc:
            ...         print(row)
            {'OID@': 1, 'NAME': 'John'}
            {'OID@': 2, 'NAME': 'Michael'}
            ...
            >>> for row in fc:
            ...     print(row)
            {'OID@': 1, 'NAME': 'John', 'AGE': 75, 'ADDRESS': 123 Silly Walk}
            {'OID@': 2, 'NAME': 'Michael', 'AGE': 70, 'ADDRESS': 42 Dead Parrot Blvd}
            ...
            ```
        """
        # Allow passing a single field as a string `fc.fields_as('OID@')` to maintain
        # The call format of *Cursor objects
        orig_fields = self.fields
        self._fields = tuple(fields)
        try:
            yield self
        finally:
            self._fields = orig_fields

    @contextmanager
    def options(self,
                *,
                strict: bool = False,
                search_options: SearchOptions | None = None,
                update_options: UpdateOptions | None = None,
                insert_options: InsertOptions | None = None,
                clause: SQLClause | None = None):
        """Enter a context block where the supplied options replace the stored options for the `Table` or `FeatureClass`

        Args:
            strict (bool): If this is set to `True` the `Table` or `FeatureClass` will not fallback on existing options
                when set to `False`, provided options override existing options (default: `False`)
            search_options (SearchOptions): Contextual search overrides
            update_options (UpdateOptions): Contextual update overrides
            insert_options (InsertOptions): Contextual insert overrides
            clause (SQLClause): Contextual `sql_clause` override
        """
        src_ops = self.search_options
        upd_ops = self.update_options
        ins_ops = self.insert_options
        clause = self.clause
        try:
            self._search_options = (
                self._resolve_search_options(src_ops, search_options or {})
                if not strict
                else search_options or SearchOptions()
            )
            self._update_options = (
                self._resolve_update_options(upd_ops, update_options or {})
                if not strict
                else insert_options or UpdateOptions()
            )
            self._insert_options = (
                self._resolve_insert_options(ins_ops, insert_options or {})
                if not strict
                else insert_options or InsertOptions()
            )
            self._clause = (
                clause or clause
                if not strict
                else SQLClause(None, None)
            )
            yield self

        finally:
            self._search_options = src_ops
            self._update_options = upd_ops
            self.insert_options = ins_ops
            self._clause = clause

    @contextmanager
    def where(self, where_clause: WhereClause | str, *, join: bool = False):
        """Apply a where clause to a Table or FeatureClass in a context

        Args:
            where_clause (WhereClause|str): The where clause to apply to the Table or FeatureClass
            join: If Table/FeatureClass already has a query, join the `where_clause` to it (default: `False`).

        Example:
            ```python
            >>> with fc.where("first = 'John'") as f:
            ...     for f in fc:
            ...         print(f)
            {'first': 'John', 'last': 'Cleese', 'year': 1939}

            >>> with fc.where('year > 1939'):
            ...     print(len(fc))
            5
            ... print(len(fc))
            6
            ```

        Note:
            This method of filtering a Table or FeatureClass will always be more performant than using the
             `.filter` method. If you can achieve the filtering you want with a where clause, do it.
        """
        if join and (wc := self.search_options.get('where_clause')):
            where_clause = f'({wc}) AND ({where_clause})'
        with self.options(
            search_options=SearchOptions(where_clause=str(where_clause)),
            update_options=UpdateOptions(where_clause=str(where_clause))):
            yield self

    # Mapping interfaces (These pass common `Layer` operations up to the Table or FeatureClass)
    def bind_to_layer(self, layer: LayerLike) -> None:
        """Update the provided layer's datasource to this Table or FeatureClass

        Args:
            layer (Layer): The layer to update connection properties for

        Raises: ValueError
        """
        # Use the wrapped Layer from arcpie.project so workspace can be inferred
        from .project.elements import Layer as _Layer  # noqa: PLC0415
        # Try to update datasource using updateConnectionProperties
        try:
            _Layer(layer).data_source = str(self)
        except Exception as e:
            raise ValueError(f'Unable to bind {self} to {layer}') from e

    def add_to_map(self, map: Map, pos: Literal['AUTO_ARRANGE', 'BOTTOM', 'TOP'] = 'AUTO_ARRANGE') -> None:
        """Add the featureclass to a map

        Note:
            If the Table or FeatureClass has a layer, the bound layer will be added to the map.
             Otherwise a default layer will be added. And the new layer will be bound to the Table or FeatureClass

        Args:
            map (Map): The map to add the featureclass to
        """
        if not self.layer:
            # Create a default layer, bind it, remove, and add back
            # with addLayer to match behavior with existing bound layer
            self.layer = map.addDataFromPath(self.path)  # type:ignore (Always Layer)
            map.removeLayer(self.layer)  # type:ignore (Incorrect Signature)
        map.addLayer(self.layer, pos)  # type:ignore

    def select(self, method: Literal['NEW', 'DIFFERENCE', 'INTERSECT', 'SYMDIFFERENCE', 'UNION'] = 'NEW') -> None:
        """If the Table or FeatureClass is bound to a layer, update the layer selection with the active SearchOptions

        Args:
            method: The method to use to apply the selection\n
                `DIFFERENCE`: Selects the features that are not in the current selection but are in the Table or FeatureClass.\n
                `INTERSECT`: Selects the features that are in the current selection and the Table or FeatureClass.\n
                `NEW`: Creates a new feature selection from the Table or FeatureClass.\n
                `SYMDIFFERENCE`: Selects the features that are in the current selection or the Table or FeatureClass but not both.\n
                `UNION`: Selects all the features in both the current selection and those in Table or FeatureClass.\n

        Note:
            Selection changes require the project file to be saved to take effect.
        """
        if self.layer:
            selected = list(self['OID@'])
            self.layer.setSelectionSet(selected, method=method)
            selected = self.layer.getSelectionSet() or set()
            query = 'NO QUERY'
            try:  # Try to select the layer in the active map
                if len(selected) == 1:
                    query = f'{self.oid_field_name} = {next(iter(selected))}'
                elif len(selected) > 1:
                    query = f'{self.oid_field_name} IN ({format_query_list(selected)})'
                else:
                    return
                SelectLayerByAttribute(self.layer.longName, 'NEW_SELECTION', query)
                return
            except Exception:
                return

    def unselect(self) -> None:
        """If the Table or FeatureClass is bound to a layer, Remove layer selection

        Note:
            Selection changes require the project file to be saved to take effect.
        """
        if self.layer:
            self.layer.setSelectionSet(method='NEW')
            try:  # Try to unselect the layer in the active map
                SelectLayerByAttribute(self.layer.longName, 'CLEAR_SELECTION')
            except Exception:
                return

    # Schema export
    def get_schema(self,
                   *,
                   fallback_type: type = object,
                   docs: dict[str, str] | None = None,
                   include_shape_token: bool = True,
                   include_oid_token: bool = True,
                   default_doc: Callable[[Field], str] | Literal['nodoc'] | None = None
    ) -> str:
        """Get python code for the Table/FeatureClass schema

        Args:
            fallback_type: The default type annotation for any fields that aren't mapped properly
            docs: Optional docs to include for each field (e.g. `{'FieldName': 'field doc', ...}`)
            include_shape_token: Include a `SHAPE@` key with the FeatureClass shape type (no effect on Tables)
            include_oid_token: Include the `OID@` key
            default_doc: A function that takes a Field dictionary and retuens a formatted doc (default: `k: v\n\n...`)
        """
        # Deferred Import since yield_schema does an instance check on FeatureClass/Table
        from arcpie.schema.field import yield_schema  # noqa: PLC0415
        if default_doc is None:
            return '\n'.join(
                yield_schema(
                    self,
                    fallback_type=fallback_type,
                    docs=docs,
                    include_oid_token=include_oid_token,
                    include_shape_token=include_shape_token
                )
            )
        else:
            return '\n'.join(
                yield_schema(
                    self,
                    fallback_type=fallback_type,
                    docs=docs,
                    include_oid_token=include_oid_token,
                    include_shape_token=include_shape_token,
                    # Only override the default formatter if None is given
                    # if Literal 'nodoc' is supplied, use closure with empty string as doc func
                    default_doc=(lambda f: '') if default_doc == 'nodoc' else default_doc
                )
            )

    # Factory Constructors
    @classmethod
    def from_table(cls, table: TableLike,
                   *,
                   ignore_selection: bool = False,
                   ignore_def_query: bool = False,) -> Table[Schema]:
        """See `from_layer` for documentation, this is an alternative constructor that builds from a mp.Table object"""
        return Table.from_layer(table, ignore_selection=ignore_selection, ignore_def_query=ignore_def_query)  # type: ignore (this won't break the interface)

    @classmethod
    def from_layer(cls, layer: LayerLike,
                   *,
                   ignore_selection: bool = False,
                   ignore_def_query: bool = False,) -> Table[Schema]:
        """Build a Table or FeatureClass object from a layer applying the layer's current selection to the stored cursors

        Args:
            layer (Layer): The layer to convert to a Table or FeatureClass
            ignore_selection (bool): Ignore the layer selection (default: False)
            ignore_def_query (bool): Ignore the layer definition query (default: False)
        Returns:
            ( Table or FeatureClass ): The Table or FeatureClass object with the layer query applied
        """
        layer = cast(Layer, getattr(layer, 'elem', layer))
        try:
            source = layer.dataSource
            if source.startswith('http'):
                fc = cls(source)
            else:
                fc = cls(Path(layer.dataSource).resolve())
            fc._layer = layer
        except Exception:
            cim_def = layer.getDefinition('V3')
            if not hasattr(cim_def, 'featureTable'):
                raise
            conn: object = cast(object, cim_def.featureTable.dataConnection)  # type: ignore
            f_ds = getattr(conn, 'featureDataset', '')
            f_name = getattr(conn, 'dataset', '')
            db = getattr(conn, 'workspaceConnectionString', '')
            if not f_name or not db.startswith('DATABASE='):
                raise
            dataSource = Path(db[9:]) / f_ds / f_name
            fc = cls(dataSource)
            fc._layer = layer

        try:
            selected_ids: set[int] | None = (
                layer.getSelectionSet() or None
                if not ignore_selection
                else None
            )
            definition_query: str | None = (
                layer.definitionQuery or None
                if not ignore_def_query
                else None
            )
            selection: str | None = (
                f"{fc.oid_field_name} IN ({format_query_list(selected_ids)})"
                if selected_ids
                else None
            )
        except (RuntimeError, AttributeError):
            selected_ids = None
            definition_query = None
            selection = None

        if (query_components := list(filter(None, [definition_query, selection]))):
            where_clause = ' AND '.join(query_components)
            fc.search_options = SearchOptions(where_clause=where_clause)
            fc.update_options = UpdateOptions(where_clause=where_clause)

        return fc

    def copy(self) -> Table[Schema]:
        """Create a new FeatureClass instance to prevent overriding a shared resource"""
        return Table[Schema](
            self._path,
            search_options=self.search_options.copy(),
            update_options=self.update_options.copy(),
            insert_options=self.insert_options.copy(),
            clause=self.clause
        )


class FeatureClass[GeoType: GeometryType = Geometry, Schema: Mapping[Any, Any] = dict[str, Any]](Table[Schema]):
    """A Wrapper for ArcGIS FeatureClass objects

    Example:
        ```python
        >>> # Initialize FeatureClass with Geometry Type
        >>> point_features = FeatureClass[PointGeometry]('<feature_class_path>')
        >>> # Create a buffer Iterator
        >>> buffers = (pt.buffer(10) for pt in point_features.shapes)
        ...
        >>> sr = SpatialReference(4206)
        >>> # Set a new spatial reference
        >>> with point_features.reference_as(sr):
        ...     # Consume the Iterator, but with the new reference
        ...     for buffer in buffers:
        ...        area = buffer.area
        ...        units = sr.linearUnitName
        ...        print(f"{area} Sq{units}")
        ```
    """

    Tokens = FeatureTokens

    def __init__(
            self, path: str | Path,
            *,
            search_options: SearchOptions | None = None,
            update_options: UpdateOptions | None = None,
            insert_options: InsertOptions | None = None,
            clause: SQLClause | None = None,
            where: str | None = None,
            shape_token: ShapeToken = 'SHAPE@'  # noqa: S107
        ) -> None:
        super().__init__(
            path=path,
            search_options=search_options, update_options=update_options, insert_options=insert_options,
            clause=clause, where=where
        )
        self._shape_token: ShapeToken = shape_token

    # rw Properties

    @property
    def shape_token(self) -> ShapeToken:
        """Set the default `SHAPE@??` token for iteration. Use `SHAPE@` for full shape (default: `SHAPE@`)"""
        return self._shape_token

    @shape_token.setter
    def shape_token(self, shape_token: ShapeToken) -> None:
        self._shape_token = shape_token

    # ro Properties

    @property
    def is_geographic(self) -> bool:
        """True if the features are in a Geographic coordinate system"""
        return self.spatial_reference.GCS == self.spatial_reference

    @property
    def is_currently_geographic(self) -> bool:
        """True if the features are CURRENTLY in a Geographic coordiante system (respects `reference_as`)"""
        return self.current_reference.GCS == self.current_reference

    @property
    def shape_type(self) -> type[GeoType]:
        for shape in self.shapes:
            return type(shape)
        else:
            # Fallback to describe if quick shape access fails (no features)
            s_type_name = self.describe.shapeType.lower()
            if s_type_name == 'polygon':
                s_type = Polygon
            elif s_type_name == 'polyline':
                s_type = Polyline
            elif s_type_name == 'point':
                s_type = PointGeometry
            elif s_type_name == 'multipoint':
                s_type = Multipoint
            elif s_type_name == 'multipatch':
                s_type = Multipatch
            else:
                s_type = Geometry
        return cast(type[GeoType], s_type)

    @property
    def describe(self) -> dt.FeatureClass:  # pyright: ignore[reportIncompatibleMethodOverride]
        """A describe object fort the FeatureClass"""
        return Describe(self.path)  # type: ignore

    @property
    def shape_field_name(self) -> str:
        """The name for the base shape field of the FeatureClass"""
        return self.describe.shapeFieldName

    @property
    def fields(self) -> tuple[FieldName | FeatureToken, ...]:
        """Tuple of all fieldnames in the FeatureClass with `OID@` and `SHAPE@` as first 2"""
        if self._fields:
            return self._fields
        exclude = (self.oid_field_name, self.shape_field_name)
        replace = ('OID@', self.shape_token)
        fields = ()
        with self.search_cursor('*') as c:
            fields = c.fields
        self._fields = replace + tuple(f for f in fields if f not in exclude)
        return self._fields

    @property
    def indexes(self) -> list[Index]:
        return ListIndexes(str(self))

    @property
    def shapes(self) -> Iterator[GeoType]:
        """An iterator of feature shapes"""
        yield from (shape for shape, in self.search_cursor('SHAPE@'))

    @property
    def spatial_reference(self) -> SpatialReference:
        """The SpatialReference object for the FeatureClass"""
        return self.describe.spatialReference

    @spatial_reference.setter
    def spatial_reference(self, ref: SpatialReference) -> None:
        """Set the SpatialReference (cursor override, not table level reprojection)"""
        if ref == self.current_reference:
            return

        self._search_options['spatial_reference'] = ref
        if trans := self.get_transformation(ref):
            self._search_options['datum_transformation'] = trans

    @property
    def shape_filter(self) -> GeometryType | Extent | None:
        return self._search_options.get('spatial_filter')

    @shape_filter.setter
    def shape_filter(self, filt: GeometryType | Extent | None) -> None:
        self._search_options['spatial_filter'] = filt
        self._update_options['spatial_filter'] = filt  # type: ignore

    @property
    def current_reference(self) -> SpatialReference:
        """The CURRENT SpatialReference object for the FeatureClass (using `reference_as` will update this value)"""
        cur_ref = self.search_options.get('spatial_reference')
        if cur_ref is None:
            # Default to WGS84
            cur_ref = SpatialReference(4326)
        elif isinstance(cur_ref, int):
            cur_ref = SpatialReference(cur_ref)
        elif isinstance(cur_ref, str):
            cur_ref = SpatialReference(text=cur_ref)
        return cur_ref or self.spatial_reference

    @property
    def units(self) -> str:
        """The unit name of the FeatureClass"""
        return self.spatial_reference.linearUnitName

    @property
    def extent(self) -> Extent:
        """Get the stored extent of the FeatureClass"""
        return self.describe.extent

    @property
    def shape_extent(self) -> Extent | None:
        """Get a new extent by finding the maximum extent of the current shapes.

        If no features, None is returned
        will respect the spatial reference applied in a context manager (inherit ref from shapes)
        """
        x_max = None
        x_min = None
        y_max = None
        y_min = None
        s_ref = None
        for s in self.shapes:
            if s_ref is None:
                s_ref = s.spatialReference
            x_max = max(s.extent.XMax, x_max or s.extent.XMax)
            x_min = min(s.extent.XMax, x_min or s.extent.XMin)
            y_max = max(s.extent.YMax, y_max or s.extent.YMax)
            y_min = min(s.extent.YMax, y_min or s.extent.YMin)
        if all([x_min, x_max, y_min, y_max]):
            return Extent(x_min, y_min, x_max, y_max, spatial_reference=s_ref)

    @property
    def py_types(self) -> dict[str, type]:
        """Get a mapping of the field types for the FeatureClass"""
        types = convert_dtypes(self.np_dtypes)
        if 'SHAPE@' in types and len(self) > 0:
            types['SHAPE@'] = type(next(self.shapes))
        return types
    # Data Operations

    @overload
    def footprint(self, buffer: float, pairwise: bool) -> Polygon | None: ...
    @overload
    def footprint(self, buffer: float, /) -> Polygon | None: ...
    @overload
    def footprint(self, buffer: None, pairwise: bool) -> GeoType | None: ...
    @overload
    def footprint(self, buffer: None, /) -> GeoType | None: ...
    @overload
    def footprint(self, *, pairwise: bool) -> GeoType | None: ...
    @overload
    def footprint(self, /) -> GeoType | None: ...

    def _footprint_pairwise(self, _feats: list[GeoType], buffer: float | None = None) -> GeoType | Polygon | None:
        unique = id(self)  # For any multiprocessing operations (out_fc is global)
        dissolve_layer = f'memory/_dissolve_{unique}'
        buffer_layer = f'memory/_buffer_{unique}'
        if Exists(dissolve_layer):
            Delete(dissolve_layer)
        if Exists(buffer_layer):
            Delete(buffer_layer)
        target = _feats if not buffer else PairwiseBuffer(
                in_features=_feats,
                out_feature_class=buffer_layer,
                buffer_distance_or_field=buffer,
                dissolve_option='NONE',
                dissolve_field=None,
                method='GEODESIC' if self.is_geographic else 'PLANAR',
                max_deviation=0,
            )[0]

        dissolved = PairwiseDissolve(
            in_features=target,
            out_feature_class=dissolve_layer,
            multi_part='MULTI_PART'
        )[0]
        footprint = next(FeatureClass(dissolved).shapes).projectAs(self.current_reference)
        if Exists(dissolve_layer):
            Delete(dissolve_layer)
        if Exists(buffer_layer):
            Delete(buffer_layer)
        return footprint or None  # type: ignore

    def footprint(self, buffer: float | None = None, pairwise: bool = True) -> GeoType | Polygon | None:
        """Merge all geometry in the featureclass using current SelectionOptions into a single geometry object to use
         as a spatial filter on other FeatureClasses

        Args:
            buffer: Optional buffer (in feature units, respects projection context) to buffer by (default: None)
            pairwise: Will use the PairwiseBuffer and PairwiseDissolve functions to generate the footprint (default: `True`)

        Returns:
            A merged Multi-Geometry of all feature geometries or `None` if no features in FeatureClass

        Note: If you have issues with footprint geometry, you can disable `pairwise` since that uses Pairwise functions.
            when `pairwise == False`, an iterative geometry union is done with a buffer applied to the result (this can be exponentially slower)
        """
        feats = list(self.shapes)
        count = len(feats)
        if count == 0:
            return None

        # Only use pairwise if the feature count is moderately large

        # NOTE: The cutoff for pairwise being faster depends on shape complexity
        # ~200 to 250 seems to be the sweetspot though. Direct merge is linear
        # while pairwise is logarithmic with a base time of ~100ms while Geometry.merge
        # is ~0.1ms per feature, but increases as the feature gains points
        if pairwise and count > 230:
            return self._footprint_pairwise(feats, buffer)

        def merge(acc: GeoType | Polygon, nxt: GeoType | Polygon) -> GeoType | Polygon:
            return acc.union(nxt)  # pyright: ignore[reportReturnType]

        # Consume the shape generator popping off the first shape and applying the buffer,
        # Then buffering each additional shape and merging it into the accumulator (starting with _first)
        footprint = reduce(merge, feats)
        if buffer:
            footprint = footprint.buffer(buffer)
        return footprint

    def recalculate_extent(self) -> None:
        """Recalculate the FeatureClass Extent"""
        RecalculateFeatureClassExtent(self.path, 'STORE_EXTENT')

    # Magic Methods

    @overload
    def __getitem__(self, field: tuple[FieldName, ...]) -> Iterator[tuple[Any, ...]]: ...
    @overload
    def __getitem__(self, field: list[FieldName]) -> Iterator[list[Any]]: ...
    @overload
    def __getitem__(self, field: set[FieldName]) -> Iterator[Schema]: ...
    @overload  # Overload 'SHAPE@' for special case before FieldName (which it is a subset of)
    def __getitem__(self, field: Literal['SHAPE@']) -> Iterator[GeoType]: ...
    @overload
    def __getitem__(self, field: FieldName) -> Iterator[Any]: ...
    @overload
    def __getitem__(self, field: FilterFunc[Schema]) -> Iterator[Schema]: ...
    @overload
    def __getitem__(self, field: WhereClause) -> Iterator[Schema]: ...
    @overload
    def __getitem__(self, field: None) -> Iterator[Schema]: ...
    @overload
    def __getitem__(self, field: GeometryType | Extent) -> Iterator[Schema]: ...

    def __getitem__(self, field: Table._IndexableTypes | FilterFunc[Schema] | Extent | GeometryType | Literal['SHAPE@']) -> Iterator[Any]:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Handle all defined overloads using pattern matching syntax

        Args:
            field (str): Yield values in the specified column (values only)
            field (list[str]): Yield lists of values for requested columns (requested fields)
            field (tuple[str]): Yield tuples of values for requested columns (requested fields)
            field (set[str]): Yield dictionaries of values for requested columns (requested fields)
            field (Geometry | Extent): Yield dictionaries of values for all features intersecting the specified shape
            field (FilterFunc): Yield rows that match function (all fields)
            field (WhereClause): Yield rows that match clause (all fields)
            field (None): Allow passing a null filter (same as `iter(feature_class)`)

        Example:
            ```python
            >>> # Single Field
            >>> print(list(fc['field']))
            [val1, val2, val3, ...]

            >>> # Field Tuple
            >>> print(list(fc[('field1', 'field2')]))
            [(val1, val2), (val1, val2), ...]

            >>> # Field List
            >>> print(list(fc[['field1', 'field2']]))
            [[val1, val2], [val1, val2], ...]

            >>> # Field Set (Row mapping limited to only requested fields)
            >>> print(list(fc[{'field1', 'field2'}]))
            [{'field1': val1, 'field2': val2}, {'field1': val1, 'field2': val2}, ...]

            >>> # Last two options always return all fields in a mapping
            >>> # Filter Function (passed to FeatureClass.filter())
            >>> print(list(fc[lambda r: r['field1'] == target]))
            [{'field1': val1, 'field2': val2, ...}, {'field1': val1, 'field2': val2, ...}, ...]

            >>> # Where Clause (Use where() helper function or a WhereClause object)
            >>> print(list(fc[where('field1 = target')]))
            [{'field1': val1, 'field2': val2, ...}, {'field1': val1, 'field2': val2, ...}, ...]

            >>> # Shape Filter (provide a shape to use as a spatial filter on the rows (inherit shape reference))
            >>> print(list(fc[shape]))
            [{'field1': val1, 'field2': val2, ...}, {'field1': val1, 'field2': val2, ...}, ...]

            >>> # None (Empty Iterator)
            >>> print(list(fc[None]))
            ```
        """
        match field:
            case 'SHAPE@':
                yield from self.shapes
            case shape if isinstance(shape, Extent | Geometry | Polygon | PointGeometry | Polyline | Multipoint | Multipatch):
                with self.spatial_filter(shape):
                    yield from self
            case field if isinstance(field, str | set | list | tuple | Callable | WhereClause | None):
                yield from super().__getitem__(field)
            case _:
                raise KeyError(f'{type(field)}: {field}')

    @overload
    def get(self, field: tuple[FieldName, ...], default: _T) -> Iterator[tuple[Any, ...]] | _T: ...
    @overload
    def get(self, field: list[FieldName], default: _T) -> Iterator[list[Any]] | _T: ...
    @overload
    def get(self, field: set[FieldName], default: _T) -> Iterator[Schema] | _T: ...
    @overload  # Overload 'SHAPE@' for special case before FieldName (which it is a subset of)
    def get(self, field: Literal['SHAPE@'], default: _T) -> Iterator[GeoType] | _T: ...
    @overload
    def get(self, field: FieldName, default: _T) -> Iterator[Any] | _T: ...
    @overload
    def get(self, field: FilterFunc[Schema], default: _T) -> Iterator[Schema] | _T: ...
    @overload
    def get(self, field: WhereClause, default: _T) -> Iterator[Schema] | _T: ...
    @overload
    def get(self, field: None, default: _T) -> Iterator[Schema] | _T: ...
    @overload
    def get(self, field: GeometryType | Extent, default: _T) -> Iterator[Schema] | _T: ...

    def get(self, field: Table._IndexableTypes | FilterFunc[Schema] | Extent | GeometryType | Literal['SHAPE@'], default: _T = None) -> Iterator[Any] | _T:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Allows safe indexing of a FeatureClass, see `Table.get` for more information"""
        try:
            return self[field]
        except (KeyError, RuntimeError) as e:
            if isinstance(e, RuntimeError) and 'Cannot find field' in str(e):
                raise
            return default

    def __format__(self, format_spec: str) -> str:
        match format_spec:
            case 'shape' | 'shp':
                return self.describe.shapeType
            case 'wkid' | 'code':
                return str(self.spatial_reference.factoryCode)
            case 'unit':
                return self.spatial_reference.linearUnitName
            case _:
                return super().__format__(format_spec)

    # Context Managers

    @contextmanager
    def reference_as(self, spatial_reference: SpatialReference):
        """Allows you to temporarily set a spatial reference on SearchCursor and UpdateCursor objects within a context block

        Args:
            spatial_reference (SpatialReference): The spatial reference to apply to the cursor objects

        Yields:
            (self): Mutated self with search and update options set to use the provided spatial reference

        Example:
            ```python
            >>> sr = arcpy.SpatialReference(26971)
            >>> fc = FeatureClass[Polygon]('<fc_path>')

            >>> orig_shapes = list(fc.shapes)

            >>> with fc.project_as(sr):
            ...     proj_shapes = list(fc.shapes)

            >>> print(orig_shapes[0].spatialReference)
            SpatialReference(4326)

            >>> print(proj_shapes[0].spatialReference)
            SpatialReference(26971)
            ```
        """
        with self.options(
            search_options=SearchOptions(spatial_reference=spatial_reference),
            update_options=UpdateOptions(spatial_reference=spatial_reference)):
            yield self

    @contextmanager
    def spatial_filter(self, spatial_filter: GeometryType | Extent | None, spatial_relationship: SpatialRelationship = 'INTERSECTS'):
        """Apply a spatial filter to the FeatureClass in a context

        Args:
            spatial_filter (Geometry | Extent): The geometry to use as a spatial filter (features will be projected to match its coordiate system)
            spatial_relationship (SpatialRelationship): The relationship to check for (default: `INTERSECTS`)

        Example:
            ```python
            >>> with fc.spatial_filter(boundary) as f:
            ...     print(len(fc))
            100
            >>> print(len(fc))
            50000
            ```

        Note:
            Same as with `where`, this method will be much faster than any manual `filter` you can apply using python.
             If you need to filter a FeatureClass by a spatial relationship, use this method, then do your expensive
             `filter` operation on the reduced dataset

            ```python
            >>> def expensive_filter(rec):
            >>>     ...
            >>> with fc.spatial_filter(boundary) as local:
            >>>     for row in fc.filter(expensive_filter):
            >>>         ...
            ```
        """
        with self.options(
            search_options=SearchOptions(
                spatial_filter=spatial_filter,
                spatial_relationship=spatial_relationship,
                spatial_reference=spatial_filter.spatialReference if spatial_filter else None)):
            yield self

    def get_transformation(self, to_ref: SpatialReference) -> str | None:
        """Get the name of the transformation to convert from feature reference to provided reference

        Args:
            to_ref (SpatialReference): The spatial reference to get a transformation for

        Returns:
            (str | None): The name of the first transformation or None if no transformation available
        """
        trans = ListTransformations(self.spatial_reference, to_ref, first_only=True)
        if not trans:
            return None
        return trans[0]

    # Factory Constructors

    @classmethod
    def from_layer(cls, layer: LayerLike,
                   *,
                   ignore_selection: bool = False,
                   ignore_def_query: bool = False,) -> FeatureClass[GeoType, Schema]:
        """Build a FeatureClass object from a layer applying the layer's current selection to the stored cursors

        Args:
            layer (Layer): The layer to convert to a FeatureClass
            ignore_selection (bool): Ignore the layer selection (default: False)
            ignore_def_query (bool): Ignore the layer definition query (default: False)
        Returns:
            ( FeatureClass ): The FeatureClass object with the layer query applied
        """
        layer = cast(Layer, getattr(layer, 'elem', layer))
        try:
            source = layer.dataSource
            if source.startswith('http'):
                fc = cls(source)
            else:
                fc = cls(Path(layer.dataSource).resolve())
            fc._layer = layer
        except Exception as e:
            cim_def = layer.getDefinition('V3')
            if not hasattr(cim_def, 'featureTable'):
                raise
            conn: object = cast(object, cim_def.featureTable.dataConnection)  # type: ignore
            f_ds = getattr(conn, 'featureDataset', '')
            f_name = getattr(conn, 'dataset', '')
            db = getattr(conn, 'workspaceConnectionString', '')
            if not f_name or not db.startswith('DATABASE='):
                raise e
            dataSource = Path(db[9:]) / f_ds / f_name
            fc = cls(dataSource)
            fc._layer = layer

        try:
            selected_ids: set[int] | None = (
                layer.getSelectionSet() or None
                if not ignore_selection
                else None
            )
            definition_query: str | None = (
                layer.definitionQuery or None
                if not ignore_def_query
                else None
            )
            selection: str | None = (
                f"{fc.oid_field_name} IN ({format_query_list(selected_ids)})"
                if selected_ids
                else None
            )
        except (RuntimeError, AttributeError):
            # Layer is technically invalid, but we want to allow
            # creation anyways (user can validate later with `exists`)
            definition_query = None
            selected_ids = None
            selection = None

        if (query_components := list(filter(None, [definition_query, selection]))):
            where_clause = ' AND '.join(query_components)
            fc.search_options = SearchOptions(where_clause=where_clause)
            fc.update_options = UpdateOptions(where_clause=where_clause)

        return fc

    def copy(self) -> FeatureClass[GeoType, Schema]:
        """Create a new FeatureClass instance to prevent overriding a shared resource"""
        return FeatureClass[GeoType, Schema](
            self._path,
            search_options=self.search_options.copy(),
            update_options=self.update_options.copy(),
            insert_options=self.insert_options.copy(),
            clause=self.clause,
            shape_token=self.shape_token,
        )

    def create_annotations(self, name: str, reference_scale: float,
                           *,
                           single_class: bool = False,
                           require_symbol: bool = False,
                           auto_create: bool = True,
                           auto_update: bool = True,
        ) -> FeatureClass:
        """Create an AnnotationClass for the Features (requires a linked Layer object)

        Args:
            name: The name of the annotation feature layer (can include a dataset, e.g. `dataset/anno_50`)
            reference_scale: The reference scale of the output annotation features
            single_class: Merge all annotations will be merged into one class
            require_symbol: Symbol must be selected from the symbol collection
            auto_create: Create a new annotation when a new feature is created
            auto_update: Update the annotation when the linked feature is modified

        Note:
            If the output Annotation Features already exist, the new annotations will be appended
        """
        if self.layer is None:
            raise ValueError(
                'Raw FeatureClasses cannot be used to create Annotations, '
                'requires a linked Layer'
            )
        return FeatureClass(
            AppendAnnotation(
                input_features=self.layer,
                output_featureclass=str(Path(self.path) / name),
                reference_scale=reference_scale,
                create_single_class='ONE_CLASS_ONLY' if single_class else 'CREATE_CLASSES',
                require_symbol_from_table='REQUIRE_SYMBOL' if require_symbol else 'NO_SYMBOL_REQUIRED',
                create_annotation_when_feature_added='AUTO_CREATE' if auto_create else 'NO_AUTO_CREATE',
                update_annotation_when_feature_modified='AUTO_UPDATE' if auto_update else 'NO_AUTO_UPDATE',
            )[0]
        )


class AttributeRuleManager:
    """Handler for interacting with AttributeRules on a FeatureClass or Table"""
    def __init__(self, parent: Table[Any] | FeatureClass) -> None:
        self._parent = parent

    @property
    def names(self) -> list[str]:
        return list(self.rules.keys())

    @property
    def parent(self) -> Table[Any] | FeatureClass:
        return self._parent

    @property
    def rules(self) -> dict[str, AttributeRule]:
        return {
            rule['name']: AttributeRule(rule)
            for rule in self._parent.da_describe['attributeRules']
        }

    def export_rules(self, out_dir: Path | str) -> Iterator[AttributeRule]:
        """Write attribute rules out to a structured directory

        Args:
            out_dir (Path|str): The target directory to dump all attribute rules and configs to

        Note:
            out_dir -> fc_name -> [rule_name.cfg, rule_name.js]
        """
        out_dir = Path(out_dir)
        for rule_name, rule in self.rules.items():
            rule_name = rule_name.replace('/', '-')  # Arc allows / in rulenames
            script: str = str(rule.pop('scriptExpression', ''))  # TypedDict has bugged pop typing
            out_file = out_dir / self._parent.name / rule_name
            out_file.parent.mkdir(exist_ok=True, parents=True)
            out_file.with_suffix('.js').write_text(script, encoding='utf-8')
            out_file.with_suffix('.cfg').write_text(json.dumps(rule, indent=2), encoding='utf-8')
            yield rule
        return

    def import_rules(self, src_dir: Path | str, *, strict: bool = False, disable: bool = False) -> Iterator[AttributeRule]:
        """Import attribute rules that were previously exported to the filesystem for editing

        Args:
            src_dir (Path|str): The directory that contains the `.cfg` and `.js` files for each rule
            strict (bool): Delete any attribute rules in the FeatureClass that do not have a matching file (default: False)
            disable (bool): Disable any attribute rules in the FeatureClass that do not have a matching file (default: False)

        Note:
            the `disable` option will be ignored if strict is not set
        """
        # Ensure that only the directory for the parent FC is accessed
        src_dir = Path(src_dir)
        if src_dir.stem != self.parent.name:
            src_dir = src_dir / self.parent.name

        old_rules = {k: v.copy() for k, v in self.rules.items()}
        imported_rule_names: set[str] = set()
        rule_config: AttributeRule = {'name': 'UNINITIALIZED'}  # type: ignore
        try:
            rule_orders: dict[str, int] = {}
            for cfg in src_dir.glob('*.cfg'):
                # Grab base config and attach script sidecar
                rule_config: AttributeRule = json.loads(cfg.read_text(encoding='utf-8'))
                rule_script = cfg.with_suffix('.js').read_text(encoding='utf-8')
                rule = rule_config.copy()
                rule['scriptExpression'] = rule_script

                # Let the __setitem__ logic handle the rule (alter/add)
                self[rule['name']] = rule
                imported_rule_names.add(rule['name'])

                # Store order for re-ordering later
                rule_orders[rule['name']] = rule['evaluationOrder']

            # Re-Order added rules if they don't match
            for rule_name, rule_order in sorted(rule_orders.items(), key=lambda i: i[1]):
                if rule_name not in self.rules:
                    continue
                if self.rules[rule_name]['evaluationOrder'] != rule_order:
                    self.alter_attribute_rule(name=rule_name, evaluation_order=rule_order)

            if strict and (to_remove := set(self.names).difference(imported_rule_names)):
                if disable:
                    self.disable_attribute_rule(*to_remove)
                else:
                    self.delete_attribute_rule(*to_remove)
            yield from (self[rule] for rule in rule_orders)

        except Exception as e:
            # Revert the import if an Exception is rasied
            for rule_name, rule in old_rules.items():
                if rule_name in imported_rule_names:
                    self[rule_name] = rule

            # Remove rules
            if (to_remove := set(old_rules).difference(self.names)):
                self.delete_attribute_rule(*to_remove)

            e.add_note(f"{rule_config['name']} failed to import")
            e.add_note(f'Config: {pformat(convert_rule(rule_config))}')
            e.add_note(f'Transaction reverted for {imported_rule_names} in {self.parent.name}')
            raise e  # Raise the Exception

    def sync(self, target: FeatureClass | Table) -> None:
        """Sync the rules in this FeatureClass/Table instance with those of another overwriting
         the current ruleset with the targeted ruleset

        Args:
            target (FeatureClass|Table): The target ruleset to overwrite the current rules with
        """
        # Use existing import functionality
        with TemporaryDirectory() as temp:
            target.attribute_rules.export_rules(temp)
            self.import_rules(temp)

    def add_attribute_rule(self, **rule: Unpack[AddRuleOpts]) -> None:

        # The AddAttributeRule function requires subtype codes to be converted to names
        # Since AlterAttributeRule does not accept subtypes
        subtypes: list[str] = []
        for subtype in rule.get('subtype', []):
            if int(subtype) in self.parent.subtypes:
                subtypes.append(self.parent.subtypes[int(subtype)]['Name'])
        if subtypes:
            rule['subtype'] = subtypes

        AddAttributeRule(self._parent.path, **rule)

    def alter_attribute_rule(self, evaluation_order: int | None = None, **rule: Unpack[AlterRuleOpts]) -> None:
        if evaluation_order:  # Handle reorder
            ReorderAttributeRule(self._parent.path, rule['name'], evaluation_order)
        if rule:
            AlterAttributeRule(self._parent.path, **rule)

    def delete_attribute_rule(self, *rule_name: str, delete_all: bool = False) -> None:
        """Delete provided attribute rules from the ruleset

        Args:
            *rule_name (str): The rule names to delete as positional varargs
            delete_all (bool): If this flag is set, the noarg case will delete all rules (default: False)
        """
        rule_state = self.rules
        if not rule_name and delete_all:
            rule_name = tuple(self.names)
        rule_name = tuple(r for r in rule_name if r in rule_state)
        if rule_name:
            DeleteAttributeRule(str(self.parent), rule_name)

    def disable_attribute_rule(self, *rule_name: str, disable_all: bool = False) -> None:
        """Disable provided attribute rules from the ruleset

        Args:
            *rule_name (str): The rule names to delete as positional varargs
            disable_all (bool): If this flag is set, the noarg case will disable all rules (default: False)
        """
        rule_state = self.rules
        if not rule_name and disable_all:
            rule_name = tuple(self.names)
        rule_name = tuple(r for r in rule_name if r in rule_state and rule_state[r]['isEnabled'])
        if rule_name:
            DisableAttributeRules(str(self.parent), rule_name)

    def enable_attribute_rule(self, *rule_name: str, enable_all: bool = False) -> None:
        """Enable provided attribute rules in the ruleset

        Args:
            *rule_name (str): The rule names to delete as positional varargs
            enable_all (bool): If this flag is set, the noarg case will enable all rules (default: False)
        """
        rule_state = self.rules
        if not rule_name and enable_all:
            rule_name = tuple(self.names)
        rule_name = tuple(r for r in rule_name if r in rule_state and not rule_state[r]['isEnabled'])
        if rule_name:
            EnableAttributeRules(str(self.parent), rule_name)

    def __iter__(self) -> Iterator[AttributeRule]:
        return iter(self.rules.values())

    def __getitem__(self, rule_name: str) -> AttributeRule:
        return self.rules[rule_name]

    def __contains__(self, name: str) -> bool:
        return name in self.names

    def __setitem__(self, rule_name: str, new_rule: AttributeRule) -> None:
        """The primary method for interacting with attribute rules

        The setitem override will take any dictionary that contains the keys expected by
         the `AttributeRule` definition. Alteration or Addition is determined and applied
         depending on the name of the rule and its state compared to the matching rule in
         the current ruleset.

        Example:
            ```python
            >>> fc.attribute_rules.names
            ['Rule A', 'Rule B']
            >>> fc.attribute_rules['Rule A'] = {'isEnabled': False}
            ```
        """
        new_rule['name'] = rule_name
        current_rule = self.get(rule_name)
        is_enabled = new_rule.get('isEnabled', True)

        # Skip fields that are modified by the system
        skip_compare = {
            'id',
            'type',
            'requiredGeodatabaseClientVersion',
            'creationTime',
        }

        # Add a new rule
        if not current_rule:
            self.add_attribute_rule(**to_rule_add(new_rule))
            if not is_enabled:
                self.disable_attribute_rule(rule_name)
            return

        # Enable/Disable
        if is_enabled and not current_rule['isEnabled']:
            self.enable_attribute_rule(rule_name)
        elif not is_enabled and current_rule['isEnabled']:
            self.disable_attribute_rule(rule_name)
        is_enabled = current_rule['isEnabled']

        # Get Changes
        changes: dict[str, Any] = {
            setting: new_rule[setting]
            for setting in current_rule
            if setting not in skip_compare
            and setting in new_rule
            and new_rule[setting] != current_rule[setting]
        }

        if not changes:
            return

        # Subtype change requires a re-build
        if 'subtypeCodes' in changes:
            self.delete_attribute_rule(rule_name)
            current_rule.update(new_rule)
            self.add_attribute_rule(**to_rule_add(current_rule))
        else:
            self.alter_attribute_rule(
                evaluation_order=changes.get('evaluatonOrder'),
                **to_rule_alter(new_rule)
            )

    def get(self, rule_name: str, default: _T = None) -> AttributeRule | _T:
        return self.rules.get(rule_name, default)

    def __bool__(self) -> bool:
        if self.rules:
            return True
        return False

    @contextmanager
    def disabled(self):
        enabled = [r['name'] for r in self if r['isEnabled']]
        try:
            self.disable_attribute_rule(disable_all=True)
            yield
        finally:
            self.enable_attribute_rule(*[r['name'] for r in self if not r['isEnabled'] and r in enabled])


if __name__ == '__main__':
    pass
