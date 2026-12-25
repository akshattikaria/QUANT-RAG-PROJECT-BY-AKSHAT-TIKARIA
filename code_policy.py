"""Conservative AST policy for generated, in-memory quantitative calculations.

This gate rejects capabilities outside a deliberately small Python subset. It
is defense in depth, not an operating-system security boundary or proof that a
numerical-library implementation cannot contain an exploitable vulnerability.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from typing import NoReturn

ALLOWED_IMPORTS = frozenset({"pandas", "numpy", "math", "statistics", "datetime"})
SAFE_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "divmod",
        "enumerate",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "next",
        "pow",
        "print",
        "range",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "ArithmeticError",
        "AssertionError",
        "Exception",
        "IndexError",
        "KeyError",
        "OverflowError",
        "RuntimeError",
        "StopIteration",
        "SystemExit",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
    }
)
_FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "memoryview",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "Path",
    }
)
_MODULE_CALLS: dict[str, frozenset[str]] = {
    "pandas": frozenset(
        {
            "read_parquet",
            "DataFrame",
            "Series",
            "Index",
            "RangeIndex",
            "DatetimeIndex",
            "TimedeltaIndex",
            "Timestamp",
            "Timedelta",
            "DateOffset",
            "Categorical",
            "concat",
            "merge",
            "merge_asof",
            "merge_ordered",
            "pivot",
            "cut",
            "qcut",
            "factorize",
            "get_dummies",
            "to_datetime",
            "to_timedelta",
            "to_numeric",
            "date_range",
            "timedelta_range",
            "bdate_range",
            "isna",
            "isnull",
            "notna",
            "notnull",
            "unique",
            "DataFrame.from_dict",
            "DataFrame.from_records",
        }
    ),
    "numpy": frozenset(
        {
            "abs",
            "absolute",
            "all",
            "allclose",
            "amax",
            "amin",
            "any",
            "arange",
            "argmax",
            "argmin",
            "argsort",
            "array",
            "asarray",
            "atleast_1d",
            "atleast_2d",
            "average",
            "bincount",
            "bool_",
            "busday_count",
            "busday_offset",
            "ceil",
            "clip",
            "column_stack",
            "concatenate",
            "corrcoef",
            "count_nonzero",
            "cov",
            "cumprod",
            "cumsum",
            "datetime64",
            "diff",
            "digitize",
            "dot",
            "dtype",
            "equal",
            "exp",
            "expm1",
            "finfo",
            "flatnonzero",
            "float32",
            "float64",
            "floor",
            "full",
            "full_like",
            "geomspace",
            "gradient",
            "histogram",
            "hstack",
            "iinfo",
            "int32",
            "int64",
            "interp",
            "intersect1d",
            "isclose",
            "isfinite",
            "isinf",
            "isnan",
            "isnat",
            "linspace",
            "log",
            "log10",
            "log1p",
            "log2",
            "logspace",
            "maximum",
            "mean",
            "median",
            "minimum",
            "nan_to_num",
            "nanargmax",
            "nanargmin",
            "nanmax",
            "nanmean",
            "nanmedian",
            "nanmin",
            "nanpercentile",
            "nanprod",
            "nanquantile",
            "nanstd",
            "nansum",
            "nanvar",
            "nonzero",
            "ones",
            "ones_like",
            "percentile",
            "power",
            "prod",
            "quantile",
            "ravel",
            "repeat",
            "reshape",
            "round",
            "searchsorted",
            "select",
            "setdiff1d",
            "sign",
            "sort",
            "sqrt",
            "square",
            "squeeze",
            "stack",
            "std",
            "sum",
            "take",
            "tile",
            "timedelta64",
            "transpose",
            "trunc",
            "unique",
            "var",
            "vstack",
            "where",
            "zeros",
            "zeros_like",
            "linalg.det",
            "linalg.eig",
            "linalg.eigh",
            "linalg.eigvals",
            "linalg.inv",
            "linalg.lstsq",
            "linalg.matrix_rank",
            "linalg.norm",
            "linalg.pinv",
            "linalg.solve",
            "linalg.svd",
            "random.default_rng",
        }
    ),
    "math": frozenset(
        {
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atan2",
            "atanh",
            "ceil",
            "comb",
            "copysign",
            "cos",
            "cosh",
            "degrees",
            "dist",
            "erf",
            "erfc",
            "exp",
            "exp2",
            "expm1",
            "fabs",
            "factorial",
            "floor",
            "fmod",
            "frexp",
            "fsum",
            "gamma",
            "gcd",
            "hypot",
            "isclose",
            "isfinite",
            "isinf",
            "isnan",
            "isqrt",
            "lcm",
            "ldexp",
            "lgamma",
            "log",
            "log10",
            "log1p",
            "log2",
            "modf",
            "nextafter",
            "perm",
            "pow",
            "prod",
            "radians",
            "remainder",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
            "trunc",
            "ulp",
        }
    ),
    "statistics": frozenset(
        {
            "correlation",
            "covariance",
            "fmean",
            "geometric_mean",
            "harmonic_mean",
            "linear_regression",
            "mean",
            "median",
            "median_grouped",
            "median_high",
            "median_low",
            "mode",
            "multimode",
            "pstdev",
            "pvariance",
            "quantiles",
            "stdev",
            "variance",
            "NormalDist",
        }
    ),
    "datetime": frozenset(
        {
            "date",
            "datetime",
            "time",
            "timedelta",
            "timezone",
            "date.fromisoformat",
            "date.fromordinal",
            "date.fromtimestamp",
            "date.today",
            "datetime.combine",
            "datetime.fromisoformat",
            "datetime.fromtimestamp",
            "datetime.now",
            "datetime.strptime",
            "datetime.today",
            "time.fromisoformat",
        }
    ),
    "json": frozenset({"dumps"}),
}
_MODULE_VALUES: dict[str, frozenset[str]] = {
    "pandas": frozenset({"NA", "NaT"}),
    "numpy": frozenset({"nan", "inf", "pi", "e", "newaxis"}),
    "math": frozenset({"e", "pi", "tau", "inf", "nan"}),
    "statistics": frozenset(),
    "datetime": frozenset({"UTC", "MAXYEAR", "MINYEAR", "timezone.utc"}),
    "json": frozenset(),
}
# Only these concrete instance operations are permitted, regardless of aliasing.
# Callback dispatch (apply/agg/transform/pipe), eval/query and all serialization
# writers are deliberately absent. Use direct reducers or vectorized operations.
_METHODS = frozenset(
    {
        "abs",
        "all",
        "any",
        "append",
        "argmax",
        "argmin",
        "argsort",
        "astype",
        "between",
        "bfill",
        "capitalize",
        "casefold",
        "ceil",
        "clip",
        "combine_first",
        "contains",
        "copy",
        "corr",
        "count",
        "cov",
        "cummax",
        "cummin",
        "cumprod",
        "cumsum",
        "date",
        "day_name",
        "diff",
        "drop",
        "drop_duplicates",
        "dropna",
        "duplicated",
        "endswith",
        "equals",
        "ewm",
        "expanding",
        "extend",
        "ffill",
        "fillna",
        "first",
        "floor",
        "get",
        "groupby",
        "head",
        "idxmax",
        "idxmin",
        "isin",
        "isna",
        "isnull",
        "isoformat",
        "item",
        "items",
        "iterrows",
        "itertuples",
        "join",
        "keys",
        "kurt",
        "kurtosis",
        "last",
        "lower",
        "lstrip",
        "max",
        "mean",
        "median",
        "merge",
        "min",
        "mode",
        "month_name",
        "nlargest",
        "nsmallest",
        "notna",
        "notnull",
        "nunique",
        "pct_change",
        "pop",
        "prod",
        "quantile",
        "rank",
        "ravel",
        "reindex",
        "rename",
        "replace",
        "reset_index",
        "resample",
        "reshape",
        "rolling",
        "round",
        "rstrip",
        "searchsorted",
        "set_index",
        "shift",
        "size",
        "skew",
        "sort",
        "sort_index",
        "sort_values",
        "split",
        "squeeze",
        "stack",
        "startswith",
        "std",
        "strftime",
        "strip",
        "sum",
        "swaplevel",
        "tail",
        "take",
        "time",
        "timestamp",
        "to_dict",
        "to_list",
        "to_numpy",
        "tolist",
        "total_seconds",
        "transpose",
        "tz_convert",
        "tz_localize",
        "unique",
        "unstack",
        "update",
        "upper",
        "value_counts",
        "values",
        "var",
        "weekday",
        "where",
        "xs",
        "cdf",
        "inv_cdf",
        "pdf",
        "zscore",
        "normal",
        "uniform",
        "integers",
        "choice",
        "random",
    }
)
_PROPERTIES = frozenset(
    {
        "T",
        "at",
        "columns",
        "day",
        "dayofweek",
        "dayofyear",
        "days",
        "dt",
        "dtype",
        "dtypes",
        "empty",
        "hour",
        "iat",
        "iloc",
        "index",
        "is_monotonic_increasing",
        "is_monotonic_decreasing",
        "is_unique",
        "loc",
        "microsecond",
        "minute",
        "month",
        "name",
        "ndim",
        "quarter",
        "real",
        "imag",
        "second",
        "seconds",
        "shape",
        "size",
        "str",
        "values",
        "weekday",
        "year",
    }
)
# pandas resolves dateutil-prefixed timezone strings by opening the supplied
# path, including when the timezone is embedded in a dtype. Inspect every
# argument that can reach those parsers, and forbid references that could move
# the call behind a callback or alias where its arguments cannot be checked.
_DTYPE_POSITIONS: dict[tuple[str, ...], int] = {
    ("pandas", "DataFrame"): 3,
    ("pandas", "DataFrame", "from_dict"): 2,
    ("pandas", "Series"): 2,
    ("pandas", "Index"): 1,
    ("pandas", "RangeIndex"): 3,
    ("pandas", "DatetimeIndex"): 8,
    ("pandas", "TimedeltaIndex"): 4,
    ("pandas", "Categorical"): 3,
}
_TIMEZONE_POSITIONS: dict[tuple[str, ...], int] = {
    ("pandas", "DatetimeIndex"): 2,
    ("pandas", "Timestamp"): 8,
    ("pandas", "date_range"): 4,
    ("pandas", "bdate_range"): 4,
}
_SENSITIVE_CALLS = frozenset(_DTYPE_POSITIONS) | frozenset(_TIMEZONE_POSITIONS)
_SENSITIVE_METHODS = frozenset({"astype", "tz_localize", "tz_convert"})
_REDUCER_METHODS = frozenset({"mean", "std", "var", "min", "max", "sum"})
_DTYPE_PATTERN = re.compile(
    r"(?:bool|boolean|object|str|string(?:\[(?:python|pyarrow)\])?|category|"
    r"int|float|complex|(?:u?int|UInt|Int)(?:8|16|32|64)|"
    r"(?:float|Float)(?:16|32|64)|complex(?:64|128)|"
    r"(?:datetime64|timedelta64)\[(?:ns|us|ms|s|m|h|D)\])"
)
_DATETIME_DTYPE_PATTERN = re.compile(r"datetime64\[(?:ns|us|ms|s), ([^\]]+)\]")
_TIMEZONE_PATTERN = re.compile(r"[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)*")
_ALLOWED_NODES = (
    ast.Module,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Raise,
    ast.Try,
    ast.ExceptHandler,
    ast.Assert,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.Call,
    ast.keyword,
    ast.IfExp,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)
_MAX_SOURCE_BYTES = 65_536
_MAX_NODES = 12_000
_MAX_DEPTH = 80


class StaticAnalysisError(ValueError):
    """A bounded, actionable pre-execution rejection for the writer repair loop."""


def _reject(node: ast.AST, message: str) -> NoReturn:
    line = getattr(node, "lineno", 1)
    raise StaticAnalysisError(f"line {line}: {message}")


class _Policy(ast.NodeVisitor):
    """Resolve fixed capabilities while refusing reflection and dynamic dispatch."""

    def __init__(self, tree: ast.Module, allowed_files: Sequence[str]) -> None:
        self.files = frozenset(allowed_files)
        self.bindings: dict[str, tuple[str, ...]] = {
            "pd": ("pandas",),
            "np": ("numpy",),
            "math": ("math",),
            "json": ("json",),
        }
        self.parents = {
            id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
        }
        self.path_names: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._register_import(node)

    def _register_import(self, node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_IMPORTS:
                _reject(node, "Imports are limited to pandas, numpy, math, statistics, datetime.")
            module = node.module
            for alias in node.names:
                if alias.name not in _MODULE_CALLS[module] | _MODULE_VALUES[module]:
                    _reject(node, f"{module}.{alias.name[:60]} is not on the import allowlist.")
                self._register_alias(node, alias.asname or alias.name, (module, alias.name))
        else:
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    _reject(
                        node, "Imports are limited to pandas, numpy, math, statistics, datetime."
                    )
                self._register_alias(node, alias.asname or alias.name, (alias.name,))

    def _register_alias(self, node: ast.AST, name: str, path: tuple[str, ...]) -> None:
        if name.startswith("_") or name in SAFE_BUILTINS | _FORBIDDEN_NAMES or name == "DATA_DIR":
            _reject(node, "Import aliases cannot replace reserved helpers or builtins.")
        if name in self.bindings and self.bindings[name] != path:
            _reject(node, "An import alias cannot refer to different libraries or members.")
        self.bindings[name] = path

    def _path(self, node: ast.AST) -> tuple[str, ...] | None:
        if isinstance(node, ast.Name):
            return self.bindings.get(node.id)
        if isinstance(node, ast.Attribute):
            prefix = self._path(node.value)
            return (*prefix, node.attr) if prefix else None
        return None

    def _binding(self, node: ast.AST, name: str) -> None:
        if name in self.bindings or name in SAFE_BUILTINS or name == "DATA_DIR":
            _reject(node, "Library aliases, DATA_DIR, and builtin helpers cannot be reassigned.")
        if name.startswith("_") or name in _FORBIDDEN_NAMES:
            _reject(node, f"The name {name[:60]!r} is private or reserved; choose another name.")

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, _ALLOWED_NODES):
            _reject(node, f"{type(node).__name__} is outside the quantitative Python subset.")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._binding(node, node.id)
        if node.id.startswith("_") or node.id in _FORBIDDEN_NAMES:
            _reject(node, f"The name {node.id[:60]!r} is private or forbidden.")
        if node.id == "DATA_DIR" and id(node) not in self.path_names:
            _reject(node, "Use DATA_DIR only in a direct allowlisted Parquet read.")
        if self._path(node) == ("pandas", "read_parquet"):
            parent = self.parents.get(id(node))
            if not isinstance(parent, ast.Call) or parent.func is not node:
                _reject(node, "Parquet readers cannot be aliased or passed as callbacks.")
        if self._path(node) in _SENSITIVE_CALLS:
            self._direct_reference(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not isinstance(node.ctx, ast.Load) or node.attr.startswith("_"):
            _reject(node, "Attribute writes and private/dunder attributes are forbidden.")
        path = self._path(node)
        if path:
            member = ".".join(path[1:])
            leaves = _MODULE_CALLS[path[0]] | _MODULE_VALUES[path[0]]
            if member not in leaves and not any(value.startswith(member + ".") for value in leaves):
                _reject(node, f"{'.'.join(path)[:80]} is not on the allowlist; use another way.")
            if path == ("pandas", "read_parquet"):
                parent = self.parents.get(id(node))
                if not isinstance(parent, ast.Call) or parent.func is not node:
                    _reject(node, "Parquet readers cannot be aliased or passed as callbacks.")
        elif node.attr not in _METHODS | _PROPERTIES:
            _reject(node, f"Attribute .{node.attr[:60]} is not on the allowlist; use another way.")
        if path in _SENSITIVE_CALLS or (path is None and node.attr in _SENSITIVE_METHODS):
            self._direct_reference(node)
        self.generic_visit(node)

    def _direct_reference(self, node: ast.AST) -> None:
        parent = self.parents.get(id(node))
        # DataFrame.from_dict/from_records are direct class factories. Their
        # enclosing Attribute is validated independently, including its args.
        if isinstance(parent, ast.Attribute) and parent.value is node:
            path = self._path(parent)
            if path and ".".join(path[1:]) in _MODULE_CALLS[path[0]]:
                return
        if not isinstance(parent, ast.Call) or parent.func is not node:
            _reject(
                node,
                "Timezone/dtype-sensitive operations must be called directly, "
                "not aliased or passed as callbacks.",
            )

    def visit_Call(self, node: ast.Call) -> None:
        if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
            keyword.arg is None for keyword in node.keywords
        ):
            _reject(node, "Dynamic argument unpacking is not permitted.")
        path = self._path(node.func)
        if path:
            if ".".join(path[1:]) not in _MODULE_CALLS[path[0]]:
                _reject(node, f"{'.'.join(path)[:80]}() is not on the allowlist; use another way.")
            if path == ("pandas", "read_parquet"):
                self._parquet_read(node)
            elif path == ("json", "dumps"):
                if len(node.args) != 1 or any(
                    keyword.arg
                    not in {"allow_nan", "ensure_ascii", "indent", "separators", "sort_keys"}
                    for keyword in node.keywords
                ):
                    _reject(node, "Use json.dumps(value) with ordinary formatting options only.")
        elif isinstance(node.func, ast.Name):
            if node.func.id not in SAFE_BUILTINS:
                _reject(
                    node,
                    f"{node.func.id[:60]}() is not on the allowlist; call only permitted "
                    "builtins or directly imported numeric functions.",
                )
            if node.func.id == "print" and any(
                keyword.arg not in {"sep", "end", "flush"} for keyword in node.keywords
            ):
                _reject(node, "print may write only to captured output; file= is forbidden.")
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr not in _METHODS:
                _reject(
                    node,
                    f"Method .{node.func.attr[:60]}() is not on the allowlist; use another way.",
                )
            # Their only argument selects a system locale, which no calculation needs.
            if node.func.attr in {"day_name", "month_name"} and (node.args or node.keywords):
                _reject(node, f"Use .{node.func.attr}() without arguments.")
        else:
            _reject(node, "Dynamic callable targets are forbidden; use direct numeric operations.")
        self._sensitive_arguments(node, path)
        self.generic_visit(node)

    def _sensitive_arguments(self, node: ast.Call, path: tuple[str, ...] | None) -> None:
        """Keep implicit file readers and JIT compilers outside library calls."""
        for keyword in node.keywords:
            if keyword.arg in {"tz", "tzinfo"}:
                self._timezone(keyword.value)
            elif keyword.arg == "dtype":
                self._dtype(keyword.value)
            elif keyword.arg == "engine_kwargs":
                _reject(node, "Custom execution engine options are forbidden.")
            elif keyword.arg == "engine" and path != ("pandas", "read_parquet"):
                if not (
                    isinstance(keyword.value, ast.Constant)
                    and keyword.value.value in (None, "cython")
                ):
                    _reject(
                        node, "Use only the literal 'cython' engine; JIT engines are forbidden."
                    )
        if path in _DTYPE_POSITIONS:
            position = _DTYPE_POSITIONS[path]
            if len(node.args) > position:
                self._dtype(node.args[position])
        if path in _TIMEZONE_POSITIONS:
            position = _TIMEZONE_POSITIONS[path]
            if len(node.args) > position:
                self._timezone(node.args[position])
        if path is None and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"tz_localize", "tz_convert"} and node.args:
                self._timezone(node.args[0])
            elif node.func.attr == "astype" and node.args:
                self._dtype(node.args[0])
            elif node.func.attr in _REDUCER_METHODS and len(node.args) > 1:
                _reject(
                    node,
                    "Reducers accept at most one positional argument; use named options "
                    "so execution engines can be checked.",
                )

    def _timezone(self, node: ast.AST) -> None:
        """Permit fixed UTC/IANA identifiers, never dateutil paths or dynamic names."""
        if isinstance(node, ast.Constant) and node.value is None:
            return
        if self._path(node) in {("datetime", "UTC"), ("datetime", "timezone", "utc")}:
            return
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _TIMEZONE_PATTERN.fullmatch(node.value)
            and not node.value.startswith("dateutil/")
        ):
            return
        _reject(
            node,
            "Timezone must be None, UTC, or a literal IANA identifier such as "
            "'America/New_York'; dynamic values and timezone file paths are forbidden.",
        )

    def _dtype(self, node: ast.AST) -> None:
        """Allow common fixed scalar dtypes and literal column-to-dtype mappings."""
        if isinstance(node, ast.Dict):
            if any(not isinstance(key, ast.Constant) for key in node.keys):
                _reject(node, "Dtype mappings require literal column names.")
            for value in node.values:
                self._dtype(value)
            return
        if isinstance(node, ast.Name) and node.id in {"bool", "float", "int", "str"}:
            return
        if self._path(node) in {
            ("numpy", "bool_"),
            ("numpy", "float32"),
            ("numpy", "float64"),
            ("numpy", "int32"),
            ("numpy", "int64"),
            ("numpy", "datetime64"),
            ("numpy", "timedelta64"),
        }:
            return
        if isinstance(node, ast.Constant):
            if node.value is None:
                return
            if isinstance(node.value, str):
                if _DTYPE_PATTERN.fullmatch(node.value):
                    return
                match = _DATETIME_DTYPE_PATTERN.fullmatch(node.value)
                if match:
                    self._timezone(ast.copy_location(ast.Constant(match[1]), node))
                    return
        _reject(
            node,
            "Dtype must be a literal scalar dtype or literal column mapping; "
            "dynamic dtypes and timezone file paths are forbidden.",
        )

    def _parquet_read(self, node: ast.Call) -> None:
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        if len(keywords) != len(node.keywords) or set(keywords) - {"path", "engine", "columns"}:
            _reject(node, "Parquet reads accept only path, engine='pyarrow', and literal columns.")
        if len(node.args) > 1 or (node.args and "path" in keywords):
            _reject(node, "Supply exactly one literal allowlisted Parquet path.")
        path = node.args[0] if node.args else keywords.get("path")
        if not (
            isinstance(path, ast.BinOp)
            and isinstance(path.op, ast.Div)
            and isinstance(path.left, ast.Name)
            and path.left.id == "DATA_DIR"
            and isinstance(path.right, ast.Constant)
            and isinstance(path.right.value, str)
        ):
            _reject(
                node,
                "Read only DATA_DIR / 'allowlisted.parquet'; dynamic paths and URLs are forbidden.",
            )
        filename = path.right.value
        if (
            filename not in self.files
            or filename.startswith(".")
            or "/" in filename
            or "\\" in filename
            or not filename.endswith(".parquet")
        ):
            _reject(
                node, "The Parquet filename must be a plain file in this attempt's input allowlist."
            )
        self.path_names.add(id(path.left))
        engine = keywords.get("engine")
        if engine is not None and not (
            isinstance(engine, ast.Constant) and engine.value == "pyarrow"
        ):
            _reject(node, "The only permitted Parquet engine is the literal 'pyarrow'.")
        columns = keywords.get("columns")
        if columns is not None and not (
            isinstance(columns, (ast.List, ast.Tuple))
            and all(
                isinstance(item, ast.Constant) and isinstance(item.value, str)
                for item in columns.elts
            )
        ):
            _reject(node, "Parquet columns must be a literal list of column names.")

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self._binding(node, node.name)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        if node.is_async:
            _reject(node, "Asynchronous execution is forbidden.")
        self.generic_visit(node)


def blocked_methods(text: str, limit: int = 8) -> list[str]:
    """Name the ``.method()`` calls mentioned in prose that generated code may not use."""
    allowed = _METHODS.union(
        *({call.rpartition(".")[2] for call in calls} for calls in _MODULE_CALLS.values())
    )
    named = dict.fromkeys(re.findall(r"\.([A-Za-z_]\w{0,39})\(", text))
    return [name for name in named if name not in allowed][:limit]


def validate_code(code: str, allowed_files: Sequence[str]) -> None:
    """Reject prohibited capabilities before any worker, container, or script runs.

    The only filesystem operation available to generated code is reading one of
    the caller's literal Parquet filenames through ``pd.read_parquet``. Imported
    library references and all callable syntax are checked even in dead branches.
    """
    try:
        if (
            not isinstance(code, str)
            or not code.strip()
            or len(code.encode("utf-8")) > _MAX_SOURCE_BYTES
        ):
            raise StaticAnalysisError("Source must contain 1..65536 UTF-8 bytes.")
        tree = ast.parse(code, filename="<quant-rag-generated>", mode="exec")
        pending: list[tuple[ast.AST, int]] = [(tree, 0)]
        count = 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if count > _MAX_NODES or depth > _MAX_DEPTH:
                raise StaticAnalysisError(
                    "Source exceeds the AST complexity limit; simplify the calculation."
                )
            pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
        _Policy(tree, allowed_files).visit(tree)
    except SyntaxError as exc:
        raise StaticAnalysisError(
            f"line {exc.lineno or 1}: SyntaxError; return valid Python syntax."
        ) from None
    except (RecursionError, MemoryError, UnicodeError):
        raise StaticAnalysisError(
            "Source cannot be safely parsed; simplify the calculation."
        ) from None
