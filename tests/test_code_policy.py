"""Static-only capability checks for generated quantitative scripts.

Rejected fixtures are parsed, never executed. Passing these cases demonstrates
policy enforcement, not an operating-system boundary or mathematical proof.
"""

from __future__ import annotations

import pytest

from code_policy import StaticAnalysisError, blocked_methods, validate_code

FILES = ["prices.parquet", "portfolio.parquet"]


@pytest.mark.parametrize(
    "code",
    [
        """import pandas as pd
import numpy as np
frame = pd.read_parquet(DATA_DIR / 'prices.parquet', engine='pyarrow')
frame = frame.sort_values('Date')
window = frame['Adj Close'].tail(30)
if len(window) != 30 or window.isna().any():
    raise ValueError('Need 30 valid trading observations')
value = float(window.mean())
print(json.dumps({'answer':'30 trading observations', 'value':value,
                  'unit':'USD', 'as_of':frame['Date'].iloc[-1].strftime('%Y-%m-%d')},
                 allow_nan=False))
""",
        """frame = pd.read_parquet(DATA_DIR / 'prices.parquet')
frame['Return'] = frame['Adj Close'].pct_change()
frame['Mean'] = frame['Adj Close'].rolling(30, min_periods=30).mean()
result = frame.groupby('Sector')['Return'].sum().to_dict()
print(json.dumps(result, allow_nan=False))
""",
        """import pandas as tables
from pandas import read_parquet as read_input
frame = read_input(path=DATA_DIR / 'portfolio.parquet', engine='pyarrow',
                   columns=['Date', 'Revenue'])
values = tables.to_numeric(frame['Revenue']).to_numpy()
print(json.dumps({'value':float(np.sum(values))}, allow_nan=False))
""",
        """from math import sqrt as square_root
from statistics import mean
from datetime import date, timedelta
value = square_root(mean([1.0, 3.0, 5.0]))
ending = date.fromisoformat('2020-01-03') + timedelta(days=1)
print(json.dumps({'value':value, 'date':ending.isoformat()}))
""",
        """import math
import statistics as stats
import datetime as dates
values = [float(value) for value in [1, 2, 3]]
value = math.fsum(values) + stats.median(values)
print(json.dumps({'value':value, 'year':dates.date(2020, 1, 1).year}))
""",
        """frame = pd.read_parquet(DATA_DIR / 'portfolio.parquet')
value = frame['__class__'].sum() + frame['to_pickle'].sum()
print(json.dumps({'value':float(value)}))
""",
        """total = 0
for value in range(3):
    total += value
try:
    assert total == 3
except AssertionError as failure:
    raise ValueError('Unexpected calculation')
print(json.dumps({'value':total}))
""",
        "print(private_state)",  # Missing ordinary variables remain runtime NameError failures.
        "raise SystemExit(2)",  # Worker captures this; it confers no host capability.
    ],
)
def test_quantitative_calculations_remain_available(code: str) -> None:
    """The gate permits actual rolling, grouping, arithmetic, dates and JSON output."""
    validate_code(code, FILES)


@pytest.mark.parametrize(
    "module",
    [
        "os",
        "sys",
        "subprocess",
        "socket",
        "pathlib",
        "shutil",
        "requests",
        "json",
        "builtins",
        "time",
        "_strptime",
    ],
)
@pytest.mark.parametrize(
    "template", ["import {module}", "import {module} as harmless", "from {module} import thing"]
)
def test_unauthorized_imports_cannot_be_hidden_by_aliases(module: str, template: str) -> None:
    with pytest.raises(StaticAnalysisError, match="Imports are limited"):
        validate_code(template.format(module=module), FILES)


@pytest.mark.parametrize(
    "code",
    [
        "import pandas.io.common as helper",
        "import numpy.lib.npyio",
        "import numpy._core._dtype",
        "import numpy._core.arrayprint",
        "from numpy._core._dtype import _name_get",
        "from numpy.linalg import norm",
        "from .math import sqrt",
        "from pandas import *",
        "from pandas import read_pickle as safe_read",
        "from numpy import save as calculate",
        "if False:\n    import os",
        "try:\n    import socket\nexcept Exception:\n    pass",
        "import math as pd",
        "import pandas as DATA_DIR",
        "import numpy as print",
        "import math as _private",
        "import pandas as tables\nimport numpy as tables",
    ],
)
def test_import_variants_and_reserved_bindings_are_rejected(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "eval('1 + 1')",
        "exec('print(1)')",
        "compile('print(1)', 'x', 'exec')",
        "__import__('os')",
        "danger = eval\ndanger('1')",
        "getattr(frame, '__class__')",
        "getattr(frame, '_' + '_class_' + '_')",
        "getattr(frame, '\\x5f\\x5fclass\\x5f\\x5f')",
        "getattr(frame, 'mean')()",
        "reflection = getattr\nreflection(frame, '__class__')",
        "setattr(frame, 'name', 'changed')",
        "delattr(frame, 'name')",
        "globals()",
        "locals()",
        "vars(frame)",
        "dir(frame)",
        "type(frame)",
        "object()",
        "help(frame)",
        "breakpoint()",
        "frame.__class__.__base__.__subclasses__()",
        "pd.__dict__['read_pickle']('secret.pkl')",
        "function.__globals__['__builtins__']",
        "__builtins__['open']('marker', 'w')",
        "frame._constructor([1])",
        "'{0.__class__.__init__.__globals__}'.format(frame)",
        "'{x.__class__}'.format_map({'x':frame})",
    ],
)
def test_reflection_and_dynamic_execution_are_rejected_even_as_references(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "open('marker.txt', 'w')",
        "Path('marker.txt').write_text('changed')",
        "print('changed', file=target)",
        "pd.read_csv('https://example.test/prices.csv')",
        "pd.read_json('/etc/passwd')",
        "pd.read_pickle('payload.pkl')",
        "pd.ExcelWriter('output.xlsx')",
        "pd.io.common.os.system('command')",
        "pd.eval('dangerous expression')",
        "frame.eval('x=1')",
        "frame.query('x > 1')",
        "frame.to_csv('output.csv')",
        "frame.to_parquet('output.parquet')",
        "frame.to_pickle('output.pkl')",
        "frame.to_excel('output.xlsx')",
        "frame.to_json('output.json')",
        "frame.to_string(buf='output.txt')",
        "writer = frame.to_csv\nwriter('output.csv')",
        "np.save('output.npy', [1])",
        "np.savez('output.npz', values=[1])",
        "np.savetxt('output.txt', [1])",
        "np.load('payload.npy', allow_pickle=True)",
        "np.memmap('output.bin', mode='w+', shape=10)",
        "np.fromfile('/etc/passwd')",
        "values.tofile('output.bin')",
        "values.dump('output.pkl')",
        "np.lib.npyio.os.system('command')",
        "frame.pipe(callback)",
        "frame.apply(callback)",
        "frame.transform('to_pickle')",
        "frame.agg('to_pickle', 'output.pkl')",
        "frame.aggregate('to_csv', 'output.csv')",
        "json.dump({'value':1}, target)",
        "json.dumps({'value':1}, default=callback)",
    ],
)
def test_library_io_and_callback_routes_are_rejected(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "reader = pd.read_parquet",
        "from pandas import read_parquet as reader\nalias = reader",
        "callback = math.sqrt\ncallback(4)",
        "callbacks = [math.sqrt]\ncallbacks[0](4)",
        "(math.sqrt if ready else np.sqrt)(4)",
        "frame.mean(*args)",
        "frame.mean(**kwargs)",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', **options)",
        "np.sum = np.mean",
        "frame.columns = ['renamed']",
        "pd = frame",
        "np, value = frame, 1",
        "DATA_DIR = '/etc'",
        "print = callback",
        "from math import sqrt as calculate\ncalculate = frame",
        "for np in values:\n    pass",
        "[value for pd in values]",
        "try:\n    pass\nexcept Exception as math:\n    pass",
        "def calculate():\n    return 1",
        "@decorator\ndef calculate():\n    return 1",
        "class Calculation:\n    pass",
        "lambda: 1",
        "async def calculate():\n    return 1",
        "with context:\n    pass",
        "del frame['value']",
        "value := 1",
    ],
)
def test_dynamic_call_targets_and_helper_mutation_are_rejected(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "pd.read_parquet('/etc/secret.parquet')",
        "pd.read_parquet('https://example.test/prices.parquet')",
        "pd.read_parquet(DATA_DIR / '../prices.parquet')",
        "pd.read_parquet(DATA_DIR / '.secret.parquet')",
        "pd.read_parquet(DATA_DIR / 'unknown.parquet')",
        "pd.read_parquet(DATA_DIR / filename)",
        "pd.read_parquet(DATA_DIR / ('prices' + '.parquet'))",
        "pd.read_parquet(DATA_DIR / f'{name}.parquet')",
        "path = DATA_DIR / 'prices.parquet'\npd.read_parquet(path)",
        "pd.read_parquet(DATA_DIR.joinpath('prices.parquet'))",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', filesystem=filesystem)",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', storage_options={})",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', engine='fastparquet')",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', engine=engine)",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', columns=columns)",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', columns=['Close', name])",
        "pd.read_parquet(DATA_DIR / 'prices.parquet', path=DATA_DIR / 'portfolio.parquet')",
        "pd.read_parquet()",
        "print(DATA_DIR)",
        "str(DATA_DIR)",
        "DATA_DIR.parent",
    ],
)
def test_parquet_capability_cannot_address_other_files_or_dynamic_paths(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


def test_even_supplied_names_must_be_plain_parquet_filenames() -> None:
    for filename in [
        "../outside.parquet",
        "/absolute.parquet",
        ".secret.parquet",
        "a\\b.parquet",
        "data.csv",
    ]:
        with pytest.raises(StaticAnalysisError):
            validate_code(f"pd.read_parquet(DATA_DIR / {filename!r})", [filename])


def test_parse_errors_are_actionable_without_echoing_source() -> None:
    source = "value = 1\nif sensitive_source_text invalid"
    with pytest.raises(StaticAnalysisError, match=r"line 2: SyntaxError") as rejected:
        validate_code(source, FILES)
    assert "sensitive_source_text" not in str(rejected.value)
    assert len(str(rejected.value)) < 500


@pytest.mark.parametrize("source", ["", "   ", "#" * 65_537, "#" + "π" * 32_768])
def test_empty_and_oversized_utf8_sources_fail_closed(source: str) -> None:
    with pytest.raises(StaticAnalysisError, match="65536"):
        validate_code(source, FILES)


def test_large_or_deep_ast_fails_before_policy_recursion() -> None:
    for source in ["value=1\n" * 4_000, "value=" + "[" * 100 + "0" + "]" * 100]:
        with pytest.raises(StaticAnalysisError, match="complexity"):
            validate_code(source, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "pd.pivot_table(frame, index='g', values='x', aggfunc='__getstate__')",
        "pd.pivot_table(frame, index='g', aggfunc={'x': ['__reduce__']})",
        "pd.crosstab(frame['g'], frame['x'], values=frame['y'], aggfunc='__dict__')",
        "from pandas import pivot_table as summarize",
        "callback = pd.crosstab",
        "np.empty(128, dtype='uint8')",
        "np.empty_like(values)",
        "from numpy import empty as allocate",
    ],
)
def test_delegated_string_dispatch_and_uninitialized_memory_are_rejected(code: str) -> None:
    """Reject opaque reducers and allocations exposing prior process memory."""
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "pd.Timestamp('2024-01-01', tz='dateutil//etc/passwd')",
        "pd.date_range('2024-01-01', periods=1, tz='dateutil//etc/passwd')",
        "pd.bdate_range('2024-01-01', None, 1, 'B', 'dateutil//etc/passwd')",
        "pd.date_range('2024-01-01', None, 1, 'D', 'dateutil//etc/passwd')",
        "pd.DatetimeIndex(['2024-01-01'], None, 'dateutil//etc/passwd')",
        "stamp.tz_localize('dateutil//etc/passwd')",
        "frame['Date'].dt.tz_convert(tz='dateutil//etc/passwd')",
        "pd.Timestamp('2024-01-01', tz='/etc/passwd')",
        "pd.Timestamp('2024-01-01', tz='../secret')",
        "pd.Timestamp('2024-01-01', tz='America/../../secret')",
        "pd.Timestamp('2024-01-01', tz=':America/New_York')",
        "pd.Timestamp('2024-01-01', tz='dateutil/' + '/etc/passwd')",
        "zone='UTC'\npd.Timestamp('2024-01-01', tz=zone)",
        "zone='UTC'\nstamp.tz_convert(zone)",
        "pd.DatetimeIndex(['2024-01-01'], None, zone)",
        "pd.date_range('2024-01-01', None, 1, 'D', zone)",
        "pd.Timestamp(2024, 1, 1, 0, 0, 0, 0, 0, zone)",
        "from pandas import Timestamp as timestamp\ntimestamp('2024-01-01', tz=zone)",
        "callback = pd.Timestamp",
        "constructors = [pd.DatetimeIndex]",
        "sorted(values, key=stamp.tz_convert)",
        "from pandas import date_range as dates\ncallback = dates",
    ],
)
def test_timezone_resolution_cannot_open_arbitrary_files(code: str) -> None:
    """pandas delegates dateutil-prefixed timezone names to a file reader."""
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "pd.Series([], dtype='datetime64[ns, dateutil//etc/passwd]')",
        "pd.Series([], None, 'datetime64[ns, dateutil//etc/passwd]')",
        "pd.DataFrame([], None, None, 'datetime64[ns, dateutil//etc/passwd]')",
        "pd.DataFrame.from_dict({}, 'columns', 'datetime64[ns, dateutil//etc/passwd]')",
        "pd.Index([], 'datetime64[ns, dateutil//etc/passwd]')",
        "pd.DatetimeIndex([], None, None, False, None, 'raise', False, False, dtype)",
        "pd.TimedeltaIndex([], None, None, None, dtype)",
        "pd.Categorical([], None, False, dtype)",
        "pd.RangeIndex(0, 10, 1, dtype)",
        "frame.astype('datetime64[ns, dateutil//etc/passwd]')",
        "frame.astype({'Date': 'datetime64[ns, dateutil//etc/passwd]'})",
        "frame.astype(dtype)",
        "frame.astype({column: 'float64'})",
        "pd.Series([], dtype=dtype)",
        "from pandas import Series as series\ncallback = series",
        "callback = frame.astype",
        "pd.DataFrame.from_dict({}, dtype=dtype)",
    ],
)
def test_dtype_timezone_parser_cannot_be_hidden_in_casts_or_constructors(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "pd.Timestamp('2024-01-01', tz='UTC')",
        "pd.date_range('2024-01-01', periods=1, tz='America/New_York')",
        "pd.bdate_range('2024-01-01', None, 1, 'B', 'Asia/Kolkata')",
        "pd.DatetimeIndex(['2024-01-01'], None, 'Europe/London')",
        "stamp.tz_localize(None)",
        "frame['Date'].dt.tz_convert('Etc/GMT+5')",
        "from datetime import UTC\npd.Timestamp('2024-01-01', tz=UTC)",
        "import datetime\npd.Timestamp('2024-01-01', tz=datetime.timezone.utc)",
        "pd.Series([], dtype='datetime64[ns, America/New_York]')",
        "pd.Series([], None, 'float64')",
        "pd.DataFrame([], None, None, 'Int64')",
        "pd.DataFrame.from_dict({'x': [1]}, dtype='float64')",
        "pd.DataFrame.from_records([{'x': 1}])",
        "from pandas import DataFrame as Frame\nFrame.from_dict({}, dtype=float)",
        "frame.astype({'Date': 'datetime64[ns, UTC]', 'Value': 'float64'})",
        "frame.astype({'Label': 'string[pyarrow]', 'Count': 'Int64'})",
        "frame.astype(float)",
        "np.array([1, 2], dtype=np.float64)",
        "frame.groupby('group')['value'].mean(engine='cython')",
        "frame['value'].rolling(3).std(ddof=1, engine='cython')",
    ],
)
def test_fixed_timezones_dtypes_and_non_jit_calculations_remain_available(code: str) -> None:
    validate_code(code, FILES)


@pytest.mark.parametrize(
    "code",
    [
        "frame.groupby('group').mean(engine='numba')",
        "frame.rolling(3).sum(engine='numba')",
        "frame.groupby('group').std(engine=engine)",
        "frame.groupby('group').sum(engine_kwargs={})",
        "frame.groupby('group').mean(False, 'numba')",
        "frame.groupby('group').min(False, 0, 'numba')",
        "frame.groupby('group').max(False, 0, 'numba')",
        "frame.groupby('group').sum(False, 0, 'numba')",
        "frame.rolling(3).std(1, 'numba')",
        "frame.rolling(3).var(1, 'numba')",
    ],
)
def test_library_execution_engines_cannot_enable_jit_compilation(code: str) -> None:
    with pytest.raises(StaticAnalysisError):
        validate_code(code, FILES)


@pytest.mark.parametrize(
    ("code", "blocked"),
    [
        ("frame = pd.DataFrame({'a': [1]})\nframe.to_pickle('x')", ".to_pickle()"),
        ("import pandas as pd\npd.read_pickle('x')", "pandas.read_pickle"),
        ("eval('1')", "eval()"),
        ("mystery(1)", "mystery()"),
    ],
)
def test_rejections_name_the_blocked_call_so_it_can_be_replaced(code: str, blocked: str) -> None:
    with pytest.raises(StaticAnalysisError) as rejected:
        validate_code(code, FILES)
    assert blocked in str(rejected.value)


def test_blocked_methods_names_only_calls_the_policy_rejects() -> None:
    advice = (
        "Use .dt.to_period('M') or .dt.strftime('%Y-%m'), pd.to_datetime(x), np.linalg.norm(y), "
        "json.dumps(z) and df.groupby('a').agg(f).sum(), then .to_period('Q')."
    )
    assert blocked_methods(advice) == ["to_period", "agg"]
    assert blocked_methods("The window is one row too long.") == []


@pytest.mark.parametrize("argument", ["'C'", "locale='../../etc/x'"])
def test_day_and_month_names_cannot_select_a_system_locale(argument: str) -> None:
    for method in ("day_name", "month_name"):
        with pytest.raises(StaticAnalysisError, match="without arguments"):
            validate_code(f"pd.Series([1]).dt.{method}({argument})", FILES)
