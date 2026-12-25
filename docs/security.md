# Security

What stops AI-written code from doing harm, and what these controls do not cover.

## What the AI is sent

The AI that writes the programs, and the optional reviewer, run on Google Gemini. They
receive your question and, for the matching datasets, the file name, column names and types, row count, date range, currency and
notes on how columns were read. They are not sent the table.

There is one exception: if a program fails, its error message goes back to the writer so it
can fix the program, and that message can include a value from your file. Column names and
file names are sent as they are, so rename any that are private.

## The public browser demo

The [demo](../demo/README.md) has no server to attack. Programs run inside the visitor's own
browser, after the same safety check, and a program that takes longer than 30 seconds is
stopped. A visitor's Gemini key stays in the page's memory and goes only to Google. The part
of the page that runs programs is never given the key, and the browser blocks the page from
sending data to any other site.

## Running generated code

Every generated script passes Python AST validation before either backend can
start an execution process. The worker repeats this validation before compilation
and execution. This gate is independent of the optional AI review, so a reviewer approval
cannot authorize an operation outside the static policy.

The accepted language is a conservative subset for in-memory quantitative work:

- Imports are limited to `pandas`, `numpy`, `math`, `statistics`, and `datetime`,
  with an allowlist of library operations. Submodule, wildcard, and relative
  imports are rejected. `pd`, `np`, `math`, `json.dumps`, and `DATA_DIR` are already
  available; scripts should not import `json` or `pathlib`.
- Input reads use a literal retrieved filename, for example
  `pd.read_parquet(DATA_DIR / 'AAPL_prices.parquet')`. The filename must be in the
  invocation's allowlist. Arbitrary paths, URLs, other readers, and file writers
  are rejected. Emit results with `print(json.dumps(...))`.
- Dynamic execution and reflection are rejected, including `eval`, `exec`,
  `compile`, `__import__`, all `getattr` calls, and private or dunder attributes.
  Callback dispatch such as `apply`, `agg`, `transform`, and `pipe`, custom
  function/class definitions, and callable aliases are outside the accepted
  subset. Use vectorized expressions, direct reducers, or ordinary loops.

A rejection returns `StaticAnalysisError` with a diagnostic to the writer's
existing bounded repair loop. The replacement must pass a new quantitative
review and static validation. Source size and AST complexity are bounded too.
These checks reduce the available capabilities; they do not prove that Python
or a numerical library cannot be exploited. Subprocess mode remains for trusted
local or single-tenant use.

The REPL is **not** a security boundary. With the default
`USE_DOCKER_SANDBOX=True`, every generated program runs in a fresh Docker container with no network, a non-root user, read-only root and input files,
all capabilities dropped, and `no-new-privileges`. It has a 512 MiB memory limit,
one CPU, 64-process limit, bounded temporary storage and output, and a configurable
wall-clock deadline. Only explicitly retrieved Parquet snapshots are mounted; their
exact bytes must match the retrieved hashes. The host project, Docker socket,
`.env`, and credentials are never mounted or forwarded. Docker proxy variables
are explicitly cleared inside the container. Timeout/error cleanup removes the
invocation's container. If Docker or the image is absent, execution fails closed.

Docker still shares a kernel on Linux (Docker Desktop supplies a Linux VM on
macOS). Keep the runtime patched and use a dedicated worker VM or stronger
isolation for a hostile, multi-tenant deployment. The host Docker daemon and the
locally built image are trusted. The HTTP service requires bearer authentication,
and the frontend has its own production access control. Authentication does not
turn local subprocess execution into an isolation boundary. API subprocess mode
requires both `USE_DOCKER_SANDBOX=False` and `API_ALLOW_SUBPROCESS=true`; there is
no automatic host-REPL fallback. Use a dedicated hardened executor for untrusted
or multi-tenant workloads; an external executor service is not implemented here.
