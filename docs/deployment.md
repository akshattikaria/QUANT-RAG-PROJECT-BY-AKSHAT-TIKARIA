# Deploy the API and web workspace

The backend and frontend are separate applications. Deploy the root `Dockerfile`
to Cloud Run and configure Vercel with **Root Directory = `frontend`**. There is
no dependency on a shared web filesystem: the browser talks to Next.js, and the
Next.js server calls FastAPI using a server-only bearer token.

## Execution boundary

The default agent backend creates a fresh, restricted Docker container per
analysis. Use that mode on a dedicated Docker-capable host when you need the
existing container controls.

Both backends enforce the same AST allowlist before launching generated code,
and the REPL worker validates it again before execution. Only the approved
in-memory quantitative subset and literal, retrieved Parquet input paths are
accepted. Imports outside `pandas`, `numpy`, `math`, `statistics`, and `datetime`,
dynamic execution/reflection, and file writers are rejected. Static rejections
return diagnostic feedback to the writer; each rewrite must pass static validation again,
and a fresh review if the optional reviewer is on. This is defense in depth, not an operating-system
isolation boundary or a guarantee against library vulnerabilities.

Cloud Run does **not** provide a Docker daemon for nested sandbox containers.
The Cloud Run configuration below deliberately uses:

```dotenv
USE_DOCKER_SANDBOX=False
API_ALLOW_SUBPROCESS=true
```

This configuration is for a **trusted single-tenant research workspace**. The
Python child inherits the container's filesystem and network permissions.
Removing secrets from its environment and filtering scripts do not provide an
operating-system barrier to other container processes, files, or reachable
metadata services if a policy bypass or library vulnerability is exploited.
Cloud Run isolates the service instance from other tenants, not generated Python
from the API process inside that instance. API authentication and a concurrency
limit are not substitutes for that isolation.

Do not offer this subprocess deployment to untrusted users. That requires a
separate hardened execution service with a suitable isolation boundary, per-run
cleanup, and limited credentials; such a remote executor is not included here.
The API never falls back from a failing Docker backend to subprocess execution.

## Prepare immutable data and index snapshots

On a machine with access to Yahoo Finance, use the repository's locked Python
environment and acquire authentic data:

```sh
make sync
make run ARGS='ingest'
make run ARGS='index'
```

This managed-data step is optional for a workspace that uses only uploaded files.
An upload can create the first searchable dataset without calling Yahoo or Gemini.

Publish the complete `data/` directory, including its Parquet files and
`manifest.json`, together with the matching `vector_store/` directory containing
`index.faiss` and `metadata.json`. Use versioned, application-owned storage; do
not accept arbitrary user-uploaded FAISS files. Keep every deployed revision on
one matching snapshot. A mixed or stale data/index pair fails integrity checks.

For Cloud Run, use separate Cloud Storage buckets, or another supported read-only
mount arrangement, for the data and index snapshots. In the Cloud Run service's
**Volumes** configuration, add read-only Cloud Storage volumes and mount them at
`/mnt/datasets` and `/mnt/index`. Set:

```dotenv
QUANT_RAG_DATA_DIR=/mnt/datasets
QUANT_RAG_INDEX_DIR=/mnt/index
```

Grant the service account read access only to the required buckets. These files
are read during retrieval and copied into per-attempt temporary snapshots; the
application does not modify the mounted source directories. Do not refresh files
in place while queries run. Publish a new version, then switch the service to a
matching pair.

Web startup never runs ingestion or indexing. Cloud Run's writable filesystem is
ephemeral and contributes to instance memory usage; it is not durable financial
data storage. The backend image does not embed credentials or market data.

## Persistent upload workspace

The search page accepts financial CSV and Excel files through the authenticated
`POST /v1/uploads` endpoint. A successful response has status 201 and contains
`dataset`, `warnings`, and `ready`. The multipart body must contain exactly one
field named `file`. Importing a file does not call the language model.

| Limit or format | Behavior |
| --- | --- |
| File size | At most 4 MiB; the API also bounds the multipart envelope |
| Supported formats | CSV (UTF-8, or Windows/UTF-16 text from Excel), `.xlsx`, and legacy `.xls` |
| Table size | At most 100,000 data rows, 128 columns, and 1,000,000 data cells |
| Required content | Unique nonempty column headers and at least one numeric column |
| Excel worksheets | Only the first worksheet is imported; additional sheets produce a warning |
| Excel formulas | The last saved results are read without recalculation; a workbook with none is rejected |
| Expanded `.xlsx` archive | At most 50 MiB; macros, external workbook links, and encrypted entries are rejected |
| Active dataset size | At most 64 MiB of combined Parquet data and 128 datasets |
| Retained workspace | At most 512 MiB and 32 version directories |

Uploads preserve nulls and infer whole-column numeric, boolean, date, or string
types. Numeric infinity is rejected. Use ISO dates in a recognizable date column
or actual Excel date cells; ambiguous dates remain text with a warning. When no
date column is recognized, result provenance uses the upload snapshot date.
Source metadata distinguishes user-provided data from Yahoo data.

Set `QUANT_RAG_WORKSPACE_DIR` to a private writable directory; its local default
is `.workspace/`. Each successful import creates a complete version containing
the merged Parquet files, manifest, and FAISS index. Only after validation does
an atomic `current.json` replacement publish that version. Queries pin one
version for retrieval and sandbox execution, and older versions are retained
so an upload cannot replace their inputs mid-calculation.

The active version is a snapshot. Refreshing managed Yahoo files does not change
it until you run `python main.py index` with the same data, index, and workspace
settings, or the next upload succeeds. Either one merges the current managed data
with the previous custom uploads into a new version. Versions created only by a
refresh are removed once superseded for at least an hour; upload versions are
always retained. Publish a complete managed snapshot first; corrupt
or partially refreshed managed data causes the import to fail safely.

For Cloud Run, mount **persistent writable POSIX storage**, such as Filestore
through a supported NFS mount, at `/mnt/workspace` and set:

```dotenv
QUANT_RAG_WORKSPACE_DIR=/mnt/workspace
API_UPLOADS_ENABLED=true
```

All service instances must use the same workspace with exclusive file creation
and atomic rename semantics. Grant the container's UID **10001** read/write
access to that directory. Cloud Storage FUSE is suitable for the immutable
managed-data reads described above; do not use it for the upload workspace's
locking and atomic publication. Configure the NFS/VPC connection and mount before
enabling uploads. If durable writable storage is unavailable, disable uploads
with `API_UPLOADS_ENABLED=false`; the image's default writable filesystem loses
uploaded state when an instance is replaced.

This is one shared trusted workspace, not per-user storage. Everyone with its
workspace credentials can access its uploaded datasets. Back up the whole store.
For maintenance, stop every API instance before removing obsolete version
directories, staging directories, or a stale `.upload.lock`. Preserve the version
referenced by `current.json`; never clean an active workspace while queries run.
To reset it completely, archive the store first and expect all custom datasets to
be unavailable until re-uploaded. `make clean` preserves `.workspace/`.

## Backend settings

| Variable | Default / requirement |
| --- | --- |
| `GOOGLE_API_KEY` | Required for actual Gemini queries; provide through a secret manager |
| `API_TOKEN` | Required for protected routes; random secret of at least 32 characters |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite`; choose a model available to your account |
| `USE_AI_REVIEWER` | `False`; `True` adds a second AI review before each program runs, at about twice the time and cost |
| `GEMINI_REVIEWER_MODEL` | Only used with the reviewer on. Empty uses `GEMINI_MODEL`; reviewer always has a separate client and conversation |
| `USE_DOCKER_SANDBOX` | `True`; explicit `False` is required for the trusted Cloud Run setup |
| `API_ALLOW_SUBPROCESS` | `false`; must also be `true` to permit subprocess use through HTTP |
| `QUANT_RAG_DATA_DIR` | `data/`; relative paths resolve from the project root |
| `QUANT_RAG_INDEX_DIR` | `vector_store/`; relative paths resolve from the project root |
| `QUANT_RAG_WORKSPACE_DIR` | `.workspace/`; private writable upload storage, persistent in production |
| `API_UPLOADS_ENABLED` | `true`; set `false` to disable new file imports |
| `API_MAX_CONCURRENT_QUERIES` | `1` upload or analysis per API process; excess work receives 429 |
| `API_QUERY_TIMEOUT_SECONDS` | `240`; accepted range is greater than zero through 600 |
| `API_MAX_BODY_BYTES` | `32768` for ordinary requests; uploads use their separate 4 MiB file/envelope limits |
| `API_CORS_ORIGINS` | Empty; optional comma-separated exact HTTP(S) origins, no wildcard |
| `QUANT_RAG_MAX_ATTEMPTS` | `3`; total generated candidates, including repairs and any reviewer rejections |
| `QUANT_RAG_TIMEOUT_SECONDS` | `30`; deadline for each sandbox execution attempt |
| `PORT` | `8080` in the backend container; supplied automatically by Cloud Run |
| `LOG_LEVEL` | `INFO` |

Generate independent random secrets with `openssl rand -hex 32`. Store the
backend token in both the API's secret configuration and Vercel's server-side
`API_TOKEN`. Never commit `.env` files or paste real secrets into command history.
Cloud Run should use a dedicated service account with only the necessary secret
and data read permissions, not a broadly privileged default account.

The default frontend architecture uses same-origin Next.js API routes, so the
browser never calls FastAPI directly and the backend normally needs no CORS
allowlist. CORS does not replace bearer authentication.

`GET /healthz` reports process liveness without paid API requests. Protected
`GET /readyz` checks the model configuration, source/index integrity, and execution
availability; a 503 means the operator must fix a prerequisite. It does not prove
that a future Gemini network call will succeed. Interactive `/docs` and `/redoc`
are disabled; `GET /openapi.json` requires the same bearer token as analysis.
Responses carry `X-Request-ID` and `Cache-Control: no-store`.

With `USE_AI_REVIEWER=True`, every valid generated candidate also needs an independent
quantitative review before execution. This adds one model request per candidate, which
increases latency and token usage. The existing HTTP deadline covers writing, review, and execution
together; review never bypasses admission limits. Review transport failures and
invalid verdicts fail closed. Both model clients use the backend's private
`GOOGLE_API_KEY`; no additional frontend credential is needed.

Successful query responses include `reviews`, and analysis failures include a
top-level `reviews` array alongside the sanitized error envelope. The array is empty when
the reviewer is off. When it is on, the frontend
shows the bounded findings under **Reviewer Critique**, including rejected and
failed reviews when no answer is available. Review records identify the candidate
attempt and code SHA-256; they are returned with the response, not persisted as a
separate audit database. Save result JSON to retain a successful audit. AI review
does not replace human quantitative validation or execution isolation.
If a response has reviews, the frontend rejects it unless the last one approves the
returned code. Deploy this frontend before turning the reviewer off in the backend: older
versions reject a result that has no review.

### Local backend container

Build from the repository root:

```sh
docker build -t quant-rag-api:local .
docker volume create quant-rag-workspace
```

For **trusted local testing**, with populated data and index directories and
secrets in an untracked root `.env`:

```sh
docker run --rm --name quant-rag-api \
  -p 9000:8080 \
  --env-file .env \
  -e USE_DOCKER_SANDBOX=False \
  -e API_ALLOW_SUBPROCESS=true \
  -e QUANT_RAG_DATA_DIR=/data \
  -e QUANT_RAG_INDEX_DIR=/vector_store \
  -e QUANT_RAG_WORKSPACE_DIR=/app/.workspace \
  --mount "type=bind,source=$(pwd)/data,target=/data,readonly" \
  --mount "type=bind,source=$(pwd)/vector_store,target=/vector_store,readonly" \
  --mount type=volume,source=quant-rag-workspace,target=/app/.workspace \
  quant-rag-api:local
```

This runs one Uvicorn process as a non-root user. It installs only locked Python
runtime dependencies and binds to `0.0.0.0:$PORT`. It intentionally does not bundle
a Docker daemon or mount a host Docker socket. To use the Docker execution mode
locally, run `make api` on the host after `make sandbox` instead.
The named workspace volume persists imports across container replacement. For
an uploads-only workspace, omit the managed data/index bind mounts and leave
their directories empty.

## Google Cloud Run

Build and push the API image to your Artifact Registry repository using your
normal authenticated build process. For an Apple Silicon development machine,
build the Cloud Run image for Linux AMD64, for example with
`docker buildx build --platform linux/amd64 --push ...`; Cloud Run runs the Linux
image, independent of the development machine's architecture.

Create Secret Manager entries for the Gemini key and backend token. Configure the
read-only data/index volumes and persistent writable upload workspace described
above when creating the service revision.
A deployment command can use the following template; replace the uppercase
project, region, repository, and image-version placeholders with your own values:

```sh
gcloud run deploy quant-rag-api \
  --image REGION-docker.pkg.dev/PROJECT/REPOSITORY/quant-rag-api:VERSION \
  --region REGION \
  --service-account quant-rag-api@PROJECT.iam.gserviceaccount.com \
  --port 8080 \
  --cpu 1 \
  --memory 2Gi \
  --concurrency 16 \
  --max-instances 2 \
  --timeout 300 \
  --no-cpu-throttling \
  --allow-unauthenticated \
  --set-secrets GOOGLE_API_KEY=quant-rag-google-api-key:latest,API_TOKEN=quant-rag-api-token:latest \
  --set-env-vars USE_DOCKER_SANDBOX=False,API_ALLOW_SUBPROCESS=true,API_MAX_CONCURRENT_QUERIES=1,API_QUERY_TIMEOUT_SECONDS=240,QUANT_RAG_DATA_DIR=/mnt/datasets,QUANT_RAG_INDEX_DIR=/mnt/index,QUANT_RAG_WORKSPACE_DIR=/mnt/workspace
```

The command does not create or configure the volumes. Add the managed-data mounts
and persistent writable workspace in the service's revision configuration before
accepting data or analyses. Without available data the process can be live while
`/readyz` returns 503. Set the startup/liveness probe to
`/healthz`, then check authenticated `/readyz` after the revision starts.

`--allow-unauthenticated` makes the HTTPS service reachable by Vercel; **application
routes still require the bearer token**. `/healthz` is intentionally public. This
repository's Vercel proxy does not generate Google IAM identity tokens. If you
require Cloud Run IAM authentication (`--no-allow-unauthenticated`), add a compatible
identity-aware proxy or workload identity integration before connecting Vercel;
setting that flag alone will prevent the supplied frontend from reaching the API.

Keep the frontend restricted to trusted users and set instance limits according
to your cost budget. Start with one admitted analysis and one API worker per instance.
Cloud Run's HTTP concurrency of 16 allows health and readiness requests while an
analysis runs; the application still admits only one upload or analysis at a time.
The configured admission limit is per process, not a distributed quota across
Cloud Run instances. Increase capacity only after measuring RAM, execution time,
and model-provider quotas. Each request can create a temporary Parquet snapshot;
size the memory limit for the API, numerical libraries, and that working set.

## Vercel

Import the GitHub repository and select:

- **Root Directory:** `frontend`
- **Framework Preset:** Next.js
- **Node.js:** 24.x
- **Install Command:** `npm ci`
- **Build Command:** `npm run build`

Configure these server-side environment variables in the appropriate Vercel
production/preview environments:

| Variable | Value |
| --- | --- |
| `API_BASE_URL` | The HTTPS Cloud Run service URL, without an API path suffix |
| `API_TOKEN` | The same random bearer token configured on FastAPI |
| `FRONTEND_USERNAME` | Your private workspace's login name |
| `FRONTEND_PASSWORD` | A strong independent password of at least 16 characters |

None of these variables uses the `NEXT_PUBLIC_` prefix. The Gemini key belongs
only to the Python service; do not add it to Vercel. Production refuses to serve
an unprotected workspace when frontend credentials are missing. The browser's
HTTP Basic authentication prompt controls both the page and the Next.js API
routes. Use Vercel's HTTPS URL, and do not share those credentials with untrusted
users. Rotate the frontend password and backend token independently.

The frontend has no Python or filesystem data dependency. Its server routes
forward authenticated requests to FastAPI and validate the returned result
before rendering it. The browser sees neither the backend bearer token nor the
Gemini key. A same-origin check on analysis submissions complements authentication;
Vercel preview URLs therefore require no backend CORS changes.

The frontend and API both cap upload files at **4 MiB**, leaving room for multipart
overhead under Vercel Functions' 4.5 MB request payload limit. Keep these limits
aligned. Larger imports require a separate authenticated direct-upload/storage
design; increasing the Python limit alone will not make them pass through Vercel.

### Request duration and cancellation

The frontend's analysis route allows up to 300 seconds and its upstream HTTP
request times out after 250 seconds. FastAPI's default response deadline is 240
seconds. Choose a Vercel plan/runtime that supports those durations and configure
Cloud Run's request timeout to at least 300 seconds. If your plan has a shorter
limit, lower the application deadlines and execution budgets together, or add a
durable job queue and polling design. Durable asynchronous jobs are not included
in this implementation.

An HTTP timeout or client disconnect does not immediately terminate a synchronous
model request or file import already running in a worker thread. The API keeps its
admission slot reserved until the bounded work and cleanup finish, preventing
repeated cancellations from starting unlimited background work. Requests receive
429 while that capacity is occupied. The HTTP endpoint is asynchronous, but a
single analysis is still returned in one response rather than as a streaming job.
`--no-cpu-throttling` keeps CPU available for this bounded work after an HTTP
response ends. Autoscaling, restarts, or a new revision can still terminate an
instance; background completion is not durable across those events.

## Verification and rollout

Before publishing a new version, run:

```sh
make sync
make check
make sast
make test
make frontend-install
make frontend-check
make frontend-build
make api-image
make sandbox
make test-docker
```

The independent CI SAST job runs `make sast` with locked Bandit dependencies and
fails on reported findings. Its production-code targets include root Python
modules and `scripts/`; intentional worker execution and process-launch sites
carry specific, documented suppressions. Run this scan when changing execution
code, alongside the policy bypass and real-worker tests in `make test`.

For a deployed workspace, verify `/healthz`, authenticated `/readyz`, the dataset
catalog, a CSV/Excel upload, and one known calculation against your own data.
Confirm the answer is prominent and **View Code** is collapsed until expanded.
Replace a test service instance and verify the uploaded dataset remains available
from persistent storage.
Inspect its returned code, `as_of`, source hashes, and numerical result. The live
Yahoo acquisition test remains opt-in and was explicitly waived in the restricted
build environment; no production financial data or successful live-market run is
implied by unit or frontend test results.

Deploy matching backend and frontend versions, then verify the new configuration
before moving traffic. Roll back the Cloud Run revision and Vercel deployment if
health, readiness, or known-calculation checks fail. Persist historical snapshots
outside service containers when you need reproducible analyses.
