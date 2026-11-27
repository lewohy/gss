# gss — Agent Guide

gss (Gaussian Splatting Server) is a GPU server that turns photos or video into a 3D Gaussian Splatting scene.
A client sends one job (a JSON config plus the photo or video files) over HTTP. The server aligns the cameras
with COLMAP (SIFT or LoMa features; GLOMAP global mapping or incremental mapping), trains with 3DGRUT (3DGUT or 3DGRT),
and returns the files the config asks for (`.ply`, `.usdz`, COLMAP model).

The server is published as a Docker image on GHCR. A release also uploads `compose.yaml` to Cloudflare R2,
so a GPU host only needs that file and `docker compose up -d`.

## Layout

- `gss/`: the server (FastAPI). `app.py` has the HTTP and WebSocket API, `jobs.py` the job queue and job folders,
  `uploads.py` the chunked uploads, `pipeline.py` the reconstruction steps, `config.py` the config validation.
- Clients reach the server through a Cloudflare Tunnel, which limits each request body to 100MB.
  Large files go through the chunked upload API, and every chunk must stay under that limit (`uploads.CHUNK_SIZE`).
- `schema/job-config.schema.json`: JSON Schema for the job config. The server validates every job with it,
  and clients read it to build their defaults. Bump `version` when a change breaks old configs.
- `docker/Dockerfile`: the image (CUDA, COLMAP binaries copied from the official `colmap/colmap` image pinned by digest,
  3DGRUT, LoMa models, the server).
- `compose.yaml`: how a GPU host runs the image. The release workflow pins the image tag in the uploaded copy.
- `.github/workflows/release.yml`: on a `v*` tag, builds and pushes the image to GHCR and uploads `compose.yaml` to R2.

## Versions

- Fixed versions of 3DGRUT, CUDA and model files are `ARG`s in `docker/Dockerfile`; COLMAP is the pinned image digest there.
  Change them only there, and check that the new versions work together (CUDA version supported by 3DGRUT,
  COLMAP options used in `gss/pipeline.py`).
- Model files are downloaded at build time and checked with `sha256sum`, so a job never downloads anything.
- Before writing `uses: action@vN` in a workflow, check the action's latest release for the current major version.

## Writing code

- Fixed names, paths, tool options and tuning values are module-level constants at the top of the file.
- API responses, log lines and error messages are in English. Comments are Korean, ending in `~함` / `~됨`.
- Lint and format with ruff (`uv run ruff check`, `uv run ruff format --check`).

## Commits

- The title is a type prefix and a short Korean summary ending in a noun form (`…추가`, `…수정`, `…구현`).
- Types (Conventional Commits): `feat`, `fix`, `refactor`, `perf`, `style` (formatting only), `test`, `docs`,
  `build` (dependencies, Dockerfile, Python environment), `ci` (workflows), `chore`, `revert`.
- The body is a `-` list of the details, separated from the title by a blank line.
- Split changes into units. Each commit must pass ruff on its own.
