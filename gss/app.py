"""gss HTTP API.

모든 요청은 Authorization: Bearer <GSS_TOKEN> 헤더가 있어야 함 (/v1/health 제외).

    GET    /v1/health                     서버와 도구 버전, GPU
    GET    /v1/schema                     작업 설정 JSON Schema
    POST   /v1/jobs                       작업 만들기 (multipart: config = JSON 문자열, files = 사진/비디오/zip 여러 개)
    GET    /v1/jobs                       작업 목록
    GET    /v1/jobs/{id}                  상태, 단계, 진행률, 결과 파일
    GET    /v1/jobs/{id}/log?offset=N     로그의 N바이트 뒤부터 (X-Log-Offset 헤더가 다음 offset)
    GET    /v1/jobs/{id}/outputs/{name}   결과 파일 받기
    POST   /v1/jobs/{id}/cancel           취소
    DELETE /v1/jobs/{id}                  취소하고 작업 폴더를 지움
"""

import os
import secrets
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from . import config as job_config
from . import pipeline
from .jobs import JobQueue

TOKEN = os.environ.get("GSS_TOKEN", "")
if not TOKEN:
    raise RuntimeError("Set GSS_TOKEN to the access token clients must send (Authorization: Bearer <token>)")
VERSION = os.environ.get("GSS_VERSION", "dev")
# 업로드 파일 이름에서 쓰는 글자 (나머지는 _로 바꿈)
SAFE_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
LOG_CHUNK_MAX = 1 << 20

app = FastAPI(title="gss", version=VERSION)
jobs = JobQueue(pipeline.run_job)


def require_token(authorization: Annotated[str, Header()] = ""):
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token, TOKEN):
        raise HTTPException(status_code=401, detail="missing or wrong token")


def _job_or_404(job_id):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    return job


def _job_view(job):
    return {**asdict(job.state), "queue_position": jobs.position(job)}


def _tool_version(args):
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr) else None


@app.get("/v1/health")
def health():
    return {
        "gss": VERSION,
        "colmap": _tool_version([pipeline.COLMAP, "version"]),
        "3dgrut": os.environ.get("GSS_3DGRUT_VERSION"),
        "gpu": _tool_version(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
    }


@app.get("/v1/schema", dependencies=[Depends(require_token)])
def schema():
    return job_config.SCHEMA


@app.post("/v1/jobs", status_code=201, dependencies=[Depends(require_token)])
def create_job(config: Annotated[str, Form()], files: Annotated[list[UploadFile], File()]):
    try:
        parsed = job_config.parse(config)
    except job_config.ConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not files:
        raise HTTPException(status_code=422, detail="send at least one photo, video or zip in 'files'")
    job = jobs.create(parsed)
    try:
        for index, upload in enumerate(files):
            name = "".join(c if c in SAFE_NAME_CHARS else "_" for c in Path(upload.filename or "file").name)
            with open(job.input_dir / f"{index:04d}_{name}", "wb") as f:
                shutil.copyfileobj(upload.file, f)
    except OSError as exc:
        jobs.delete(job)
        raise HTTPException(status_code=500, detail=f"could not store the upload: {exc}") from exc
    jobs.submit(job)
    return _job_view(job)


@app.get("/v1/jobs", dependencies=[Depends(require_token)])
def list_jobs():
    return [_job_view(j) for j in sorted(jobs.jobs.values(), key=lambda j: j.state.created, reverse=True)]


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(require_token)])
def get_job(job_id: str):
    return _job_view(_job_or_404(job_id))


@app.get("/v1/jobs/{job_id}/log", dependencies=[Depends(require_token)])
def get_log(job_id: str, offset: int = 0):
    job = _job_or_404(job_id)
    data = b""
    if job.log_path.exists():
        with open(job.log_path, "rb") as f:
            f.seek(max(offset, 0))
            data = f.read(LOG_CHUNK_MAX)
    return Response(
        content=data,
        media_type="text/plain; charset=utf-8",
        headers={"X-Log-Offset": str(max(offset, 0) + len(data))},
    )


@app.get("/v1/jobs/{job_id}/outputs/{name}", dependencies=[Depends(require_token)])
def get_output(job_id: str, name: str):
    job = _job_or_404(job_id)
    if name not in job.state.outputs:
        raise HTTPException(status_code=404, detail="no such output (check the job's outputs list)")
    return FileResponse(job.output_dir / name, filename=name)


@app.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_token)])
def cancel_job(job_id: str):
    job = _job_or_404(job_id)
    jobs.cancel(job)
    return _job_view(job)


@app.delete("/v1/jobs/{job_id}", status_code=204, dependencies=[Depends(require_token)])
def delete_job(job_id: str):
    jobs.delete(_job_or_404(job_id))
    return Response(status_code=204)
