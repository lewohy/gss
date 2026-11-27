"""gss HTTP API.

모든 요청은 Authorization: Bearer <GSS_TOKEN> 헤더가 있어야 함 (/v1/health 제외).

    GET    /v1/health                     서버와 도구 버전, GPU
    GET    /v1/schema                     작업 설정 JSON Schema
    POST   /v1/uploads                    조각 업로드 시작 (JSON: name, size, sha256)
    GET    /v1/uploads/{id}               받은 조각 목록 (끊긴 뒤 이어 보낼 때)
    PUT    /v1/uploads/{id}/chunks/{n}    n번 조각 (본문 = 파일의 n * chunk_size 바이트부터)
    POST   /v1/uploads/{id}/complete      다 보냄. SHA256을 확인함
    DELETE /v1/uploads/{id}               업로드 지우기
    POST   /v1/jobs                       작업 만들기 (multipart: config = JSON 문자열,
                                          files = 사진/비디오/zip 여러 개, uploads = 끝난 업로드 id 여러 개)
    GET    /v1/jobs                       작업 목록
    GET    /v1/jobs/{id}                  상태, 단계, 진행률, 결과 파일
    GET    /v1/jobs/{id}/log?offset=N     로그의 N바이트 뒤부터 (X-Log-Offset 헤더가 다음 offset)
    WS     /v1/jobs/{id}/events           상태가 바뀔 때와 로그가 늘 때 바로 보냄 (선택, 폴링 대신)
    GET    /v1/jobs/{id}/outputs/{name}   결과 파일 받기 (Range 요청으로 이어 받기 됨)
    POST   /v1/jobs/{id}/cancel           취소
    DELETE /v1/jobs/{id}                  취소하고 작업 폴더를 지움
"""

import asyncio
import os
import secrets
import shutil
import subprocess
from dataclasses import asdict
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

from . import config as job_config
from . import pipeline
from .jobs import FINISHED, JobQueue
from .uploads import CHUNK_SIZE, UploadError, UploadStore, safe_name

TOKEN = os.environ.get("GSS_TOKEN", "")
if not TOKEN:
    raise RuntimeError("Set GSS_TOKEN to the access token clients must send (Authorization: Bearer <token>)")
VERSION = os.environ.get("GSS_VERSION", "dev")
LOG_CHUNK_MAX = 1 << 20
# events WebSocket이 상태와 로그를 확인하는 간격
EVENT_INTERVAL_S = 0.5
# WebSocket 닫는 코드 (4000번대는 앱이 정함)
WS_POLICY_VIOLATION = 1008
WS_NOT_FOUND = 4404

app = FastAPI(title="gss", version=VERSION)
jobs = JobQueue(pipeline.run_job)
uploads = UploadStore()


def _token_ok(authorization):
    scheme, _, token = (authorization or "").partition(" ")
    return scheme.lower() == "bearer" and secrets.compare_digest(token, TOKEN)


def require_token(authorization: Annotated[str, Header()] = ""):
    if not _token_ok(authorization):
        raise HTTPException(status_code=401, detail="missing or wrong token")


def _job_or_404(job_id):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    return job


def _job_view(job):
    return {**asdict(job.state), "queue_position": jobs.position(job)}


def _upload_call(func, *args):
    try:
        return func(*args)
    except UploadError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


def _read_log(job, offset, finished):
    """offset부터 로그를 읽음. 줄 중간(UTF-8 글자 중간일 수도 있음)에서 끊지 않도록 마지막 줄바꿈까지만 돌려줌."""
    if not job.log_path.exists():
        return b"", offset
    with open(job.log_path, "rb") as f:
        f.seek(offset)
        data = f.read(LOG_CHUNK_MAX)
    end = data.rfind(b"\n") + 1
    if end == 0 and not finished and len(data) < LOG_CHUNK_MAX:
        return b"", offset
    data = data[:end] if end else data
    return data, offset + len(data)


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


class UploadRequest(BaseModel):
    name: str
    size: int
    sha256: str


@app.post("/v1/uploads", status_code=201, dependencies=[Depends(require_token)])
def create_upload(body: UploadRequest):
    return _upload_call(uploads.create, body.name, body.size, body.sha256).view()


@app.get("/v1/uploads/{upload_id}", dependencies=[Depends(require_token)])
def get_upload(upload_id: str):
    return _upload_call(uploads.get, upload_id).view()


@app.put("/v1/uploads/{upload_id}/chunks/{index}", dependencies=[Depends(require_token)])
async def put_chunk(upload_id: str, index: int, request: Request):
    # 본문을 읽기 전에 크기부터 봐서 너무 큰 요청은 바로 거절함
    length = request.headers.get("content-length")
    if length is None or not length.isdigit() or int(length) > CHUNK_SIZE:
        raise HTTPException(status_code=411, detail=f"send Content-Length of at most {CHUNK_SIZE} bytes")
    data = await request.body()
    upload = await run_in_threadpool(_upload_call, uploads.write_chunk, upload_id, index, data)
    return upload.view()


@app.post("/v1/uploads/{upload_id}/complete", dependencies=[Depends(require_token)])
def complete_upload(upload_id: str):
    return _upload_call(uploads.complete, upload_id).view()


@app.delete("/v1/uploads/{upload_id}", status_code=204, dependencies=[Depends(require_token)])
def delete_upload(upload_id: str):
    _upload_call(uploads.get, upload_id)
    uploads.delete(upload_id)
    return Response(status_code=204)


@app.post("/v1/jobs", status_code=201, dependencies=[Depends(require_token)])
def create_job(
    config: Annotated[str, Form()],
    files: Annotated[list[UploadFile] | None, File()] = None,
    upload_ids: Annotated[list[str] | None, Form(alias="uploads")] = None,
):
    try:
        parsed = job_config.parse(config)
    except job_config.ConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    files = files or []
    upload_ids = upload_ids or []
    if not files and not upload_ids:
        raise HTTPException(status_code=422, detail="send photos, videos or zips in 'files' or upload ids in 'uploads'")
    # 작업을 만들기 전에 업로드가 다 끝났는지 봄
    for upload_id in upload_ids:
        if _upload_call(uploads.get, upload_id).state != "complete":
            raise HTTPException(status_code=409, detail=f"upload {upload_id} is not complete")
    job = jobs.create(parsed)
    try:
        for index, upload in enumerate(files):
            with open(job.input_dir / f"{index:04d}_{safe_name(upload.filename)}", "wb") as f:
                shutil.copyfileobj(upload.file, f)
        uploads.take(upload_ids, job.input_dir, len(files))
    except (OSError, UploadError) as exc:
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


@app.websocket("/v1/jobs/{job_id}/events")
async def job_events(websocket: WebSocket, job_id: str, log_offset: int = 0):
    """상태가 바뀌면 {"type": "state", ...작업 상태}, 로그가 늘면 {"type": "log", "text", "offset"}를 보냄.

    offset은 다음에 이어 받을 로그 위치라서, 끊겼다가 다시 연결할 때 log_offset으로 넘기면 됨.
    작업이 끝나고 로그를 다 보내면 서버가 연결을 닫음.
    """
    # accept 전에 닫으면 클라이언트는 HTTP 403을 받음
    if not _token_ok(websocket.headers.get("authorization")):
        await websocket.close(code=WS_POLICY_VIOLATION)
        return
    job = jobs.get(job_id)
    if job is None:
        await websocket.close(code=WS_NOT_FOUND)
        return
    await websocket.accept()
    offset = max(log_offset, 0)
    last_view = None
    try:
        while True:
            if jobs.get(job_id) is not job:
                await websocket.close(code=WS_NOT_FOUND)
                return
            view = _job_view(job)
            finished = view["state"] in FINISHED
            data, offset = await run_in_threadpool(_read_log, job, offset, finished)
            if data:
                await websocket.send_json(
                    {"type": "log", "text": data.decode("utf-8", errors="replace"), "offset": offset}
                )
            if view != last_view:
                await websocket.send_json({"type": "state", **view})
                last_view = view
            if finished and not data:
                await websocket.close()
                return
            if not data:
                await asyncio.sleep(EVENT_INTERVAL_S)
    except WebSocketDisconnect:
        return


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
