"""작업 대기열과 작업 폴더.

GPU 하나를 쓰므로 작업은 한 번에 하나씩 차례로 돌림. 작업마다 폴더 하나를 쓰고, 상태는 state.json에 남겨서
서버를 다시 켜도 끝난 작업의 결과는 그대로 받을 수 있음.

    <data>/jobs/<id>/
        config.json     검사하고 기본값을 채운 설정
        state.json      상태, 단계, 진행률, 결과 파일 목록
        log.txt         모든 단계의 출력
        input/          받은 사진, 비디오, zip
        work/           중간 결과 (COLMAP 데이터베이스, 학습 폴더)
        outputs/        돌려줄 파일
"""

import json
import os
import queue
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATA_DIR = Path(os.environ.get("GSS_DATA_DIR", "/data"))
JOBS_DIR = DATA_DIR / "jobs"
STATES = ("queued", "running", "done", "failed", "canceled")
FINISHED = ("done", "failed", "canceled")


@dataclass
class JobState:
    id: str
    state: str = "queued"
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    outputs: list = field(default_factory=list)


class Canceled(Exception):
    """작업이 취소되어 단계를 멈춤."""


class Job:
    def __init__(self, folder, state):
        self.folder = Path(folder)
        self.state = state
        self.cancel_requested = threading.Event()
        self.process = None  # 지금 돌고 있는 외부 프로그램 (취소할 때 끝냄)
        self._lock = threading.Lock()

    @property
    def id(self):
        return self.state.id

    @property
    def input_dir(self):
        return self.folder / "input"

    @property
    def work_dir(self):
        return self.folder / "work"

    @property
    def output_dir(self):
        return self.folder / "outputs"

    @property
    def log_path(self):
        return self.folder / "log.txt"

    def config(self):
        with open(self.folder / "config.json", encoding="utf-8") as f:
            return json.load(f)

    def update(self, **changes):
        with self._lock:
            for key, value in changes.items():
                setattr(self.state, key, value)
            temp = self.folder / "state.json.tmp"
            with open(temp, "w", encoding="utf-8") as f:
                json.dump(asdict(self.state), f, indent=2)
            os.replace(temp, self.folder / "state.json")

    def log(self, text):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")

    def check_canceled(self):
        if self.cancel_requested.is_set():
            raise Canceled()


class JobQueue:
    """작업을 받아 하나씩 run_job(job)으로 돌림."""

    def __init__(self, run_job):
        self.run_job = run_job
        self.jobs = {}
        self.queue = queue.Queue()
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self._restore()
        self.worker = threading.Thread(target=self._work, name="gss worker", daemon=True)
        self.worker.start()

    def _restore(self):
        """예전 작업을 다시 읽음. 돌던 작업은 서버가 꺼지며 멈췄으므로 실패로, 기다리던 작업은 다시 줄에 세움."""
        for state_file in sorted(JOBS_DIR.glob("*/state.json"), key=lambda p: p.stat().st_mtime):
            with open(state_file, encoding="utf-8") as f:
                state = JobState(**json.load(f))
            job = Job(state_file.parent, state)
            self.jobs[job.id] = job
            if state.state == "running":
                job.update(state="failed", message="server restarted while the job was running", finished=time.time())
            elif state.state == "queued":
                self.queue.put(job)

    def create(self, config):
        job_id = uuid.uuid4().hex[:12]
        folder = JOBS_DIR / job_id
        for sub in ("input", "work", "outputs"):
            (folder / sub).mkdir(parents=True)
        with open(folder / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        job = Job(folder, JobState(id=job_id))
        job.update()
        self.jobs[job_id] = job
        return job

    def submit(self, job):
        self.queue.put(job)

    def get(self, job_id):
        return self.jobs.get(job_id)

    def position(self, job):
        """기다리는 작업 중 몇 번째인지 (0이면 바로 다음). 기다리는 중이 아니면 None."""
        if job.state.state != "queued":
            return None
        waiting = [j for j in self.jobs.values() if j.state.state == "queued"]
        waiting.sort(key=lambda j: j.state.created)
        return waiting.index(job)

    def cancel(self, job):
        if job.state.state in FINISHED:
            return
        job.cancel_requested.set()
        process = job.process
        if process and process.poll() is None:
            process.terminate()
        if job.state.state == "queued":
            job.update(state="canceled", message="canceled before start", finished=time.time())

    def delete(self, job):
        self.cancel(job)
        self.jobs.pop(job.id, None)
        shutil.rmtree(job.folder, ignore_errors=True)

    def _work(self):
        while True:
            job = self.queue.get()
            if job.state.state != "queued" or job.id not in self.jobs:
                continue
            job.update(state="running", started=time.time(), message="")
            try:
                self.run_job(job)
            except Canceled:
                job.update(state="canceled", message="canceled", finished=time.time())
            except Exception as exc:  # noqa: BLE001 — 어떤 실패든 작업 상태로 남기고 다음 작업으로 넘어감
                job.log(f"[gss] job failed: {exc!r}")
                job.update(state="failed", message=str(exc), finished=time.time())
            else:
                job.update(state="done", stage="done", progress=1.0, finished=time.time())
            finally:
                job.process = None
