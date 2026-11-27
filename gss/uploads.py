"""조각 업로드.

Cloudflare를 거치는 요청은 본문이 100MB로 제한되므로 큰 파일은 조각으로 나눠 따로따로 PUT함.
조각은 받은 순서와 상관없이 파일의 제자리에 씀. 끊기면 받은 조각 목록을 보고 빠진 조각만 다시 보내면 됨.
다 보내면 complete에서 SHA256을 확인하고, 작업을 만들 때 업로드 id로 넘기면 작업 입력으로 옮겨짐.

    <data>/uploads/<id>/
        meta.json       이름, 크기, SHA256, 받은 조각, 상태
        data            파일 내용 (만들 때 크기만큼 잡아 둠)
"""

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

from .jobs import DATA_DIR

UPLOADS_DIR = DATA_DIR / "uploads"
# 조각 크기. Cloudflare 요청 본문 제한(100MB)보다 넉넉히 작게 둠.
CHUNK_SIZE = 64 << 20
# 작업에 쓰이지 않은 업로드를 지우기까지의 시간
UPLOAD_TTL_S = 24 * 3600
# 업로드를 받은 뒤에도 남겨 둘 디스크 여유 (중간 결과와 학습 출력용)
DISK_RESERVE_BYTES = 10 << 30
HASH_BLOCK = 8 << 20
# 업로드 파일 이름에서 쓰는 글자 (나머지는 _로 바꿈)
SAFE_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")


class UploadError(Exception):
    """요청이 업로드 상태와 맞지 않음. status는 돌려줄 HTTP 상태 코드."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def safe_name(name):
    base = os.path.basename((name or "").replace("\\", "/")) or "file"
    return "".join(c if c in SAFE_NAME_CHARS else "_" for c in base)


@dataclass
class Upload:
    id: str
    name: str
    size: int
    sha256: str
    chunk_size: int = CHUNK_SIZE
    state: str = "receiving"  # receiving, complete
    received: list = field(default_factory=list)
    created: float = field(default_factory=time.time)

    @property
    def chunks(self):
        return max(1, -(-self.size // self.chunk_size))

    def chunk_length(self, index):
        return min(self.chunk_size, self.size - index * self.chunk_size)

    def view(self):
        return {**asdict(self), "chunks": self.chunks}


class UploadStore:
    """업로드 폴더를 관리함. 상태는 디스크에만 두므로 서버를 다시 켜도 이어서 받을 수 있음."""

    def __init__(self):
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _folder(self, upload_id):
        if not upload_id.isalnum():
            raise UploadError(404, "no such upload")
        return UPLOADS_DIR / upload_id

    def _save(self, upload):
        folder = self._folder(upload.id)
        temp = folder / "meta.json.tmp"
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(asdict(upload), f, indent=2)
        os.replace(temp, folder / "meta.json")

    def get(self, upload_id):
        try:
            with open(self._folder(upload_id) / "meta.json", encoding="utf-8") as f:
                return Upload(**json.load(f))
        except FileNotFoundError as exc:
            raise UploadError(404, "no such upload") from exc

    def data_path(self, upload):
        return self._folder(upload.id) / "data"

    def create(self, name, size, sha256):
        self.expire()
        sha256 = sha256.lower()
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise UploadError(422, "sha256 must be 64 hex digits")
        if size <= 0:
            raise UploadError(422, "size must be positive")
        free = shutil.disk_usage(UPLOADS_DIR).free
        if size > free - DISK_RESERVE_BYTES:
            raise UploadError(507, f"not enough disk space on the server ({free >> 20} MiB free)")
        upload = Upload(id=uuid.uuid4().hex[:12], name=safe_name(name), size=size, sha256=sha256)
        folder = self._folder(upload.id)
        folder.mkdir()
        with open(folder / "data", "wb") as f:
            f.truncate(size)
        self._save(upload)
        return upload

    def write_chunk(self, upload_id, index, data):
        upload = self.get(upload_id)
        if upload.state != "receiving":
            raise UploadError(409, "upload is already complete")
        if not 0 <= index < upload.chunks:
            raise UploadError(416, f"chunk index must be 0..{upload.chunks - 1}")
        expected = upload.chunk_length(index)
        if len(data) != expected:
            raise UploadError(422, f"chunk {index} must be {expected} bytes, got {len(data)}")
        with open(self.data_path(upload), "r+b") as f:
            f.seek(index * upload.chunk_size)
            f.write(data)
        # 같은 업로드의 조각이 동시에 와도 받은 목록이 빠지지 않도록 다시 읽고 고침
        with self._lock:
            upload = self.get(upload_id)
            if index not in upload.received:
                upload.received = sorted([*upload.received, index])
                self._save(upload)
        return upload

    def complete(self, upload_id):
        upload = self.get(upload_id)
        if upload.state == "complete":
            return upload
        missing = sorted(set(range(upload.chunks)) - set(upload.received))
        if missing:
            raise UploadError(409, f"missing chunks: {missing[:20]}")
        digest = hashlib.sha256()
        with open(self.data_path(upload), "rb") as f:
            while block := f.read(HASH_BLOCK):
                digest.update(block)
        if digest.hexdigest() != upload.sha256:
            # 어느 조각이 틀렸는지 알 수 없으므로 처음부터 다시 받게 함
            upload.received = []
            self._save(upload)
            raise UploadError(422, "sha256 does not match; send all chunks again")
        upload.state = "complete"
        self._save(upload)
        return upload

    def take(self, upload_ids, target_dir, start_index):
        """끝난 업로드들을 작업 입력 폴더로 옮김. 하나라도 끝나지 않았으면 아무것도 옮기지 않음."""
        uploads = [self.get(i) for i in upload_ids]
        for upload in uploads:
            if upload.state != "complete":
                raise UploadError(409, f"upload {upload.id} is not complete")
        for offset, upload in enumerate(uploads):
            os.replace(self.data_path(upload), target_dir / f"{start_index + offset:04d}_{upload.name}")
            self.delete(upload.id)

    def delete(self, upload_id):
        shutil.rmtree(self._folder(upload_id), ignore_errors=True)

    def expire(self):
        cutoff = time.time() - UPLOAD_TTL_S
        for meta in UPLOADS_DIR.glob("*/meta.json"):
            if meta.stat().st_mtime < cutoff:
                shutil.rmtree(meta.parent, ignore_errors=True)
