"""한 작업의 복원 단계: 입력 준비 → 특징점 → 매칭 → 정렬 → 왜곡 보정 → 학습 → 결과 정리.

외부 프로그램(COLMAP, ffmpeg, 3DGRUT)은 하위 프로세스로 돌리고 출력은 작업의 log.txt에 모음.
진행률은 단계별 비중(STAGES)으로 나누고, 학습 중에는 3DGRUT 진행 줄의 step 값으로 채움.
"""

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from . import center_points

COLMAP = os.environ.get("GSS_COLMAP", "colmap")
FFMPEG = os.environ.get("GSS_FFMPEG", "ffmpeg")
GRUT_DIR = Path(os.environ.get("GSS_3DGRUT_DIR", "/opt/3dgrut"))
GRUT_PYTHON = Path(os.environ.get("GSS_3DGRUT_PYTHON", str(GRUT_DIR / ".venv" / "bin" / "python")))

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
ZIP_SUFFIXES = (".zip",)
MIN_IMAGES = 3
JPEG_QUALITY = 95

# (단계 이름, 전체 진행률에서 차지하는 비중)
STAGES = (
    ("prepare", 0.05),
    ("features", 0.10),
    ("matching", 0.10),
    ("mapping", 0.15),
    ("undistort", 0.05),
    ("training", 0.50),
    ("export", 0.05),
)
FEATURE_TYPES = {"sift": None, "loma_b": "LOMA_B", "loma_b128": "LOMA_B128"}
MATCHER_TYPES = {"sift": None, "loma_b": "LOMA_B", "loma_b128": "LOMA_B128"}
MAPPER_COMMANDS = {"glomap": "global_mapper", "colmap": "mapper"}

# 3DGRUT는 rich 진행 줄에 "step: N"을 씀. 터미널이 아니어도 그리도록 환경 변수로 터미널인 척함.
STEP_PATTERN = re.compile(r"step:\s*(\d+)")
ANSI_PATTERN = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
GRUT_ENV = {"TTY_COMPATIBLE": "1", "TTY_INTERACTIVE": "1", "FORCE_COLOR": "1", "COLUMNS": "200"}


class StageError(RuntimeError):
    """단계가 실패함. 메시지는 작업 상태에 그대로 보임."""


class Progress:
    def __init__(self, job):
        self.job = job
        self.offsets = {}
        total = 0.0
        for name, weight in STAGES:
            self.offsets[name] = (total, weight)
            total += weight

    def begin(self, stage, message=""):
        self.job.check_canceled()
        start, _ = self.offsets[stage]
        self.job.log(f"[gss] === {stage} ===")
        self.job.update(stage=stage, progress=round(start, 4), message=message)

    def within(self, stage, fraction):
        start, weight = self.offsets[stage]
        self.job.update(progress=round(start + weight * min(max(fraction, 0.0), 1.0), 4))


def run(job, args, cwd=None, env=None, on_text=None):
    """외부 프로그램을 돌리고 출력을 로그에 씀. 실패하거나 취소되면 예외를 냄.

    on_text가 있으면 줄(\\r로 덮어쓰는 진행 줄 포함)마다 ANSI 색을 지운 글자를 넘김.
    """
    job.check_canceled()
    job.log("[gss] $ " + " ".join(str(a) for a in args))
    process = subprocess.Popen(
        [str(a) for a in args],
        cwd=cwd,
        env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    job.process = process
    pending = b""
    with open(job.log_path, "ab") as log:
        while True:
            chunk = process.stdout.read1(65536)
            if not chunk:
                break
            pending += chunk
            # \r로 덮어쓰는 진행 줄은 로그에 남기지 않고 진행률 계산에만 씀
            *parts, pending = re.split(rb"(\r|\n)", pending)
            for i in range(0, len(parts) - 1, 2):
                text, sep = parts[i], parts[i + 1]
                if sep == b"\n":
                    log.write(text + b"\n")
                if on_text:
                    on_text(ANSI_PATTERN.sub("", text.decode("utf-8", "replace")))
        if pending:
            log.write(pending + b"\n")
    code = process.wait()
    job.process = None
    job.check_canceled()
    if code != 0:
        raise StageError(f"{Path(str(args[0])).name} {args[1] if len(args) > 1 else ''} failed (exit code {code})")


# --- 입력 준비 ---


def _save_image(source, target_dir, max_size):
    """사진을 방향을 바로잡고 크기를 줄여 JPEG로 저장함 (COLMAP과 3DGRUT가 같은 사진을 씀)."""
    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max_size and max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.LANCZOS)
        target = target_dir / f"{len(list(target_dir.iterdir())):05d}_{source.stem}.jpg"
        img.save(target, quality=JPEG_QUALITY)


def _safe_extract(archive, target):
    """zip 안의 경로가 target 밖을 가리키면 거절함."""
    root = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            path = (target / member.filename).resolve()
            if not path.is_relative_to(root):
                raise StageError(f"zip entry escapes the folder: {member.filename}")
        z.extractall(target)


def prepare_inputs(job, config, images_dir, progress):
    """받은 파일에서 학습용 사진 폴더를 만듦. 비디오는 프레임을 뽑고 zip은 풀어서 사진만 씀."""
    progress.begin("prepare", "preparing images")
    images_dir.mkdir(parents=True, exist_ok=True)
    max_size = config["input"]["max_image_size"]
    staging = job.work_dir / "staging"
    staging.mkdir(exist_ok=True)
    sources = sorted(job.input_dir.iterdir())
    for index, source in enumerate(sources):
        suffix = source.suffix.lower()
        if suffix in ZIP_SUFFIXES:
            target = staging / f"zip_{index}"
            _safe_extract(source, target)
            sources_in_zip = sorted(p for p in target.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            for image in sources_in_zip:
                _save_image(image, images_dir, max_size)
        elif suffix in VIDEO_SUFFIXES:
            frames = staging / f"video_{index}"
            frames.mkdir()
            fps = config["input"]["video_fps"]
            run(job, [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", source, "-vf", f"fps={fps}",
                      "-qscale:v", "2", frames / f"{source.stem}_%05d.jpg"])  # fmt: skip
            for image in sorted(frames.iterdir()):
                _save_image(image, images_dir, max_size)
        elif suffix in IMAGE_SUFFIXES:
            _save_image(source, images_dir, max_size)
        else:
            job.log(f"[gss] skipped unsupported file: {source.name}")
        progress.within("prepare", (index + 1) / len(sources))
    shutil.rmtree(staging, ignore_errors=True)
    count = len(list(images_dir.iterdir()))
    job.log(f"[gss] {count} images ready")
    if count < MIN_IMAGES:
        raise StageError(f"need at least {MIN_IMAGES} images, got {count}")
    return count


# --- 카메라 정렬 ---


def _largest_model(sparse_dir):
    """정렬 결과 폴더가 여럿이면 사진이 가장 많이 들어간(images.bin이 가장 큰) 모델을 고름."""
    models = [p for p in sparse_dir.iterdir() if (p / "images.bin").exists()]
    if not models:
        raise StageError("camera alignment produced no model (too few matches between images?)")
    return max(models, key=lambda p: (p / "images.bin").stat().st_size)


def align_cameras(job, config, images_dir, progress):
    """COLMAP으로 카메라를 정렬하고 PINHOLE로 왜곡을 보정한 폴더(dense/images, dense/sparse/0)를 돌려줌."""
    alignment = config["alignment"]
    work = job.work_dir
    database = work / "database.db"
    features = alignment["features"]

    progress.begin("features", f"extracting {features} features")
    args = [COLMAP, "feature_extractor", "--database_path", database, "--image_path", images_dir,
            "--ImageReader.camera_model", alignment["camera_model"],
            "--ImageReader.single_camera", "1" if alignment["single_camera"] else "0"]  # fmt: skip
    if FEATURE_TYPES[features]:
        args += ["--FeatureExtraction.type", FEATURE_TYPES[features]]
    run(job, args)

    progress.begin("matching", f"{alignment['pairing']} matching")
    args = [COLMAP, f"{alignment['pairing']}_matcher", "--database_path", database]
    if MATCHER_TYPES[features]:
        args += ["--FeatureMatching.type", MATCHER_TYPES[features]]
    run(job, args)

    progress.begin("mapping", f"{alignment['mapper']} mapping")
    sparse = work / "sparse"
    sparse.mkdir(exist_ok=True)
    run(job, [COLMAP, MAPPER_COMMANDS[alignment["mapper"]], "--database_path", database,
              "--image_path", images_dir, "--output_path", sparse])  # fmt: skip
    model = _largest_model(sparse)

    progress.begin("undistort", "undistorting to PINHOLE")
    dense = work / "dense"
    run(job, [COLMAP, "image_undistorter", "--image_path", images_dir, "--input_path", model,
              "--output_path", dense, "--output_type", "COLMAP"])  # fmt: skip
    # image_undistorter는 dense/sparse/*.bin에 쓰지만 3DGRUT는 sparse/0/을 읽음
    target = dense / "sparse" / "0"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        source = dense / "sparse" / name
        if source.exists():
            shutil.move(source, target / name)
    return dense


# --- 학습 ---


def train(job, config, dense, outputs, progress):
    """3DGRUT로 학습하고 요청한 형식(ply, usdz)으로 outputs에 내보냄."""
    training = config["training"]
    output = config["output"]
    name = config["name"]
    iterations = training["iterations"]
    suffix = "_mcmc" if training["strategy"] == "mcmc" else ""
    progress.begin("training", f"training {training['method']} ({iterations} steps)")

    def on_text(text):
        match = STEP_PATTERN.search(text)
        if match:
            progress.within("training", int(match.group(1)) / iterations)

    args = [GRUT_PYTHON, "train.py", f"--config-name=apps/colmap_{training['method']}{suffix}.yaml",
            f"path={dense}", f"out_dir={job.work_dir / 'runs'}", f"experiment_name={name}",
            f"n_iterations={iterations}", "dataset.downsample_factor=1",
            f"export_ply.enabled={str(output['ply']).lower()}", f"export_ply.path={outputs / (name + '.ply')}",
            f"export_usd.enabled={str(output['usdz']).lower()}", f"export_usd.path={outputs / (name + '.usdz')}",
            "export_usd.format=standard"]  # fmt: skip
    if training["center_points"]:
        init = job.work_dir / "init_points.ply"
        try:
            center, radius = center_points.build(dense / "sparse" / "0", init, training["center_points"])
        except ValueError as exc:
            raise StageError(str(exc)) from exc
        job.log(f"[gss] added {training['center_points']} random start points within {radius:.3f} of "
                f"({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")  # fmt: skip
        args += ["initialization=fused_point_cloud", f"initialization.fused_point_cloud_path={init}"]
    # 3DGRUT 설치 스크립트는 slangc를 venv의 bin에 넣고, 학습 중 커널을 빌드할 때 PATH에서 찾음.
    # venv를 활성화하지 않고 python을 바로 부르므로 그 bin을 PATH 앞에 넣음.
    path = os.pathsep.join((str(GRUT_PYTHON.parent), os.environ.get("PATH", "")))
    run(job, args, cwd=GRUT_DIR, env={**GRUT_ENV, "PATH": path}, on_text=on_text)


def export_colmap(dense, outputs, name):
    """왜곡 보정한 카메라와 점(sparse/0)을 zip으로 묶음. 사진은 크므로 넣지 않음."""
    archive = outputs / f"{name}_colmap.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((dense / "sparse" / "0").iterdir()):
            z.write(path, f"sparse/0/{path.name}")


def run_job(job):
    config = job.config()
    progress = Progress(job)
    outputs = job.output_dir
    images = job.work_dir / "images"
    prepare_inputs(job, config, images, progress)
    dense = align_cameras(job, config, images, progress)
    if config["output"]["ply"] or config["output"]["usdz"]:
        train(job, config, dense, outputs, progress)
    progress.begin("export", "collecting outputs")
    if config["output"]["colmap"]:
        export_colmap(dense, outputs, config["name"])
    files = sorted(p.name for p in outputs.iterdir() if p.is_file())
    missing = [kind for kind in ("ply", "usdz") if config["output"][kind] and f"{config['name']}.{kind}" not in files]
    if missing:
        raise StageError(f"training finished but did not write: {', '.join(missing)}")
    job.update(outputs=files, message=f"{len(files)} output file(s)")
