# syntax=docker/dockerfile:1.7
#
# gss 이미지: COLMAP(GLOMAP, LoMa 포함) + 3DGRUT + gss 서버.
# 빌드: docker build -f docker/Dockerfile -t gss .   (레포 루트에서)
#
# 버전은 여기서만 고침. CUDA는 3DGRUT가 지원하는 버전이어야 함 (3DGRUT scripts/cuda_helper.sh 참고).

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04
ARG UV_VERSION=0.13.10

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------------------
# COLMAP 빌드 (공식 docker/Dockerfile을 따르되 GUI와 OpenGL은 끔)
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS colmap-build

ARG COLMAP_VERSION=4.2.1
# 빌드할 GPU 세대 (Turing ~ Blackwell). 빌드 러너에는 GPU가 없으므로 직접 정함.
ARG CUDA_ARCHITECTURES="75;80;86;89;90;120"
ENV DEBIAN_FRONTEND=noninteractive

# 권장 패키지도 설치함 (공식과 같음). MKL BLAS를 찾으려면 권장 패키지로 따라오는 Intel OpenMP가 필요함.
RUN apt-get update && apt-get install -y \
        git ca-certificates cmake ninja-build build-essential \
        libboost-program-options-dev libboost-graph-dev libboost-system-dev \
        libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
        libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev \
        libglew-dev libcgal-dev libceres-dev libcurl4-openssl-dev libssl-dev libmkl-full-dev \
    && rm -rf /var/lib/apt/lists/*
# OPENGL_ENABLED=OFF여도 COLMAP CMake가 OpenGL과 GLEW를 필수로 찾으므로 libglew-dev(OpenGL 개발 파일 포함)를 넣음.
# Ubuntu의 OpenImageIO CMake 설정이 OpenCV 폴더를 요구함 (공식 Dockerfile과 같음)
RUN mkdir -p /usr/include/opencv4

RUN git clone --depth 1 --branch ${COLMAP_VERSION} https://github.com/colmap/colmap.git /colmap
RUN cmake -S /colmap -B /colmap/build -GNinja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
        -DCMAKE_INSTALL_PREFIX=/colmap-install \
        -DBLA_VENDOR=Intel10_64lp \
        -DGUI_ENABLED=OFF \
        -DOPENGL_ENABLED=OFF \
        -DCCACHE_ENABLED=OFF \
    && cmake --build /colmap/build --target install \
    && rm -rf /colmap/build

# ---------------------------------------------------------------------------
# 실행 이미지. 3DGRUT는 학습할 때 CUDA 커널을 JIT 빌드하므로 devel 이미지를 씀.
# LoMa(ONNX Runtime CUDA)는 cuDNN이 필요해서 cudnn 이미지를 씀.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu${UBUNTU_VERSION}

ARG GRUT_VERSION=v1.1.0
# 3DGRUT CUDA 확장을 빌드할 GPU 세대 (GPU 없이 빌드하므로 직접 정함)
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
ARG GSS_VERSION=dev

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility \
    EGL_PLATFORM=surfaceless \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}

# COLMAP 실행 라이브러리, ffmpeg(비디오 프레임), 3DGRUT 빌드 도구
RUN apt-get update && apt-get install -y --no-install-recommends \
        libboost-program-options1.83.0 libomp5 libmetis5 libceres4t64 libopenimageio2.4t64 \
        libgoogle-glog0v6t64 libcurl4 libssl3t64 libsqlite3-0 libgmp10 libmpfr6 \
        libglew2.2 libgl1 libopengl0 \
        libmkl-locale libmkl-intel-lp64 libmkl-intel-thread libmkl-core \
        ffmpeg git curl wget ca-certificates build-essential libgl1-mesa-dev libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=colmap-build /colmap-install/ /usr/local/
RUN ldconfig && colmap help > /dev/null

# LoMa ONNX 모델을 COLMAP 다운로드 캐시(~/.cache/colmap/<sha256>-<이름>)에 미리 넣어 둠.
# 이름과 SHA256은 COLMAP src/colmap/feature/resources.h와 같아야 함.
ARG LOMA_URL=https://github.com/davnords/storage/releases/download/loma
ARG LOMA_DETECTOR_SHA=b6af99c5e730034ac9b675d1ebe05d0679af4569a3c26f10a6a50f91e02dc512
ARG LOMA_B_DESCRIPTOR_SHA=5a7b9eaf7425d4513c5d7feae86080bae7ed3aceae7fb1b9f059d0752e2ad564
ARG LOMA_B_MATCHER_SHA=ba5a2773b29cace19f1240e14e5a080cca3eaf9f69a7adb829a1d470557001c7
ARG LOMA_B128_DESCRIPTOR_SHA=82660a364299013618fe649092ebc4f617559f6a77e1ab5a3412be62a47ddc2d
ARG LOMA_B128_MATCHER_SHA=e71ad490d13713374433a7ef99a7b4f4877d09338e40f347b7e64cc90150ee16
RUN set -eu; cache=/root/.cache/colmap; mkdir -p "$cache"; \
    for entry in \
        "loma_detector.onnx $LOMA_DETECTOR_SHA" \
        "loma_descriptor_dedode_g.onnx $LOMA_B_DESCRIPTOR_SHA" \
        "loma_matcher_B.onnx $LOMA_B_MATCHER_SHA" \
        "loma_descriptor_dedode_b.onnx $LOMA_B128_DESCRIPTOR_SHA" \
        "loma_matcher_B128.onnx $LOMA_B128_MATCHER_SHA"; do \
        set -- $entry; \
        curl -fsSL -o "$cache/$2-$1" "$LOMA_URL/$1"; \
        echo "$2  $cache/$2-$1" | sha256sum -c -; \
    done

# uv (3DGRUT 설치 스크립트와 gss 서버가 씀)
COPY --from=uv /uv /uvx /usr/local/bin/

# 3DGRUT: 하위 모듈(tiny-cuda-nn 등)이 필요해서 git으로 받음. 설치 스크립트가 .venv를 만듦.
RUN git clone --recursive --depth 1 --branch ${GRUT_VERSION} https://github.com/nv-tlabs/3dgrut.git /opt/3dgrut \
    && cd /opt/3dgrut && bash ./install_env_uv.sh 3dgrut \
    && rm -rf /root/.cache/uv

# gss 서버 (가벼운 별도 venv)
COPY pyproject.toml README.md /opt/gss/
COPY schema /opt/gss/schema
COPY gss /opt/gss/gss
RUN uv venv /opt/gss/.venv --python 3.12 \
    && uv pip install --python /opt/gss/.venv/bin/python -e /opt/gss \
    && rm -rf /root/.cache/uv

ENV GSS_VERSION=${GSS_VERSION} \
    GSS_3DGRUT_VERSION=${GRUT_VERSION} \
    GSS_DATA_DIR=/data \
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions
VOLUME ["/data", "/cache"]
WORKDIR /opt/gss
EXPOSE 8000
CMD ["/opt/gss/.venv/bin/uvicorn", "gss.app:app", "--host", "0.0.0.0", "--port", "8000"]
