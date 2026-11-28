"""정렬 결과의 점에 카메라가 바라보는 곳 주변의 무작위 점을 더해 학습 시작 점 구름(.ply)을 만듦.

3DGRUT는 시작 점 근처에서만 가우시안을 늘리거나 옮기므로, 정렬이 점을 하나도 못 만든 곳(투명한 유리처럼
특징점이 없는 물체)에는 가우시안이 생기지 않음. 카메라가 둘러싸고 바라보는 가운데를 무작위 점으로 채워 두면
학습이 그곳에도 가우시안을 둘 수 있음.
"""

import math
import random
import struct

# 무작위 점을 채울 구의 반지름. 카메라에서 바라보는 지점까지 거리(중앙값)에 곱함.
RADIUS_RATIO = 0.5
# 무작위 점의 처음 색(회색). 학습이 바로 바꾸므로 시작값일 뿐임.
POINT_RGB = (128, 128, 128)
# 같은 설정이면 같은 점이 나오도록 고정한 시드
SEED = 0


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras(images_bin):
    """images.bin에서 사진마다 (카메라 중심, 바라보는 방향)을 읽음."""
    cameras = []
    with open(images_bin, "rb") as f:
        (count,) = _read(f, "Q")
        for _ in range(count):
            _, qw, qx, qy, qz, tx, ty, tz, _ = _read(f, "idddddddi")
            while f.read(1) != b"\0":
                pass
            (num_points,) = _read(f, "Q")
            f.seek(24 * num_points, 1)
            # 월드→카메라 회전 R의 행이 카메라 축이고, 중심은 -Rᵀt임
            r = (
                (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)),
                (2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)),
                (2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)),
            )
            t = (tx, ty, tz)
            center = tuple(-sum(r[k][i] * t[k] for k in range(3)) for i in range(3))
            cameras.append((center, r[2]))
    return cameras


def read_points(points_bin):
    """points3D.bin에서 점 위치와 색을 읽음."""
    points = []
    with open(points_bin, "rb") as f:
        (count,) = _read(f, "Q")
        for _ in range(count):
            _, x, y, z, red, green, blue, _ = _read(f, "QdddBBBd")
            (track,) = _read(f, "Q")
            f.seek(8 * track, 1)
            points.append(((x, y, z), (red, green, blue)))
    return points


def _solve3(a, b):
    """3x3 연립방정식을 크라메르 공식으로 풂."""

    def det(m):
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    d = det(a)
    if abs(d) < 1e-12:
        return None
    result = []
    for col in range(3):
        m = [list(row) for row in a]
        for row in range(3):
            m[row][col] = b[row]
        result.append(det(m) / d)
    return tuple(result)


def look_at_point(cameras):
    """모든 카메라의 시선(직선)에 가장 가까운 점을 최소제곱으로 구함. 시선이 거의 평행하면 None."""
    a = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for center, direction in cameras:
        for i in range(3):
            for j in range(3):
                # (I - ddᵀ)를 더함. 이 행렬은 시선에 수직인 성분만 남김.
                value = (1.0 if i == j else 0.0) - direction[i] * direction[j]
                a[i][j] += value
                b[i] += value * center[j]
    return _solve3(a, b)


def _random_in_ball(rng, center, radius):
    while True:
        p = [rng.uniform(-1.0, 1.0) for _ in range(3)]
        if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0:
            return tuple(c + radius * v for c, v in zip(center, p, strict=True))


def write_ply(path, points):
    """위치와 색만 있는 binary PLY를 씀 (3DGRUT fused_point_cloud 초기화가 읽는 형식)."""
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for (x, y, z), (red, green, blue) in points:
            f.write(struct.pack("<fffBBB", x, y, z, red, green, blue))


def build(sparse_dir, target, count):
    """sparse_dir의 정렬 결과 점에 무작위 점 count개를 더해 target(.ply)에 씀. (중심, 반지름)을 돌려줌."""
    cameras = read_cameras(sparse_dir / "images.bin")
    center = look_at_point(cameras)
    if center is None:
        raise ValueError("camera view directions are nearly parallel, so there is no common center")
    distances = sorted(math.dist(c, center) for c, _ in cameras)
    radius = distances[len(distances) // 2] * RADIUS_RATIO
    rng = random.Random(SEED)
    points = read_points(sparse_dir / "points3D.bin")
    points += [(_random_in_ball(rng, center, radius), POINT_RGB) for _ in range(count)]
    write_ply(target, points)
    return center, radius
