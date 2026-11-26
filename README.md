# gss

**gss**(Gaussian Splatting Server)는 사진이나 비디오를 받아 3D Gaussian Splatting 장면을 만들어 주는 GPU 서버입니다.

1. 카메라 정렬: COLMAP 4.2.1 공식 빌드 (특징점은 SIFT 또는 LoMa, 정렬은 GLOMAP 전역 방식 또는 COLMAP 점진 방식)
2. 학습: 3DGRUT (3DGUT 또는 3DGRT, NVIDIA NuRec과 같은 학습 코드)
3. 결과: `.ply`, `.usdz`(USD ParticleField, Isaac Sim 5.0 이상), COLMAP 모델 `.zip` 중 요청한 것

## 서버 실행

GPU 호스트에 NVIDIA 드라이버와 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)이 있어야 합니다.
릴리스마다 버전이 고정된 `compose.yaml`이 R2의 `gss/<버전>/compose.yaml`에 올라갑니다.

호스트 포트는 열지 않고, 바깥에서는 [Cloudflare 터널](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/)로만 HTTPS로 들어옵니다.

1. Cloudflare 대시보드(Zero Trust > Networks > Tunnels)에서 터널을 만들고 토큰을 복사합니다.
2. 그 터널의 Public Hostname(예: `gss.example.com`)의 서비스를 `http://gss:8000`으로 둡니다.
3. GPU 호스트에서 실행합니다.

```sh
GSS_TOKEN=<긴 임의 문자열> CLOUDFLARE_TUNNEL_TOKEN=<터널 토큰> docker compose up -d
```

- 클라이언트는 `https://<Public Hostname>`으로 요청하고, 모든 요청에 `Authorization: Bearer <GSS_TOKEN>`을 보냅니다.
- Cloudflare를 거치는 요청은 본문 크기 제한이 있습니다 (Free, Pro 요금제는 100MB). 큰 비디오나 사진 묶음은 이 제한에 걸릴 수 있습니다.
- 처음 학습할 때 3DGRUT가 CUDA 커널을 빌드하느라 몇 분 더 걸립니다. 빌드 결과는 `gss-cache` 볼륨에 남습니다.

## 작업 보내기

설정(JSON)과 파일을 multipart 요청 하나로 보냅니다.
파일은 사진(`.jpg`, `.png`), 비디오(`.mp4`, `.mov` 등), 사진을 묶은 `.zip`을 섞어서 여러 개 보낼 수 있습니다.

```sh
curl -H "Authorization: Bearer $GSS_TOKEN" \
     -F 'config={"version": 1, "name": "fan", "alignment": {"features": "loma_b", "mapper": "glomap"}}' \
     -F files=@fan.mp4 \
     https://gss.example.com/v1/jobs
```

설정 형식은 [`schema/job-config.schema.json`](schema/job-config.schema.json)에 있습니다. 빠진 값은 기본값을 씁니다.

```json
{
  "version": 1,
  "name": "fan",
  "input": { "video_fps": 2, "max_image_size": 1600 },
  "alignment": { "features": "loma_b", "pairing": "sequential", "mapper": "glomap", "camera_model": "SIMPLE_RADIAL", "single_camera": true },
  "training": { "method": "3dgut", "strategy": "mcmc", "iterations": 30000 },
  "output": { "ply": true, "usdz": true, "colmap": false }
}
```

- `alignment.features`: `sift`, `loma_b`(256차원 기술자, 더 정확함), `loma_b128`(128차원, 더 빠름). LoMa 모델은 이미지에 들어 있습니다.
- `alignment.pairing`: 비디오처럼 순서가 있으면 `sequential`, 순서 없는 사진이면 `exhaustive`가 맞습니다.
- `output`: 형식마다 키가 하나라서 같은 형식을 두 번 요청할 수 없습니다. 하나 이상은 `true`여야 합니다.

## API

| 요청 | 내용 |
|---|---|
| `GET /v1/health` | 서버, COLMAP, 3DGRUT 버전과 GPU (토큰 없이 됨) |
| `GET /v1/schema` | 작업 설정 JSON Schema |
| `POST /v1/jobs` | 작업 만들기 (multipart: `config`, `files`) |
| `GET /v1/jobs` | 작업 목록 |
| `GET /v1/jobs/{id}` | 상태(`queued`, `running`, `done`, `failed`, `canceled`), 단계, 진행률, 결과 파일 목록 |
| `GET /v1/jobs/{id}/log?offset=N` | 로그의 N바이트 뒤부터. 다음 offset은 `X-Log-Offset` 헤더에 있습니다 |
| `GET /v1/jobs/{id}/outputs/{name}` | 결과 파일 받기 (`<name>.ply`, `<name>.usdz`, `<name>_colmap.zip`) |
| `POST /v1/jobs/{id}/cancel` | 취소 |
| `DELETE /v1/jobs/{id}` | 취소하고 작업 폴더 지우기 |

GPU 하나를 쓰므로 작업은 한 번에 하나씩 차례로 돕니다.

## 릴리스

`v*` 태그를 올리면 GitHub Actions가 이미지를 빌드해서 `ghcr.io/lewohy/gss:<버전>`으로 올리고,
그 버전으로 고정한 `compose.yaml`을 R2에 올립니다. 필요한 저장소 설정은 [`.github/workflows/release.yml`](.github/workflows/release.yml) 맨 위에 있습니다.

## 라이선스 참고

- COLMAP(BSD), 3DGRUT(Apache-2.0), LoMa 코드(MIT, 매처는 Apache-2.0)를 씁니다.
- LoMa 기본 가중치는 비상업 데이터셋이 섞인 데이터로 학습되었습니다. 상업적으로 쓸 때는 LoMa 저장소의 안내를 확인해야 합니다.
