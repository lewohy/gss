"""작업 설정(JSON)을 스키마로 검사하고 빠진 값을 기본값으로 채움.

스키마는 schema/job-config.schema.json 하나만 씀. 클라이언트도 같은 파일을 보고 기본 설정을 만듦.
"""

import copy
import json
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "job-config.schema.json"


class ConfigError(ValueError):
    """설정이 스키마에 맞지 않음. 메시지는 클라이언트에 그대로 보냄."""


def load_schema():
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


SCHEMA = load_schema()
VALIDATOR = Draft202012Validator(SCHEMA)


def _fill_defaults(schema, value):
    """객체 속성 중 빠진 것을 스키마의 default로 채움. 하위 객체는 비어 있어도 만들어서 채움."""
    if schema.get("type") != "object":
        return value
    value = dict(value)
    for name, prop in schema.get("properties", {}).items():
        if name not in value:
            if prop.get("type") == "object":
                value[name] = {}
            elif "default" in prop:
                value[name] = copy.deepcopy(prop["default"])
            else:
                continue
        value[name] = _fill_defaults(prop, value[name])
    return value


def parse(text):
    """클라이언트가 보낸 설정 문자열을 검사하고 기본값을 채운 dict로 돌려줌."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config is not valid JSON: {exc}") from exc
    errors = sorted(VALIDATOR.iter_errors(raw), key=lambda e: list(e.path))
    if errors:
        lines = [f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message}" for e in errors]
        raise ConfigError("config does not match the schema:\n" + "\n".join(lines))
    config = _fill_defaults(SCHEMA, raw)
    if not any(config["output"].values()):
        raise ConfigError("output: at least one of ply, usdz, colmap must be true")
    return config
