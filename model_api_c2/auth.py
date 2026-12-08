from pathlib import Path
import secrets
import os

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

KEY_PATH = Path(__file__).resolve().parent / ".api_key"
API_KEY = os.environ.get("HF_API_KEY")
if API_KEY is None:
    API_KEY = KEY_PATH.read_text()
API_KEY = API_KEY.strip()

if not API_KEY:
    raise RuntimeError("API key is empty")

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


def verify_api_key(
    api_key: str | None = Security(api_key_header)
):
    if api_key is None or not secrets.compare_digest(
        api_key.encode("utf-8"),
        API_KEY.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )
