""".env의 설정으로 PostgreSQL에 연결합니다. 비밀번호는 코드에 넣지 않습니다."""
import logging
import os
from pathlib import Path
from collections.abc import Generator

from dotenv import load_dotenv
from fastapi import HTTPException
import psycopg
from psycopg.rows import dict_row

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
logger = logging.getLogger(__name__)


def connection_options(*, read_only: bool = True) -> dict:
    database = os.getenv("PGDATABASE", "").strip()
    user = os.getenv("PGUSER", "").strip()
    if not database or not user or database == "your_database" or user == "your_user":
        raise HTTPException(503, "프로젝트의 .env에 PGDATABASE와 PGUSER를 설정해 주세요.")
    try:
        port = int(os.getenv("PGPORT", "5432"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise HTTPException(503, ".env의 PGPORT를 확인해 주세요.") from None
    return {
        "host": os.getenv("PGHOST", "localhost"),
        "port": port,
        "dbname": database,
        "user": user,
        "password": os.getenv("PGPASSWORD", ""),
        "sslmode": os.getenv("PGSSLMODE", "prefer"),
        "connect_timeout": 5,
        "row_factory": dict_row,
        # GET은 조회 전용, 저장 엔드포인트만 쓰기 연결을 사용합니다.
        "options": f"-c default_transaction_read_only={'on' if read_only else 'off'} -c statement_timeout=5000",
    }


def get_connection() -> Generator[psycopg.Connection, None, None]:
    options = connection_options()
    try:
        with psycopg.connect(**options) as connection:
            yield connection
    except psycopg.Error as error:
        # DB 오류 원문에는 연결 정보가 포함될 수 있어 응답·로그에 내보내지 않습니다.
        logger.warning("Database operation failed (%s)", type(error).__name__)
        raise HTTPException(
            503,
            "DB 조회에 실패했습니다. .env의 연결 설정과 cdss_demo 테이블을 확인해 주세요.",
        ) from None


def get_write_connection() -> Generator[psycopg.Connection, None, None]:
    """개발용 가상 입원정보의 퇴원 예정일 저장에 사용합니다."""
    options = connection_options(read_only=False)
    try:
        with psycopg.connect(**options) as connection:
            yield connection
    except psycopg.Error as error:
        logger.warning("Database save failed (%s)", type(error).__name__)
        raise HTTPException(
            503,
            "DB 저장에 실패했습니다. 연결 상태와 cdss_demo 테이블의 수정 권한을 확인해 주세요.",
        ) from None
