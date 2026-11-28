"""Error handlers that never leak document content or stack traces.

FastAPI's default RequestValidationError response echoes the invalid input
back to the client — for this application that could be document text, so it
is replaced with a generic message.
"""

import secrets
import traceback
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..utils.safe_logging import get_safe_logger

logger = get_safe_logger(__name__)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": "Invalid request."})

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        # A short reference ties the user's screen to the log line. The log
        # records WHERE it failed (file:line), never the exception message,
        # which can quote document content.
        reference = secrets.token_hex(3)
        logger.error(
            "unhandled_error",
            ref=reference,
            error_type=type(exc).__name__,
            where=_where(exc),
            path=request.url.path,
        )
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error.", "ref": reference}
        )


def _where(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)[-4:]
    return " <- ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(frames))
