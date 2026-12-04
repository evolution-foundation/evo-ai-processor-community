"""
┌──────────────────────────────────────────────────────────────────────────────┐
│ @author: Danilo Leone                                                              │
│ @file: exception_handlers.py                                                 │
│ Global exception handlers for FastAPI to convert to standardized format      │
│ Creation date: January 2025                                                  │
├──────────────────────────────────────────────────────────────────────────────┤
│ @copyright © Evolution API 2025. All rights reserved.                        │
│ Licensed under the Apache License, Version 2.0                               │
└──────────────────────────────────────────────────────────────────────────────┘
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import HTTPException
from fastapi.responses import JSONResponse
from src.config.settings import settings
from src.core.exceptions import BaseAPIException
from src.core.error_codes import (
    VALIDATION_ERROR,
    UNAUTHORIZED,
    FORBIDDEN,
    NOT_FOUND,
    INTERNAL_ERROR,
    BAD_REQUEST,
    CONFLICT,
    EXTERNAL_SERVICE_ERROR,
    TIMEOUT_ERROR
)
from src.utils.logger import setup_logger
from src.utils.response import error_response

logger = setup_logger(__name__)


def map_status_to_error_code(status_code: int) -> str:
    """
    Map HTTP status code to standardized error code
    
    Args:
        status_code: HTTP status code
    
    Returns:
        Standardized error code string
    """
    status_mapping = {
        400: BAD_REQUEST,
        401: UNAUTHORIZED,
        403: FORBIDDEN,
        404: NOT_FOUND,
        409: CONFLICT,
        422: VALIDATION_ERROR,
        500: INTERNAL_ERROR,
        502: EXTERNAL_SERVICE_ERROR,
        503: EXTERNAL_SERVICE_ERROR,
        504: TIMEOUT_ERROR,
    }
    
    return status_mapping.get(status_code, INTERNAL_ERROR)


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """
    Global handler for HTTPException to convert to standardized error format
    
    Args:
        request: FastAPI request object
        exc: HTTPException instance
    
    Returns:
        JSONResponse with standardized error format
    """
    # Extract error code from exception detail if it's a dict (BaseAPIException)
    error_code = map_status_to_error_code(exc.status_code)
    error_message = str(exc.detail)
    error_details = None
    
    # Check if detail is a dict (from BaseAPIException)
    if isinstance(exc.detail, dict):
        error_code = exc.detail.get("error_code", error_code)
        error_message = exc.detail.get("error", error_message)
        error_details = exc.detail.get("details")
    
    return error_response(
        request,
        code=error_code,
        message=error_message,
        details=error_details,
        status_code=exc.status_code
    )


async def base_api_exception_handler(request: Request, exc: BaseAPIException) -> JSONResponse:
    """
    Handler for BaseAPIException to convert to standardized error format
    
    Args:
        request: FastAPI request object
        exc: BaseAPIException instance
    
    Returns:
        JSONResponse with standardized error format
    """
    # Extract error code from exception (stored as attribute)
    error_code = getattr(exc, 'error_code', None)
    if not error_code:
        error_code = map_status_to_error_code(exc.status_code)
    
    error_message = str(exc.detail.get("error", exc.detail)) if isinstance(exc.detail, dict) else str(exc.detail)
    error_details = exc.detail.get("details") if isinstance(exc.detail, dict) else None
    
    return error_response(
        request,
        code=error_code,
        message=error_message,
        details=error_details,
        status_code=exc.status_code
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler for any unhandled exception.

    The message is fixed; the exception text and traceback stay in the server
    log. The class name is returned only when DEBUG is on, so production bodies
    do not fingerprint the stack.
    """
    # One line only: ServerErrorMiddleware re-raises after this handler, so the
    # ASGI server logs the traceback.
    logger.error(f"Unhandled {type(exc).__name__} on {request.method} {request.url.path}")

    details = None
    if settings.DEBUG:
        exc_module = type(exc).__module__
        exc_name = type(exc).__name__
        details = {
            "error_class": (
                f"{exc_module}.{exc_name}" if exc_module and exc_module != "builtins" else exc_name
            )
        }

    return error_response(
        request,
        code=INTERNAL_ERROR,
        message="An internal error occurred while processing the request.",
        details=details,
        status_code=500,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Install the error handlers of the API on an application."""
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(BaseAPIException, base_api_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)
