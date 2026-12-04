"""
┌──────────────────────────────────────────────────────────────────────────────┐
│ @author: System                                                              │
│ @file: responses.py                                                           │
│ Generic response schemas for Swagger documentation                           │
│ Creation date: December 2025                                                  │
├──────────────────────────────────────────────────────────────────────────────┤
│ @copyright © Evolution API 2025. All rights reserved.                        │
│ Licensed under the Apache License, Version 2.0                               │
└──────────────────────────────────────────────────────────────────────────────┘
"""

from typing import Any, Literal, Optional, Generic, TypeVar, List, Union
from pydantic import BaseModel, Field
from pydantic.generics import GenericModel
from src.utils.response import MetaInfo, MetaInfoPagination, ErrorInfo, MetaInfoError

# Type variable for generic responses
T = TypeVar('T')


class SuccessResponse(GenericModel, Generic[T]):
    """
    Standard success response wrapper.
    """
    success: bool = Field(True, description="Success indicator")
    data: T = Field(..., description="Response payload")
    meta: MetaInfo = Field(..., description="Metadata")
    message: Optional[str] = Field(None, description="Optional success message")


class PaginatedResponse(GenericModel, Generic[T]):
    """
    Generic paginated response schema for Swagger documentation.
    
    This schema wraps the standardized paginated response format used by paginated_response().
    """
    success: bool = Field(True, description="Success indicator")
    data: List[T] = Field(..., description="List of items for current page")
    meta: MetaInfoPagination = Field(..., description="Metadata including pagination")
    message: Optional[str] = Field(None, description="Optional success message")


class JSONRPCErrorDetail(BaseModel):
    """JSON-RPC 2.0 error object"""
    code: int = Field(..., description="JSON-RPC error code")
    message: str = Field(..., description="Short description of the error")
    data: Optional[Any] = Field(None, description="Additional error details")


class JSONRPCErrorResponse(BaseModel):
    """
    JSON-RPC 2.0 error body returned by POST /a2a/{agent_id}.

    The frame sits at the top level and carries no processor envelope
    (success/meta). id echoes the request id, or null when it is unreadable.
    """
    jsonrpc: Literal["2.0"] = Field(..., description="JSON-RPC version")
    id: Optional[Union[str, int, float]] = Field(..., description="Request id, or null")
    error: JSONRPCErrorDetail = Field(..., description="JSON-RPC error object")


class ErrorResponse(BaseModel):
    """
    Standard error response schema matching error_response() return format.
    
    This schema matches the structure returned by error_response() function,
    which always uses ErrorInfo for the error field.
    """
    success: bool = Field(False, description="Success indicator")
    error: ErrorInfo = Field(..., description="Error information")
    meta: MetaInfoError = Field(..., description="Metadata")
