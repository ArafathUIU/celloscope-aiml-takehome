"""Document ingestion and extraction API routes.

Phase 3.1 implements ingestion and validation. Phase 3.3 adds lab-report
extraction behind provider adapters. Phase 3.5 enriches the extraction
response with OCR provider, processing time, and preprocessing metadata.
"""

import logging
import time
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.adapters.factory import build_extraction_service
from app.api.schemas.document import (
    DocumentIngestionResponse,
    LabReportExtractionResponse,
)
from app.api.schemas.error import ErrorResponse
from app.core.config import settings
from app.services.document import DocumentService, DocumentValidationError
from app.services.extraction import ExtractionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["documents"])


def get_document_service() -> DocumentService:
    """Build the document ingestion service."""
    return DocumentService()


def get_extraction_service() -> ExtractionService:
    """Build the extraction service with configured providers."""
    return build_extraction_service(settings)


@router.post(
    "/documents/ingest",
    response_model=DocumentIngestionResponse,
    summary="Ingest and validate a document",
    description=(
        "Ingest and validate an uploaded document.\n\n"
        "**Supported formats:** PDF and common image formats (PNG, JPEG, "
        "TIFF, BMP, WEBP).\n\n"
        "**Maximum size:** 25 MB.\n\n"
        "The document is validated and its metadata returned. OCR and "
        "structured extraction are not performed here; use "
        "`POST /api/v1/documents/extract` for that."
    ),
    responses={
        status.HTTP_200_OK: {
            "model": DocumentIngestionResponse,
            "description": "Document accepted and validated",
        },
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": (
                "Validation failed (missing/empty file, unsupported extension "
                "or MIME type, unrecognized format, or invalid filename)."
            ),
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "Unexpected error during document ingestion.",
        },
    },
)
async def ingest_document(
    document: Annotated[
        UploadFile,
        File(
            description=(
                "PDF or image document to ingest. Supported formats: PDF, PNG, "
                "JPEG, TIFF, BMP, WEBP. Maximum size 25 MB."
            )
        ),
    ],
) -> DocumentIngestionResponse:
    """Ingest and validate an uploaded document.

    Accepts PDF and common image formats (PNG, JPEG, TIFF, BMP, WEBP). The
    document is validated, temporarily stored, and its metadata returned.
    OCR and structured extraction are not performed in this phase.
    """
    service = get_document_service()

    try:
        ingested = service.ingest(
            document.file,
            filename=document.filename,
            content_type=document.content_type,
        )
    except DocumentValidationError as exc:
        logger.warning("Document ingestion validation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during document ingestion")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed",
        ) from exc
    finally:
        await document.close()

    try:
        return DocumentIngestionResponse(
            id=ingested.id,
            filename=ingested.sanitized_filename,
            original_filename=ingested.original_filename,
            extension=ingested.extension,
            content_type=ingested.content_type,
            size_bytes=ingested.size_bytes,
            document_type=ingested.document_type,
            ingested_at=ingested.ingested_at,
        )
    finally:
        # The temporary copy is no longer needed once metadata has been
        # returned. Future phases will keep the file for OCR processing.
        service.cleanup(ingested)


@router.post(
    "/documents/extract",
    response_model=LabReportExtractionResponse,
    summary="Extract a structured lab report from a document",
    description=(
        "Extract a structured English lab report from an uploaded document.\n\n"
        "**Supported formats:** PDF and common image formats (PNG, JPEG, TIFF, "
        "BMP, WEBP).\n\n"
        "**Maximum size:** 25 MB.\n\n"
        "The document is preprocessed (when enabled), OCR'd, and the raw OCR "
        "text is passed to a lab-report extractor. The structured output is "
        "English; the raw OCR text is preserved verbatim, including any "
        "non-English text."
    ),
    responses={
        status.HTTP_200_OK: {
            "model": LabReportExtractionResponse,
            "description": "Successful extraction with raw OCR text and structured report",
        },
        status.HTTP_400_BAD_REQUEST: {
            "model": ErrorResponse,
            "description": (
                "Validation or extraction input error (missing/empty file, "
                "unsupported format, non-image/PDF document, or corrupted content)."
            ),
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": ErrorResponse,
            "description": "OCR or lab-report extraction provider failed.",
        },
    },
)
async def extract_lab_report(
    document: Annotated[
        UploadFile,
        File(
            description=(
                "PDF or image of an English-language lab report. Supported "
                "formats: PDF, PNG, JPEG, TIFF, BMP, WEBP. Maximum size 25 MB."
            )
        ),
    ],
) -> LabReportExtractionResponse:
    """Extract a structured English lab report from an uploaded document.

    Accepts PDFs and common image formats (PNG, JPEG, TIFF, BMP, WEBP). The
    document is preprocessed (when enabled), OCR'd, and the raw OCR text is
    passed to a lab-report extractor. The structured output is English; the raw
    OCR text is preserved verbatim, including any non-English text.
    """
    document_service = get_document_service()
    extraction_service = get_extraction_service()

    try:
        ingested = document_service.ingest(
            document.file,
            filename=document.filename,
            content_type=document.content_type,
        )
    except DocumentValidationError as exc:
        logger.warning("Document extraction validation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during document extraction")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document extraction failed",
        ) from exc
    finally:
        await document.close()

    if ingested.document_type not in {"image", "pdf"}:
        document_service.cleanup(ingested)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Extraction only supports image or PDF documents",
        )

    if ingested.temp_path is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Temporary document path is missing",
        )

    start_time = time.perf_counter()
    try:
        file_bytes = ingested.temp_path.read_bytes()
        if ingested.document_type == "pdf":
            result = await extraction_service.extract_pdf(file_bytes)
        else:
            result = await extraction_service.extract(file_bytes)
    except ValueError as exc:
        logger.warning("Document extraction input error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during lab-report extraction")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Lab report extraction failed",
        ) from exc
    finally:
        document_service.cleanup(ingested)

    processing_time = time.perf_counter() - start_time

    return LabReportExtractionResponse(
        filename=ingested.sanitized_filename,
        status="success",
        ocr_provider=settings.OCR_PROVIDER,
        processing_time_seconds=round(processing_time, 3),
        applied_preprocessing=extraction_service.preprocessing_operations
        if extraction_service.preprocess
        else [],
        raw_text=result.raw_text,
        report=result.report.model_dump(),
    )
