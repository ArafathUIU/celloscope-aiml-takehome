"""Document ingestion and extraction API routes.

Phase 3.1 implements ingestion and validation. Phase 3.3 adds lab-report
extraction behind provider adapters.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.adapters.factory import build_extraction_provider, build_ocr_provider
from app.api.schemas.document import (
    DocumentIngestionResponse,
    LabReportExtractionResponse,
)
from app.core.config import settings
from app.models.document import ExtractionResult
from app.services.document import DocumentService, DocumentValidationError
from app.services.extraction import ExtractionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["documents"])


def get_document_service() -> DocumentService:
    """Build the document ingestion service."""
    return DocumentService()


def get_extraction_service() -> ExtractionService:
    """Build the extraction service with configured providers."""
    return ExtractionService(
        ocr_provider=build_ocr_provider(settings),
        extractor=build_extraction_provider(settings),
    )


@router.post("/documents/ingest", response_model=DocumentIngestionResponse)
async def ingest_document(
    document: Annotated[UploadFile, File(description="PDF or image document to ingest")],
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
)
async def extract_lab_report(
    document: Annotated[
        UploadFile,
        File(description="Photograph or scan of an English-language lab report"),
    ],
) -> ExtractionResult:
    """Extract a structured English lab report from an uploaded image.

    Accepts common image formats (PNG, JPEG, TIFF, BMP, WEBP). PDFs are not
    supported in this phase. The image is OCR'd and the raw OCR text is passed
    to a lab-report extractor. The structured output is English; the raw OCR
    text is preserved verbatim, including any non-English text.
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

    if ingested.document_type != "image":
        document_service.cleanup(ingested)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Extraction in this phase only supports image documents",
        )

    if ingested.temp_path is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Temporary document path is missing",
        )

    try:
        image_bytes = ingested.temp_path.read_bytes()
        result = await extraction_service.extract(image_bytes)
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

    return result
