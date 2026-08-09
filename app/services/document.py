"""Document ingestion service.

Phase 3.1 implements ingestion and validation; structured extraction is
handled separately by ``ExtractionService`` (see ``app/services/extraction.py``).
"""

import logging
import os
import re
import tempfile
from pathlib import Path
from typing import BinaryIO

from app.models.document import IngestedDocument

logger = logging.getLogger(__name__)

# Supported document formats for Phase 3.1 ingestion.
SUPPORTED_DOCUMENT_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".bmp",
    ".webp",
}

SUPPORTED_DOCUMENT_CONTENT_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/bmp",
    "image/webp",
}

# Magic bytes for content validation. We do not trust the filename alone.
DOCUMENT_MAGIC_BYTES: dict[str, set[bytes]] = {
    "pdf": {b"%PDF"},
    "png": {b"\x89PNG\r\n\x1a\n"},
    "jpeg": {b"\xff\xd8\xff"},
    "tiff": {b"II*\x00", b"MM\x00*"},
    "bmp": {b"BM"},
    "webp": {b"RIFF"},  # WEBP files start with RIFF; WEBP signature follows at offset 8.
}

MAX_DOCUMENT_FILE_SIZE_MB = 25


class DocumentValidationError(ValueError):
    """Raised when an uploaded document fails ingestion validation."""


class DocumentService:
    """Application service that ingests and validates uploaded documents.

    The service does not perform OCR. It produces a validated domain object
    that future OCR providers can consume.
    """

    def __init__(self, max_size_mb: int = MAX_DOCUMENT_FILE_SIZE_MB) -> None:
        self.max_size_bytes = max_size_mb * 1024 * 1024

    def _sanitize_filename(self, filename: str | None) -> str:
        """Return a filename safe for logging and temporary storage.

        Rejects path traversal attempts and strips dangerous characters.
        """
        if not filename:
            return "unnamed_document"

        # Reject absolute paths and traversal before any normalization.
        if (
            filename.startswith(("/", "\\"))
            or ":" in filename
            or ".." in filename.split("/")
            or ".." in filename.split("\\")
        ):
            raise DocumentValidationError("Invalid filename")

        # Take only the basename and remove any remaining path separators.
        basename = Path(filename).name
        basename = re.sub(r'[\\/:*?"<>|]', "_", basename)
        basename = basename.strip(". ")
        if not basename:
            return "unnamed_document"
        return basename

    def _extension_from_filename(self, filename: str | None) -> str | None:
        """Return the lower-case extension from a filename, or None."""
        if not filename:
            return None
        ext = Path(filename).suffix.lower()
        return ext if ext else None

    def _detect_document_type(self, extension: str | None, content: bytes) -> str:
        """Return 'pdf' or 'image' based on content signature and extension.

        The content signature is authoritative. If an extension is supplied,
        it must agree with the detected content type; otherwise the document
        is rejected.

        Raises DocumentValidationError if the document cannot be classified
        or if the extension disagrees with the content.
        """
        ext_type_map = {
            ".pdf": "pdf",
            ".png": "image",
            ".jpg": "image",
            ".jpeg": "image",
            ".tiff": "image",
            ".tif": "image",
            ".bmp": "image",
            ".webp": "image",
        }

        declared_type = ext_type_map.get(extension) if extension else None

        # First few bytes are enough for all supported signatures.
        header = content[:12]
        detected_type: str | None = None

        image_signatures = (
            b"\x89PNG\r\n\x1a\n",
            b"\xff\xd8\xff",
            b"II*\x00",
            b"MM\x00*",
            b"BM",
        )

        if header.startswith(b"%PDF"):
            detected_type = "pdf"
        elif header.startswith(image_signatures) or header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WEBP":
            detected_type = "image"

        if detected_type is None:
            raise DocumentValidationError("Unrecognized document format")

        if declared_type and declared_type != detected_type:
            raise DocumentValidationError(
                "Filename extension does not match document content"
            )

        return detected_type



    def ingest(self, file_stream: BinaryIO, filename: str | None, content_type: str | None) -> IngestedDocument:
        """Validate an uploaded document and return an ingestion metadata object.

        The uploaded content is written to a secure temporary file that the
        caller is responsible for cleaning up. The returned ``IngestedDocument``
        includes the temporary path for this purpose.
        """
        if file_stream is None:
            raise DocumentValidationError("No file provided")

        content = file_stream.read()

        if not content:
            raise DocumentValidationError("Document file is empty")

        if len(content) > self.max_size_bytes:
            raise DocumentValidationError(
                f"Document exceeds {MAX_DOCUMENT_FILE_SIZE_MB} MB limit"
            )

        sanitized = self._sanitize_filename(filename)
        extension = self._extension_from_filename(filename)

        if extension and extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
            raise DocumentValidationError("Unsupported file extension")

        document_type = self._detect_document_type(extension, content)

        if content_type and content_type.lower() not in SUPPORTED_DOCUMENT_CONTENT_TYPES:
            raise DocumentValidationError("Unsupported MIME type")

        # Write to a secure temporary file with a non-predictable name.
        suffix = extension or (".pdf" if document_type == "pdf" else ".bin")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            temp_path = Path(tmp.name)

        return IngestedDocument(
            original_filename=filename or "unnamed_document",
            sanitized_filename=sanitized,
            extension=extension or suffix,
            content_type=content_type,
            size_bytes=len(content),
            document_type=document_type,
            temp_path=temp_path,
        )

    def cleanup(self, document: IngestedDocument) -> None:
        """Remove the temporary copy of an ingested document, if it exists."""
        if document.temp_path and document.temp_path.exists():
            try:
                os.unlink(document.temp_path)
            except OSError as exc:
                logger.warning("Failed to remove temporary document %s: %s", document.temp_path, exc)
