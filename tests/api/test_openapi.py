"""Tests verifying the OpenAPI/Swagger documentation contract.

These tests check that the generated OpenAPI schema exposes the expected
endpoints, methods, response codes, request bodies, and schemas, and that it
does not leak secrets or internal provider details.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_swagger_ui_available() -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger" in response.text.lower()


def test_redoc_available() -> None:
    response = client.get("/redoc")
    assert response.status_code == 200
    assert "redoc" in response.text.lower()


def test_openapi_json_available() -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")


def _openapi() -> dict:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    return response.json()


def test_openapi_contains_expected_endpoints() -> None:
    openapi = _openapi()
    paths = openapi["paths"]

    assert "/api/v1/transcribe" in paths
    assert "/api/v1/documents/ingest" in paths
    assert "/api/v1/documents/extract" in paths
    assert "/health" in paths

    assert "post" in paths["/api/v1/transcribe"]
    assert "post" in paths["/api/v1/documents/ingest"]
    assert "post" in paths["/api/v1/documents/extract"]
    assert "get" in paths["/health"]


def test_transcribe_response_codes_documented() -> None:
    openapi = _openapi()
    responses = openapi["paths"]["/api/v1/transcribe"]["post"]["responses"]
    for code in ("200", "400", "413", "500"):
        assert code in responses
        assert "description" in responses[code]


def test_document_extract_response_codes_documented() -> None:
    openapi = _openapi()
    responses = openapi["paths"]["/api/v1/documents/extract"]["post"]["responses"]
    for code in ("200", "400", "500"):
        assert code in responses


def test_document_ingest_response_codes_documented() -> None:
    openapi = _openapi()
    responses = openapi["paths"]["/api/v1/documents/ingest"]["post"]["responses"]
    for code in ("200", "400", "500"):
        assert code in responses


def test_health_response_codes_documented() -> None:
    openapi = _openapi()
    responses = openapi["paths"]["/health"]["get"]["responses"]
    assert "200" in responses


def _resolve_ref(openapi: dict, schema: dict) -> dict:
    """Resolve a local $ref to its component schema definition."""
    ref = schema.get("$ref", "")
    if ref.startswith("#/components/schemas/"):
        name = ref.split("/")[-1]
        return openapi["components"]["schemas"][name]
    return schema


def test_transcribe_has_multipart_file_upload() -> None:
    openapi = _openapi()
    request_body = openapi["paths"]["/api/v1/transcribe"]["post"]["requestBody"]
    content = request_body["content"]
    assert "multipart/form-data" in content
    schema = _resolve_ref(openapi, content["multipart/form-data"]["schema"])
    assert "audio" in schema["properties"]
    assert "language" in schema["properties"]


def test_document_extract_has_multipart_file_upload() -> None:
    openapi = _openapi()
    request_body = openapi["paths"]["/api/v1/documents/extract"]["post"]["requestBody"]
    content = request_body["content"]
    assert "multipart/form-data" in content
    schema = _resolve_ref(openapi, content["multipart/form-data"]["schema"])
    assert "document" in schema["properties"]


def test_document_ingest_has_multipart_file_upload() -> None:
    openapi = _openapi()
    request_body = openapi["paths"]["/api/v1/documents/ingest"]["post"]["requestBody"]
    content = request_body["content"]
    assert "multipart/form-data" in content
    schema = _resolve_ref(openapi, content["multipart/form-data"]["schema"])
    assert "document" in schema["properties"]


def test_transcription_and_health_schemas_present() -> None:
    openapi = _openapi()
    components = openapi["components"]["schemas"]
    assert "TranscriptionResponse" in components
    assert "HealthResponse" in components
    assert "ErrorResponse" in components


def test_document_schemas_present() -> None:
    openapi = _openapi()
    components = openapi["components"]["schemas"]
    assert "DocumentIngestionResponse" in components
    assert "LabReportExtractionResponse" in components
    assert "ExtractedLabReportResponse" in components
    assert "LabResultResponse" in components


def test_openapi_does_not_leak_secrets() -> None:
    openapi_json = client.get("/openapi.json").text

    # Environment/provider config values that must never appear in the schema.
    forbidden = [
        "api_key",
        "apikey",
        "api key",
        "password",
        "secret",
        "token",
        "faster-whisper",
        "paddleocr",
        "whisper_model_size",
        "large-v3",
        "whisper_device",
        "whisper_compute_type",
        "int8",
        "huggingface",
        "hf_token",
        ".env",
    ]

    lowered = openapi_json.lower()
    for needle in forbidden:
        assert needle not in lowered, f"OpenAPI schema leaked forbidden value: {needle}"


def test_openapi_does_not_expose_internal_paths() -> None:
    paths = _openapi()["paths"]
    # Internal/implementation endpoints must not be exposed in the schema.
    assert "/ui" not in paths
