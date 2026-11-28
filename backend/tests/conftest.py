import os

import pytest

# Must be set before any backend module is imported so the cached Settings
# instance picks it up. ENV_PATH points at a nonexistent file so a developer's
# backend/.env (which may contain real endpoints) never leaks into tests.
os.environ["ENV_PATH"] = "backend/.env.does-not-exist"
os.environ.setdefault("DETECTORS", "mock,rules")
# The inherited suite exercises every input format (TXT/DOCX/paste included);
# the shipped default is PDF only, covered by the Ukrainian tests.
os.environ.setdefault("APP_INPUT_FORMATS", "pdf,docx,txt,paste")
# ...and asserts the reconstruction of scanned PDFs (the Ukrainian tests and
# the desktop app export the original scan instead).
os.environ.setdefault("SCANNED_PDF_EXPORT", "rebuild")

from backend.src.core.config import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def _pristine_request_cache():
    """The detection cache is a process-wide singleton holding document text.

    No test may leave entries — or a test-specific lifetime configuration —
    behind for the next one. Runs after `monkeypatch` has restored the
    environment, so the reconstructed `Settings` are the shipped defaults.
    """
    yield
    from backend.src.core.config import Settings
    from backend.src.utils.cache import request_cache

    request_cache.clear()
    request_cache.configure(Settings())


@pytest.fixture(autouse=True)
def _german_output_default(request, monkeypatch):
    """The inherited suite was written for German documents and asserts German
    placeholders without naming a language. It keeps running under German
    defaults and the full masking policy; modules marked `uk_defaults` (the
    Ukrainian tests) see the shipped defaults: Ukrainian output and prompts,
    names-only policy."""
    if request.node.get_closest_marker("uk_defaults"):
        return
    from backend.src.schemas.entities import OutputLanguage
    from backend.src.utils import policy

    monkeypatch.setattr(policy, "DEFAULT_OUTPUT_LANGUAGE", OutputLanguage.DE)
    # ...and with the recall-first policy it asserts against. In place, because
    # several modules hold a reference to the dict itself.
    for entity_type, transformation in policy.FULL_POLICY.items():
        monkeypatch.setitem(policy.DEFAULT_POLICY, entity_type, transformation)
    monkeypatch.setenv("DOCUMENT_LANGUAGE", "de")
    get_settings.cache_clear()


@pytest.fixture()
def client():
    get_settings.cache_clear()
    from fastapi.testclient import TestClient

    from backend.src.main import app

    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()
