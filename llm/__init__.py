"""Evidence-grounded reporting layer.

The analytics pipeline produces structured evidence first. This package only
turns that evidence into readable summaries and reports; it never invents
findings that are not present in the bundle.

Two providers share the same public surface:

* :class:`~llm.client.GroqClient` calls the hosted Groq API.
* :class:`~llm.ollama_client.OllamaClient` calls a local Ollama server.

Both are optional. The deterministic offline report in :mod:`llm.local_report`
always works with no network access.
"""

from .client import GroqClient, GroqError, ReportResult
from .evidence import build_evidence_bundle, evidence_to_text
from .local_report import build_local_report
from .ollama_client import OllamaClient, OllamaError
from .prompts import REPORT_TYPES, build_messages

PROVIDERS = {
    "groq": "Groq API (hosted)",
    "ollama": "Ollama (local models)",
}


def make_client(
    provider: str = "groq",
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> GroqClient | OllamaClient:
    """Build the reporting client for ``provider``.

    ``api_key`` is only used by Groq and ``base_url`` only by Ollama, so a
    caller can pass both without branching on the provider itself.
    """
    name = str(provider or "groq").strip().lower()
    if name == "ollama":
        return OllamaClient(base_url=base_url or None, model=model or None)
    if name != "groq":
        raise ValueError(f"Unknown reporting provider: {provider!r}")
    return GroqClient(api_key=api_key or None, model=model or None)


__all__ = [
    "GroqClient",
    "GroqError",
    "OllamaClient",
    "OllamaError",
    "ReportResult",
    "PROVIDERS",
    "make_client",
    "build_evidence_bundle",
    "evidence_to_text",
    "build_local_report",
    "REPORT_TYPES",
    "build_messages",
]
