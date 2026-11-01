"""Groq reporting layer.

The analytics pipeline produces structured evidence first. This package only
turns that evidence into readable summaries and reports; it never invents
findings that are not present in the bundle.
"""

from .client import GroqClient, GroqError, ReportResult
from .evidence import build_evidence_bundle, evidence_to_text
from .local_report import build_local_report
from .prompts import REPORT_TYPES, build_messages

__all__ = [
    "GroqClient",
    "GroqError",
    "ReportResult",
    "build_evidence_bundle",
    "evidence_to_text",
    "build_local_report",
    "REPORT_TYPES",
    "build_messages",
]
