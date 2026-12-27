"""Shared escaping helpers for safe HTML and ReportLab XML rendering."""

import html
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

_XML_ENTITIES = {'"': "&quot;", "'": "&apos;"}


def escape_html(value: Any) -> str:
    """Escape a value for safe interpolation into HTML templates."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def escape_xml(value: Any) -> str:
    """Escape a value for safe interpolation into ReportLab Paragraph XML markup."""
    if value is None:
        return ""
    return _xml_escape(str(value), entities=_XML_ENTITIES)
