"""The text format of a VLM grounding sample: writing it and reading it back.

Shared by the evaluation scripts here and by qontinui-finetune's training
scripts. It lives at the top level and imports only the standard library because
importing ``qontinui_train.export`` loads the heavy exporter modules.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.request import url2pathname

_FILE_SCHEME = "file://"

# The sentence that asks for 0-to-1000 coordinates, as written by the VGA prompt
# template and its copies. The whole phrase is matched because an element's own
# label may contain "between 0 and 1000".
_THOUSAND_SCALE_RE = re.compile(
    r"<point>x\s+y</point>\s+where\s+x\s+and\s+y\s+are\s+integers\s+"
    r"between\s+0\s+and\s+1000"
)

_ELEMENT_MARKER = "\n\nElement: "

# The prompts the exporter writes. `element_description` undoes each of them, so
# every template holds `{desc}` once.
PROMPT_TEMPLATES = [
    "In the screenshot, find the element: {desc}",
    "Locate the following UI element: {desc}",
    "Find and point to: {desc}",
    "Where is the {desc}?",
    "Point to the {desc} in this screenshot.",
]


def build_description(element: dict[str, Any], metadata: dict[str, Any] | None) -> str:
    """Return a natural-language description of *element*.

    When *metadata* is available the description uses component-level
    vocabulary (component, variant, state).  Otherwise it falls back to the
    element's semantic role and text label.
    """
    text: str | None = element.get("text") or None

    if metadata:
        component: str = metadata.get("component") or element.get("role", "element")
        variant: str | None = metadata.get("variant")
        state: str | None = metadata.get("state")

        # Build adjective phrase: "disabled destructive"
        adjectives: list[str] = []
        if state:
            adjectives.append(state)
        if variant:
            adjectives.append(variant)

        adj_str = " ".join(adjectives)
        base = f"{adj_str} {component}".strip() if adj_str else component

        if text:
            return f"{base} labeled '{text}'"
        return base

    # No metadata — plain role / text
    role: str = element.get("role", "element")
    if text:
        return f"{role} labeled '{text}'"
    return role


def image_path_from_uri(raw: str) -> str:
    """Return the local path for ``raw``, a ``file:`` URI or a plain path.

    The exporters write ``Path.as_uri()``, so the URI is percent-decoded and a
    POSIX path keeps its leading slash. ``urlparse`` is not used: older exports
    did not encode their paths, and it would cut one at a literal ``#``. A
    network share is ``file://server/share/x.png`` and needs its ``//`` back.
    """
    if not raw.startswith(_FILE_SCHEME):
        return raw
    path = raw[len(_FILE_SCHEME) :]
    if not path.startswith("/") and path[1:2] != ":":
        path = f"//{path}"
    return url2pathname(path)


def point_scale(prompt_text: str) -> float:
    """Return the length of a screen side in the coordinates the prompt asks for.

    1000.0 when the prompt asks for integers between 0 and 1000, otherwise 1.0.
    """
    return 1000.0 if _THOUSAND_SCALE_RE.search(prompt_text) else 1.0


def element_description(prompt_text: str) -> str:
    """Return the element description without the instructions around it.

    That is the text after the first ``Element:`` paragraph marker, or the part
    of an exporter template that the description filled in. A prompt written any
    other way is returned whole.
    """
    _, marker, description = prompt_text.partition(_ELEMENT_MARKER)
    if marker:
        return description
    for template in PROMPT_TEMPLATES:
        prefix, suffix = template.split("{desc}")
        if prompt_text.startswith(prefix) and prompt_text.endswith(suffix):
            return prompt_text[len(prefix) : len(prompt_text) - len(suffix)]
    return prompt_text
