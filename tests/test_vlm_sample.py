"""Reading the element description back out of an exporter prompt."""

from __future__ import annotations

from qontinui_train.vlm_sample import element_description

# Spelled out rather than imported, so that existing datasets stay readable.
PROMPTS = [
    "In the screenshot, find the element: button labeled 'Save'",
    "Locate the following UI element: button labeled 'Save'",
    "Find and point to: button labeled 'Save'",
    "Where is the button labeled 'Save'?",
    "Point to the button labeled 'Save' in this screenshot.",
]


def test_every_written_prompt_gives_back_its_description():
    for prompt in PROMPTS:
        assert element_description(prompt) == "button labeled 'Save'"
