"""Focused model-comparison view reused by the Evidence dashboard."""

from ui.pages import overview


def render() -> None:
    overview.render(focus="models")
