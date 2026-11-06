"""Focused Sentiment view reused by the Evidence dashboard."""

from ui.pages import overview


def render() -> None:
    overview.render(focus="sentiment")
