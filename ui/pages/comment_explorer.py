"""Focused comment explorer reused by the Evidence dashboard."""

from ui.pages import overview


def render() -> None:
    overview.render(focus="explorer")
