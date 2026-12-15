from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_renders_without_exception():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30)
    app.run()
    assert not app.exception
    assert "FANDI" in "\n".join(block.value for block in app.markdown)
    assert any("Restart Aplikasi" in button.label for button in app.sidebar.button)
