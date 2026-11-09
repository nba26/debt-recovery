import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

PAGES = ["Home.py", *(f"pages/{p.name}" for p in sorted((APP_DIR / "pages").glob("*.py")))]


@pytest.fixture(autouse=True)
def local_backend(monkeypatch, model_path):
    import ui

    monkeypatch.setattr(ui, "MODEL_PATH", model_path)
    monkeypatch.setattr(ui, "API_URL", "http://127.0.0.1:9")  # unreachable: forces in-process scoring
    ui.api_available.clear()
    ui.local_model.clear()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(APP_DIR / page), default_timeout=60).run()
    assert not at.exception, at.exception


def test_single_client_assessment():
    at = AppTest.from_file(str(APP_DIR / "pages/1_Single_Client.py"), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    rendered = " ".join(m.value for m in at.markdown)
    assert "Current class" in rendered
    assert "Action needed" in rendered


def test_batch_sample_analysis():
    at = AppTest.from_file(str(APP_DIR / "pages/2_Batch_Analysis.py"), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("clients scored" in s.value for s in at.success)
