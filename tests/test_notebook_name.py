import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from src.core import common


def test_notebook_name_is_cached_by_id(monkeypatch, tmp_path):
    calls = []

    class FakeNotebooks:
        async def get(self, notebook_id):
            calls.append(notebook_id)
            return SimpleNamespace(title="Sinh lý học")

    class FakeClient:
        notebooks = FakeNotebooks()

    @asynccontextmanager
    async def fake_client(**kwargs):
        yield FakeClient()

    monkeypatch.setattr(common, "_NOTEBOOK_NAME_CACHE", {})
    monkeypatch.setattr(common, "NOTEBOOK_NAME_FILE", tmp_path / "notebook_name.json")
    monkeypatch.setattr(common, "notebooklm_client", fake_client)

    assert common.refresh_notebook_name("notebook-1") == "Sinh lý học"
    assert common.get_notebook_name("notebook-1") == "Sinh lý học"
    assert common.get_notebook_name("notebook-1") == "Sinh lý học"
    assert calls == ["notebook-1"]


def test_log_active_notebook_keeps_id_when_title_lookup_fails(
    monkeypatch, capsys, tmp_path
):
    @asynccontextmanager
    async def failing_client(**kwargs):
        raise RuntimeError("offline")
        yield

    monkeypatch.setattr(common, "_NOTEBOOK_NAME_CACHE", {})
    monkeypatch.setattr(common, "NOTEBOOK_NAME_FILE", tmp_path / "notebook_name.json")
    monkeypatch.setattr(common, "notebooklm_client", failing_client)

    assert common.get_notebook_name("notebook-2") == "(chưa lấy được tên)"
    assert common.refresh_notebook_name("notebook-2") == "(chưa lấy được tên)"
    asyncio.run(common.log_active_notebook("notebook-2"))

    assert capsys.readouterr().out.strip() == (
        "Notebook: (chưa lấy được tên) (ID: notebook-2)"
    )


def test_notebook_name_without_selected_id(monkeypatch):
    monkeypatch.setattr(common, "_NOTEBOOK_NAME_CACHE", {})
    monkeypatch.setattr(common, "read_notebook_id", lambda value=None: (_ for _ in ()).throw(SystemExit()))

    assert common.get_notebook_name() == "(chưa đặt)"


def test_read_notebook_id_uses_notebooklm_environment(monkeypatch):
    monkeypatch.setenv("NOTEBOOKLM_NOTEBOOK", "https://notebooklm.google.com/notebook/env-id")
    monkeypatch.delenv("NOTEBOOK_ID", raising=False)

    assert common.read_notebook_id() == "env-id"
