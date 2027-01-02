"""Offline regression checks for the hosted database selector. All records and model replies are invented."""
from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

from brapi_assistant import brapi_client as bc, databases, run
from brapi_assistant.catalog import catalog_summary
from brapi_assistant.ui import app
from part2_support import load_fixture, part2_runtime, synthetic_models

QUESTION = "For synthetic study S1, give mean yield and clone means with n."


class FixtureServer:
    """Same IDs across databases, different location labels. An unrecognized request fails the test."""

    def __init__(self):
        self.calls = []

    def __call__(self, request):
        base, path = request.url.rsplit("/", 1)
        name = next(n for n, db in databases.SOURCES.items() if db.url == base)
        self.calls.append((name, path))
        fixture = {"studies": "synthetic_studies.json", "variables": "synthetic_variables.json",
                   "observations": "synthetic_observations_S1_V1.json",
                   "observationunits": ("synthetic_plotrecords_S1.json" if request.params.get("includeObservations")
                                        else "synthetic_observationunits_S1.json")}[path]
        _, body = load_fixture(fixture)
        body = body.replace(b"SYNTHETIC location one", f"{name} station".encode())
        return bc.TransportResponse(200, {"Content-Type": "application/json"}, body)


@pytest.fixture
def picker(tmp_path, monkeypatch):
    # Exercise every candidate with fake data, even if a real endpoint is temporarily disabled.
    monkeypatch.setattr(databases, "ENABLED", tuple(databases.SOURCES))
    part2_runtime(monkeypatch, server="https://configured.invalid/brapi/v2", review=None)
    server = FixtureServer()
    monkeypatch.setattr(bc, "RequestsTransport", lambda: server)
    notes = tmp_path / "notes.md"
    notes.write_text("Reviewed by Bidhan on: 2026-09-28\n", encoding="utf-8")
    jobs = []
    start = app.Job.start

    def capture(job):
        jobs.append(job)
        job.controller.answers_simulated = True
        return start(job)

    def config(q):
        return replace(app.live_config(q), cache_dir=tmp_path / "cache", out_dir=tmp_path / "out",
                       access_notes=notes, catalog_standing_approval=False)

    monkeypatch.setattr(app.Job, "start", capture)
    ui = app.build_ui(make_config=config, make_models=synthetic_models, database=databases.DEFAULT,
                      source_preflight=lambda q, factory: factory(q).validate(), triage_model=None)
    callbacks = {f.name: f.fn for f in ui.fns.values()}
    presses = [f.fn for f in ui.fns.values() if f.name == "on_press"]
    yield SimpleNamespace(**callbacks, presses=presses, server=server, config=config, ui=ui)
    for job in jobs:
        if job.thread.is_alive():
            job.close()
        job.thread.join(timeout=15)
        assert not job.thread.is_alive()
    catalog_summary.forget()


def turn(picker, name, message, history, state):
    events = picker.on_submit(message, history, state, name) if isinstance(message, str) else (
        picker.presses[message](history, state, name))
    history, state, _ = list(events)[-1]
    assert state["database"] == name
    return history, state


@pytest.mark.parametrize("name", databases.SOURCES)
def test_catalog_approval_retrieval_preview_analysis_and_result_stay_on_one_source(picker, name):
    url = databases.source(name).url
    hist, state = turn(picker, name, QUESTION, [], {"database": name})
    job = state["job"]
    assert job.waiting_on == run.CATALOG_PROMPT and not picker.server.calls
    assert url in app.full_report(state) and name in app.full_report(state)
    assert not picker.unlock_controls(state)[-1]["interactive"]
    hist, state = turn(picker, name, 0, hist, state)
    assert job.waiting_on.startswith("approve / edit / cancel") and job.controller.manifest.base_url == url
    assert picker.server.calls == [(name, "studies"), (name, "variables")]
    assert app._source_name(name) in hist[-1]["content"]
    hist, state = turn(picker, name, 0, hist, state)
    assert job.waiting_on == run.DATA_REVIEW_PROMPT and job.controller.approval.base_url == url
    assert "Data preview" in app.full_report(state)
    assert all(db == name for db, _ in picker.server.calls)
    hist, state = turn(picker, name, 0, hist, state)
    assert "Reply **accept**" in hist[-1]["content"]
    assert job.controller.analysis.claims
    hist, state = turn(picker, name, 2, hist, state)
    assert "job" not in state and job.controller.acceptance == "accepted"
    assert picker.unlock_controls(state)[-1]["interactive"]
    html, text = app.report_outputs(state)
    assert url in html and url in text and "Results at full precision" in text
    assert picker.new_question(state, name)[1] == {"database": name}
    assert os.environ["BRAPI_BASE_URL"] == "https://configured.invalid/brapi/v2"


def test_switch_clears_chat_memory_pending_question_reports_and_draft_without_io(picker):
    old = dict(database="SweetPotatoBase", full_report="old data", memory=object(), pending_question="last turn",
               report_sections={"Results": "old data"}, new_question="previous", unsent_reply="yes")
    widget, chat, state, draft, html, copy, samples, faq, note = picker.switch_database("MusaBase", old)
    assert state == {"database": "MusaBase"} and widget["value"] == "MusaBase"
    assert chat == [] and draft == copy == "" and "old data" not in html
    assert "Switching clears" in note
    assert "musabase.org" in faq and "sweetpotatobase.org" not in faq
    assert samples["samples"][0][0] == picker.choose_example(0, state) != app.EXAMPLES[0]
    assert samples["sample_labels"][0] == databases.source("MusaBase").example
    index = samples["sample_labels"].index("Find yield traits")
    assert samples["samples"][index][0] == picker.choose_example(index, state) == "list traits with yield"
    assert not picker.server.calls and "old data" == old["full_report"]
    assert app._source_name("MusaBase") == "musabase.org"
    assert "musabase.org" in dict(app._faq("MusaBase"))[app.SOURCE_FAQ]


def test_two_tabs_and_stale_clicks_cannot_share_approval_or_catalog(picker, monkeypatch):
    one, two = "SweetPotatoBase", "CassavaBase"
    h1, s1 = turn(picker, one, QUESTION, [], {"database": one})
    h2, s2 = turn(picker, two, QUESTION, [], {"database": two})
    assert picker.switch_database(two, s1)[0]["value"] == one
    assert picker.switch_database("https://example.invalid/", s2)[0]["value"] == two
    monkeypatch.setattr("gradio.Warning", lambda *a, **k: None)
    assert list(picker.presses[0](h1, s1, two))[-1][1] is s1
    assert not picker.server.calls
    h2, s2 = turn(picker, two, 0, h2, s2)
    assert s1["job"].waiting_on == run.CATALOG_PROMPT
    assert app._saved_catalog(lambda q: picker.config(q).with_database(one), QUESTION) is None
    h1, s1 = turn(picker, one, 0, h1, s1)
    for name in (one, two):
        summary = app._saved_catalog(lambda q: picker.config(q).with_database(name), QUESTION)
        assert summary.host == app._source_name(name)
        assert summary.locations[0][0] == name + " station"
    turn(picker, one, 1, h1, s1)
    turn(picker, two, 1, h2, s2)
    assert picker.server.calls == [(two, "studies"), (two, "variables"), (one, "studies"), (one, "variables")]


def test_selector_is_closed_and_does_not_copy_operator_approval(monkeypatch):
    monkeypatch.setattr(databases, "ENABLED", (databases.DEFAULT, "CassavaBase"))
    cfg = run.RunConfig(question="q", catalog_standing_approval=True)
    assert cfg.with_database(databases.DEFAULT).catalog_standing_approval
    assert not cfg.with_database("CassavaBase").catalog_standing_approval
    for value in ("YamBase", "MusaBase", "https://cassavabase.org/brapi/v2", "", "user.invalid", "SweetPotatoBase/"):
        with pytest.raises(ValueError):
            cfg.with_database(value)
    assert any("cannot transfer" in p for p in replace(cfg, database="CassavaBase").validate())


def test_unavailable_catalog_does_not_fall_back_to_a_previous_server(picker, monkeypatch):
    first, second = "SweetPotatoBase", "YamBase"
    history, state = turn(picker, first, "List all traits", [], {"database": first})
    history, state = turn(picker, first, 0, history, state)
    assert "job" not in state and "sweetpotatobase.org" in app.full_report(state)
    state = picker.switch_database(second, state)[2]
    history, state = turn(picker, second, "List all traits", [], state)
    assert state["job"].waiting_on == run.CATALOG_PROMPT
    attempted = []

    def unavailable(request):
        attempted.append(request.url)
        return bc.TransportResponse(403, {"Content-Type": "application/json"}, b"{}")

    monkeypatch.setattr(bc, "RequestsTransport", lambda: unavailable)
    history, state = turn(picker, second, 0, history, state)
    assert attempted and all(url.startswith(databases.source(second).url + "/") for url in attempted)
    assert "job" not in state and picker.unlock_controls(state)[-1]["interactive"]
    assert "yambase.org" in app.full_report(state) and "sweetpotatobase.org" not in app.full_report(state)
    assert app._saved_catalog(lambda q: picker.config(q).with_database(second), QUESTION) is None
    assert app._saved_catalog(lambda q: picker.config(q).with_database(first), QUESTION).host == "sweetpotatobase.org"


def test_hosted_default_explicit_and_custom_sources(monkeypatch):
    from test_app_space import load_launcher

    monkeypatch.setenv("SPACE_ID", "synthetic/space")
    monkeypatch.delenv("BRAPI_BASE_URL", raising=False)
    monkeypatch.setattr(databases, "ENABLED", tuple(databases.SOURCES))
    module, calls, _ = load_launcher(monkeypatch)
    assert calls[0][1]["database"] == module.space_config(QUESTION).database == "SweetPotatoBase"
    monkeypatch.setenv("BRAPI_BASE_URL", "https://yambase.org/brapi/v2/")
    assert module.default_database() == "YamBase"
    monkeypatch.setenv("BRAPI_BASE_URL", "https://custom.invalid/brapi/v2")
    module.build_demo()
    assert calls[-2][1]["database"] is None and module.space_config(QUESTION).database is None
    assert bc.load_settings().base_url == "https://custom.invalid/brapi/v2"


def test_refresh_uses_active_database_and_preserves_the_other_catalog(picker):
    for name in ("SweetPotatoBase", "MusaBase"):
        history, state = turn(picker, name, "refresh catalogs", [], {"database": name})
        assert state["job"].waiting_on == run.CATALOG_PROMPT
        assert state["job"].controller.config.catalog_refresh
        history, state = turn(picker, name, 0, history, state)
        assert "job" not in state and name in app.full_report(state)
    assert picker.server.calls == [(db, path) for db in ("SweetPotatoBase", "MusaBase")
                                    for path in ("studies", "variables")]
    for name in ("SweetPotatoBase", "MusaBase"):
        assert app._saved_catalog(lambda q: picker.config(q).with_database(name), QUESTION).host == app._source_name(name)


def test_expired_tab_keeps_source_without_restoring_an_approval_or_stale_report(picker):
    name = "MusaBase"
    assert picker.choose_example(0, {}, name) == databases.source(name).example
    assert picker.new_question({}, name) == ([], {"database": name}, "")
    history, state = turn(picker, name, 0, [], {})
    assert "Nothing is waiting" in history[-1]["content"] and state == {"database": name}
    history, state = turn(picker, name, "list all traits", [], {})
    assert state["job"].waiting_on == run.CATALOG_PROMPT and name in app.full_report(state)
    assert not picker.server.calls
    turn(picker, name, 1, history, state)
    # Switching back to the default after timeout must also clear the other database's visible history.
    _, chat, fresh, draft, _, report, *_ = picker.switch_database(databases.DEFAULT, {})
    assert not chat and not draft and not report and fresh == {"database": databases.DEFAULT}


def test_public_menu_explains_restricted_sources_and_refuses_queries(monkeypatch):
    import gradio as gr

    def forbidden(*args, **kwargs):
        pytest.fail("A restricted selection must not start a request or call a model")

    monkeypatch.setattr(bc, "RequestsTransport", forbidden)
    monkeypatch.setattr(gr, "Warning", lambda *args, **kwargs: None)
    default = databases.DEFAULT
    assert databases.ENABLED == (default,)
    ui = app.build_ui(database=default, preflight=forbidden, make_models=forbidden, triage_model=forbidden)
    menu, = (b for b in ui.blocks.values() if isinstance(b, gr.Dropdown) and b.elem_id == "brapi-database")
    assert menu.value == default and not menu.allow_custom_value
    assert [key for _, key in menu.choices] == [default, "CassavaBase", "YamBase", "MusaBase"]
    assert "Access required" not in menu.choices[0][0]
    callbacks = {f.name: f.fn for f in ui.fns.values()}
    state = {"database": default, "full_report": "preserve this", "memory": object()}
    for label, name in menu.choices[1:]:
        assert "Access required" in label
        widget, *kept, message = callbacks["switch_database"](name, state)
        assert widget["value"] == default and kept == [gr.skip()] * 7
        assert name in message and default in message and "still selected" in message
        assert state["full_report"] == "preserve this"
        assert callbacks["switch_database"](name, {})[0]["value"] == default
        history, same, draft = list(callbacks["on_submit"](QUESTION, [], state, name))[-1]
        assert history == draft == gr.skip() and same is state
        assert list(callbacks["on_submit"](QUESTION, [], {}, name))[-1][1] == {"database": default}
        with pytest.raises(ValueError):
            databases.for_run(bc.Settings(base_url=databases.source(default).url), name)
