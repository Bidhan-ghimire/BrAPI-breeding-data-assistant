"""Chat and cumulative report, with synthetic values only. No live services."""
from types import SimpleNamespace

import pytest

from brapi_assistant import brapi_client, run
from brapi_assistant.agents.coordinator import KnownMetadata, KnownStudy, KnownVariable, render_numeric_table
from brapi_assistant.analysis import analyst_tools
from brapi_assistant.artifacts import ArtifactRegistry
from brapi_assistant.chat import chat_presenter as presenter
from brapi_assistant.contracts import AnalysisReport, Claim, RetrievalReport
from brapi_assistant.retrieval_review import review_snapshot
from brapi_assistant.ui import app
from brapi_assistant.ui.report import update_report
from test_conversation_presenter import make_view


@pytest.fixture
def example(tmp_path, monkeypatch):
    base = "https://example.invalid/brapi/v2"
    monkeypatch.setenv("BRAPI_BASE_URL", base)
    question = "What is the pooled mean of wilt reaction in study S1?"
    c = run.Controller(run.RunConfig(question=question, out_dir=tmp_path, review_retrieved_data=True))
    c.plan = make_view(question).plan
    scope = c.plan.scope.model_copy(update={"study_ids": ["S1"], "base_url": base})
    roster_step = c.plan.steps[0].model_copy(update={"step_id": "step_roster", "action": "get_observation_units"})
    c.plan = c.plan.model_copy(update={"scope": scope, "steps": [*c.plan.steps, roster_step]})
    c.manifest = run.fetch_manifest(c.plan, run_id=c.run_id, base_url=base, max_http_attempts=15)
    trait = KnownVariable.from_row({"observationVariableDbId": "V1",
                                    "observationVariableName": "Wilt reaction estimating 0-5|CO_331:0000789"})
    c.metadata = KnownMetadata(base_url=base, complete=True, studies=[KnownStudy(study_id="S1", name="Trial One")],
                               variables=[trait])
    registry = ArtifactRegistry(tmp_path, c.run_id, base_url=base)
    c.ctx = SimpleNamespace(registry=registry, variable_measurements={"V1": trait.measurement()})
    # Include a genuine zero. The plot list has one more row than the observations.
    plots = [{"studyDbId": "S1", "observationUnitDbId": f"P{i}", "levelName": "plot"} for i in range(178)]
    obs = [{**plots[i], "observationVariableDbId": "V1", "value": str(x)}
           for i, x in enumerate([0] + [1] * 19 + [2] * 157)]
    def save(rows, kind, **kwargs):
        return registry.save_table(rows, kind=kind, columns={k: k for k in rows[0]}, complete=True, study_ids=["S1"], **kwargs)
    measured = save(obs, "observations", variable_ids=["V1"], measurement=trait.measurement())
    roster = save(plots, "observation_units")
    warnings = ["search_studies: name_contains 'S1' applied client-side to 2059 records",
                "list_variables: literal case-insensitive match 'Wilt reaction' on 486 variables",
                f"get_observations: {brapi_client.PLOT_RECORDS_NOTE}: 178 units read, 177 values of variable V1 kept; "
                "values of other variables were dropped before any table, preview or answer (the raw pages stay in the local request cache)"]
    c.retrieval = RetrievalReport(status="completed", complete=True, artifacts=[measured, roster], warnings=warnings)
    preview, fingerprints = review_snapshot(c.ctx, c.retrieval, c.plan, [])
    c._data_review_markdown = preview
    c.data_review.update(status="pending", artifacts=fingerprints)
    result = analyst_tools.tool_numeric_summary(registry, analyst_tools.NumericSummaryArgs(
        artifact_id=measured.artifact_id, roster_artifact_id=roster.artifact_id))
    claims = [Claim.model_validate(row) for row in result.data["claims"]]
    c.analysis = AnalysisReport(status="completed", claims=claims,
                                caveats=[*result.warnings, "analysis target: " + presenter._CODE_AVERAGE_LIMIT,
                                         "model: The score is 999."])
    c.table = render_numeric_table(c.analysis, c.retrieval)
    c.prose = ""
    c.execution_status = "completed"
    return SimpleNamespace(controller=c, answer_shown=False)


def show(job, prompt, state):
    event = ("prompt", prompt)
    chat, done = app.render(job, event)
    assert not done
    return chat, update_report(state, job, event, False)


def test_each_gate_and_the_final_report_use_the_same_checked_sources(example):
    chat, state = show(example, run.CATALOG_PROMPT, {})
    assert "separate approval" in chat and "HTTP" not in chat
    assert "20 HTTP attempts" in app.full_report(state)
    chat, state = show(example, "approve / edit / cancel: ", state)
    assert "Trial One" in chat and "Wilt reaction" in chat and "0–5 scale" in chat and "plot list" in chat
    assert "CO_331" not in chat and "15 HTTP attempts" in app.full_report(state)
    assert "Trial One (ID S1)" in app.full_report(state)
    chat, state = show(example, run.DATA_REVIEW_PROMPT, state)
    assert "**177** observations" in chat and "**178** entries in the plot list" in chat
    assert "355" not in chat and "Data preview" in chat and "**continue**" in chat
    assert all(s not in chat for s in ("observationUnitDbId", "art_", "search", "2059", "486", "get_observations"))
    html, copy = app.report_outputs(state)
    assert "<details open><summary>Data preview" in html and "<th>observationUnitDbId</th>" in html
    assert "5 of 177 rows" in copy and "5 of 178 rows" in copy
    c = example.controller
    c.approval = run.build_approval(c.manifest, issued_by_human=False)
    c.data_review["status"] = "approved"
    chat, state = show(example, "accept / reject", state)
    assert chat.startswith("**Pooled mean** = **1.88**") and "Trial One" in chat
    assert "0–5 scale" in chat and "variable name" in chat and "**177 of 178**" in chat
    assert "measurement dates" in chat and "growth stage" in chat and "unadjusted" in chat
    assert all(s not in chat for s in ("Summary", "999", "records (", "HTTP", "CO_331", "2059", "486", "source 1", "art_"))
    assert "Reply **accept**" in chat
    assert c.analysis.claims[0].value == 333 / 177
    for decision in ("accepted", "rejected"):
        c.acceptance = decision
        final = update_report(state, example, ("done", None), True)
        html, copy = app.report_outputs(final)
        assert "Results at full precision" in html and "1.88135593220339" in copy
        assert copy.count("## Data preview") == 1 and "5 of 177 rows" in copy and "CO_331:0000789" in copy
        assert "**Human acceptance:** " + decision in copy and "**Human acceptance:** pending" not in copy
        assert all(term in copy for term in ("2059", "486", "999", "Raw model notes", "Catalog request", "Retrieval plan",
                                             "get_observations", "Distinct IDs", "Measurement dates", "15 HTTP attempts"))
        assert app.full_report(app.start_over(final)[1]) == "" and app.full_report({}) == ""


def test_revisions_keep_the_old_plan_once_and_preserve_the_exact_current_scope(example):
    prompt = "approve / edit / cancel: "
    _, state = show(example, prompt, {})
    original = state["report_sections"]["Retrieval plan"]
    example.controller.plan = example.controller.plan.model_copy(update={"interpretation": "Revised description"})
    _, state = show(example, prompt, state)
    _, state = show(example, prompt, state)
    assert original in state["report_sections"]["Earlier plans"]
    assert "Revised description" in state["report_sections"]["Retrieval plan"]
    assert app.full_report(state).count(original) == 1


def test_unknown_warning_partial_dates_and_nonzero_small_values_survive(example):
    c = example.controller
    c.analysis.claims[0] = c.analysis.claims[0].model_copy(update={"value": -0.00000123})
    c.analysis.caveats[:] = ["Measurement dates are not recorded for 3 of 177 valid source rows; the timing of those measurements is unknown."]
    c.retrieval.warnings.append(c.retrieval.warnings[0] + " (coverage incomplete)")
    chat, _ = show(example, "accept / reject", {})
    assert "-1.23e-06" in chat and "coverage incomplete" in chat and "3 of 177" in chat


def test_missing_or_disputed_units_are_never_guessed(example):
    c = example.controller
    m = KnownVariable.from_row({"observationVariableDbId": "V1", "observationVariableName": "Size measuring mm",
                                "units": "kg"})
    c.retrieval.artifacts[0] = c.retrieval.artifacts[0].model_copy(update={"measurement": m.measurement()})
    chat, _ = show(example, "accept / reject", {})
    assert "Unit withheld" in chat and "Conflicting" in chat and "**1.88**" not in chat


def test_no_plot_coverage_is_inferred_from_a_difference_in_row_counts(example):
    c = example.controller
    c.analysis.claims[:] = [x for x in c.analysis.claims if not presenter._is_percent_missing(x)]
    chat, _ = show(example, "accept / reject", {})
    assert "**177** valid" in chat and "of 178" not in chat


def test_more_than_one_requested_statistic_still_gets_a_table(example):
    plan = example.controller.plan
    example.controller.plan = plan.model_copy(update={"question": plan.question + " Show the median and sample standard deviation too."})
    chat, _ = show(example, "accept / reject", {})
    assert "| Median |" in chat and "| Sample standard deviation |" in chat and "0–5 scale" in chat


def test_report_html_escapes_all_database_and_model_text():
    injected = '<img src=x onerror="bad()">'
    parts = {"Data preview": "| Name |\n|---|\n| &lt;img src=x&gt; |\n" + injected,
             "Answer and evidence": "</pre>" + injected, injected: "<script>bad()</script>"}
    html, _ = app.report_outputs({"report_sections": parts})
    assert "<img" not in html and "<script" not in html and "<td>&lt;img src=x&gt;</td>" in html
    assert "onerror=&quot;bad()&quot;" in html


@pytest.mark.parametrize("value,shown", [(0.0,"0"), (-0.0,"0"), (0.000011,"1.1e-05"), (1.88135593220339,"1.88"), (17,"17"), (1.999, "2.00")])
def test_display_rounding_never_turns_a_nonzero_result_into_zero(value, shown):
    assert presenter._short_number(value) == shown


def test_status_and_numbers_are_not_promoted_on_a_failed_run(example):
    example.controller.execution_status = "incomplete"
    chat, finished = app.render(example, ("done", None))
    failed = update_report({}, example, ("done", None), finished)
    assert chat.startswith("**Incomplete result") and "999" not in chat
    assert "Results at full precision" not in failed["report_sections"]
    assert "Answer and evidence" in failed["report_sections"]


def test_review_and_report_never_fetch_from_a_changed_table(example):
    c = example.controller
    c.data_review["artifacts"][0]["row_count"] = 500
    chat, state = show(example, run.DATA_REVIEW_PROMPT, {})
    assert "500" not in chat and "**177**" not in chat
    assert "5 of 177 rows" in app.full_report(state) and "Full report" in chat


def test_duplicate_names_keep_distinct_ids_in_the_request(example):
    c = example.controller
    c.metadata.studies.append(KnownStudy(study_id="OTHER", name="Trial One"))
    c.metadata.variables.append(c.metadata.variables[0].model_copy(update={"variable_id": "OTHER"}))
    chat, state = show(example, "approve / edit / cancel: ", {})
    assert "ID S1" in chat and "ID V1" in chat and "ID OTHER" not in chat
    assert "ID OTHER" not in app.full_report(state)
