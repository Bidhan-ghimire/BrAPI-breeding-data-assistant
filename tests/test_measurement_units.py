"""Synthetic records only. The unit resolver never fetches data or rewrites source metadata."""
from types import SimpleNamespace

import anyio
import pytest

from brapi_assistant.agents.analyst import GuardedAnalystTools
from brapi_assistant.agents.coordinator import KnownMetadata, KnownVariable
from brapi_assistant.analysis import analyst_tools as at
from brapi_assistant.catalog.measurement_units import check_observation_labels, comparison_key, resolve_unit, threshold_problem, unit_label
from brapi_assistant.catalog.sweetpotato_scales import CO331_UNITS
from brapi_assistant.chat.chat_presenter import answer_summary
from brapi_assistant.contracts import AnalysisReport, Claim, MeasurementMeta
from brapi_assistant.mcp import brapi_mcp_server as server
from brapi_assistant.retrieval_review import _fingerprint
from part2_support import SYNTHETIC_BASE, synthetic_context


def variable(label, **fields):
    return KnownVariable.from_row({"observationVariableDbId": "V1", "observationVariableName": label, **fields})


@pytest.mark.parametrize("label,unit", [
    ("Synthetic yield computation tons per ha|CO_331:0000296", "t/ha"),
    ("Yield adjusted tons per ha|month 1|COMP:0000012", "t/ha"),
    ("Yield (kg/ha)", "kg/ha"), ("Mass [g]", "g"),
    ("Weight per NET plot in kg", "kg/plot"), ("Yield in kg per plant harvested", "kg/plant"),
    ("Number of plants established per NET plot", "plants/plot"), ("Number of storage roots per plant planted", "roots/plant"),
    ("Dry matter computing percent|day 1|after harvest|COMP:0000001", "%"),
    ("Protein measuring percentage", "%"), ("Concentration measuring mg per 100g by ICP", "mg/100 g"),
    ("Concentration measuring mg per 100g by NIRS", "mg/100 g"), ("Content measuring g per 100g", "g/100 g"),
    ("Content measuring mg per g DW", "mg/g"), ("Length measuring cm", "cm"),
    ("Area measuring mm2", "mm²"), ("Boiling time measuring in minutes", "min"),
])
def test_explicit_phrases_preserve_the_denominator(label, unit):
    v = variable(label)
    assert v.unit == unit and v.unit_evidence.kind == "inferred"
    assert "variable name" in unit_label(v)
    assert v.measurement().unit == unit and v.measurement().unit_evidence == v.unit_evidence


@pytest.mark.parametrize("empty", ["", None, "N/A", "null", "none", "unknown", "[]", "{}", "?"])
def test_ignore_placeholders_and_avoid_guessing_from_descriptions(empty):
    assert resolve_unit({"units": empty, "scaleName": "Yield", "traitDescription": "measure in kg",
                         "methodDescription": "weigh in g", "observationVariableDbId": "CO_331:0000296"}) == (None, None)


def test_do_not_replace_the_original_structured_unit_or_assume_it_is_missing():
    row = server._variable_row({"observationVariableName": "Plant height (cm)", "scale": {"units": "cm"}})
    unit, evidence = resolve_unit(row)
    assert row["units"] == unit == "cm" and evidence.kind == "declared"
    assert resolve_unit({"units": "mmol/L"})[0] == "mmol/L"
    assert resolve_unit({"scaleName": "kg per ha"})[0] == "kg/ha"
    assert resolve_unit({"traitName": "Flower measuring cm"})[0] == "cm"


def test_only_exact_ontology_identifiers_can_supply_scale():
    assert CO331_UNITS["CO_331:0000296"] == "t/ha" and CO331_UNITS["CO_331:0000297"] == "%"
    for bad in ("CO_331:296", "XCO_331:0000296", "CO_331:00002965", "CO_334:0000296", "0000296"):
        assert variable("Root yield", observationVariablePUI=bad).unit is None
    new = variable("Root yield", observationVariablePUI="CO_331:0000296")
    old = variable("Root yield|CO_331:0000296")
    assert new.unit == old.unit == "t/ha" and new.unit_evidence == old.unit_evidence


@pytest.mark.parametrize("fields", [
    {"units": "kg/ha", "observationVariableName": "Yield (t/ha)"},
    {"units": "mg/g", "scaleName": "mg/100 g"},
    {"traitName": "Mass measuring g", "observationVariableName": "Weight (kg)"},
    {"observationVariableName": "Diameter measuring mm|CO_331:2000028"},
    {"observationVariableName": "Root mass computation kg|CO_331:0000680"},
    {"observationVariableName": "Yield|CO_331:0000296", "observationVariablePUI": "CO_331:0000297"},
    {"observationVariableName": "Rating estimating 1-9", "scaleValidValues": '{"minimumValue": 0, "maximumValue": 9}'},
    {"observationVariableName": "Severity estimating 1-9", "scaleName": "Ordinal 0-5"},
    {"scaleName": "Ordinal 0-5", "units": "%"},
])
def test_conflicting_sources_never_create_a_claim_unit(fields):
    unit, evidence = resolve_unit(fields)
    assert unit is None and evidence.kind == "conflict"


@pytest.mark.parametrize("label", ["Unknown yield", "Canopy temperature measuring B0C", "Photo estimating 1-9|image|COMP:0000001",
                                   "Yield in kg/ha or t/ha", "Trial 1-9", "Weight in mg per unknown", "Plants|day 30|COMP:0000001"])
def test_no_unit_from_generic_text_compound_time_ambiguous_labels_or_corrupt_codes(label):
    assert variable(label).unit is None


def test_scale_is_never_a_physical_unit():
    v = variable("Disease estimating 0-5|week 4|COMP:0000001")
    assert v.unit is None and v.unit_evidence.kind == "scale" and v.unit_evidence.label == "0–5 scale"
    assert variable("Taste 2 pt scale").unit_evidence.label == "2-point scale"
    assert variable("Number of nodes per vine").unit_evidence.kind == "count"
    assert resolve_unit({"scaleName": "Ordinal 0-5"})[0] is None


@pytest.fixture
def ctx(tmp_path):
    return synthetic_context(cache_dir=tmp_path / "cache", out_dir=tmp_path / "out", run_id="run_unit_checks")


@pytest.mark.parametrize("label,unit,display", [
    ("Synthetic yield computation tons per ha|CO_331:0000296", "t/ha", "t/ha"),
    ("Synthetic disease estimating 0-5", None, "0–5 scale"),
    ("Synthetic dry matter computing percent", "%", "%"),
    ("Synthetic diameter measuring mm|CO_331:2000028", None, "Unit withheld"),
])
def test_end_to_end_units_and_scale_reach_claims_and_chat(ctx, label, unit, display):
    raw = server._variable_row({"observationVariableDbId": "V1", "observationVariableName": label, "scale": {"units": None}})
    meta = KnownMetadata.from_rows([], [raw, {"observationVariableDbId": "V2", "units": "mg"}],
                                   base_url=SYNTHETIC_BASE, complete=True)
    assert not raw["units"] and "V1" in meta.summary_for_model()
    ctx.variable_measurements = {v.variable_id: v.measurement() for v in meta.variables}
    result = server.dispatch(ctx, "get_observations", {"study_db_id": "S1", "variable_db_id": "V1"})
    assert result.ok and [r.endpoint for r in ctx.client.provenance()] == ["/observations"]
    aid = result.artifact_ids[0]
    manifest = ctx.registry.manifest(aid)
    assert manifest.measurement.unit == unit and manifest.measurement.unit_evidence
    altered = manifest.model_copy(update={"measurement": MeasurementMeta(unit="mg")})
    assert _fingerprint(manifest) != _fingerprint(altered)
    summary = at.dispatch_analyst(ctx.registry, "numeric_summary", {"artifact_id": aid})
    assert summary.ok
    claims = [Claim.model_validate(c) for c in summary.data["claims"]]
    mean = next(c for c in claims if c.kind == "mean")
    assert mean.unit == unit and mean.value == 18 and mean.denominator.n == 4
    assert all(c.unit is None for c in claims if c.kind == "count")
    assert all(c.unit == "%" for c in claims if c.kind == "ratio")
    controller = SimpleNamespace(ctx=ctx, execution_status="completed", notes=[],
                                 analysis=AnalysisReport(status="completed", claims=claims),
                                 retrieval=SimpleNamespace(status="completed", warnings=[], artifacts=[manifest]))
    shown = answer_summary(controller)
    assert display in shown and "Variable V1" in shown and "variable name" in shown
    if unit or display.endswith("scale"):
        assert "unit not stated" not in shown


def save(ctx, study, measurement):
    rows = [{"studyDbId": study, "observationVariableDbId": "V1", "observationDbId": study + str(i),
             "observationUnitDbId": study + "P" + str(i), "germplasmDbId": f"G{i}", "value": str(i)}
            for i in range(4)]
    return ctx.registry.save_table(rows, kind="observations", complete=True, columns={k: "text" for k in rows[0]},
                                   study_ids=[study], variable_ids=["V1"], measurement=measurement).artifact_id


@pytest.mark.parametrize("second", [None, "kg/ha", "mg/g"])
def test_do_not_borrow_the_first_tables_unit(ctx, second):
    first = save(ctx, "S1", MeasurementMeta(unit="t/ha"))
    other = save(ctx, "S2", MeasurementMeta(unit=second))
    for name, args in [
        ("gxe_partition", {"artifact_ids": [first, other]}),
        ("stress_indices", {"nonstress_artifact_id": first, "stress_artifact_id": other}),
        ("compare_trials_paired", {"base_artifact_id": first, "other_artifact_id": other}),
        ("compare_means", {"base_artifact_id": first, "other_artifact_id": other, "percent": "change", "base_study_db_id": "S1"}),
        ("concat_tables", {"artifact_ids": [first, other]}),
    ]:
        result = at.dispatch_analyst(ctx.registry, name, args)
        assert not result.ok and "unit" in result.error.message, (name, result.error)


def test_mismatched_scales_and_conflicts_cannot_be_pooled(ctx):
    for x, y in [("Disease estimating 1-9", "Disease estimating 0-5"), ("Mass measuring g", "Mass (kg)"),
                 ("Diameter measuring mm|CO_331:2000028", "Diameter measuring mm|CO_331:2000028")]:
        ids = [save(ctx, s, variable(label).measurement()) for s, label in (("S1", x), ("S2", y))]
        result = at.dispatch_analyst(ctx.registry, "gxe_partition", {"artifact_ids": ids})
        assert not result.ok and "unit" in result.error.message


def test_aliases_cannot_change_magnitude():
    def key(value):
        return comparison_key(MeasurementMeta(unit=value))
    assert key("T/HA") == key("t / ha") == key("t/ha") != key("kg/ha")
    assert key("mg/100 g") == key("mg per 100g") != key("mg/g")
    assert key("mg") != key("Mg")


@pytest.mark.parametrize("question,unit,blocked", [
    ("Which are over 5 kg/ha?", "t/ha", True), ("At least 5 t/ha?", "t/ha", False),
    ("Which are above 5?", "t/ha", False), ("Which are above 15%?", None, True),
    ("Which are above 15%?", "%", False), ("Above 5 mg per 100g?", "mg/g", True),
    ("How many over 0.5 mg/100 g?", "mg/100 g", False),
])
def test_unit_specific_cutoffs(question, unit, blocked):
    assert bool(threshold_problem(question, MeasurementMeta(unit=unit))) == blocked


def test_threshold_guard_uses_original_question_and_saves_no_bad_claim(ctx):
    aid = save(ctx, "S1", MeasurementMeta(unit="t/ha"))
    tools = GuardedAnalystTools(at.AnalystTools(ctx.registry), [aid], registry=ctx.registry,
                                question="How many plots were above 5 kg/ha?")
    assert anyio.run(tools.call, "table_info", {"artifact_id": aid}).ok
    result = anyio.run(tools.call, "threshold_count", {"artifact_id": aid, "threshold": 5.0})
    assert not result.ok and "No conversion" in result.error.message
    assert ctx.registry.artifact_ids() == [aid]


def test_duplicate_catalog_id_cannot_replace_a_unit():
    raw = [{"observationVariableDbId": "V1", "units": u} for u in ["g", "kg"]]
    metadata = KnownMetadata.from_rows([], raw, base_url=SYNTHETIC_BASE, complete=True)
    assert all(v.unit is None and v.unit_evidence.kind == "conflict" for v in metadata.variables)


def test_observation_labels_must_agree_across_all_rows_and_catalog():
    catalog = variable("Yield (t/ha)").measurement()
    for known in (catalog, None):
        measurement = check_observation_labels(known, {"Yield (kg/ha)", "Yield (t/ha)"})
        assert measurement.unit is None and measurement.unit_evidence.kind == "conflict"
    assert check_observation_labels(catalog, {"Yield"}).unit == "t/ha"
    assert check_observation_labels(catalog, {"Yield (kg/ha)"}).unit is None
    observed = check_observation_labels(None, {"Synthetic concentration measuring mg per 100g"})
    assert observed.unit == "mg/100 g" and "observation" in observed.unit_evidence.source
    assert check_observation_labels(None, {"Yield"}).unit is None


def test_timing_is_not_a_cutoff():
    assert threshold_problem("At 30 days after planting how many plots exceeded 5 kg/plot?",
                             MeasurementMeta(unit="kg/plot"), 5) is None


def test_shortened_yield_label_keeps_the_catalog_context():
    trait = "Synthetic yield computation tons per ha"
    known = variable(trait + "|CO_331:0000296", traitName=trait).measurement()
    assert check_observation_labels(known, {trait, trait + "|CO_331:0000296"}) == known
    assert check_observation_labels(known, {"Mass (kg)"}).unit is None
    assert variable("Diameter", observationVariablePUI="CO_331:2000028").unit is None
    assert variable("Synthetic (root) mass (g)").unit == "g"
    assert variable("Synthetic (kg) or (g)").unit is None
    assert threshold_problem("Above 5000 kg/ha?", known, 5)
