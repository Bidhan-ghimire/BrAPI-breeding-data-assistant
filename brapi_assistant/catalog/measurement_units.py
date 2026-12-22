"""Resolve display units from one BrAPI variable. No model, HTTP request or numerical conversion."""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping

from brapi_assistant.catalog.sweetpotato_scales import CO331_UNITS, DISPUTED_CO331
from brapi_assistant.contracts import ArtifactManifest, MeasurementMeta, UnitEvidence, unknown_metadata

# Match whole expressions. Case matters for symbols (mg and Mg are different).
_SYMBOLS = ("mg/100 g", "g/100 g", "µg/100 g", "mg/kg", "µg/g", "mg/g", "g/kg", "g/plant", "kg/plant",
            "g/plot", "kg/plot", "t/ha", "kg/ha", "g/m²", "roots/plot", "plants/plot", "roots/plant",
            "%", "mm²", "cm²", "m²", "mm", "cm", "m", "ha", "µg", "mg", "kg", "g", "°C", "min", "days")
_ALIASES = {symbol: symbol for symbol in _SYMBOLS}
_ALIASES.update({"percent": "%", "percentage": "%", "minutes": "min", "day": "days", "tonnes/ha": "t/ha",
                 "kilograms": "kg", "grams": "g", "kilograms/ha": "kg/ha", "T/HA": "t/ha",
                 "storage root/plot": "roots/plot", "storage root/plant": "roots/plant"})
_SCORE = re.compile(r"(?:^| )(?:estimating(?: by half points)?|scale|score|ordinal|rating)(?: scale)? "
                    r"(\d{1,2})\s*[-–]\s*(\d{1,2})(?: (?:by )?(?:Huaman|NCSU|CIP|Gruneberg))?$", re.I)
_ALTERNATIVES = re.compile(r"(?:^|[\s(\[])(?:%|[µmck]?g|[cm]?m|t/ha|kg/ha|kg/plot|mg/g|percent)"
                           r"(?:\s+(?:or|and|vs\.?)\s+|,\s*)", re.I)
_PUI = re.compile(r"CO_331:\d{7}")
_MISSING = {"-", "?", "unknown", "unspecified", "not supplied", "not stated", "not available", "not specified", "nan"}


def _text(value: Any) -> str:
    if not isinstance(value, str) or unknown_metadata(value) or value.strip().casefold() in _MISSING:
        return ""
    return " ".join(value.split())


def _symbol(text: str, crop: bool = False) -> str | None:
    text = re.sub(r"\s+per\s+|\s*/\s*", "/", text.replace("μ", "µ").replace("hectare", "ha"))
    text = re.sub(r"100\s*g\b", "100 g", text)
    text = re.sub(r"^(c?m|mm)2$", r"\1²", text)
    if text in {"tons/ha", "ton/ha"}:
        return "t/ha" if crop else "tons/ha"
    if text.lower() in ("percent", "percentage", "minutes", "days", "grams", "kilograms"):
        text = text.lower()
    return _ALIASES.get(text)


def _multiple_units(label: str, crop: bool) -> bool:
    bracketed = re.findall(r"\(([^()]{1,35})\)|\[([^\[\]]{1,35})\]", label)
    return len({unit for a, b in bracketed if (unit := _symbol(a or b, crop))}) > 1


def _name_unit(name: str, crop: bool) -> str | None:
    """Only explicit terminal phrases. Never treat a description, time suffix or ID as a unit."""
    if re.search(r"\b(?:not|except|without|unconfirmed|unknown)\b", name, re.I):
        return None
    if re.match(r"^(?:percentage|percent) of ", name, re.I) or name.lower().endswith(" as percent of check"):
        return "%"
    if re.search(r"\bper (?:NET )?plot in kg$", name):
        return "kg/plot"
    count = re.fullmatch(r"(?:Total )?[Nn]umber of (.+) per (?:NET )?(plot|plant)(?: planted| harvested)?", name)
    if count:
        item, basis = count.groups()
        if item.startswith("plants "):
            return f"plants/{basis}"
        if "storage roots" in item:
            return f"roots/{basis}"
    # Qualifiers such as NIRS and dry weight stay in the original label.
    name = re.sub(r" (?:by (?:NIRS|ICP)|DW|FW|of sample|planted|harvested)$", "", name)
    bracketed = re.search(r"\(([^()]{1,35})\)$|\[([^\[\]]{1,35})\]$", name)
    if bracketed:
        return _symbol(bracketed[1] or bracketed[2], crop)
    marked = re.split(r" (?:measuring(?: in)?|computing|computation|in) ", name)
    if len(marked) > 1 and (symbol := _symbol(marked[-1], crop)):
        return symbol
    suffix = re.search(r"(?:^| )((?:tonnes?|tons?|kg|t) per (?:ha|hectare)|(?:kg|t)/ha|%)$", name)
    return _symbol(suffix[1], crop) if suffix else None


def _conflict(reason: str) -> tuple[None, UnitEvidence]:
    return None, UnitEvidence(kind="conflict", source=reason)


def resolve_unit(row: Mapping[str, Any]) -> tuple[str | None, UnitEvidence | None]:
    """Check every applicable source, leaving original exported metadata untouched."""
    name = _text(row.get("observationVariableName"))
    trait = _text(row.get("traitName"))
    parts = name.split("|")
    pui = _text(row.get("observationVariablePUI"))
    suffix = parts[-1] if len(parts) > 1 and _PUI.fullmatch(parts[-1]) else ""
    if suffix and pui and re.fullmatch(r"(?:CO_\d+|COMP):\d+", pui) and pui != suffix:
        return _conflict("The variable name and persistent ID identify different ontology entries")
    code = pui if _PUI.fullmatch(pui) else suffix
    crop = bool(code or re.fullmatch(r"COMP:\d{7}", parts[-1]))
    declared = _text(row.get("units"))
    scale = _text(row.get("scaleName"))
    if _text(row.get("dataType")).lower() == "photo" or "image" in parts[1:]:
        return None, None

    candidates: list[tuple[str, str]] = []
    scales: list[tuple[str, str]] = []
    if any(_ALTERNATIVES.search(label) or _multiple_units(label, crop) for label in (parts[0], trait, scale, declared)):
        return None, UnitEvidence(kind="ambiguous", source="The label lists multiple possible units")
    if declared:
        # Preserve unfamiliar explicit symbols. Never treat serialized lists or markup as units.
        if (len(declared) > 60 or re.search(r"[<>{}\[\]|;,\x60]|(?:^| )or ", declared)
                or declared.startswith(("=", "+", "@"))):
            return None, UnitEvidence(kind="ambiguous", source="The structured field has no single readable unit")
        candidates.append((_symbol(declared, crop) or declared, "scale.units"))
    if code in CO331_UNITS:
        candidates.append((CO331_UNITS[code], code))
    for text, source in ((scale, "scale name"), (parts[0], "variable name"), (trait.split("|")[0], "trait name")):
        if not text:
            continue
        rating = _SCORE.search(text)
        points = re.search(r"\b(\d{1,2}) pt\.? scale$", text, re.I)
        if rating and int(rating[1]) < int(rating[2]):
            scales.append((f"{rating[1]}–{rating[2]} scale", source))
        elif points and int(points[1]) > 1:
            scales.append((f"{points[1]}-point scale", source))
        elif source == "scale name":
            if symbol := _symbol(text, crop):
                candidates.append((symbol, source))
        elif symbol := _name_unit(text, crop):
            candidates.append((symbol, source))

    if len({u for u, _ in candidates}) > 1 or len({s for s, _ in scales}) > 1 or (candidates and scales):
        values = {label: source for label, source in reversed(candidates + scales)}
        details = ", ".join(f"{label} in {source}" for label, source in values.items())
        return _conflict(f"Conflicting measurement labels ({details})")
    if declared:
        return declared, UnitEvidence(kind="declared", source="scale.units")
    if candidates:
        unit, source = candidates[0]
        if code in DISPUTED_CO331 and len(candidates) == 1:
            return _conflict(f"The scale for {code} needs confirmation from the data provider")
        if code in CO331_UNITS and len(candidates) > 1:
            source = f"{candidates[1][1]} and {code}"
        return unit, UnitEvidence(kind="inferred", source=source)
    if scales:
        label, source = scales[0]
        bounds = row.get("scaleValidValues")
        if isinstance(bounds, str):
            try:
                bounds = json.loads(bounds)
            except ValueError:
                bounds = None
        if isinstance(bounds, dict) and "–" in label:
            low, high = map(int, label.split()[0].split("–"))
            for key, limit in (("minimumValue", low), ("maximumValue", high)):
                value = bounds.get(key)
                if type(value) in (int, float) and value != limit:
                    bound = "minimum" if key == "minimumValue" else "maximum"
                    return _conflict(f"The {source} gives the {label} but the database records a {bound} of {value:g}")
        return None, UnitEvidence(kind="scale", label=label, source=source)
    if re.search(r"\b(?:counting|estimating) number$|^(?:Total )?[Nn]umber of ", parts[0]):
        return None, UnitEvidence(kind="count", label="count", source="variable name")
    return None, None


def unit_label(measure: Any, missing: str = "not stated") -> str:
    """Compact text for approvals, model input and review."""
    unit = getattr(measure, "unit", None)
    evidence = getattr(measure, "unit_evidence", None)
    if not evidence or evidence.kind == "declared":
        return unit or missing
    if evidence.kind in {"conflict", "ambiguous"}:
        return f"withheld. {evidence.source}. Verify the source record"
    return f"{unit or evidence.label} (from {evidence.source})"


def evidence_note(unit: str | None, evidence: UnitEvidence) -> str:
    if evidence.kind in {"conflict", "ambiguous"}:
        return f"{evidence.source}. Unit withheld. Check the source record before comparing results."
    if evidence.kind == "declared":
        return f"The database records {unit} in scale.units."
    if evidence.kind == "scale":
        return f"The {evidence.source} gives the {evidence.label}. Numeric codes can represent categories."
    if evidence.kind == "count":
        return f"The {evidence.source} describes a count."
    source = evidence.source if evidence.source.startswith("CO_") else f"the {evidence.source}"
    return f"The unit {unit} comes from {source}. The structured field gives no unit."


def measurement_notes(artifacts: Iterable[ArtifactManifest]) -> list[str]:
    """Keep provenance attached to each measured variable, even when claims are percentages or counts."""
    notes = []
    for artifact in artifacts:
        measurement = getattr(artifact, "measurement", None)
        evidence = getattr(measurement, "unit_evidence", None)
        if evidence is not None and artifact.kind == "observations":
            ids = ", ".join(artifact.variable_ids)
            notes.append(f"Variable {ids}. {evidence_note(measurement.unit, evidence)}")
    return list(dict.fromkeys(notes))


def comparison_key(measure: MeasurementMeta) -> tuple[str, str]:
    """Allow spelling differences only. Never assume an unknown scale matches a known one."""
    evidence = measure.unit_evidence
    if evidence is not None:
        if evidence.kind in {"scale", "count"}:
            return evidence.kind, evidence.label or ""
        if evidence.kind in {"ambiguous", "conflict"}:
            return "unresolved", evidence.source
    unit = _text(measure.unit)
    return "unit", _symbol(unit) or unit


# Recognize explicit measurement cutoffs in the person's original wording.
_LIMIT = re.compile(r"(?<![\w./])(?P<number>[-+]?\d+(?:\.\d+)?)\s*"
                    r"(?P<unit>(?:µg|mg|kg|g|t|tons?|tonnes?)(?:\s*/\s*|\s+per\s+)(?:100\s*g|g|kg|ha|hectare|plant|plot)"
                    r"|%|percent(?:age)?|µg|mg|kg|g|mm²|cm²|m²|cm|mm|m|°C|days)(?!\w|\s*/)")


def threshold_problem(question: str, measurement: MeasurementMeta, threshold: float | None = None) -> str | None:
    """A numeric cutoff may not be silently applied in another unit."""
    kind, known = comparison_key(measurement)
    if kind == "unresolved":
        return "Check the conflicting measurement labels before using a numeric threshold."
    for match in _LIMIT.finditer(question):
        if threshold is not None and float(match["number"]) != threshold:
            before = question[:match.start()].rstrip()
            if not re.search(r"(?:\b(?:above|below|over|under|least|most|than|threshold)|[<>]=?)$", before, re.I):
                continue  # e.g. 30 days after planting, above 5 kg/plot
            return "Use the stated cutoff in the recorded unit. No conversion was applied."
        stated = match["unit"]
        if kind != "unit" or not known or (_symbol(stated, crop=known == "t/ha") or stated) != known:
            return (f"The question gives {stated} but the table's unit is {unit_label(measurement)}. "
                    "Check the variable and supply the threshold in the recorded unit. No conversion was applied.")
    return None


def check_observation_labels(known: MeasurementMeta | None, names: set[str]) -> MeasurementMeta:
    """Check the actual labels supplied for this ID. No guessing from rows of another variable."""
    observed = next(iter(names)) if len(names) == 1 else None
    meta = known or MeasurementMeta()
    meta = meta.model_copy(update={"trait": meta.trait or observed})
    if comparison_key(meta)[0] == "unresolved":
        return meta
    established = comparison_key(meta) != ("unit", "")
    for name in sorted(names):
        # The catalog already checked its own trait text together with its full identifier.
        # A shortened copy in the observations has lost that context (e.g. "tons per ha").
        if known and known.unit_evidence and name == known.trait:
            continue
        unit, evidence = resolve_unit({"observationVariableName": name})
        if evidence is None:
            continue
        candidate = MeasurementMeta(unit=unit, unit_evidence=evidence)
        if evidence.kind in {"conflict", "ambiguous"} or (established and comparison_key(candidate) != comparison_key(meta)):
            issue = UnitEvidence(kind="conflict", source="The observation labels disagree about the variable's unit or scale")
            return meta.model_copy(update={"unit": None, "unit_evidence": issue})
        if not established:
            source = evidence.source.replace("variable name", "observation variable name")
            meta = meta.model_copy(update={"unit": unit, "unit_evidence": evidence.model_copy(update={"source": source})})
            established = True
    return meta
