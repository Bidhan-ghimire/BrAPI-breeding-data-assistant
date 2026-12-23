"""Session-local evidence for one question. Display only, with no model calls or file access."""
from __future__ import annotations

import html
from typing import Any

from brapi_assistant.catalog.measurement_units import measurement_notes
from brapi_assistant import brapi_client
from brapi_assistant.chat.chat_presenter import scope_lines
from brapi_assistant.run import CATALOG_PROMPT, DATA_REVIEW_PROMPT


def _calculations(claims: list[Any], artifacts: list[Any]) -> str:
    """Preserve the actual number, not the final report table's four-decimal display."""
    scales: dict[str, set[str | None]] = {}
    for a in artifacts:
        evidence = a.measurement.unit_evidence
        label = evidence.label if evidence and evidence.kind in {"scale", "count"} else None
        scales.setdefault(a.sha256, set()).add(label)
    lines = ["| Statistic | Value | Unit or scale | Sample | Scope | Claim ID |", "|---|---|---|---|---|---|"]
    for c in claims:
        scope = ", ".join(f"{k}={v}" for k, v in c.filters.items()) or "All"
        value = str(c.value) if c.value is not None else f"Unavailable ({c.missing_reason})"
        labels = {label for h in c.source_artifact_hashes for label in scales.get(h, {None})}
        unit = c.unit
        if not unit and c.kind in {"mean", "min", "max", "sd", "median"} and len(labels) == 1:
            unit = next(iter(labels))
        label = c.kind
        if label == "ratio":
            label = c.transformation.split(";", 1)[0].split(" =", 1)[0]
        cells = [label, value, unit or "—", f"{c.denominator.n} {c.denominator.name}", scope, c.claim_id]
        lines.append("| " + " | ".join(cell.replace("|", "&#124;").replace("\n", " ") for cell in cells) + " |")
    return "\n".join(lines)


def _request_log(controller: Any) -> str:
    requests = [*getattr(controller, "catalog_requests", []), *getattr(controller, "requests", [])]
    # Never include request parameters, headers, raw responses or local paths here.
    return "\n".join(f"{r.get('requested_at_utc', '')}  {r.get('origin', '')}  {r.get('endpoint', '')}  "
                     f"{r.get('http_status') or 'no response'}  {r.get('request_id', '')}" for r in requests)


def update_report(state: dict, job: Any, event: tuple[str, Any], finished: bool) -> dict:
    """Record the screen that was actually shown. History never carries into a new job."""
    c = job.controller
    prompt = event[1] if event[0] == "prompt" else ""
    parts = dict(state.get("report_sections", {}))
    if prompt == CATALOG_PROMPT:
        parts["Catalog request"] = c.catalog_approval_screen()
    if str(prompt).startswith("approve / edit / cancel"):
        ids = ", ".join(c.plan.scope.study_ids)
        plan = c.approval_screen() + "\n\nAll matched study IDs: " + (ids or "none")
        if c.manifest.observation_variable_ids and brapi_client.reads_plot_records(c.manifest.base_url):
            plan += "\nOnly approved traits appear in tables, previews and answers. Raw pages remain in the local request cache."
        prior = parts.get("Retrieval plan")
        if prior and prior != plan:
            old = parts.get("Earlier plans", "")
            parts["Earlier plans"] = (old + "\n\n" + parts.get("Studies and traits", "") + "\n\n" + prior).strip()
        if "Data preview" in parts:
            parts["Earlier previews"] = (parts.get("Earlier previews", "") + "\n\n" + parts.pop("Data preview")).strip()
            for key in ("Units and rating scales", "Retrieval notes"):
                parts.pop(key, None)
        parts["Studies and traits"] = "\n".join(scope_lines(c, exact=True))
        parts["Retrieval plan"] = plan
    if prompt == DATA_REVIEW_PROMPT:
        preview = c.data_review_screen()
        prior = parts.get("Data preview")
        if prior and prior != preview:
            parts["Earlier previews"] = (parts.get("Earlier previews", "") + "\n\n" + prior).strip()
        parts["Data preview"] = preview
    if finished or job.answer_shown:
        parts["Answer and evidence"] = c.answer_markdown()
    if not parts:
        return state

    database = getattr(getattr(c, "config", None), "database", None)
    if database:
        parts["Database"] = f"{database} · {c.base_url}"
    review = getattr(c, "data_review", {}) or {}
    status = []
    setup = getattr(c, "catalog_setup", None) or {}
    if setup:
        status.append(f"Catalogs — {setup['status']} (approval by {setup.get('issued_by') or 'no one yet'})")
    approval = getattr(c, "approval", None)
    if "Retrieval plan" in parts:
        decision = (f"approved ({approval.approval_id})" if approval else
                    "awaiting approval" if str(prompt).startswith("approve / edit / cancel") else "no current approval")
        status.append("Retrieval — " + decision)
    if "Data preview" in parts and review:
        status.append("Data review — " + review["status"])
    if finished or job.answer_shown:
        if hasattr(c, "acceptance"):
            status.append(f"Result — {c.execution_status}. Review — {c.acceptance}.")
        analysis = getattr(c, "analysis", None)
        retrieval = getattr(c, "retrieval", None)
        if (getattr(analysis, "claims", None) and analysis.status == "completed" and c.execution_status == "completed"
                and getattr(retrieval, "status", None) == "completed"):
            parts["Results at full precision"] = _calculations(analysis.claims, retrieval.artifacts)
            parts["Statistical methods"] = "\n".join(dict.fromkeys(claim.transformation for claim in analysis.claims))
            if any(claim.kind != "count" for claim in analysis.claims):
                parts["Statistical methods"] += "\nDistinct IDs alone do not establish statistical independence."
        limits = [n for n in getattr(analysis, "caveats", []) if not n.lower().startswith(("model:", "model note:", "key claims (model"))]
        limits += [f"Excluded {e.count} — {e.reason}" for e in getattr(analysis, "exclusions", []) if e.count]
        limits += [f"Excluded {e.count} — {e.reason}" for claim in getattr(analysis, "claims", []) for e in claim.exclusions if e.count]
        parts["Data quality and exclusions"] = "\n".join(dict.fromkeys(limits))
    if "Data preview" in parts or finished or job.answer_shown:
        retrieval = getattr(c, "retrieval", None)
        parts["Units and rating scales"] = "\n".join(measurement_notes(getattr(retrieval, "artifacts", [])))
        parts["Retrieval notes"] = "\n".join(w for w in getattr(retrieval, "warnings", [])
                                             if not w.lower().startswith("model note:"))
    if finished or job.answer_shown:
        # Original prompts are evidence from an earlier stage, not a new request for permission.
        for title in ("Data preview", "Catalog request", "Retrieval plan"):
            if title in parts and not parts[title].startswith("Archived"):
                parts[title] = "Archived screen from this question. See Review decisions for the current status.\n\n" + parts[title]
    parts["Review decisions"] = "\n".join(status)
    parts["Request log"] = _request_log(c)
    # The most useful section is first, regardless of how many prompts were needed.
    order = ("Results at full precision", "Database", "Data preview", "Studies and traits", "Review decisions",
             "Units and rating scales", "Data quality and exclusions", "Statistical methods", "Answer and evidence",
             "Retrieval plan", "Catalog request", "Retrieval notes", "Request log", "Earlier plans", "Earlier previews")
    if finished or job.answer_shown:
        order = ("Results at full precision", "Review decisions", "Answer and evidence", *order)
    elif prompt == CATALOG_PROMPT:
        order = ("Catalog request", *order)
    elif str(prompt).startswith("approve / edit / cancel") and not parts.get("Studies and traits"):
        order = ("Retrieval plan", *order)
    parts = {k: parts[k] for k in order if parts.get(k)}
    text = "\n\n".join(f"## {k}\n\n{v}" if len(parts) > 1 else v for k, v in parts.items())
    return {**state, "report_sections": parts, "full_report": text}


def _display(text: str, *, tables: bool) -> str:
    """Only our own markup. Decode preview cell escapes once, then escape every value for HTML."""
    if not tables:
        return "<pre>" + html.escape(text) + "</pre>"
    out = []
    in_table = False
    for line in [*text.splitlines(), ""]:
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line[1:-1].split("|")]
            if in_table and all(c == "---" for c in cells):
                continue
            tag = "td" if in_table else "th"
            if not in_table:
                out.append('<div class="evidence-table" tabindex="0"><table>')
                in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{html.escape(html.unescape(c))}</{tag}>" for c in cells) + "</tr>")
        else:
            if in_table:
                out.append("</table></div>")
                in_table = False
            if line:
                clean = line.lstrip("# ").replace("**", "")
                tag = "h4" if line.startswith("### ") else "p"
                out.append(f"<{tag}>{html.escape(html.unescape(clean))}</{tag}>")
    return "".join(out)


def report_html(state: dict | None) -> str:
    parts = (state or {}).get("report_sections", {})
    if not parts:
        return "<p>Your request, data preview and results will appear here as you go.</p>"
    blocks = []
    for i, (title, body) in enumerate(parts.items()):
        content = _display(body, tables=title in {"Data preview", "Results at full precision"})
        blocks.append(f"<details{' open' if i == 0 else ''}><summary>{html.escape(title)}</summary>{content}</details>")
    return "".join(blocks)
