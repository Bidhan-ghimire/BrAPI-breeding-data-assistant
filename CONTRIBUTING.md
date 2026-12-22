# Contributing to BreedAPI Data Assistant

A reproducible question, a corrected calculation or a clearer example can help
other people working with breeding data. You can report a problem without
setting up Python.

## Report a problem or suggest a feature

[Search existing issues](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/issues)
and add any new details to a matching report. Otherwise, [open a bug report or
feature request](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/issues/new/choose).

For an unexpected result, include the question, the step where the result
changed, and a small example someone else can verify. For example, two
plots with recorded yields of 0 and 12 kg and a third with no measurement
should give two observations, one missing value and a mean of 6 kg.

Issues and pull requests are public. Use invented examples or data you have
permission to share. Keep credentials, private trials, chat logs, cached
records and full reports out of posts and commits.

## Find the code

[app_space.py](app_space.py) launches the Hugging Face app. Keep it at the
project root alongside the [brapi_assistant](brapi_assistant/) package.
[run.py](brapi_assistant/run.py) controls a run, [brapi_client.py](brapi_assistant/brapi_client.py)
talks to the database, and [llm.py](brapi_assistant/llm.py) connects to the model.

| Package | What it contains |
| --- | --- |
| [agents](brapi_assistant/agents/) | Coordinator, Retriever, Analyst and plan permissions |
| [analysis](brapi_assistant/analysis/) | Calculations and statistical tools |
| [catalog](brapi_assistant/catalog/) | Catalog summaries, lists, counts and metadata |
| [chat](brapi_assistant/chat/) | Conversation state, routing and answers |
| [mcp](brapi_assistant/mcp/) | MCP servers and client connections |
| [ui](brapi_assistant/ui/) | Gradio interface, help and styling |

Import modules by their package names, for example `from brapi_assistant.ui import app`.
Run the two offline helpers from the repository root with the project interpreter.

```sh
python -m brapi_assistant.llm --smoke --mock-model
python -m brapi_assistant.analysis.analyst_tools
```

## Make a change

Fork the repository on GitHub and clone your fork. In the clone, start a
branch from `dev`. This also works if your fork only has the published branch.

```sh
git remote add upstream https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant.git
git fetch upstream dev
git switch --no-track -c my-change upstream/dev
```

If you already have an `upstream` remote for this project, skip the first command.
Keep the change focused. For a bug fix, add a test that reproduces the original
problem with synthetic data. [The plot record tests](tests/test_plot_records.py)
show how to supply fake BrAPI responses and check which values the assistant keeps.

## Run the offline tests

Use Python 3.11 to match the hosted app and GitHub Actions. Run these commands
from the repository root. Package installation needs internet access. The
default tests need no API keys, database access or running model.

### macOS and Linux

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest -q -rs
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q -rs
```

For a focused check, append a file such as `tests/test_plot_records.py` to
the pytest command. Run the full suite before submitting code.
[`pytest.ini`](pytest.ini) excludes tests marked `live` or `model`.
[The test fixtures](tests/conftest.py) block external connections during
ordinary tests. Keep those protections in place. Some checks skip when a
local snapshot is unavailable. The `-rs` flag shows why.

## Open a pull request

Push your branch to your fork. On GitHub, select **`dev`** in this repository
as the base branch. The maintainer publishes from `codex/initial-release`.

Explain what changed, link any related issue and list the checks you ran.
Mention anything you could not test. For a change to data access or analysis,
show what a user would approve and how they could check the result.
[GitHub Actions](https://github.com/Bidhan-ghimire/BrAPI-breeding-data-assistant/actions/workflows/tests.yml)
runs the offline suite on pushes and pull requests.

## Publishing the Space

When the maintainer publishes a stable GitHub release from `codex/initial-release`,
[Deploy Hugging Face Space](.github/workflows/deploy-space.yml) runs the offline
tests against that exact commit. If they pass, the workflow updates the
[Space](https://huggingface.co/spaces/bidhanghimire/brapi-breeding-assistant)
and checks that the new revision starts. Pushes, tags alone, drafts and
prereleases leave the Space unchanged.

Use **Run workflow** on `codex/initial-release` for a read-only preview.
The `HF_TOKEN` Actions secret needs write access to this Space only.
Make app changes on GitHub, including edits to [the Space card](huggingface/README.md).
If a managed file differs on the Space, review the change before retrying.
If a build fails after upload, check the Space logs and publish a corrected release.
