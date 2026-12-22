"""Offline release checks. No network, Hub credentials or live app required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/deploy_space.py"
spec = importlib.util.spec_from_file_location("deploy_space", SCRIPT)
space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(space)


def test_only_published_stable_releases_deploy():
    release = {"tag_name": "v2.0", "draft": False, "prerelease": False}
    event = {"action": "published", "release": release}
    assert space.release_tag("release", event) == "v2.0"
    assert space.release_tag("workflow_dispatch", {}) is None
    for flag in ("draft", "prerelease"):
        with pytest.raises(ValueError):
            space.release_tag("release", {**event, "release": {**release, flag: True}})
    with pytest.raises(ValueError):
        space.release_tag("release", {**event, "action": "edited"})


def test_release_selects_runtime_files_and_the_space_card(monkeypatch):
    paths = sorted(space.FILES) + [
        space.CARD, "brapi_assistant/ui/app.py", "brapi_assistant/__init__.py",
        "README.md", "tests/test_app_space.py", "brapi_assistant/logs.txt",
        ".github/scripts/deploy_space.py", "eval/harness.py", "app.py", "agents/analyst.py",
    ]
    tree = "".join(f"100644 blob {i:040x}\t{p}\0" for i, p in enumerate(paths))
    read = Mock(return_value=tree.encode())
    monkeypatch.setattr(space.subprocess, "check_output", read)
    files = space.app_files("a" * 40)
    assert set(files) == space.FILES | {
        "README.md", "brapi_assistant/ui/app.py", "brapi_assistant/__init__.py",
    }
    assert files["README.md"] == f"{paths.index(space.CARD):040x}"
    assert set(space.app_files(space.V1_1)) == space.FILES | {"README.md", "app.py", "agents/analyst.py"}
    read.return_value = tree.replace("100644", "120000", 1).encode()
    with pytest.raises(ValueError, match="non-file"):
        space.app_files("a" * 40)


def test_migration_preserves_space_only_files_and_repeat_is_empty():
    old = {"app_space.py": "1", "app.py": "2"}
    current = {**old, ".gitattributes": "3", "custom.py": "4"}
    new = {"app_space.py": "5", "brapi_assistant/ui/app.py": "6"}
    assert space.changes(old, current, new) == (new, ["app.py"])
    assert space.changes(new, {**new, "custom.py": "4"}, new) == ({}, [])


@pytest.mark.parametrize("desired", [{}, {"app.py": "release"}])
def test_never_remove_or_replace_independent_edits(desired):
    with pytest.raises(RuntimeError, match="independently"):
        space.changes({"app.py": "old"}, {"app.py": "custom"}, desired)


def test_preview_checks_permission_and_release_makes_one_guarded_commit(monkeypatch):
    old, new = {"app.py": "1"}, {"brapi_assistant/ui/app.py": "2"}
    api = Mock()
    api.space_info.return_value = SimpleNamespace(
        sha="before", siblings=[SimpleNamespace(rfilename="app.py", blob_id="1")])
    api.list_repo_commits.return_value = [SimpleNamespace(message="")]
    api.create_commit.return_value = SimpleNamespace(oid="after")
    api.get_space_runtime.return_value = SimpleNamespace(raw={"sha": "after"}, stage="RUNNING")
    monkeypatch.setattr(space, "app_files", lambda ref: old if ref == space.V1_1 else new)
    monkeypatch.setattr(space.subprocess, "check_output", Mock(return_value=b"example"))
    commit = "c" * 40
    space.deploy(api, commit, 1, None)
    api.auth_check.assert_called_once_with(space.SPACE, repo_type="space", write=True)
    api.create_commit.assert_not_called()

    space.deploy(api, commit, 2, "v2.0")
    api.create_commit.assert_called_once()
    args = api.create_commit.call_args.kwargs
    assert args["parent_commit"] == "before" and args["revision"] == "main"
    assert [op.path_in_repo for op in args["operations"]] == ["brapi_assistant/ui/app.py", "app.py"]
    assert isinstance(args["operations"][1], space.CommitOperationDelete)
    api.get_space_runtime.assert_called_once_with(space.SPACE)
    api.list_repo_commits.return_value = [SimpleNamespace(message=args["commit_description"])]
    with pytest.raises(RuntimeError, match="newer release"):
        space.deploy(api, "b" * 40, 1, "v1.9")
    api.create_commit.assert_called_once()


def test_failed_build_is_reported():
    api = Mock()
    api.get_space_runtime.return_value = SimpleNamespace(stage="BUILD_ERROR", raw={"sha": "new"})
    with pytest.raises(RuntimeError, match="BUILD_ERROR"):
        space.wait_for_build(api, "new")
