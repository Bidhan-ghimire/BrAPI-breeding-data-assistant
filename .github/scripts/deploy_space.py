"""Deploy the tested release to the existing Space. Manual runs only preview."""

import json
import os
from pathlib import Path
import re
import subprocess
import time

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

SPACE = "bidhanghimire/brapi-breeding-assistant"
# The first deployment migrates the flat layout that is currently on the Space.
V1_1 = "6dd017f0ab9a99125e161bbdde646a8b4e46b9ae"
MARKER = re.compile(r"GitHub source ([0-9a-f]{40}) run ([0-9]+)")
FILES = {"app_space.py", "requirements.txt", "LICENSE", "ACCESS_NOTES.md"}
CARD = "huggingface/README.md"


def app_files(commit):
    """Return Space paths and Git blob IDs from a committed tree, never the worktree."""
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected a full Git commit ID")
    legacy = commit == V1_1
    pattern = r"(?:agents/)?\w+\.py" if legacy else r"brapi_assistant/(?:\w+/)*\w+\.py"
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit])
    files = {}
    for entry in tree.decode().split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        if path not in FILES and path != CARD and not re.fullmatch(pattern, path):
            continue
        mode, kind, oid = meta.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError(f"Refusing non-file entry {path}")
        files["README.md" if path == CARD else path] = oid
    required = FILES | {"README.md", "app.py" if legacy else "brapi_assistant/ui/app.py"}
    if not required <= files.keys():
        raise ValueError(f"Incomplete release, missing {sorted(required - files.keys())}")
    return files


def changes(previous, current, desired):
    """Only retire previously deployed paths. Preserve unrelated Space files."""
    updates, removals = {}, []
    for path in sorted(previous.keys() | desired.keys()):
        if current.get(path) == desired.get(path):
            continue
        if current.get(path) != previous.get(path):
            raise RuntimeError(f"Space file changed independently. Review {path} before deploying.")
        if path in desired:
            updates[path] = desired[path]
        else:
            removals.append(path)
    return updates, removals


def release_tag(event, payload):
    if event == "workflow_dispatch":
        return None
    release = payload["release"]
    if (event != "release" or payload["action"] != "published"
            or release["draft"] is not False or release["prerelease"] is not False):
        raise ValueError("Only published stable releases can deploy")
    return release["tag_name"]


def wait_for_build(api, revision):
    for _ in range(60):
        runtime = api.get_space_runtime(SPACE)
        if runtime.raw.get("sha") == revision:
            if runtime.stage == "RUNNING":
                print(f"Space running at {revision}")
                return
            if runtime.stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
                raise RuntimeError(f"Check the Space logs. Stage {runtime.stage}")
        time.sleep(10)
    raise TimeoutError(f"Could not confirm that Space revision {revision} started")


def deploy(api, commit, run, tag):
    api.auth_check(SPACE, repo_type="space", write=True)
    info = api.space_info(SPACE, files_metadata=True)
    current = {f.rfilename: f.blob_id for f in info.siblings}
    prior = V1_1
    for item in api.list_repo_commits(SPACE, repo_type="space", revision=info.sha):
        match = MARKER.fullmatch((item.message or "").strip())
        if match:
            prior = match[1]
            if tag and int(match[2]) > run:
                raise RuntimeError("A newer release was already deployed")
            break
    updates, removals = changes(app_files(prior), current, app_files(commit))
    print(f"Space write access confirmed. {len(updates)} uploads, {len(removals)} retired files.")
    if tag is None:
        print("Preview complete. No changes sent to Hugging Face.")
        return
    if not updates and not removals:
        print("The release files are already on the Space.")
        wait_for_build(api, info.sha)
        return

    operations = [
        CommitOperationAdd(path, subprocess.check_output(["git", "cat-file", "blob", oid]))
        for path, oid in updates.items()
    ]
    operations.extend(CommitOperationDelete(path, is_folder=False) for path in removals)
    result = api.create_commit(
        repo_id=SPACE, repo_type="space", revision="main", parent_commit=info.sha,
        operations=operations, commit_message=f"Deploy GitHub release {tag}",
        commit_description=f"GitHub source {commit} run {run}",
    )
    print(f"Uploaded {commit} in one Space commit {result.oid}")
    wait_for_build(api, result.oid)


if __name__ == "__main__":
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set the Actions secret HF_TOKEN with write access to this Space.")
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    tag = release_tag(os.environ["GITHUB_EVENT_NAME"], event)
    deploy(HfApi(token=True), os.environ["GITHUB_SHA"], int(os.environ["GITHUB_RUN_NUMBER"]), tag)
