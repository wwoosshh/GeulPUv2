"""Choose CI work from a Git diff. Unknown inputs keep the normal build."""
import json
import os
import re
import subprocess
from pathlib import Path

MODULES = ("커널", "백엔드", "엔진/파일.gl", "엔진/리눅스/파일.gl",
           "시험/모듈해시.txt", "시험/모듈해시70.txt", "시험/SASS넘침.txt",
           "시험/글저장소커밋.txt", "시험/모듈점검.py", "시험/ci_scope.py", ".github/workflows/ci.yml")


def docs_only(path):
    # The CLI guide is packaged and tested against the executable. Contracts,
    # changelog fragments and experiment templates are also machine inputs.
    if path == "docs/cli.md" or path.startswith("문서/바뀐것.d/"):
        return False
    return (path in {"README.md", "README.ko.md", "CONTRIBUTING.md", "지원범위.md",
                     "사용안내.md", "디버거안내.md", "연구자안내.md", "모델평가안내.md"}
            or (path.startswith(("docs/", "문서/")) and path.endswith(".md"))
            or (path.startswith("docs/img/") and path.endswith((".png", ".svg", ".jpg", ".webp"))))


def classify(paths):
    if paths and all(map(docs_only, paths)):
        return "docs"
    if any(p == m or p.startswith(m + "/") for p in paths for m in MODULES):
        return "modules"
    return "build"


def git(*args):
    result = subprocess.check_output(["git", *args]).decode("utf-8")
    return result.removesuffix("\0") if "-z" in args else result.strip()


def api(path):
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"], timeout=10))


def verified(base, number):
    """Return only a successful PR run's tested merge tree, never its title or branch tip alone."""
    runs = api("actions/workflows/ci.yml/runs?event=pull_request&status=success&per_page=20")
    for run in runs["workflow_runs"]:
        # GitHub can clear run.pull_requests after the head branch is deleted.
        # The workflow records base and merge SHAs. Check both parents independently.
        match = re.fullmatch(rf"CI #([0-9]+) · {base} · ([0-9a-f]{{40}})", run["display_title"])
        if not match or run["conclusion"] != "success" or run["event"] != "pull_request":
            continue
        if number and match[1] != number:
            continue
        commit = api("git/commits/" + match[2])
        if commit["sha"] == match[2] and [p["sha"] for p in commit["parents"]] == [base, run["head_sha"]]:
            return run["head_sha"], commit["tree"]["sha"], run["html_url"]
    return None


def plan(base, number):
    if not base or not re.fullmatch("[0-9a-f]{40}", base) or base == "0" * 40:
        return "modules", ""
    # --no-renames checks both paths when a source file moves into docs/.
    def changes(ref):
        return classify(git("diff", "--no-renames", "--name-only", "-z", ref, "HEAD", "--").split("\0"))

    mode = changes(base)
    if mode == "docs":
        return mode, base
    try:
        result = verified(base, number)
        if result:
            head, tree, url = result
            if git("rev-parse", "HEAD^{tree}") == tree:
                print(f"Identical tree already tested on Windows and Linux: {url}")
                return "verified", base
            # A previous revision is usable only on this PR, on the same base,
            # with the tested content present in local history.
            if number and git("rev-parse", head + "^{tree}") == tree:
                print(f"Checking changes since {url}")
                return changes(head), head
    except (OSError, ValueError, LookupError, TypeError, subprocess.SubprocessError) as exc:
        print(f"Prior results unavailable ({type(exc).__name__}). Using the base diff.")
    return mode, base


if __name__ == "__main__":
    base = os.getenv("BASE") or os.getenv("BEFORE")
    try:
        mode, ref = plan(base, os.getenv("PR_NUMBER", ""))
    except (UnicodeError, subprocess.CalledProcessError):
        mode, ref = "modules", ""
    print(f"CI: {mode} (base {ref or 'none'})")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        if mode in {"verified", "docs"}:
            print("skip=true", file=stream)
        print(f"mode={mode}\nfrom={ref}", file=stream)
