"""Keep visible version notes and the document index in sync. Python 3.10+, no dependencies.

python -I -X utf8 도구/doc_versions.py
python -I -X utf8 도구/doc_versions.py --update README.md README.ko.md
python -I -X utf8 도구/doc_versions.py --release --update docs/support.md 지원범위.md
"""
import argparse
from datetime import date
import hashlib
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
INDEX = "docs/versions.md"
VERSION = "앱/판.gl"
# Machine inputs and verbatim upstream evidence must stay byte-identical.
SKIP = (".claude/", ".github/", "문서/바뀐것.d/", "experiments/_template/",
        "앱/data/experiment-template-", "repro-kit/independent/upm-ging-2026-11/bundle/")
SPECIAL = {INDEX, "CLAUDE.md", "앱/DESIGN.md"}
NOTE = re.compile(r"(?m)^<!-- geulpu-doc (\S+) (\S+) (\S+) (\S+) ([0-9a-f]{16}) -->\n[^\n]*\n\n")
APP = re.compile(r'앱판\s*=\s*"([\d.]+)"')
CORE = ["README.md", "README.ko.md", "docs/user-guide.md", "사용안내.md", "docs/support.md", "지원범위.md",
        "docs/debugger-guide.md", "디버거안내.md", "docs/research-guide.md", "연구자안내.md",
        "docs/model-evaluation-guide.md", "모델평가안내.md", "docs/cli.md", "문서/명령줄.md",
        "docs/python-api.md", "문서/파이썬API.md", "docs/development.md", "문서/개발.md",
        "계약/contract.md", "계약/계약.md", "docs/versioning.md", "문서/버전규칙.md"]


def git(*args):
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=ROOT).decode("utf-8")


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def write(path, text):
    if not (ROOT / path).exists() or read(path) != text:
        (ROOT / path).write_text(text, encoding="utf-8", newline="\n")


def history():
    """Read the app version at each document edit on the first-parent history, including before the first tag."""
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        raise SystemExit("Version import requires a full clone.")
    lines = git("log", "--first-parent", "--reverse", "--no-renames", "--format=@%H %cs", "--name-only",
                "--", VERSION, "*.md").splitlines()
    first, last = {}, {}
    version = None
    for block in re.split(r"(?m)^@", "\n".join(lines))[1:]:
        head, *paths = block.splitlines()
        rev, day = head.split()
        if VERSION in paths:
            version = "v" + APP.search(git("show", rev + ":" + VERSION)).group(1)
        if version is None:
            raise SystemExit("Cannot identify historical app version at " + rev)
        for path in paths:
            if path.endswith(".md"):
                first.setdefault(path, (version, day))
                last[path] = (version, day)
    return first, last


def render(path, body, info):
    version, day, original, created = info
    digest = hashlib.sha256(body.encode()).hexdigest()[:16]
    lang_ko = path.endswith(".ko.md") or (re.search("[가-힣]", path) and path not in
             {"계약/contract.md", "도구/pypi/README.md", "교차검증/쌍/기준결과/README.md"})
    link = posixpath.relpath(INDEX, posixpath.dirname(path) or ".")
    title, index = ("문서 기준", "버전 현황") if lang_ko else ("Doc version", "Version index")
    # PyPI renders its own copy outside the repository.
    if path == "도구/pypi/README.md":
        link = "https://github.com/wwoosshh/GeulPUv2/blob/main/" + INDEX
    note = f"<!-- geulpu-doc {version} {day} {original} {created} {digest} -->\n"
    caption = f'<sub>{title} <b>{version}</b> · {day} · <a href="{link}">{index}</a></sub>'
    if path in ("README.md", "README.ko.md"):
        where = body.index("</div>")
        caption = '<p align="center">' + caption + '</p>'
    else:
        where = body.index("\n") + 1
        if body[where:].startswith("\n"):
            where += 1
        label = "최초 등록" if lang_ko else "First seen"
        caption = '<p>' + caption.replace("</sub>", f' · {label} {original} ({created})</sub>') + '</p>'
    return body[:where] + note + caption + "\n\n" + body[where:]


def make_index(items, current):
    def group(path):
        if path in CORE:
            return 0
        if path.startswith(("문서/", "구조/", "docs/research/", "repro-kit/", "교차검증/", "experiments/")):
            return 2
        return 1

    rows = ["# 문서 버전 현황 · Documentation versions", "",
            f"**앱 기준 / App version** [{current}](../앱/판.gl)　·　[한국어](../README.ko.md)　·　[English](../README.md)", "",
            "기준은 본문을 마지막으로 편집한 시점의 앱 버전입니다. 최초는 이 저장소의 현재 경로에 처음 등장한 시점입니다. "
            "기존 문서는 Git 이력과 당시의 앱/판.gl로 복원했습니다. **이전** 표시는 검토 대상입니다. 실험 결과는 본문에 적힌 환경과 판에만 해당합니다.", "",
            "The baseline is the app version at the last content edit. First seen refers to this path in this repository. "
            "Historical baselines come from Git and the app version file. **Older** flags a review candidate. "
            "Experimental results refer to the setup in the report. **+dev** marks changes after the named release.", "",
            "[갱신 방법](../문서/버전규칙.md) · [How to update](versioning.md)", ""]
    for number, title in enumerate(("주요 안내서 · Guides", "참고 문서 · Reference", "설계와 기록 · Design and records")):
        paths = [p for p in items if group(p) == number]
        paths.sort(key=lambda p: CORE.index(p) if number == 0 else p)
        rows += [f"## {title}", "", "| 문서 · Document | 기준 · Baseline | 수정 · Edited | 최초 · First seen | 상태 · Status |",
                 "|:--|:--|:--|:--|:--|"]
        for p in paths:
            version, day, original, created = items[p]
            status = ("이전 · Older" if version.split("+")[0] != current else
                      "개발 · Dev" if "+" in version else "현재 · Current")
            rows.append(f"| [{p}]({posixpath.relpath(p, 'docs')}) | {version} | {day} | {original} · {created} | {status} |")
        rows.append("")
    return "\n".join(rows)


def check_navigation():
    """Check local targets in both READMEs and keep their support tables aligned."""
    errors, tables = [], []
    for path in ("README.md", "README.ko.md"):
        body = read(path)
        for raw in re.findall(r'(?:\]\(|(?:src|href)=")([^"\s)]+)', body):
            url = urlsplit(raw)
            if url.scheme or not url.path:
                continue
            target = ROOT / unquote(url.path)
            if not target.exists():
                errors.append(f"{path} → {raw} (missing)")
            elif target.suffix == ".svg":
                ElementTree.parse(target)
        rows = [line for line in body.splitlines() if line.startswith("| ")]
        tables.append(rows[1:])
    if not tables[0] or tables[0] != tables[1]:
        errors.append("Check the model and backend tables in both READMEs.")
    # GeulPU guide prints this file verbatim (시험/명령줄점검.py), including its version note.
    lines = len(read("docs/cli.md").strip().splitlines())
    if lines > 200:
        errors.append(f"docs/cli.md has {lines} lines. Keep the packaged CLI guide within 200 lines.")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", nargs="+", default=[], metavar="FILE", help="stamp edited documents and rebuild the index")
    parser.add_argument("--release", action="store_true", help="stamp for the version in 앱/판.gl, without +dev")
    parser.add_argument("--import-history", action="store_true", help="bootstrap only documents with no note from committed history")
    args = parser.parse_args()
    current = "v" + APP.search(read(VERSION)).group(1)
    revision = current if args.release else current + "+dev"
    today = date.today().isoformat()
    paths = {p for p in git("ls-files", "-z", "--", "*.md").split("\0") if p and p not in SPECIAL and not p.startswith(SKIP)}
    update = {Path(p).as_posix() for p in args.update}
    if update - paths:
        parser.error("Use tracked documentation paths from the repository root: " + ", ".join(sorted(update - paths)))
    if args.import_history:
        first, last = history()
    errors, items = [], {}
    for p in sorted(paths):
        text = read(p)
        note = NOTE.search(text)
        body = NOTE.sub("", text, count=1)
        if note:
            info = note.groups()[:4]
        elif args.import_history and p in first:
            info = (*last[p], *first[p])
        elif p in update:
            info = (revision, today, revision, today)
        else:
            errors.append("Missing version: " + p)
            continue
        if p in update:
            info = (revision, today, *info[2:])
        expected = render(p, body, info)
        if p in update or (args.import_history and (not note or note[5] == NOTE.search(expected)[5])):
            write(p, expected)
        elif expected != text:
            errors.append("Edited without updating its version: " + p)
        items[p] = info
    if not errors:
        index = make_index(items, current)
        if update or args.import_history:
            write(INDEX, index)
        elif not (ROOT / INDEX).exists() or read(INDEX) != index:
            errors.append("Refresh " + INDEX + " with --update and the files reviewed for this version.")
    errors.extend(check_navigation())
    older = [p for p in CORE if p in items and items[p][0].split("+")[0] != current]
    print(f"{current} · {len(items)} documents · {len(older)} older guides")
    if older:
        print("Review: " + ", ".join(older))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
