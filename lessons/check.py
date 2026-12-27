#!/usr/bin/env python3
"""Check the lessons themselves (for whoever maintains them, not for viewers).

    python3 lessons/check.py [02 ...]        every lesson, or the ones named
    python3 lessons/check.py --record 02     write expected.jsonl again from the engine
    python3 lessons/check.py --show 04       print what the program says: blanks empty, weak checks, answer
    python3 lessons/check.py --card 08       which mistakes does a real NVIDIA card notice? Writes film/cuda/

For each lesson:
1. outside its blanks, every start file is still the same text as the engine's own file;
2. with the blanks empty, every test fails, and says which blank is missing;
3. with the engine's own files, every test passes;
4. every mistake listed in wrong.json is caught by the test named there.

In lesson 4 the viewer writes the checks, so the "mistakes" of wrong.json are weak checks. For those,
`misses` lists the planted mistakes that the named test must report as missed, no more and no less, and
`slips` those that get past all checks together.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLANK = re.compile(r"[ \t]*// >>> .*?// <<<\n", re.S)


def cargo(verb, lesson, *more, root=ROOT, quiet=False):
    command = ["cargo", verb, *["--quiet"] * quiet, "--release", "--example", f"lesson-{lesson}", *more]
    # Lesson 8 is CUDA C++. It has a program of its own that understands the same words.
    own = root / "lessons" / lesson / "run.py"
    if own.exists():
        command = [sys.executable, str(own), verb, *more]
    # The spoiled copy has a target folder of its own: cargo takes it for the same package,
    # and in a shared folder the next build of the real files could be a spoiled one.
    where = {} if root == ROOT else {"CARGO_TARGET_DIR": str(ROOT / "out/lesson-check-target")}
    done = subprocess.run(command, cwd=root, capture_output=True, text=True, env={**os.environ, **where})
    return done.returncode, done.stdout + done.stderr


def tests(lesson, *more, root=ROOT):
    """Which tests passed and which failed. All of them must have come to an end."""
    listed = set(re.findall(r"(\w+): test$", cargo("test", lesson, *more, "--", "--list", root=root)[1], re.M))
    output = cargo("test", lesson, *more, "--", "--test-threads=1", root=root)[1]
    found = dict(re.findall(r"^test \S*?(\w+) \.\.\. (ok|FAILED)$", output, re.M))
    if not listed or listed != found.keys():
        sys.exit(f"these tests did not finish: {listed - found.keys() or 'all'}\n{output[-3000:]}")
    return [{name for name, how in found.items() if how == wanted} for wanted in ("ok", "FAILED")]


def same_outside_blanks(start, engine):
    pattern = ".*?".join(re.escape(piece.strip("\n")) for piece in BLANK.split(start.read_text()))
    # A kernel is a part of the engine's file, everything else is the whole of it.
    match = re.fullmatch if engine.suffix == ".rs" else re.search
    if not match(pattern.strip(), engine.read_text().strip(), re.S):
        sys.exit(f"{start} has drifted away from {engine}: copy the engine's file and cut the blanks again")


def spoil(wrong):
    """A copy of the repository with one mistake in it, so that a mistake never touches the real files."""
    copy = ROOT / "out/lesson-check"
    shutil.rmtree(copy, ignore_errors=True)
    copy.mkdir(parents=True)
    for name in ["Cargo.toml", "Cargo.lock"]:
        shutil.copy(ROOT / name, copy)
    for name in ["src", "lessons", "examples"]:
        shutil.copytree(ROOT / name, copy / name)
    (copy / "data").symlink_to(ROOT / "data")
    path = copy / wrong["file"]
    text = path.read_text()
    for right, spoiled in wrong.get("edits") or [[wrong["right"], wrong["wrong"]]]:
        if text.count(right) != 1:
            sys.exit(f"{wrong['name']}: the line to spoil is not there exactly once")
        text = text.replace(right, spoiled)
    path.write_text(text)
    return copy


def planted(text):
    """The names of planted mistakes in a list such as 甲、乙."""
    return set(text.split("、"))


def show(lesson):
    """What the viewer sees in three cases."""
    plan = json.loads((ROOT / "lessons" / lesson / "wrong.json").read_text())
    weak = next(wrong for wrong in plan["wrong"] if "slips" in wrong)
    for name, more, root in [("empty", [], ROOT), ("weak", ["--features", "solution"], spoil(weak)),
                             ("answer", ["--features", "solution"], ROOT)]:
        cargo("build", lesson, *more, root=root)
        print(f"===== {name}\n{cargo('run', lesson, *more, root=root, quiet=True)[1]}")


def record(lesson):
    code, output = cargo("run", lesson, "--features", "solution", "--", "30")
    if code:
        sys.exit(output)
    shutil.copy(ROOT / f"out/lesson-{lesson}/log.jsonl", ROOT / f"lessons/{lesson}/expected.jsonl")


def check(lesson):
    folder = ROOT / "lessons" / lesson
    plan = json.loads((folder / "wrong.json").read_text())
    for start, engine in plan["start_files"].items():
        same_outside_blanks(folder / start, ROOT / engine)
    print(f"{lesson}: outside the blanks, the start files are the engine's")

    passed, failed = tests(lesson)
    if passed:
        sys.exit(f"these tests pass without any work: {passed}")
    for name in sorted(failed):
        output = cargo("test", lesson, "--", "--exact", f"tests::{name}")[1]
        reason = re.search(r"第 \d 处[^\n]*", output)
        if not reason:
            sys.exit(f"{name} fails for another reason:\n{output[-2000:]}")
        print(f"{lesson}: empty     {name}: {reason.group()}")

    passed, failed = tests(lesson, "--features", "solution")
    if failed:
        sys.exit(f"the solution fails: {failed}")
    print(f"{lesson}: solution  {len(passed)} tests pass")

    for wrong in plan["wrong"]:
        copy = spoil(wrong)
        _, failed = tests(lesson, "--features", "solution", root=copy)
        if wrong["caught_by"] not in failed:
            sys.exit(f"NOT CAUGHT by {wrong['caught_by']}: {wrong['name']} (failed: {failed or 'nothing'})")
        if "misses" in wrong:
            test = ["--features", "solution", "--", "--exact", f"tests::{wrong['caught_by']}"]
            missed = re.search(r"处漏了:(.*)", cargo("test", lesson, *test, root=copy)[1])
            missed = planted(missed.group(1)) if missed else set()
            if missed != set(wrong["misses"]):
                sys.exit(f"{wrong['name']}: misses {missed or 'nothing'}, not {wrong['misses']}")
        if "slips" in wrong:
            output = cargo("run", lesson, "--features", "solution", root=copy)[1]
            slipped = set(re.findall(r"^  (.*?)  .*溜走了$", output, re.M))
            if slipped != set(wrong["slips"]):
                sys.exit(f"{wrong['name']}: {slipped or 'nothing'} slips through, not {wrong['slips']}")
        print(f"{lesson}: mistake   {wrong['name']}: caught by {', '.join(sorted(failed))}")
    shutil.rmtree(ROOT / "out/lesson-check", ignore_errors=True)


def card(lesson):
    """The mistakes of wrong.json on a real card: does the check there notice them? The tests on the CPU all do."""
    name = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    short = re.sub(r"[^a-z0-9]+", "-", re.sub(r"nvidia|tesla", "", name.stdout.lower())).strip("-")
    code, output = cargo("check", lesson, "--features", "solution")
    if code:
        sys.exit(f"the solution fails on the card:\n{output}")
    rows = []
    for wrong in json.loads((ROOT / "lessons" / lesson / "wrong.json").read_text())["wrong"]:
        code, output = cargo("check", lesson, "--features", "solution", root=spoil(wrong))
        if "编译不过" in output:
            sys.exit(f"{wrong['name']}: does not compile\n{output[-3000:]}")
        rows.append({"mistake": wrong["name"], "noticed_on_the_card": code != 0, "wrong_checks": len(re.findall("^WRONG ", output, re.M)),
                     "right_checks": len(re.findall("^right ", output, re.M)), "stopped": re.findall(r"^\S+:\d+: .*", output, re.M)})
        print(rows[-1], flush=True)
    lines = ",\n".join("  " + json.dumps(row) for row in rows)
    path = ROOT / "film/cuda" / short / "mistakes.json"
    path.write_text(f'{{\n "card": {json.dumps(name.stdout.strip())},\n "result": [\n{lines}\n ]\n}}\n')
    shutil.rmtree(ROOT / "out/lesson-check", ignore_errors=True)


if __name__ == "__main__":
    words = sys.argv[1:]
    work = record if "--record" in words else show if "--show" in words else card if "--card" in words else check
    lessons = [w for w in words if not w.startswith("--")] or sorted(p.name for p in (ROOT / "lessons").iterdir() if p.is_dir())
    for lesson in lessons:
        work(lesson)
