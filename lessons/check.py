#!/usr/bin/env python3
"""Check the lessons themselves (for whoever maintains them, not for viewers).

    python3 lessons/check.py [02 ...]        every lesson, or the ones named
    python3 lessons/check.py --record 02     write expected.jsonl again from the engine

For each lesson:
1. outside its blanks, every start file is still the same text as the engine's own file;
2. with the blanks empty, every test fails, and says which blank is missing;
3. with the engine's own files, every test passes;
4. every mistake listed in wrong.json is caught by the test named there.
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


def cargo(verb, lesson, *more, root=ROOT):
    command = ["cargo", verb, "--release", "--example", f"lesson-{lesson}", *more]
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
    text = engine.read_text()
    found = re.search(pattern, text, re.S)
    whole = engine.suffix != ".rs" or (found and found.group().strip() == text.strip())
    if not found or not whole:
        sys.exit(f"{start} has drifted away from {engine}: copy the engine's file and cut the blanks again")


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

    # A copy of the repository, so that a mistake never touches the real files.
    copy = ROOT / "out/lesson-check"
    for wrong in plan["wrong"]:
        shutil.rmtree(copy, ignore_errors=True)
        copy.mkdir(parents=True)
        for name in ["Cargo.toml", "Cargo.lock"]:
            shutil.copy(ROOT / name, copy)
        for name in ["src", "lessons"]:
            shutil.copytree(ROOT / name, copy / name)
        (copy / "data").symlink_to(ROOT / "data")
        path = copy / wrong["file"]
        text = path.read_text()
        if text.count(wrong["right"]) != 1:
            sys.exit(f"{wrong['name']}: the line to spoil is not there exactly once")
        path.write_text(text.replace(wrong["right"], wrong["wrong"]))
        _, failed = tests(lesson, "--features", "solution", root=copy)
        if wrong["caught_by"] not in failed:
            sys.exit(f"NOT CAUGHT by {wrong['caught_by']}: {wrong['name']} (failed: {failed or 'nothing'})")
        print(f"{lesson}: mistake   {wrong['name']}: caught by {', '.join(sorted(failed))}")
    shutil.rmtree(copy, ignore_errors=True)


if __name__ == "__main__":
    words = sys.argv[1:]
    lessons = [w for w in words if w != "--record"] or sorted(p.name for p in (ROOT / "lessons").iterdir() if p.is_dir())
    for lesson in lessons:
        record(lesson) if "--record" in words else check(lesson)
