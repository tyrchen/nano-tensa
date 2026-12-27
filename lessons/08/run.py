#!/usr/bin/env python3
"""Lesson 8: test and measure your own product.h. Read TASK.md first.

    python3 lessons/08/run.py                test; if there is an NVIDIA card, then check and measure on it too
    python3 lessons/08/run.py test           the tests only. They run on the CPU and need no card
    python3 lessons/08/run.py test blank_1   the tests with this in their name
    python3 lessons/08/run.py check          the card only: does every kernel compute the right numbers there?
    python3 lessons/08/run.py run            the same, and then your own ladder
    ... --features solution                  the same with the answer, examples/cuda/product.h

Tests need a C++17 compiler (c++, g++ or clang++). The card needs nvcc, which Colab and Kaggle have.
The words are those of cargo, so that lessons/check.py treats this lesson like the others.
"""
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CUDA = os.path.join(ROOT, "examples", "cuda")
BUILD = os.path.join(ROOT, "out", "lesson-08")


def compile_with(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        sys.exit("编译不过:\n" + (done.stdout + done.stderr)[:6000])


def missing(name, text):
    """The blank that keeps this test from passing: its own, or else the first one that is not written."""
    left = re.findall(r"TODO\((.*?)\)", text)
    needs = {
        "blank_1": ["1"], "blank_2_eight": ["2上"], "blank_2_every": ["2下"],
        "blank_3": ["3"], "blank_3_nobody": ["3", "2上"], "blank_3_the_whole": ["3", "2上", "2下"],
        "blank_4": ["4", "3", "2上", "2下"], "blank_5_the_choice": ["5"], "blank_5_all": ["5", "4", "3", "2上", "2下", "1"],
    }
    longest = max((k for k in needs if name.startswith(k)), key=len)
    return next((n for n in needs[longest] if n in left), None)


def test(solution, names, exact, only_list):
    folder = CUDA if solution else HERE
    compiler = next((c for c in ("c++", "g++", "clang++") if shutil.which(c)), None)
    if not compiler:
        sys.exit("没有找到 C++ 编译器。Mac 上运行 xcode-select --install,Linux 上装 g++。")
    binary = os.path.join(BUILD, "tests")
    compile_with([compiler, "-O2", "-std=c++17", "-w", f"-I{folder}", f"-I{HERE}", f"{HERE}/tests.cpp", "-o", binary])
    everything = subprocess.run([binary], capture_output=True, text=True).stdout.split()
    chosen = [n for n in everything if not names or any(n == w if exact else w in n for w in names)]
    if only_list:
        print("\n".join(f"{n}: test" for n in chosen))
        return True
    if not chosen:
        sys.exit("没有这个名字的测试")
    text = open(os.path.join(folder, "product.h"), encoding="utf-8").read()
    failed = {}
    for name in chosen:
        blank = missing(name, text)
        if blank:
            failed[name] = f"第 {blank[0]} 处{blank[1:] and f'({blank[1:]})'}还没有写。写好以后,把那里的 TODO({blank}) 删掉"
        else:
            try:
                done = subprocess.run([binary, name], capture_output=True, text=True, timeout=120)
                if done.returncode:
                    failed[name] = done.stdout.strip() or f"程序中途停了({done.returncode})"
            except subprocess.TimeoutExpired:
                failed[name] = "两分钟还没有跑完"
        print(f"test {name} ... {'FAILED' if name in failed else 'ok'}", flush=True)
    for name, why in failed.items():
        print(f"\n{name}\n  {why}")
    print(f"\n{len(chosen) - len(failed)} 个通过,{len(failed)} 个没有通过")
    return not failed


def card():
    if not shutil.which("nvidia-smi"):
        return None
    done = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name,compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
    return done.stdout.strip().split(", ") if done.returncode == 0 else None


def run(solution, found, only_check=False):
    nvcc = shutil.which("nvcc") or shutil.which("/usr/local/cuda/bin/nvcc")
    if not nvcc:
        sys.exit("没有找到 nvcc。装好 CUDA 工具包,或者把它的 bin 文件夹放进 PATH。")
    name, capability = found
    sm = int(capability.replace(".", ""))
    if sm < 75:
        sys.exit(f"{name} 太老了,这里的 Tensor Core 指令要 Turing(sm_75)以后的卡。")
    folder = CUDA if solution else HERE
    if "TODO(" in open(os.path.join(folder, "product.h"), encoding="utf-8").read():
        sys.exit("还有空白没有写。先让测试全部通过,再上显卡。")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    print(f"\n{name}:正在编译,大约一分钟", flush=True)
    ladder = os.path.join(BUILD, "ladder")
    for more, binary in (([], ladder), (["-DTIGHT"], ladder + "-tight"))[:1 if only_check else 2]:
        compile_with([nvcc, "-O3", "-std=c++17", f"-arch=sm_{sm}", "-DSM=75", *more, f"-I{folder}", f"-I{CUDA}", f"{HERE}/ladder.cu", "-o", binary])
    done = subprocess.run([ladder, "check"], capture_output=True, text=True)
    if done.returncode:
        sys.exit("在真的显卡上算错了:\n" + done.stdout + done.stderr)
    print("真的显卡上,每个内核都算对了。\n", flush=True)
    if only_check:
        print(done.stdout)
        return True
    rows = []
    for binary in (ladder, ladder + "-tight"):
        if subprocess.run([binary, "measure", binary + "-rows.json"]).returncode:
            return False
        rows += json.load(open(binary + "-rows.json"))
    with open(ladder + ".json", "w", encoding="utf-8") as f:
        date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in rows)
        f.write(f'{{\n "card": {json.dumps(name)},\n "date": {json.dumps(date)},\n "result": [\n{lines}\n ]\n}}\n')
    print(f"\n每一次的时间都在 {os.path.relpath(ladder, ROOT)}.json 里。")
    if any(row.get("timed_result_checked") is False for row in rows):
        print("量速度的那几次里,有的结果不对。")
        return False
    return True


def main():
    words = sys.argv[1:]
    solution = "--features" in words and words[words.index("--features") + 1] == "solution"
    names = [w.split("::")[-1] for w in words if not w.startswith("-") and w not in ("test", "check", "run", "solution")]
    os.makedirs(BUILD, exist_ok=True)
    found = card()
    if "run" in words or "check" in words:
        if not found:
            sys.exit("这台机器没有英伟达显卡。测试不需要显卡;梯子要去 Colab 或 Kaggle 上量,步骤在 TASK.md 里。")
        sys.exit(not run(solution, found, "check" in words))
    ok = test(solution, names, "--exact" in words, "--list" in words)
    if "test" not in words and ok:
        if found:
            ok = run(solution, found)
        else:
            print("这台机器没有英伟达显卡,到这里为止。要量自己的梯子,步骤在 TASK.md 里。")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
