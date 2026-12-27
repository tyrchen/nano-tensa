#!/usr/bin/env python3
"""Build, check and measure the CUDA experiments, and write film/cuda/<card>/*.json.

    python3 examples/cuda/run.py                 # everything
    python3 examples/cuda/run.py --quick         # small sizes, to see that it works
    python3 examples/cuda/run.py --only matmul   # one program (repeat for more)
    python3 examples/cuda/run.py --check-only    # no clock

It needs an NVIDIA card (Turing or later) and the CUDA toolkit; no Python packages. A program is only
timed after its check has passed and the check has caught the mistake planted in every kernel.
"""
import argparse, atexit, datetime, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROGRAMS = ["limits", "matmul", "choose", "overlap", "matvec", "attention", "fuse", "replay"]

# What NVIDIA publishes, without sparsity. TFLOPS for half precision on the Tensor Cores and for single
# precision, GB/s for the memory. The L4 page prints its Tensor Core figure with sparsity (242) and says that
# it is half of that without.
PUBLISHED = {
    "Tesla T4": (65, 8.1, 320, ["https://www.nvidia.com/en-us/data-center/tesla-t4/"]),
    "NVIDIA L4": (121, 30.3, 300, ["https://www.nvidia.com/en-us/data-center/l4/"]),
    "NVIDIA A100-SXM4-40GB": (312, 19.5, 1555, [
        "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf",
        "https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf"]),
    "NVIDIA A100-SXM4-80GB": (312, 19.5, 2039, ["https://www.nvidia.com/en-us/data-center/a100/"]),
    # Printed as 1,979 with sparsity.
    "NVIDIA H100 80GB HBM3": (989.5, 67, 3350, ["https://www.nvidia.com/en-us/data-center/h100/"]),
    # "1 PFLOP"; the page does not say whether that is with sparsity.
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": (1000, 120, 1597, [
        "https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/"]),
}


def output(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def smi(fields):
    line = output("nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
    return [x.strip() for x in line.split(",")]


class Sampler(threading.Thread):
    """Clock, power, temperature and other users of the card, five times a second while a program runs."""
    FIELDS = "clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu"

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.going = [], True

    def run(self):
        begin = time.time()
        while self.going:
            try:
                self.rows.append([round(time.time() - begin, 1)] + [float(x) for x in smi(self.FIELDS)])
            except ValueError:
                pass
            time.sleep(0.2)

    def stop(self):
        self.going = False
        self.join()
        return {"columns": ["seconds"] + self.FIELDS.split(","), "rows": self.rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", action="append", choices=PROGRAMS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--commit", default=output("git", "-C", ROOT, "rev-parse", "HEAD") or "unknown")
    parser.add_argument("--out", help="default: film/cuda/<card>")
    parser.add_argument("--clock", type=int, help="hold the card at this many MHz, below its power limit (needs root); "
                        "the results go to <program>-<clock>mhz.json")
    options = parser.parse_args()

    nvcc = shutil.which("nvcc") or shutil.which("/usr/local/cuda/bin/nvcc")
    if not nvcc:
        sys.exit("nvcc was not found. Install the CUDA toolkit, or put its bin folder on the PATH.")
    if not shutil.which("nvidia-smi"):
        sys.exit("nvidia-smi was not found. Is there an NVIDIA card and its driver?")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    card, driver, capability, memory, limit = smi("name,driver_version,compute_cap,memory.total,power.limit")
    sm = int(capability.replace(".", ""))
    if sm < 75:
        sys.exit(f"{card} is sm_{sm}; these programs need sm_75 (Turing) or later.")
    toolkit = re.search(r"release (\S+),", output(nvcc, "--version")).group(1)
    cuda = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    cupti = next((p for p in (cuda + "/extras/CUPTI", cuda) if os.path.exists(p + "/include/cupti.h")), None)
    print(f"{card}, driver {driver}, CUDA {toolkit}, sm_{sm}", flush=True)

    short = re.sub(r"[^a-z0-9]+", "-", card.lower().replace("nvidia", "").replace("tesla", "")).strip("-")
    out = options.out or os.path.join(ROOT, "film", "cuda", short)
    build = os.path.join(ROOT, "out", "cuda")
    os.makedirs(out, exist_ok=True)
    os.makedirs(build, exist_ok=True)

    if options.clock:
        done = subprocess.run(["nvidia-smi", "-i", "0", "-lgc", f"{options.clock},{options.clock}"], capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"the clock could not be set: {done.stdout}{done.stderr}")
        atexit.register(subprocess.run, ["nvidia-smi", "-i", "0", "-rgc"], capture_output=True)

    failed = []
    for name in options.only or PROGRAMS:
        source = next(p for p in (f"{HERE}/{name}.cu", f"{HERE}/{name}.cpp") if os.path.exists(p))
        # product.h uses the small products of Turing on every card.
        flags = ["-O3", "-std=c++17", f"-arch=sm_{sm}", f"-DSM={75 if name in ('choose', 'overlap') else sm}", f"-I{HERE}"]
        libraries = []
        if name == "fuse":
            # The driver's own library is often installed without the plain name that the linker looks for.
            known = re.findall(r"libcuda\.so\S* .*=> (\S+)", output("/sbin/ldconfig", "-p")) + [
                f"{place}/libcuda.so.1" for place in os.environ.get("LD_LIBRARY_PATH", "").split(":") + [
                    "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64-nvidia", "/usr/lib64"]]
            driver_library = next((p for p in known if os.path.exists(p)), None)
            if driver_library:
                link = build + "/libcuda.so"
                if os.path.lexists(link):
                    os.remove(link)
                os.symlink(driver_library, link)
            libraries = ["-lnvrtc", f"-L{build}", "-lcuda"]
        if name == "replay":
            if not cupti:
                print("replay: CUPTI is not installed, skipped")
                failed.append(name)
                continue
            headers = "".join(open(p, errors="ignore").read() for p in glob.glob(cupti + "/include/cupti_activity*.h"))
            newest = max(map(int, re.findall(r"\bCUpti_ActivityKernel(\d+)\b", headers)))
            libraries = [f"-DRECORD=CUpti_ActivityKernel{newest}", f"-I{cupti}/include", f"-L{cupti}/lib64",
                         f"-Xlinker", f"-rpath={cupti}/lib64", "-lcupti"]
        commands, ok = [], True

        def run(command, good=0):
            commands.append(" ".join(os.path.relpath(c, ROOT) if c.startswith(ROOT) else c for c in command))
            print("$", commands[-1], flush=True)
            done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(done.stdout[-6000:], flush=True)
            if done.returncode != good:
                print(f"{name}: ended with {done.returncode}, not {good}", flush=True)
            return done.returncode == good, done.stdout

        for planted in (False, True):
            binary = f"{build}/{name}{'-planted' if planted else ''}"
            ok = ok and run([nvcc, *flags, *(["-DPLANT"] if planted else []), source, "-o", binary, *libraries])[0]
        checks = {}
        for planted in (False, True):
            binary = f"{build}/{name}{'-planted' if planted else ''}"
            if ok:
                ok, said = run([binary, "check"], 1 if planted else 0)
                checks["planted" if planted else "right"] = said.strip().splitlines()
        result, sampled = None, None
        if ok and not options.check_only:
            raw = f"{build}/{name}.json"
            sampler = Sampler()
            sampler.start()
            ok = run([f"{build}/{name}", "measure", raw, *(["quick"] if options.quick else [])])[0]
            sampled = sampler.stop()
            result = json.load(open(raw)) if ok else None
            if result and any(row.get("timed_result_checked") is False for row in result):
                print(f"{name}: a timed result was wrong", flush=True)
                ok = False
        if not ok:
            failed.append(name)
        files = [source] + sorted(glob.glob(HERE + "/*.h"))
        tensor, single, moving, pages = PUBLISHED.get(card, (None, None, None, []))
        record = {
            "program": name, "ok": ok, "quick": options.quick,
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "card": card, "driver": driver, "cuda": toolkit, "sm": sm, "memory_mib": float(memory), "power_limit_w": limit,
            **({"fixed_clock_mhz": options.clock} if options.clock else {}),
            "commit": options.commit,
            "sources_sha256": {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
            "commands": commands,
            "published": {"fp16_tensor_tflops_without_sparsity": tensor, "fp32_tflops": single, "memory_gb_per_s": moving, "pages": pages},
            "warm_up": "5 runs or more, until 0.3 s of work is done", "checks": checks, "result": result, "sampled": sampled,
        }
        lines = json.dumps({k: v for k, v in record.items() if k not in ("result", "sampled")}, ensure_ascii=False, indent=1)
        rows = ",\n".join("  " + json.dumps(r) for r in result or [])
        path = f"{out}/{name}{f'-{options.clock}mhz' if options.clock else ''}.json"
        with open(path, "w") as f:
            f.write(lines[:-2] + f',\n "result": [\n{rows}\n ],\n "sampled": {json.dumps(sampled)}\n}}\n')
        json.load(open(path))
    print("failed: " + ", ".join(failed) if failed else "all good", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
