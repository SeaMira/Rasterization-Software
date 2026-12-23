"""Proves that the profiler marks cost nothing while RASTER_PROFILER is OFF.

Compiles every source file that contains marks (include/render/profiling.h) twice, with the
command of the real build: as it is, and after blanking every line that holds a mark. The two
object files must be equal byte by byte. A third compilation, with marks that call a function,
must differ: that shows that the comparison would notice a mark that leaves something behind.

nvcc names what is in an anonymous namespace after its own process, and after a hash of the text of
the file, when it builds relocatable device code. A .cu file with one never compiles twice to the
same bytes, and blanking a line changes the names. For those files the device code (cuobjdump -sass)
is compared with those names left out, and a mark for the CPU in them is reported as not proven.

Only compiles; no GPU is needed. Run it after verification/build.ps1:

    python verification/check_profiler_off.py [--preset ninja-release]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TREE = ["include", "src", "executables", "kernels"]
MARK = re.compile(rb"^[ \t]*PF_[A-Z_]+\(.*\);[ \t]*$", re.M)
ANY_MARK = re.compile(rb"\bPF_[A-Z_]+\(")
LOADER = re.compile(rb"\bPF_GL_LOADER(\(\w+\))")  # Not a statement: it gives back its argument.
# Their empty marks become calls in the control compilation.
DEVICE_MARKS = {b"PF_SM_KERNEL"}  # Every other mark is code of the CPU.
# The process and the hash, and the lengths that C++ writes before names, which depend on them.
PROCESS_NAMES = [(re.compile(rb"_cu_[0-9a-f]{8}_\d*"), b"_cu_"), (re.compile(rb"__nv_static_\d+__"), b"__nv_static__"),
                 (re.compile(rb"\d+_GLOBAL__N__"), b"_GLOBAL__N__")]
HEADERS = {"include/render/profiling.h": b"\nvoid pfCheckProbe();\n",
           "include/render/profiling_sm.cuh": b"\n__device__ void pfCheckProbe();\n"}


def developer_environment():
    """The variables of vcvars64.bat, which the compiler needs."""
    if os.environ.get("VSCMD_VER"):
        return dict(os.environ)
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.run([vswhere, "-latest", "-products", "*", "-property", "installationPath"],
                        capture_output=True, text=True, check=True).stdout.strip()
    text = subprocess.run(f'"{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul 2>&1 && set', shell=True,
                          capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def marked_files():
    found = {}
    for folder in TREE:
        for path in (REPO / folder).rglob("*"):
            if path.suffix in (".cpp", ".h", ".cu", ".cuh"):
                text = LOADER.sub(rb"\1", path.read_bytes().replace(b"\r\n", b"\n"))
                name = path.relative_to(REPO).as_posix()
                if name in HEADERS or not ANY_MARK.search(text):
                    continue
                if len(ANY_MARK.findall(text)) != len(MARK.findall(text)):
                    sys.exit(f"{name}: every mark must be alone on its line")
                found[name] = len(MARK.findall(text))
    return found


def sources_to_compile(commands, marked):
    """The marked .cpp and .cu files, and for each marked header the files that include it."""
    units = [f for f in marked if f.endswith((".cpp", ".cu"))]
    missing = [f for f in units if f not in commands]
    for f in missing:
        print(f"not in this build, skipped: {f}")
    groups = [[f] for f in units if f in commands]
    for header in (f for f in marked if f.endswith((".h", ".cuh"))):
        include = f'#include "{header.removeprefix("include/")}"'.encode()
        users = [f for f in commands if include in (REPO / f).read_bytes()]
        if not users:
            sys.exit(f"nobody includes {header}")
        groups.append(users)
    return groups


def compile_all(units, commands, tree, out, env):
    """Compiles from `tree`, which has the same path in every pass, so paths cannot differ."""
    out.mkdir()

    def one(unit):
        target = out / (unit.replace("/", "_") + ".obj")
        command = commands[unit]
        for folder in TREE:
            for a in (str(REPO / folder), (REPO / folder).as_posix()):
                command = command.replace(a, str(tree / folder))
        nvcc = "nvcc" in command.split()[0]  # Some .cpp files are built by the CUDA compiler.
        command = re.sub(r" -o \S+" if nvcc else r"/Fo\S+",
                         lambda _: f' -o "{tree / target.name}"' if nvcc else f'"/Fo{tree / target.name}"', command)
        command = re.sub(r"-Xcompiler=-Fd\S+|/Fd\S+", "", command).replace("/showIncludes", "")
        if nvcc:
            # Otherwise its temporary files get random names, and the names of the lambdas depend on them.
            keep = tree / (target.name + ".keep")
            keep.mkdir()
            command += f' --keep --keep-dir "{keep}" -Xcompiler=/Brepro'
        else:
            command += " /Brepro"
        done = subprocess.run(command, cwd=tree, env=env, capture_output=True)
        if done.returncode:
            sys.exit(f"{unit}: cannot compile\n{command}\n{done.stdout.decode(errors='replace')}")
        shutil.move(tree / target.name, target)
        if nvcc:
            shutil.rmtree(keep)
        return unit, target.read_bytes()

    with ThreadPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as pool:
        return dict(pool.map(one, units))


def device_code(objects, commands, folder):
    """SASS of each object, without the names that depend on the process of nvcc and on the text."""
    def one(item):
        unit, data = item
        cuobjdump = Path(commands[unit].split()[0]).with_name("cuobjdump.exe")
        file = folder / (unit.replace("/", "_") + f".{os.getpid()}.{id(data)}.obj")
        file.write_bytes(data)
        done = subprocess.run([cuobjdump, "-sass", file], capture_output=True)
        file.unlink()
        if done.returncode:
            sys.exit(f"{unit}: cuobjdump failed\n{done.stderr.decode(errors='replace')}")
        text = done.stdout
        for pattern, replacement in PROCESS_NAMES:
            text = pattern.sub(replacement, text)
        return unit, text

    with ThreadPoolExecutor(max(1, (os.cpu_count() or 4) // 2)) as pool:
        return dict(pool.map(one, objects.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="ninja-release")
    build = REPO / "out/build" / parser.parse_args().preset
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    if "RASTER_PROFILER:BOOL=ON" in cache:
        sys.exit("this build has the profiler ON; configure it with -DRASTER_PROFILER=OFF")

    commands = {}
    for entry in json.loads((build / "compile_commands.json").read_text(encoding="utf-8")):
        path = Path(entry["file"]).resolve()
        if path.is_relative_to(REPO):
            commands.setdefault(path.relative_to(REPO).as_posix(), entry["command"])

    marked = marked_files()
    groups = sources_to_compile(commands, marked)
    units = sorted({unit for group in groups for unit in group})
    env = developer_environment()
    with tempfile.TemporaryDirectory(prefix="pf_off_") as folder:
        tree = Path(folder).resolve() / "tree"
        for name in TREE:
            shutil.copytree(REPO / name, tree / name)
        original = compile_all(units, commands, tree, Path(folder) / "original", env)
        cuda = [unit for unit in units if "nvcc" in commands[unit].split()[0]]
        again = compile_all(cuda, commands, tree, Path(folder) / "again", env)
        unstable = [unit for unit in cuda if again[unit] != original[unit]]

        # Blank lines instead of none: the line numbers of the rest do not move.
        for name in marked:
            path = tree / name
            path.write_bytes(MARK.sub(b"", LOADER.sub(rb"\1", path.read_bytes().replace(b"\r\n", b"\n"))))
        stripped = compile_all(units, commands, tree, Path(folder) / "stripped", env)

        shutil.rmtree(tree)
        for name in TREE:
            shutil.copytree(REPO / name, tree / name)
        for name, declaration in HEADERS.items():
            header = tree / name
            header.write_bytes(header.read_bytes().replace(b"((void)0)", b"pfCheckProbe()") + declaration)
        control = compile_all(units, commands, tree, Path(folder) / "control", env)

        # Their device code, and nothing else, is what can be compared.
        for objects in (original, stripped, control):
            objects.update(device_code({unit: objects[unit] for unit in unstable}, commands, Path(folder)))

    unproven = [unit for unit in unstable
                if set(re.findall(rb"\b(PF_[A-Z_]+)\(", (REPO / unit).read_bytes())) - DEVICE_MARKS]
    noticed = {unit for unit in units if original[unit] != control[unit]}
    for unit in units:
        print(f"{'equal' if original[unit] == stripped[unit] else 'DIFFERENT':9} "
              f"control {'noticed' if unit in noticed else '-':7} {len(original[unit]):>8} bytes  {unit}"
              + ("  (device code only)" if unit in unstable else ""))
    for unit in unproven:
        print(f"not proven: {unit} has marks for the CPU, and nvcc never compiles it twice the same")
    # A file that only includes a marked header may generate no code from it, but some user must.
    failed = original != stripped or any(noticed.isdisjoint(group) for group in groups) or bool(unproven)
    print(f"{sum(marked.values())} marks in {len(marked)} files: "
          + ("FAILED" if failed else "OFF leaves no trace in the object files"))
    return failed


if __name__ == "__main__":
    sys.exit(main())
