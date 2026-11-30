#!/usr/bin/env python3
"""Format and statically analyse the C++ sources.

The script is intentionally dependency-free so it can run inside a
``pre-commit`` hook.  External tools are discovered in this order:

1. ``CLANG_FORMAT`` / ``CLANG_TIDY`` / ``CPPCHECK`` environment variables
   (each may contain arguments, e.g. ``CLANG_TIDY="clang-tidy-18"``).
2. An executable on ``PATH``.
3. ``uvx`` (if installed), which downloads a pinned tool on demand.

Examples::

    python tools/lint.py format --fix --all
    python tools/lint.py check --all
    python tools/lint.py tidy src/common/gemm_q8.cpp
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CPP_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
}
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}
UV_PACKAGES = {
    "clang-format": "clang-format==23.1.5",
    "clang-tidy": "clang-tidy==23.1.4",
    "cppcheck": "cppcheck==1.5.3",
}
EXCLUDED_DIRS = {
    ".git",
    ".cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "out",
}


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def prepare_environment() -> None:
    """Make native toolchains and temporary files work from any shell."""
    temp = Path(tempfile.gettempdir())
    if not os.access(temp, os.W_OK):
        temp = ROOT / ".cache" / "tmp"
        temp.mkdir(parents=True, exist_ok=True)
    for name in ("TMPDIR", "TMP", "TEMP"):
        os.environ[name] = str(temp)

    if os.name != "nt":
        return

    candidates: list[Path] = []
    override = os.environ.get("AURAL_MINGW_BIN")
    if override:
        candidates.append(Path(override))
    cache = BUILD / "CMakeCache.txt"
    if cache.is_file():
        candidates.extend(
            Path(line.split("=", 1)[1]).parent
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith(("CMAKE_CXX_COMPILER:", "CMAKE_MAKE_PROGRAM:"))
        )
    candidates.append(Path("C:/msys64/mingw64/bin"))

    existing: list[str] = []
    for candidate in candidates:
        value = str(candidate)
        if candidate.is_dir() and value not in existing:
            existing.append(value)
    if existing:
        os.environ["PATH"] = os.pathsep.join([*existing, os.environ.get("PATH", "")])


def split_command(command: str) -> list[str]:
    parts = shlex.split(command, posix=os.name != "nt")
    return [
        part[1:-1] if len(part) >= 2 and part[0] == part[-1] == '"' else part
        for part in parts
    ]


def compile_commands_path() -> Path:
    return BUILD / "compile_commands.json"


def compiler_from_compile_commands() -> str | None:
    path = compile_commands_path()
    if not path.is_file():
        return None
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for entry in entries:
        if "arguments" in entry:
            return entry["arguments"][0]
        command = entry.get("command")
        if command:
            return split_command(command)[0]
    return None


def compiler_target_args() -> list[str]:
    """Tell clang-tidy which Windows ABI the MinGW compile database uses."""
    if os.name != "nt":
        return []
    compiler = compiler_from_compile_commands() or ""
    if "mingw" not in compiler.lower():
        return []
    machine = platform.machine().lower()
    if machine in {"amd64", "x86_64"}:
        target = "x86_64-w64-windows-gnu"
    elif machine in {"x86", "i386", "i686"}:
        target = "i686-w64-windows-gnu"
    else:
        return []
    return ["--extra-arg=--target=" + target]


def compiler_include_args() -> list[str]:
    """Ask the configured compiler which standard-library paths to use."""
    compiler = compiler_from_compile_commands()
    if not compiler:
        return []
    result = subprocess.run(
        [compiler, "-E", "-x", "c++", "-", "-v"],
        input="",
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=False,
    )
    output = result.stderr or ""
    marker = "#include <...> search starts here:"
    end_marker = "End of search list."
    if marker not in output or end_marker not in output:
        return []
    block = output.split(marker, 1)[1].split(end_marker, 1)[0]
    args: list[str] = []
    for line in block.splitlines():
        directory = line.strip()
        normalized = directory.replace("\\", "/")
        if not directory or not Path(directory).is_dir():
            continue
        # clang ships its own compiler intrinsics; GCC's copies conflict.
        if "/lib/gcc/" in normalized or normalized.endswith("/include-fixed"):
            continue
        args += ["--extra-arg=-isystem", "--extra-arg=" + directory]
    return args


def find_tool(name: str, env_var: str, package: str | None = None) -> list[str] | None:
    override = os.environ.get(env_var)
    if override:
        return split_command(override)

    executable = shutil.which(name)
    if executable:
        return [executable]

    uvx = shutil.which("uvx")
    if uvx:
        pinned = package or UV_PACKAGES.get(name, name)
        return [uvx, "--quiet", "--from", pinned, name]
    return None


def run(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        check=False,
    )


def is_cpp(path: Path) -> bool:
    return path.suffix.lower() in CPP_SUFFIXES


def all_cpp_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or not is_cpp(path):
            continue
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        files.append(path)
    return sorted(files)


def selected_files(args: argparse.Namespace) -> list[Path]:
    if args.all:
        return all_cpp_files()

    if args.files:
        candidates = []
        for value in args.files:
            path = Path(value)
            if not path.is_absolute():
                path = (Path.cwd() / path).resolve()
            if path.is_file() and is_cpp(path):
                candidates.append(path)
        return sorted(set(candidates))

    eprint("error: pass C/C++ files or --all")
    raise SystemExit(2)


def find_cmake() -> str | None:
    override = os.environ.get("AURAL_CMAKE")
    if override:
        return override
    cmake = shutil.which("cmake")
    if cmake:
        return cmake
    if os.name == "nt":
        fallback = Path("C:/msys64/mingw64/bin/cmake.exe")
        if fallback.is_file():
            return str(fallback)
    return None


def configure_build() -> bool:
    compile_commands = BUILD / "compile_commands.json"
    if compile_commands.is_file():
        return True

    cmake = find_cmake()
    if not cmake:
        eprint(
            "error: cmake not found; install it or set AURAL_CMAKE.\n"
            "       clang-tidy needs build/compile_commands.json."
        )
        return False

    command = [
        cmake,
        "-S",
        str(ROOT),
        "-B",
        str(BUILD),
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DAURAL_BUILD_TESTS=ON",
    ]
    if not (BUILD / "CMakeCache.txt").is_file():
        ninja = shutil.which("ninja")
        if not ninja and os.name == "nt":
            fallback = Path("C:/msys64/mingw64/bin/ninja.exe")
            ninja = str(fallback) if fallback.is_file() else None
        if ninja:
            command += ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=" + ninja]
        command += ["-DCMAKE_BUILD_TYPE=Debug"]

    print("configuring build for compile_commands.json ...")
    result = run(command, capture=True)
    if result.returncode != 0:
        eprint(result.stdout or "")
        eprint("error: cmake configure failed")
        return False
    return compile_commands.is_file()


def format_files(files: list[Path], fix: bool) -> int:
    tool = find_tool("clang-format", "CLANG_FORMAT")
    if not tool:
        eprint("error: clang-format not found (install it or set CLANG_FORMAT)")
        return 2
    if not files:
        return 0

    command = [*tool, "--style=file"]
    if fix:
        command.append("-i")
    else:
        command += ["--dry-run", "--Werror"]
    command += [str(path) for path in files]

    result = run(command)
    if result.returncode != 0 and not fix:
        eprint(
            "clang-format found formatting differences; "
            "run `python tools/lint.py format --fix --all`."
        )
    return result.returncode


def tidy_files(files: list[Path]) -> int:
    sources = [path for path in files if path.suffix.lower() in SOURCE_SUFFIXES]
    if not sources:
        return 0

    tool = find_tool("clang-tidy", "CLANG_TIDY")
    if not tool:
        eprint("error: clang-tidy not found (install it or set CLANG_TIDY)")
        return 2
    if not configure_build():
        return 2

    command = [
        *tool,
        "-p",
        str(BUILD),
        "--quiet",
        "--warnings-as-errors=*",
        "--extra-arg=-Wno-unknown-warning-option",
    ]
    command += compiler_target_args()
    command += compiler_include_args()
    command += [str(path) for path in sources]
    return run(command).returncode


def cppcheck_files(files: list[Path]) -> int:
    tool = find_tool("cppcheck", "CPPCHECK")
    if not tool:
        eprint("error: cppcheck not found (install it or set CPPCHECK)")
        return 2
    if not files:
        return 0

    command = [
        *tool,
        "--std=c++17",
        "--language=c++",
        "--enable=warning,style,performance,portability,unusedFunction",
        "--inconclusive",
        "--inline-suppr",
        "--suppress=missingIncludeSystem",
        "--suppress=unmatchedSuppression",
        "--suppress=unusedStructMember",
        "--suppress=useStlAlgorithm",
        "--error-exitcode=1",
        "--template=gcc",
        "--quiet",
        "-I",
        str(ROOT),
        "-DAURAL_HAVE_AVX2=1",
        "-DAURAL_HAVE_AVXVNNI=1",
        "-DAURAL_HAVE_AVX512=1",
    ]
    command += [str(path) for path in files]
    return run(command).returncode


def check_all(args: argparse.Namespace) -> int:
    files = selected_files(args)
    if not files:
        print("no C/C++ files selected")
        return 0

    status = 0
    status = format_files(files, fix=False) or status
    status = cppcheck_files(files) or status
    status = tidy_files(files) or status
    return status


def main() -> int:
    prepare_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--all",
            action="store_true",
            help="operate on every C/C++ file in the repository",
        )
        subparser.add_argument(
            "files",
            nargs="*",
            help="files to check (used by pre-commit)",
        )

    format_parser = subparsers.add_parser("format", help="run clang-format")
    format_parser.add_argument(
        "--fix",
        action="store_true",
        help="rewrite files instead of checking them",
    )
    add_common(format_parser)

    tidy_parser = subparsers.add_parser("tidy", help="run clang-tidy")
    add_common(tidy_parser)

    cppcheck_parser = subparsers.add_parser("cppcheck", help="run cppcheck")
    add_common(cppcheck_parser)

    check_parser = subparsers.add_parser(
        "check", help="format check + cppcheck + clang-tidy"
    )
    add_common(check_parser)

    args = parser.parse_args()

    if args.command == "format":
        return format_files(selected_files(args), fix=args.fix)
    if args.command == "tidy":
        return tidy_files(selected_files(args))
    if args.command == "cppcheck":
        return cppcheck_files(selected_files(args))
    if args.command == "check":
        return check_all(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
