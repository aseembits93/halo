"""Pinned reference-only packages and trusted full-deck runtime preflight."""

import argparse
import email
import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
import platform
import runpy
import shutil
import site
import stat
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOTS = ("flashinfer-python==0.7.6", "opencv-python-headless==4.12.0.88", "numpy==2.2.6")
PUBLIC_ROOTS = ROOTS[1:]
TRUSTED_MODULES = ("bench_common.launcher", "deepselect_bench.worker", "contour_bench.worker")
# Linux x86-64 CPython 3.12 wheels inspected against published PyPI metadata.
# Compatible image dependencies are reused; only missing/incompatible entries
# in this explicit list can be installed, always into the separate target.
WHEELS = {
    "flashinfer-python": (
        "0.7.6",
        "flashinfer_python-0.7.6-py3-none-any.whl",
        "09384212478e110c8fa8c3bdf858d964f6182b7ea5d5ad5cd5f93dfba5e2dd6c",
    ),
    "opencv-python-headless": (
        "4.12.0.88",
        "opencv_python_headless-4.12.0.88-cp37-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "236c8df54a90f4d02076e6f9c1cc763d794542e886c576a6fee46ec8ff75a7a9",
    ),
    "numpy": (
        "2.2.6",
        "numpy-2.2.6-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249",
    ),
    "apache-tvm-ffi": (
        "0.1.12",
        "apache_tvm_ffi-0.1.12-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        "817af52916ca9987e019ae9c811406835c7f26c590b2a7bcfa9db0e3809f4228",
    ),
    "cuda-tile": (
        "1.4.0",
        "cuda_tile-1.4.0-cp312-cp312-manylinux2014_x86_64.whl",
        "1d9d99b6fa57366af3f8707ac4fd91411275af2ee736996a60620240fcf92070",
    ),
    "nccl-extensions": (
        "0.1.0",
        "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
        "54d46bee108f0bc18cdc35dbe17bba6452d6a38a270fa5e8ccde03267460fa87",
    ),
    "nccl4py": (
        "0.4.1",
        "nccl4py-0.4.1-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
        "1ecff0c9f3afdcc18351652da30bce0e326860a22853a280946d15b281dd577d",
    ),
    "nvidia-cudnn-frontend": (
        "1.33.0",
        "nvidia_cudnn_frontend-1.33.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "06bff4a67334cf2cc0d0528f2a847bf0bcd256b923c48bc7445afc962fecba32",
    ),
    "nvidia-cutlass-dsl": (
        "4.8.0",
        "nvidia_cutlass_dsl-4.8.0-py3-none-any.whl",
        "24f996e0e5fa88c8b417f4893e615af135bdfdfdbdbed7e239faf36a88df711b",
    ),
    "nvidia-cutlass-dsl-libs-base": (
        "4.8.0",
        "nvidia_cutlass_dsl_libs_base-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        "5bdc80989b0fbbac3d58960057e74e2ce8676fafa76b852d9422b9c4b9b74bdd",
    ),
    "nvidia-cutlass-dsl-libs-core": (
        "4.8.0",
        "nvidia_cutlass_dsl_libs_core-4.8.0-py3-none-any.whl",
        "b32716d2ed10c185cdbbb6b5c6fca26a3113a60e6e2fe4e2f0cb15966422b621",
    ),
    "nvidia-cutlass-dsl-libs-cu12": (
        "4.8.0",
        "nvidia_cutlass_dsl_libs_cu12-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        "2374cfdff635ceaf7e2c5bd17b4beb410830420a4fd65b12b7f24b5d5cbb9d4c",
    ),
    "nvidia-cutlass-dsl-libs-cu13": (
        "4.8.0",
        "nvidia_cutlass_dsl_libs_cu13-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl",
        "463cd7f0c452ffeeecb530a15aeb1b10cbbd2c8da6c5aa2fecf65f836258a732",
    ),
    "portalocker": (
        "4.4.2",
        "portalocker-4.4.2-py3-none-any.whl",
        "e661b91af34fc1806740f8e0e42990fe55cd85cbae55675ac48a400a9656a51b",
    ),
    "nvidia-ml-py": (
        "13.580.82",
        "nvidia_ml_py-13.580.82-py3-none-any.whl",
        "4361db337b0c551e2d101936dae2e9a60f957af26818e8c0c3a1f32b8db8d0a7",
    ),
}


def image_inventory():
    return {
        canonicalize_name(dist.metadata["Name"]): dist.version
        for dist in metadata.distributions(path=site.getsitepackages())
    }


def choose_provider(requirement, image, force_target=False):
    name = canonicalize_name(requirement.name)
    if not force_target and name in image and requirement.specifier.contains(image[name]):
        return "image", image[name]
    if name not in WHEELS or not requirement.specifier.contains(WHEELS[name][0]):
        raise RuntimeError(
            f"Image dependency {requirement} is missing or incompatible; no reviewed wheel may replace it"
        )
    return "target", WHEELS[name][0]


def fetch_wheel(name, wheelhouse):
    version, filename, expected = WHEELS[name]
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=30) as response:
        release = json.load(response)
    records = [row for row in release["urls"] if row["filename"] == filename]
    if len(records) != 1 or records[0]["digests"]["sha256"] != expected:
        raise RuntimeError(f"Pinned wheel metadata changed for {name}")
    record = records[0]
    if not record["url"].startswith("https://files.pythonhosted.org/"):
        raise RuntimeError("Unexpected wheel host")
    path = wheelhouse / filename
    if not path.exists():
        with urllib.request.urlopen(record["url"], timeout=60) as response, path.open("xb") as output:
            shutil.copyfileobj(response, output)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"Wheel digest mismatch for {name}")
    with zipfile.ZipFile(path) as archive:
        candidates = [item for item in archive.namelist() if item.endswith(".dist-info/METADATA")]
        if len(candidates) != 1:
            raise RuntimeError("Expected exactly one wheel metadata document")
        content = archive.read(candidates[0])
    info = email.message_from_bytes(content)
    if canonicalize_name(info["Name"]) != name or info["Version"] != version:
        raise RuntimeError("Wheel identity differs from its pin")
    return {
        "name": name,
        "version": version,
        "filename": filename,
        "url": record["url"],
        "sha256": digest,
        "bytes": path.stat().st_size,
        "metadata_sha256": hashlib.sha256(content).hexdigest(),
        "requires": info.get_all("Requires-Dist", []),
    }


def install(target, output, manifest, public=False):
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Reference wheels are pinned for the Linux x86-64 Python3.12 image")
    if os.geteuid() != 0 or not target.is_absolute() or target.exists() or target.is_symlink():
        raise ValueError("Installation requires root and a new absolute target directory")
    target, output, manifest = target.resolve(), output.resolve(), manifest.resolve()
    if target.is_relative_to(output) or output.is_relative_to(target):
        raise ValueError("Package payloads and evidence outputs must be separate")
    if public:
        load_reference_runtime(manifest)
        handoff = json.loads(manifest.read_text())
        if handoff.get("public") is not None:
            raise ValueError("Reference handoff already has a public target")
    elif manifest.exists():
        raise ValueError("Reference handoff already exists")
    os.umask(0o077)
    image = image_inventory()
    roots = PUBLIC_ROOTS if public else ROOTS
    forced = {canonicalize_name(Requirement(value).name) for value in roots}
    target.mkdir(mode=0o700)
    wheelhouse = target / ".wheels"
    wheelhouse.mkdir(mode=0o700)
    pending = [Requirement(value) for value in roots]
    selected, expanded, wheels = {}, set(), {}
    while pending:
        requirement = pending.pop(0)
        name = canonicalize_name(requirement.name)
        provider, version = choose_provider(requirement, image, name in forced)
        if name in selected and (provider, version) != (selected[name]["provider"], selected[name]["version"]):
            raise RuntimeError(f"Conflicting dependency choices for {name}; explicit review required")
        selected[name] = {"provider": provider, "version": version}
        if provider == "image":
            continue  # Its installed closure belongs to the unchanged, validated Halo image.
        if name not in wheels:
            wheels[name] = fetch_wheel(name, wheelhouse)
        for extra in {"", *requirement.extras}:
            if (name, extra) in expanded:
                continue
            expanded.add((name, extra))
            for value in wheels[name]["requires"]:
                child = Requirement(value)
                if child.marker is None or child.marker.evaluate({"extra": extra}):
                    pending.append(child)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--target",
            str(target),
            "--no-deps",
            "--no-index",
            "--link-mode",
            "copy",
            *(str(wheelhouse / row["filename"]) for row in wheels.values()),
        ],
        check=True,
    )
    if image_inventory() != image:
        raise RuntimeError("Installing the reference target altered the image distribution inventory")
    installed = {
        canonicalize_name(dist.metadata["Name"]): dist.version for dist in metadata.distributions(path=[str(target)])
    }
    expected = {name: row["version"] for name, row in selected.items() if row["provider"] == "target"}
    if installed != expected:
        raise RuntimeError("Installed target differs from the resolved wheel closure")
    report = {
        "schema": 1,
        "kind": "public-opencv" if public else "private-reference",
        "target": str(target),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "roots": list(roots),
        "image_distributions": image,
        "providers": selected,
        "wheels": list(wheels.values()),
        "image_inventory_unchanged": True,
    }
    (target / "runtime-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    (output / ("public-opencv-install.json" if public else "reference-install.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if public:
        # Public self-test dependencies contain no grader source. Adding this
        # target to a candidate PYTHONPATH remains an explicit caller action.
        shutil.rmtree(wheelhouse)
        for path in target.rglob("*"):
            if path.is_symlink():
                raise RuntimeError("Unexpected symlink in public runtime target")
            path.chmod(0o555 if path.is_dir() or path.stat().st_mode & 0o111 else 0o444)
        target.chmod(0o555)
    if public:
        handoff["public"] = report
    else:
        cache = target.parent / "reference-cache"
        cache.mkdir(mode=0o700, exist_ok=False)
        handoff = {"schema": 1, "private": report, "public": None, "workspace": str(cache)}
    manifest.write_text(json.dumps(handoff, indent=2) + "\n")
    return report


def verify_target(report, public=False):
    target = Path(report["target"])
    info = target.stat()
    expected_mode = 0o555 if public else 0o700
    if (
        not target.is_absolute()
        or target.is_symlink()
        or info.st_uid != 0
        or stat.S_IMODE(info.st_mode) != expected_mode
    ):
        raise ValueError("Reference target has unsafe path, ownership, or permissions")
    if report["kind"] != ("public-opencv" if public else "private-reference"):
        raise ValueError("Wrong reference target kind")
    installed = {
        canonicalize_name(dist.metadata["Name"]): dist.version for dist in metadata.distributions(path=[str(target)])
    }
    expected = {name: row["version"] for name, row in report["providers"].items() if row["provider"] == "target"}
    if installed != expected or any(name not in WHEELS for name in installed):
        raise RuntimeError("Reference target distribution versions changed")
    image = image_inventory()
    for name in ("torch", "transformers", "peft", "triton", "cuda-bindings", "cuda-python"):
        if image.get(name) != report["image_distributions"].get(name):
            raise RuntimeError(f"Protected image distribution changed: {name}")
    for name, row in report["providers"].items():
        if row["provider"] == "image" and image.get(name) != row["version"]:
            raise RuntimeError(f"Image dependency changed since target creation: {name}")
    return target


def load_reference_runtime(manifest):
    """Verify the explicit outer handoff; return trusted-only path/cache settings.

    The caller must activate these paths after interpreter startup, before
    importing NumPy, Torch, or CuTe. The image's older CuTe .pth inserts itself
    ahead of PYTHONPATH during site initialization; execute_trusted handles it.
    """
    manifest = Path(manifest)
    info = manifest.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022 or info.st_size > 4 * 1024**2:
        raise ValueError("Reference manifest must be a protected bounded root-owned regular file")
    handoff = json.loads(manifest.read_text())
    if handoff.get("schema") != 1:
        raise ValueError("Unsupported reference runtime manifest")
    target = verify_target(handoff["private"])
    public = verify_target(handoff["public"], True) if handoff.get("public") else None
    cache = Path(handoff["workspace"])
    if (
        cache.is_symlink()
        or not cache.is_absolute()
        or cache.stat().st_uid != 0
        or stat.S_IMODE(cache.stat().st_mode) != 0o700
    ):
        raise ValueError("Reference JIT workspace must be a private root-owned directory")
    dsl = target / "nvidia_cutlass_dsl" / "dsl_packages"
    paths = [str(dsl)] if dsl.is_dir() else []
    paths += [str(target), str(Path(__file__).with_name("verifier_sources")), str(Path(__file__).resolve().parents[2])]
    return {
        "PYTHONPATH": os.pathsep.join(paths),
        "FLASHINFER_WORKSPACE_BASE": str(cache),
        "RLVR_REFERENCE_MANIFEST": str(manifest.resolve()),
        "public_pythonpath": str(public) if public else None,
    }


def runtime_environment(manifest):
    runtime = load_reference_runtime(manifest)
    cache = Path(runtime["FLASHINFER_WORKSPACE_BASE"])
    source = Path(__file__).resolve().parents[2]
    environment = {
        name: os.environ[name] for name in ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CPATH") if name in os.environ
    }
    environment.update(
        # Target order is activated after site initialization by our trusted
        # launcher. This boot environment cannot affect policy/model workers.
        PYTHONPATH=str(source),
        RLVR_REFERENCE_MANIFEST=runtime["RLVR_REFERENCE_MANIFEST"],
        HOME=str(cache),
        XDG_CACHE_HOME=str(cache / ".cache"),
        TMPDIR=str(cache),
        FLASHINFER_WORKSPACE_BASE=str(cache),
        FLASHINFER_CUDA_ARCH_LIST="9.0",
        TORCH_CUDA_ARCH_LIST="9.0",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        MAX_JOBS="2",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LANG="C.UTF-8",
    )
    return environment


def activate_reference_runtime(manifest):
    if any(name in sys.modules for name in ("numpy", "torch", "cv2", "flashinfer", "cutlass")):
        raise RuntimeError("Activate the reference runtime in a fresh process before importing model libraries")
    runtime = load_reference_runtime(manifest)
    paths = runtime["PYTHONPATH"].split(os.pathsep)
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    os.environ.update(
        {key: runtime[key] for key in ("PYTHONPATH", "FLASHINFER_WORKSPACE_BASE", "RLVR_REFERENCE_MANIFEST")}
    )


def execute_trusted(manifest, module, arguments):
    def exactly(option, value):
        if sum(argument == option or argument.startswith(option + "=") for argument in arguments) != 1:
            return False
        if option not in arguments:
            return False
        index = arguments.index(option) + 1
        return index < len(arguments) and arguments[index] == value

    if module not in TRUSTED_MODULES or not exactly("--implementation", "reference"):
        raise ValueError("The reference launcher accepts only the literal packaged reference")
    if module != "contour_bench.worker" and not exactly("--kind", "baseline"):
        raise ValueError("The reference launcher requires baseline kind")
    activate_reference_runtime(manifest)
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name="__main__")


def smoke(kind, output):
    started = time.monotonic()
    torch = importlib.import_module("torch")
    if kind == "topk":
        reference = importlib.import_module("deepselect_bench.reference")
        flashinfer = reference._flashinfer()
        imported = time.monotonic()
        module = importlib.import_module("flashinfer.jit.topk").gen_topk_module()
        module.build()
        for shape in ((0, 3), (2, 0)):
            values, indices = reference.topk(torch.empty(shape, device="cuda"), 4, sorted=True)
            assert values.shape == indices.shape == (shape[0], 4)
            assert torch.isneginf(values).all() and (indices == reference.INDEX_FILL).all()
        x = torch.tensor([[4.0, 2.0, 9.0]], device="cuda")
        values, indices = reference.topk(x, 2, sorted=True)
        assert values.cpu().tolist() == [[9.0, 4.0]] and indices.cpu().tolist() == [[2, 0]]
        details = {"flashinfer": flashinfer.__version__, "module": str(module.jit_library_path)}
    else:
        reference = importlib.import_module("contour_bench.reference")
        cv2 = reference.backend()
        imported = time.monotonic()
        points, offsets, hierarchy = reference.find_contours(torch.zeros((3, 3), dtype=torch.uint8))
        assert points.shape == (0, 2) and offsets.tolist() == [0] and hierarchy.shape == (0, 4)
        details = {
            "opencv": cv2.__version__,
            "numpy": importlib.import_module("numpy").__version__,
            "threads": cv2.getNumThreads(),
        }
    report = {
        "status": "passed",
        "kind": kind,
        "import_seconds": imported - started,
        "total_seconds": time.monotonic() - started,
        "torch": torch.__version__,
        "details": details,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


def preflight(manifest, output, timeout, smoke_only=False):
    if type(timeout) is not int or timeout <= 0:
        raise ValueError("Reference preflight needs a positive total timeout")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    environment = runtime_environment(manifest)
    common = [
        "--implementation",
        "reference",
        "--name",
        "trusted-reference-preflight",
        "--seed",
        "20261201",
        "--warmup",
        "10",
        "--repeats",
        "30",
    ]
    phases = [
        (
            kind + "-smoke",
            [
                "competition.rlvr.reference_runtime",
                "smoke",
                "--manifest",
                str(manifest),
                "--kind",
                kind,
                "--output",
                str(output / (kind + "-smoke.json")),
            ],
        )
        for kind in ("topk", "contours")
    ]
    if not smoke_only:
        phases += [
            (
                "topk-full",
                [
                    "competition.rlvr.reference_runtime",
                    "execute",
                    "--manifest",
                    str(manifest),
                    "--module",
                    "deepselect_bench.worker",
                    "--",
                    *common,
                    "--kind",
                    "baseline",
                    "--device",
                    "cuda",
                    "--workload",
                    "all",
                    "--output",
                    str(output / "topk-full.json"),
                ],
            ),
            (
                "contours-full",
                [
                    "competition.rlvr.reference_runtime",
                    "execute",
                    "--manifest",
                    str(manifest),
                    "--module",
                    "contour_bench.worker",
                    "--",
                    *common,
                    "--output",
                    str(output / "contours-full.json"),
                ],
            ),
        ]
    deadline, outcomes = time.monotonic() + timeout, []
    for name, command in phases:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Reference preflight exhausted its total deadline")
        with (output / (name + ".log")).open("xb") as log:
            process = subprocess.Popen([sys.executable, "-P", "-m", *command], env=environment, stdout=log, stderr=log)
            try:
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired as error:
                    process.kill()
                    process.wait(timeout=5)
                    raise RuntimeError("Reference cleanup unverified; stop the job") from error
                raise
        outcomes.append({"phase": name, "returncode": code})
        (output / "phases.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    if not smoke_only and all(row["returncode"] == 0 for row in outcomes):
        for task, total in (("topk", 196), ("contours", 1156)):
            report = json.loads((output / (task + "-full.json")).read_text())
            if report["profile"] != "full" or report["correctness"] != {"passed": total, "total": total}:
                raise RuntimeError("Reference correctness deck was not completed exactly")
            if len(report["cases"]) != 6 or any(len(case["samples_us"]) != 30 for case in report["cases"]):
                raise RuntimeError("Original reference timing workloads were not completed")
            if task == "contours" and (
                len(report["diagnostics"]) != 4 or any(len(case["samples_us"]) != 30 for case in report["diagnostics"])
            ):
                raise RuntimeError("Original contour diagnostic workloads were not completed")
    return 0 if all(row["returncode"] == 0 for row in outcomes) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("install", "install-public", "preflight"):
        command = commands.add_parser(name)
        if name != "preflight":
            command.add_argument("--target", type=Path, required=True)
        command.add_argument("--manifest", type=Path, default=os.environ.get("RLVR_REFERENCE_MANIFEST"))
        command.add_argument("--output", type=Path, required=True)
        if name == "preflight":
            command.add_argument("--timeout", type=int, default=1800)
            command.add_argument("--smoke-only", action="store_true")
    check = commands.add_parser("smoke")
    check.add_argument("--kind", choices=("topk", "contours"), required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    execute = commands.add_parser("execute")
    execute.add_argument("--manifest", type=Path, required=True)
    execute.add_argument("--module", choices=TRUSTED_MODULES, required=True)
    execute.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command in ("install", "install-public"):
        manifest = args.manifest or args.output / "reference-runtime.json"
        result = install(args.target, args.output, manifest, args.command == "install-public")
        sys.stdout.write(
            json.dumps(
                {"target": result["target"], "wheels": len(result["wheels"]), "image_inventory_unchanged": True}
            )
            + "\n"
        )
        return 0
    if args.command == "smoke":
        activate_reference_runtime(args.manifest)
        smoke(args.kind, args.output)
        return 0
    if args.command == "execute":
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        execute_trusted(args.manifest, args.module, arguments)
        return 0
    if args.manifest is None:
        parser.error("preflight requires --manifest or RLVR_REFERENCE_MANIFEST")
    return preflight(args.manifest, args.output, args.timeout, args.smoke_only)


if __name__ == "__main__":
    raise SystemExit(main())
