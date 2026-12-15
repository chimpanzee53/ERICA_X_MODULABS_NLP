"""Build the reproducible Linux bundle from the project root, without local results."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "nlp_phase1_a5000.zip"
REQUIRED = (
    "README.md", "requirements.txt",
    "phase1/README.md", "phase1/frozen.jsonl", "phase1/frozen_v1_1_ext_kdpii10.jsonl",
    "phase1/run_a5000.sh", "phase1/run_a5000_stage2.sh",
    "phase1/run.py", "phase1/score.py", "phase1/pack_a5000.py", "phase1/tests/test_phase1.py",
    "pilot/llm_client.py", "pilot/data/pilot_12pairs.json", "pilot/tests/test_pilot.py",
    "v2/pipeline.py", "v2/data/holdout_v2.json", "v2/tests/test_v2.py",
    "scripts/setup_a5000_venv.sh",
    # v2 regression tests import the server and inspect the HTML.
    "demo/server.py", "demo/index.html",
    # The packaged Phase 1 tests and offline README examples use these fixtures.
    "docs/20261214_phase1_plan/eval_schema_and_examples.json",
    "docs/20261214_phase1_plan/kdpii_p01_candidates_25.jsonl",
)


def members():
    names = set(REQUIRED)
    for package in ("pilot", "v2", "phase1"):
        for pattern in ("*.py", "tests/*.py"):
            names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / package).glob(pattern))
    for directory in ("pilot/data", "v2/data", "scripts"):
        for path in (ROOT / directory).rglob("*"):
            rel = path.relative_to(ROOT)
            if path.is_file() and not {"__pycache__", "results"}.intersection(rel.parts):
                if path.suffix not in (".pyc", ".pyo"):
                    names.add(rel.as_posix())
    return sorted(names)


def build_archive(output=ARCHIVE):
    output = Path(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        with ZipFile(staged, "w") as archive:
            for name in members():
                path = ROOT / name
                if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                    raise ValueError(f"Unsafe archive source {name}")
                data = path.read_bytes()
                shell = name.endswith(".sh")
                if shell:
                    data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (0o100755 if shell else 0o100644) << 16
                archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        staged.replace(output)
    return output


if __name__ == "__main__":
    print(build_archive())
