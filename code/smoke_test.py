"""End-to-end software check with tiny examples; not experimental evidence."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    data = HERE.parent / "data/examples/smiles.csv"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(name, *args):
        subprocess.run([sys.executable, str(HERE / name), *map(str, args)],
                       check=True, env=env)

    with tempfile.TemporaryDirectory() as directory:
        t = Path(directory)
        run("train.py", "--train", data, "--config",
            HERE / "configs/reference_smoke.json", "--out", t / "run",
            "--device", "cpu")
        run("generate.py", "--checkpoint", t / "run/checkpoint.pt",
            "--out", t / "generated.csv", "--n", 4, "--batch", 2,
            "--device", "cpu")
        run("evaluate.py", "--generated", t / "generated.csv", "--train",
            data, "--out", t / "metrics.json")
        with (t / "generated.csv").open(newline="") as f:
            assert len(list(csv.DictReader(f))) == 4
        assert json.loads((t / "metrics.json").read_text())["total"] == 4
        # Known-answer fixture: three valid rows, one invalid row, two distinct
        # valid molecules, and no novel structures relative to the fixture.
        (t / "known.csv").write_text("SMILES\nCCO\nc1ccccc1\nCCO\ninvalid\n")
        run("evaluate.py", "--generated", t / "known.csv", "--train", data,
            "--test-scaffolds", data, "--out", t / "known_metrics.json")
        m = json.loads((t / "known_metrics.json").read_text())
        assert m["valid_count"] == 3 and m["validity"] == 0.75
        assert abs(m["unique_at_10k"] - 2 / 3) < 1e-12
        assert m["novelty_unique"] == 0 and m["novelty_valid_rows"] == 0
        assert abs(m["scaffold_cosine"] - 1) < 1e-12
    print("Smoke test passed; temporary outputs deleted.")


if __name__ == "__main__":
    main()
