"""Validate question order across C/D methods and seeds before reporting a pooled paired interval."""
import hashlib
import json
import sys
from pathlib import Path

C_SHA = "feb734fa5d4a4cd1e89fce8897d034cfa6348d52cbb2d1758c7d7e536878bc39"
D_SHA = "794f5f45118009e455db63e29a66ec0af79f4f8be600ebaca95991eb6ed91cd3"
DEV_SHA = "24edbf95519b77fbb6040832717f3cc8cbaad79ffdfe6269d30916d100abb552"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def main(root):
    oracle = root / "tmp/q35_sft_oracle" / REVISION / "dev.json"
    dev = json.loads(oracle.read_bytes())
    encoded = json.dumps(dev, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == DEV_SHA
    reference = [(q["id"], q["gold"], len(q["answer"]), len((" " + q["gold"]).encode())) for q in dev]
    assert len({r[0] for r in reference}) == len(reference) == 128
    counts = {}
    for tag, sha in (("0.11_C", C_SHA), ("0.11_D", D_SHA)):
        for path in sorted((root / "results" / f"sft_{tag}").glob("*.json")):
            run = json.loads(path.read_bytes())
            if run.get("notebook_sha") != sha or run.get("mode") != "train":
                continue
            assert run["dev_manifest"] == DEV_SHA
            keys = [(q["id"], q["answer"], q["answer_tokens"], q["answer_bytes"]) for q in run["items"]]
            assert keys == reference, f"raw item order or gold differs: {path}"
            model = (run["host"], run["gpu"], tag, run["row"])
            seeds = counts.setdefault(model, set())
            assert run["seed"] not in seeds, f"duplicate row and seed: {path}"
            seeds.add(run["seed"])
    for model, seeds in sorted(counts.items()):
        print(*model, "matched 128 raw answers for seeds", sorted(seeds))
    if not counts:
        print("No completed rows to verify yet.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3])
