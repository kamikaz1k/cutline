"""Optional evaluation only. Keep recordings intact and local, outside training."""

import json
import subprocess
import tempfile
from pathlib import Path
import pyarrow.parquet as pq

PUBLIC = Path("artifacts/matchbox/public")
CORPUS = PUBLIC / "sbc"
REV = "d14a73294998ab844199c2fdc21c6d72d43ebe25"
REPO = f"https://huggingface.co/datasets/dklement/SBCSAE/resolve/{REV}/data"
SUBSET = {
    4: ["SBC024"],
    5: ["SBC042", "SBC057"],
    7: ["SBC045"],
    9: ["SBC060"],
    12: ["SBC003", "SBC007"],
}


def fetch():
    CORPUS.mkdir(parents=True, exist_ok=True)
    for shard, wanted in SUBSET.items():
        if all((CORPUS / (k + ".json")).exists() for k in wanted):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            file = PUBLIC / f"sbc-{shard:05d}.parquet"
            if not file.exists():
                file = Path(tmp) / "subset.parquet"
                url = f"{REPO}/test-{shard:05d}-of-00015.parquet"
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "2", "--max-time", "600", url, "-o", str(file)],
                    check=True,
                )
            for block in pq.ParquetFile(file).iter_batches(
                batch_size=1, columns=["id", "audio", "asr_aligned_segments"]
            ):
                if block.column("id")[0].as_py() not in wanted:
                    continue
                row = block.to_pylist()[0]
                key = row["id"]
                (CORPUS / (key + ".wav")).write_bytes(row["audio"]["bytes"])
                (CORPUS / (key + ".json")).write_text(json.dumps(row["asr_aligned_segments"]))
                print("Prepared", key, flush=True)
        for k in wanted:
            if not (CORPUS / (k + ".json")).exists():
                raise ValueError("Wrong corpus revision")


if __name__ == "__main__":
    fetch()
