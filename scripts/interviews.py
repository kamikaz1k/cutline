"""Optional local research experiment. CORAAL CC BY-NC-SA 4.0.

Cache only a downsampled mono FLAC per recording. Verify hashes, then
discard each temporary full-resolution transfer. See docs/MATCHBOX.md.
"""

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

STORE = Path("artifacts/matchbox/public/coraal")
VERSION = "9a6f0dad79d285bffdda30e18125bad6cc860ba5"
WEB = "https://lingtools.uoregon.edu/coraal"
MIRROR = "https://huggingface.co/datasets/zsayers/CORAAL"
# Split by interviewer group as well as primary speaker. Include records
# with >= 5 exact signal words, chosen without using classifier predictions.
DEV = {
    "DCB_se2_ag3_m_02_1",
    "DCB_se2_ag3_m_02_2",
    "DCB_se2_ag4_f_05_1",
    "DCB_se2_ag4_m_01_1",
    "DCB_se1_ag2_m_01_1",
    "DCB_se2_ag3_f_02_1",
}
TEST = {
    "DCB_se1_ag2_m_03_1",
    "DCB_se1_ag2_m_03_2",
    "DCB_se1_ag4_m_02_1",
    "DCB_se1_ag3_m_02_1",
    "DCB_se1_ag3_m_03_1",
}


def verify(file, sha):
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Failed verification: {file.name}")


def fetch(url, dest, sha=None):
    if dest.exists():
        if sha:
            verify(dest, sha)
        return
    temp = dest.with_suffix(".download")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "900", url, "-o", str(temp)], check=True
    )
    if sha:
        verify(temp, sha)
    temp.replace(dest)


def prepare(path, dest):
    # Exact resampling phase at integer-second boundaries with overlapping
    # context for the FIR. Keeps working memory bounded for hour-long speech.
    tmp = dest.with_suffix(".partial.flac")
    with sf.SoundFile(path) as f, sf.SoundFile(tmp, "w", 16000, 1, subtype="PCM_16") as out:
        rate = f.samplerate
        for i in range(0, len(f), 30 * rate):
            a, b = max(i - rate, 0), min(i + 31 * rate, len(f))
            f.seek(a)
            mono = f.read(b - a, dtype="float32", always_2d=True).mean(axis=1)
            if not np.isfinite(mono).all():
                raise ValueError("Invalid audio")
            pcm = resample_poly(mono, 16000, rate)
            first = 16000 * ((i - a) // rate)
            out.write(pcm[first : first + 30 * 16000])
        if abs(len(out) / 16000 - len(f) / rate) > 0.0001:
            raise ValueError("Truncated speech")
    tmp.replace(dest)


def main():
    STORE.mkdir(parents=True, exist_ok=True)
    fetch(
        f"{WEB}/atl/2020.05/ATL_textfiles_2020.05.tar.gz",
        STORE / "atl.tar.gz",
        "ee71bb079b3a9999f7a0f4c8652d629de6ba20854b0459e35ed747280aab668f",
    )
    fetch(
        f"{WEB}/aligned/DCB_MFA_2019.06.zip",
        STORE / "dcb.zip",
        "c6be3c0bf734254959cdc88662ff7fd1c4a4959b27a8e3b2a043e56a11d7b039",
    )
    fetch(
        f"https://huggingface.co/api/datasets/zsayers/CORAAL/tree/{VERSION}/wav?limit=500",
        STORE / "files.json",
    )
    index = {Path(x["path"]).stem: x for x in json.loads((STORE / "files.json").read_text())}
    atl = {s for s in index if s.startswith("ATL_")}
    if len(atl) != 14:
        raise ValueError("Missing ATL records")
    for key in sorted(atl) + sorted(DEV) + sorted(TEST):
        if not re.fullmatch(r"(?:ATL|DCB)_se[0-9]_ag[0-9]_[mf]_\d{2}_\d", key):
            raise ValueError(key)
        dest = STORE / (key + ".flac")
        if dest.exists():
            continue
        print("Preparing", key, flush=True)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "speech.wav"
            fetch(f"{MIRROR}/resolve/{VERSION}/wav/{key}.wav", file, index[key]["lfs"]["oid"])
            prepare(file, dest)
        print(key, round(sf.info(dest).duration, 3), flush=True)


if __name__ == "__main__":
    main()
