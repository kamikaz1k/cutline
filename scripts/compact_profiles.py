"""Make an offline switchable E02 package. Share unchanged tensors losslessly.

The archive contains a JSON manifest, .npz inputs, .npz transformer layers and
.npz heads. Import load_profile() to read just one preview using NumPy.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path("models/detection/earlybird-e02")
ARCHIVE = ROOT / "profiles.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def arrays(data):
    buf = io.BytesIO()
    np.savez(buf, **data)
    return buf.getvalue()


def assemble(root):
    """Keep the exact gate, class map, weights and input precision for each rule."""
    source = (root / "detector.json").read_bytes()
    meta = json.loads(source)
    files = {}
    models = meta.pop("models")
    if {v["name"] for v in meta["rules"].values()} != set(models):
        raise ValueError("Unexpected set of exported models")
    layout = {}
    for name, model in models.items():
        current = {}
        for filename, item in model["files"].items():
            blob = (root / name / filename).read_bytes()
            if sha(blob) != item["sha256"] or len(blob) != item["bytes"]:
                raise ValueError("Original weights changed")
            current[filename] = blob
        tensors = unpack(current["speech.npz"])
        front = {k: v for k, v in tensors.items() if k.startswith("input.")}
        learned = {k: v for k, v in tensors.items() if k not in front}
        if len(front) != 6 or len(learned) != 48:
            raise ValueError("Incomplete speech model")
        input_data = arrays(front)
        if files.setdefault("inputs.npz", input_data) != input_data:
            raise ValueError("Speech inputs are different")
        layers = arrays(learned)
        encoder = "speech/" + sha(layers) + ".npz"
        files.setdefault(encoder, layers)
        head = "heads/" + name + ".npz"
        files[head] = current["head.npz"]
        layout[name] = {"inputs": "inputs.npz", "encoder": encoder, "head": head}
    manifest = {
        **meta,
        "layout": layout,
        "source": sha(source),
        "files": {key: sha(blob) for key, blob in files.items()},
    }
    files["profiles.json"] = json.dumps(manifest, sort_keys=True, indent=2).encode()
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for key, blob in sorted(files.items()):
            z.writestr(ZipInfo(key), blob, compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def load_profile(path, ms):
    """Return the selected PCM configuration, rule and arrays from a local package."""
    with ZipFile(path) as z:
        manifest = json.loads(z.read("profiles.json"))
        rule = manifest["rules"][str(ms)]
        layout = manifest["layout"][rule["name"]]

        def extract(name):
            key = layout[name]
            blob = z.read(key)
            if sha(blob) != manifest["files"][key]:
                raise ValueError(f"Checksum failed for {name}")
            return unpack(blob)

        config = {
            k: manifest[k]
            for k in ("sampleRate", "stepSamples", "cooldownMs", "classes", "labels")
        }
        return config, rule, extract("inputs") | extract("encoder"), extract("head")


def verify(root, path):
    src = (root / "detector.json").read_bytes()
    meta = json.loads(src)
    with ZipFile(path) as z:
        manifest = json.loads(z.read("profiles.json"))
        expected = set(manifest["files"]) | {"profiles.json"}
        if (
            manifest["source"] != sha(src)
            or set(z.namelist()) != expected
            or len(z.namelist()) != len(expected)
        ):
            raise ValueError("Unexpected archive contents")
        info = {
            "models": len(meta["models"]),
            "encoders": len({v["encoder"] for v in manifest["layout"].values()}),
            "standaloneBytes": sum(v["weightsBytes"] for v in meta["models"].values()),
            "sharedBytes": sum(
                f.file_size for f in z.infolist() if f.filename.endswith(".npz")
            ),
            "archiveBytes": path.stat().st_size,
        }
    for ms, expected_rule in meta["rules"].items():
        config, rule, speech, head = load_profile(path, int(ms))
        if rule != expected_rule or any(meta[k] != v for k, v in config.items()):
            raise ValueError("Changed playback settings")
        for filename, values in (("speech.npz", speech), ("head.npz", head)):
            original = (root / rule["name"] / filename).read_bytes()
            checksum = meta["models"][rule["name"]]["files"][filename]["sha256"]
            if sha(original) != checksum or sha(arrays(values)) != checksum:
                raise ValueError(f"Mismatch for {ms} ms {filename}")
    return info


def main(check=False):
    if not check and not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix(".writing")
        tmp.write_bytes(assemble(ROOT))
        verify(ROOT, tmp)
        tmp.replace(ARCHIVE)
    print(verify(ROOT, ARCHIVE))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true")
    main(**vars(args.parse_args()))
