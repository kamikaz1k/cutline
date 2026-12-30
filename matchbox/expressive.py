"""Out-of-generator challenge: Qwen3-TTS built-in voices with style instructions."""

import argparse
import json
from difflib import SequenceMatcher
import time
import wave
from pathlib import Path

import numpy as np

CHALLENGE = [
    "What the fuck happened to the spare key?",
    "I was about to say fuck it and walk out.",
    "You have to be fucking joking right now.",
    "They forgot the fucking address again.",
    "I left all my shit in the car.",
    "Holy shit, did that really just happen?",
    "It was a bitch getting through traffic.",
    "Who called my friend a bitch?",
    "He acted like a complete asshole last night.",
    "That asshole nearly ran me over.",
    "Can we get a damn minute to breathe?",
    "Well damn, I never thought of that.",
    "Please find a fork for the salad.",
    "They were shipping boxes from China.",
    "The little black duck kept swimming.",
    "The beach was absolutely packed yesterday.",
    "We finished the whole assignment.",
    "It was a bit chilly on the train.",
]
STYLES = [
    "Speak quickly and impatiently, in natural conversational English.",
    "Speak softly as if telling a private story to a close friend.",
    "Sound surprised, raising your voice a little.",
    "Say this in a casual relaxed podcast conversation.",
    "Speak in an annoyed, emphatic tone.",
    "Speak with dry amusement and slight disbelief.",
]
SPEAKERS = ["ryan", "aiden", "serena", "vivian", "sohee", "eric"]
ROOT = Path("artifacts/matchbox/expressive")


def training_prompts():
    from .dialogue import PAIRS
    from .vocabulary import WORDS

    phrases = []
    for i in range(12):
        for word in WORDS:
            frame, clean = PAIRS[word][i]
            phrases.append(frame.format(word))
            if i % 2 == 0:
                phrases.append(frame.format(clean))
    phrases.extend(
        [
            "Oh fuck, shit, I need to go.",
            "Fuck fuck fuck, that's so close!",
            "Damn, damn, damn.",
            "Shit shit shit, we are late.",
            "You fucking asshole, what were you thinking?",
            "What the fuck is this shit?",
            "I have no idea where the ship went.",
            "The sheep are in the field.",
            "Could you check the sheets again?",
            "See you at the beach.",
            "That was a fast shift.",
            "She fell into the ditch.",
        ]
    )
    return phrases


def generate(count):
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    model = load_model(str(Path("models/training/qwen-custom").resolve()))
    out = ROOT / "raw"
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    tasks = [(i, j) for i in range(len(CHALLENGE)) for j in range(len(SPEAKERS))][:count]
    for k in range(0, len(tasks), 4):
        group = tasks[k : k + 4]
        names = [out / f"qwen-{i:02d}-{j}" for i, j in group]
        if all(n.with_suffix(".json").exists() for n in names):
            continue
        mx.random.seed(812 + k)
        requests = [
            dict(text=CHALLENGE[i], speaker=SPEAKERS[j], style=STYLES[(i + j) % len(STYLES)])
            for i, j in group
        ]
        results = model.batch_generate(
            texts=[r["text"] for r in requests],
            voices=[r["speaker"] for r in requests],
            instructs=[r["style"] for r in requests],
            lang_code="English",
            temperature=0.75,
            max_tokens=105,
        )
        for result in results:
            ix = result.sequence_idx
            audio = np.array(result.audio, dtype=np.float32).ravel()
            if np.max(abs(audio)) < 0.01 or not np.isfinite(audio).all():
                raise ValueError("Failed synthesis")
            with wave.open(str(names[ix].with_suffix(".wav")), "wb") as f:
                f.setparams((1, 2, result.sample_rate, 0, "NONE", ""))
                f.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
            names[ix].with_suffix(".json").write_text(json.dumps(requests[ix]))
        print("completed", k + len(group), "elapsed", round(time.monotonic() - start, 2), flush=True)


def retry_capped():
    """Regenerate only samples that hit the generation limit, one at a time."""
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    model = load_model(str(Path("models/training/qwen-custom").resolve()))
    for i, file in enumerate(sorted((ROOT / "raw").glob("*.json"))):
        with wave.open(str(file.with_suffix(".wav"))) as reader:
            if reader.getnframes() / reader.getframerate() < 8.39:
                continue
        row = json.loads(file.read_text())
        mx.random.seed(290 + i)
        result = next(
            model.generate_custom_voice(
                text=row["text"],
                speaker=row["speaker"],
                language="English",
                instruct=row["style"],
                temperature=0.6,
                max_tokens=105,
            )
        )
        audio = np.array(result.audio, dtype=np.float32).ravel()
        if len(audio) / result.sample_rate >= 8.39 or not np.isfinite(audio).all():
            raise ValueError(f"Regeneration failed {file}")
        with wave.open(str(file.with_suffix(".wav")), "wb") as writer:
            writer.setparams((1, 2, result.sample_rate, 0, "NONE", ""))
            writer.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        row["retry"] = True
        file.write_text(json.dumps(row))
        print("Retried", file, flush=True)


def align(device, training=False):
    from .corpora import Aligner, write_row
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch

    torch.set_num_threads(2)
    aligner = Aligner(device)
    files = sorted((ROOT / "raw").glob("*.json"))
    excluded = []
    for j in range(0, len(files), 8):
        batch = files[j : j + 8]
        audio = []
        for file in batch:
            a, sr = sf.read(file.with_suffix(".wav"), dtype="float32")
            audio.append(resample_poly(a, 16000, sr))
        for file, x, logp in zip(batch, audio, aligner.infer(audio)):
            r = json.loads(file.read_text())
            r.update(
                events=aligner.align(logp, r["text"]),
                source="Qwen3-TTS-CustomVoice-4bit",
                alignment="wav2vec2-ctc",
                kind="expressive",
            )
            r["greedy"] = "".join(
                aligner.vocab[i] for i in torch.unique_consecutive(logp.argmax(1)) if i
            ).replace("|", " ")
            from .vocabulary import words

            r["similarity"] = SequenceMatcher(
                None, "".join(words(r["text"])), "".join(words(r["greedy"]))
            ).ratio()
            if r["events"] is None or (
                training
                and (
                    r["similarity"] < 0.65
                    or any(e["alignment_score"] < 0.10 for e in r["events"])
                    or len(x) >= 8.39 * 16000
                )
            ):
                if not training:
                    raise ValueError(f"Cannot align {file}")
                excluded.append(file.stem)
                continue
            write_row(ROOT / ("train" if training else "test"), file.stem, r, x)
    (ROOT / "excluded.json").write_text(json.dumps(excluded))
    print("Aligned", len(files) - len(excluded), "excluded", len(excluded))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("generate", "retry", "align"))
    p.add_argument("--count", type=int)
    p.add_argument("--training", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.training:
        ROOT = ROOT.with_name("voice-training")
        SPEAKERS = ["uncle_fu", "dylan", "ono_anna"]
        CHALLENGE = training_prompts()
    if a.step == "generate":
        generate(a.count)
    elif a.step == "retry":
        retry_capped()
    else:
        align(a.device, a.training)
