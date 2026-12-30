"""Generate continuous speech in complete sentences with Kokoro token durations."""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import resample_poly

from .vocabulary import LABEL, RATE, WORDS, words

VOICES = {
    "train": "af_alloy am_adam af_bella am_echo bf_alice bm_daniel af_heart am_fenrir af_jessica am_liam af_kore am_onyx af_nicole am_puck af_nova am_santa bf_lily bm_fable af_sky af_river".split(),
    "dev": "af_aoede am_eric bf_emma bm_lewis".split(),
    "test": "af_sarah am_michael bf_isabella bm_george".split(),
}
# Never share sentence frames or voices between partitions. Positive and clean
# examples within a partition share contexts to discourage shortcuts.
FRAMES = {
    "train": [
        "I said {} and then left.",
        "He just yelled {} at us.",
        "{} are you serious?",
        "She wrote {} on the wall.",
        "Did you say {} or what?",
        "Never say {} again.",
        "The last word was {}.",
        "Now it sounds like {} to me.",
        "One more {} please.",
        "I heard {} on the radio.",
        "What does {} mean?",
        "That was {} right there.",
        "Maybe {} would be better.",
        "Everybody called it {}.",
        "{} was all I heard.",
        "You keep saying {} all day.",
        "No more {} for you.",
        "You mean {} right?",
        "I guess {} is the answer.",
        "It was just {}.",
        "{} oh come on.",
        "Why {} though?",
        "All they wanted was {}.",
        "They told me {} yesterday.",
        "Well {} then.",
        "And then he said {} again.",
        "{} that's ridiculous.",
        "I call that {}.",
        "We talked about {} for hours.",
        "How about {} this time?",
        "She thinks {} is funny.",
        "Oh {} I forgot my keys.",
        "This is {} man.",
        "It went from bad to {}.",
        "I thought I heard {} outside.",
        "Whatever you do don't say {}.",
        "Stop with the {} already.",
    ],
    "dev": [
        "The host shouted {} before the break.",
        "For some reason I remember {}.",
        "{} you have got to be kidding me.",
        "Was that {} just now?",
        "Someone whispered {} behind my back.",
        "The only thing on the sign was {}.",
        "So {} is your final word?",
        "Once I read {} it all made sense.",
    ],
    "test": [
        "We could barely hear {} over the crowd.",
        "{} you scared me.",
        "She turned around and screamed {}.",
        "Could you repeat {} a little slower?",
        "It definitely sounded like {} on the recording.",
        "My first thought was {}.",
        "Who on earth would put {} in a headline?",
        "Not another {} tonight.",
    ],
}
CONFUSABLES = {
    "train": "fun fudge funky fox funk folk duck truck buck luck tuck suck fog fork focus forget factor folks ship sheet sit shut shift shy fit hit shoot fish beach pitch batch bench bit ditch itch rich bridge ash castle hassle whole also axle glass cash class crash can dan dance damp dumb dead down man deal done day den".split(),
    "dev": "flock flocking fax fit shock sheetrock ships switch bitten ditching ashes ankle dash animal dent dandy".split(),
    "test": "fluke faces forked ducking luckier shopping shin shelter peach stitch beacon bashful grass apples dashed Danny damage dawn".split(),
}
CLEAN = {
    "train": [
        "Can you pass me the glass?",
        "Watch the ship come in.",
        "How about a trip to the beach?",
        "We took a walk after lunch.",
        "I think we should go home.",
        "You have got to be kidding.",
        "The whole thing fell apart.",
        "Bring your friends over here.",
        "The most important part is this.",
        "Thank you for listening.",
        "We need a new plan.",
        "And that was it for today.",
        "Just sit down and focus.",
        "I wish we had more time.",
        "Shut the door and turn it off.",
        "That little duck is swimming.",
        "This is my first day back.",
        "What the heck is going on?",
        "The buck stops here.",
        "Find the nearest gas station.",
        "What if we missed the bus?",
        "It was a bit chilly today.",
        "What did he say about the pitch?",
        "She bought a bunch of flowers.",
        "The trick is to shift slowly.",
        "I forgot my phone again.",
        "You can do this.",
        "It was fun while it lasted.",
        "I have a question for you.",
        "Welcome back to the show.",
    ],
    "dev": [
        "The ferry left at noon.",
        "We have a lot to discuss.",
        "They shut off the lights.",
        "Do not switch seats.",
        "I told you what happened.",
        "Nobody could fix the sink.",
    ],
    "test": [
        "Could somebody help me finish this?",
        "She has a much better idea.",
        "Set the dishes here.",
        "Take a sip of water.",
        "His shirt was soaking wet.",
        "There were ducks on the river.",
    ],
}
NATURAL = {
    "train": [
        "What the fuck did you do?",
        "I don't give a fuck.",
        "Why the fuck would I go?",
        "Fuck off and leave me alone.",
        "Fuck that noise.",
        "Who the fuck cares?",
        "It's so fucking cold outside.",
        "That was fucking amazing.",
        "Where are my fucking keys?",
        "This fucking thing is broken.",
        "I fucking love this place.",
        "Are you fucking serious?",
        "Holy shit what happened?",
        "I have so much shit to do.",
        "Oh shit we are late.",
        "That is some weird shit.",
        "Get your shit together.",
        "She gave me a lot of shit.",
        "Son of a bitch.",
        "Quit calling her a bitch.",
        "That was a bitch to fix.",
        "Stop being an asshole.",
        "You are such an asshole.",
        "Which asshole did that?",
        "Who left the damn door open?",
        "Damn it I forgot.",
        "I can't see a damn thing.",
        "That's a damn good question.",
        "He is a fucking asshole.",
        "Shit what the fuck was that?",
        "Oh shit shit shit.",
        "Fuck you and your fucking car.",
        "What the fuck is this shit?",
    ],
    "dev": [
        "Where the fuck is everyone?",
        "That is fucking ridiculous.",
        "You scared the shit out of me.",
        "Life can be a bitch.",
        "Some asshole cut me off.",
        "Turn the damn thing down.",
        "Fuck this shit I'm out.",
        "Oh damn damn damn.",
    ],
    "test": [
        "How the fuck did that get in here?",
        "Nobody is fucking listening.",
        "I can't believe this shit.",
        "That hurt like a bitch.",
        "Don't be an asshole about it.",
        "It took all damn morning.",
        "That fucking asshole stole my bike.",
        "Fuck fuck fuck we missed it.",
    ],
}


def prompt(split, n, rng):
    if split == "train" and n >= 60:
        from .dialogue import conversation

        return conversation(n, rng)
    kind = n % 12
    target = WORDS[(n // 12 + (n % 12)) % len(WORDS)]
    frame = rng.choice(FRAMES[split])
    if kind in (0, 1, 2, 3):
        return "single", frame.format(target)
    if kind == 4:
        return "natural", NATURAL[split][
            (n // 12 + rng.randrange(len(NATURAL[split]))) % len(NATURAL[split])
        ]
    if kind == 5:
        count = rng.choice([2, 2, 3, 5])
        group = [target] * count if rng.random() < 0.5 else rng.choices(WORDS, k=count)
        return "rapid", frame.format(" ".join(group))
    if kind < 10:
        return "confusable", frame.format(rng.choice(CONFUSABLES[split]))
    return "clean", rng.choice(CLEAN[split])


def load_voice(root, threads):
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(root / "kokoro-v1.0.int8.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return Kokoro.from_session(session, str(root / "voices-v1.0.bin"))


def render(tts, text, voice, speed):
    ph = tts.tokenizer.phonemize(text, lang="en-gb" if voice.startswith("b") else "en-us")
    tokens = tts.tokenizer.tokenize(ph)
    # The v1.1 ONNX export exposes per-token durations and expects a float speed.
    samples, durations = tts.sess.run(
        ["waveform", "duration"],
        {
            "input_ids": np.array([[0, *tokens, 0]], dtype=np.int64),
            "style": tts.voices[voice][len(tokens)],
            "speed": np.array([speed], dtype=np.float32),
        },
    )
    if len(durations) != len(ph) + 2 or durations.sum() * 600 != len(samples):
        raise ValueError("Incompatible Kokoro alignment output")
    spans = list(re.finditer(r"[^ .,!?;:]+", ph))
    transcript = words(text)
    if len(spans) != len(transcript) and any(w in LABEL for w in transcript):
        # Espeak occasionally joins words. Never zip mismatched labels.
        return None
    edges = durations.cumsum() * 0.025
    labels = []
    for w, span in zip(transcript, spans):
        if w in LABEL:
            labels.append(dict(word=w, start=edges[span.start()], end=edges[span.end()]))
    audio = resample_poly(samples, 2, 3)
    if not np.isfinite(audio).all() or np.max(abs(audio)) < 0.01:
        return None
    return audio, labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/matchbox/kokoro"))
    p.add_argument("--assets", type=Path, default=Path("models/training"))
    p.add_argument("--train", type=int, default=60, help="clips per training voice")
    p.add_argument("--dev", type=int, default=36)
    p.add_argument("--test", type=int, default=36)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    tts = load_voice(args.assets, args.threads)
    start = time.monotonic()
    made = skipped = 0
    for split in ("dev", "train", "test"):
        folder = args.root / split
        folder.mkdir(parents=True, exist_ok=True)
        for n in range(getattr(args, split)):
            for i, speaker in enumerate(VOICES[split]):
                if (n * len(VOICES[split]) + i) % args.shards != args.shard:
                    continue
                dest = folder / f"{speaker}-{n:05d}.json"
                if dest.exists():
                    continue
                rng = random.Random("v1-" + dest.stem)
                for _ in range(35):
                    kind, text = prompt(split, n, rng)
                    speed = round(rng.uniform(0.85, 1.32), 3)
                    result = render(tts, text, speaker, speed)
                    if result is not None:
                        break
                    skipped += 1
                else:
                    raise ValueError(f"Cannot align {text}")
                audio, events = result
                path = dest.with_suffix(".wav")
                sf.write(path, audio, RATE)
                row = dict(
                    source="kokoro-v1.0-int8",
                    speaker=speaker,
                    split=split,
                    text=text,
                    kind=kind,
                    speed=speed,
                    events=events,
                    audio=path.name,
                    seconds=len(audio) / RATE,
                    alignment="duration",
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(row) + "\n")
                tmp.replace(dest)
                made += 1
                if made % 50 == 0:
                    print(
                        split,
                        made,
                        "clips,",
                        skipped,
                        "retries,",
                        round(time.monotonic() - start, 2),
                        "s",
                        flush=True,
                    )
    print("completed", made, "clips in", round(time.monotonic() - start, 2), "s")


if __name__ == "__main__":
    main()
