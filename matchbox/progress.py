"""Optional, local, atomic training telemetry. Never contains source records."""

import json
import resource
import sys
import time


class Progress:
    def __init__(self, args):
        self.path = args.progress
        self.base = dict(batch_size=args.batch, epochs=args.epochs, right=args.right)
        self.mps = getattr(args, "device", "cpu") == "mps"
        if self.mps:
            self.base["gpu_limit_mib"] = getattr(args, "gpu_limit_mib", 0)
        self.started = time.monotonic()
        self.last = 0
        self.history = []
        self.emit("loading")

    def emit(self, phase, **detail):
        if not self.path:
            return
        now = time.monotonic()
        self.last = now
        self.base["peak_rss_mib"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (2**20 if sys.platform == "darwin" else 1024),
            1,
        )
        if self.mps:
            import torch

            current = round(torch.mps.driver_allocated_memory() / 2**20, 1)
            self.base["gpu_mib"] = current
            self.base["peak_gpu_mib"] = max(self.base.get("peak_gpu_mib", 0), current)
        row = dict(
            **self.base,
            phase=phase,
            updated=time.time(),
            elapsed=round(now - self.started, 2),
            history=self.history,
            **detail,
        )
        self.path.parent.mkdir(exist_ok=True, parents=True)
        tmp = self.path.with_suffix(".pending")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(self.path)

    def setup(self, train, dev):
        b = self.base["batch_size"]
        self.base.update(
            train_examples=train,
            dev_examples=dev,
            train_batches=(train + b - 1) // b,
            dev_batches=(dev + b - 1) // b,
        )
        self.start_batches = time.monotonic()

    def step(self, epoch, training, n, loss, step_loss, lr):
        if not self.path:
            return
        a, b = self.base["train_batches"], self.base["dev_batches"]
        batches = a if training else b
        now = time.monotonic()
        if n != 1 and n != batches and now - self.last < 0.5:
            return
        done = (epoch - 1) * (a + b) + (0 if training else a) + n
        total = self.base["epochs"] * (a + b)
        speed = done / max(0.001, now - self.start_batches)
        self.emit(
            "train" if training else "dev",
            epoch=epoch,
            batch=n,
            batches=batches,
            loss=round(loss, 6),
            step_loss=round(step_loss, 6),
            learning_rate=lr,
            completed_steps=done,
            total_steps=total,
            speed=round(speed, 3),
            eta=round((total - done) / speed),
        )

    def finish(self):
        total = (self.base["train_batches"] + self.base["dev_batches"]) * self.base["epochs"]
        self.emit(
            "complete",
            epoch=self.base["epochs"],
            batch=self.base["dev_batches"],
            batches=self.base["dev_batches"],
            completed_steps=total,
            total_steps=total,
        )
