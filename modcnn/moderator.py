"""Load a trained model and moderate images: classify, apply policy, act."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from .data import DataSpec, eval_transform
from .model import ModerationCNN
from .policy import Policy

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}


@dataclass
class Decision:
    file: str
    sha256: str
    action: str
    reason: str
    label: str
    confidence: float
    probabilities: dict[str, float]


class Moderator:
    def __init__(self, checkpoint: str | Path, policy: Policy, threads: int = 2):
        torch.set_num_threads(threads)
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.spec = DataSpec(**ckpt["spec"])
        self.model = ModerationCNN(len(self.spec.labels), self.spec.in_channels, ckpt.get("dropout", 0.25))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.transform = eval_transform(self.spec)
        policy.validate(self.spec.labels)
        self.policy = policy

    @torch.no_grad()
    def classify(self, images: list[Image.Image]) -> list[dict[str, float]]:
        batch = torch.stack([self.transform(im) for im in images])
        probs = torch.softmax(self.model(batch), dim=1).numpy()
        return [{label: float(p) for label, p in zip(self.spec.labels, row)} for row in probs]

    def moderate_bytes(self, data: bytes, name: str = "upload") -> Decision:
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"{name}: not a readable image") from exc
        probs = self.classify([image])[0]
        return self._decision(name, data, probs)

    def _decision(self, name: str, data: bytes, probs: dict[str, float]) -> Decision:
        action, reason = self.policy.decide(probs)
        label = max(probs, key=probs.get)
        return Decision(file=name, sha256=hashlib.sha256(data).hexdigest(), action=action,
                        reason=reason, label=label, confidence=round(probs[label], 4),
                        probabilities={k: round(v, 4) for k, v in probs.items()})

    def moderate_folder(self, inbox: Path, out: Path, batch_size: int = 64, dry_run: bool = False) -> dict:
        """Classify every image in inbox, move each into out/{allow,review,remove}/
        and append one JSON line per decision to out/audit.jsonl."""
        files = sorted(p for p in inbox.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        for action in ("allow", "review", "remove"):
            (out / action).mkdir(parents=True, exist_ok=True)
        counts = {"allow": 0, "review": 0, "remove": 0, "unreadable": 0}
        t0 = time.time()
        with open(out / "audit.jsonl", "a") as audit:
            for i in range(0, len(files), batch_size):
                chunk, images, blobs = [], [], []
                for path in files[i:i + batch_size]:
                    blob = path.read_bytes()
                    try:
                        im = Image.open(io.BytesIO(blob))
                        im.load()
                    except (UnidentifiedImageError, OSError):
                        counts["unreadable"] += 1
                        continue
                    chunk.append(path); images.append(im); blobs.append(blob)
                if not images:
                    continue
                for path, blob, probs in zip(chunk, blobs, self.classify(images)):
                    d = self._decision(str(path.relative_to(inbox)), blob, probs)
                    counts[d.action] += 1
                    record = asdict(d) | {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                    record.pop("probabilities")
                    audit.write(json.dumps(record) + "\n")
                    if not dry_run:
                        dest = out / d.action / path.relative_to(inbox)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(path), dest)
        elapsed = time.time() - t0
        total = sum(v for k, v in counts.items() if k != "unreadable")
        return {"counts": counts, "images": total, "seconds": round(elapsed, 2),
                "images_per_second": round(total / elapsed, 1) if elapsed else None}
