"""Moderation policy: map model labels to actions with confidence thresholds.

A policy file is JSON:

    {
      "remove": ["explicit", "gore"],          # take down automatically
      "review": ["suggestive"],                # send to a human moderator
      "remove_threshold": 0.90,                # min confidence to auto-remove
      "review_threshold": 0.50                 # min combined harmful probability to queue for review
    }

Labels not listed are allowed. Auto-removal needs high confidence; anything
uncertain but possibly harmful goes to human review instead, which keeps
false takedowns low.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Policy:
    remove: set[str] = field(default_factory=set)
    review: set[str] = field(default_factory=set)
    remove_threshold: float = 0.90
    review_threshold: float = 0.50

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        raw = json.loads(Path(path).read_text())
        return cls(remove=set(raw.get("remove", [])), review=set(raw.get("review", [])),
                   remove_threshold=float(raw.get("remove_threshold", 0.90)),
                   review_threshold=float(raw.get("review_threshold", 0.50)))

    def validate(self, labels: list[str]) -> None:
        unknown = (self.remove | self.review) - set(labels)
        if unknown:
            raise ValueError(f"policy names labels the model does not have: {sorted(unknown)}")
        if self.remove & self.review:
            raise ValueError(f"labels cannot be both remove and review: {sorted(self.remove & self.review)}")

    def decide(self, probs: dict[str, float]) -> tuple[str, str]:
        """Return (action, reason) for one image's class probabilities."""
        top_label = max(probs, key=probs.get)
        top_p = probs[top_label]
        if top_label in self.remove and top_p >= self.remove_threshold:
            return "remove", f"{top_label} ({top_p:.2f} >= {self.remove_threshold})"
        harmful = sum(p for label, p in probs.items() if label in self.remove | self.review)
        if harmful >= self.review_threshold:
            return "review", f"harmful probability {harmful:.2f} >= {self.review_threshold} (top: {top_label} {top_p:.2f})"
        return "allow", f"top: {top_label} ({top_p:.2f})"
