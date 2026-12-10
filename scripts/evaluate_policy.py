"""Evaluate a trained model as a moderation system, not just a classifier.

For every test image: run the model, apply the policy, and compare the action
with the action the true label should get. Also times the batch moderation
pipeline on exported PNG files.

    python scripts/evaluate_policy.py --model runs/tuned_full/model.pt \
        --policy configs/demo_policy.json --out runs/tuned_full/policy_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from torchvision import datasets  # noqa: E402

from modcnn.metrics import binary_flag_report  # noqa: E402
from modcnn.moderator import Moderator  # noqa: E402
from modcnn.policy import Policy  # noqa: E402


def expected_action(label: str, policy: Policy) -> str:
    if label in policy.remove:
        return "remove"
    if label in policy.review:
        return "review"
    return "allow"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--out", required=True)
    p.add_argument("--pipeline-images", type=int, default=2000)
    args = p.parse_args(argv)

    policy = Policy.load(args.policy)
    mod = Moderator(args.model, policy, threads=4)
    test = datasets.FashionMNIST(args.data, train=False, download=True)
    labels = mod.spec.labels

    pairs = Counter()
    y_true, y_pred = [], []
    batch = 500
    for start in range(0, len(test), batch):
        imgs = [test[i][0] for i in range(start, min(start + batch, len(test)))]
        truth = [test[i][1] for i in range(start, min(start + batch, len(test)))]
        for probs, t in zip(mod.classify(imgs), truth):
            action, _ = policy.decide(probs)
            pairs[(expected_action(labels[t], policy), action)] += 1
            y_true.append(t)
            y_pred.append(labels.index(max(probs, key=probs.get)))

    def rate(exp, act):
        total = sum(v for (e, _), v in pairs.items() if e == exp)
        return round(pairs[(exp, act)] / total, 4) if total else None

    flagged = {labels.index(l) for l in policy.remove | policy.review}
    result = {
        "test_images": len(test),
        "action_matrix": {f"{e}->{a}": v for (e, a), v in sorted(pairs.items())},
        "should_remove": {"removed": rate("remove", "remove"), "sent_to_review": rate("remove", "review"),
                          "allowed_missed": rate("remove", "allow")},
        "should_allow": {"allowed": rate("allow", "allow"), "sent_to_review": rate("allow", "review"),
                         "wrongly_removed": rate("allow", "remove")},
        "should_review": {"reviewed": rate("review", "review"), "removed": rate("review", "remove"),
                          "allowed": rate("review", "allow")},
        "flag_vs_allow_classifier_only": binary_flag_report(y_true, y_pred, flagged),
    }

    with tempfile.TemporaryDirectory() as tmp:
        inbox = Path(tmp) / "inbox"
        inbox.mkdir()
        for i in range(args.pipeline_images):
            test[i][0].save(inbox / f"img_{i:05d}.png")
        summary = mod.moderate_folder(inbox, Path(tmp) / "out")
    result["pipeline"] = summary

    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
