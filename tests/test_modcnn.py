import io
import json
import threading
import urllib.request
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from modcnn.data import FASHION_SPEC, eval_transform
from modcnn.metrics import binary_flag_report, classification_report, confusion_matrix
from modcnn.model import ModerationCNN
from modcnn.moderator import Moderator
from modcnn.policy import Policy
from modcnn.server import serve

LABELS = ["safe", "suggestive", "explicit"]


# ---------------------------------------------------------------- metrics

def test_metrics_match_hand_calculation():
    y_true = [0, 0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 1, 2, 2]
    r = classification_report(y_true, y_pred, LABELS)
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["per_class"]["safe"] == {"precision": 1.0, "recall": pytest.approx(2 / 3),
                                      "f1": pytest.approx(0.8), "support": 3}
    assert r["per_class"]["explicit"]["precision"] == pytest.approx(0.5)
    assert confusion_matrix(y_true, y_pred, 3).tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_binary_flag_report():
    r = binary_flag_report([0, 1, 2, 2, 0], [0, 2, 2, 0, 1], flagged={1, 2})
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 1)


# ---------------------------------------------------------------- policy

def policy():
    return Policy(remove={"explicit"}, review={"suggestive"}, remove_threshold=0.9, review_threshold=0.5)


def test_policy_removes_only_when_confident():
    assert policy().decide({"safe": 0.02, "suggestive": 0.03, "explicit": 0.95})[0] == "remove"
    assert policy().decide({"safe": 0.30, "suggestive": 0.05, "explicit": 0.65})[0] == "review"
    assert policy().decide({"safe": 0.80, "suggestive": 0.15, "explicit": 0.05})[0] == "allow"


def test_policy_validation():
    with pytest.raises(ValueError):
        Policy(remove={"nudity"}).validate(LABELS)
    with pytest.raises(ValueError):
        Policy(remove={"explicit"}, review={"explicit"}).validate(LABELS)


def test_shipped_policies_are_valid():
    root = Path(__file__).resolve().parent.parent / "configs"
    Policy.load(root / "demo_policy.json").validate(FASHION_SPEC.labels)
    Policy.load(root / "example_moderation_policy.json").validate(
        ["explicit", "safe", "suggestive", "violence"])


# ---------------------------------------------------------------- model

@pytest.mark.parametrize("channels,size", [(1, 28), (3, 64), (3, 96)])
def test_model_output_shape(channels, size):
    model = ModerationCNN(4, channels).eval()
    assert model(torch.zeros(2, channels, size, size)).shape == (2, 4)


def test_eval_transform_shapes():
    t = eval_transform(FASHION_SPEC)
    assert t(Image.new("RGB", (100, 80))).shape == (1, 28, 28)


# ---------------------------------------------------------------- moderator end to end (untrained weights)

@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    spec = {"labels": LABELS, "in_channels": 3, "image_size": 32,
            "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
    path = tmp_path / "model.pt"
    torch.save({"state_dict": ModerationCNN(3, 3).state_dict(), "spec": spec, "dropout": 0.25}, path)
    return path


def png_bytes(color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color).save(buf, "PNG")
    return buf.getvalue()


def test_moderate_bytes(checkpoint):
    d = Moderator(checkpoint, policy()).moderate_bytes(png_bytes("red"), "a.png")
    assert d.action in {"allow", "review", "remove"}
    assert sum(d.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
    assert len(d.sha256) == 64


def test_rejects_non_images(checkpoint):
    with pytest.raises(ValueError):
        Moderator(checkpoint, policy()).moderate_bytes(b"not an image")


def test_moderate_folder_moves_files_and_audits(checkpoint, tmp_path):
    inbox, out = tmp_path / "inbox", tmp_path / "out"
    (inbox / "sub").mkdir(parents=True)
    for i, c in enumerate(["red", "green", "blue"]):
        (inbox / f"{i}.png").write_bytes(png_bytes(c))
    (inbox / "sub" / "x.png").write_bytes(png_bytes("white"))
    (inbox / "broken.jpg").write_bytes(b"garbage")
    summary = Moderator(checkpoint, policy()).moderate_folder(inbox, out)
    assert summary["images"] == 4 and summary["counts"]["unreadable"] == 1
    moved = [p for a in ("allow", "review", "remove") for p in (out / a).rglob("*.png")]
    assert len(moved) == 4
    lines = (out / "audit.jsonl").read_text().splitlines()
    assert len(lines) == 4 and {"file", "sha256", "action", "reason", "ts"} <= json.loads(lines[0]).keys()


def test_dry_run_moves_nothing(checkpoint, tmp_path):
    inbox = tmp_path / "inbox"; inbox.mkdir()
    (inbox / "a.png").write_bytes(png_bytes("red"))
    Moderator(checkpoint, policy()).moderate_folder(inbox, tmp_path / "out", dry_run=True)
    assert (inbox / "a.png").exists()


def test_http_api(checkpoint):
    httpd = serve(Moderator(checkpoint, policy()), port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        health = json.load(urllib.request.urlopen(base + "/health"))
        assert health["labels"] == LABELS
        req = urllib.request.Request(base + "/moderate", data=png_bytes("red"), method="POST")
        body = json.load(urllib.request.urlopen(req))
        assert body["action"] in {"allow", "review", "remove"}
        bad = urllib.request.Request(base + "/moderate", data=b"nope", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad)
        assert exc.value.code == 415
    finally:
        httpd.shutdown()
