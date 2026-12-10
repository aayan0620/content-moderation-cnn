# AI-Powered Content Moderation System

A CNN image classifier wrapped in a policy-driven moderation pipeline. The model scores each image, a policy file turns those scores into **allow**, **review** or **remove**, and the system acts on the decision: it sorts uploads into folders, writes an audit log, and serves an HTTP API.

![CI](https://github.com/aayan0620/content-moderation-cnn/actions/workflows/ci.yml/badge.svg)

> **About the data.** The published results come from training on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), a public, benign 10-class image dataset, used as a stand-in so the whole pipeline can be reproduced without distributing harmful media. The demo policy pretends a platform bans footwear and sends shirts to human review, so all three actions get exercised. To moderate real content, train the same code on your own labeled folders (for example `safe/`, `suggestive/`, `explicit/`, `violence/`) and swap in [`configs/example_moderation_policy.json`](configs/example_moderation_policy.json).

## How it works

```
image ──> preprocessing ──> CNN ──> class probabilities ──> policy ──> allow / review / remove
                                                                         │
                                       folder pipeline: move file + audit.jsonl entry
                                       HTTP API: JSON decision
```

- **Preprocessing** (`modcnn/data.py`): resize, grayscale or RGB conversion, normalization; training adds random flips, small rotations and shifts, scale jitter, color jitter for RGB, and random erasing.
- **Model** (`modcnn/model.py`): three conv blocks (32, 64, 128 filters), each with two 3x3 convolutions, batch norm, ReLU, max pooling and dropout, then global average pooling and a small dense head. 304,682 parameters. Works with any input size and 1 or 3 channels.
- **Training** (`modcnn/train.py`): AdamW, one-cycle learning-rate schedule, label smoothing, early stopping on validation loss, best checkpoint saved.
- **Evaluation** (`modcnn/metrics.py`): accuracy, per-class precision, recall and F1, macro and weighted averages, confusion matrix, and a flag-vs-allow summary.
- **Policy** (`modcnn/policy.py`): auto-remove only when the model is confident (default ≥ 0.90); anything that might be harmful but is uncertain goes to human review (combined harmful probability ≥ 0.50). This keeps wrongful takedowns low.
- **Actions** (`modcnn/moderator.py`, `modcnn/server.py`): batch mode moves each file into `allow/`, `review/` or `remove/` and appends a JSON line (file, SHA-256, action, reason, label, confidence, timestamp) to `audit.jsonl`. The API accepts raw image bytes at `POST /moderate`.

## Results

Measured on December 9–10, 2026 on a 4-core CPU (no GPU). Every number below comes from the files in [`runs/`](runs/).

### Model tuning

Data: 54,000 training images and 6,000 validation images from the Fashion-MNIST training split, plus the separate 10,000-image test set.

| Run | Training images | Recipe | Test accuracy | Macro F1 | Training time |
|---|---|---|---|---|---|
| `baseline_5k` | 5,000 | no augmentation, no dropout, no regularization, 20 epochs | 88.66% | 0.886 | 2.5 min |
| `tuned_5k` | 5,000 | augmentation, dropout, label smoothing, weight decay, 20 epochs | 85.99% | 0.857 | 3.7 min |
| **`tuned_full`** | **54,000** | same tuned recipe, 15 epochs | **92.34%** | **0.923** | 23 min |

On 5,000 images the regularized recipe underfit (training accuracy stopped at 84% versus 99% for the baseline), so it scored lower. With the full training set the same recipe generalized best, which is why it is the shipped model (`runs/tuned_full/model.pt`).

### Per-class results (tuned_full, 10,000 test images)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| tshirt_top | 0.874 | 0.882 | 0.878 |
| trouser | 0.993 | 0.988 | 0.990 |
| pullover | 0.901 | 0.901 | 0.901 |
| dress | 0.924 | 0.930 | 0.927 |
| coat | 0.848 | 0.906 | 0.876 |
| sandal | 0.989 | 0.973 | 0.981 |
| shirt | 0.799 | 0.729 | 0.763 |
| sneaker | 0.938 | 0.980 | 0.958 |
| bag | 0.986 | 0.994 | 0.990 |
| ankle_boot | 0.978 | 0.951 | 0.965 |

### As a moderation system (demo policy, 10,000 test images)

From [`runs/tuned_full/policy_eval.json`](runs/tuned_full/policy_eval.json):

| Ground truth | Outcome |
|---|---|
| Should be removed (3,000 footwear images) | 90.1% removed automatically, 9.9% sent to review, **0.03% missed** (1 image) |
| Should be allowed (6,000 images) | 97.5% allowed, 2.5% sent to review, **0 wrongly removed** |
| Should be reviewed (1,000 shirts) | 70.4% sent to review, 29.6% allowed |

- Flag vs. allow (classifier only, before the policy): precision 0.953, recall 0.932, F1 0.942.
- Batch pipeline: 2,000 PNG files classified, moved and logged in 1.11 s (about 1,800 images per second on CPU).

"Shirt" is the hardest class (F1 0.76) because it looks like T-shirts, pullovers and coats, so most review misses come from there. That mirrors real moderation, where borderline categories are the hard part, and it's why the policy sends uncertain cases to people.

## Usage

```bash
pip install -e ".[dev]"         # needs PyTorch; CPU builds are fine

# Train (downloads Fashion-MNIST into data/ on first run)
python -m modcnn.train --out runs/my_run
./scripts/run_experiments.sh    # reproduce all three runs above

# Train on your own data: data/train/<label>/*.jpg and data/test/<label>/*.jpg
python -m modcnn.train --source folder --data data --image-size 96 --out runs/custom

# Evaluate as a moderation system
python scripts/evaluate_policy.py --model runs/tuned_full/model.pt \
    --policy configs/demo_policy.json --out runs/tuned_full/policy_eval.json

# Moderate
modcnn classify --model runs/tuned_full/model.pt --policy configs/demo_policy.json photo.png
modcnn moderate --model runs/tuned_full/model.pt --policy configs/demo_policy.json \
    --inbox uploads/ --out moderated/            # add --dry-run to only log
modcnn serve    --model runs/tuned_full/model.pt --policy configs/demo_policy.json --port 8000
curl --data-binary @photo.png http://127.0.0.1:8000/moderate
```

## Tests

```bash
pytest -q     # 14 tests
```

They check the metrics against hand calculations, policy decisions and validation, model output shapes for 1- and 3-channel inputs, folder moderation (files moved, unreadable files skipped, audit log written, dry run), and the HTTP API (health, moderation, rejecting non-images).

## Project layout

```text
modcnn/
  data.py        datasets and preprocessing
  model.py       CNN
  train.py       training loop
  metrics.py     precision / recall / F1 / confusion matrix
  policy.py      label -> action rules with thresholds
  moderator.py   classify + decide + move/log
  server.py      HTTP API
  cli.py         modcnn classify | moderate | serve
configs/         demo and example policies
scripts/         experiment and evaluation scripts
runs/            metrics for every run, shipped model, policy evaluation
tests/
```

## Limitations

- The published numbers are for a benign stand-in dataset; accuracy on real abusive or explicit content depends entirely on the dataset you train with.
- Fashion-MNIST images are 28x28 grayscale. Real photos need larger inputs (`--image-size`) and usually a pretrained backbone for best accuracy.
- The HTTP API has no authentication or rate limiting; put it behind a gateway before exposing it.

## License

MIT
