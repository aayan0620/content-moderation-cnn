"""modcnn command line.

    modcnn classify   --model runs/tuned_full/model.pt --policy configs/demo_policy.json img.png
    modcnn moderate   --model ... --policy ... --inbox uploads/ --out moderated/
    modcnn serve      --model ... --policy ... --port 8000
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .moderator import Moderator
from .policy import Policy


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="modcnn", description="CNN-based image moderation")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("classify", "moderate", "serve"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--policy", required=True)
    sub.choices["classify"].add_argument("images", nargs="+")
    m = sub.choices["moderate"]
    m.add_argument("--inbox", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--dry-run", action="store_true", help="log decisions without moving files")
    s = sub.choices["serve"]
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    moderator = Moderator(args.model, Policy.load(args.policy))
    if args.cmd == "classify":
        for img in args.images:
            d = moderator.moderate_bytes(Path(img).read_bytes(), img)
            print(json.dumps({k: v for k, v in asdict(d).items() if k != "probabilities"}))
    elif args.cmd == "moderate":
        summary = moderator.moderate_folder(Path(args.inbox), Path(args.out), dry_run=args.dry_run)
        print(json.dumps(summary, indent=2))
    else:
        from .server import serve
        httpd = serve(moderator, args.host, args.port)
        print(f"Serving on http://{args.host}:{args.port}  (POST /moderate, GET /health)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
