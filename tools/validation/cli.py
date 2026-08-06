# Copyright 2026 Nathan Ray
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Command-line interface for reproducible packed-MoE validation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from tools.validation.loss_overlay import publish_loss_overlay
from tools.validation.provenance import COMPETITORS
from tools.validation.receipts import validate_receipt
from tools.validation.runner import (
    isolated_environment_plan,
    prepare_competitor,
    run_campaign,
)


LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and publish packed low-bit MoE kernel results")
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    provenance = subparsers.add_parser("provenance", help="show immutable competitor pins")
    provenance.add_argument("--competitor", choices=sorted(COMPETITORS))

    plan = subparsers.add_parser("plan-environment", help="show an isolated environment plan without changes")
    plan.add_argument("--competitor", required=True, choices=sorted(COMPETITORS))
    plan.add_argument("--root", required=True)

    prepare = subparsers.add_parser("prepare", help="create one sealed competitor environment")
    prepare.add_argument("--competitor", required=True, choices=sorted(COMPETITORS))
    prepare.add_argument("--root", required=True)

    campaign = subparsers.add_parser("campaign", help="run all prechecks and benchmarks from one manifest")
    campaign.add_argument("--manifest", required=True)
    campaign.add_argument("--output", required=True)
    campaign.add_argument("--environment-root", required=True)
    campaign.add_argument("--repository-root", default=str(Path.cwd()))
    campaign.add_argument("--prepare-competitors", action="store_true")

    overlay = subparsers.add_parser("loss-overlay", help="validate and plot a paired same-seed loss overlay")
    overlay.add_argument("--packed", required=True)
    overlay.add_argument("--reference", required=True)
    overlay.add_argument("--output", required=True)
    overlay.add_argument("--packed-label", default="packed backward")
    overlay.add_argument("--reference-label", default="dequant reference")

    receipt = subparsers.add_parser("validate-receipt", help="validate a publication receipt")
    receipt.add_argument("path")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the packed-MoE validation CLI."""

    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.command == "provenance":
        value = (
            COMPETITORS[args.competitor].to_dict()
            if args.competitor
            else {key: item.to_dict() for key, item in COMPETITORS.items()}
        )
        LOGGER.info("%s", json.dumps(value, indent=2, sort_keys=True))
    elif args.command == "plan-environment":
        LOGGER.info("%s", json.dumps(isolated_environment_plan(args.competitor, args.root), indent=2, sort_keys=True))
    elif args.command == "prepare":
        LOGGER.info("%s", json.dumps(prepare_competitor(args.competitor, args.root), indent=2, sort_keys=True))
    elif args.command == "campaign":
        completion = run_campaign(
            args.manifest,
            args.output,
            environment_root=args.environment_root,
            repository_root=args.repository_root,
            prepare=args.prepare_competitors,
        )
        LOGGER.info("%s", json.dumps(completion, indent=2, sort_keys=True))
    elif args.command == "loss-overlay":
        analysis = publish_loss_overlay(
            args.packed,
            args.reference,
            args.output,
            left_label=args.packed_label,
            right_label=args.reference_label,
        )
        LOGGER.info("%s", json.dumps(analysis["metrics"], indent=2, sort_keys=True))
    elif args.command == "validate-receipt":
        receipt = json.loads(Path(args.path).read_text(encoding="utf-8"))
        validate_receipt(receipt)
        LOGGER.info("valid receipt: %s", args.path)
    else:
        parser.error(f"unhandled command: {args.command}")
