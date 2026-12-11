#!/usr/bin/env python3
"""Export ART's bundled vLLM runtime lock to a pip-installable pin file.

Why this exists
---------------
openpipe-art's GRPO path uses a dedicated "managed vLLM runtime" server. By
default ART installs it on demand with `uv`. Training images ship without uv
(its TLS stack, rustls/aws-lc-rs, is not FIPS-validated — RHAI-19880), so the
runtime must be pre-provisioned at image build time with plain `pip` and
selected at runtime via `ART_VLLM_RUNTIME_BIN` (training_hub's lora_grpo
exposes this as `art_vllm_runtime_bin`).

ART bundles the exact environment it validated in ``art/_vllm_runtime/``:
``uv.lock``, ``pyproject.toml``, and the runtime wheel
(``art_vllm_runtime-*.whl``). That lock uses uv ``override-dependencies``
(e.g. ``numpy<2`` replacing every package's own numpy requirement), so pip's
resolver cannot reproduce it — but the pins are exact, so ``pip install
--no-deps`` recreates the environment deterministically.

Usage
-----
    python scripts/export_art_vllm_runtime_pins.py \
        [--art-dist-info DIR] [-o art-vllm-runtime-pins.txt]

    # find the bundle automatically from the active interpreter's site-packages

Then, at image build time:

    python3.12 -m venv /opt/art-vllm-runtime/.venv
    pip=/opt/art-vllm-runtime/.venv/bin/pip
    $pip install --no-deps -r art-vllm-runtime-pins.txt
    $pip install --no-deps <site-packages>/art/_vllm_runtime/art_vllm_runtime-*.whl
    export ART_VLLM_RUNTIME_BIN=/opt/art-vllm-runtime/.venv/bin/art-vllm-runtime-server

The ``<root>/.venv/bin/art-vllm-runtime-server`` layout lets ART discover the
runtime version (and, for merged rollout-weights mode, its NCCL library).

Notes
-----
- The export skips packages whose wheels are all non-Linux (the lock covers
  all platforms) and treats direct-URL wheels (the pinned vLLM nightly and
  torch/torch*/torchvision test wheels) as ``name @ URL`` requirement lines,
  which pip installs natively. sdist-only pins are kept as ``name==version``;
  pip builds them (build tools must be present in the build stage).
- Verify with ART's own manifest: ``art/_vllm_runtime/manifest.json`` records
  SHA-256s of the wheel, pyproject, and lock.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tomllib
from pathlib import Path


def find_bundled_runtime_dir() -> Path | None:
    """Locate art/_vllm_runtime for the *current* interpreter, if installed."""
    spec = importlib.util.find_spec("art")
    if spec is None or not spec.submodule_search_locations:
        return None
    for parent in spec.submodule_search_locations:
        candidate = Path(parent) / "_vllm_runtime"
        if (candidate / "uv.lock").is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export ART's bundled vLLM runtime uv.lock to a pip pin file."
    )
    parser.add_argument(
        "--art-dist-info",
        metavar="DIR",
        help="Directory containing art/_vllm_runtime/uv.lock "
        "(default: auto-detect from the active interpreter's site-packages)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        default="art-vllm-runtime-pins.txt",
        help="Output pin file (default: ./art-vllm-runtime-pins.txt)",
    )
    args = parser.parse_args(argv)

    if args.art_dist_info:
        lock_path = Path(args.art_dist_info) / "uv.lock"
    else:
        bundle = find_bundled_runtime_dir()
        if bundle is None:
            print(
                "error: openpipe-art is not importable (or its bundle is "
                "missing) — run inside the training environment, or pass "
                "--art-dist-info <dir containing art/_vllm_runtime>",
                file=sys.stderr,
            )
            return 1
        lock_path = bundle / "uv.lock"

    if not lock_path.is_file():
        print(f"error: {lock_path} not found", file=sys.stderr)
        return 1

    with open(lock_path, "rb") as fh:
        lock = tomllib.load(fh)

    lines: list[str] = []
    skipped: list[str] = []
    for pkg in lock["package"]:
        name = pkg["name"]
        if name == "art-vllm-runtime":
            # the runtime wheel itself; install separately with --no-deps
            continue
        source = pkg.get("source", {})
        if "url" in source:
            lines.append(f"{name} @ {source['url']}")
            continue
        wheels = pkg.get("wheels", [])
        filenames = [w["url"].rsplit("/", 1)[-1] for w in wheels]
        # "linux" wheels plus universal "py3-none-any"/"py37-none-any"/etc.
        # wheels install on the target; anything else (win/macOS-only) is
        # not part of the linux runtime env.
        if wheels and not any(
            ("linux" in f) or ("-none-any.whl" in f) for f in filenames
        ):
            skipped.append(name)
            continue
        lines.append(f"{name}=={pkg['version']}")

    out = Path(args.output)
    with open(out, "w") as fh:
        for line in sorted(lines):
            fh.write(f"{line}\n")

    print(f"wrote {len(lines)} pins to {out}")
    if skipped:
        print(
            f"skipped (no Linux wheels): {sorted(skipped)}", file=sys.stderr
        )
    print(
        "install with:  pip install --no-deps -r " + str(out),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
