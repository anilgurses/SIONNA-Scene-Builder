from __future__ import annotations

from pathlib import Path

from .common import write_asset, write_registry
from .registry import build_registered_assets


def build_all_assets(objects_dir: Path | None = None) -> Path:
    if objects_dir is None:
        objects_dir = Path(__file__).resolve().parents[1]
    out_dir = objects_dir / "out"
    entries = []
    for asset in build_registered_assets():
        entries.append(write_asset(asset, out_dir))
    write_registry(entries, out_dir)
    return out_dir


def main() -> None:
    out_dir = build_all_assets()
    print(f"Wrote asset library to {out_dir}")


if __name__ == "__main__":
    main()
