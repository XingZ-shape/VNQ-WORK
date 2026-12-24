"""Record and compare immutable pilot assets around resume and plot-only runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("before", "after-resume", "after-plot-only"), required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output = run / "E0/reproducibility_checks.json"
    paths = [run / pde / model / filename
             for pde in ("heat", "burgers")
             for model in ("fp32", "minmax", "output_ptq")
             for filename in ("model.pt", "fields.npz", "fields_fine.npz")]
    assets = {str(path.relative_to(run)).replace("\\", "/"):
              {"sha256": digest(path), "mtime_ns": path.stat().st_mtime_ns} for path in paths}
    figures = {str(path.relative_to(run)).replace("\\", "/"): digest(path)
               for path in sorted((run / "figures").glob("*")) if path.suffix in {".png", ".svg"}}
    record = {"time": datetime.now(timezone.utc).isoformat(), "argv": sys.orig_argv,
              "cwd": str(Path.cwd()), "assets": assets, "figures": figures}
    result = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    if args.stage == "before":
        if result:
            raise FileExistsError("A before snapshot already exists; preserve existing audit evidence")
    else:
        record["all_core_asset_hashes_and_mtimes_unchanged"] = assets == result["before"]["assets"]
        if not record["all_core_asset_hashes_and_mtimes_unchanged"]:
            raise AssertionError("A checkpoint or raw field changed")
        if args.stage == "after-plot-only":
            record["all_figure_bytes_identical"] = figures == result["after-resume"]["figures"]
            if not record["all_figure_bytes_identical"]:
                raise AssertionError("A regenerated figure changed")
    result[args.stage] = record
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": args.stage, "core_assets": len(assets), "figure_files": len(figures),
                      "passed": True}))


if __name__ == "__main__":
    main()
