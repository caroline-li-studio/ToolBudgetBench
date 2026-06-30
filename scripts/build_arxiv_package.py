"""Build a local arXiv source bundle for the ToolBudgetBench paper."""

from __future__ import annotations

import argparse
import io
import tarfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ToolBudgetBench arXiv source bundle")
    parser.add_argument(
        "--output",
        default="artifacts/arxiv/toolbudgetbench-arxiv-source.tar.gz",
        help="Output .tar.gz path",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    paper_dir = root / "paper"
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)

    required = [paper_dir / "main.tex", paper_dir / "references.bib"]
    missing = [path for path in required if not path.exists()]
    if missing:
        for path in missing:
            print(f"Missing required paper file: {path}")
        return 1

    optional = [paper_dir / "main.bbl"]
    bundle_root = "toolbudgetbench-arxiv"
    with tarfile.open(output, "w:gz") as archive:
        for path in required + [path for path in optional if path.exists()]:
            archive.add(path, arcname=f"{bundle_root}/{path.name}")
        readme = _readme(has_bbl=(paper_dir / "main.bbl").exists()).encode("utf-8")
        info = tarfile.TarInfo(f"{bundle_root}/README-arxiv.txt")
        info.size = len(readme)
        archive.addfile(info, io.BytesIO(readme))

    print(f"Wrote arXiv source bundle to {output}")
    return 0


def _readme(*, has_bbl: bool) -> str:
    bbl_note = "The bundle includes main.bbl from the latest local compile." if has_bbl else (
        "The bundle does not include main.bbl; run a local LaTeX/BibTeX compile before final submission."
    )
    return "\n".join(
        [
            "ToolBudgetBench arXiv source bundle",
            "",
            "Entry point: main.tex",
            "Bibliography source: references.bib",
            bbl_note,
            "",
            "This bundle is generated locally for author review only.",
            "Do not submit until the author has explicitly approved release.",
            "",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
