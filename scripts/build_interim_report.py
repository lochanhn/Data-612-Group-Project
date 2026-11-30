#!/usr/bin/env python3
"""Convert the interim project report from Markdown to PDF."""

from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_DIR = ROOT / "docs" / "archive" / "interim-report"
SOURCE = DOCUMENT_DIR / "interim_progress_report.md"
OUTPUT = DOCUMENT_DIR / "DATA612_Interim_Project_Report.pdf"


def main():
    pandoc = shutil.which("pandoc")
    xelatex = shutil.which("xelatex")
    if not pandoc or not xelatex:
        raise SystemExit("This build requires pandoc and xelatex on PATH.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            pandoc,
            str(SOURCE),
            "--from=markdown+yaml_metadata_block+pipe_tables+fenced_code_blocks+link_attributes",
            "--standalone",
            "--number-sections",
            f"--pdf-engine={xelatex}",
            f"--resource-path={DOCUMENT_DIR}",
            "-V", "documentclass=article",
            "-V", "mainfont=Times New Roman",
            "-V", "monofont=Courier New",
            "-V", "colorlinks=false",
            "-o", str(OUTPUT),
        ],
        cwd=ROOT,
        check=True,
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
