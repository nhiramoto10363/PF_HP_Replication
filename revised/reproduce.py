"""Reproduce Figure 1 and all numerical tables, with or without a GPU rerun."""
import argparse
import os
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from prs.paper import files
from prs.run import RESULTS


def summarize():
    from prs.figs import OUT, paper_tex, paper_figs, paper_tables, paper_speed, paper_recover

    OUT.mkdir(parents=True, exist_ok=True)
    for name, script in (("tables", paper_tex), ("comparison", paper_tables),
                         ("speed", paper_speed), ("recovery", paper_recover)):
        with (OUT / f"{name}.txt").open("w", encoding="utf-8") as log, redirect_stdout(log):
            script.main()
    paper_figs.main()
    print(f"Generated Figure 1, seven LaTeX table fragments and diagnostics in {OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", action="store_true",
                        help="read a complete GPU rerun in prs/results instead of reference.zip")
    args = parser.parse_args()
    expected = set(files())
    if args.from_runs:
        os.environ.pop("PRS_RESULTS", None)
        missing = [p for p in sorted(expected) if not (RESULTS / p).is_file()]
        if missing:
            parser.error(f"Missing {len(missing)} result files, including {missing[0]}. Run python -m prs.paper first.")
        summarize()
    else:
        with TemporaryDirectory() as scratch:
            with ZipFile(Path(__file__).with_name("reference.zip")) as archive:
                if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
                    raise ValueError("The bundled results do not match the experiment list.")
                archive.extractall(scratch)
            os.environ["PRS_RESULTS"] = scratch
            summarize()


if __name__ == "__main__":
    main()
