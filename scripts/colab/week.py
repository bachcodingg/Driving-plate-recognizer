"""Run everything a week of the plan needs on Google Colab, in order.

    python scripts/colab/week.py 12 --drive /content/drive/MyDrive/plate-recognizer

The notebook notebooks/colab_weeks_9_to_18.ipynb calls this. Started again, a week goes on where it stopped:
a finished training is not repeated. The single jobs are in job.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import job  # noqa: E402

# week: (title, steps as (job, run name, run it is about), run whose model can be kept, what to do afterwards)
WEEKS = {
    9: ("Check that China did not change", [("china", "w09-china", None)], None,
        "Send Claude runs/w09-china/china.json."),
    10: ("Find German plates to label", [("find-de", "w10-find", None)], None,
         "Label in the form below. Every answer is saved at once."),
    11: ("Label German plates", [("find-de", "w10-find", None)], None,
         "Go on in the form below until all are done."),
    12: ("Train the detector again", [("labels-de", "w12-labels", None), ("measure-de", "w12-before", None),
                                      ("detector", "w12-detector", None), ("measure-de", "w12-after", "w12-detector")],
         "w12-detector", "Compare runs/w12-before/dev.json with runs/w12-after/dev.json."),
    13: ("Train the reader with real plates", [("labels-de", "w13-labels", None), ("measure-de", "w13-before", None),
                                               ("finetune-de", "w13-reader", None)],
         "w13-reader", "Compare runs/w13-before/dev.json with runs/w13-reader/dev.json."),
    14: ("Set the confidence limit, then the one final test", [("labels-de", "w14-labels", None),
                                                               ("china", "w14-china", None),
                                                               ("threshold-de", "w14-threshold", None)],
         None, "Only if a limit was found and nothing will change any more: tick FINAL_TEST and run again."),
    15: ("Reserve, and the start of a site trial", [], None, "Nothing to run on Colab."),
    16: ("Vietnam: official sizes and letters, photos", [], None, "Nothing to run on Colab. Claude does this on the PC."),
    17: ("Train the first Vietnamese reader, cars only", [("reader-vn", "w17-reader-vn", None)], "w17-reader-vn",
         "Needs the official sizes of week 16 in the code first."),
    18: ("Measure on real Vietnamese plates", [], None,
         "Not ready: it depends on the photos found in week 16. Claude adds it then."),
}
ONCE = {"find-de", "detector", "finetune-de", "reader-vn"}       # long or not to be repeated


def finished(drive: Path, name: str) -> bool:
    f = drive / "runs" / name / "run.json"
    return f.exists() and bool(json.loads(f.read_text(encoding="utf-8")).get("finished"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("week", type=int, choices=WEEKS)
    ap.add_argument("--drive", type=Path, required=True)
    ap.add_argument("--use-new-model", action="store_true", help="use the model trained in this week from now on")
    ap.add_argument("--yes-final", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    title, steps, trained, after = WEEKS[a.week]
    print(f"Week {a.week}: {title}")
    extra = ["--dry-run"] if a.dry_run else []
    if a.use_new_model:
        if not trained:
            raise SystemExit("No model is trained in this week. Untick USE_NEW_MODEL.")
        return job.main(["keep", "--drive", str(a.drive), "--of", trained, *extra])
    if a.yes_final and a.week != 14:
        raise SystemExit("The final test belongs to week 14. Untick FINAL_TEST.")
    if a.yes_final:
        steps = [("final-de", "w14-final", None)]
    for name, run, of in steps:
        if name in ONCE and finished(a.drive, run):
            print(f"\n{job.JOBS[name]}: already done")
            continue
        print(f"\n===== {job.JOBS[name]}", flush=True)
        job.main([name, "--drive", str(a.drive), "--name", run, *(["--of", of] if of else []),
                  *(["--yes-final"] if a.yes_final else []), *extra])
    print(f"\nNext: {after}")
    if trained:
        print("If the new model is better, tick USE_NEW_MODEL and run this week again. It takes a few seconds.")


if __name__ == "__main__":
    main()
