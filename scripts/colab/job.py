"""Run one heavy job on Google Colab and keep everything that matters on Google Drive.

    python scripts/colab/job.py check --drive /content/drive/MyDrive/plate-recognizer

The notebook notebooks/colab_training.ipynb calls this. What each job is for: docs/colab.md.

Folder on Drive:
    models/    detector.pt, crnn_de.pt, crnn_vn.pt    the models in use
    private/   labels.csv, china_reference.csv        name real cars, never share this folder
    lists/     boxes_*.csv, credits.csv               saves 2.9 GB of traffic per session
    runs/<name>/                                      saves, log and results of one run

A training job that was cut off continues when it is started again with the same name. A finished run is
never overwritten, and a new model is only used after the job "keep".
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOBS = {
    "check": "test the setup and estimate how long training takes",
    "china": "prove that Chinese reads did not change",
    "detector": "train the plate detector",
    "reader-de": "train the German reader on drawn plates",
    "finetune-de": "train the German reader further, with real plates from the group train",
    "measure-de": "measure a German reader on the development plates",
    "find-de": "find German plates for a person to label",
    "labels-de": "add the answers of the labelling form to the labels",
    "threshold-de": "build the German release and set its confidence limit",
    "final-de": "the one final German measurement before a release",
    "reader-vn": "train the Vietnamese reader on drawn car plates",
    "keep": "use the model of a finished run from now on",
}
MODEL = {"detector": ("detector.pt", "detector.pt"), "reader-de": ("crnn.pt", "crnn_de.pt"),
         "finetune-de": ("crnn.pt", "crnn_de.pt"), "reader-vn": ("crnn.pt", "crnn_vn.pt")}
STEPS = {"detector": 14000, "reader-de": 16000, "finetune-de": 4000, "reader-vn": 16000}


class Job:
    def __init__(self, drive: Path, name: str, job: str, steps: int | None, workers: int, dry: bool):
        self.drive, self.name, self.job, self.dry = drive, name, job, dry
        self.steps, self.workers = steps or STEPS.get(job), workers
        self.run_dir, self.models = drive / "runs" / name, drive / "models"
        self.labels = drive / "private" / "labels.csv"
        self.log, self.info = None, {}

    # ---------------------------------------------------------------- helpers
    def need(self, *files: Path) -> None:
        missing = [str(f.relative_to(self.drive)) for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"Not in {self.drive}: {', '.join(missing)}. See 'Set up once' in docs/colab.md.")

    def sh(self, *cmd) -> float:
        """Run a command, show its output and add it to the log. Returns the seconds it took."""
        cmd = [str(c) for c in cmd]
        print("\n$", " ".join(cmd), flush=True)
        if self.dry:
            return 0.0
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1",
                                                                       "PYTHONIOENCODING": "utf-8", "TQDM_DISABLE": "1"})
        for line in p.stdout:
            print(line, end="", flush=True)
            if self.log:
                self.log.write(line)
                self.log.flush()
        if p.wait():
            raise SystemExit(f"This step failed (exit code {p.returncode}). The message is above.")
        return time.time() - t0

    def py(self, module: str, *args) -> float:
        return self.sh(sys.executable, "-m", module, *args)

    def save_info(self) -> None:
        (self.run_dir / "run.json").write_text(json.dumps(self.info, indent=2), encoding="utf-8")

    def train(self, module: str, *args) -> None:
        """Training is done once, also if the connection is lost right after it."""
        if self.info.get("trained"):
            print("Already trained, going on with the rest.")
            return
        self.py(module, *args, "--out", self.run_dir, "--steps", self.steps, "--workers", self.workers)
        if not self.dry:
            self.info["trained"] = time.ctime()
            self.save_info()

    def lists(self) -> None:
        """Annotation lists: from Drive if they are there, else they are kept there for the next session."""
        here, there = ROOT / "data" / "openimages", self.drive / "lists"
        if self.dry:
            return
        here.mkdir(parents=True, exist_ok=True)
        for f in there.glob("*.csv"):
            if not (here / f.name).exists():
                shutil.copyfile(f, here / f.name)

    def photos(self, labelled_only: bool) -> None:
        self.lists()
        extra = ["--labels", self.labels] if labelled_only else []
        self.sh(sys.executable, "scripts/fetch_open_data.py", "openimages", *extra)
        if labelled_only:
            self.sh(sys.executable, "scripts/fetch_open_data.py", "zenodo")
        if not self.dry:
            (self.drive / "lists").mkdir(exist_ok=True)
            for f in (ROOT / "data" / "openimages").glob("*.csv"):
                if not (self.drive / "lists" / f.name).exists():
                    shutil.copyfile(f, self.drive / "lists" / f.name)

    def font(self) -> None:
        self.sh(sys.executable, "scripts/fetch_open_data.py", "font")

    def china_photos(self) -> None:
        self.sh("bash", "scripts/kaggle/fetch_ccpd.sh", os.environ.get("CCPD_DIR", "/content/ccpd"))

    def measure(self, country: str, group: str, reader: Path, detector: Path) -> None:
        self.py("src.eval.real_plates", "--country", country, "--group", group, "--labels", self.labels,
                "--detector", detector, "--weights", reader, "--out", self.run_dir / f"{group}.json",
                "--reads", self.drive / "private" / f"reads_{self.name}_{group}.csv")

    # ---------------------------------------------------------------- jobs
    def check(self) -> None:
        self.need(self.models / "detector.pt", self.models / "crnn_de.pt", self.labels)
        self.font()
        out = Path(os.environ.get("TMPDIR", "/tmp")) / f"plate-check-{os.getpid()}"
        n = self.steps or 60
        args = ("src.train.train_country", "--country", "de", "--workers", self.workers, "--eval-every", n)
        # two lengths: the difference is the training alone, without the start and the evaluation
        a = self.py(*args, "--steps", n, "--out", out / "a")
        b = self.py(*args, "--steps", 3 * n, "--eval-every", 3 * n, "--out", out / "b")
        self.photos(labelled_only=True)
        self.measure("de", "dev", self.models / "crnn_de.pt", self.models / "detector.pt")
        if not self.dry:
            shutil.rmtree(out, ignore_errors=True)
            step = max(b - a, 0) / (2 * n)
            print(f"\nSetup works. Reader training: about {step:.2f} s per step here, so {STEPS['reader-de']} steps "
                  f"take about {step * STEPS['reader-de'] / 3600:.1f} hours.")

    def china(self) -> None:
        reference = self.drive / "private" / "china_reference.csv"
        self.need(reference)
        self.china_photos()
        limit = ["--limit", self.steps] if self.steps else []
        self.sh(sys.executable, "scripts/check_identical.py", "--reference", reference, "--workers", self.workers,
                "--tolerance", "0.001", "--out", self.run_dir / "china.json", *limit)

    def detector(self) -> None:
        self.photos(labelled_only=False)
        self.font()
        self.china_photos()
        self.train("src.train.train_detector", "--val-photos", 200)

    def reader(self, country: str) -> None:
        if country == "de":
            self.font()
        self.train("src.train.train_country", "--country", country)

    def finetune(self) -> None:
        reader, detector = self.models / "crnn_de.pt", self.models / "detector.pt"
        self.need(reader, detector, self.labels)
        self.font()
        self.photos(labelled_only=True)
        self.train("src.train.train_country", "--country", "de", "--init", reader, "--seed", 44, "--lr", "2e-4",
                   "--real", self.labels, "--detector", detector)
        self.measure("de", "dev", self.run_dir / "crnn.pt", detector)

    def measure_de(self, of: str | None) -> None:
        reader = self.drive / "runs" / of / "crnn.pt" if of else self.models / "crnn_de.pt"
        detector = self.models / "detector.pt"
        if of and (self.drive / "runs" / of / "detector.pt").exists():
            reader, detector = self.models / "crnn_de.pt", self.drive / "runs" / of / "detector.pt"
        self.need(detector, self.labels, *([] if self.dry and of else [reader]))
        self.photos(labelled_only=True)
        self.measure("de", "dev", reader, detector)

    def find_de(self) -> None:
        reader, detector = self.models / "crnn_de.pt", self.models / "detector.pt"
        self.need(reader, detector, self.labels)
        if (self.drive / "private" / "label_queue" / "queue.csv").exists():
            print("The plates to label are on Drive already.")
            return
        self.photos(labelled_only=False)
        self.sh(sys.executable, "scripts/fetch_open_data.py", "zenodo")
        self.py("src.data.label_queue", "find", "--private", self.drive / "private", "--detector", detector,
                "--reader", reader, *(["--limit", self.steps] if self.steps else []))

    def labels_de(self) -> None:
        if not self.dry and not (self.drive / "private" / "label_queue" / "answers.csv").exists():
            raise SystemExit("Nothing has been labelled yet: do weeks 10 and 11 first.")
        self.py("src.data.label_queue", "apply", "--private", self.drive / "private")

    def threshold_de(self) -> None:
        """The release is put on Drive only if enough plates support a limit."""
        reader, detector = self.models / "crnn_de.pt", self.models / "detector.pt"
        self.need(reader, detector, self.labels)
        self.photos(labelled_only=True)
        work = Path(os.environ.get("TMPDIR", "/tmp")) / f"release-{os.getpid()}"
        result = self.run_dir / "threshold.json"
        build = (sys.executable, "scripts/build_release.py", "--country", "de", "--reader", reader, "--detector", detector)
        self.sh(*build, "--version", "0.2.0-preview", "--out", work / "preview")
        self.py("src.eval.gate_threshold", "set", "--release", work / "preview", "--country", "de", "--labels", self.labels,
                "--out", result)
        if self.dry:
            return
        if json.loads(result.read_text(encoding="utf-8"))["threshold"] is None:
            print("\nNo limit could be set, so the gate keeps sending everything to review and the final plates stay "
                  "unused. More German plates are needed.")
            return
        self.sh(*build, "--version", "0.2.0", "--calibration", result, "--out", work / "release")
        target = self.models / "release_de"
        if target.exists():
            target.rename(target.with_name(f"release_de_old_{int(time.time())}"))
        shutil.copytree(work / "release", target)
        print("\nThe release with its limit is in models/release_de.")

    def final_de(self, sure: bool) -> None:
        mark = self.drive / "private" / "final_de_opened.json"
        release = self.models / "release_de"
        self.need(self.labels)
        if not (release / "manifest.json").exists():
            raise SystemExit("There is no German release with a confidence limit yet (week 14), so the final plates "
                             "stay unused.")
        if mark.exists():
            raise SystemExit(f"The final German plates were already used: {mark.read_text(encoding='utf-8')}\n"
                             "A second measurement needs new plates.")
        if not sure:
            raise SystemExit("The final plates can be used only once. If nothing will change any more, tick "
                             "FINAL_TEST in the notebook (--yes-final).")
        self.photos(labelled_only=True)
        if not self.dry:
            mark.write_text(json.dumps({"run": self.name, "commit": commit(), "time": time.ctime()}), encoding="utf-8")
        self.py("src.eval.gate_threshold", "final", "--release", release, "--country", "de", "--labels", self.labels,
                "--out", self.run_dir / "final.json")

    def keep(self, of: str | None) -> None:
        if not of:
            raise SystemExit("Say which run to keep: OTHER_RUN in the notebook (--of).")
        info = self.drive / "runs" / of / "run.json"
        self.need(info)
        info = json.loads(info.read_text(encoding="utf-8"))
        if not info.get("finished") or info["job"] not in MODEL:
            raise SystemExit(f"{of} is not a finished training run.")
        source, target = MODEL[info["job"]]
        new, old = self.drive / "runs" / of / source, self.models / target
        self.need(new)
        self.models.mkdir(exist_ok=True)
        if old.exists():
            backup = old.with_name(f"{old.stem}_before_{of}.pt")
            if not backup.exists():
                shutil.copyfile(old, backup)
            print(f"The old model is kept as models/{backup.name}")
        shutil.copyfile(new, old)
        print(f"models/{target} is now the model of {of}")

    # ---------------------------------------------------------------- one run
    def start(self, of: str | None, sure: bool) -> None:
        if self.job == "keep":
            return self.keep(of)
        info_file = self.run_dir / "run.json"
        info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else None
        if info and info["job"] != self.job:
            raise SystemExit(f'The name "{self.name}" belongs to a run of "{info["job"]}". Choose another name.')
        if info and info.get("finished") and self.job in MODEL:
            raise SystemExit(f'The run "{self.name}" is finished. Choose another name for a new run, for example '
                             f'"{self.name}-2", or use the job "keep".')
        if info and self.job in MODEL:
            print(f'Continuing the run "{self.name}".')
            if info["commit"] != commit():
                print(f"Note: it was started with other code ({info['commit'][:7]}, now {commit()[:7]}).")
            if info["steps"] != self.steps:
                raise SystemExit(f"This run was started with {info['steps']} steps. Set STEPS to that, or choose "
                                 "another name.")
        info = info or {"job": self.job, "commit": commit(), "steps": self.steps, "started": time.ctime()}
        if self.dry:
            return self.do(of, sure)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.drive / "private").mkdir(exist_ok=True)
        self.info = info
        self.save_info()
        with open(self.run_dir / "log.txt", "a", encoding="utf-8") as self.log:
            self.do(of, sure)
        info["finished"] = time.ctime()
        self.save_info()
        print(f"\nDone. Results: {self.run_dir}")
        if self.job in MODEL:
            print(f'To use this model from now on: job "keep", OTHER_RUN = "{self.name}".')

    def do(self, of: str | None, sure: bool) -> None:
        {"check": self.check, "china": self.china, "detector": self.detector, "finetune-de": self.finetune,
         "reader-de": lambda: self.reader("de"), "reader-vn": lambda: self.reader("vn"),
         "find-de": self.find_de, "labels-de": self.labels_de, "threshold-de": self.threshold_de,
         "measure-de": lambda: self.measure_de(of), "final-de": lambda: self.final_de(sure)}[self.job]()


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 epilog="; ".join(f"{k}: {v}" for k, v in JOBS.items()))
    ap.add_argument("job", choices=JOBS)
    ap.add_argument("--drive", type=Path, required=True, help="the project folder on Drive")
    ap.add_argument("--name", help="name of the run (default: the job)")
    ap.add_argument("--of", help="measure-de, keep: the training run that is meant")
    ap.add_argument("--steps", type=int, help="training steps; china: photos per condition; find-de: new plates")
    ap.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 2, 4)))
    ap.add_argument("--yes-final", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only show the commands")
    a = ap.parse_args(argv)
    if not a.drive.is_dir():
        raise SystemExit(f"{a.drive} does not exist. Create the folder on Drive first (docs/colab.md).")
    name = a.name or a.job
    if any(c in name for c in "/\\. ") or (a.of and any(c in a.of for c in "/\\. ")):
        raise SystemExit("Run names: letters, digits, - and _ only.")
    Job(a.drive.resolve(), name, a.job, a.steps, a.workers, a.dry_run).start(a.of, a.yes_final)


if __name__ == "__main__":
    main()
