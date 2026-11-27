"""Evaluate SnapAttend on labelled class photos. Writes CSV + PNG into results/.

  python eval.py --make-labels         create CSV templates and numbered photos
  python eval.py                       full evaluation with all ablations
  python eval.py --no-tiling           (also --no-hungarian, --no-feedback)
  python eval.py --tune-sessions s01 s02    tune on these, report on the rest
  python eval.py --synthetic-look-change    feedback test on altered selfies

The saved gallery is never modified: evaluation uses an in-memory copy that
starts from the locked enrolment embeddings only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import db, eval_plots as plots, metrics
from src.config import Config, load_config
from src.eval_data import UNKNOWN_LABEL, FaceLabel, load_face_labels, load_ground_truth, make_templates
from src.face_engine import FaceBackend, FaceEngine
from src.gallery import Gallery
from src.images import list_images, read_image
from src.lookchange import feedback_experiment
from src.matcher import AMBER, GREEN, Match
from src.pipeline import Detection, find_faces, match_detection

OUTPUTS = ("per_photo", "overall", "roc", "pr", "thresholds", "row_accuracy", "ablations",
           "one_vs_two", "feedback", "timing", "suggested_overall", "summary")
SMALL_SAMPLE = 30  # fewer scored decisions than this gets a warning


@dataclass(frozen=True)
class Variant:
    name: str
    tiling: bool = True
    hungarian: bool = True
    feedback: bool = True


@dataclass
class PhotoRun:
    photo: str
    detection: Detection
    matches: list[Match]
    truth: dict[str, bool]
    match_seconds: float

    def predicted(self) -> set[str]:
        """Only green faces count as automatically present."""
        return {m.roll_no for m in self.matches if m.status == GREEN}

    def counts(self) -> metrics.Counts:
        return metrics.confusion(self.predicted(), self.truth)


class Evaluator:
    """Caches detections and replays photos under different settings."""

    def __init__(
        self,
        cfg: Config,
        engine: FaceBackend,
        enrolment: list[tuple[str, str, np.ndarray]],
        truth: dict[str, dict[str, bool]],
        labels: dict[str, list[FaceLabel]],
        photo_dir: Path,
    ) -> None:
        self.cfg, self.engine, self.enrolment = cfg, engine, enrolment
        self.truth, self.labels = truth, labels
        self.photos = sorted(truth)
        self.rolls = sorted({roll for roll, _, _ in enrolment})
        self._cache: dict[tuple[str, bool], Detection] = {}
        self._heights: dict[str, int] = {}
        self._paths = {p.name: p for p in list_images(photo_dir)}
        missing = [p for p in self.photos if p not in self._paths]
        if missing:
            raise ValueError(f"Photos in ground truth but not in {photo_dir}: {missing}")

    def detection(self, photo: str, tiling: bool) -> Detection:
        if (photo, tiling) not in self._cache:
            image = read_image(self._paths[photo])
            self._heights[photo] = image.shape[0]
            self._cache[photo, tiling] = find_faces(image, self.engine, self.cfg, tiling)
        return self._cache[photo, tiling]

    def fresh_gallery(self) -> Gallery:
        """In-memory gallery holding only the enrolment embeddings."""
        gallery = Gallery(db.connect(":memory:"), self.cfg)
        for roll, name, vector in self.enrolment:
            db.upsert_student(gallery.conn, roll, name)
            gallery.add_enrolment(roll, vector)
        return gallery

    def labelled_faces(self, photo: str, detection: Detection) -> dict[int, int]:
        """label index -> face index."""
        points = [(l.x, l.y) for l in self.labels.get(photo, [])]
        return metrics.match_labels([f.bbox for f in detection.faces], points)

    def run(self, variant: Variant, cfg: Config | None = None) -> list[PhotoRun]:
        """Process photos in name order, applying simulated teacher feedback."""
        cfg = cfg or self.cfg
        gallery = self.fresh_gallery()
        runs = []
        for photo in self.photos:
            detection = self.detection(photo, variant.tiling)
            start = time.perf_counter()
            matches, _ = match_detection(
                detection, gallery.load(), self.rolls, cfg, variant.hungarian
            )
            runs.append(PhotoRun(photo, detection, matches, self.truth[photo],
                                 time.perf_counter() - start))
            if variant.feedback:  # applied only after the photo has been scored
                self._teach(gallery, photo, detection, matches)
        gallery.conn.close()
        return runs

    def _teach(
        self, gallery: Gallery, photo: str, detection: Detection, matches: list[Match]
    ) -> None:
        """Confirm every labelled face that was not already a correct green."""
        for label_index, face_index in self.labelled_faces(photo, detection).items():
            roll = self.labels[photo][label_index].roll_no
            match = matches[face_index]
            if roll in self.rolls and not (match.status == GREEN and match.roll_no == roll):
                gallery.add_confirmed(roll, detection.faces[face_index].embedding,
                                      by="eval-simulation")

    def identification(self, runs: list[PhotoRun]) -> dict[str, float]:
        """Face-level correctness for labelled faces."""
        total = correct = wrong_green = 0
        for run in runs:
            found = self.labelled_faces(run.photo, run.detection)
            for index, label in enumerate(self.labels.get(run.photo, [])):
                total += 1
                match = run.matches[found[index]] if index in found else None
                correct += _is_correct(match, label.roll_no, self.rolls)
                wrong_green += bool(match and match.status == GREEN
                                    and match.roll_no != label.roll_no)
        return {"labelled_faces": total,
                "id_accuracy": correct / total if total else math.nan,
                "wrong_identity_greens": wrong_green if total else math.nan}

    def row_table(self, runs: list[PhotoRun]) -> pd.DataFrame:
        """Results by seating row (top third of the photo is the back row)."""
        tally = {row: dict(faces=0, green=0, amber=0, red=0, labelled=0, correct=0,
                           missed=0) for row in metrics.ROWS}
        for run in runs:
            height = self._heights[run.photo]
            for face, match in zip(run.detection.faces, run.matches):
                row = tally[metrics.row_of(face.center[1], height)]
                row["faces"] += 1
                row[match.status] += 1
            found = self.labelled_faces(run.photo, run.detection)
            for index, label in enumerate(self.labels.get(run.photo, [])):
                row = tally[metrics.row_of(label.y, height)]
                row["labelled"] += 1
                row["missed"] += index not in found
                match = run.matches[found[index]] if index in found else None
                row["correct"] += _is_correct(match, label.roll_no, self.rolls)
        table = pd.DataFrame([{"row": name, **values} for name, values in tally.items()])
        table["accuracy"] = table["correct"] / table["labelled"].replace(0, np.nan)
        return table

    def sweep(self, photos: list[str], variant: Variant) -> tuple[pd.DataFrame, list]:
        """Present/absent counts for each T_HIGH, using the enrolment gallery only."""
        step = self.cfg.eval_sweep_step
        thresholds = [round(float(t), 4) for t in np.arange(0, 1 + step / 2, step)]
        fixed = Variant("sweep", variant.tiling, variant.hungarian, feedback=False)
        counts = []
        for t in thresholds:
            cfg = self.cfg.with_values(T_HIGH=t, T_LOW=min(self.cfg.T_LOW, t))
            runs = [r for r in self.run(fixed, cfg) if r.photo in photos]
            counts.append(total(runs))
        table = pd.DataFrame([{"T_HIGH": t, **c.as_row()} for t, c in zip(thresholds, counts)])
        return table, counts

    def genuine_scores(self, photos: list[str], tiling: bool) -> list[float]:
        """Similarity of each labelled face to its own student."""
        gallery = self.fresh_gallery()
        vectors = gallery.load()
        gallery.conn.close()
        scores = []
        for photo in photos:
            detection = self.detection(photo, tiling)
            for label_index, face_index in self.labelled_faces(photo, detection).items():
                roll = self.labels[photo][label_index].roll_no
                if roll in vectors:
                    _, matrix = match_detection(detection, vectors, [roll], self.cfg)
                    scores.append(float(matrix[face_index, 0]))
        return scores


def _is_correct(match: Match | None, truth_roll: str, rolls: list[str]) -> bool:
    """Enrolled face: green with the right roll. Stranger: anything but green."""
    if match is None:
        return False
    if truth_roll in rolls:
        return match.status == GREEN and match.roll_no == truth_roll
    return match.status != GREEN


def total(runs: list[PhotoRun]) -> metrics.Counts:
    return sum((r.counts() for r in runs), metrics.Counts())


def per_photo_table(runs: list[PhotoRun]) -> pd.DataFrame:
    rows = []
    for run in runs:
        amber = {m.roll_no for m in run.matches if m.status == AMBER}
        reviewable = sum(p and r in amber for r, p in run.truth.items())
        rows.append({
            "photo": run.photo, "faces": len(run.matches),
            "green": sum(m.status == GREEN for m in run.matches),
            "amber": sum(m.status == AMBER for m in run.matches),
            "red": sum(m.status not in (GREEN, AMBER) for m in run.matches),
            **run.counts().as_row(), "present_waiting_in_amber": reviewable,
        })
    return pd.DataFrame(rows)


def ablation_table(ev: Evaluator, variants: list[Variant]) -> pd.DataFrame:
    rows = []
    for variant in variants:
        runs = ev.run(variant)
        rows.append({
            "variant": variant.name, "tiling": variant.tiling,
            "hungarian": variant.hungarian, "feedback": variant.feedback,
            "faces_found": sum(len(r.matches) for r in runs),
            **total(runs).as_row(), **ev.identification(runs),
            "mean_seconds": float(np.mean(
                [r.detection.seconds + r.match_seconds for r in runs])),
        })
    return pd.DataFrame(rows)


def one_vs_two_table(runs: list[PhotoRun]) -> pd.DataFrame:
    """First photo of each session versus the union of its first two photos."""
    sessions: dict[str, list[PhotoRun]] = {}
    for run in runs:
        sessions.setdefault(metrics.session_of(run.photo), []).append(run)
    pairs = [group[:2] for group in sessions.values() if len(group) >= 2]
    if not pairs:
        return pd.DataFrame()
    rows = []
    for label, size in (("one photo", 1), ("two photos", 2)):
        counts = metrics.Counts()
        for pair in pairs:
            truth = {roll: any(r.truth.get(roll, False) for r in pair)
                     for r in pair for roll in r.truth}
            predicted = set().union(*(r.predicted() for r in pair[:size]))
            counts += metrics.confusion(predicted, truth)
        rows.append({"setting": label, "sessions": len(pairs), **counts.as_row()})
    return pd.DataFrame(rows)


def clear_outputs(results: Path) -> None:
    """Remove earlier outputs so a report never mixes two runs."""
    for name in OUTPUTS:
        for suffix in (".csv", ".png", ".json", ".txt"):
            (results / f"{name}{suffix}").unlink(missing_ok=True)


def write(table: pd.DataFrame, results: Path, name: str) -> None:
    table.to_csv(results / f"{name}.csv", index=False, float_format="%.4f", na_rep="n/a")


def split_photos(ev: Evaluator, tune_sessions: list[str] | None) -> tuple[list[str], list[str]]:
    """(tuning photos, reporting photos)."""
    if not tune_sessions:
        return ev.photos, ev.photos
    tune = [p for p in ev.photos if metrics.session_of(p) in tune_sessions]
    test = [p for p in ev.photos if p not in tune]
    if not tune or not test:
        raise ValueError("--tune-sessions must select some, but not all, photos")
    return tune, test


def evaluate(ev: Evaluator, main_variant: Variant, tune_sessions: list[str] | None,
             synthetic: bool) -> list[str]:
    """Produce every table and chart; return the summary lines."""
    cfg = ev.cfg
    results = cfg.path(cfg.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    clear_outputs(results)
    tune, test = split_photos(ev, tune_sessions)
    warnings: list[str] = []

    all_runs = ev.run(main_variant)  # every photo, so feedback accumulates in order
    runs = [r for r in all_runs if r.photo in test]
    per_photo = per_photo_table(runs)
    write(per_photo, results, "per_photo")
    overall = total(runs)
    write(pd.DataFrame([{"photos": len(runs), **overall.as_row(),
                         **ev.identification(runs)}]), results, "overall")
    plots.grouped_bars(results / "per_photo.png", per_photo, "photo",
                       ["precision", "recall", "far"], "Present/absent results per photo")
    plots.grouped_bars(
        results / "overall.png",
        pd.DataFrame([{"set": f"{len(runs)} photo(s)", **overall.as_row()}]),
        "set", ["precision", "recall", "far"], "Overall present/absent results")

    sweep, counts = ev.sweep(tune, main_variant)
    write(sweep, results, "roc")
    t_high, why_high = metrics.suggest_t_high(list(sweep["T_HIGH"]), counts, cfg.eval_target_far)
    t_low, why_low = metrics.suggest_t_low(
        ev.genuine_scores(tune, main_variant.tiling), cfg.eval_low_recall,
        cfg.eval_sweep_step, t_high)
    thresholds = {"T_HIGH": t_high, "T_HIGH_reason": why_high, "T_LOW": t_low,
                  "T_LOW_reason": why_low, "tuned_on": tune,
                  "current": {"T_HIGH": cfg.T_HIGH, "T_LOW": cfg.T_LOW}}
    (results / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    marks = {"current T_HIGH": cfg.T_HIGH}
    if t_high is not None:
        marks["suggested T_HIGH"] = t_high
    if sweep["far"].notna().any() and sweep["recall"].notna().any():
        plots.curve(results / "roc.png", sweep["far"], sweep["recall"], sweep["T_HIGH"],
                    "ROC: sweeping T_HIGH", "False accept rate", "Recall (true accept rate)", marks)
    else:
        warnings.append("ROC not drawn: it needs both present and absent students.")
    if sweep["precision"].notna().any() and sweep["recall"].notna().any():
        plots.curve(results / "pr.png", sweep["recall"], sweep["precision"], sweep["T_HIGH"],
                    "Precision-recall: sweeping T_HIGH", "Recall", "Precision", marks)
    if tune_sessions and t_high is not None:
        tuned = cfg.with_values(T_HIGH=t_high,
                                T_LOW=min(t_low if t_low is not None else cfg.T_LOW, t_high))
        tuned_runs = [r for r in ev.run(main_variant, tuned) if r.photo in test]
        write(pd.DataFrame([{"T_HIGH": tuned.T_HIGH, "T_LOW": tuned.T_LOW,
                             **total(tuned_runs).as_row()}]), results, "suggested_overall")

    rows = ev.row_table(runs)
    write(rows, results, "row_accuracy")
    if rows["labelled"].sum():
        plots.grouped_bars(results / "row_accuracy.png", rows, "row", ["accuracy"],
                           "Face-level accuracy by seating row",
                           "labelled faces per row: " + ", ".join(
                               f"{r.row}={r.labelled}" for r in rows.itertuples()))
    else:
        warnings.append("No face labels: row accuracy, identification accuracy and the "
                        "feedback ablation are unavailable (python eval.py --make-labels).")

    variants = [Variant("full"), Variant("no_hungarian", hungarian=False),
                Variant("no_tiling", tiling=False), Variant("no_feedback", feedback=False)]
    ablations = ablation_table(ev, variants)
    if tune_sessions:
        warnings.append("ablations.csv and one_vs_two.csv use all photos.")
    write(ablations, results, "ablations")
    plots.grouped_bars(results / "ablations.png", ablations, "variant",
                       ["precision", "recall", "far"], "Ablations")

    pairs = one_vs_two_table(all_runs)
    if pairs.empty:
        warnings.append("One vs two photos skipped: no session has two photos "
                        "(name them like s01_1.jpg, s01_2.jpg).")
    else:
        write(pairs, results, "one_vs_two")
        plots.grouped_bars(results / "one_vs_two.png", pairs, "setting",
                           ["precision", "recall", "far"], "One photo versus two photos")

    gallery = ev.fresh_gallery()
    feedback, notes = feedback_experiment(cfg, ev.engine, gallery, synthetic)
    gallery.conn.close()
    warnings.extend(notes)
    if not feedback.empty:
        write(feedback, results, "feedback")
        feedback_chart = feedback.assign(
            case=feedback["roll_no"] + "\n" + feedback["probe"])
        plots.grouped_bars(results / "feedback.png", feedback_chart, "case",
                           ["before", "after"], "Similarity before and after one correction",
                           feedback["mode"].iloc[0])

    timing = pd.DataFrame([{
        "photo": r.photo, "faces": len(r.matches),
        "detect_embed_seconds": r.detection.seconds, "match_seconds": r.match_seconds,
        "total_seconds": r.detection.seconds + r.match_seconds} for r in runs])
    write(timing, results, "timing")
    plots.timing_bars(results / "timing.png", timing)

    decisions = overall.tp + overall.fp + overall.fn + overall.tn
    if decisions < SMALL_SAMPLE:
        warnings.append(f"Small sample: only {decisions} present/absent decisions. "
                        "Treat the rates as a demonstration, not as measured accuracy.")
    if not tune_sessions:
        warnings.append("Thresholds were tuned and reported on the same photos "
                        "(optimistic). Use --tune-sessions to separate them.")
    summary = summary_lines(main_variant, tune, test, overall, thresholds, warnings)
    (results / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return summary


def summary_lines(variant: Variant, tune: list[str], test: list[str],
                  overall: metrics.Counts, thresholds: dict, warnings: list[str]) -> list[str]:
    show = lambda value: "n/a" if value is None or value != value else f"{value:.3f}"
    return [
        f"Settings: tiling={variant.tiling} hungarian={variant.hungarian} "
        f"feedback={variant.feedback}",
        f"Tuned on {len(tune)} photo(s); reported on {len(test)} photo(s)",
        f"Overall: precision={show(overall.precision)} recall={show(overall.recall)} "
        f"FAR={show(overall.far)}  (TP={overall.tp} FP={overall.fp} "
        f"FN={overall.fn} TN={overall.tn})",
        f"Suggested T_HIGH: {show(thresholds['T_HIGH'])} - {thresholds['T_HIGH_reason']}",
        f"Suggested T_LOW:  {show(thresholds['T_LOW'])} - {thresholds['T_LOW_reason']}",
        "config.yaml was not changed.",
        *[f"WARNING: {w}" for w in warnings],
    ]


def read_enrolment(cfg: Config) -> list[tuple[str, str, np.ndarray]]:
    """(roll_no, name, vector) for the locked embeddings in the saved database."""
    with db.open_db(cfg.path(cfg.db_path)) as conn:
        rows = conn.execute(
            "SELECT e.roll_no, s.name, e.vector FROM embeddings e "
            "JOIN students s ON s.roll_no = e.roll_no WHERE e.locked = 1 ORDER BY e.id")
        return [(r["roll_no"], r["name"], db.from_blob(r["vector"])) for r in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SnapAttend")
    parser.add_argument("--make-labels", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite label CSVs")
    parser.add_argument("--no-hungarian", action="store_true")
    parser.add_argument("--no-tiling", action="store_true")
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--tune-sessions", nargs="+")
    parser.add_argument("--synthetic-look-change", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config()
    data_dir = cfg.path(cfg.data_dir)
    try:
        enrolment = read_enrolment(cfg)
        if not enrolment:
            raise ValueError("No students enrolled. Run: python -m src.enroll")
        engine = FaceEngine(cfg)
        if args.make_labels:
            rolls = sorted({roll for roll, _, _ in enrolment})
            print("\n".join(make_templates(cfg, engine, rolls, args.force)))
            return 0
        truth = load_ground_truth(data_dir / "ground_truth.csv")
        labels = load_face_labels(data_dir / "face_labels.csv")
        evaluator = Evaluator(cfg, engine, enrolment, truth, labels, data_dir / "test_photos")
        check_names(evaluator, truth, labels)
        variant = Variant("selected", not args.no_tiling, not args.no_hungarian,
                          not args.no_feedback)
        summary = evaluate(evaluator, variant, args.tune_sessions, args.synthetic_look_change)
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1
    print("\n".join(summary))
    print(f"\nTables and charts: {cfg.path(cfg.results_dir)}")
    return 0


def check_names(ev: Evaluator, truth: dict, labels: dict) -> None:
    """Fail on roll numbers that would silently distort the metrics."""
    listed = {roll for rows in truth.values() for roll in rows}
    if listed - set(ev.rolls):
        raise ValueError(f"ground_truth.csv has students who are not enrolled: "
                         f"{sorted(listed - set(ev.rolls))}")
    for photo, rows in truth.items():
        if set(ev.rolls) - set(rows):
            raise ValueError(f"ground_truth.csv: {photo} has no row for "
                             f"{sorted(set(ev.rolls) - set(rows))}")
    labelled = {l.roll_no for items in labels.values() for l in items}
    bad = labelled - set(ev.rolls) - {UNKNOWN_LABEL}
    if bad:
        raise ValueError(f"face_labels.csv: unknown roll numbers {sorted(bad)} "
                         f"(use '{UNKNOWN_LABEL}' for strangers)")


if __name__ == "__main__":
    sys.exit(main())
