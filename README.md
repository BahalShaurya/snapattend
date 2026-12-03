# SnapAttend

One class photo in, attendance out. SnapAttend detects every face (SCRFD), embeds it
(ArcFace, InsightFace `buffalo_l`), matches faces to enrolled students (Hungarian
assignment), and asks the teacher to resolve the uncertain ones. Each confirmed face is
added to that student's gallery, so the system adapts to a new look **without
retraining**. Everything runs on the laptop.

## Screenshots

The interface has four tabs: Enrol, Take Attendance, Review and Reports. Screenshots of results (with faces) are left out of this public repository for privacy.

![Enrol tab: roll number, name and photo upload, with an empty face gallery](docs/screenshots/enrol-tab.png)

![Take Attendance tab: subject, date and class photo upload](docs/screenshots/take-attendance-tab.png)

## 1. Setup (Windows, once, needs internet)

1. Install **Python 3.11, 64-bit** (3.10-3.13 also resolve) and tick *Add python.exe to PATH*.
2. Unzip the project to a simple path, for example `C:\snapattend`.
3. Double-click **`run.bat`**. It creates `.venv`, installs the packages, downloads the
   face models (about 290 MB, checksum verified) and opens the app at
   <http://localhost:8501>.

After this, no internet is needed. Stop the app with `Ctrl+C`.

Every command below is run in a terminal inside the project folder. In PowerShell type
`.\run.bat` instead of `run.bat`.

## 2. Quick start for a 1-3 person demo

| Step | Do this | Check |
|---|---|---|
| Enrol | Put 3-5 photos per person in `data\enroll\<roll_no>\`; add names to `data\students.csv`; run `run.bat -m src.enroll` (or use the **Enrol** tab) | Warnings for photos with 0 or 2+ faces |
| Selfie test | Put one **new** selfie per person in `data\selfies\<roll_no>.jpg`; run `run.bat -m src.identify data\selfies` | `Correct: N/N` |
| Group photos | Put class photos in `data\test_photos\`; run `run.bat -m src.pipeline data\test_photos --compare-tiling` | Counts; images in `results\annotated\` |
| App | `run.bat`, then **Take Attendance**, **Review**, **Reports** | CSV export |
| Evaluate | Section 4 | Tables and charts in `results\` |

Roll numbers may use letters, digits, `-` and `_`. Use JPG or PNG (not HEIC).

## 3. How a face is decided

| Colour | Rule | Teacher action |
|---|---|---|
| Green | similarity >= `T_HIGH`, lead over the next student >= `MARGIN`, quality ok | None (a wrong one can be fixed under *Fix a wrong green match*) |
| Amber | between `T_LOW` and `T_HIGH`, or small margin, or low quality | Must pick a student or *unknown* before Confirm |
| Red | below `T_LOW`, or no student left for it | Optional: assign it |

- Students with no green or amber face are listed as **absent candidates**. Pick the face
  number they claim, or *present, face not visible* (saved as `manual`).
- Only faces the teacher **explicitly picks** are `confirmed` and added to the gallery.
  Untouched greens are saved as `auto` and are added only if `auto_update: true` and the
  stricter similarity and quality rules pass.
- Enrolment embeddings are locked. Each student has `rolling_slots` extra slots; when
  full, the most redundant (or oldest, see `evict_policy`) is evicted. Near-identical
  embeddings are skipped. Every add and evict is written to `update_log`.
- Confirming the same subject and date again replaces that attendance.
- With **one** enrolled student there is no second-best student, so `MARGIN` has no
  effect and only the thresholds protect against a false match.

All numbers are in `config.yaml`. **The thresholds there are placeholders.** Restart the
app after editing it.

## 4. Evaluation

1. Take labelled photos. Name them `<session>_<n>.jpg` (`s01_1.jpg`, `s01_2.jpg`) so the
   one-photo versus two-photo comparison works. Include sessions where an enrolled person
   is **absent** and photos with **people who are not enrolled**; without them the false
   accept rate and `T_HIGH` cannot be measured.
2. `run.bat eval.py --make-labels` writes numbered copies to `results\label_helper\`.
3. In `data\face_labels.csv` type the roll number for each face number (`unknown` for a
   stranger; empty rows are ignored). For a face the detector missed, add a row with its
   pixel `x,y`.
4. In `data\ground_truth.csv` set `present` to 1 or 0 for **every** enrolled student in
   every photo (1 = attended the session, even if hidden in that photo).
5. Run `run.bat eval.py`.

| Option | Effect |
|---|---|
| `--tune-sessions s01 s02` | Suggest thresholds from these sessions, report on the others |
| `--no-hungarian`, `--no-tiling`, `--no-feedback` | Change the main run (`ablations.csv` always compares all four) |
| `--synthetic-look-change` | Feedback experiment on selfies with a painted beard and glasses |
| `--force` | With `--make-labels`, overwrite both CSV files |

Outputs: `per_photo`, `overall`, `roc` + `pr`, `thresholds.json`, `row_accuracy`,
`ablations`, `one_vs_two`, `feedback`, `timing`, `summary.txt`.

How to read them:

- **Present** means a green face. Amber students are counted separately
  (`present_waiting_in_amber`).
- `n/a` means the quantity is undefined for that data, not zero.
- Evaluation starts from the enrolment embeddings only, in memory. It never changes your
  database. *Feedback* simulates a teacher confirming labelled faces, photo by photo in
  name order, after each photo is scored.
- Rows: the top third of the photo is *back*, the bottom third is *front*.
- Look change experiment with real photos: put 2+ photos of the changed look in
  `data\feedback\<roll_no>\`. The first is the correction; the rest are measured. The
  synthetic option is a stand-in and is labelled as such.
- Copy suggested thresholds into `config.yaml` yourself. With a few people these numbers
  demonstrate the method; they are not evidence of classroom accuracy.

## 5. Tests

`run.bat -m pytest -q`

Most tests use synthetic embeddings. `tests\test_real_model.py` runs the real models on a
sample image shipped with InsightFace, using altered copies of it: a wiring check, not an
accuracy measurement.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| Python not found | Reinstall with *Add to PATH*, delete `.venv`, run again |
| Packages half installed | Delete `.venv` and run `run.bat` again |
| pip tries to **build** insightface and asks for Microsoft C++ Build Tools | Check `requirements.txt` still says `insightface==2.1` (a pure Python package) and upgrade pip. If it still builds: install *Build Tools for Visual Studio*, workload *Desktop development with C++*, then retry |
| `DLL load failed` importing onnxruntime | Install the *Microsoft Visual C++ Redistributable (x64)*, reboot |
| Model download fails | Download `buffalo_l.zip` from the `model_url` in `config.yaml` on any network, then `.venv\Scripts\python -m src.download_models --zip C:\path\buffalo_l.zip` |
| `Checksum mismatch` | The download is incomplete or changed; download again |
| Port 8501 busy | `run.bat -m streamlit run app.py --server.port 8502` |
| Face not detected | Use a sharper, brighter photo with the whole face visible |
| Small back-row faces missed | Use the camera's full resolution; lower `tile_size` (for example 1024) |
| Everyone amber | Check the *note* column (blurry, small, turned); retake or tune the quality limits |
| Slow | Raise `tile_size`, or set `det_sizes_extra: []` |
| GPU | `pip uninstall onnxruntime`, `pip install onnxruntime-gpu` (matching CUDA/cuDNN), set `use_gpu: true`. Not tested |
| Start over | Close the app and delete `data\snapattend.db` |

### Delete one student's data

Close the app, replace `ROLL_NO`, and run in the project folder:

```
.venv\Scripts\python -c "from src import db; from src.config import load_config as L; c=db.connect(L().path(L().db_path)); c.execute('PRAGMA secure_delete=ON'); [c.execute('DELETE FROM '+t+' WHERE roll_no=?',('ROLL_NO',)) for t in ('embeddings','attendance','update_log','students')]; c.commit()"
```

Then delete that person's photos under `data\` and any marked photos or CSV exports.

## 7. Project layout

```
config.yaml  requirements.txt  run.bat  app.py  eval.py  pytest.ini
.streamlit/config.toml     localhost only, usage statistics off
src/    config, db, images, face_engine, tiling, quality, matcher, annotate,
        pipeline, gallery, enroll, identify, attendance, download_models,
        metrics, eval_data, eval_plots, lookchange
tests/  pytest suite
data/   enroll/, selfies/, test_photos/, feedback/, students.csv, ground_truth.csv
models/ buffalo_l (created by setup)
docs/   demo script and privacy note
```

## 8. Choices made where the specification was silent

- Hungarian assignment ignores similarities below `T_LOW`, so strangers cannot distort it.
- Tiled detection also runs one full-image pass, and drops boxes cut by inner tile edges.
- A face filling the whole frame is retried with a border added.
- Review allows correcting a wrong green match.
- If insightface cannot be installed, the facenet-pytorch fallback is **not** implemented;
  `FaceBackend` in `src/face_engine.py` is the interface it would implement.

## 9. Limitations

- **No liveness check:** a printed photo or phone screen of a student can be accepted.
- A wrong teacher confirmation enters the gallery; there is no undo button.
- Look-alike students and very small, blurred or turned faces can fail.
- The database is not encrypted.

## 10. Licence and privacy

InsightFace code is MIT licensed, but its **pretrained models are for non-commercial
research only**. A real deployment needs a licence or different models. See
`docs\Privacy_Note.pdf` before photographing anyone.
