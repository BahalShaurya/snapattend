"""SnapAttend Streamlit app.  Run: streamlit run app.py"""
from __future__ import annotations

import datetime as dt
import uuid

import cv2
import pandas as pd
import streamlit as st

from src import attendance, db
from src.config import Config, load_config
from src.enroll import enrol_student, valid_roll
from src.face_engine import Face, FaceEngine
from src.gallery import Gallery
from src.images import decode_image, save_image
from src.matcher import AMBER, GREEN, RED
from src.pipeline import analyse

IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
CROP_MARGIN = 0.25  # extra context around a face thumbnail


@st.cache_resource(show_spinner="Loading face models...")
def get_engine(_cfg: Config) -> FaceEngine:
    return FaceEngine(_cfg)


def keep_if_configured(cfg: Config, data: bytes, filename: str) -> None:
    """Write an upload to disk only when keep_uploaded_photos is true."""
    if cfg.keep_uploaded_photos:
        suffix = "." + filename.rsplit(".", 1)[-1].lower()
        name = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}{suffix}"
        save_image(cfg.path(cfg.data_dir) / "uploads" / name, decode_image(data))


def face_crop(image, face: Face):
    """RGB thumbnail of one face."""
    x0, y0, x1, y1 = face.bbox
    pad_x, pad_y = CROP_MARGIN * (x1 - x0), CROP_MARGIN * (y1 - y0)
    top, left = max(int(y0 - pad_y), 0), max(int(x0 - pad_x), 0)
    crop = image[top:int(y1 + pad_y), left:int(x1 + pad_x)]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).copy()


def label_for(roll: str, names: dict[str, str]) -> str:
    name = names.get(roll, roll)
    return roll if name == roll else f"{roll} - {name}"


# ---------------------------------------------------------------- Enrol tab
def enrol_tab(conn, cfg: Config) -> None:
    key = st.session_state.setdefault("enrol_key", 0)
    st.subheader("Add or extend a student")
    roll = st.text_input("Roll number", key=f"roll_{key}").strip()
    name = st.text_input("Name", key=f"name_{key}").strip()
    files = st.file_uploader(
        "3-5 clear photos of this student only", type=IMAGE_TYPES,
        accept_multiple_files=True, key=f"enrol_files_{key}",
    )
    if st.button("Enrol", type="primary"):
        if not valid_roll(roll) or not files:
            st.error("Give a roll number (letters, digits, - or _) and at least one photo.")
        else:
            run_enrolment(conn, cfg, roll, name, files)
    for kind, message in st.session_state.pop("enrol_messages", []):
        getattr(st, kind)(message)
    st.subheader("Face gallery")
    summary = Gallery(conn, cfg).summary()
    if not summary:
        st.info("No students enrolled yet.")
        return
    st.dataframe(pd.DataFrame(summary), hide_index=True)
    log = pd.read_sql_query(
        "SELECT created_at, roll_no, action, by, embedding_id FROM update_log "
        "ORDER BY id DESC LIMIT 20", conn,
    )
    with st.expander("Recent gallery changes"):
        st.dataframe(log, hide_index=True)


def run_enrolment(conn, cfg: Config, roll: str, name: str, files) -> None:
    messages, photos = [], []
    for upload in files:
        data = upload.getvalue()
        try:
            photos.append((upload.name, decode_image(data)))
            keep_if_configured(cfg, data, upload.name)
        except ValueError as error:
            messages.append(("warning", f"{upload.name}: {error}"))
    existing = db.student_names(conn).get(roll)
    report = enrol_student(conn, get_engine(cfg), cfg, roll, name or existing or roll, photos)
    messages.append(("success", f"{roll}: stored {report.stored} enrolment embedding(s)."))
    messages.extend(("warning", w) for w in report.warnings)
    st.session_state["enrol_messages"] = messages
    st.session_state["enrol_key"] += 1  # clears the uploader, releasing the photos
    st.rerun()


# ------------------------------------------------------ Take Attendance tab
def attendance_tab(conn, cfg: Config) -> None:
    names = db.student_names(conn)
    if not names:
        st.info("Enrol at least one student first.")
        return
    key = st.session_state.setdefault("photo_key", 0)
    subject = st.text_input("Subject", key="subject").strip()
    date = st.date_input("Date", value=dt.date.today(), key="date")
    upload = st.file_uploader("Class photo", type=IMAGE_TYPES, key=f"photo_{key}")
    if subject and attendance.session_exists(conn, date.isoformat(), subject):
        st.warning("Attendance for this subject and date exists; confirming will replace it.")
    if st.button("Process photo", type="primary", disabled=upload is None or not subject):
        process_photo(conn, cfg, upload, subject, date.isoformat(), list(names))
    pending = st.session_state.get("pending")
    if pending:
        show_result(pending, names)


def process_photo(conn, cfg: Config, upload, subject: str, date: str, rolls: list[str]) -> None:
    data = upload.getvalue()
    try:
        image = decode_image(data)
    except ValueError as error:
        st.error(str(error))
        return
    keep_if_configured(cfg, data, upload.name)
    with st.spinner("Detecting and matching faces..."):
        result = analyse(image, get_engine(cfg), Gallery(conn, cfg).load(), rolls, cfg)
    st.session_state["pending"] = {
        "id": uuid.uuid4().hex,
        "subject": subject,
        "date": date,
        "result": result,
        "annotated": cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB),
        "crops": [face_crop(image, f) for f in result.detection.faces],
    }
    st.session_state.pop("saved", None)
    st.session_state["photo_key"] += 1  # discard the uploaded file
    st.rerun()


def show_result(pending: dict, names: dict[str, str]) -> None:
    result = pending["result"]
    st.markdown(f"**{pending['subject']}** on {pending['date']}: "
                f"{len(result.matches)} faces, {result.count(GREEN)} green, "
                f"{result.count(AMBER)} amber, {result.count(RED)} red, "
                f"{len(result.absent)} absent candidates ({result.seconds:.1f} s)")
    st.image(pending["annotated"])
    rows = [
        {
            "face #": m.face_no,
            "suggested name": label_for(m.roll_no, names) if m.roll_no else "unknown",
            "similarity": round(m.similarity, 3),
            "status": m.status,
            "note": ", ".join((m.reason,) + q.reasons),
        }
        for m, q in zip(result.matches, result.detection.qualities)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.info("Open the Review tab to check and confirm.")


# --------------------------------------------------------------- Review tab
def face_selector(pending: dict, match, names: dict[str, str]) -> str | None:
    """Dropdown for one face; returns a roll, UNKNOWN, or None if untouched."""
    placeholder = {
        GREEN: f"keep: {label_for(match.roll_no or '', names)}",
        AMBER: "-- choose --",
        RED: "-- unknown (leave) --",
    }[match.status]
    suggested = [match.roll_no] if match.status == AMBER and match.roll_no else []
    options = [None] + suggested + [r for r in names if r not in suggested] + [attendance.UNKNOWN]

    def describe(option: str | None) -> str:
        if option is None:
            return placeholder
        if option == attendance.UNKNOWN:
            return "unknown / not a student"
        mark = " (suggested)" if option in suggested else ""
        return label_for(option, names) + mark

    image_col, select_col = st.columns([1, 4])
    image_col.image(pending["crops"][match.face_no - 1], width=96)
    return select_col.selectbox(
        f"Face #{match.face_no} -> student  ({match.status}, {match.similarity:.2f})",
        options, format_func=describe, key=f"face_{pending['id']}_{match.face_no}",
    )


def claim_selectors(
    pending: dict, names: dict[str, str], candidates: list[str]
) -> dict[str, int | str | None]:
    result = pending["result"]
    st.subheader("Absent candidates")
    if not candidates:
        st.write("None.")
    options = [None] + [m.face_no for m in result.matches] + [attendance.NOT_VISIBLE]
    claims = {}
    for roll in candidates:
        claims[roll] = st.selectbox(
            f"{label_for(roll, names)} claims present", options,
            format_func=lambda o: "-- absent --" if o is None
            else "present, face not visible" if o == attendance.NOT_VISIBLE
            else f"Face #{o}",
            key=f"claim_{pending['id']}_{roll}",
        )
    return claims


def review_tab(conn, cfg: Config) -> None:
    for line in st.session_state.get("saved", []):
        st.success(line)
    pending = st.session_state.get("pending")
    if not pending:
        st.info("Nothing to review. Process a photo in Take Attendance.")
        return
    result = pending["result"]
    # Only students who existed when the photo was processed can be chosen.
    names = {r: n for r, n in db.student_names(conn).items() if r in result.rolls}
    st.image(pending["annotated"])
    st.subheader("Uncertain faces")
    choices = {
        m.face_no: face_selector(pending, m, names)
        for m in result.matches if m.status != GREEN
    }
    if not choices:
        st.write("No amber or red faces.")
    greens = [m for m in result.matches if m.status == GREEN]
    if greens:
        with st.expander("Fix a wrong green match"):
            choices.update({m.face_no: face_selector(pending, m, names) for m in greens})
    candidates = attendance.claim_candidates(result.absent, result.matches, choices)
    claims = claim_selectors(pending, names, candidates)
    outcome = attendance.resolve_review(result.rolls, result.matches, choices, claims)
    for error in outcome.errors:
        st.warning(error)
    present = sum(r.status == attendance.PRESENT for r in outcome.records)
    st.write(f"Will save: {present} present, {len(outcome.records) - present} absent. "
             f"{len(outcome.confirmed)} confirmed face(s) go to the gallery.")
    if st.button("Confirm", type="primary", disabled=bool(outcome.errors)):
        confirm(conn, cfg, pending, outcome, names)


def confirm(conn, cfg: Config, pending: dict, outcome, names: dict[str, str]) -> None:
    result = pending["result"]
    updates = attendance.confirm_session(
        conn, cfg, pending["date"], pending["subject"],
        result.detection, result.matches, outcome,
    )
    lines = [f"Attendance saved for {pending['subject']} on {pending['date']}."]
    for face_no, roll, update in updates:
        if update.added or (face_no, roll) in outcome.confirmed:
            extra = " (oldest/redundant entry evicted)" if update.evicted_id else ""
            lines.append(f"Face #{face_no} -> {label_for(roll, names)}: "
                         f"gallery {update.reason}{extra}.")
    st.session_state["saved"] = lines
    del st.session_state["pending"]  # drops the photo and embeddings from memory
    st.rerun()


# -------------------------------------------------------------- Reports tab
def reports_tab(conn) -> None:
    table = attendance.fetch_attendance(conn)
    if table.empty:
        st.info("No attendance saved yet.")
        return
    subject = st.selectbox("Subject filter", ["All"] + sorted(table["subject"].unique()))
    if subject != "All":
        table = table[table["subject"] == subject]
    st.subheader("Attendance")
    st.dataframe(table, hide_index=True)
    st.download_button("Export attendance CSV", attendance.to_csv_bytes(table),
                       "attendance.csv", "text/csv")
    summary = attendance.student_summary(table)
    st.subheader("Per-student attendance")
    st.dataframe(summary, hide_index=True)
    st.download_button("Export summary CSV", attendance.to_csv_bytes(summary),
                       "attendance_summary.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="SnapAttend", layout="wide")
    st.title("SnapAttend")
    cfg = load_config()
    try:
        get_engine(cfg)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    with db.open_db(cfg.path(cfg.db_path)) as conn:
        enrol, take, review, reports = st.tabs(
            ["Enrol", "Take Attendance", "Review", "Reports"]
        )
        with enrol:
            enrol_tab(conn, cfg)
        with take:
            attendance_tab(conn, cfg)
        with review:
            review_tab(conn, cfg)
        with reports:
            reports_tab(conn)


main()
