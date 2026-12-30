"""WildLens demo (Streamlit). You don't need to explain this file: it only displays results.

Run it from the project folder (so .streamlit/config.toml, the theme, is found):

    streamlit run app/streamlit_app.py

Four pages: Analyse (one photo), Survey (many photos -> report), Ask the records (questions), Models & results.
The classifier is picked in the sidebar from runs/<model>/best.pt.
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
sys.path.insert(0, str(Path(__file__).resolve().parent))       # app folder (theme.py)
import cloud_setup  # noqa: E402
import config  # noqa: E402
import theme as ui  # noqa: E402
from helpers import common_name, load_image  # noqa: E402
from report import group_into_events, markdown_report, records_table  # noqa: E402

st.set_page_config(page_title="WildLens", page_icon=":material/center_focus_strong:", layout="wide")
ui.inject_css()

# ---------------------------------------------------------------- results of the PARAM Shavak run (21 Dec 2026)
# Used when the evaluation files are not on this computer. Files in runs/ win when they exist.
MODEL_NAMES = {"resnet50": "ResNet-50", "vit_small": "ViT-small", "efficientnet_b0": "EfficientNet-B0"}
SHAVAK_MODELS = pd.DataFrame([
    {"model": "vit_small", "accuracy": .879, "macro_f1": .874, "night_acc": .885, "infrared_acc": .799, "small_box_acc": .825, "sec_per_epoch": 101},
    {"model": "resnet50", "accuracy": .878, "macro_f1": .873, "night_acc": .874, "infrared_acc": .788, "small_box_acc": .807, "sec_per_epoch": 145},
    {"model": "efficientnet_b0", "accuracy": .877, "macro_f1": .871, "night_acc": .882, "infrared_acc": .796, "small_box_acc": .801, "sec_per_epoch": 103},
])
SHAVAK_CONDITIONS = [("Day", .880), ("Night", .874), ("Twilight", .860), ("Infrared", .788)]   # ResNet-50
SHAVAK_PIPELINE = {"det_recall": .961, "det_precision": .989, "count_exact": .76, "count_within1": .94, "count_mae": .36,
                   "top3": .962, "behaviour_f1": .52, "false_alarm": .027, "rag_r1": .90, "rag_r3": 1.0, "fact_check": .97}


def model_label(name):
    return MODEL_NAMES.get(name, name)


def model_table():
    """runs/model_comparison.csv (from compare_models.py) if present, else the Shavak numbers."""
    path = config.RUNS_DIR / "model_comparison.csv"
    if path.exists():
        return pd.read_csv(path), f"from {path.relative_to(config.PROJECT_DIR) if path.is_relative_to(config.PROJECT_DIR) else path}"
    return SHAVAK_MODELS.copy(), "PARAM Shavak run, 21 Dec 2026"


def checkpoints():
    """{model name: path} for every runs/<model>/best.pt."""
    return {p.parent.name: str(p) for p in sorted(config.RUNS_DIR.glob("*/best.pt"))}


@st.cache_resource(show_spinner="First start: downloading the trained models (1-2 minutes)...")
def prepare_files():
    return cloud_setup.prepare()


@st.cache_resource(show_spinner="Loading MegaDetector (the first run downloads about 280 MB)...")
def get_detector():
    from pipeline import load_models   # imported here so the Models page works without PyTorch
    detector = load_models()["detector"]
    cloud_setup.free_memory()
    return detector


# MegaDetector is big, so it is loaded once and shared by all three classifiers.
@st.cache_resource(show_spinner="Loading the classifier...", max_entries=1)
def get_models(checkpoint, priors, rag_index, llm):
    from pipeline import load_models
    models = load_models(checkpoint or None, priors or None, rag_index or None, llm or None, use_megadetector=False)
    models["detector"] = get_detector()
    cloud_setup.free_memory()
    return models


def load_models_or_stop():
    s = st.session_state
    try:
        return get_models(s.checkpoint, s.priors, s.rag_index, s.llm if s.use_llm else "")
    except Exception as e:   # noqa: BLE001  (show any setup problem in the page)
        st.error(f"Could not load the models: {e}")
        st.caption("Check the install steps in README.md (MegaDetector is installed with --no-deps).")
        st.stop()


def draw_boxes(image, record):
    image = image.copy()
    pen = ImageDraw.Draw(image)
    W, H = image.size
    try:
        font = ImageFont.load_default(size=max(14, W // 55))
    except TypeError:
        font = ImageFont.load_default()
    width = max(3, W // 300)
    for d in record["detections"]:
        x, y, w, h = d["box"]
        box = [x * W, y * H, (x + w) * W, (y + h) * H]
        colour = ui.BOX_COLOURS[d["category"]]
        pen.rectangle(box, outline=colour, width=width)
        label = (f"{common_name(d['species'])} {d['species_confidence']:.0%}"
                 if d["category"] == "animal" and "species_confidence" in d else f"{d['category']} {d['confidence']:.0%}")
        left, top, right, bottom = pen.textbbox((0, 0), label, font=font)
        pad = width + 2
        ty = box[1] - (bottom - top) - 2 * pad if box[1] > (bottom - top) + 2 * pad else box[1]
        pen.rectangle([box[0], ty, box[0] + (right - left) + 2 * pad, ty + (bottom - top) + 2 * pad], fill=colour)
        pen.text((box[0] + pad, ty + pad - top), label, fill="#0E2A18", font=font)
    return image


def threat_reason(record):
    flags = record["anomalies"]
    people = [f for f in flags if f["type"] in ("human_presence", "vehicle_presence")]
    if people:
        return people[0]["message"]
    if record["empty"]:
        return "Empty frame: filtered out"
    if flags:
        return f"{len(flags)} flag(s) to review"
    return "Normal sighting for this site"


# ---------------------------------------------------------------- sidebar: settings shared by every page
def sidebar():
    s = st.session_state
    with st.sidebar:
        ui.brand()
        st.caption("Camera-trap monitoring · CV + NLP")
        found = checkpoints()
        table, _ = model_table()
        acc = dict(zip(table["model"], table["accuracy"]))
        options = list(found) or ["(none)"]
        st.markdown('<div class="wl-label" style="margin-top:14px">Classifier</div>', unsafe_allow_html=True)
        if s.get("model_choice") not in options:
            s.model_choice = "resnet50" if "resnet50" in options else options[0]
        choice = st.radio("Classifier", options, label_visibility="collapsed", key="model_choice",
                          format_func=lambda m: f"{model_label(m)}   ·   {acc[m]:.3f}" if m in acc else model_label(m))
        if not found:
            st.warning("No runs/*/best.pt found. Copy the weights from PARAM Shavak (see README).")
        st.selectbox("Camera site", ["(none)"] + sites(), key="site_choice")
        st.text_input("Time (YYYY-MM-DD HH:MM:SS)", key="timestamp", placeholder="blank = read from the photo")
        if cloud_setup.ON_CLOUD:      # the free server has too little memory for the LLM
            s.use_llm = False
        else:
            st.toggle("Local LLM for summaries", key="use_llm", help="Off: RAG + template summaries (fast). On: Qwen rewrites them.")
        # the checkpoint path follows the radio button unless the user types another path
        if s.get("_last_choice") != choice:
            s.checkpoint = found.get(choice, os.environ.get("WILDLENS_CKPT", ""))
            s._last_choice = choice
        s.setdefault("priors", str(config.DATA_DIR / "priors.json"))
        s.setdefault("rag_index", str(config.DATA_DIR / "rag_index"))
        s.setdefault("llm", os.environ.get("WILDLENS_LLM", "Qwen/Qwen2.5-0.5B-Instruct"))
        if not cloud_setup.ON_CLOUD:  # visitors of the public app must not choose files on the server
            with st.expander("Advanced paths"):
                st.text_input("Classifier checkpoint", key="checkpoint")
                st.text_input("Priors", key="priors")
                st.text_input("RAG index", key="rag_index")
                st.text_input("LLM (Qwen/Qwen2.5-0.5B-Instruct on a laptop)", key="llm")
        st.caption(ui.PHOTO_CREDIT)


def sites():
    path = config.DATA_DIR / "priors.json"
    if not path.exists():
        return []
    try:
        return sorted(json.loads(path.read_text()).get("site_events", {}))
    except (ValueError, OSError):
        return []


def run_settings():
    s = st.session_state
    site = None if s.site_choice == "(none)" else s.site_choice
    return site, (s.timestamp or None)


def add_to_records(record):
    """Every analysed photo joins the records that Survey and Ask the records use.
    The same photo analysed again replaces its old record. A different photo with the same file name
    (cameras reuse names like PICT0001.JPG) is kept and renamed "PICT0001.JPG (2)"."""
    records = st.session_state.setdefault("records", [])
    for i, r in enumerate(records):
        if photo_key(r) == photo_key(record):
            record["image"] = r["image"]
            records[i] = record
            return
    names, name, n = {r["image"] for r in records}, record["image"], 2
    while record["image"] in names:
        record["image"] = f"{name} ({n})"
        n += 1
    records.append(record)


def photo_key(record):
    """What makes a photo unique: its content (photo_id), or name + site + time for records loaded from a file."""
    return record.get("photo_id") or (record["image"], record["site"], record["timestamp"])


# ---------------------------------------------------------------- page 1: one image
SAMPLES = json.loads((ui.ASSETS / "samples" / "samples.json").read_text())


def sample_gallery():
    """Real Snapshot Serengeti frames to try the pipeline without uploading anything."""
    st.subheader("Sample frames")
    st.caption("Snapshot Serengeti, season 1. Some may have been seen in training: upload your own frame for a fair test.")
    cols = st.columns(4, gap="medium")
    for i, (name, info) in enumerate(SAMPLES.items()):
        with cols[i % 4]:
            st.image(str(ui.ASSETS / "samples" / info["file"]), width="stretch")
            if st.button(f"Analyse the {name}", key=f"sample_{name}", width="stretch"):
                st.session_state.sample = name
                st.rerun()


def page_analyse():
    ui.hero("Camera-trap frame → ecological record", "Analyse an image",
            "Upload a frame or pick a sample. WildLens detects each animal, person and vehicle, identifies the "
            "species and flags what is unusual.", "hero_analyse.jpg", "60% 40%")
    upload = st.file_uploader("Camera-trap image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    site, timestamp = run_settings()
    if upload:
        st.session_state.pop("sample", None)
        data, name = upload.getvalue(), upload.name
    elif st.session_state.get("sample") in SAMPLES:
        info = SAMPLES[st.session_state.sample]
        data, name = (ui.ASSETS / "samples" / info["file"]).read_bytes(), info["name"]
        site, timestamp = site or info["site"], timestamp or info["timestamp"]
    else:
        ui.steps([("Detect", "MegaDetector v5 draws boxes: animal, person or vehicle. No box means an empty frame (~75% of photos)."),
                  ("Classify", "Each animal crop goes through the chosen CNN or ViT: species plus behaviour."),
                  ("Count", "Confident boxes per species give the count; boxes on the edge are marked partial."),
                  ("Anomalies", "Rules compare the sighting with site history: rare species, odd hours, people at night."),
                  ("Summary", "RAG finds field-guide passages; the summary cites them and keeps every number from the record.")])
        sample_gallery()
        return
    models = load_models_or_stop()
    key = hashlib.md5(data).hexdigest() + str((st.session_state.checkpoint, site, timestamp, st.session_state.use_llm))
    image = load_image(data)       # keeps the EXIF data, so process_image can read the photo's time
    if st.session_state.get("single_key") != key:
        from pipeline import process_image
        with st.spinner("Detect → classify → count → anomalies → summary..."):
            start = time.perf_counter()
            record = process_image(image, models, site=site, timestamp=timestamp, name=name)
            record["photo_id"] = hashlib.md5(data).hexdigest()
            st.session_state.single = (record, time.perf_counter() - start)
            st.session_state.single_key = key
            add_to_records(record)
            cloud_setup.free_memory()
    record, seconds = st.session_state.single
    show_record(image, record, seconds, models)
    st.divider()
    sample_gallery()


def show_record(image, record, seconds, models):
    n_animals = sum(o["count"] for o in record["observations"])
    model = model_label(Path(st.session_state.checkpoint).parent.name) if models["classifier"] else "no classifier"
    st.subheader(record["image"])
    ui.chips([("Detections", len(record["detections"])), ("Time", f"{seconds:.2f}s"), ("Model", model),
              ("Site", record["site"] or "-"), ("Summary", record.get("summary_mode", "template"))])
    ui.html('<div class="wl-chips" style="margin-top:-6px"><span class="wl-chip on">Added to Ask the records · '
            f'{len(st.session_state.get("records", []))} frame(s) so far</span></div>')
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(draw_boxes(image, record), width="stretch")
        ui.legend()
    with right:
        ui.threat_card(record["threat_level"], threat_reason(record))
        period = record["time_of_day"].capitalize() + (" · IR" if record["infrared"] else "")
        ui.stats([("Species", len(record["observations"]), True), ("Animals", n_animals, True),
                  ("Period", period, False), ("Image", record["image_quality"].capitalize(), False)])
        ui.summary_card(record["summary"], record.get("sources"), record.get("summary_mode", "template"))
        if record["observations"]:
            ui.table(["Species", "Count", "Behaviour", "Conf."],
                     [(o["common_name"], o["count"], ", ".join(o["behaviours"]) or "-",
                       f"{o['confidence']:.2f}" if o["confidence"] is not None else "-") for o in record["observations"]],
                     numeric=(1, 3))
        ui.flags(record["anomalies"])
        if models["classifier"] is None:
            st.warning("No classifier loaded, so animals are 'unclassified'.")
        with st.expander("Ecological record (JSON)"):
            st.json(record)
        a, b = st.columns(2)
        if a.button("Ask questions", type="primary", icon=":material/forum:", width="stretch"):
            st.switch_page(PAGES["ask"])
        b.download_button("Download record", json.dumps(record, indent=2), f"{Path(record['image']).stem}.json",
                          icon=":material/download:", width="stretch")


# ---------------------------------------------------------------- page 2: many images
def page_survey():
    ui.hero("Many frames → one monitoring report", "Survey",
            "Process a batch of frames or load records.jsonl. Bursts become capture events, so the same "
            "zebra is not counted three times.", "hero_survey.jpg", "50% 55%")
    source_photos, source_file = st.tabs(["Upload photos", "Load records.jsonl"])
    with source_photos:
        uploads = st.file_uploader("Camera-trap images", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                                   label_visibility="collapsed")
        if uploads and st.button(f"Process {len(uploads)} images", type="primary", icon=":material/play_arrow:"):
            from pipeline import process_image
            models = load_models_or_stop()
            site, timestamp = run_settings()
            bar = st.progress(0.0, text="Starting...")
            records = []
            for i, u in enumerate(uploads):
                record = process_image(load_image(u.getvalue()), models, site=site, timestamp=timestamp, name=u.name)
                record["photo_id"] = hashlib.md5(u.getvalue()).hexdigest()
                records.append(record)
                bar.progress((i + 1) / len(uploads), text=f"{i + 1} / {len(uploads)}  ·  {u.name}")
            bar.empty()
            cloud_setup.free_memory()
            for r in records:
                add_to_records(r)
    with source_file:
        file = st.file_uploader("records.jsonl", type=["jsonl"], label_visibility="collapsed", key="survey_jsonl")
        if file:
            st.session_state.records = [json.loads(line) for line in file.getvalue().decode().splitlines() if line.strip()]
    records = st.session_state.get("records")
    if not records:
        st.info("No records yet. Process some photos or load a records.jsonl file.", icon=":material/photo_library:")
        return
    survey_dashboard(records)


def survey_dashboard(records):
    events = group_into_events(records)
    individuals = Counter()
    for e in events:
        individuals.update(e["species"])
    n_empty = sum(r["empty"] for r in records)
    alerts = sum(f["severity"] == "alert" for e in events for f in e["anomalies"])
    ui.kpis([("Images", len(records), "processed", None),
             ("Empty", f"{n_empty / len(records):.0%}", f"{n_empty} filtered out", ui.MUTED),
             ("Capture events", len(events), "bursts grouped (60 s)", None),
             ("Species", len(individuals), f"{sum(individuals.values())} individuals", ui.GREEN),
             ("Alerts", alerts, "people, vehicles, rare species", ui.RED if alerts else ui.GREEN)])
    no_time = sum(not r["empty"] and not r["timestamp"] for r in records)
    if no_time:
        st.caption(f"{no_time} photo(s) have no time, so bursts among them could not be grouped and counts may be too high.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Individuals by species")
        if individuals:
            st.caption("Amber marks threatened species (IUCN Vulnerable or worse).")
            top = max(individuals.values())
            ui.bars([(common_name(sp), c, ui.AMBER if sp in config.THREATENED else ui.GREEN)
                     for sp, c in individuals.most_common(15)], top=top, fmt="{}")
        else:
            st.caption("No animals in these records.")
    with right:
        st.subheader("When animals were seen")
        periods = Counter(r["time_of_day"] for r in records if not r["empty"])
        if periods:
            data = pd.DataFrame({"period": list(periods), "images": list(periods.values())})
            chart = alt.Chart(data).mark_arc(innerRadius=60, stroke="#FFFFFF", strokeWidth=2).encode(
                theta="images:Q", color=alt.Color("period:N", legend=alt.Legend(orient="bottom", title=None),
                                                  scale=alt.Scale(domain=["day", "twilight", "night"],
                                                                  range=[ui.MIST, ui.SAGE, ui.FOREST])),
                tooltip=["period", "images"])
            st.altair_chart(chart.properties(height=260), width="stretch")
        st.subheader("Threat levels")
        levels = Counter(e["threat_level"] for e in events)
        ui.bars([(lvl.capitalize(), levels.get(lvl, 0), ui.THREAT_STYLE[lvl][0]) for lvl in ("high", "medium", "low", "none")],
                top=max(len(events), 1), fmt="{}")
    flagged = [(e, f) for e in events for f in e["anomalies"] if f["severity"] in ("alert", "warn")]
    if flagged:
        st.subheader(f"Flags to review ({len(flagged)})")
        ui.flags([{**f, "message": f"{e['site'] or 'no site'} · {e['start'] or 'no time'} · {f['message']}"}
                  for e, f in flagged[:20]])
    st.subheader("Records")
    st.dataframe(records_table(records), hide_index=True, width="stretch")
    report = markdown_report(records)
    with st.expander("Monitoring report (Markdown)"):
        st.markdown(report)
    a, b = st.columns(2)
    a.download_button("Records (JSONL)", "\n".join(json.dumps(r) for r in records), "records.jsonl",
                      icon=":material/download:", width="stretch")
    b.download_button("Report (Markdown)", report, "report.md", icon=":material/description:", width="stretch")


# ---------------------------------------------------------------- page 3: questions about the records
SUGGESTIONS = ["How many animals were seen?", "Were any people detected?",
               "List unusual sightings", "How many zebras were seen at night?"]
GUIDE_SUGGESTIONS = ["Why are lions vulnerable?", "What does a snare mean for elephants?",
                     "When are hyenas active?", "What should rangers do about people at night?"]


@st.cache_resource(show_spinner="Loading the field-guide index...")
def get_rag_index(path):
    import rag
    return rag.load_index(path)


def page_ask():
    ui.hero("NLP over the records and the field guide", "Ask the records",
            "Ask in plain English about the frames you analysed, or search the field guide behind the summaries.",
            "hero_ask.jpg", "50% 30%")
    tab_records, tab_guide = st.tabs(["Your photos", "Field guide (RAG search)"])
    with tab_records:
        ask_records()
    with tab_guide:
        ask_guide()


def ask_records():
    records = st.session_state.get("records")
    if not records:
        ui.html('<div class="wl-card">No photos yet. Analyse a photo (it is added here automatically), process a batch '
                'on Survey, or load a <code>records.jsonl</code> below.</div>')
        if st.button("Analyse a photo", icon=":material/center_focus_strong:", type="primary"):
            st.switch_page(PAGES["analyse"])
        file = st.file_uploader("records.jsonl (from run_folder.py)", type=["jsonl"], key="ask_jsonl")
        if file:
            for line in file.getvalue().decode().splitlines():
                if line.strip():
                    add_to_records(json.loads(line))
            st.rerun()
        return
    ui.chips([("Photos", len(records)), ("Sites", len({r["site"] for r in records if r["site"]})),
              ("Animals", sum(o["count"] for r in records for o in r["observations"]))])
    chat = st.session_state.setdefault("chat", [])
    cols = st.columns(2)
    picked = None
    for i, q in enumerate(SUGGESTIONS):
        if cols[i % 2].button(q, width="stretch", key=f"suggest_{i}", icon=":material/help:"):
            picked = q
    question = st.chat_input("Ask about species, counts, sites, times or people...") or picked
    if question:
        from question_answering import answer_question
        llm = load_models_or_stop()["llm"] if st.session_state.use_llm else None
        chat.append({"q": question, "result": answer_question(question, records, llm)})
    for turn in reversed(chat):
        with st.chat_message("user", avatar=":material/person:"):
            st.write(turn["q"])
        with st.chat_message("assistant", avatar=":material/pets:"):
            result = turn["result"]
            st.markdown(result["answer"])
            understood = {k: v for k, v in result["understood"].items() if v}
            if understood:
                ui.chips([(k, v if isinstance(v, (str, int, float)) else ", ".join(map(str, v))) for k, v in understood.items()])
            if result["evidence"]:
                with st.expander(f"Evidence ({len(result['evidence'])} photos)"):
                    for e in result["evidence"]:
                        st.markdown(f"- `{e['image']}` ({e['site']}, {e['timestamp']}): {e['summary']}")
    if chat and st.button("Clear conversation", icon=":material/delete:"):
        st.session_state.chat = []
        st.rerun()


def ask_guide():
    path = Path(st.session_state.rag_index)
    if not (path / "passages.json").exists():
        st.info("No field-guide index yet: copy data/rag_index from PARAM Shavak or run step5_build_rag_index.py.",
                icon=":material/menu_book:")
        return
    st.caption("Retrieval only: the passages most similar to your question (cosine similarity), "
               "the same search that grounds every summary.")
    cols = st.columns(2)
    picked = None
    for i, q in enumerate(GUIDE_SUGGESTIONS):
        if cols[i % 2].button(q, width="stretch", key=f"guide_{i}", icon=":material/menu_book:"):
            picked = q
    query = st.text_input("Search the field guide", placeholder="e.g. Why are wild dogs endangered?") or picked
    if query:
        import rag
        ui.passages(rag.search(get_rag_index(str(path)), query, k=3))


# ---------------------------------------------------------------- page 4: results
def page_models():
    p = SHAVAK_PIPELINE
    table, source = model_table()
    best = table.loc[table["accuracy"].idxmax()]
    ui.hero("PARAM Shavak · Serengeti seasons 1–6", "Model performance",
            "Species scores are validation scores: measured on cameras the model never trained on, but the best epoch was chosen on them too.", "hero_models.jpg", "50% 45%")
    ui.kpis([("Detection recall", f"{p['det_recall']:.1%}", "MegaDetector at 0.2", ui.FOREST),
             ("Detection precision", f"{p['det_precision']:.1%}", "empty-frame filter", ui.FOREST),
             ("Species accuracy", f"{best['accuracy']:.1%}", f"{model_label(best['model'])} · top-3 {p['top3']:.1%}", ui.FOREST),
             ("Count within ±1", f"{p['count_within1']:.0%}", f"exact {p['count_exact']:.0%} · MAE {p['count_mae']}", None),
             ("Anomaly false alarms", f"{p['false_alarm']:.1%}", "rules, test events held out", None),
             ("RAG recall@1", f"{p['rag_r1']:.2f}", f"@3 {p['rag_r3']:.2f} · question answering {p['fact_check']:.0%}", None)])

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Three classifiers, same crops")
        st.caption("15 epochs each on the same ~70k crops")
        cols = [c for c in ["accuracy", "macro_f1", "night_acc", "infrared_acc", "small_box_acc", "sec_per_epoch"] if c in table]
        heads = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "night_acc": "Night", "infrared_acc": "Infrared",
                 "small_box_acc": "Small", "sec_per_epoch": "s/epoch"}
        ui.table(["Model"] + [heads[c] for c in cols],
                 [[model_label(r["model"])] + [fmt(r[c]) for c in cols] for _, r in table.iterrows()],
                 numeric=tuple(range(1, len(cols) + 1)))
        long = table.melt(id_vars="model", value_vars=[c for c in cols if c != "sec_per_epoch"], var_name="metric")
        long["metric"] = long["metric"].map(heads)
        long["model"] = long["model"].map(model_label)
        chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("metric:N", title=None, sort=list(heads.values()), axis=alt.Axis(labelAngle=0)),
            xOffset="model:N",
            y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0.7, 0.9]), axis=alt.Axis(format=".2f")),
            y2=alt.datum(0.7),
            color=alt.Color("model:N", scale=alt.Scale(range=[ui.FOREST, ui.SAGE, ui.MIST]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["model", "metric", alt.Tooltip("value:Q", format=".3f")])
        st.altair_chart(chart.properties(height=280), width="stretch")
        st.caption(f"Source: {source}. The y-axis starts at 0.70 to show the small gaps.")
    with right:
        st.subheader("Accuracy by condition")
        st.caption("ResNet-50, validation set")
        ui.bars([(k, v, c) for (k, v), c in zip(SHAVAK_CONDITIONS, [ui.FOREST, ui.FOREST, ui.SAGE, ui.MIST])])
        html_note = ("<b>Reading it.</b> The three models tie: gaps of 0.1–0.3 points are within noise. ViT is ahead on "
                     "small, distant animals; EfficientNet matches the others with a fifth of ResNet-50's parameters. "
                     "Infrared is the weak spot for all three, which points to the data, not the architecture.")
        ui.html(f'<div class="wl-card" style="margin-top:10px;font-size:14px;line-height:1.6">{html_note}</div>')
        ui.kpis([("Behaviour F1", f"{p['behaviour_f1']:.2f}", "5 multi-label behaviours", None)])

    per_model = [d for d in sorted(config.RUNS_DIR.glob("*/eval_*")) if (d / "metrics.json").exists()]
    if per_model:
        st.subheader("Per-model details")
        tabs = st.tabs([f"{model_label(d.parent.name)} · {d.name.replace('eval_', '')}" for d in per_model])
        for tab, d in zip(tabs, per_model):
            with tab:
                a, b = st.columns(2, gap="large")
                if (d / "per_species.csv").exists():
                    per = pd.read_csv(d / "per_species.csv", index_col=0)
                    per = per[~per.index.isin(["accuracy", "macro avg", "weighted avg"])].reset_index(names="species")
                    chart = alt.Chart(per).mark_bar(cornerRadiusEnd=2, color=ui.SAGE).encode(
                        x=alt.X("f1-score:Q", title="F1", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("species:N", sort="-x", title=None), tooltip=["species", "precision", "recall", "f1-score"])
                    a.altair_chart(chart.properties(height=22 * len(per)), width="stretch")
                if (d / "confusion_matrix.png").exists():
                    b.image(str(d / "confusion_matrix.png"), caption="Confusion matrix", width="stretch")
    else:
        st.caption("Copy runs/ from PARAM Shavak to also see per-species F1 and confusion matrices here.")


def fmt(v):
    if isinstance(v, float) and v < 1.5:
        return f"{v:.3f}".lstrip("0")
    return "-" if pd.isna(v) else str(int(v)) if isinstance(v, float) else str(v)


# ---------------------------------------------------------------- navigation
PAGES = {
    "analyse": st.Page(page_analyse, title="Analyse", icon=":material/center_focus_strong:", default=True),
    "survey": st.Page(page_survey, title="Survey", icon=":material/photo_library:", url_path="survey"),
    "ask": st.Page(page_ask, title="Ask the records", icon=":material/forum:", url_path="ask"),
    "models": st.Page(page_models, title="Models & results", icon=":material/monitoring:", url_path="models"),
}
try:
    prepare_files()
except Exception as e:   # noqa: BLE001  (no internet: the pages that need nothing extra still work)
    st.warning(f"First-start setup did not finish: {e}")
sidebar()
page = st.navigation(list(PAGES.values()), position="top")
page.run()
ui.credit()
