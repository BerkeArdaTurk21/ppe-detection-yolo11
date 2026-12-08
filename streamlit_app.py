"""Streamlit app: construction PPE detection with a fine-tuned YOLO11n model (best.pt)."""
import io
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import ultralytics
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "best.pt"          # fine-tuned weights, not the original yolo11n.pt
RESULTS = ROOT / "results"
SAMPLES = ROOT / "test_images"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

st.set_page_config(page_title="PPE Detection · YOLO11n", page_icon="🦺", layout="wide")


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


@st.cache_data
def load_metrics():
    path = RESULTS / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def to_png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


st.title("Construction PPE Detection")
st.write("YOLO11n pretrained on COCO and fine-tuned on the Ultralytics Construction-PPE dataset (12 classes). "
         "Upload a construction-site photo to detect helmets, vests, gloves, boots, goggles, people, forklifts "
         "and missing protective equipment.")

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Boxes with a lower confidence score are hidden.")
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, 0.5, 0.05,
                    help="Overlapping boxes of the same class above this IoU are merged. "
                         "0.5 is the Ultralytics default for prediction (used in the notebook).")
    st.caption(f"Model file: `models/{MODEL_PATH.name}`")

tab_detect, tab_results, tab_about = st.tabs(["Detect", "Model results", "About"])

with tab_detect:
    uploaded = st.file_uploader("Upload an image (JPG, JPEG, PNG, BMP, WEBP)",
                                type=["jpg", "jpeg", "png", "bmp", "webp"])
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in IMG_EXT) if SAMPLES.exists() else []
    sample = None
    if uploaded is None and samples:
        sample = st.selectbox("…or pick one of the unseen test images",
                              ["(none)"] + [p.name for p in samples])

    image, source_name = None, None
    if uploaded is not None:
        image, source_name = Image.open(uploaded).convert("RGB"), uploaded.name
    elif sample and sample != "(none)":
        image, source_name = Image.open(SAMPLES / sample).convert("RGB"), sample

    if image is not None:
        start = time.perf_counter()
        result = load_model().predict(image, imgsz=640, conf=conf, iou=iou, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000
        annotated = Image.fromarray(result.plot()[..., ::-1])   # plot() returns BGR

        col_original, col_detected = st.columns(2)
        col_original.subheader("Original image")
        col_original.image(image, width="stretch")
        col_detected.subheader("Detected objects")
        col_detected.image(annotated, width="stretch")

        boxes = result.boxes
        names = result.names
        detections = pd.DataFrame({
            "class": [names[int(c)] for c in boxes.cls.tolist()],
            "confidence": [round(float(s), 3) for s in boxes.conf.tolist()],
            "x1": [round(v[0]) for v in boxes.xyxy.tolist()],
            "y1": [round(v[1]) for v in boxes.xyxy.tolist()],
            "x2": [round(v[2]) for v in boxes.xyxy.tolist()],
            "y2": [round(v[3]) for v in boxes.xyxy.tolist()],
        }).sort_values("confidence", ascending=False, ignore_index=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Total detected objects", len(detections))
        m2.metric("Classes found", detections["class"].nunique())
        m3.metric("Inference time", f"{elapsed_ms:.0f} ms")

        missing = detections[detections["class"].str.startswith("no_")]
        if len(missing):
            counts = ", ".join(f"{n} × {c}" for c, n in missing["class"].value_counts().items())
            st.warning(f"Possible PPE violations: {counts}")

        if len(detections):
            col_table, col_counts = st.columns([3, 2])
            col_table.write("**Detections: labels and confidence scores**")
            col_table.dataframe(detections, width="stretch", hide_index=True)
            col_counts.write("**Objects per class**")
            col_counts.bar_chart(detections["class"].value_counts())
        else:
            st.info("No objects found above the confidence threshold. Try lowering it in the sidebar.")

        stem = Path(source_name).stem
        d1, d2 = st.columns(2)
        d1.download_button("Download result image (PNG)", to_png_bytes(annotated),
                           file_name=f"{stem}_detections.png", mime="image/png", type="primary")
        d2.download_button("Download detections (CSV)", detections.to_csv(index=False).encode(),
                           file_name=f"{stem}_detections.csv", mime="text/csv")

with tab_results:
    metrics = load_metrics()
    if metrics is None:
        st.info("results/metrics.json not found.")
    else:
        test = metrics["test"]
        st.subheader("Fine-tuned model on the held-out test set")
        st.caption(f"Test set: {metrics['dataset']['test_source']}; "
                   "never used for training or model selection.")
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1"),
                                            ("mAP@0.5", "mAP50"), ("mAP@0.5:0.95", "mAP50_95")]):
            col.metric(label, f"{test[key]:.3f}")
        per_class = RESULTS / "per_class_metrics_test.csv"
        if per_class.exists():
            st.write("**Per-class results (test set)**")
            st.dataframe(pd.read_csv(per_class).round(3), width="stretch", hide_index=True)
        comparison = RESULTS / "comparison_pretrained_vs_finetuned.csv"
        if comparison.exists():
            st.write("**Pretrained YOLO11n vs fine-tuned best.pt (same test images)**")
            st.dataframe(pd.read_csv(comparison, header=[0, 1], index_col=0).round(3), width="stretch")
        timing = RESULTS / "inference_time.csv"
        if timing.exists():
            st.write("**Inference time per image (ms)**")
            st.dataframe(pd.read_csv(timing, index_col=0), width="stretch")
        for name, caption in [("training_curves.png", "Training and validation losses and metrics"),
                              ("comparison_pretrained_vs_finetuned.jpg",
                               "Ground truth vs pretrained vs fine-tuned (test images)"),
                              ("finetuned_test_predictions.jpg", "Fine-tuned model on 12 unseen test images")]:
            if (RESULTS / name).exists():
                st.image(str(RESULTS / name), caption=caption, width="stretch")

with tab_about:
    st.subheader("Model")
    st.write("Starting checkpoint: **YOLO11n** (`yolo11n.pt`, Ultralytics, pretrained on COCO with 80 classes). "
             "It was fine-tuned for 30 epochs at 640×640, batch 16, on an NVIDIA RTX 4060 laptop GPU (5.3 minutes). The app loads the "
             "fine-tuned **best.pt** (the epoch with the best validation fitness).")
    st.subheader("Dataset")
    st.write("Ultralytics Construction-PPE dataset, Ultralytics team, November 2026, licensed under "
             "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — "
             "[documentation](https://docs.ultralytics.com/datasets/detect/construction-ppe/). "
             "Classes: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, "
             "forklift, no_vest.")
    st.subheader("Software")
    st.write("Ultralytics (AGPL-3.0), PyTorch, Streamlit, Pillow, pandas. "
             "Source code: [github.com/BerkeArdaTurk21/ppe-detection-yolo11]"
             "(https://github.com/BerkeArdaTurk21/ppe-detection-yolo11).")
    st.caption(f"Running with PyTorch {torch.__version__}, Ultralytics {ultralytics.__version__}, "
               f"Streamlit {st.__version__}.")
    st.caption("Academic project for the Deep Learning lab at Vizja University. Detections can be wrong; "
               "this is not a certified safety system.")
