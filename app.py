from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from constellation_recognizer import IMAGES_DIR, load_templates, recognize_constellation

st.set_page_config(page_title="Constellation Recognizer", layout="wide")
st.title("Constellation Recognizer")

templates = load_templates()
samples = {p.stem: p for p in sorted(IMAGES_DIR.glob("*.jpg"))}

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Image source", ["Sample test image", "Upload an image"])
    sample_name = st.selectbox("Select constellation", list(samples)) if mode == "Sample test image" and samples else None
    uploaded = st.file_uploader("Upload night-sky image", type=["jpg", "jpeg", "png", "bmp"]) if mode != "Sample test image" else None

    algo = st.selectbox("Algorithm", ["Multi-Star Similarity", "3-Star Interior Angles"])
    method = "multistar" if algo == "Multi-Star Similarity" else "triangle"
    threshold = st.slider("Brightness threshold", 20, 220, 80, 5)
    tol_frac = st.slider("Tolerance", 0.015, 0.080, 0.035, 0.005, format="%.3f") if method == "multistar" else 0.035
    rot = st.selectbox("Test rotation", [0, 45, 90, 180], index=0)


def rotate_img(img, angle):
    if angle == 0:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    nw = int(h * abs(m[0, 1]) + w * abs(m[0, 0]))
    nh = int(h * abs(m[0, 0]) + w * abs(m[0, 1]))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh))


img, name = None, ""
if sample_name:
    p = Path(samples[sample_name])
    img, name = cv2.imread(str(p)), p.name
elif uploaded is not None:
    img = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
    name = uploaded.name

if img is None:
    st.info("Choose a sample image or upload one from the sidebar.")
    st.stop()

img = rotate_img(img, rot)
res, overlay, mask, _ = recognize_constellation(img, method=method, threshold=threshold, tol_frac=tol_frac, templates=templates)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Prediction", res["predicted"])
c2.metric("Confidence", f"{res['confidence']:.1%}")
c3.metric("Matched Stars", f"{res['matched_count']} / {res['total_stars']}")
c4.metric("Detected Stars", str(res["num_stars"]))

if res["predicted"] == "Unknown":
    st.warning(f"{res['message']} Best candidate: {res['best_candidate']}.")
else:
    st.success(f"{name} -> {res['predicted']} ({res['message']})")

left, right = st.columns(2)
left.subheader("Detected Overlay")
left.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
right.subheader(f"Binary Mask (>= {threshold})")
right.image(mask, clamp=True, use_container_width=True)

if res["triangle_angles"] is not None:
    angs = ", ".join(f"{a:.2f}°" for a in res["triangle_angles"])
    st.write(f"**Top-3 interior angles:** {angs} (sum = {sum(res['triangle_angles']):.2f}°)")

st.subheader("All Scores")
st.dataframe([{"Constellation": k, **v} for k, v in res["scores"].items()], use_container_width=True)
