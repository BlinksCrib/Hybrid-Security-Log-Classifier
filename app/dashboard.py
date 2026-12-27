"""Run with: python -m streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seclog.predict import MODEL_FILE, classify, load  # noqa: E402

MAX_LINES = 50_000
st.set_page_config(page_title="Security log classifier", layout="wide")
st.title("Security log classifier")
if not MODEL_FILE.exists():
    st.error("No trained model found. Run: python -m seclog.train")
    st.stop()
bundle = st.cache_resource(load)()
st.caption("Supports Apache access and error logs, Linux auth and audit logs, dnsmasq DNS logs and OpenVPN logs. "
           "Predictions are leads to investigate, not proof of an attack.")

upload = st.file_uploader("Log file")
if upload is None:
    st.stop()
lines = upload.getvalue().decode("utf-8", "replace").split("\n")
if len(lines) > MAX_LINES:
    st.warning(f"Only the first {MAX_LINES:,} of {len(lines):,} lines are analysed.")
with st.spinner("Classifying..."):
    table, bad = classify(lines[:MAX_LINES], bundle)
if bad:
    st.warning(f"{len(bad):,} lines are in an unrecognised format and were not classified.")
if table.empty:
    st.stop()

attacks = table[table.prediction != "normal"]
a, b, c = st.columns(3)
a.metric("Lines classified", f"{len(table):,}")
b.metric("Flagged as attack", f"{len(attacks):,}")
c.metric("Log types", table.log_type.nunique())

if attacks.empty:
    st.success("No lines were flagged.")
else:
    st.subheader("Flagged lines by class")
    st.bar_chart(attacks.prediction.value_counts(), horizontal=True)
    st.subheader("Top flagged sources")
    st.dataframe(attacks[attacks.actor != ""].groupby(["actor", "prediction"]).size()
                 .rename("lines").reset_index().sort_values("lines", ascending=False).head(20), hide_index=True)

st.subheader("Results")
choice = st.multiselect("Classes", sorted(table.prediction.unique()),
                        default=sorted(attacks.prediction.unique()) or ["normal"])
view = table[table.prediction.isin(choice)]
st.dataframe(view.head(2000), hide_index=True)
if len(view) > 2000:
    st.caption(f"Showing 2,000 of {len(view):,} rows. The download has every row.")
st.download_button("Download results (CSV)", table.to_csv(index=False), "classified_logs.csv", "text/csv")
