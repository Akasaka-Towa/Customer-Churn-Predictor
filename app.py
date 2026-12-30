import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn predictor", layout="wide")

@st.cache_resource
def load():
    return joblib.load("churn_model.joblib")

b = load()
pipe, sample = b["pipe"], b["sample"]
st.title("Which customers are about to leave?")
thr = st.sidebar.slider("Alert threshold", 0.05, 0.95, round(b["threshold"], 2), 0.01)
one, batch, report = st.tabs(["Check a customer", "Score a file", "Model report"])

with one:
    row = {}
    cols = st.columns(3)
    for i, c in enumerate(sample.columns):
        with cols[i % 3]:
            if c in ("tenure", "MonthlyCharges", "TotalCharges"):
                top = float(sample[c].max())
                row[c] = st.number_input(c, 0.0, top * 1.5, float(sample[c].median()))
            else:
                row[c] = st.selectbox(c, sorted(sample[c].unique()))
    risk = float(pipe.predict_proba(pd.DataFrame([row]))[0, 1])
    st.metric("Churn risk", f"{risk:.0%}")
    st.progress(risk)
    if risk >= thr:
        st.error("High risk. Contact this customer with a retention offer.")
    else:
        st.success("Below the alert threshold. No action needed.")

with batch:
    st.download_button("Download a sample CSV", sample.head(50).to_csv(index=False), "sample.csv")
    f = st.file_uploader("Upload customer CSV", type="csv")
    if f:
        d = pd.read_csv(f)
        missing = set(sample.columns) - set(d.columns)
        if missing:
            st.error(f"Add these columns and upload again: {', '.join(sorted(missing))}")
        else:
            X = d[sample.columns].copy()
            X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
            d["churn_risk"] = pipe.predict_proba(X)[:, 1]
            d["alert"] = d["churn_risk"] >= thr
            st.write(f"{d.alert.sum()} of {len(d)} customers flagged")
            d = d.sort_values("churn_risk", ascending=False)
            st.dataframe(d)
            st.download_button("Download predictions", d.to_csv(index=False), "predictions.csv")

with report:
    st.write(f"Model in use: {b['name']}. Test results at threshold {b['threshold']:.2f}:")
    for col, (k, v) in zip(st.columns(4), b["metrics"].items()):
        col.metric(k, f"{v:.3f}")
    st.dataframe(b["board"], hide_index=True)
    st.subheader("What drives churn")
    st.bar_chart(b["importance"].sort_values(ascending=False), sort=False)
