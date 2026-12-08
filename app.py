from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from bank_features import MACRO, explain, get_score

HERE = Path(__file__).parent

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown"]
MARITAL = ["married", "single", "divorced", "unknown"]
EDUCATION = ["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
             "professional.course", "university.degree", "unknown"]
YES_NO = ["no", "yes", "unknown"]
CONTACT = ["cellular", "telephone"]
MONTHS = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAYS = ["mon", "tue", "wed", "thu", "fri"]
POUTCOME = ["nonexistent", "failure", "success"]
COLUMNS = ["age", "job", "marital", "education", "default", "housing", "loan", "contact", "month",
           "day_of_week", "campaign", "pdays", "previous", "poutcome"] + MACRO

st.set_page_config(page_title = "Who to call next?", layout = "wide")


@st.cache_resource
def load_bundle():
    return joblib.load(HERE / "models" / "app_bundle.joblib")


@st.cache_data
def load_examples():
    return pd.read_csv(HERE / "data" / "demo_rows.csv")


bundle = load_bundle()
pipe = bundle["pipeline"]
reference = bundle["reference_scores"]
examples = load_examples()


def position_in_test_period(score):
    return np.searchsorted(reference, score) / len(reference)


def pick(options, value):
    return options.index(value) if value in options else 0


st.title("Who to call next?")
st.write(
    "Term-deposit campaign scoring for a Portuguese bank (UCI Bank Marketing data). "
    "The model was trained on the calls made before the last 20% of the campaign and never saw the calls it is "
    "tested on. The call duration is not used, because it is only known after the call."
)

with st.sidebar:
    st.header("Call budget")
    budget = st.slider("Share of clients we can call", 5, 50, 20, step = 5, format = "%d%%") / 100
    cutoff = np.quantile(reference, 1 - budget)
    st.caption(f"Clients whose score is in the top {int(budget * 100)}% of the test period are marked as 'call'.")
    st.header("Model")
    st.write(bundle["model_name"])
    st.write(f"Test PR-AUC: {bundle['metrics']['test_pr_auc']:.3f}")
    st.write(f"Test ROC-AUC: {bundle['metrics']['test_roc_auc']:.3f}")
    st.write(f"Lift in the top 10%: {bundle['metrics']['lift_at_10']:.2f}")

tab_one, tab_many = st.tabs(["One client", "Client list (CSV)"])

with tab_one:
    source = st.selectbox(
        "Start from",
        ["Enter a client by hand"] + [f"Test-period call, row {r}" for r in examples["test_row"]])
    if source.startswith("Test-period"):
        row_id = int(source.split()[-1])
        start = examples[examples["test_row"] == row_id].iloc[0]
        st.info("True answer of this call: " + ("subscribed" if start["y"] == 1 else "did not subscribe"))
    else:
        start = examples.iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Client")
        age = st.number_input("Age", 17, 98, int(start["age"]))
        job = st.selectbox("Job", JOBS, pick(JOBS, start["job"]))
        marital = st.selectbox("Marital status", MARITAL, pick(MARITAL, start["marital"]))
        education = st.selectbox("Education", EDUCATION, pick(EDUCATION, start["education"]))
        default = st.selectbox("Credit in default", YES_NO, pick(YES_NO, start["default"]))
        housing = st.selectbox("Housing loan", YES_NO, pick(YES_NO, start["housing"]))
        loan = st.selectbox("Personal loan", YES_NO, pick(YES_NO, start["loan"]))
    with c2:
        st.subheader("Campaign")
        contact = st.selectbox("Contact channel", CONTACT, pick(CONTACT, start["contact"]))
        month = st.selectbox("Month", MONTHS, pick(MONTHS, start["month"]))
        day_of_week = st.selectbox("Day of week", DAYS, pick(DAYS, start["day_of_week"]))
        campaign = st.number_input("Calls in this campaign so far", 1, 60, int(start["campaign"]))
        contacted_before = st.checkbox("Contacted in an earlier campaign", int(start["pdays"]) != 999)
        pdays = st.number_input("Days since that contact", 0, 998, 0 if int(start["pdays"]) == 999 else int(start["pdays"])) if contacted_before else 999
        previous = st.number_input("Contacts before this campaign", 0, 10, int(start["previous"]))
        poutcome = st.selectbox("Outcome of the earlier campaign", POUTCOME, pick(POUTCOME, start["poutcome"]))
    with c3:
        st.subheader("Economy at the time of the call")
        emp_var_rate = st.number_input("Employment variation rate", -4.0, 2.0, float(start["emp.var.rate"]), step = 0.1)
        cons_price_idx = st.number_input("Consumer price index", 91.0, 96.0, float(start["cons.price.idx"]), step = 0.1)
        cons_conf_idx = st.number_input("Consumer confidence index", -55.0, -20.0, float(start["cons.conf.idx"]), step = 0.1)
        euribor3m = st.number_input("Euribor 3 month rate", 0.0, 6.0, float(start["euribor3m"]), step = 0.05)
        nr_employed = st.number_input("Number of employees (thousands)", 4900.0, 5300.0, float(start["nr.employed"]), step = 1.0)

    client = pd.DataFrame([{
        "age": age, "job": job, "marital": marital, "education": education, "default": default,
        "housing": housing, "loan": loan, "contact": contact, "month": month, "day_of_week": day_of_week,
        "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
        "emp.var.rate": emp_var_rate, "cons.price.idx": cons_price_idx, "cons.conf.idx": cons_conf_idx,
        "euribor3m": euribor3m, "nr.employed": nr_employed}])[COLUMNS]

    if st.button("Score this client", type = "primary"):
        score = float(get_score(pipe, client)[0])
        position = position_in_test_period(score)
        m1, m2, m3 = st.columns(3)
        m1.metric("Model score", f"{score:.3f}")
        m2.metric("Higher than", f"{position * 100:.0f}% of test-period calls")
        m3.metric("Decision", "Call" if score >= cutoff else "Skip")
        st.caption("The score is the probability learned from the older calls (about 6% subscribed). "
                   "The test period has a much higher rate, so use the score to rank clients, "
                   "not as an exact chance of subscribing.")

        st.subheader("Why this score?")
        explanation = explain(pipe, client, bundle["background"])
        shap.plots.waterfall(explanation[0], max_display = 10, show = False)
        st.pyplot(plt.gcf())
        plt.close()
        st.caption("Bars to the right raise the score, bars to the left lower it (log-odds scale). "
                   "Grey numbers on the left are the client's values.")

with tab_many:
    st.write("Upload a CSV with these columns: " + ", ".join(COLUMNS))
    st.download_button("Download an example file", examples[COLUMNS].head(50).to_csv(index = False),
                       "example_clients.csv", "text/csv")
    uploaded = st.file_uploader("CSV file", type = "csv")
    if uploaded is not None:
        clients = pd.read_csv(uploaded)
        missing = [c for c in COLUMNS if c not in clients.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            scores = get_score(pipe, clients[COLUMNS])
            result = clients.copy()
            result["score"] = scores.round(4)
            result["decision"] = np.where(scores >= cutoff, "call", "skip")
            result = result.sort_values("score", ascending = False)
            st.write(f"{(result['decision'] == 'call').sum()} of {len(result)} clients are marked as 'call'.")
            st.dataframe(result)
            st.download_button("Download ranked list", result.to_csv(index = False), "ranked_clients.csv", "text/csv")
