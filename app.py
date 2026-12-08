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
BUDGET_CHOICES = [5, 10, 15, 20, 25, 30, 40, 50]

st.set_page_config(page_title = "Call desk · Pocket", layout = "wide", initial_sidebar_state = "expanded")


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
demo_labels = [f"row {r}" for r in examples["test_row"]]


def position_in_test_period(score):
    return np.searchsorted(reference, score) / len(reference)


def pick(options, value):
    return options.index(value) if value in options else 0


def row_from_label(label):
    row_id = int(label.split()[-1])
    return examples[examples["test_row"] == row_id].iloc[0]


if "last_result" not in st.session_state:
    st.session_state["last_result"] = None


with st.sidebar:
    st.markdown("## Call desk")
    st.caption("Pocket · term-deposit ranking")
    budget_pct = st.radio(
        "How many clients can we call?",
        BUDGET_CHOICES,
        index = BUDGET_CHOICES.index(20),
        format_func = lambda x: f"{x}%",
        horizontal = True,
    )
    budget = budget_pct / 100
    cutoff = np.quantile(reference, 1 - budget)
    st.caption(f"Decision rule: call only if the score is in the top {budget_pct}% of the test period.")

    with st.expander("Model card", expanded = True):
        st.write(f"**{bundle['model_name']}**")
        st.write(f"PR-AUC `{bundle['metrics']['test_pr_auc']:.3f}`")
        st.write(f"ROC-AUC `{bundle['metrics']['test_roc_auc']:.3f}`")
        st.write(f"Lift@10% `{bundle['metrics']['lift_at_10']:.2f}`")

    if st.session_state["last_result"] is not None:
        last = st.session_state["last_result"]
        st.divider()
        st.markdown("### Last decision")
        st.markdown(f"# {last['decision']}")
        st.write(f"Score `{last['score']:.3f}` · higher than `{last['position'] * 100:.0f}%`")


st.markdown("# Who should the bank call?")
st.write(
    "Score one client or a whole list. The model was trained on earlier calls only "
    "(first 80% of the campaign). The call duration is never used."
)

mode = st.radio(
    "Workspace",
    ["Single client", "Batch CSV"],
    horizontal = True,
    label_visibility = "collapsed",
)

if mode == "Single client":
    left, right = st.columns([1.15, 0.85], gap = "large")

    with left:
        st.subheader("1. Choose a starting point")
        origin = st.segmented_control(
            "Input mode",
            options = ["Type by hand", "Use a test-period call"],
            default = "Use a test-period call",
        )
        if origin is None:
            origin = "Use a test-period call"

        if origin == "Use a test-period call":
            demo_choice = st.selectbox("Test-period example", demo_labels,
                                       index = demo_labels.index("row 41141") if "row 41141" in demo_labels else 0)
            start = row_from_label(demo_choice)
            truth = "subscribed" if int(start["y"]) == 1 else "did not subscribe"
            st.success(f"True answer for this call: **{truth}**")
        else:
            start = examples.iloc[0]
            st.info("All fields below start from a blank-ish default profile. Change what you need.")

        st.subheader("2. Edit the profile")
        form_key = "hand" if origin == "Type by hand" else demo_choice.replace(" ", "_")
        with st.form("client_form", border = True):
            profile, campaign_box = st.columns(2)

            with profile:
                st.markdown("**Person**")
                age = st.number_input("Age", 17, 98, int(start["age"]), key = f"age_{form_key}")
                job = st.selectbox("Job", JOBS, pick(JOBS, start["job"]), key = f"job_{form_key}")
                marital = st.selectbox("Marital status", MARITAL, pick(MARITAL, start["marital"]), key = f"marital_{form_key}")
                education = st.selectbox("Education", EDUCATION, pick(EDUCATION, start["education"]), key = f"edu_{form_key}")
                default = st.selectbox("Credit in default", YES_NO, pick(YES_NO, start["default"]), key = f"default_{form_key}")
                housing = st.selectbox("Housing loan", YES_NO, pick(YES_NO, start["housing"]), key = f"housing_{form_key}")
                loan = st.selectbox("Personal loan", YES_NO, pick(YES_NO, start["loan"]), key = f"loan_{form_key}")

            with campaign_box:
                st.markdown("**Campaign**")
                contact = st.selectbox("Contact channel", CONTACT, pick(CONTACT, start["contact"]), key = f"contact_{form_key}")
                month = st.selectbox("Month", MONTHS, pick(MONTHS, start["month"]), key = f"month_{form_key}")
                day_of_week = st.selectbox("Day of week", DAYS, pick(DAYS, start["day_of_week"]), key = f"dow_{form_key}")
                campaign = st.number_input("Calls in this campaign so far", 1, 60, int(start["campaign"]), key = f"campaign_{form_key}")
                contacted_before = st.checkbox(
                    "Contacted in an earlier campaign", int(start["pdays"]) != 999, key = f"prevflag_{form_key}")
                if contacted_before:
                    pdays = st.number_input(
                        "Days since that contact", 0, 998,
                        0 if int(start["pdays"]) == 999 else int(start["pdays"]),
                        key = f"pdays_{form_key}")
                else:
                    pdays = 999
                previous = st.number_input("Contacts before this campaign", 0, 10, int(start["previous"]), key = f"previous_{form_key}")
                poutcome = st.selectbox(
                    "Outcome of the earlier campaign", POUTCOME, pick(POUTCOME, start["poutcome"]),
                    key = f"poutcome_{form_key}")

            st.markdown("**Economy at the time of the call**")
            e1, e2, e3 = st.columns(3)
            with e1:
                emp_var_rate = st.number_input(
                    "Employment variation rate", -4.0, 2.0, float(start["emp.var.rate"]), step = 0.1,
                    key = f"evr_{form_key}")
                cons_price_idx = st.number_input(
                    "Consumer price index", 91.0, 96.0, float(start["cons.price.idx"]), step = 0.1,
                    key = f"cpi_{form_key}")
            with e2:
                cons_conf_idx = st.number_input(
                    "Consumer confidence index", -55.0, -20.0, float(start["cons.conf.idx"]), step = 0.1,
                    key = f"cci_{form_key}")
                euribor3m = st.number_input(
                    "Euribor 3 month rate", 0.0, 6.0, float(start["euribor3m"]), step = 0.05,
                    key = f"eur_{form_key}")
            with e3:
                nr_employed = st.number_input(
                    "Number of employees (thousands)", 4900.0, 5300.0, float(start["nr.employed"]), step = 1.0,
                    key = f"nr_{form_key}")

            submitted = st.form_submit_button("Rank this client", use_container_width = True)

        if submitted:
            client = pd.DataFrame([{
                "age": age, "job": job, "marital": marital, "education": education, "default": default,
                "housing": housing, "loan": loan, "contact": contact, "month": month, "day_of_week": day_of_week,
                "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
                "emp.var.rate": emp_var_rate, "cons.price.idx": cons_price_idx, "cons.conf.idx": cons_conf_idx,
                "euribor3m": euribor3m, "nr.employed": nr_employed}])[COLUMNS]
            score = float(get_score(pipe, client)[0])
            position = position_in_test_period(score)
            decision = "Call" if score >= cutoff else "Skip"
            explanation = explain(pipe, client, bundle["background"])
            st.session_state["last_result"] = {
                "score": score,
                "position": position,
                "decision": decision,
                "explanation": explanation,
                "client": client,
            }
            st.rerun()

    with right:
        st.subheader("3. Result")
        result = st.session_state["last_result"]
        if result is None:
            st.warning("Fill the form on the left and press **Rank this client**.")
        else:
            st.markdown(f"## Decision: {result['decision']}")
            a, b = st.columns(2)
            a.metric("Model score", f"{result['score']:.3f}")
            b.metric("Beat this share of test calls", f"{result['position'] * 100:.0f}%")
            st.caption(
                "The score comes from older calls (about 6% subscribed). "
                "Use it to rank clients, not as an exact chance of subscribing."
            )
            st.markdown("#### Why this score?")
            shap.plots.waterfall(result["explanation"][0], max_display = 10, show = False)
            st.pyplot(plt.gcf(), clear_figure = True)
            plt.close()
            st.caption("Bars to the right raise the score, bars to the left lower it (log-odds scale).")

else:
    st.subheader("Score a CSV list")
    st.write("Needed columns: " + ", ".join(COLUMNS))
    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button(
            "Get example CSV",
            examples[COLUMNS].head(50).to_csv(index = False),
            "example_clients.csv",
            "text/csv",
            use_container_width = True,
        )
    with c2:
        uploaded = st.file_uploader("Drop CSV here", type = "csv", label_visibility = "collapsed")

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
            n_call = int((result["decision"] == "call").sum())
            st.markdown(f"### {n_call} of {len(result)} marked **call** at a {budget_pct}% budget")
            st.dataframe(result, use_container_width = True, hide_index = True)
            st.download_button(
                "Download ranked list",
                result.to_csv(index = False),
                "ranked_clients.csv",
                "text/csv",
                use_container_width = True,
            )
