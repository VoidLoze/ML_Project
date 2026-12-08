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

st.set_page_config(page_title = "Call desk", layout = "wide", initial_sidebar_state = "collapsed")

# Visual layer: must use st.html, not st.markdown — otherwise Cloud can dump CSS as text.
st.html("""
<style>
  header[data-testid="stHeader"] { background: transparent; }
  .stApp {
    background:
      radial-gradient(900px 420px at 0% 0%, #1F3A2E 0%, transparent 55%),
      radial-gradient(700px 380px at 100% 10%, #3A2E14 0%, transparent 45%),
      #0E1512;
  }
  .block-container { padding-top: 1.2rem; max-width: 1200px; }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(26, 36, 32, 0.92);
    border: 1px solid #2C3C35 !important;
    border-radius: 18px;
  }
  .desk-title {
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em;
    color: #F4F7F5; margin: 0 0 0.25rem 0; line-height: 1.05;
  }
  .desk-sub { color: #A7B7AE; font-size: 1.02rem; max-width: 46rem; margin-bottom: 1rem; }
  .banner {
    border-radius: 18px; padding: 1.1rem 1.25rem; margin: 0.4rem 0 1rem 0;
    border: 1px solid transparent;
  }
  .banner.call { background: linear-gradient(90deg, #1F6B43, #163828); border-color: #2F9E68; }
  .banner.skip { background: linear-gradient(90deg, #6B2F1F, #382016); border-color: #C45C26; }
  .banner .kicker { text-transform: uppercase; letter-spacing: 0.12em; font-size: 0.75rem; opacity: 0.85; }
  .banner .big { font-size: 2.2rem; font-weight: 800; margin: 0.15rem 0; }
  .banner .meta { opacity: 0.92; }
  .step {
    display: inline-block; background: #F0B429; color: #142018;
    font-weight: 800; border-radius: 999px; padding: 0.15rem 0.65rem;
    font-size: 0.78rem; margin-right: 0.45rem;
  }
  .stButton > button {
    border-radius: 999px !important;
    font-weight: 800 !important;
    border: none !important;
  }
</style>
""")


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
demo_labels = {f"row {r}": r for r in examples["test_row"]}


def position_in_test_period(score):
    return np.searchsorted(reference, score) / len(reference)


def pick(options, value):
    return options.index(value) if value in options else 0


def load_start(label):
    if label == "Manual entry":
        return examples.iloc[0], None
    row_id = demo_labels[label]
    row = examples[examples["test_row"] == row_id].iloc[0]
    return row, ("subscribed" if int(row["y"]) == 1 else "did not subscribe")


if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

st.html("""
<div class="desk-title">Call desk</div>
<div class="desk-sub">
  Rank clients for a term-deposit campaign. Model trained on the first 80% of calls only.
  Duration is excluded on purpose.
</div>
""")

top_l, top_r = st.columns([2.2, 1], gap = "large")
with top_r:
    with st.container(border = True):
        st.markdown("**Operating rules**")
        budget_pct = st.select_slider(
            "Call budget",
            options = [5, 10, 15, 20, 25, 30, 40, 50],
            value = 20,
            format_func = lambda x: f"top {x}%",
        )
        cutoff = np.quantile(reference, 1 - budget_pct / 100)
        st.write(f"Model: **{bundle['model_name']}**")
        st.write(
            f"PR-AUC `{bundle['metrics']['test_pr_auc']:.3f}` · "
            f"ROC-AUC `{bundle['metrics']['test_roc_auc']:.3f}` · "
            f"Lift@10% `{bundle['metrics']['lift_at_10']:.2f}`"
        )

with top_l:
    result = st.session_state["last_result"]
    if result is None:
        with st.container(border = True):
            st.markdown("**No decision yet**")
            st.write("Pick a client below and press the yellow ranking button.")
    else:
        kind = "call" if result["decision"] == "Call" else "skip"
        st.html(f"""
        <div class="banner {kind}">
          <div class="kicker">Decision for current budget</div>
          <div class="big">{result["decision"].upper()}</div>
          <div class="meta">score {result["score"]:.3f} · higher than {result["position"] * 100:.0f}% of test-period calls</div>
        </div>
        """)

st.divider()
page = st.radio(
    "Mode",
    ["Rank one client", "Rank a CSV list"],
    horizontal = True,
    label_visibility = "collapsed",
)

if page == "Rank one client":
    st.html('<span class="step">STEP 1</span> <strong>Load a starting client</strong>')
    default_label = "row 41141" if "row 41141" in demo_labels else "Manual entry"
    labels = ["Manual entry"] + list(demo_labels.keys())
    choice = st.selectbox(
        "Start from",
        labels,
        index = labels.index(default_label),
        help = "Test-period rows were never used in training.",
    )
    start, truth = load_start(choice)
    if truth is not None:
        st.success(f"True answer for this test call: **{truth}**")

    st.html('<div style="height:0.6rem"></div><span class="step">STEP 2</span> <strong>Adjust features</strong>')
    form_key = choice.replace(" ", "_")
    with st.container(border = True):
        person, camp, econ = st.tabs(["Person", "Campaign history", "Economy"])
        with person:
            a1, a2, a3 = st.columns(3)
            with a1:
                age = st.number_input("Age", 17, 98, int(start["age"]), key = f"age_{form_key}")
                job = st.selectbox("Job", JOBS, pick(JOBS, start["job"]), key = f"job_{form_key}")
            with a2:
                marital = st.selectbox("Marital status", MARITAL, pick(MARITAL, start["marital"]), key = f"marital_{form_key}")
                education = st.selectbox("Education", EDUCATION, pick(EDUCATION, start["education"]), key = f"edu_{form_key}")
            with a3:
                default = st.selectbox("Credit in default", YES_NO, pick(YES_NO, start["default"]), key = f"default_{form_key}")
                housing = st.selectbox("Housing loan", YES_NO, pick(YES_NO, start["housing"]), key = f"housing_{form_key}")
                loan = st.selectbox("Personal loan", YES_NO, pick(YES_NO, start["loan"]), key = f"loan_{form_key}")

        with camp:
            b1, b2, b3 = st.columns(3)
            with b1:
                contact = st.selectbox("Contact channel", CONTACT, pick(CONTACT, start["contact"]), key = f"contact_{form_key}")
                month = st.selectbox("Month", MONTHS, pick(MONTHS, start["month"]), key = f"month_{form_key}")
                day_of_week = st.selectbox("Day of week", DAYS, pick(DAYS, start["day_of_week"]), key = f"dow_{form_key}")
            with b2:
                campaign = st.number_input("Calls in this campaign so far", 1, 60, int(start["campaign"]), key = f"campaign_{form_key}")
                contacted_before = st.toggle(
                    "Contacted in an earlier campaign",
                    value = int(start["pdays"]) != 999,
                    key = f"prevflag_{form_key}",
                )
                if contacted_before:
                    pdays = st.number_input(
                        "Days since that contact", 0, 998,
                        0 if int(start["pdays"]) == 999 else int(start["pdays"]),
                        key = f"pdays_{form_key}")
                else:
                    pdays = 999
            with b3:
                previous = st.number_input("Contacts before this campaign", 0, 10, int(start["previous"]), key = f"previous_{form_key}")
                poutcome = st.selectbox(
                    "Outcome of the earlier campaign", POUTCOME, pick(POUTCOME, start["poutcome"]),
                    key = f"poutcome_{form_key}")

        with econ:
            e1, e2, e3, e4, e5 = st.columns(5)
            emp_var_rate = e1.number_input("Emp. var. rate", -4.0, 2.0, float(start["emp.var.rate"]), step = 0.1, key = f"evr_{form_key}")
            cons_price_idx = e2.number_input("CPI", 91.0, 96.0, float(start["cons.price.idx"]), step = 0.1, key = f"cpi_{form_key}")
            cons_conf_idx = e3.number_input("Conf. idx", -55.0, -20.0, float(start["cons.conf.idx"]), step = 0.1, key = f"cci_{form_key}")
            euribor3m = e4.number_input("Euribor 3m", 0.0, 6.0, float(start["euribor3m"]), step = 0.05, key = f"eur_{form_key}")
            nr_employed = e5.number_input("Nr employed", 4900.0, 5300.0, float(start["nr.employed"]), step = 1.0, key = f"nr_{form_key}")

    st.html('<div style="height:0.6rem"></div><span class="step">STEP 3</span> <strong>Rank</strong>')
    go = st.button("Rank this client now", type = "primary", use_container_width = True)

    if go:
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
        }
        st.rerun()

    if st.session_state["last_result"] is not None:
        st.divider()
        st.markdown("### Why this score?")
        st.caption("Bars to the right raise the score, bars to the left lower it (log-odds).")
        # SHAP defaults to dark tick/label text — force light ink for the dark page.
        with plt.rc_context({
            "text.color": "#E7EEE9",
            "axes.labelcolor": "#E7EEE9",
            "xtick.color": "#E7EEE9",
            "ytick.color": "#E7EEE9",
        }):
            shap.plots.waterfall(
                st.session_state["last_result"]["explanation"][0],
                max_display = 10,
                show = False,
            )
            fig = plt.gcf()
            ax = plt.gca()
            fig.patch.set_facecolor("#0E1512")
            ax.set_facecolor("#0E1512")
            for artist in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
                artist.set_color("#E7EEE9")
            st.pyplot(fig, clear_figure = True)
            plt.close()
        st.caption("Score reflects the older 6% subscription rate — use it for ranking, not as an exact probability.")

else:
    st.html('<span class="step">BATCH</span> <strong>Upload a client list</strong>')
    st.write("Required columns: `" + "`, `".join(COLUMNS) + "`")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download example CSV",
            examples[COLUMNS].head(50).to_csv(index = False),
            "example_clients.csv",
            "text/csv",
            use_container_width = True,
        )
    with d2:
        uploaded = st.file_uploader("CSV", type = "csv")

    if uploaded is not None:
        clients = pd.read_csv(uploaded)
        missing = [c for c in COLUMNS if c not in clients.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            scores = get_score(pipe, clients[COLUMNS])
            out = clients.copy()
            out["score"] = scores.round(4)
            out["decision"] = np.where(scores >= cutoff, "call", "skip")
            out = out.sort_values("score", ascending = False)
            n_call = int((out["decision"] == "call").sum())
            st.html(f"""
            <div class="banner call">
              <div class="kicker">Batch result at top {budget_pct}%</div>
              <div class="big">{n_call} / {len(out)} CALL</div>
            </div>
            """)
            st.dataframe(out, use_container_width = True, hide_index = True)
            st.download_button(
                "Download ranked list",
                out.to_csv(index = False),
                "ranked_clients.csv",
                "text/csv",
                use_container_width = True,
            )
