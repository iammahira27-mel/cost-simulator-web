"""Classification Metrics & Business Cost Simulator.  Run: streamlit run app.py"""

import altair as alt
import pandas as pd
import streamlit as st

import logic

st.set_page_config(page_title="Cost Simulator", layout="wide")
st.title("Classification Metrics & Business Cost Simulator")
st.caption("Move the threshold and see what the model's mistakes cost the business.")

# ---------- 1. Data and prices (sidebar) ----------
with st.sidebar:
    source = st.radio("Data", ["Sample scenario", "Upload CSV"])

    if source == "Sample scenario":
        name = st.selectbox("Scenario", list(logic.SCENARIOS))
        s = logic.SCENARIOS[name]
        st.write(s["story"])
        actual, score = logic.make_sample(name)
        positive, negative = s["positive"], s["negative"]
        default_fp, default_fn = s["fp_cost"], s["fn_cost"]
        data_key = name
    else:
        file = st.file_uploader("CSV with actual class and score (0 to 1)", type="csv")
        if file is None:
            st.info("Upload a CSV to continue.")
            st.stop()
        try:
            df = pd.read_csv(file)
            columns = list(df.columns)
            if len(columns) < 2:
                raise ValueError("The file needs at least two columns.")
            actual_col = st.selectbox("Actual class column", columns, index=0)
            score_col = st.selectbox("Score column", columns, index=1)
            labels = sorted(df[actual_col].dropna().astype(str).unique())
            positive = st.selectbox("Positive class", labels, index=len(labels) - 1)
            actual, score = logic.clean_upload(df, actual_col, score_col, positive)
        except ValueError as error:  # also covers unreadable CSV files
            st.error(str(error))
            st.stop()
        negative = next(x for x in labels if x != positive)
        default_fp, default_fn = 10, 100
        data_key = f"{file.name}-{actual_col}-{score_col}-{positive}"

    st.subheader("Cost of each mistake")
    fp_cost = st.number_input("False alarm (false positive)", min_value=0,
                              value=default_fp, key=f"fp-{data_key}")
    fn_cost = st.number_input("Missed case (false negative)", min_value=0,
                              value=default_fn, key=f"fn-{data_key}")

# ---------- 2. Threshold ----------
curve = logic.cost_curve(actual, score, fp_cost, fn_cost)
best = logic.best_threshold(curve)

if "threshold" not in st.session_state:
    st.session_state.threshold = 0.5


def use_best(value):
    st.session_state.threshold = value


left, right = st.columns([4, 1], vertical_alignment="bottom")
threshold = left.slider("Decision threshold", 0.0, 1.0, step=0.01, key="threshold")
right.button(f"Use cheapest ({best:.2f})", on_click=use_best, args=(best,),
             width="stretch")

counts = logic.confusion(actual, score, threshold)
cost = logic.total_cost(counts, fp_cost, fn_cost)
cost_default = logic.total_cost(logic.confusion(actual, score, 0.5), fp_cost, fn_cost)

# ---------- 3. Headline numbers ----------
a, b, c = st.columns(3)
a.metric("Total cost of mistakes", f"{cost:,.0f}")
b.metric("Saved compared with 0.50", f"{cost_default - cost:,.0f}")
c.metric("Cheapest possible cost", f"{curve['cost'].min():,.0f}")

for column, (label, value) in zip(st.columns(4), logic.metrics(counts).items()):
    column.metric(label, f"{value:.1%}")

# ---------- 4. Confusion matrix and cost curve ----------
left, right = st.columns(2)

with left:
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(
        {
            f"Predicted: {positive}": [
                f"{counts['tp']} correct (TP)",
                f"{counts['fp']} false alarms (FP)"],
            f"Predicted: {negative}": [
                f"{counts['fn']} missed (FN)",
                f"{counts['tn']} correct (TN)"],
        },
        index=[f"Actual: {positive}", f"Actual: {negative}"],
    ))
    st.write(
        f"False alarms: {counts['fp']} × {fp_cost:,} = **{counts['fp'] * fp_cost:,}**  \n"
        f"Missed cases: {counts['fn']} × {fn_cost:,} = **{counts['fn'] * fn_cost:,}**"
    )

with right:
    st.subheader("Cost at every threshold")
    line = alt.Chart(curve).mark_line().encode(
        x=alt.X("threshold:Q", title="Threshold"),
        y=alt.Y("cost:Q", title="Total cost"),
        tooltip=["threshold", "cost"],
    )
    marks = pd.DataFrame({"threshold": [threshold, best],
                          "marker": ["Your threshold", "Cheapest"]})
    rules = alt.Chart(marks).mark_rule(strokeWidth=2).encode(
        x="threshold:Q",
        color=alt.Color("marker:N", title=None, legend=alt.Legend(orient="bottom")),
        strokeDash=alt.StrokeDash("marker:N", legend=None),
    )
    st.altair_chart(line + rules, width="stretch")

# ---------- 5. Score distribution ----------
st.subheader("Model scores")
scores = pd.DataFrame({
    "score": score,
    "class": [positive if y else negative for y in actual],
})
bars = alt.Chart(scores).mark_bar(opacity=0.6).encode(
    x=alt.X("score:Q", bin=alt.Bin(step=0.025, extent=[0, 1]), title="Model score"),
    y=alt.Y("count()", stack=None, title="Examples"),
    color=alt.Color("class:N", title="Actual class"),
)
cut = alt.Chart(pd.DataFrame({"score": [threshold]})).mark_rule(strokeWidth=2).encode(x="score:Q")
st.altair_chart(bars + cut, width="stretch")
st.caption(f"Everything to the right of the line is flagged as “{positive}”.")

with st.expander("How it works"):
    st.markdown(
        "- A model gives every example a score from 0 to 1.\n"
        "- A score at or above the threshold is flagged as positive.\n"
        "- **Total cost** = false alarms × their cost + missed cases × their cost.\n"
        "- We try thresholds 0.00 to 1.00 and mark the cheapest one.\n\n"
        "Sample data and prices are made up for learning. On a real project, "
        "choose the threshold on validation data, not on the final test data."
    )
