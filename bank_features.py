import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import StackingClassifier
from sklearn.feature_selection import RFECV, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# the five macroeconomic columns of the dataset
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def load_data(path):
    """Read the csv, drop duplicates and the leaking duration column."""
    df = pd.read_csv(path, sep = ";")
    df = df.drop_duplicates().reset_index(drop = True)
    df = df.drop(columns = ["duration"])
    df["y"] = (df["y"] == "yes").astype(int)
    return df


def time_split(df, share = 0.8):
    """Rows are in date order, so the first 80% is train and the last 20% is test."""
    cut = int(len(df) * share)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


# ---------- feature engineering steps (same as Week 2) ----------

class PdaysDecoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y = None):
        return self

    def transform(self, X):
        X = X.copy()
        X["prev_contacted"] = (X["pdays"] != 999).astype(int)
        X["days_since_contact"] = X["pdays"].replace(999, 0)
        return X.drop(columns = ["pdays"])


class DefaultFlattener(BaseEstimator, TransformerMixin):
    def fit(self, X, y = None):
        return self

    def transform(self, X):
        X = X.copy()
        X["default_unknown"] = (X["default"] == "unknown").astype(int)
        return X.drop(columns = ["default"])


class CampaignTransformer(BaseEstimator, TransformerMixin):
    """Clip campaign at the 99th percentile of the training data, then log1p."""

    def __init__(self, quantile = 0.99):
        self.quantile = quantile

    def fit(self, X, y = None):
        self.cap_ = X["campaign"].quantile(self.quantile)
        return self

    def transform(self, X):
        X = X.copy()
        X["campaign"] = np.log1p(X["campaign"].clip(upper = self.cap_))
        return X


class HistoryFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y = None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X["prev_success"] = (X["poutcome"] == "success").astype(int)
        X["previous_x_success"] = X["previous"] * X["prev_success"]
        return X


class DropColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns = None):
        self.columns = columns

    def fit(self, X, y = None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        return X.drop(columns = self.columns)


def feature_engineering():
    return Pipeline([
        ("pdays", PdaysDecoder()),
        ("default", DefaultFlattener()),
        ("campaign", CampaignTransformer()),
        ("history", HistoryFeatures())
    ])


# ---------- column pickers for the ColumnTransformer ----------

def macro_columns(X):
    return [c for c in X.columns if c in MACRO]


def numeric_columns(X):
    numeric = X.select_dtypes(include = "number").columns
    return [c for c in numeric if c not in MACRO]


def category_columns(X):
    return list(X.select_dtypes(exclude = "number").columns)


def build_pipeline(model, macro = "keep", engineer = True, select = True, cache = None):
    """
    macro:    "keep" (five raw columns), "drop" (no macro block), "pca" (2 PCA components)
    engineer: apply the Week 2 feature engineering steps
    select:   apply RFECV feature selection
    cache:    folder for Pipeline(memory = ...), so tuning does not repeat RFECV
    """
    steps = []

    if macro == "drop":
        steps.append(("drop_macro", DropColumns(MACRO)))
    if engineer:
        steps.append(("engineer", feature_engineering()))

    num_pipe = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler())
    cat_pipe = make_pipeline(SimpleImputer(strategy = "most_frequent"),
                             OneHotEncoder(handle_unknown = "ignore", sparse_output = False))

    parts = [("num", num_pipe, numeric_columns), ("cat", cat_pipe, category_columns)]
    if macro == "keep":
        parts.append(("macro", num_pipe, macro_columns))
    if macro == "pca":
        parts.append(("macro", make_pipeline(SimpleImputer(strategy = "median"),
                                             StandardScaler(), PCA(n_components = 2)), macro_columns))

    steps.append(("preprocess", ColumnTransformer(parts)))
    steps.append(("var", VarianceThreshold(threshold = 0.0)))

    if select:
        selector = RFECV(
            estimator = LogisticRegression(max_iter = 2000, class_weight = "balanced", random_state = 42),
            step = 5, cv = TimeSeriesSplit(n_splits = 3), scoring = "average_precision",
            min_features_to_select = 10, n_jobs = -1)
        steps.append(("selector", selector))

    steps.append(("model", model))
    return Pipeline(steps, memory = cache)


def make_model(name, tuned, macro = "keep", engineer = True, select = True, cache = None):
    """Full Pipeline for one model name ("lr", "rf", "svm", "xgb", "stack") with its tuned settings."""
    if name == "stack":
        base = [(n, make_model(n, tuned, macro, engineer, select, cache)) for n in ["lr", "rf", "xgb"]]
        meta = LogisticRegressionCV(Cs = [0.01, 0.1, 1, 10, 100], scoring = "average_precision", max_iter = 2000)
        return StackingClassifier(base, final_estimator = meta, cv = KFold(n_splits = 5), n_jobs = 1)
    return build_pipeline(clone(tuned[name]), macro = macro, engineer = engineer, select = select, cache = cache)


# ---------- metrics ----------

def lift_at(y_true, score, share = 0.10):
    """Subscription rate among the top share of scores divided by the overall rate."""
    y_true = np.asarray(y_true)
    n_top = int(len(y_true) * share)
    top = np.argsort(-np.asarray(score))[:n_top]
    return y_true[top].mean() / y_true.mean()


def get_score(fitted_pipe, X):
    """Probability if the model has it, otherwise the decision function."""
    if hasattr(fitted_pipe, "predict_proba"):
        return fitted_pipe.predict_proba(X)[:, 1]
    return fitted_pipe.decision_function(X)


def display_values(fitted_pipe, X):
    """Values of the selected features in original units (not scaled), for readable SHAP plots."""
    names = feature_names(fitted_pipe)
    steps = fitted_pipe.named_steps
    engineered = steps["engineer"].transform(X) if "engineer" in steps else X
    if "drop_macro" in steps:
        engineered = steps["drop_macro"].transform(engineered)

    out = pd.DataFrame(index = range(len(X)))
    text_cols = sorted(category_columns(engineered), key = len, reverse = True)
    for name in names:
        if name in engineered.columns:
            out[name] = engineered[name].to_numpy()
            continue
        out[name] = np.nan
        for col in text_cols:
            if name.startswith(col + "_"):
                out[name] = (engineered[col] == name[len(col) + 1:]).astype(int).to_numpy()
                break
    return out


def explain(fitted_pipe, X, background = None):
    """
    SHAP values of a fitted Pipeline (log-odds scale) as a shap.Explanation.
    Logistic regression needs background rows (already transformed), tree models do not.
    """
    import shap
    model = fitted_pipe.named_steps["model"]
    data = fitted_pipe[:-1].transform(X)

    if isinstance(model, LogisticRegression):
        masker = shap.maskers.Independent(background, max_samples = len(background))
        explainer = shap.LinearExplainer(model, masker)
        values = explainer.shap_values(data)
    else:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(data)
        if isinstance(values, list):
            values = values[1]
        elif values.ndim == 3:
            values = values[:, :, 1]

    base = float(np.ravel(explainer.expected_value)[-1])
    return shap.Explanation(values = values, base_values = np.full(len(X), base),
                            data = display_values(fitted_pipe, X).to_numpy(),
                            feature_names = feature_names(fitted_pipe))


def feature_names(fitted_pipe):
    """Names of the columns the final model sees (after preprocessing and selection)."""
    names = fitted_pipe[:-1].named_steps["preprocess"].get_feature_names_out()
    for key in ["var", "selector"]:
        if key in fitted_pipe.named_steps:
            names = fitted_pipe.named_steps[key].get_feature_names_out(names)
    return [n.split("__", 1)[1] for n in names]
