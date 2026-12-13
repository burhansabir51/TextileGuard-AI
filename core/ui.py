"""Small helpers that keep every label in the app in Title Case."""
import re

_ACRONYMS = {"rpm": "RPM", "csv": "CSV", "pdf": "PDF", "roc": "ROC", "auc": "AUC", "f1": "F1", "ai": "AI",
             "id": "ID", "svm": "SVM", "lof": "LOF", "pca": "PCA", "pkr": "PKR", "ml": "ML", "of": "Of"}


def tc(text):
    """'motor_current' -> 'Motor Current', 'anomaly score (per row)' -> 'Anomaly Score (Per Row)'."""
    def fix(m):
        w = m.group(0)
        if w.lower() in _ACRONYMS:
            return _ACRONYMS[w.lower()]
        return w[0].upper() + w[1:] if w[0].islower() else w
    return re.sub(r"[A-Za-z][A-Za-z0-9']*", fix, str(text).replace("_", " "))


def pretty_cols(df, extra=None):
    """Return a copy of df with Title Case column names."""
    extra = extra or {}
    return df.rename(columns={c: extra.get(c, tc(c)) for c in df.columns})


def clean_cols(df):
    """Reverse: 'Motor Current' / 'motor_current' -> 'motor_current' (used when reading uploaded files)."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out
