"""
Entraine les modeles finaux d'AfriDebt et les serialise pour l'application.
Sortie : app/models/regressor.pkl, classifier.pkl, meta.json
"""
import os, json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(ROOT, "outputs", "AfriDebt_panel_processed.csv")
OUT = os.path.join(ROOT, "app", "models"); os.makedirs(OUT, exist_ok=True)

FEATURES = ["gross_debt_gdp","lag_gross_debt_gdp","gdp_growth","primary_balance_gdp",
            "lag_primary_balance_gdp","inflation","current_account_gdp","r_minus_g",
            "effective_rate","ext_debt_gdp","ext_debt_gni","debt_service_exports",
            "reserves_months","us_10y","vix","eurobond_issuer","dsf_country"]

# Variables exposees a l'utilisateur (curseurs)
EXPOSED = ["gross_debt_gdp","gdp_growth","primary_balance_gdp","inflation",
           "current_account_gdp","effective_rate","ext_debt_gdp","debt_service_exports",
           "reserves_months","us_10y","vix"]

LABELS = {
    "gross_debt_gdp": "Dette publique / PIB (%)",
    "gdp_growth": "Croissance du PIB (%)",
    "primary_balance_gdp": "Solde primaire / PIB (%)",
    "inflation": "Inflation (%)",
    "current_account_gdp": "Solde courant / PIB (%)",
    "effective_rate": "Taux d'interet apparent (%)",
    "ext_debt_gdp": "Dette exterieure / PIB (%)",
    "debt_service_exports": "Service de la dette / exports (%)",
    "reserves_months": "Reserves (mois d'imports)",
    "us_10y": "Taux US 10 ans (%)",
    "vix": "VIX (volatilite mondiale)",
}

df = pd.read_csv(CSV)
med = df[FEATURES].median(numeric_only=True)

# --- Regression : variation de dette a t+1 ---
reg_df = df.dropna(subset=["debt_gdp_change_next", "gross_debt_gdp"]).copy()
Xr = reg_df[FEATURES].fillna(med)
yr = reg_df["debt_gdp_change_next"]
reg = RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=3,
                            random_state=42, n_jobs=-1).fit(Xr, yr)

# --- Classification : alerte precoce ---
clf_df = df.dropna(subset=["early_warning", "gross_debt_gdp"]).copy()
Xc = clf_df[FEATURES].fillna(med)
yc = clf_df["early_warning"].astype(int)
clf = RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=3,
                             class_weight="balanced", random_state=42, n_jobs=-1).fit(Xc, yc)

joblib.dump(reg, os.path.join(OUT, "regressor.pkl"))
joblib.dump(clf, os.path.join(OUT, "classifier.pkl"))

# --- Config des curseurs (bornes robustes par centiles) ---
sliders = {}
for f in EXPOSED:
    s = df[f].dropna()
    lo, hi = float(s.quantile(0.02)), float(s.quantile(0.98))
    sliders[f] = {"label": LABELS[f], "min": round(lo, 1), "max": round(hi, 1),
                  "default": round(float(s.median()), 1),
                  "step": round(max((hi - lo) / 100, 0.1), 2)}

# Valeurs par pays (derniere annee disponible) pour pre-remplissage
latest = (df.dropna(subset=["gross_debt_gdp"]).sort_values("year")
            .groupby("iso3").tail(1))
country_fill = {}
for _, r in latest.iterrows():
    country_fill[f"{r['country']} ({int(r['year'])})"] = {
        f: (None if pd.isna(r[f]) else round(float(r[f]), 2)) for f in EXPOSED
    } | {"eurobond_issuer": int(r["eurobond_issuer"]), "dsf_country": int(r["dsf_country"])}

meta = {
    "features": FEATURES,
    "exposed": EXPOSED,
    "sliders": sliders,
    "medians": {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in med.items()},
    "prudence_threshold": 55.0,
    "countries": country_fill,
}
with open(os.path.join(OUT, "meta.json"), "w") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("Modeles entraines :", reg_df.shape[0], "obs (reg),", clf_df.shape[0], "obs (clf)")
print("Artefacts :", os.listdir(OUT))
print("Pays disponibles pour pre-remplissage :", len(country_fill))
