"""
AfriDebt — Application de test en temps reel du modele.
Lancement :  streamlit run app.py
"""
import os, json
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

TEAL, DEEP, CORAL, GREEN = "#1C7293", "#0B3C49", "#E07A5F", "#2E8B57"

st.set_page_config(page_title="AfriDebt", page_icon="AD", layout="wide")


@st.cache_resource
def load():
    reg = joblib.load(os.path.join(MODELS, "regressor.pkl"))
    clf = joblib.load(os.path.join(MODELS, "classifier.pkl"))
    meta = json.load(open(os.path.join(MODELS, "meta.json"), encoding="utf-8"))
    return reg, clf, meta


reg, clf, meta = load()
S = meta["sliders"]

st.markdown(f"""
<div style='padding:6px 0 2px 0'>
  <span style='font-size:34px;font-weight:800;color:{DEEP}'>AfriDebt</span>
  <span style='font-size:16px;color:#6B7B82'> — prevision de la dette & alerte de surendettement</span>
</div>
<div style='color:#6B7B82;margin-bottom:8px'>Ajustez les fondamentaux d'un pays et observez, en temps reel,
la trajectoire de dette prevue a un an et le risque d'alerte.</div>
""", unsafe_allow_html=True)

# ---------------- Barre laterale : entrees ----------------
st.sidebar.header("Profil du pays")
choices = ["— Scenario manuel —"] + sorted(meta["countries"].keys())
pick = st.sidebar.selectbox("Pre-remplir depuis un pays reel", choices)
base = meta["countries"].get(pick, {}) if pick != choices[0] else {}

def sval(f):
    v = base.get(f)
    cfg = S[f]
    if v is None:
        v = cfg["default"]
    return float(min(max(v, cfg["min"]), cfg["max"]))

inputs = {}
st.sidebar.subheader("Fondamentaux budgetaires")
for f in ["gross_debt_gdp", "primary_balance_gdp", "gdp_growth", "effective_rate"]:
    c = S[f]
    inputs[f] = st.sidebar.slider(c["label"], c["min"], c["max"], sval(f), c["step"])
st.sidebar.subheader("Position externe & mondiale")
for f in ["ext_debt_gdp", "debt_service_exports", "reserves_months",
          "current_account_gdp", "inflation", "us_10y", "vix"]:
    c = S[f]
    inputs[f] = st.sidebar.slider(c["label"], c["min"], c["max"], sval(f), c["step"])
st.sidebar.subheader("Contexte")
inputs["eurobond_issuer"] = 1 if st.sidebar.checkbox(
    "Emetteur d'eurobonds", value=bool(base.get("eurobond_issuer", 1))) else 0
inputs["dsf_country"] = 1 if st.sidebar.checkbox(
    "Pays sous cadre LIC-DSF (FMI)", value=bool(base.get("dsf_country", 1))) else 0

# ---------------- Construction du vecteur & prediction ----------------
def build_vector():
    v = {f: np.nan for f in meta["features"]}
    for f in meta["exposed"]:
        v[f] = inputs[f]
    v["eurobond_issuer"] = inputs["eurobond_issuer"]
    v["dsf_country"] = inputs["dsf_country"]
    v["lag_gross_debt_gdp"] = inputs["gross_debt_gdp"]
    v["lag_primary_balance_gdp"] = inputs["primary_balance_gdp"]
    v["r_minus_g"] = inputs["effective_rate"] - inputs["gdp_growth"]
    for f in meta["features"]:
        if v[f] is None or (isinstance(v[f], float) and np.isnan(v[f])):
            v[f] = meta["medians"].get(f) or 0.0
    return pd.DataFrame([[v[f] for f in meta["features"]]], columns=meta["features"])

X = build_vector()
change = float(reg.predict(X)[0])
debt_now = inputs["gross_debt_gdp"]
debt_next = debt_now + change
proba = float(clf.predict_proba(X)[0, 1])
rg = inputs["effective_rate"] - inputs["gdp_growth"]

# ---------------- Resultats ----------------
c1, c2, c3 = st.columns(3)
c1.metric("Dette / PIB actuelle", f"{debt_now:.1f} %")
c2.metric("Dette / PIB prevue (t+1)", f"{debt_next:.1f} %", f"{change:+.1f} pts")
c3.metric("Differentiel r - g", f"{rg:+.1f} pts",
          "defavorable" if rg > 0 else "favorable",
          delta_color="inverse")

left, right = st.columns([1.1, 1])

with left:
    st.markdown("#### Risque d'alerte de surendettement")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=proba * 100,
        number={"suffix": " %", "font": {"size": 40}},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": DEEP},
               "steps": [{"range": [0, 40], "color": "#E6F0EA"},
                         {"range": [40, 70], "color": "#FBE8E0"},
                         {"range": [70, 100], "color": "#F4C6B6"}],
               "threshold": {"line": {"color": CORAL, "width": 4},
                             "thickness": 0.8, "value": proba * 100}}))
    gauge.update_layout(height=260, margin=dict(l=20, r=20, t=10, b=10))
    st.plotly_chart(gauge, width="stretch")

    if proba >= 0.5:
        st.error(f"ALERTE — probabilite {proba:.0%} : ce profil tend vers un franchissement "
                 f"du seuil de prudence ({meta['prudence_threshold']:.0f} % du PIB) ou une forte degradation.")
    else:
        st.success(f"Pas d'alerte — probabilite {proba:.0%} : trajectoire de dette sous controle a un an.")

with right:
    st.markdown("#### Facteurs qui pesent le plus")
    imp = pd.Series(reg.feature_importances_, index=meta["features"]).sort_values().tail(8)
    lab = {f: S[f]["label"] if f in S else f for f in imp.index}
    fig = go.Figure(go.Bar(x=imp.values, y=[lab[f] for f in imp.index],
                           orientation="h", marker_color=TEAL))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Importance")
    st.plotly_chart(fig, width="stretch")

st.markdown("---")
st.markdown("#### Lecture economique")
msgs = []
if inputs["primary_balance_gdp"] < 0:
    msgs.append("Le **deficit primaire** alimente directement la hausse de la dette.")
else:
    msgs.append("Le **surplus primaire** aide a contenir la dette.")
if rg > 0:
    msgs.append("Avec **r > g**, l'effet boule de neige joue contre la soutenabilite.")
else:
    msgs.append("Avec **g > r**, la croissance aide a 'sortir de la dette'.")
if inputs["ext_debt_gdp"] > S["ext_debt_gdp"]["default"]:
    msgs.append("L'**exposition externe** elevee accroit le risque de change et de refinancement.")
st.write(" ".join(msgs))

st.caption("Modele Random Forest entraine sur un panel de pays africains (2000-2024, sources IMF WEO, "
           "World Bank IDS/WDI, FRED). Outil de veille et de simulation — pas un verdict automatique.")
