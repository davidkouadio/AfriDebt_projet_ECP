# AfriDebt — Application de démonstration

Interface interactive pour tester le modèle en temps réel : ajuster les
fondamentaux d'un pays et observer la trajectoire de dette prévue à un an
et le risque d'alerte de surendettement.

## Installation
```
pip install streamlit plotly scikit-learn joblib pandas numpy
```

## Lancement
```
streamlit run app.py
```
L'application s'ouvre dans le navigateur (http://localhost:8501).

## Utilisation
- **Pré-remplir depuis un pays réel** : choisir un pays dans la barre latérale
  pour charger ses valeurs les plus récentes, puis ajuster les curseurs.
- **Scénario manuel** : partir des valeurs par défaut et simuler librement.
- Les résultats (dette prévue, différentiel r−g, risque d'alerte, facteurs)
  se mettent à jour en temps réel.

## Contenu
- `app.py` — interface Streamlit
- `models/regressor.pkl` — prévision de la variation de dette (Random Forest)
- `models/classifier.pkl` — alerte précoce (Random Forest)
- `models/meta.json` — variables, bornes des curseurs, valeurs par pays
- `train_model.py` (racine du projet) — ré-entraîne et régénère ces artefacts
