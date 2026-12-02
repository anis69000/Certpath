# CertPath — App Flask

## Structure
```
certpath/
├── app.py               # Routes Flask
├── predict.py           # Moteur XGBoost + calcul émissions + actions
├── requirements.txt
├── Procfile             # Render / Heroku
├── models/              # ← Mettre ici les 7 .joblib
│   ├── certpath_xgb_regressor.joblib
│   ├── certpath_xgb_classifier.joblib
│   ├── certpath_le_secteur.joblib
│   ├── certpath_le_province.joblib
│   ├── certpath_le_chauffage.joblib
│   ├── certpath_le_energie.joblib
│   └── certpath_le_certif.joblib
├── static/
│   └── style.css
└── templates/
    ├── base.html
    ├── index.html
    ├── login.html
    ├── form.html
    ├── results.html
    └── dashboard.html
```

## Installation locale
```bash
pip install -r requirements.txt
python app.py
```
→ http://localhost:5000

## Identifiants
- **Admin** : admin / admin123
- **PME**   : pme / pme123

## Déploiement Render
1. Push sur GitHub
2. New Web Service → connecter le repo
3. Build command : `pip install -r requirements.txt`
4. Start command : `gunicorn app:app`
5. Variables d'env : `SECRET_KEY=votre_cle_secrete`
