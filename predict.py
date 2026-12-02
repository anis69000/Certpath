"""
CertPath — Moteur de prédiction XGBoost
Calcul des émissions, score de maturité, et actions recommandées.
"""
import joblib, os, numpy as np

# ── Facteurs d'émission ───────────────────────────────────────────────────────
FE_ELEC = {
    'QC': 0.0013, 'MB': 0.0028, 'BC': 0.0110, 'ON': 0.0590,
    'NB': 0.2320, 'NS': 0.7540, 'AB': 0.6836, 'SK': 0.7540, 'FR': 0.0520,
}
FE_GAZ    = 0.2160
FE_MAZOUT = 0.3240
FE_VOITURE     = 0.2000
FE_AVION_COURT = 0.2580
FE_DECHET_ENF  = 0.5860
FE_DECHET_REC  = 0.0330

LABELS_MATURITE = {
    0: ('Initiale',          'danger',  'Votre PME est au début de sa démarche environnementale.'),
    1: ('En développement',  'warning', 'Des actions sont engagées mais des progrès importants restent à faire.'),
    2: ('Intermédiaire',     'info',    'Votre PME a une bonne base. Quelques optimisations ciblées vous hisseront au niveau avancé.'),
    3: ('Avancée',           'success', 'Votre PME est prête à entamer une démarche de certification formelle.'),
}

# ── Readiness par certification ───────────────────────────────────────────────
# Chaque certification a ses propres critères et délais.

CERTIF_READINESS = {

    'ISO_14001': {
        0: {
            'titre':   'Pas encore prête pour ISO 14001',
            'couleur': 'danger',
            'message': 'ISO 14001 exige un Système de Management Environnemental (SME) documenté et opérationnel. Votre PME doit d\'abord mettre en place des pratiques environnementales mesurables avant d\'envisager cette démarche.',
            'delai':   'Délai estimé : 18 à 36 mois avec des actions soutenues.',
            'pret':    False,
        },
        1: {
            'titre':   'Bases insuffisantes — ISO 14001 prématuré',
            'couleur': 'warning',
            'message': 'Des efforts sont visibles, mais le niveau de structuration requis pour un SME certifiable n\'est pas encore atteint. Concentrez-vous sur la documentation de vos pratiques et la réduction des postes d\'émission prioritaires.',
            'delai':   'Délai estimé : 12 à 18 mois pour atteindre le niveau requis.',
            'pret':    False,
        },
        2: {
            'titre':   'En bonne voie — démarrez le dossier ISO 14001',
            'couleur': 'info',
            'message': 'Votre niveau intermédiaire est compatible avec le lancement d\'une démarche ISO 14001. Contactez un organisme accrédité (AFNOR, Bureau Veritas, SGS) pour un pré-diagnostic et commencez à formaliser votre SME.',
            'delai':   'Délai estimé : 6 à 12 mois jusqu\'à la certification.',
            'pret':    True,
        },
        3: {
            'titre':   'Prête pour l\'audit ISO 14001',
            'couleur': 'success',
            'message': 'Votre PME affiche un niveau avancé de maturité environnementale. Vous pouvez lancer officiellement votre certification ISO 14001 auprès d\'un organisme accrédité COFRAC.',
            'delai':   'Délai de certification : 3 à 6 mois (audit documentaire + audit terrain).',
            'pret':    True,
        },
    },

    'B_Corp': {
        0: {
            'titre':   'Profil insuffisant pour B Corp',
            'couleur': 'danger',
            'message': 'La certification B Corp exige un score minimum de 80/200 au B Impact Assessment (BIA), couvrant 5 dimensions : gouvernance, travailleurs, communauté, environnement et clients. Votre profil actuel est loin de ce seuil.',
            'delai':   'Délai estimé : 24 à 36 mois pour atteindre le profil requis.',
            'pret':    False,
        },
        1: {
            'titre':   'Effort à amplifier — B Corp difficile à ce stade',
            'couleur': 'warning',
            'message': 'B Corp est une certification globale et exigeante. Renforcez toutes les dimensions : pratiques RH, gouvernance responsable, engagement communautaire et réduction d\'empreinte. L\'environnement seul ne suffit pas.',
            'delai':   'Délai estimé : 18 à 24 mois en progressant sur toutes les dimensions.',
            'pret':    False,
        },
        2: {
            'titre':   'Profil borderline — passez le B Impact Assessment',
            'couleur': 'info',
            'message': 'Votre profil environnemental est encourageant. Réalisez le B Impact Assessment gratuit sur bcorporation.net pour évaluer votre score réel sur les 5 dimensions. Vous pourriez être plus proche du seuil de 80/200 qu\'il n\'y paraît.',
            'delai':   'Délai estimé : 12 à 18 mois si toutes les dimensions progressent.',
            'pret':    False,
        },
        3: {
            'titre':   'Prête pour soumettre une candidature B Corp',
            'couleur': 'success',
            'message': 'Votre niveau avancé suggère un profil compatible avec un score BIA ≥ 80/200. Lancez votre évaluation sur bcorporation.net et préparez les pièces justificatives pour la vérification B Lab.',
            'delai':   'Délai de certification : 6 à 12 mois (évaluation + vérification B Lab).',
            'pret':    True,
        },
    },

    'Label_Bas_Carbone': {
        0: {
            'titre':   'Projet de réduction à construire',
            'couleur': 'danger',
            'message': 'Le Label Bas-Carbone (ADEME) récompense des projets de réduction d\'émissions mesurables et additionnels. Votre PME doit d\'abord identifier et documenter des pratiques de réduction concrètes avant de soumettre un dossier.',
            'delai':   'Étape préalable : définir un scénario de réduction crédible avec un porteur de projet agréé.',
            'pret':    False,
        },
        1: {
            'titre':   'Éligible pour soumettre un projet',
            'couleur': 'warning',
            'message': 'Vos pratiques environnementales sont mesurables et vous avez des marges de réduction identifiées. Vous pouvez contacter un porteur de projet agréé (liste sur label-bas-carbone.fr) pour structurer votre dossier.',
            'delai':   'Délai estimé : 9 à 18 mois pour obtenir la validation du Ministère.',
            'pret':    True,
        },
        2: {
            'titre':   'Bon candidat au Label Bas-Carbone',
            'couleur': 'info',
            'message': 'Vos réductions d\'émissions sont documentées et quantifiables selon les méthodes ADEME. Accélérez la démarche : soumettez votre projet sur la plateforme Label Bas-Carbone et obtenez vos crédits carbone.',
            'delai':   'Délai estimé : 6 à 12 mois pour la validation et l\'émission des crédits.',
            'pret':    True,
        },
        3: {
            'titre':   'Profil optimal pour le Label Bas-Carbone',
            'couleur': 'success',
            'message': 'Vos réductions d\'émissions sont importantes, traçables et cohérentes avec les méthodes agréées ADEME. Soumettez votre dossier sur label-bas-carbone.fr — votre profil maximise les crédits carbone générables.',
            'delai':   'Délai de validation : 4 à 8 mois (instruction + validation Ministère).',
            'pret':    True,
        },
    },

    'Score_seul': {
        0: {
            'titre':   'Niveau Initiale — démarche à engager',
            'couleur': 'danger',
            'message': 'Votre score indique un point de départ. Concentrez-vous sur les actions à fort impact pour progresser rapidement vers le niveau "En développement".',
            'delai':   'Pas de démarche de certification visée pour le moment.',
            'pret':    False,
        },
        1: {
            'titre':   'Niveau En développement — continuez vos efforts',
            'couleur': 'warning',
            'message': 'Des actions concrètes sont en place. Appliquez les recommandations prioritaires pour atteindre le niveau intermédiaire.',
            'delai':   'Pas de démarche de certification visée pour le moment.',
            'pret':    False,
        },
        2: {
            'titre':   'Niveau Intermédiaire — bonne dynamique',
            'couleur': 'info',
            'message': 'Votre PME a engagé une démarche sérieuse. Quelques optimisations ciblées vous permettront d\'atteindre le niveau avancé.',
            'delai':   'Pas de démarche de certification visée pour le moment.',
            'pret':    True,
        },
        3: {
            'titre':   'Niveau Avancé — performance environnementale solide',
            'couleur': 'success',
            'message': 'Votre PME affiche une performance environnementale avancée. Si vous souhaitez valoriser ces efforts, envisagez une certification formelle (ISO 14001, B Corp ou Label Bas-Carbone).',
            'delai':   'Pas de démarche de certification visée pour le moment.',
            'pret':    True,
        },
    },
}

ETAPES_CERTIF = {
    'ISO_14001': [
        'Définir votre politique environnementale et vos objectifs mesurables',
        'Documenter votre Système de Management Environnemental (SME)',
        'Former vos équipes aux procédures environnementales',
        'Réaliser un audit interne et corriger les non-conformités',
        'Contacter un organisme accrédité COFRAC (AFNOR, Bureau Veritas, SGS…)',
        'Passer l\'audit de certification (durée : 1–3 jours selon la taille)',
    ],
    'B_Corp': [
        'Compléter l\'évaluation B Impact Assessment (BIA) sur bcorporation.net',
        'Viser un score minimum de 80/200 (environnement = ~30 % du total)',
        'Préparer les pièces justificatives pour chaque dimension',
        'Soumettre votre candidature à B Lab',
        'Passer l\'entretien de vérification avec B Lab',
        'Signer la Déclaration d\'Interdépendance et payer les frais annuels',
    ],
    'Label_Bas_Carbone': [
        'Identifier un porteur de projet agréé (liste officielle sur label-bas-carbone.fr)',
        'Définir le périmètre du projet et les pratiques éligibles à réduction',
        'Calculer le scénario de référence avec les facteurs d\'émission ADEME Base Carbone',
        'Soumettre le dossier sur la plateforme Label Bas-Carbone (ADEME)',
        'Obtenir la validation du Ministère de la Transition Écologique',
        'Générer et déclarer annuellement les crédits carbone obtenus',
    ],
    'Score_seul': [],
}

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

_reg = _clf = None
_le  = {}

def _load():
    global _reg, _clf, _le
    if _reg is None:
        _reg  = joblib.load(os.path.join(MODEL_DIR, 'certpath_xgb_regressor.joblib'))
        _clf  = joblib.load(os.path.join(MODEL_DIR, 'certpath_xgb_classifier.joblib'))
        _le['secteur']  = joblib.load(os.path.join(MODEL_DIR, 'certpath_le_secteur.joblib'))
        _le['province'] = joblib.load(os.path.join(MODEL_DIR, 'certpath_le_province.joblib'))
        _le['chauffage']= joblib.load(os.path.join(MODEL_DIR, 'certpath_le_chauffage.joblib'))
        _le['energie']  = joblib.load(os.path.join(MODEL_DIR, 'certpath_le_energie.joblib'))
        _le['certif']   = joblib.load(os.path.join(MODEL_DIR, 'certpath_le_certif.joblib'))


def _calc_emissions(d):
    fe = FE_ELEC.get(d['province'], 0.0590)
    solar = 0.72 if d['panneaux_solaires'] else 1.0
    e_elec = d['conso_kwh_mois'] * fe * solar
    e_chauf = 0.0
    if d['chauffage'] == 'gaz_naturel':
        e_chauf = d['conso_kwh_mois'] * 0.25 * FE_GAZ
    elif d['chauffage'] == 'mazout':
        e_chauf = d['conso_kwh_mois'] * 0.25 * FE_MAZOUT
    km_v = d['km_deplacements_mois'] * (1 - d['part_avion_pct'] / 100)
    km_a = d['km_deplacements_mois'] * (d['part_avion_pct'] / 100)
    e_mob = km_v * FE_VOITURE + km_a * FE_AVION_COURT
    e_dec = (d['dechets_kg_mois'] * (1 - d['recyclage_pct'] / 100) * FE_DECHET_ENF
           + d['dechets_kg_mois'] * (d['recyclage_pct'] / 100)       * FE_DECHET_REC)
    total = e_elec + e_chauf + e_mob + e_dec
    return round(total, 1), round(e_elec, 1), round(e_chauf, 1), round(e_mob, 1), round(e_dec, 1)


def _safe_enc(le, val, fallbacks):
    """Encode val avec le LabelEncoder; si val est inconnu, essaie les fallbacks dans l'ordre."""
    for candidate in [val] + list(fallbacks):
        if candidate in le.classes_:
            return le.transform([candidate])[0]
    # Dernier recours : première classe de l'encoder
    return le.transform([le.classes_[0]])[0]


# Mappages de secours pour les valeurs hors-entraînement
_PROV_FALLBACK  = ['ON', 'QC', 'BC']          # FR → ON (facteur élec similaire)
_CHAUF_FALLBACK = ['electricite', 'gaz_naturel']
_SECT_FALLBACK  = ['services', 'commerce']
_ENER_FALLBACK  = ['reseau_mixte', 'hydroelectrique']
_CERT_FALLBACK  = ['Score_seul']


def _to_features(d, total, e_el, e_ch, e_mo, e_de):
    _load()
    prov = d['province']
    ener_label = 'hydroelectrique' if prov in ('QC', 'BC', 'MB') else 'reseau_mixte'
    # Le modèle a été entraîné sans Label_Bas_Carbone — on le mappe sur Score_seul
    certif_model = d['certification_visee']
    if certif_model == 'Label_Bas_Carbone':
        certif_model = 'Score_seul'
    row = [
        _safe_enc(_le['secteur'],  d['secteur_activite'], _SECT_FALLBACK),
        _safe_enc(_le['province'], prov,                  _PROV_FALLBACK),
        d['nb_employes'],
        d['surface_m2'],
        d['conso_kwh_mois'],
        _safe_enc(_le['energie'],  ener_label,            _ENER_FALLBACK),
        _safe_enc(_le['chauffage'],d['chauffage'],         _CHAUF_FALLBACK),
        int(d['panneaux_solaires']),
        d['km_deplacements_mois'],
        d['part_avion_pct'],
        d['teletravail_pct'],
        d['dechets_kg_mois'],
        d['recyclage_pct'],
        d['achats_locaux_pct'],
        _safe_enc(_le['certif'],   certif_model,          _CERT_FALLBACK),
        e_el, e_ch, e_mo, e_de, total,
    ]
    return np.array(row, dtype=float).reshape(1, -1)


def _score_for(d):
    total, e_el, e_ch, e_mo, e_de = _calc_emissions(d)
    X = _to_features(d, total, e_el, e_ch, e_mo, e_de)
    score = float(np.clip(_reg.predict(X)[0], 0, 100))
    mat   = int(_clf.predict(X)[0])
    return round(score, 1), mat, total, e_el, e_ch, e_mo, e_de


def _gain(base_d, mod_d):
    """Score de la version modifiée moins le score de base."""
    s_new, *_ = _score_for(mod_d)
    s_base, *_ = _score_for(base_d)
    return round(s_new - s_base, 1)


def _build_actions(d, base_score):
    """Retourne les top actions triées par gain décroissant."""
    actions = []

    # 1. Panneaux solaires
    if not d['panneaux_solaires']:
        m = dict(d); m['panneaux_solaires'] = True
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': 'Installer des panneaux solaires photovoltaïques',
                            'gain': g,
                            'detail': 'Réduit de ~28 % la consommation électrique nette. Éligible aux aides ADEME et MaPrimeRénov\' pour les PME.'})

    # 2. Télétravail + 20 %
    if d['teletravail_pct'] <= 60:
        m = dict(d); m['teletravail_pct'] = min(80, d['teletravail_pct'] + 20)
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': f"Augmenter le télétravail à {m['teletravail_pct']} %",
                            'gain': g,
                            'detail': 'Réduit les déplacements domicile-travail et les émissions de scope 3 associées.'})

    # 3. Réduire les déplacements avion
    if d['part_avion_pct'] > 5:
        m = dict(d); m['part_avion_pct'] = max(0, d['part_avion_pct'] - 10)
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': 'Réduire les déplacements en avion (-10 %)',
                            'gain': g,
                            'detail': 'Privilégier la visioconférence ou le transport ferroviaire (TGV, Intercités).'})

    # 4. Chauffage → pompe à chaleur
    if d['chauffage'] in ('gaz_naturel', 'mazout'):
        m = dict(d); m['chauffage'] = 'pompe_chaleur'
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': 'Remplacer le chauffage par une pompe à chaleur',
                            'gain': g,
                            'detail': 'Élimine les émissions directes (scope 1). Éligible aux aides CEE et MaPrimeRénov\' Pro.'})

    # 5. Recyclage + 20 %
    if d['recyclage_pct'] < 80:
        m = dict(d); m['recyclage_pct'] = min(90, d['recyclage_pct'] + 20)
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': f"Améliorer le taux de recyclage à {m['recyclage_pct']} %",
                            'gain': g,
                            'detail': 'Réduit la part de déchets enfouis. Contactez un éco-organisme agréé (Citeo, Valdelia…).'})

    # 6. Achats locaux + 20 %
    if d['achats_locaux_pct'] < 60:
        m = dict(d); m['achats_locaux_pct'] = min(80, d['achats_locaux_pct'] + 20)
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': f"Augmenter les achats locaux à {m['achats_locaux_pct']} %",
                            'gain': g,
                            'detail': 'Privilégier les fournisseurs à moins de 150 km réduit les émissions de transport (scope 3).'})

    # 7. Réduire km totaux -20 %
    if d['km_deplacements_mois'] > 500:
        m = dict(d); m['km_deplacements_mois'] = int(d['km_deplacements_mois'] * 0.8)
        g = _gain(d, m)
        if g > 0:
            actions.append({'label': 'Réduire les déplacements professionnels (-20 %)',
                            'gain': g,
                            'detail': 'Covoiturage, vélo de fonction, optimisation des tournées — Plan de Mobilité Employeur recommandé.'})

    actions.sort(key=lambda a: a['gain'], reverse=True)
    return actions[:5]


def predict(form_data):
    """Point d'entrée principal — retourne un dict complet de résultats."""
    _load()

    d = {
        'secteur_activite':    form_data['secteur_activite'],
        'province':            form_data['province'],
        'nb_employes':         int(form_data['nb_employes']),
        'surface_m2':          int(form_data['surface_m2']),
        'conso_kwh_mois':      float(form_data['conso_kwh_mois']),
        'type_energie':        'hydroelectrique' if form_data['province'] in ('QC','BC','MB') else 'reseau_mixte',
        'chauffage':           form_data['chauffage'],
        'panneaux_solaires':   form_data.get('panneaux_solaires') == 'on',
        'km_deplacements_mois':float(form_data['km_deplacements_mois']),
        'part_avion_pct':      float(form_data['part_avion_pct']),
        'teletravail_pct':     float(form_data['teletravail_pct']),
        'dechets_kg_mois':     float(form_data['dechets_kg_mois']),
        'recyclage_pct':       float(form_data['recyclage_pct']),
        'achats_locaux_pct':   float(form_data['achats_locaux_pct']),
        'certification_visee': form_data['certification_visee'],
    }

    score, mat, total, e_el, e_ch, e_mo, e_de = _score_for(d)
    lbl, couleur, message = LABELS_MATURITE[mat]
    actions = _build_actions(d, score)
    score_projete = round(min(100, score + sum(a['gain'] for a in actions[:3])), 1)

    # Readiness adapté à la certification choisie
    certif = d['certification_visee']
    readiness_map = CERTIF_READINESS.get(certif, CERTIF_READINESS['Score_seul'])
    readiness = readiness_map[mat]
    etapes    = ETAPES_CERTIF.get(certif, [])

    return {
        'inputs':           d,
        'score':            score,
        'score_projete':    score_projete,
        'maturite_num':     mat,
        'maturite_label':   lbl,
        'maturite_couleur': couleur,
        'maturite_message': message,
        'emissions_total':  total,
        'emissions_elec':   e_el,
        'emissions_chauf':  e_ch,
        'emissions_mobil':  e_mo,
        'emissions_dechets':e_de,
        'actions':          actions,
        'readiness':        readiness,
        'etapes_certif':    etapes,
        'disclaimer':       True,
    }
