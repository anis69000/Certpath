"""
CertPath — Application Flask
"""
import csv
import io
from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash, jsonify, Response)
from predict import predict as run_predict

app = Flask(__name__)
app.secret_key = 'certpath-dev-key-2025'

# ── Utilisateurs ──────────────────────────────────────────────────────────────
USERS = {
    'admin': {'password': 'admin123', 'role': 'admin', 'nom': 'Admin CertPath'},
    'pme':   {'password': 'pme123',   'role': 'pme',   'nom': 'Gestionnaire PME'},
}

# ── Stockage en mémoire ───────────────────────────────────────────────────────
_resultats_store = []
_profil_store    = {}


def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        if session.get('role') != 'admin':
            flash('Accès réservé à l\'administrateur.', 'danger')
            return redirect(url_for('formulaire'))
        return f(*args, **kwargs)
    return decorated


def render(template, **kwargs):
    """Wrapper render_template qui injecte profil_rempli pour la sidebar."""
    kwargs.setdefault('profil_rempli', bool(_profil_store.get('nom')))
    return render_template(template, **kwargs)


# ── Auth ──────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'user' in session:
        if session['role'] == 'admin':
            return redirect(url_for('dashboard'))
        return redirect(url_for('formulaire'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = USERS.get(username)
        if user and user['password'] == password:
            session.clear()
            session['user'] = username
            session['role'] = user['role']
            session['nom']  = user['nom']
            session['just_logged_in'] = True
            # Afficher le modal de bienvenue si profil non rempli
            if not _profil_store.get('nom'):
                session['show_welcome_modal'] = True
            if user['role'] == 'admin':
                return redirect(url_for('dashboard'))
            return redirect(url_for('formulaire'))
        return render_template('login.html', error='Identifiant ou mot de passe incorrect.')
    return render_template('login.html', error=None)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/dismiss_modal', methods=['POST'])
@login_required
def dismiss_modal():
    session.pop('show_welcome_modal', None)
    return '', 204


# ── Formulaire & analyse ──────────────────────────────────────────────────────
@app.route('/formulaire')
@login_required
def formulaire():
    # Efface les flags one-shot
    session.pop('just_logged_in', None)
    session.pop('analyse_done', None)
    return render('form.html')


@app.route('/analyser', methods=['POST'])
@login_required
def analyser():
    try:
        r = run_predict(request.form)
        _resultats_store.append(r)
        session['analyse_done'] = True
        session.pop('show_welcome_modal', None)
        return render('results.html', r=r)
    except Exception as e:
        import traceback
        app.logger.error('Erreur analyse:\n' + traceback.format_exc())
        flash(f'Erreur lors de l\'analyse : {type(e).__name__}: {str(e)}', 'danger')
        return redirect(url_for('formulaire'))


# ── Historique ────────────────────────────────────────────────────────────────
@app.route('/historique')
@login_required
def historique():
    session.pop('just_logged_in', None)
    return render('historique.html', resultats=_resultats_store)


@app.route('/analyse/<int:idx>')
@login_required
def voir_analyse(idx):
    if idx < 0 or idx >= len(_resultats_store):
        flash('Analyse introuvable.', 'warning')
        return redirect(url_for('historique'))
    r = _resultats_store[idx]
    return render('results.html', r=r)


# ── Profil entreprise ─────────────────────────────────────────────────────────
@app.route('/profil', methods=['GET', 'POST'])
@login_required
def profil():
    global _profil_store
    session.pop('just_logged_in', None)
    if request.method == 'POST':
        _profil_store = {
            'nom':                 request.form.get('nom', ''),
            'secteur':             request.form.get('secteur', ''),
            'province':            request.form.get('province', ''),
            'nb_employes':         request.form.get('nb_employes', ''),
            'surface_m2':          request.form.get('surface_m2', ''),
            'adresse':             request.form.get('adresse', ''),
            'site_web':            request.form.get('site_web', ''),
            'responsable':         request.form.get('responsable', ''),
            'certification_visee': request.form.get('certification_visee', 'Score_seul'),
        }
        session.pop('show_welcome_modal', None)
        flash('Profil entreprise sauvegardé avec succès.', 'success')
        return redirect(url_for('profil'))
    return render('profil.html',
                  profil=_profil_store or None,
                  resultats=_resultats_store)


# ── Comparaison ──────────────────────────────────────────────────────────────
@app.route('/comparer')
@login_required
def comparer():
    try:
        idx_a = int(request.args.get('a', -1))
        idx_b = int(request.args.get('b', -1))
    except ValueError:
        flash('Indices invalides.', 'warning')
        return redirect(url_for('historique'))
    n = len(_resultats_store)
    if not (0 <= idx_a < n) or not (0 <= idx_b < n) or idx_a == idx_b:
        flash('Sélectionnez deux analyses différentes.', 'warning')
        return redirect(url_for('historique'))
    return render('comparer.html',
                  a=_resultats_store[idx_a],
                  b=_resultats_store[idx_b])


# ── À propos ──────────────────────────────────────────────────────────────────
@app.route('/about')
@login_required
def about():
    session.pop('just_logged_in', None)
    return render('about.html')


# ── Rapport & export ──────────────────────────────────────────────────────────
@app.route('/rapport')
@login_required
def rapport():
    session.pop('just_logged_in', None)
    return render('rapport.html', resultats=_resultats_store)


@app.route('/export/csv')
@login_required
def export_csv():
    if not _resultats_store:
        flash('Aucune analyse à exporter.', 'warning')
        return redirect(url_for('rapport'))

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        'N°', 'Secteur', 'Province', 'Employés', 'Surface m2',
        'Score', 'Score projeté', 'Niveau maturité',
        'Emissions totales kgCO2e', 'Emissions électricité',
        'Emissions chauffage', 'Emissions mobilité', 'Emissions déchets',
        'Certification visée', 'Readiness', 'Prêt certification',
    ])
    for i, r in enumerate(_resultats_store, 1):
        writer.writerow([
            i,
            r['inputs']['secteur_activite'],
            r['inputs']['province'],
            r['inputs']['nb_employes'],
            r['inputs']['surface_m2'],
            r['score'], r['score_projete'], r['maturite_label'],
            r['emissions_total'], r['emissions_elec'],
            r['emissions_chauf'], r['emissions_mobil'], r['emissions_dechets'],
            r['inputs']['certification_visee'],
            r['readiness']['titre'],
            'Oui' if r['readiness']['pret'] else 'Non',
        ])
    output.seek(0)
    flash('Export CSV généré.', 'success')
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment;filename=certpath_analyses.csv'},
    )


# ── Dashboard admin ───────────────────────────────────────────────────────────
@app.route('/dashboard')
@admin_required
def dashboard():
    session.pop('just_logged_in', None)
    n = len(_resultats_store)
    if n == 0:
        stats = {
            'nb_analyses': 0, 'score_moyen': '--',
            'pret_certif': 0, 'niveau_initiale': 0,
            'distribution': {0:0,1:0,2:0,3:0}, 'certif_dist': {},
        }
    else:
        dist = {0:0,1:0,2:0,3:0}
        certif_dist = {}
        pret = 0
        for r in _resultats_store:
            dist[r['maturite_num']] = dist.get(r['maturite_num'], 0) + 1
            c = r['inputs']['certification_visee']
            certif_dist[c] = certif_dist.get(c, 0) + 1
            if r['readiness']['pret']:
                pret += 1
        stats = {
            'nb_analyses':   n,
            'score_moyen':   round(sum(r['score'] for r in _resultats_store) / n, 1),
            'pret_certif':   pret,
            'niveau_initiale': dist.get(0, 0),
            'distribution':  dist,
            'certif_dist':   certif_dist,
        }
    return render('dashboard.html', stats=stats, resultats=_resultats_store)


@app.route('/api/stats')
@admin_required
def api_stats():
    return jsonify({'nb_analyses': len(_resultats_store)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
