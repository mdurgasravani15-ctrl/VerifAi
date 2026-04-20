"""
=============================================================
  VERIFAI — Flask Web Application
  All features: Auth, Multi-model, URL/File input,
  History, Feedback, Retraining, Analytics, Admin Panel
=============================================================
"""

import re, os, json, pickle, csv, io
from datetime import datetime, date
from collections import Counter

import requests
from bs4 import BeautifulSoup

from flask import (Flask, request, jsonify, render_template,
                   redirect, url_for, session, send_file, flash)
from flask_login import (LoginManager, UserMixin, login_user,
                         logout_user, login_required, current_user)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# ─────────────────────────────────────────────────────────────
#  APP SETUP
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'verifai_secret_2024_xK9mP'

login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to continue.'

USERS_FILE    = 'users.json'
FEEDBACK_FILE = 'feedback.json'
MODELS_DIR    = 'models'
USER_DATA_DIR = 'user_data'

os.makedirs(USER_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

STOPWORDS = set([
    "a","about","above","after","again","against","all","am","an","and","any",
    "are","as","at","be","because","been","before","being","below","between",
    "both","but","by","did","do","does","doing","down","during","each","few",
    "for","from","further","get","got","had","has","have","having","he","her",
    "here","hers","herself","him","himself","his","how","i","if","in","into",
    "is","it","its","itself","me","more","most","my","myself","no","nor","not",
    "of","off","on","once","only","or","other","our","ours","ourselves","out",
    "over","own","same","she","should","so","some","such","than","that","the",
    "their","theirs","them","themselves","then","there","these","they","this",
    "those","through","to","too","under","until","up","very","was","we","were",
    "what","when","where","which","while","who","whom","why","will","with",
    "you","your","yours","yourself","yourselves","said","says","also","just",
    "one","two","three","us","s","t","can","now","d","ll","m","o","re","ve"
])

# ─────────────────────────────────────────────────────────────
#  USER MANAGEMENT
# ─────────────────────────────────────────────────────────────
class User(UserMixin):
    def __init__(self, username, data):
        self.id       = username
        self.username = username
        self.is_admin_user = data.get('is_admin', False)

def load_users():
    if not os.path.exists(USERS_FILE):
        # Create default admin
        users = {'admin': {
            'password_hash': generate_password_hash('admin123'),
            'is_admin': True,
            'created_at': datetime.now().strftime('%d %b %Y')
        }}
        save_users(users)
        return users
    with open(USERS_FILE) as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

@login_manager.user_loader
def load_user(username):
    users = load_users()
    if username in users:
        return User(username, users[username])
    return None

# ─────────────────────────────────────────────────────────────
#  MODEL MANAGEMENT
# ─────────────────────────────────────────────────────────────
_model_cache = {}

def list_models():
    models = []
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith('.pkl'):
            key = fname.replace('.pkl', '')
            try:
                with open(os.path.join(MODELS_DIR, fname), 'rb') as f:
                    data = pickle.load(f)
                models.append({
                    'key':      key,
                    'name':     data.get('name', key),
                    'accuracy': data.get('accuracy', 0),
                })
            except Exception:
                pass
    return models

def load_model(key='logistic_regression'):
    if key in _model_cache:
        return _model_cache[key]
    path = os.path.join(MODELS_DIR, f'{key}.pkl')
    if not os.path.exists(path):
        # Fallback to first available model
        available = list_models()
        if not available:
            return None
        path = os.path.join(MODELS_DIR, f"{available[0]['key']}.pkl")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    _model_cache[key] = data
    return data

# ─────────────────────────────────────────────────────────────
#  TEXT UTILITIES
# ─────────────────────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)

def predict_text(text, model_key='logistic_regression'):
    model_data = load_model(model_key)
    if not model_data:
        return None
    pipeline  = model_data['pipeline']
    cleaned   = clean_text(text)
    probs     = pipeline.predict_proba([cleaned])[0]
    fake_prob = round(probs[0] * 100, 2)
    real_prob = round(probs[1] * 100, 2)
    label     = 'FAKE' if fake_prob > real_prob else 'REAL'
    return {
        'label':      label,
        'confidence': max(fake_prob, real_prob),
        'fake_prob':  fake_prob,
        'real_prob':  real_prob,
        'model_used': model_data.get('name', model_key),
    }

def scrape_url(url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    resp = requests.get(url, headers=headers, timeout=10)
    soup = BeautifulSoup(resp.text, 'html.parser')
    # Remove scripts/styles
    for tag in soup(['script', 'style', 'nav', 'footer', 'header']):
        tag.decompose()
    paragraphs = soup.find_all('p')
    text = ' '.join(p.get_text(strip=True) for p in paragraphs)
    return text.strip()

def extract_pdf_text(file_stream):
    reader = PyPDF2.PdfReader(file_stream)
    text = ''
    for page in reader.pages:
        text += page.extract_text() or ''
    return text.strip()

# ─────────────────────────────────────────────────────────────
#  USER HISTORY
# ─────────────────────────────────────────────────────────────
def history_path(username):
    return os.path.join(USER_DATA_DIR, f'{username}_history.json')

def load_history(username):
    path = history_path(username)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)

def save_session_to_history(username, results, model_key):
    history = load_history(username)
    fake_count = sum(1 for r in results if r['label'] == 'FAKE')
    real_count = len(results) - fake_count
    avg_conf   = round(sum(r['confidence'] for r in results) / len(results), 2)
    entry = {
        'timestamp':    datetime.now().strftime('%d %b %Y, %I:%M %p'),
        'date':         date.today().isoformat(),
        'total':        len(results),
        'fake_count':   fake_count,
        'real_count':   real_count,
        'avg_confidence': avg_conf,
        'model_used':   model_key,
        'results':      results,
    }
    history.insert(0, entry)
    history = history[:100]
    with open(history_path(username), 'w') as f:
        json.dump(history, f, indent=2)
    return fake_count, real_count, avg_conf

# ─────────────────────────────────────────────────────────────
#  FEEDBACK
# ─────────────────────────────────────────────────────────────
def load_feedback():
    if not os.path.exists(FEEDBACK_FILE):
        return []
    with open(FEEDBACK_FILE) as f:
        return json.load(f)

def save_feedback(entry):
    feedback = load_feedback()
    feedback.append(entry)
    with open(FEEDBACK_FILE, 'w') as f:
        json.dump(feedback, f, indent=2)

# ─────────────────────────────────────────────────────────────
#  AUTH ROUTES
# ─────────────────────────────────────────────────────────────
@app.route('/login', methods=['GET','POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username','').strip()
        password = request.form.get('password','')
        users = load_users()
        if username in users and check_password_hash(users[username]['password_hash'], password):
            user = User(username, users[username])
            login_user(user, remember=True)
            return redirect(url_for('index'))
        flash('Invalid username or password.', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username','').strip()
        password = request.form.get('password','')
        confirm  = request.form.get('confirm','')
        users = load_users()
        if not username or len(username) < 3:
            flash('Username must be at least 3 characters.', 'error')
        elif username in users:
            flash('Username already exists.', 'error')
        elif len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
        elif password != confirm:
            flash('Passwords do not match.', 'error')
        else:
            users[username] = {
                'password_hash': generate_password_hash(password),
                'is_admin': False,
                'created_at': datetime.now().strftime('%d %b %Y'),
            }
            save_users(users)
            flash('Account created! Please log in.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# ─────────────────────────────────────────────────────────────
#  MAIN / PREDICT
# ─────────────────────────────────────────────────────────────
@app.route('/')
@login_required
def index():
    models = list_models()
    return render_template('index.html', models=models)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    data      = request.get_json()
    news_list = data.get('news_list', [])
    model_key = data.get('model_key', 'logistic_regression')
    if not news_list:
        return jsonify({'error': 'No news provided'}), 400

    results = []
    for item in news_list:
        text = item.get('text','').strip()
        if not text:
            continue
        result = predict_text(text, model_key)
        if result:
            result['text'] = text
            results.append(result)

    if not results:
        return jsonify({'error': 'Could not process articles'}), 500

    fake_count, real_count, avg_conf = save_session_to_history(
        current_user.username, results, model_key)

    return jsonify({
        'results':        results,
        'total':          len(results),
        'fake_count':     fake_count,
        'real_count':     real_count,
        'avg_confidence': avg_conf,
    })

@app.route('/predict/url', methods=['POST'])
@login_required
def predict_url():
    data      = request.get_json()
    url       = data.get('url','').strip()
    model_key = data.get('model_key','logistic_regression')
    if not url:
        return jsonify({'error': 'No URL provided'}), 400
    try:
        text = scrape_url(url)
        if len(text) < 50:
            return jsonify({'error': 'Could not extract enough text from URL.'}), 400
        result = predict_text(text, model_key)
        result['text']   = text[:500] + ('...' if len(text) > 500 else '')
        result['source'] = url
        save_session_to_history(current_user.username, [result], model_key)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f'Failed to fetch URL: {str(e)}'}), 400

@app.route('/predict/file', methods=['POST'])
@login_required
def predict_file():
    model_key = request.form.get('model_key','logistic_regression')
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    f = request.files['file']
    fname = secure_filename(f.filename).lower()
    try:
        if fname.endswith('.txt'):
            text = f.read().decode('utf-8', errors='ignore')
        elif fname.endswith('.pdf'):
            if not PDF_SUPPORT:
                return jsonify({'error': 'PDF support not installed. Run: pip install PyPDF2'}), 400
            text = extract_pdf_text(f.stream)
        else:
            return jsonify({'error': 'Only .txt and .pdf files are supported'}), 400

        if len(text.strip()) < 30:
            return jsonify({'error': 'File appears to be empty or unreadable'}), 400

        result = predict_text(text, model_key)
        result['text']     = text[:500] + ('...' if len(text) > 500 else '')
        result['filename'] = fname
        save_session_to_history(current_user.username, [result], model_key)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# ─────────────────────────────────────────────────────────────
#  HISTORY
# ─────────────────────────────────────────────────────────────
@app.route('/history')
@login_required
def get_history():
    return jsonify(load_history(current_user.username))

@app.route('/history/clear', methods=['POST'])
@login_required
def clear_history():
    with open(history_path(current_user.username), 'w') as f:
        json.dump([], f)
    return jsonify({'status': 'cleared'})

# ─────────────────────────────────────────────────────────────
#  EXPORT CSV
# ─────────────────────────────────────────────────────────────
@app.route('/export/csv')
@login_required
def export_csv():
    history = load_history(current_user.username)
    if not history:
        flash('No history to export.', 'error')
        return redirect(url_for('index'))

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Timestamp','Article (preview)','Verdict','Fake %','Real %','Confidence %','Model'])
    for session_entry in history:
        for r in session_entry.get('results',[]):
            writer.writerow([
                session_entry['timestamp'],
                r['text'][:120].replace('\n',' '),
                r['label'],
                r['fake_prob'],
                r['real_prob'],
                r['confidence'],
                r.get('model_used',''),
            ])
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'verifai_results_{current_user.username}.csv'
    )

# ─────────────────────────────────────────────────────────────
#  FEEDBACK
# ─────────────────────────────────────────────────────────────
@app.route('/feedback', methods=['POST'])
@login_required
def feedback():
    data = request.get_json()
    entry = {
        'username':        current_user.username,
        'text':            data.get('text',''),
        'predicted_label': data.get('predicted_label',''),
        'correct_label':   data.get('correct_label',''),
        'timestamp':       datetime.now().strftime('%d %b %Y, %I:%M %p'),
    }
    save_feedback(entry)
    return jsonify({'status': 'saved'})

# ─────────────────────────────────────────────────────────────
#  ANALYTICS DASHBOARD
# ─────────────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/dashboard/data')
@login_required
def dashboard_data():
    history = load_history(current_user.username)
    # Articles per day
    daily = {}
    for s in history:
        d = s.get('date', s['timestamp'][:11])
        if d not in daily:
            daily[d] = {'fake': 0, 'real': 0}
        daily[d]['fake'] += s['fake_count']
        daily[d]['real'] += s['real_count']

    sorted_dates = sorted(daily.keys())[-14:]  # last 14 days
    chart_labels = sorted_dates
    chart_fake   = [daily[d]['fake'] for d in sorted_dates]
    chart_real   = [daily[d]['real'] for d in sorted_dates]

    # Total stats
    total_fake = sum(s['fake_count'] for s in history)
    total_real = sum(s['real_count'] for s in history)
    total      = total_fake + total_real

    # Avg confidence trend
    conf_trend = [s['avg_confidence'] for s in reversed(history)][-14:]
    conf_dates = [s['timestamp'][:11] for s in reversed(history)][-14:]

    # Model usage
    model_counts = Counter(s.get('model_used','unknown') for s in history)

    # Word frequency from all FAKE results
    fake_words = Counter()
    real_words = Counter()
    for s in history:
        for r in s.get('results', []):
            words = clean_text(r.get('text','')).split()
            if r['label'] == 'FAKE':
                fake_words.update(words)
            else:
                real_words.update(words)

    return jsonify({
        'chart_labels': chart_labels,
        'chart_fake':   chart_fake,
        'chart_real':   chart_real,
        'total_fake':   total_fake,
        'total_real':   total_real,
        'total':        total,
        'conf_trend':   conf_trend,
        'conf_dates':   conf_dates,
        'model_counts': dict(model_counts),
        'fake_words':   fake_words.most_common(30),
        'real_words':   real_words.most_common(30),
    })

# ─────────────────────────────────────────────────────────────
#  ADMIN PANEL
# ─────────────────────────────────────────────────────────────
def admin_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin_user:
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated

@app.route('/admin')
@login_required
@admin_required
def admin():
    return render_template('admin.html')

@app.route('/admin/data')
@login_required
@admin_required
def admin_data():
    users     = load_users()
    feedback  = load_feedback()
    models    = list_models()

    user_stats = []
    for username, udata in users.items():
        hist = load_history(username)
        total_analyses = sum(s['total'] for s in hist)
        user_stats.append({
            'username':       username,
            'is_admin':       udata.get('is_admin', False),
            'created_at':     udata.get('created_at',''),
            'total_sessions': len(hist),
            'total_analyses': total_analyses,
            'last_active':    hist[0]['timestamp'] if hist else 'Never',
        })

    total_fake     = sum(s['fake_count'] for u in users for s in load_history(u))
    total_real     = sum(s['real_count']  for u in users for s in load_history(u))
    pending_fb     = [x for x in feedback if x['predicted_label'] != x['correct_label']]

    return jsonify({
        'user_stats':    user_stats,
        'models':        models,
        'feedback':      feedback[-20:],
        'feedback_count': len(pending_fb),
        'total_fake':    total_fake,
        'total_real':    total_real,
        'total_users':   len(users),
    })

@app.route('/admin/retrain', methods=['POST'])
@login_required
@admin_required
def admin_retrain():
    """Retrain models incorporating user feedback corrections."""
    import subprocess
    try:
        result = subprocess.run(
            ['python', 'train_model.py'],
            capture_output=True, text=True, timeout=300
        )
        _model_cache.clear()  # Clear cache so new models are loaded
        return jsonify({'status': 'success', 'output': result.stdout})
    except subprocess.TimeoutExpired:
        return jsonify({'status': 'error', 'output': 'Retraining timed out (>5 min)'}), 500
    except Exception as e:
        return jsonify({'status': 'error', 'output': str(e)}), 500

@app.route('/admin/user/delete', methods=['POST'])
@login_required
@admin_required
def delete_user():
    data = request.get_json()
    username = data.get('username')
    if username == current_user.username:
        return jsonify({'error': 'Cannot delete yourself'}), 400
    users = load_users()
    if username in users:
        del users[username]
        save_users(users)
    return jsonify({'status': 'deleted'})

@app.route('/models/list')
@login_required
def models_list():
    return jsonify(list_models())

# ─────────────────────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🚀 VerifAI starting...")
    available = list_models()
    if not available:
        print("⚠️  No trained models found. Running train_model.py first...\n")
        import subprocess
        subprocess.run(['python', 'train_model.py'])
    else:
        print(f"✅  {len(available)} model(s) loaded: {[m['name'] for m in available]}")
    print("📌  Default admin login: admin / admin123")
    print("🌐  Open: http://127.0.0.1:5000\n")
    app.run(debug=True)
