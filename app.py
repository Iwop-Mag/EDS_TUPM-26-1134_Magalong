import os
import json
from flask import (
    Flask, render_template, redirect, url_for,
    flash, send_from_directory, abort
)
from flask_login import (
    LoginManager, login_user, login_required,
    logout_user, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv

from forms import RegisterForm, LoginForm, ActionForm
from models import db, User
from analysis.pipeline import run_pipeline, PipelineError

load_dotenv()

app = Flask(__name__, instance_relative_config=True)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-fallback-change-in-env')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(app.instance_path, 'app.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please sign in to access the protected REN-03 Research Dashboard.'
login_manager.login_message_category = 'warning'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUMMARY_PATH = os.path.join(BASE_DIR, 'outputs', 'tables', 'analysis_summary.json')


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def load_cached_summary():
    if os.path.exists(SUMMARY_PATH):
        try:
            with open(SUMMARY_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None
    return None


@app.context_processor
def inject_global_forms():
    """Make CSRF-protected logout form available in base.html navbar."""
    return {'logout_form': ActionForm()}


@app.route('/')
def home():
    return render_template(
        'home.html',
        student_name='Paul Charles B. Magalong',
        section='BSECE-1C',
        id_number='TUPM-26-1134',
        topic_id='REN-03'
    )


@app.route('/methodology')
def methodology():
    summary = load_cached_summary()
    return render_template('methodology.html', summary=summary)


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    form = RegisterForm()
    if form.validate_on_submit():
        email_clean = form.email.data.strip().lower()
        if User.query.filter_by(email=email_clean).first():
            flash('An account with that email already exists. Please sign in.', 'danger')
            return redirect(url_for('register'))
        hashed_pw = generate_password_hash(form.password.data)
        new_user = User(email=email_clean, password=hashed_pw)
        db.session.add(new_user)
        db.session.commit()
        flash('Account registered successfully! Please sign in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html', form=form)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    form = LoginForm()
    if form.validate_on_submit():
        email_clean = form.email.data.strip().lower()
        user = User.query.filter_by(email=email_clean).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash('Authenticated successfully. Welcome to the REN-03 Research Dashboard.', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid email address or password.', 'danger')
    return render_template('login.html', form=form)


@app.route('/logout', methods=['POST'])
@login_required
def logout():
    form = ActionForm()
    if form.validate_on_submit():
        logout_user()
        return render_template('logout.html')
    flash('Invalid logout request.', 'danger')
    return redirect(url_for('home'))


@app.route('/dashboard')
@login_required
def dashboard():
    run_form = ActionForm()
    summary = load_cached_summary()
    if summary is None:
        try:
            summary = run_pipeline(BASE_DIR)
        except PipelineError as exc:
            flash(f'Data Pipeline Warning: {exc}', 'danger')
        except Exception as exc:
            flash(f'Unexpected processing error: {exc}', 'danger')
    return render_template('dashboard.html', summary=summary, run_form=run_form)


@app.route('/run-analysis', methods=['POST'])
@login_required
def run_analysis():
    form = ActionForm()
    if not form.validate_on_submit():
        flash('Invalid CSRF token for analysis request.', 'danger')
        return redirect(url_for('dashboard'))
    try:
        summary = run_pipeline(BASE_DIR)
        flash(
            f"Pipeline executed in {summary['execution_time_ms']} ms "
            f"({summary['clean_log']['final_clean_rows']} cleaned observations).",
            'success'
        )
    except PipelineError as exc:
        flash(f'Pipeline Validation Error: {exc}', 'danger')
    except Exception as exc:
        flash(f'Unexpected Pipeline Error: {exc}', 'danger')
    return redirect(url_for('dashboard'))


@app.route('/outputs/<kind>/<path:filename>')
@login_required
def protected_output(kind, filename):
    """Serve generated static plots, animations, and tables only to authenticated users."""
    folder_map = {
        'static': os.path.join(BASE_DIR, 'outputs', 'static'),
        'animations': os.path.join(BASE_DIR, 'outputs', 'animations'),
        'tables': os.path.join(BASE_DIR, 'outputs', 'tables')
    }
    target_dir = folder_map.get(kind)
    if not target_dir:
        abort(404)
    return send_from_directory(target_dir, filename)


@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404


if __name__ == '__main__':
    os.makedirs(app.instance_path, exist_ok=True)
    with app.app_context():
        db.create_all()
    app.run(debug=True)