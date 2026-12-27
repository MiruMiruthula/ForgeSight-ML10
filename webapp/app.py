import io
import os
import re
import secrets
import threading
import time
from functools import wraps

import pandas as pd
from flask import (Flask, Response, abort, flash, redirect, render_template, request,
                   session, url_for)
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash, generate_password_hash

from ml import config, evaluate, features, predict, train
from ml.simulate import COLUMNS, simulate

from . import db

MAX_TRACE_ROWS, MAX_TRAIN_ROWS = 20_000, 80_000
DECISIONS = {"confirm": "Inspection confirmed", "force": "Inspect (manual request)",
             "dismiss": "Dismissed by technician", "done": "Inspection completed", "clear": "Override removed"}
_lock = threading.RLock()
_cache = {}
_fails = {}


def state():
    """Model, data and latest statuses, rebuilt only when the model file changes."""
    with _lock:
        mtime = (config.MODEL_DIR / "model.joblib").stat().st_mtime_ns
        if _cache.get("mtime") != mtime:
            bundle = predict.load()
            raw = pd.read_csv(config.DATA_DIR / "active_data.csv")
            built = features.build(raw, bundle["meta"]["horizon_hours"])
            built["score"] = bundle["model"].score(built)
            built["risk"] = predict.probability(bundle, built)
            built.loc[built["maintenance_event"] == "corrective", "risk"] = float("nan")
            _cache.update(mtime=mtime, bundle=bundle, built=built, status=predict.assess(bundle, built))
        return _cache


def evaluation_frame(s):
    """The part of the data the model never trained or tuned on."""
    meta, df = s["bundle"]["meta"], s["built"]
    later = df["timestamp"] >= pd.Timestamp(meta["split"]["validation_before"])
    return df[later | df["machine_id"].isin(meta["held_out"])]


def machine_statuses(s):
    version = s["bundle"]["meta"]["version"]
    latest = {}
    for r in db.query("SELECT * FROM overrides WHERE model_version=? ORDER BY id", (version,)):
        latest[r["machine_id"]] = r
    out = []
    for item in s["status"]:
        item = dict(item)
        o = latest.get(item["machine_id"])
        item["override"] = None
        if o and o["decision"] != "clear":
            item["override"] = {"text": DECISIONS[o["decision"]], "by": o["username"], "at": o["at"],
                                "note": o["note"], "decision": o["decision"]}
        out.append(item)
    return out


def queue_for(statuses, tech_hours, each):
    slots = int(tech_hours // each)
    wanted = [m for m in statuses
              if (m["override"] or {}).get("decision") not in ("dismiss", "done")
              and (m["level"] == "Inspect" or (m["override"] or {}).get("decision") in ("confirm", "force"))]
    wanted.sort(key=lambda m: (not m["override"], -(m["risk"] or 0)))
    return [dict(m, slot="Scheduled today" if i < slots else "Waiting: no technician hours left")
            for i, m in enumerate(wanted)]


def number(name, default, low, high):
    try:
        value = float(request.args.get(name, default))
    except ValueError:
        return default
    return min(high, max(low, value)) if value == value else default


def create_app():
    app = Flask(__name__)
    hosted = bool(os.environ.get("RENDER"))
    secret = os.environ.get("SECRET_KEY")
    admin_password = os.environ.get("ADMIN_PASSWORD")
    if hosted and (not secret or not admin_password or len(admin_password) < 8):
        raise RuntimeError("Set SECRET_KEY and ADMIN_PASSWORD (8+ characters) in Render's Environment tab.")
    if not admin_password:
        admin_password = secrets.token_urlsafe(9)
        print(f"ADMIN_PASSWORD not set. Temporary admin password: {admin_password}")
    app.config.update(SECRET_KEY=secret or secrets.token_hex(32), SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=hosted,
                      MAX_CONTENT_LENGTH=8 * 1024 * 1024)
    if hosted:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    demo = os.environ.get("DEMO_LOGIN", "1") == "1"
    db.init(admin_password, demo)
    if not (config.MODEL_DIR / "model.joblib").exists():
        train.save(train.train()[0], simulate())
    app.teardown_appcontext(db.close)
    app.jinja_env.globals["art"] = lambda mid: sum(map(ord, mid)) % 3 + 1

    def user():
        if "uid" not in session:
            return None
        rows = db.query("SELECT id,username,role FROM users WHERE id=?", (session["uid"],))
        return rows[0] if rows else None

    def login_required(role=None):
        def wrap(view):
            @wraps(view)
            def inner(*a, **k):
                u = user()
                if not u:
                    flash("Please sign in to continue.")
                    return redirect(url_for("admin_login" if role == "admin" else "login"))
                if role and u["role"] != role:
                    abort(403)
                return view(*a, **k)
            return inner
        return wrap

    @app.context_processor
    def inject():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        meta = state()["bundle"]["meta"]
        return {"me": user(), "csrf": session["csrf"], "meta": meta, "demo": demo,
                "synthetic": "synthetic" in meta["source"]}

    @app.before_request
    def check_csrf():
        if request.method == "POST":
            sent = request.form.get("csrf", "")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                abort(400, "Your form expired. Go back, reload the page and try again.")

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self'; "
                                                   "style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        return resp

    for code, text in ((400, "That request could not be processed."), (403, "You do not have access to this page."),
                       (404, "We could not find that page."), (413, "That file is too large (8 MB limit)."),
                       (500, "Something went wrong on our side.")):
        def handler(err, code=code, text=text):
            detail = getattr(err, "description", "") if code == 400 else ""
            return render_template("error.html", code=code, text=detail or text), code
        app.register_error_handler(code, handler)

    # ---------- public pages ----------
    @app.get("/")
    def home():
        s = state()
        return render_template("home.html", count=len(s["status"]))

    @app.get("/how-it-works")
    def how():
        return render_template("how.html")

    @app.get("/safety")
    def safety():
        return render_template("safety.html")

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "model": state()["bundle"]["meta"]["version"]}

    # ---------- sign in ----------
    def do_login(admin):
        if request.method == "POST":
            name = request.form.get("username", "").strip()[:40]
            key = (request.remote_addr, name.lower())
            recent = [t for t in _fails.get(key, []) if time.time() - t < 300]
            if len(recent) >= 6:
                flash("Too many attempts. Wait five minutes and try again.")
            else:
                rows = db.query("SELECT * FROM users WHERE username=?", (name,))
                ok = bool(rows) and check_password_hash(rows[0]["password"], request.form.get("password", ""))
                if ok and (rows[0]["role"] == "admin") == admin:
                    session.clear()
                    session["uid"] = rows[0]["id"]
                    _fails.pop(key, None)
                    db.audit(name, "sign in")
                    return redirect(url_for("admin_home" if admin else "dashboard"))
                _fails[key] = recent + [time.time()]
                flash("Wrong username or password for this sign-in page.")
        return render_template("login.html", admin=admin)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        return do_login(False)

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        return do_login(True)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            name = request.form.get("username", "").strip()
            pw = request.form.get("password", "")
            if not re.fullmatch(r"[A-Za-z0-9_.\-]{3,30}", name):
                flash("Username: 3 to 30 letters, digits, dot, dash or underscore.")
            elif len(pw) < 8:
                flash("Password must be at least 8 characters.")
            elif db.query("SELECT 1 FROM users WHERE lower(username)=lower(?)", (name,)):
                flash("That username is taken.")
            elif db.query("SELECT COUNT(*) c FROM users")[0]["c"] >= 500:
                flash("Registration is full. Ask the administrator.")
            else:
                db.execute("INSERT INTO users(username,password,role,created) VALUES(?,?,'user',?)",
                           (name, generate_password_hash(pw), db.now()))
                db.audit(name, "register")
                flash("Account created. Sign in to continue.")
                return redirect(url_for("login"))
        return render_template("register.html")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("home"))

    # ---------- user pages ----------
    @app.get("/dashboard")
    @login_required()
    def dashboard():
        statuses = machine_statuses(state())
        counts = {k: sum(m["level"] == k for m in statuses) for k in ("Inspect", "Watch", "Normal", "Serviced")}
        return render_template("dashboard.html", machines=statuses, counts=counts,
                               queue=queue_for(statuses, config.TECH_HOURS_PER_DAY, config.HOURS_PER_INSPECTION))

    @app.get("/machines")
    @login_required()
    def machines():
        return render_template("machines.html", machines=sorted(machine_statuses(state()),
                                                                key=lambda m: m["machine_id"]))

    def series(g, points=600):
        g = g.tail(points)
        def clean(col, digits):
            return [None if pd.isna(v) else round(float(v), digits) for v in g[col]]
        return {"time": g["timestamp"].dt.strftime("%d %b %y %H:%M").tolist(),
                "temperature": clean("temperature", 1), "vibration": clean("vibration", 2),
                "risk": clean("risk", 3),
                "event": g["maintenance_event"].tolist()}

    @app.get("/machines/<mid>")
    @login_required()
    def machine(mid):
        s = state()
        item = next((m for m in machine_statuses(s) if m["machine_id"] == mid), None) or abort(404)
        g = s["built"][s["built"]["machine_id"] == mid]
        events = g[g["maintenance_event"] != "none"].tail(10).iloc[::-1]
        history = db.query("SELECT * FROM overrides WHERE machine_id=? ORDER BY id DESC LIMIT 20", (mid,))
        return render_template("machine.html", m=item, data=series(g), history=history,
                               events=events.to_dict("records"), decisions=DECISIONS)

    @app.get("/alerts")
    @login_required()
    def alerts():
        statuses = machine_statuses(state())
        shown = [m for m in statuses if m["level"] != "Normal" or m["override"]]
        return render_template("alerts.html", machines=shown)

    @app.post("/override/<mid>")
    @login_required()
    def override(mid):
        s = state()
        if mid not in {m["machine_id"] for m in s["status"]}:
            abort(404)
        decision = request.form.get("decision")
        if decision not in DECISIONS:
            abort(400)
        note = request.form.get("note", "").strip()[:200]
        name = user()["username"]
        db.execute("INSERT INTO overrides(at,username,machine_id,decision,note,model_version) VALUES(?,?,?,?,?,?)",
                   (db.now(), name, mid, decision, note, s["bundle"]["meta"]["version"]))
        db.audit(name, "override", f"{mid}: {DECISIONS[decision]}")
        flash(f"{mid}: {DECISIONS[decision]}. Recorded in the audit log.")
        return redirect(url_for("machine", mid=mid))

    @app.get("/schedule")
    @login_required()
    def schedule():
        s = state()
        hours = number("hours", config.TECH_HOURS_PER_DAY, 0, 80)
        each = number("each", config.HOURS_PER_INSPECTION, 0.5, 8)
        c_i = number("ci", config.COST_INSPECTION, 0, 1e6)
        c_f = number("cf", config.COST_FAILURE, 0, 1e7)
        frame = evaluation_frame(s)
        use = frame[frame["usable"]]
        bundle = s["bundle"]
        meta = bundle["meta"]
        points = evaluate.alert_points(use, use["score"], bundle["threshold"])
        common = dict(hours_each=each, cost_inspection=c_i, cost_failure=c_f, horizon=meta["horizon_hours"])
        result = evaluate.schedule(frame, points, tech_hours=hours, **common)
        compare = []
        for n in range(0, 7):
            r = evaluate.schedule(frame, points, tech_hours=n * each, **common)
            compare.append({"hours": n * each, "caught": r["caught"], "missed": r["missed"],
                            "inspections": r["inspections"], "cost": r["cost"]})
        return render_template("schedule.html", r=result, compare=compare, hours=hours, each=each, ci=c_i, cf=c_f,
                               queue=queue_for(machine_statuses(s), hours, each), recent=result["rows"][-40:][::-1])

    @app.get("/replay")
    @login_required()
    def replay():
        s = state()
        ids = sorted(s["built"]["machine_id"].unique())
        mid = request.args.get("machine", ids[0])
        if mid not in ids:
            abort(404)
        frame = evaluation_frame(s)
        g = frame[frame["machine_id"] == mid]
        data = series(g, 1500)
        data["alert"] = [bool(v >= s["bundle"]["threshold"]) for v in g.tail(1500)["score"]]
        return render_template("replay.html", ids=ids, mid=mid, data=data)

    def read_csv(field, max_rows):
        f = request.files.get(field)
        if not f or not f.filename.lower().endswith(".csv"):
            raise ValueError("Choose a .csv file.")
        try:
            df = pd.read_csv(f.stream, nrows=max_rows + 1)
        except Exception:
            raise ValueError("That file could not be read as CSV.")
        if len(df) > max_rows:
            raise ValueError(f"Too many rows. The limit is {max_rows:,}.")
        if df.empty:
            raise ValueError("The file has no rows.")
        return df

    @app.route("/analyze", methods=["GET", "POST"])
    @login_required()
    def analyze():
        results = None
        if request.method == "POST":
            try:
                bundle = state()["bundle"]
                built = features.build(read_csv("trace", MAX_TRACE_ROWS), bundle["meta"]["horizon_hours"])
                results = predict.assess(bundle, built)
                db.audit(user()["username"], "analyze trace", f"{len(built)} rows")
            except ValueError as e:
                flash(str(e))
        return render_template("analyze.html", results=results, columns=COLUMNS)

    @app.get("/sample-trace.csv")
    @login_required()
    def sample_trace():
        df = simulate(n_machines=1, n_days=40, seed=999, start="2027-01-01")
        df["machine_id"] = "NEW-01"
        df["maintenance_event"], df["fault_date"] = "none", pd.NaT
        return Response(df.to_csv(index=False), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=new_machine_trace.csv"})

    @app.get("/performance")
    @login_required()
    def performance():
        return render_template("performance.html")

    # ---------- admin ----------
    @app.get("/admin")
    @login_required("admin")
    def admin_home():
        counts = {t: db.query(f"SELECT COUNT(*) c FROM {t}")[0]["c"] for t in ("users", "overrides", "audit")}
        return render_template("admin.html", counts=counts)

    @app.route("/admin/data", methods=["GET", "POST"])
    @login_required("admin")
    def admin_data():
        if request.method == "POST":
            try:
                horizon = int(request.form.get("horizon", config.HORIZON_HOURS))
                if not 4 <= horizon <= 500:
                    raise ValueError("Horizon must be between 4 and 500 operating hours.")
                if request.form.get("action") == "reset":
                    raw, source = simulate(), "built-in synthetic simulator"
                else:
                    raw, source = read_csv("data", MAX_TRAIN_ROWS), "uploaded CSV"
                if not _lock.acquire(blocking=False):
                    raise ValueError("The system is busy. Try again in a moment.")
                try:
                    bundle, _ = train.train(raw, horizon, source)
                    train.save(bundle, raw)
                    _cache.clear()
                finally:
                    _lock.release()
                db.audit(user()["username"], "retrain", f"{source}, horizon {horizon}")
                flash("Model retrained. New version: " + bundle["meta"]["version"])
                return redirect(url_for("performance"))
            except ValueError as e:
                flash(str(e))
        return render_template("admin_data.html", columns=COLUMNS, max_rows=MAX_TRAIN_ROWS)

    @app.get("/admin/data.csv")
    @login_required("admin")
    def admin_download():
        return Response((config.DATA_DIR / "active_data.csv").read_bytes(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=active_data.csv"})

    @app.route("/admin/users", methods=["GET", "POST"])
    @login_required("admin")
    def admin_users():
        if request.method == "POST":
            uid = request.form.get("id", type=int)
            row = db.query("SELECT username FROM users WHERE id=? AND role='user'", (uid,))
            if row:
                db.execute("DELETE FROM users WHERE id=?", (uid,))
                db.audit(user()["username"], "delete user", row[0]["username"])
                flash("User removed.")
            return redirect(url_for("admin_users"))
        return render_template("admin_users.html",
                               users=db.query("SELECT id,username,role,created FROM users ORDER BY id"))

    @app.get("/admin/audit")
    @login_required("admin")
    def admin_audit():
        return render_template("admin_audit.html", rows=db.query("SELECT * FROM audit ORDER BY id DESC LIMIT 300"))

    return app
