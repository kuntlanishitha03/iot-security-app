from flask import Flask, render_template, request, redirect, session, flash, url_for
import sqlite3, os, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from crypto_algorithms import (
    aes_encrypt, aes_decrypt,
    des_encrypt, des_decrypt,
    rsa_encrypt, rsa_decrypt,
    ecc_sign, ecc_verify
)
from crypto_utils import hash_password, verify_password

app = Flask(__name__)
app.secret_key = "cyber_security_key"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- DATABASE ----------------
def get_db():
    return sqlite3.connect("database.db")

def init_db():
    con = get_db()
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        email    TEXT,
        address  TEXT,
        phone    TEXT
    )
    """)
    con.commit()
    con.close()

init_db()

# ---------------- INDEX ----------------
@app.route("/")
def index():
    return render_template("index.html")

# ================= ADMIN =================
@app.route("/admin", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "admin":
            session["admin"] = True
            return redirect("/admin/dashboard")
        flash("Invalid admin credentials")
    return render_template("admin_login.html")

@app.route("/admin/dashboard")
def admin_dashboard():
    if "admin" not in session:
        return redirect("/admin")
    return render_template("admin_dashboard.html")

@app.route("/admin/users")
def manage_users():
    con = get_db()
    users = con.execute("SELECT * FROM users").fetchall()
    con.close()
    return render_template("manage_users.html", users=users)

@app.route("/admin/delete/<int:id>")
def delete_user(id):
    con = get_db()
    con.execute("DELETE FROM users WHERE id=?", (id,))
    con.commit()
    con.close()
    return redirect("/admin/users")

@app.route("/admin/upload", methods=["GET", "POST"])
def upload_dataset():
    preview = None
    columns = None
    if request.method == "POST":
        file = request.files["dataset"]
        os.makedirs("uploads", exist_ok=True)
        file.save("uploads/dataset.csv")
        df = pd.read_csv("uploads/dataset.csv")
        preview = df.head().values.tolist()
        columns = df.columns.tolist()
        flash("Dataset uploaded successfully")
    return render_template("upload_dataset.html", preview=preview, columns=columns)


# ---------- shared preprocessing ----------
def preprocess_data(df):
    label_encoders = {}

    for col in df.columns:
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].mean(), inplace=True)

    target_col = "attack"
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    for col in X.columns:
        if X[col].dtype == "object":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, label_encoders, target_encoder


@app.route("/admin/split")
def split_data():
    df = pd.read_csv("uploads/dataset.csv")
    X, y, scaler, label_encoders, target_encoder = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    os.makedirs("models", exist_ok=True)
    joblib.dump(X_train,        "models/X_train.pkl")
    joblib.dump(X_test,         "models/X_test.pkl")
    joblib.dump(y_train,        "models/y_train.pkl")
    joblib.dump(y_test,         "models/y_test.pkl")
    joblib.dump(scaler,         "models/scaler.pkl")
    joblib.dump(label_encoders, "models/label_encoders.pkl")
    joblib.dump(target_encoder, "models/target_encoder.pkl")

    return render_template(
        "split.html",
        train_rows=X_train.shape[0],
        test_rows=X_test.shape[0],
        status="Data preprocessing completed successfully (nulls cleaned, encoded & scaled)"
    )


@app.route("/admin/train")
def train_models():
    if not os.path.exists("models/X_train.pkl"):
        flash("Run data split first before training")
        return redirect("/admin/split")

    X_train        = joblib.load("models/X_train.pkl")
    X_test         = joblib.load("models/X_test.pkl")
    y_train        = joblib.load("models/y_train.pkl")
    y_test         = joblib.load("models/y_test.pkl")
    target_encoder = joblib.load("models/target_encoder.pkl")

    svm = SVC(kernel="rbf", probability=True)
    rf  = RandomForestClassifier(n_estimators=100, random_state=42)
    lr  = LogisticRegression(max_iter=1000)
    gb  = GradientBoostingClassifier(n_estimators=100, random_state=42)
    nb  = GaussianNB()

    svm.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    gb.fit(X_train, y_train)
    nb.fit(X_train, y_train)

    svm_acc = accuracy_score(y_test, svm.predict(X_test))
    rf_acc  = accuracy_score(y_test, rf.predict(X_test))
    lr_acc  = accuracy_score(y_test, lr.predict(X_test))
    gb_acc  = accuracy_score(y_test, gb.predict(X_test))
    nb_acc  = accuracy_score(y_test, nb.predict(X_test))

    os.makedirs("models", exist_ok=True)
    joblib.dump(svm, "models/svm.pkl")
    joblib.dump(rf,  "models/rf.pkl")
    joblib.dump(lr,  "models/lr.pkl")
    joblib.dump(gb,  "models/gb.pkl")
    joblib.dump(nb,  "models/nb.pkl")
    joblib.dump(target_encoder, "models/attack_encoder.pkl")

    plt.figure(figsize=(7, 4))
    plt.bar(
        ["SVM", "Random Forest", "Logistic Reg", "Gradient Boost", "Naive Bayes"],
        [svm_acc, rf_acc, lr_acc, gb_acc, nb_acc],
        color=["#378ADD", "#1D9E75", "#BA7517", "#7F77DD", "#D85A30"]
    )
    plt.ylabel("Accuracy")
    plt.title("ML Model Accuracy Comparison")
    plt.tight_layout()
    os.makedirs("static", exist_ok=True)
    plt.savefig("static/accuracy1.png")
    plt.close()

    return render_template(
        "train_models.html",
        svm=round(svm_acc * 100, 2),
        rf=round(rf_acc  * 100, 2),
        lr=round(lr_acc  * 100, 2),
        gb=round(gb_acc  * 100, 2),
        nb=round(nb_acc  * 100, 2)
    )

@app.route("/admin/logout")
def admin_logout():
    session.clear()
    return redirect("/")


# ================= USER =================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        hashed_pw = hash_password(request.form["password"])
        try:
            con = get_db()
            con.execute(
                "INSERT INTO users(username,password,email,address,phone) VALUES (?,?,?,?,?)",
                (request.form["username"], hashed_pw,
                 request.form["email"], request.form["address"], request.form["phone"])
            )
            con.commit()
            con.close()
            flash("Registration successful — please log in")
            return redirect("/login")
        except sqlite3.IntegrityError:
            flash("Username already taken")
    return render_template("user_register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        con = get_db()
        user = con.execute(
            "SELECT * FROM users WHERE username=?",
            (request.form["username"],)
        ).fetchone()
        con.close()
        if user and verify_password(request.form["password"], user[2]):
            session["user"] = user[0]
            return redirect("/dashboard")
        flash("Invalid username or password")
    return render_template("user_login.html")


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")
    return render_template("dashboard.html")


@app.route("/crypto", methods=["GET", "POST"])
def crypto():
    result = None
    if request.method == "POST":
        data = request.form["data"]
        aes = aes_encrypt(data)
        des = des_encrypt(data)
        rsa = rsa_encrypt(data)
        ecc = ecc_sign(data)
        result = {"AES": aes, "DES": des, "RSA": rsa, "ECC": ecc}
    return render_template("crypto.html", result=result)


@app.route("/crypto/verify", methods=["POST"])
def crypto_verify():
    plaintext  = request.form.get("plaintext", "")
    signature  = request.form.get("signature", "")
    public_key = request.form.get("public_key", "")
    valid = False
    if plaintext and signature and public_key:
        valid = ecc_verify(plaintext, signature, public_key)
    return render_template("crypto.html", result=None, verify_result=valid)


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    if "user" not in session:
        return redirect("/login")

    prediction_result = None
    recommendations   = []
    alert             = False
    error             = None
    sender_ip         = None   # initialised here so GET renders cleanly

    if request.method == "POST":

        # Capture the raw IP before encoding — this is what we display in the alert
        sender_ip = request.form.get("sender_address", "unknown")

        required = ["models/rf.pkl", "models/scaler.pkl",
                    "models/label_encoders.pkl", "models/attack_encoder.pkl"]
        missing = [f for f in required if not os.path.exists(f)]
        if missing:
            error = "Models not trained yet. Ask an admin to run Upload → Split → Train first."
            return render_template(
                "user_dashboard.html",
                prediction=None, recommendations=[], alert=False,
                error=error, sender_address=sender_ip
            )

        label_encoders = joblib.load("models/label_encoders.pkl")
        attack_encoder = joblib.load("models/attack_encoder.pkl")
        rf_model       = joblib.load("models/rf.pkl")
        scaler         = joblib.load("models/scaler.pkl")

        # Encode sender_address using the label encoder saved at training time
        if "sender_address" in label_encoders:
            le_ip = label_encoders["sender_address"]
            try:
                sender_encoded = int(le_ip.transform([sender_ip])[0])
            except ValueError:
                sender_encoded = 0   # unseen IP — fall back to 0
        else:
            sender_encoded = 0

        # Feature order must match dataset.py (10 features)
        input_data = [[
            int(request.form.get("packet_size",      500)),
            int(request.form.get("protocol",           1)),
            int(request.form.get("auth_failed",         0)),
            float(request.form.get("request_rate",    50)),
            int(request.form.get("encrypted",           1)),
            sender_encoded,
            float(request.form.get("throughput",     50.0)),
            int(request.form.get("packets_dropped",     0)),
            float(request.form.get("delay_time",      0.1)),
            int(request.form.get("packets_received", 1000)),
        ]]

        input_scaled = scaler.transform(input_data)
        pred_class   = rf_model.predict(input_scaled)
        attack_type  = attack_encoder.inverse_transform(pred_class)[0]

        recs_map = {
            "Normal":     [
                "Network activity appears normal",
                "Continue monitoring system traffic",
                "Maintain firewall protection",
                "Keep security patches updated",
            ],
            "DDoS":       [
                "Block suspicious IP addresses immediately",
                "Enable DDoS protection and rate limiting",
                "Scale network bandwidth temporarily",
                "Contact your ISP for upstream filtering",
            ],
            "MITM":       [
                "Enable SSL/TLS encryption on all channels",
                "Verify certificate authenticity",
                "Monitor suspicious network routing",
                "Use VPN for secure communication",
            ],
            "Spoofing":   [
                "Enable IP verification and packet filtering",
                "Use strong authentication mechanisms",
                "Monitor abnormal device identities",
                "Deploy ARP inspection on switches",
            ],
            "BruteForce": [
                "Lock accounts after multiple failures",
                "Enable CAPTCHA protection",
                "Apply strong password policies",
                "Monitor and alert on auth logs",
            ],
            "Malware":    [
                "Isolate the infected device immediately",
                "Run malware scanning tools",
                "Update antivirus signatures",
                "Block suspicious outbound connections",
            ],
        }

        alert             = attack_type != "Normal"
        prediction_result = (
            "Normal Network Traffic" if attack_type == "Normal"
            else f"Attack Detected: {attack_type}"
        )
        recommendations = recs_map.get(
            attack_type,
            ["Investigate suspicious activity",
             "Monitor logs carefully",
             "Notify system administrator"]
        )

    return render_template(
        "user_dashboard.html",
        prediction=prediction_result,
        recommendations=recommendations,
        alert=alert,
        error=error,
        sender_address=sender_ip   # displayed inside the alert banner
    )


@app.route("/analysis")
def analysis():
    columns = {
        "packet_size":      "Size of transmitted data packet (bytes)",
        "protocol":         "Communication protocol (0=TCP, 1=UDP, 2=ICMP)",
        "auth_failed":      "Authentication failure flag (0=No, 1=Yes)",
        "request_rate":     "Requests per second from the device",
        "encrypted":        "Encryption enabled (0=No, 1=Yes)",
        "sender_address":   "Source IP address of the device",
        "throughput":       "Network throughput in Mbps",
        "packets_dropped":  "Number of dropped packets",
        "delay_time":       "Packet delay time in seconds",
        "packets_received": "Total packets received",
    }
    return render_template("analysis.html", columns=columns)


@app.route("/profile")
def profile():
    if "user" not in session:
        return redirect("/login")
    con = get_db()
    user = con.execute("SELECT * FROM users WHERE id=?", (session["user"],)).fetchone()
    con.close()
    return render_template("profile.html", user=user)


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)