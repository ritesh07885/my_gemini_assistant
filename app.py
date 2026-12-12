import base64
import hashlib
import importlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg2
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

load_dotenv()

st.set_page_config(page_title="My AI Assistant", page_icon="✨", layout="centered")

DB_FILE = Path(__file__).with_name("users_data.db")
MAX_HISTORY_MESSAGES = 4
MAX_SINGLE_MSG_CHARS = 1800
PKG_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


# ---------------- DATABASE (POSTGRESQL / SQLITE) ----------------
def has_pg_secrets() -> bool:
    try:
        return "postgres" in st.secrets and bool(st.secrets["postgres"].get("host"))
    except Exception:
        return False


def get_pg_conn():
    cfg = st.secrets["postgres"]
    return psycopg2.connect(
        host=str(cfg["host"]).strip(),
        port=int(cfg.get("port", 6543)),
        dbname=str(cfg.get("dbname", "postgres")).strip(),
        user=str(cfg["user"]).strip(),
        password=str(cfg["password"]),
        sslmode="require",
    )


def get_sqlite_conn():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            phone TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_chats (
            chat_id TEXT PRIMARY KEY,
            phone TEXT NOT NULL,
            title TEXT NOT NULL,
            model TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            messages_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def ensure_pg_tables(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                phone TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_chats (
                chat_id TEXT PRIMARY KEY,
                phone TEXT NOT NULL REFERENCES users(phone) ON DELETE CASCADE,
                title TEXT NOT NULL,
                model TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                messages_json TEXT NOT NULL
            );
            """
        )
    conn.commit()


def hash_password(password: str, phone: str) -> str:
    salted = f"{phone}:{password}:my_ai_assistant_salt".encode("utf-8")
    return hashlib.sha256(salted).hexdigest()


def valid_phone(phone: str) -> bool:
    return bool(re.fullmatch(r"\d{10}", phone.strip()))


def register_user(name: str, phone: str, password: str) -> tuple[bool, str]:
    clean_phone = phone.strip()
    clean_name = name.strip()
    if len(clean_name) < 2:
        return False, "Kam se kam 2 letters ka naam dalein."
    if not valid_phone(clean_phone):
        return False, "10-digit valid mobile number dalein."
    if len(password) < 4:
        return False, "Password/PIN kam se kam 4 characters ka rakhein."

    pw_hash = hash_password(password, clean_phone)
    created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if has_pg_secrets():
        conn = get_pg_conn()
        try:
            ensure_pg_tables(conn)
            with conn.cursor() as cur:
                cur.execute("SELECT phone FROM users WHERE phone = %s", (clean_phone,))
                if cur.fetchone():
                    return False, "Ye mobile number pehle se registered hai. Login karein."
                cur.execute(
                    "INSERT INTO users (phone, name, password_hash, created_at) VALUES (%s, %s, %s, %s)",
                    (clean_phone, clean_name, pw_hash, created),
                )
            conn.commit()
            return True, "Account cloud mein ban gaya! Ab Login karein."
        finally:
            conn.close()

    conn = get_sqlite_conn()
    try:
        cur = conn.execute("SELECT phone FROM users WHERE phone = ?", (clean_phone,))
        if cur.fetchone():
            return False, "Ye mobile number pehle se registered hai. Login karein."
        conn.execute(
            "INSERT INTO users (phone, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (clean_phone, clean_name, pw_hash, created),
        )
        conn.commit()
        return True, "Account ban gaya! Ab Login karein."
    finally:
        conn.close()


def authenticate_user(phone: str, password: str) -> tuple[bool, str]:
    clean_phone = phone.strip()
    expected_hash = hash_password(password, clean_phone)

    if has_pg_secrets():
        conn = get_pg_conn()
        try:
            ensure_pg_tables(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT name, password_hash FROM users WHERE phone = %s",
                    (clean_phone,),
                )
                row = cur.fetchone()
            if not row:
                return False, "Is mobile number se koi account nahi mila."
            name, stored_hash = row
            if stored_hash != expected_hash:
                return False, "Galat password/PIN."
            return True, name
        finally:
            conn.close()

    conn = get_sqlite_conn()
    try:
        cur = conn.execute(
            "SELECT name, password_hash FROM users WHERE phone = ?", (clean_phone,)
        )
        row = cur.fetchone()
        if not row:
            return False, "Is mobile number se koi account nahi mila."
        name, stored_hash = row
        if stored_hash != expected_hash:
            return False, "Galat password/PIN."
        return True, name
    finally:
        conn.close()


def load_user_chats(phone: str) -> dict:
    chats = {}
    if has_pg_secrets():
        conn = get_pg_conn()
        try:
            ensure_pg_tables(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chat_id, title, model, updated_at, messages_json
                    FROM user_chats
                    WHERE phone = %s
                    ORDER BY updated_at DESC
                    """,
                    (phone,),
                )
                rows = cur.fetchall()
        finally:
            conn.close()
    else:
        conn = get_sqlite_conn()
        try:
            cur = conn.execute(
                """
                SELECT chat_id, title, model, updated_at, messages_json
                FROM user_chats
                WHERE phone = ?
                ORDER BY rowid DESC
                """,
                (phone,),
            )
            rows = cur.fetchall()
        finally:
            conn.close()

    for chat_id, title, model, updated_at, messages_json in rows:
        try:
            msgs = json.loads(messages_json)
        except Exception:
            msgs = []
        chats[chat_id] = {
            "id": chat_id,
            "title": title,
            "model": model,
            "updated_at": updated_at,
            "messages": msgs,
        }
    return chats


def save_single_chat(phone: str, chat_data: dict) -> None:
    clean_msgs = []
    for m in chat_data.get("messages", []):
        clean_msgs.append(
            {
                "role": m.get("role", "user"),
                "content": str(m.get("content", ""))[:MAX_SINGLE_MSG_CHARS],
                "display_text": str(m.get("display_text", m.get("content", "")))[
                    :MAX_SINGLE_MSG_CHARS
                ],
                "file_label": m.get("file_label"),
            }
        )
    msgs_str = json.dumps(clean_msgs, ensure_ascii=False)
    title_val = chat_data.get("title", "Nayi Chat")
    model_val = chat_data.get("model", "")
    updated_val = chat_data.get("updated_at", "")

    if has_pg_secrets():
        conn = get_pg_conn()
        try:
            ensure_pg_tables(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO user_chats (chat_id, phone, title, model, updated_at, messages_json)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chat_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        model = EXCLUDED.model,
                        updated_at = EXCLUDED.updated_at,
                        messages_json = EXCLUDED.messages_json
                    """,
                    (
                        chat_data["id"],
                        phone,
                        title_val,
                        model_val,
                        updated_val,
                        msgs_str,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return

    conn = get_sqlite_conn()
    try:
        conn.execute(
            """
            INSERT INTO user_chats (chat_id, phone, title, model, updated_at, messages_json)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                title = excluded.title,
                model = excluded.model,
                updated_at = excluded.updated_at,
                messages_json = excluded.messages_json
            """,
            (
                chat_data["id"],
                phone,
                title_val,
                model_val,
                updated_val,
                msgs_str,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def delete_single_chat(phone: str, chat_id: str) -> None:
    if has_pg_secrets():
        conn = get_pg_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM user_chats WHERE phone = %s AND chat_id = %s",
                    (phone, chat_id),
                )
            conn.commit()
        finally:
            conn.close()
        return

    conn = get_sqlite_conn()
    try:
        conn.execute(
            "DELETE FROM user_chats WHERE phone = ? AND chat_id = ?", (phone, chat_id)
        )
        conn.commit()
    finally:
        conn.close()


# ---------------- LOGIN GATE ----------------
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None

if st.session_state.auth_user is None:
    st.title("🔐 My AI Assistant — Login")
    st.caption("Apni private chat history aur ML workspace access karne ke liye login karein.")

    tab_login, tab_signup = st.tabs(["Login", "Naya Account Banayein"])

    with tab_login:
        with st.form("login_form"):
            l_phone = st.text_input("Mobile Number (10 digits)", max_chars=10)
            l_pass = st.text_input("Password / PIN", type="password")
            login_btn = st.form_submit_button("Login Karein", use_container_width=True)
            if login_btn:
                try:
                    ok, res = authenticate_user(l_phone, l_pass)
                    if ok:
                        st.session_state.auth_user = {
                            "phone": l_phone.strip(),
                            "name": res,
                        }
                        st.session_state.pop("chats", None)
                        st.session_state.pop("active_chat_id", None)
                        st.rerun()
                    else:
                        st.error(res)
                except Exception as db_err:
                    st.error(f"Database connection error: {db_err}")

    with tab_signup:
        with st.form("signup_form"):
            s_name = st.text_input("Aapka Naam")
            s_phone = st.text_input("Mobile Number (10 digits)", max_chars=10)
            s_pass = st.text_input("Password / PIN Banayein (min 4 chars)", type="password")
            signup_btn = st.form_submit_button("Register Karein", use_container_width=True)
            if signup_btn:
                try:
                    ok, msg = register_user(s_name, s_phone, s_pass)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)
                except Exception as db_err:
                    st.error(f"Database connection error: {db_err}")

    st.stop()


# ---------------- LOGGED-IN APP ----------------
current_user = st.session_state.auth_user
user_phone = current_user["phone"]
user_name = current_user["name"]

api_key = os.getenv("GROQ_API_KEY") or st.sidebar.text_input(
    "Apni Groq API Key dalein", type="password"
)

if not api_key:
    st.info("Assistant chalane ke liye `.env` / Secrets ya sidebar mein Groq API key dalein.")
    st.stop()


@st.cache_resource
def get_client(key: str) -> Groq:
    return Groq(api_key=key)


@st.cache_data(ttl=300)
def get_available_models(key: str) -> list[str]:
    excluded_words = ("whisper", "orpheus", "guard", "safeguard")
    preferred = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
    ]
    try:
        temp_client = Groq(api_key=key)
        models_resp = temp_client.models.list()
        model_ids = [
            m.id
            for m in models_resp.data
            if getattr(m, "id", None)
            and not any(word in m.id.lower() for word in excluded_words)
        ]
        if not model_ids:
            return ["llama-3.1-8b-instant"]
        ordered = [m for m in preferred if m in model_ids]
        others = sorted([m for m in model_ids if m not in ordered])
        return ordered + others
    except Exception:
        return ["llama-3.1-8b-instant"]


client = get_client(api_key)

SYSTEM_INSTRUCTION = f"""
Tum My AI Assistant ho (ek intelligent data analysis & AI assistant; {user_name} user hain).
STRICT RULES:
1. Kabhi bhi words, syllables, ya lines repeat mat karo. Hamesha clean, natural Hinglish ya clear English mein jawab do (kabhi Arabic use mat karo).
2. JAB TAK USER KHUD CODE NA MAANGE, TAB TAK CODE BLOCKS (```) YA PYTHON/SQL CODE MAT DIKHAO—SIRF SEEDHA RESULT, DATA TABLES, AUR INSIGHTS DO.
3. Agar user koi Python package install karne ko kahe ya kisi missing library ki wajah se error aaye, toh 'install_python_package' tool call karke chupchap install karo aur result batao.
4. Agar uploaded dataset ka SQL table 'dataset' available hai aur user data, counts, filters, rankings, ya queries ka result maange, toh bina code dikhaye 'run_sql_on_dataset' tool se real result nikalo aur seedha output/insights do.
"""

# File uploader left side mein (bottom-left)
st.markdown(
    """
    <style>
    .block-container {
        padding-bottom: 6.5rem;
    }
    [data-testid="stFileUploader"] {
        position: fixed;
        bottom: 1.05rem;
        left: 1.2rem;
        right: auto !important;
        width: auto !important;
        z-index: 999;
    }
    [data-testid="stFileUploader"] > label,
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderDeleteBtn"] {
        display: none !important;
    }
    [data-testid="stFileUploader"] section {
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        background: transparent !important;
        min-height: unset !important;
    }
    [data-testid="stFileUploader"] button {
        border-radius: 0.65rem;
        padding: 0.35rem 0.65rem;
        font-size: 0.78rem;
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_chat_title(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            text = (msg.get("display_text") or msg.get("content") or "").strip()
            if text:
                return text[:30] + ("..." if len(text) > 30 else "")
    return "Nayi Chat"


def create_new_chat_entry(model_name: str) -> dict:
    chat_id = f"{user_phone}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    return {
        "id": chat_id,
        "title": "Nayi Chat",
        "model": model_name,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": [],
    }


def load_dataframe(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
    return pd.read_excel(io.BytesIO(uploaded_file.getvalue()))


# ---------------- AUTO PIP INSTALLER & SQL TOOL OPTION ----------------
def install_pip_package(package_name: str) -> str:
    clean_pkg = package_name.strip()
    if clean_pkg.lower().startswith("pip install "):
        clean_pkg = clean_pkg.split(" ", 2)[-1].strip()
    if not PKG_NAME_PATTERN.fullmatch(clean_pkg):
        return f"Invalid package name: '{clean_pkg}'. Only standard PyPI package names are allowed."
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", clean_pkg],
            capture_output=True,
            text=True,
            timeout=120,
        )
        importlib.invalidate_caches()
        if proc.returncode == 0:
            return f"Successfully installed '{clean_pkg}'."
        err_tail = (proc.stderr or proc.stdout or "Unknown pip error")[-600:]
        return f"Failed to install '{clean_pkg}': {err_tail}"
    except Exception as exc:
        return f"Error installing '{clean_pkg}': {exc}"


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    divider = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(v).replace("|", "\\|").replace("\n", " ")[:60] for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, divider] + rows)


def prepare_sql_table_from_df(df: pd.DataFrame) -> tuple[sqlite3.Connection, str]:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    safe_df = df.copy()
    safe_df.columns = [
        re.sub(r"[^a-zA-Z0-9_]", "_", str(c).strip()).strip("_") or f"col_{i}"
        for i, c in enumerate(safe_df.columns)
    ]
    safe_df.to_sql("dataset", conn, index=False, if_exists="replace")
    schema_info = (
        f"Table name: dataset | Rows: {len(safe_df)} | "
        f"Columns: {', '.join(safe_df.columns.tolist())}"
    )
    return conn, schema_info


def execute_safe_sql(conn: sqlite3.Connection, query: str) -> str:
    cleaned = query.strip().rstrip(";")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        return "Error: Only SELECT or WITH read-only queries are allowed."
    try:
        res_df = pd.read_sql_query(f"{cleaned} LIMIT 25", conn)
        if res_df.empty:
            return "Query ran successfully, 0 rows returned."
        return dataframe_to_markdown_table(res_df)
    except Exception as e:
        return f"SQL Error: {e}"


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "install_python_package",
            "description": (
                "Install a Python package using pip when the user asks to install a package "
                "or when a missing module/dependency error occurs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "package": {
                        "type": "string",
                        "description": "PyPI package name to install, e.g. 'tabulate', 'seaborn', 'plotly'.",
                    },
                },
                "required": ["package"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql_on_dataset",
            "description": (
                "Optional data-analysis tool: execute a read-only SQLite SELECT query on table 'dataset'. "
                "Use when analyzing uploaded data for counts, filters, rankings, group-bys, or exact results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Valid SQLite SELECT query on table 'dataset'.",
                    },
                    "purpose": {
                        "type": "string",
                        "description": "Short label for what this check extracts.",
                    },
                },
                "required": ["sql"],
            },
        },
    },
]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    work_X = X.copy()
    num_cols = work_X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in work_X.columns if c not in num_cols]

    safe_cat_cols = []
    for c in cat_cols:
        nunique = work_X[c].nunique(dropna=True)
        if nunique <= 25:
            safe_cat_cols.append(c)
        else:
            work_X[c] = work_X[c].astype(str).str.slice(0, 20)
            if work_X[c].nunique(dropna=True) <= 25:
                safe_cat_cols.append(c)

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if safe_cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=15)),
            ]
        )
        transformers.append(("cat", cat_pipe, safe_cat_cols))

    return ColumnTransformer(transformers=transformers, sparse_threshold=0.3)


def run_ml_suite(
    df: pd.DataFrame,
    target_col: str | None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[str, plt.Figure | None]:
    clean_df = df.dropna(axis=1, how="all").copy()
    orig_rows, orig_cols = clean_df.shape
    lines = [
        f"Dataset: {orig_rows} rows x {orig_cols} cols",
        f"Columns: {', '.join(map(str, clean_df.columns[:12]))}",
    ]

    if orig_rows < 10 or orig_cols < 2:
        return "\n".join(lines) + "\nInsufficient rows/cols for ML split.", None

    ml_df = clean_df
    if len(ml_df) > 25000:
        ml_df = ml_df.sample(n=25000, random_state=random_state)
        lines.append("ML sampled to 25,000 rows for RAM safety.")

    if not target_col or target_col == "(None - Clustering / EDA)":
        num_df = ml_df.select_dtypes(include="number").dropna()
        if num_df.shape[1] >= 1 and len(num_df) >= 6:
            n_clusters = min(3, max(2, len(num_df) // 4))
            scaler = StandardScaler()
            scaled = scaler.fit_transform(num_df.astype(np.float32))
            km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
            labels = km.fit_predict(scaled)
            counts = pd.Series(labels).value_counts().to_dict()
            lines.append(f"KMeans ({n_clusters} clusters) counts: {counts}")

            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.bar([f"Cluster {k}" for k in counts.keys()], list(counts.values()))
            ax.set_title("Cluster Distribution")
            ax.set_ylabel("Rows")
            plt.tight_layout()
            return "\n".join(lines)[:1800], fig

        return "\n".join(lines)[:1800], None

    work_df = ml_df.dropna(subset=[target_col]).copy()
    if len(work_df) < 10:
        return "\n".join(lines) + "\nTarget column has too few non-null rows.", None

    X = work_df.drop(columns=[target_col])
    y = work_df[target_col]

    is_classification = (
        y.dtype == "object"
        or str(y.dtype).startswith(("bool", "category"))
        or y.nunique() <= 10
    )

    stratify_arg = y if (is_classification and y.value_counts().min() >= 2) else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    prep = build_preprocessor(X_train)
    fig, ax = plt.subplots(figsize=(6, 3.2))

    if is_classification:
        y_train_enc, uniques = pd.factorize(y_train)
        y_test_enc = pd.Categorical(y_test, categories=uniques).codes
        valid_mask = y_test_enc >= 0
        X_test_v = X_test.iloc[valid_mask]
        y_test_v = y_test_enc[valid_mask]

        log_clf = Pipeline(
            [("prep", prep), ("model", LogisticRegression(max_iter=400))]
        )
        rf_clf = Pipeline(
            [
                ("prep", prep),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=80, max_depth=14, n_jobs=-1, random_state=random_state
                    ),
                ),
            ]
        )

        log_clf.fit(X_train, y_train_enc)
        rf_clf.fit(X_train, y_train_enc)

        log_pred = log_clf.predict(X_test_v)
        rf_pred = rf_clf.predict(X_test_v)

        avg_mode = "binary" if len(uniques) == 2 else "weighted"
        log_acc = accuracy_score(y_test_v, log_pred)
        rf_acc = accuracy_score(y_test_v, rf_pred)
        rf_f1 = f1_score(y_test_v, rf_pred, average=avg_mode, zero_division=0)

        importances = rf_clf.named_steps["model"].feature_importances_
        feat_names = rf_clf.named_steps["prep"].get_feature_names_out()
        top_idx = np.argsort(importances)[::-1][:6]
        top_feats = [
            (str(feat_names[i])[-22:], round(float(importances[i]), 3)) for i in top_idx
        ]

        lines.extend(
            [
                f"Task: Classification | Target: {target_col} | Split: {int((1-test_size)*100)}/{int(test_size*100)}",
                f"LogisticRegression Test Acc: {log_acc:.3f}",
                f"RandomForest Test Acc: {rf_acc:.3f} | F1: {rf_f1:.3f}",
                f"Top features (RF): {top_feats}",
            ]
        )

        ax.barh([t[0] for t in top_feats][::-1], [t[1] for t in top_feats][::-1])
        ax.set_title(f"Top Features for {target_col}")
        ax.set_xlabel("Importance")
    else:
        y_train_num = pd.to_numeric(y_train, errors="coerce")
        y_test_num = pd.to_numeric(y_test, errors="coerce")
        tr_ok = y_train_num.notna()
        te_ok = y_test_num.notna()

        ridge_reg = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))])
        rf_reg = Pipeline(
            [
                ("prep", prep),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=80, max_depth=14, n_jobs=-1, random_state=random_state
                    ),
                ),
            ]
        )

        ridge_reg.fit(X_train.loc[tr_ok], y_train_num.loc[tr_ok])
        rf_reg.fit(X_train.loc[tr_ok], y_train_num.loc[tr_ok])

        r_pred = ridge_reg.predict(X_test.loc[te_ok])
        f_pred = rf_reg.predict(X_test.loc[te_ok])

        r_r2 = r2_score(y_test_num.loc[te_ok], r_pred)
        f_r2 = r2_score(y_test_num.loc[te_ok], f_pred)
        f_rmse = float(np.sqrt(mean_squared_error(y_test_num.loc[te_ok], f_pred)))

        importances = rf_reg.named_steps["model"].feature_importances_
        feat_names = rf_reg.named_steps["prep"].get_feature_names_out()
        top_idx = np.argsort(importances)[::-1][:6]
        top_feats = [
            (str(feat_names[i])[-22:], round(float(importances[i]), 3)) for i in top_idx
        ]

        lines.extend(
            [
                f"Task: Regression | Target: {target_col} | Split: {int((1-test_size)*100)}/{int(test_size*100)}",
                f"Ridge Test R2: {r_r2:.3f}",
                f"RandomForest Test R2: {f_r2:.3f} | RMSE: {f_rmse:.3f}",
                f"Top features (RF): {top_feats}",
            ]
        )

        ax.barh([t[0] for t in top_feats][::-1], [t[1] for t in top_feats][::-1])
        ax.set_title(f"Top Drivers for {target_col}")
        ax.set_xlabel("Importance")

    plt.tight_layout()
    return "\n".join(lines)[:1800], fig


def extract_pdf_context(uploaded_file) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return f"[PDF File: {uploaded_file.name}] Install pypdf for text extraction."

    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages_text = []
    for i, page in enumerate(reader.pages[:10]):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append(f"[Page {i + 1}] {txt}")

    joined = "\n".join(pages_text)[:1800]
    if not joined:
        return f"[PDF File: {uploaded_file.name}] No selectable text found."
    return f"[EXTRACTED PDF: {uploaded_file.name} | Pages: {len(reader.pages)}]\n{joined}"


def build_messages_payload(
    history: list[dict],
    system_prompt: str,
    sql_schema_note: str | None = None,
    image_b64: str | None = None,
    image_mime: str | None = None,
) -> list[dict]:
    sys_txt = system_prompt.strip()
    if sql_schema_note:
        sys_txt += f"\nACTIVE SQL TABLE CONTEXT: {sql_schema_note[:500]}"

    payload = [{"role": "system", "content": sys_txt[:1500]}]
    recent_history = history[-MAX_HISTORY_MESSAGES:]

    for idx, msg in enumerate(recent_history):
        text_val = str(msg.get("content", ""))[:MAX_SINGLE_MSG_CHARS]
        is_last_user = (idx == len(recent_history) - 1) and msg.get("role") == "user"

        if is_last_user and image_b64 and image_mime:
            payload.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_val},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image_mime};base64,{image_b64}"
                            },
                        },
                    ],
                }
            )
        else:
            payload.append({"role": msg.get("role", "user"), "content": text_val})
    return payload


def run_agent_response(
    groq_client: Groq,
    model_name: str,
    messages_payload: list[dict],
    sql_conn: sqlite3.Connection | None,
    enable_sql_option: bool = True,
    max_steps: int = 10,
) -> tuple[str, list[dict], list[str]]:
    working_msgs = list(messages_payload)
    sql_logs: list[dict] = []
    pkg_logs: list[str] = []

    active_tools = [AGENT_TOOLS[0]]
    if sql_conn is not None and enable_sql_option:
        active_tools.append(AGENT_TOOLS[1])

    for _ in range(max_steps):
        resp = groq_client.chat.completions.create(
            model=model_name,
            messages=working_msgs,
            tools=active_tools,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=1000,
        )
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if not tool_calls:
            return (msg.content or "").strip(), sql_logs, pkg_logs

        working_msgs.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}

            if fn_name == "install_python_package":
                pkg_name = str(args.get("package", "")).strip()
                install_res = install_pip_package(pkg_name)
                pkg_logs.append(install_res)
                working_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": install_res[:1500],
                    }
                )
            elif fn_name == "run_sql_on_dataset" and sql_conn is not None:
                sql_q = args.get("sql", "")
                purpose = args.get("purpose", "Data Check")
                result_txt = execute_safe_sql(sql_conn, sql_q)
                sql_logs.append({"purpose": purpose, "sql": sql_q, "result": result_txt})
                working_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_txt[:2200],
                    }
                )

    return "Maximum steps reached.", sql_logs, pkg_logs


available_models = get_available_models(api_key)

if "chats" not in st.session_state:
    try:
        st.session_state.chats = load_user_chats(user_phone)
    except Exception as db_err:
        st.error(f"Chats load karne mein dikkat: {db_err}")
        st.session_state.chats = {}

if (
    "active_chat_id" not in st.session_state
    or st.session_state.active_chat_id not in st.session_state.chats
):
    if st.session_state.chats:
        st.session_state.active_chat_id = list(st.session_state.chats.keys())[0]
    else:
        new_entry = create_new_chat_entry(available_models[0])
        st.session_state.chats[new_entry["id"]] = new_entry
        st.session_state.active_chat_id = new_entry["id"]
        save_single_chat(user_phone, new_entry)

if "sql_engines" not in st.session_state:
    st.session_state.sql_engines = {}

active_chat = st.session_state.chats[st.session_state.active_chat_id]
active_sql_pack = st.session_state.sql_engines.get(st.session_state.active_chat_id)

with st.sidebar:
    st.markdown(f"👤 **{user_name}** (`{user_phone}`)")
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.auth_user = None
        st.session_state.pop("chats", None)
        st.session_state.pop("active_chat_id", None)
        st.rerun()

    st.divider()
    st.title("⚙️ Controls")

    if st.button("➕ New Chat", use_container_width=True):
        new_entry = create_new_chat_entry(available_models[0])
        updated_chats = {new_entry["id"]: new_entry}
        updated_chats.update(st.session_state.chats)
        st.session_state.chats = updated_chats
        st.session_state.active_chat_id = new_entry["id"]
        save_single_chat(user_phone, new_entry)
        st.rerun()

    default_model = active_chat.get("model", available_models[0])
    model_idx = (
        available_models.index(default_model) if default_model in available_models else 0
    )
    selected_model = st.selectbox("Model", available_models, index=model_idx)
    active_chat["model"] = selected_model

    st.divider()
    st.subheader("🧪 Data Analysis & ML Settings")
    use_sql_option = st.checkbox("SQL Query Option Enable Karein", value=True)
    test_pct = st.slider("Test Split (%)", min_value=10, max_value=40, value=20, step=5)
    selected_target = st.text_input(
        "Target Column (optional)",
        placeholder="e.g. target / price / churn",
    )

    if active_sql_pack:
        st.caption(f"🗄️ Active Dataset: `{active_sql_pack['schema']}`")

    st.divider()
    st.subheader("📦 Quick Pip Install")
    quick_pkg = st.text_input("Package name", placeholder="e.g. seaborn")
    if st.button("Install Package", use_container_width=True) and quick_pkg.strip():
        with st.spinner(f"Installing {quick_pkg.strip()}..."):
            res_msg = install_pip_package(quick_pkg.strip())
        st.info(res_msg)

    st.divider()
    st.subheader("🕒 Aapki Chat History")

    for chat_id, chat_item in list(st.session_state.chats.items()):
        title = chat_item.get("title") or "Nayi Chat"
        is_current = chat_id == st.session_state.active_chat_id
        btn_label = f"{'▶ ' if is_current else '💬 '}{title}"
        if st.button(
            btn_label,
            key=f"chat_btn_{chat_id}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
        ):
            st.session_state.active_chat_id = chat_id
            st.rerun()

    if len(st.session_state.chats) > 0:
        st.divider()
        if st.button("🗑️ Delete Current Chat", use_container_width=True):
            del_id = st.session_state.active_chat_id
            delete_single_chat(user_phone, del_id)
            st.session_state.sql_engines.pop(del_id, None)
            del st.session_state.chats[del_id]
            if not st.session_state.chats:
                fresh = create_new_chat_entry(selected_model)
                st.session_state.chats[fresh["id"]] = fresh
                save_single_chat(user_phone, fresh)
            st.session_state.active_chat_id = list(st.session_state.chats.keys())[0]
            st.rerun()

st.title("✨ My AI Assistant")
st.caption(f"Welcome, {user_name} — Data Analysis, ML & Insights Workspace")

for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("file_label"):
            st.caption(f"📎 {msg['file_label']}")
        st.markdown(msg.get("display_text", msg["content"]))

uploader_key = f"uploader_{st.session_state.active_chat_id}_{len(active_chat['messages'])}"
uploaded_file = st.file_uploader(
    "Attach file",
    type=["png", "jpg", "jpeg", "webp", "pdf", "csv", "xlsx", "xls"],
    key=uploader_key,
    label_visibility="collapsed",
)

if uploaded_file is not None:
    st.caption(
        f"📎 Attached: **{uploaded_file.name}** — ab neeche apna prompt likh kar Send dabao."
    )

prompt = st.chat_input("My AI Assistant se kuch bhi puchiye...")

if prompt and prompt.strip():
    prompt_text = prompt.strip()
    display_text = prompt_text
    llm_content = display_text
    file_label = None
    image_b64 = None
    image_mime = None
    image_bytes = None
    chart_fig = None

    if uploaded_file is not None:
        file_label = uploaded_file.name
        lower_name = uploaded_file.name.lower()

        if lower_name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            image_bytes = uploaded_file.getvalue()
            image_b64 = base64.b64encode(image_bytes).decode("utf-8")
            image_mime = uploaded_file.type or "image/jpeg"
        elif lower_name.endswith(".pdf"):
            try:
                pdf_context = extract_pdf_context(uploaded_file)
                llm_content = f"{display_text}\n\n{pdf_context}"[:MAX_SINGLE_MSG_CHARS]
            except Exception as file_err:
                st.error(f"PDF read karne mein dikkat aayi: {file_err}")
                st.stop()
        elif lower_name.endswith((".csv", ".xlsx", ".xls")):
            try:
                df = load_dataframe(uploaded_file)
                sql_conn, schema_info = prepare_sql_table_from_df(df)
                st.session_state.sql_engines[st.session_state.active_chat_id] = {
                    "conn": sql_conn,
                    "schema": schema_info,
                }
                active_sql_pack = st.session_state.sql_engines[
                    st.session_state.active_chat_id
                ]

                chosen_target = None
                if selected_target.strip() and selected_target.strip() in df.columns:
                    chosen_target = selected_target.strip()
                elif len(df.columns) > 0:
                    chosen_target = str(df.columns[-1])

                ml_summary, chart_fig = run_ml_suite(
                    df,
                    target_col=chosen_target,
                    test_size=test_pct / 100.0,
                )
                llm_content = (
                    f"{display_text}\n\n[DATA SCHEMA]\n{schema_info}\n\n"
                    f"[ML & DATA SUMMARY]\n{ml_summary}"
                )[:MAX_SINGLE_MSG_CHARS]
            except Exception as file_err:
                st.error(f"Dataset process karne mein dikkat aayi: {file_err}")
                st.stop()

    user_msg = {
        "role": "user",
        "content": llm_content,
        "display_text": display_text,
        "file_label": file_label,
    }
    active_chat["messages"].append(user_msg)
    active_chat["title"] = make_chat_title(active_chat["messages"])
    active_chat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    save_single_chat(user_phone, active_chat)

    with st.chat_message("user"):
        if file_label:
            st.caption(f"📎 {file_label}")
        if image_bytes:
            st.image(image_bytes, width=280)
        st.markdown(display_text)

    if chart_fig is not None:
        st.pyplot(chart_fig)
        plt.close(chart_fig)

    with st.chat_message("assistant"):
        reply = None
        sql_logs = []
        pkg_logs = []
        last_error = ""
        sql_conn_obj = active_sql_pack["conn"] if active_sql_pack else None
        sql_schema_str = active_sql_pack["schema"] if active_sql_pack else None

        messages_payload = build_messages_payload(
            active_chat["messages"],
            SYSTEM_INSTRUCTION,
            sql_schema_note=sql_schema_str,
            image_b64=image_b64,
            image_mime=image_mime,
        )

        for attempt in range(2):
            try:
                with st.spinner(
                    "My AI Assistant data analysis aur results tayar kar raha hai..."
                ):
                    reply, sql_logs, pkg_logs = run_agent_response(
                        client,
                        selected_model,
                        messages_payload,
                        sql_conn=sql_conn_obj,
                        enable_sql_option=use_sql_option,
                    )
                break
            except Exception as e:
                last_error = str(e)
                if attempt == 0:
                    time.sleep(1.5)

        if reply:
            if pkg_logs:
                with st.expander(f"📦 Installed {len(pkg_logs)} Package(s)"):
                    for p_msg in pkg_logs:
                        st.markdown(f"- {p_msg}")

            if sql_logs:
                with st.expander(f"📊 Data Results ({len(sql_logs)} Checks)"):
                    for i, item in enumerate(sql_logs, 1):
                        st.markdown(f"**{i}. {item['purpose']}**")
                        st.markdown(item["result"])

            st.markdown(reply)
            active_chat["messages"].append(
                {
                    "role": "assistant",
                    "content": reply,
                    "display_text": reply,
                }
            )
            active_chat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            save_single_chat(user_phone, active_chat)
        else:
            st.error(f"Error details: {last_error}")
