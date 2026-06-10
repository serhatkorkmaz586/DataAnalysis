import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# =========================================================
# SAYFA AYARLARI
# =========================================================
st.set_page_config(
    page_title="Gelir Sınıfı Analiz Paneli",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CSS
# =========================================================
st.markdown(
    """
        <style>
    .stApp {
        background: #020617;
        color: #E2E8F0;
    }

    /* Sağ panel sticky davranışı için */
    [data-testid="column"]:nth-of-type(2) > div {
        position: sticky;
        top: 2rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(148, 163, 184, 0.1);
    }

    span[data-baseweb="tag"] {
        background-color: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 4px !important;
    }

    h1, h2, h3, h4 { color: #F8FAFC !important; letter-spacing: -0.01em; }
    
    .ana-baslik { font-size: 2.1rem; font-weight: 800; color: #F8FAFC; margin-bottom: 0.3rem; }
    .aciklama { color: #94A3B8; font-size: 0.95rem; line-height: 1.5; margin-bottom: 1.5rem; }

    .kart {
        background: linear-gradient(145deg, rgba(30,41,59,0.5) 0%, rgba(15,23,42,0.8) 100%);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(56, 189, 248, 0.15);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .metrik-baslik { color: #94A3B8; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.3rem; }
    .metrik-deger { color: #F8FAFC; font-size: 1.8rem; font-weight: 800; line-height: 1.1; }

    .yorum-kutusu {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-left: 3px solid #38BDF8;
        border-radius: 6px;
        padding: 10px 14px;
        color: #CBD5E1;
        font-size: 0.9rem;
        line-height: 1.5;
        margin: 12px 0;
    }

    .uyari-kutusu {
        background: rgba(120,53,15,0.2);
        border: 1px solid rgba(245,158,11,0.2);
        border-left: 3px solid #F59E0B;
        border-radius: 6px;
        padding: 10px 14px;
        color: #FDE68A;
        font-size: 0.9rem;
        line-height: 1.5;
        margin: 12px 0;
    }

    .blok-baslik {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 1.5rem 0 0.5rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(56, 189, 248, 0.15);
    }

    .ayirici { height: 1px; background: rgba(148,163,184,0.1); margin: 1.2rem 0; }

    .sidebar-title { font-size: 1.2rem; font-weight: 700; color: #F8FAFC; margin-bottom: 0.5rem; }
    .sidebar-text { color: #94A3B8; font-size: 0.85rem; line-height: 1.4; margin-bottom: 1rem; }
    .filtre-kutu { margin-bottom: 1rem; }
    .filtre-etiket { color: #F8FAFC; font-weight: 600; font-size: 0.9rem; margin-bottom: 0.3rem; }
    .filtre-info { color: #64748B; font-size: 0.75rem; margin-bottom: 0.4rem; }

    div[data-baseweb="select"] > div {
        background-color: #0F172A !important;
        border: 1px solid rgba(148,163,184,0.22) !important;
        border-radius: 6px !important;
    }

    .stButton>button {
        background-color: #1E293B;
        color: #E2E8F0;
        border: 1px solid rgba(148,163,184,0.2);
        border-radius: 6px;
        padding: 0.2rem 0.5rem;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .stButton>button:hover { border-color: #38BDF8; color: #FFFFFF; }

    .stDownloadButton>button {
        background-color: #1E293B;
        color: #E2E8F0;
        border: 1px solid rgba(148,163,184,0.2);
        border-radius: 6px;
        font-weight: 600;
    }

    .yan-kart {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
    }
    .yan-kart-baslik { color: #38BDF8; font-size: 0.9rem; font-weight: 700; margin-bottom: 0.4rem; }
    .yan-kart-icerik { color: #CBD5E1; font-size: 0.85rem; line-height: 1.5; }

    .alt-not-kart {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 14px;
        color: #CBD5E1;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================
def fmt_int(x):
    try:
        return f"{int(round(float(x))):,}".replace(",", ".")
    except Exception:
        return "-"


def fmt_float(x, nd=1):
    try:
        return f"{float(x):,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except Exception:
        return "-"


def fmt_pct(x, nd=2):
    try:
        return f"%{float(x):.{nd}f}".replace(".", ",")
    except Exception:
        return "-"


def render_metric_card(title, value):
    st.markdown(
        f"""
        <div class="kart">
            <div class="metrik-baslik">{title}</div>
            <div class="metrik-deger">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_side_card(title, body):
    st.markdown(
        f"""
        <div class="yan-kart">
            <div class="yan-kart-baslik">{title}</div>
            <div class="yan-kart-icerik">{body}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_comment(text):
    st.markdown(f"""<div class="yorum-kutusu">{text}</div>""", unsafe_allow_html=True)


def render_warning(text):
    st.markdown(f"""<div class="uyari-kutusu">{text}</div>""", unsafe_allow_html=True)


def add_divider():
    st.markdown("""<div class="ayirici"></div>""", unsafe_allow_html=True)


def dark_layout(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB"),
        margin=dict(l=20, r=20, t=45, b=25),
        height=height,
        legend_title_text="",
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="rgba(148,163,184,0.15)", zeroline=False)
    )
    return fig


def normalize_columns(df):
    new_cols = []
    for c in df.columns:
        c = (
            str(c)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
            .replace(".", "")
            .replace("/", "_")
        )
        new_cols.append(c)
    df.columns = new_cols
    return df


def beautify_feature_name(feat):
    feat = feat.replace("num_", "").replace("cat_", "")
    replacements = {
        "age": "Yaş",
        "fnlwgt": "Örnek Ağırlığı",
        "education_num": "Eğitim Yılı",
        "capital_gain": "Sermaye Kazancı",
        "capital_loss": "Sermaye Kaybı",
        "hours_per_week": "Haftalık Çalışma Saati",
        "workclass": "Çalışma Sınıfı",
        "marital_status": "Medeni Durum",
        "occupation": "Meslek",
        "relationship": "İlişki Durumu",
        "race": "Irk",
        "sex": "Cinsiyet",
        "native_country": "Ülke",
        "income": "Gelir"
    }
    for eng, tr in replacements.items():
        feat = feat.replace(eng, tr)
    feat = feat.replace("_", " ")
    return feat


def standardize_country(x):
    mapping = {
        "United-States": "United States",
        "Outlying-US(Guam-USVI-etc)": "United States",
        "Holand-Netherlands": "Netherlands",
        "Trinadad&Tobago": "Trinidad and Tobago",
        "South": "South Korea",
        "Hong": "Hong Kong",
        "England": "United Kingdom",
        "Scotland": "United Kingdom",
        "Ireland": "Ireland",
        "Yugoslavia": "Serbia",
        "Dominican-Republic": "Dominican Republic",
        "El-Salvador": "El Salvador",
        "Puerto-Rico": "Puerto Rico",
        "Columbia": "Colombia",
        "Peru": "Peru",
        "Cuba": "Cuba",
        "Mexico": "Mexico",
        "Jamaica": "Jamaica",
        "Laos": "Laos",
        "Vietnam": "Vietnam",
        "Taiwan": "Taiwan",
        "China": "China",
        "Japan": "Japan",
        "India": "India",
        "Iran": "Iran",
        "Philippines": "Philippines",
        "Cambodia": "Cambodia",
        "Thailand": "Thailand",
        "Poland": "Poland",
        "Portugal": "Portugal",
        "France": "France",
        "Germany": "Germany",
        "Greece": "Greece",
        "Italy": "Italy",
        "Hungary": "Hungary",
        "Nicaragua": "Nicaragua",
        "Guatemala": "Guatemala",
        "Honduras": "Honduras",
        "Haiti": "Haiti",
        "Canada": "Canada",
        "Ecuador": "Ecuador"
    }
    return mapping.get(x, x)


def safe_rate_table(df, group_col, min_count=1):
    tmp = (
        df.groupby(group_col, dropna=False)["income_binary"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={group_col: "Kategori", "mean": "Oran", "count": "Kişi Sayısı"})
    )
    tmp = tmp[tmp["Kişi Sayısı"] >= min_count].copy()
    tmp["50 Bin Üzeri Oran (%)"] = tmp["Oran"] * 100
    tmp.drop(columns=["Oran"], inplace=True)
    return tmp


def top_signal(df, col, min_count=30):
    tbl = safe_rate_table(df, col, min_count=min_count)
    if tbl.empty:
        tbl = safe_rate_table(df, col, min_count=1)
    if tbl.empty:
        return None
    row = tbl.sort_values("50 Bin Üzeri Oran (%)", ascending=False).iloc[0]
    return {
        "kategori": row["Kategori"],
        "oran": row["50 Bin Üzeri Oran (%)"],
        "kisi_sayisi": row["Kişi Sayısı"]
    }


def filter_block(label, key, options, default=None):
    if default is None:
        default = list(options)

    widget_key = f"{key}_widget"

    if widget_key not in st.session_state:
        st.session_state[widget_key] = default

    st.markdown(f"""<div class="filtre-kutu">""", unsafe_allow_html=True)
    st.markdown(f"""<div class="filtre-etiket">{label}</div>""", unsafe_allow_html=True)

    selected_count = len(st.session_state[widget_key])
    st.markdown(
        f"""<div class="filtre-info">Seçili: {selected_count} / {len(options)}</div>""",
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Tümü", key=f"{key}_all", use_container_width=True):
            st.session_state[widget_key] = list(options)
    with c2:
        if st.button("Temizle", key=f"{key}_clear", use_container_width=True):
            st.session_state[widget_key] = []

    selected = st.multiselect(
        label,
        options=options,
        key=widget_key,
        label_visibility="collapsed"
    )

    st.markdown("</div>", unsafe_allow_html=True)
    return selected


# =========================================================
# VERİ YÜKLEME
# =========================================================
@st.cache_data
def load_data():
    possible_files = [
        "adult_income_dataset.csv",
        "adult_income_dashboard_data.csv",
        "adult.csv",
        "adult_income.csv"
    ]

    file_path = None
    for f in possible_files:
        p = Path(f)
        if p.exists():
            file_path = p
            break

    if file_path is None:
        raise FileNotFoundError(
            "CSV dosyası bulunamadı. adult_income_dataset.csv dosyasını app.py ile aynı klasöre koy."
        )

    df = pd.read_csv(file_path)
    df = normalize_columns(df)

    rename_map = {
        "education_num": "education_num",
        "educationnum": "education_num",
        "marital_status": "marital_status",
        "maritalstatus": "marital_status",
        "capital_gain": "capital_gain",
        "capitalgain": "capital_gain",
        "capital_loss": "capital_loss",
        "capitalloss": "capital_loss",
        "hours_per_week": "hours_per_week",
        "hoursperweek": "hours_per_week",
        "native_country": "native_country",
        "nativecountry": "native_country",
        "occupation": "occupation",
        "relationship": "relationship",
        "workclass": "workclass",
        "fnlwgt": "fnlwgt"
    }
    df = df.rename(columns=rename_map)

    required_cols = [
        "age", "workclass", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain",
        "capital_loss", "hours_per_week", "native_country", "income"
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Zorunlu sütunlar eksik: {missing}")

    # fnlwgt yoksa opsiyonel olarak ekle
    if "fnlwgt" not in df.columns:
        df["fnlwgt"] = np.nan

    # Sayısal dönüştürme
    numeric_cols = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week", "fnlwgt"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Kategorik temizleme
    cat_cols = [
        "workclass", "education", "marital_status", "occupation",
        "relationship", "race", "sex", "native_country", "income"
    ]
    for c in cat_cols:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].replace(
            {
                "?": "Bilinmiyor",
                "nan": "Bilinmiyor",
                "None": "Bilinmiyor"
            }
        )

    # Gelir etiketi temizleme
    df["income"] = (
        df["income"]
        .str.replace(".", "", regex=False)
        .str.replace(" ", "", regex=False)
        .replace({
            "<=50K": "<=50K",
            ">50K": ">50K",
            "<=50k": "<=50K",
            ">50k": ">50K"
        })
    )

    # Beklenmeyen gelir değeri varsa
    df = df[df["income"].isin(["<=50K", ">50K"])].copy()

    # Türetilmiş alanlar
    df["income_binary"] = np.where(df["income"] == ">50K", 1, 0)
    df["gelir_sinifi"] = df["income"].map({"<=50K": "50 Bin Altı", ">50K": "50 Bin Üzeri"})
    df["cinsiyet"] = df["sex"].replace({"Male": "Erkek", "Female": "Kadın"})

    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 200],
        labels=["17-25", "26-35", "36-45", "46-55", "56-65", "65+"],
        include_lowest=True
    )

    df["hours_group"] = pd.cut(
        df["hours_per_week"],
        bins=[0, 20, 35, 40, 50, 60, 200],
        labels=["1-20", "21-35", "36-40", "41-50", "51-60", "60+"],
        include_lowest=True
    )

    df["sermaye_kazanci_durumu"] = np.where(df["capital_gain"].fillna(0) > 0, "Sermaye Kazancı Var", "Sermaye Kazancı Yok")
    df["sermaye_kaybi_durumu"] = np.where(df["capital_loss"].fillna(0) > 0, "Sermaye Kaybı Var", "Sermaye Kaybı Yok")

    df["ulke"] = df["native_country"].apply(standardize_country)

    return df, str(file_path)


# =========================================================
# MODEL SONUÇLARI
# =========================================================
@st.cache_resource
def train_models(df):
    work_df = df.copy()

    numeric_features = [c for c in ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week", "fnlwgt"] if c in work_df.columns]
    categorical_features = [c for c in ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"] if c in work_df.columns]

    X = work_df[numeric_features + categorical_features].copy()
    y = work_df["income_binary"].copy()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    log_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1200, class_weight="balanced"))
        ]
    )

    rf_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=250,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]
    )

    log_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    def evaluate(model, model_name):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        return {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-score": f1_score(y_test, y_pred),
            "y_pred": y_pred,
            "y_prob": y_prob
        }

    log_result = evaluate(log_model, "Lojistik Regresyon")
    rf_result = evaluate(rf_model, "Random Forest")

    perf_df = pd.DataFrame([
        {k: v for k, v in log_result.items() if k not in ["y_pred", "y_prob"]},
        {k: v for k, v in rf_result.items() if k not in ["y_pred", "y_prob"]}
    ])

    cv_log = cross_val_score(log_model, X, y, cv=3, scoring="roc_auc")
    cv_rf = cross_val_score(rf_model, X, y, cv=3, scoring="roc_auc")

    cv_df = pd.DataFrame([
        {"Model": "Lojistik Regresyon", "Ortalama CV ROC_AUC": cv_log.mean(), "CV Standart Sapma": cv_log.std()},
        {"Model": "Random Forest", "Ortalama CV ROC_AUC": cv_rf.mean(), "CV Standart Sapma": cv_rf.std()}
    ])

    cm = confusion_matrix(y_test, rf_result["y_pred"])

    feature_names = rf_model.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_model.named_steps["classifier"].feature_importances_

    feature_df = pd.DataFrame({
        "Özellik": feature_names,
        "Önem": importances
    }).sort_values("Önem", ascending=False)

    feature_df["Görünen Özellik"] = feature_df["Özellik"].apply(beautify_feature_name)

    return {
        "performance_df": perf_df,
        "cv_df": cv_df,
        "conf_matrix": cm,
        "feature_df": feature_df,
        "log_model": log_model,
        "rf_model": rf_model
    }


# =========================================================
# CLUSTER HESABI
# =========================================================
@st.cache_data(show_spinner=False)
def compute_cluster_summary(df):
    use_cols = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss", "income_binary"]
    temp = df[use_cols].dropna().copy()

    if len(temp) < 50:
        return None, None, None

    # Tüm veri için hazırlık
    X_full = temp[["age", "education_num", "hours_per_week", "capital_gain", "capital_loss"]].copy()
    scaler = StandardScaler()
    X_scaled_full = scaler.fit_transform(X_full)

    # Silhouette hesabı (Performans için max 5000 gözlem)
    if len(X_scaled_full) > 5000:
        np.random.seed(42)
        sample_indices = np.random.choice(len(X_scaled_full), 5000, replace=False)
        X_scaled_sample = X_scaled_full[sample_indices]
    else:
        X_scaled_sample = X_scaled_full

    sil_rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_sample = km.fit_predict(X_scaled_sample)
        sil = silhouette_score(X_scaled_sample, labels_sample)
        sil_rows.append({"k": k, "silhouette": sil})

    sil_df = pd.DataFrame(sil_rows)
    best_k = int(sil_df.sort_values("silhouette", ascending=False).iloc[0]["k"])

    # Tüm veri seti üzerinden final model
    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    temp["cluster"] = km_final.fit_predict(X_scaled_full)

    summary = (
        temp.groupby("cluster")
        .agg(
            kisi_sayisi=("income_binary", "size"),
            ortalama_yas=("age", "mean"),
            ortalama_egitim_yili=("education_num", "mean"),
            ortalama_calisma_saati=("hours_per_week", "mean"),
            ortalama_sermaye_kazanci=("capital_gain", "mean"),
            ortalama_sermaye_kaybi=("capital_loss", "mean"),
            yuksek_gelir_orani=("income_binary", "mean")
        )
        .reset_index()
    )

    summary["yuksek_gelir_orani"] = summary["yuksek_gelir_orani"] * 100

    return summary, sil_df, best_k


# =========================================================
# VERİYİ YÜKLE
# =========================================================
try:
    df, data_path = load_data()
except Exception as e:
    st.error(str(e))
    st.stop()

model_results = train_models(df)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""<div class="sidebar-title">Kontrol Paneli</div>""", unsafe_allow_html=True)
    st.markdown(
        """<div class="sidebar-text">
        Filtreleri kullanarak farklı grupların gelir profillerini karşılaştırabilirsin.
        Sol tarafta seçim yap, orta alanda grafikler değişsin, sağ tarafta özet yorum güncellensin.
        </div>""",
        unsafe_allow_html=True
    )

    sex_options = ["Kadın", "Erkek"]
    edu_options = sorted(df["education"].dropna().unique().tolist())
    occ_options = sorted(df["occupation"].dropna().unique().tolist())
    marital_options = sorted(df["marital_status"].dropna().unique().tolist())
    age_options = [x for x in df["age_group"].cat.categories.tolist()]
    hour_options = [x for x in df["hours_group"].cat.categories.tolist()]
    country_options = sorted(df["ulke"].dropna().unique().tolist())

    selected_sex = filter_block("Cinsiyet", "sex", sex_options, default=sex_options)
    selected_edu = filter_block("Eğitim Seviyesi", "education", edu_options, default=edu_options)
    selected_occ = filter_block("Meslek", "occupation", occ_options, default=occ_options)
    selected_marital = filter_block("Medeni Durum", "marital", marital_options, default=marital_options)
    selected_age = filter_block("Yaş Grubu", "age_group", age_options, default=age_options)
    selected_hour = filter_block("Çalışma Saati", "hours_group", hour_options, default=hour_options)
    selected_country = filter_block("Ülke", "country", country_options, default=country_options)


# =========================================================
# FİLTRELEME
# =========================================================
filtered_df = df.copy()

if selected_sex:
    filtered_df = filtered_df[filtered_df["cinsiyet"].isin(selected_sex)]
if selected_edu:
    filtered_df = filtered_df[filtered_df["education"].isin(selected_edu)]
if selected_occ:
    filtered_df = filtered_df[filtered_df["occupation"].isin(selected_occ)]
if selected_marital:
    filtered_df = filtered_df[filtered_df["marital_status"].isin(selected_marital)]
if selected_age:
    filtered_df = filtered_df[filtered_df["age_group"].isin(selected_age)]
if selected_hour:
    filtered_df = filtered_df[filtered_df["hours_group"].isin(selected_hour)]
if selected_country:
    filtered_df = filtered_df[filtered_df["ulke"].isin(selected_country)]

if filtered_df.empty:
    st.warning("Seçtiğin filtre kombinasyonu sonucunda veri kalmadı. Filtreleri biraz genişlet.")
    st.stop()

# =========================================================
# GENEL İSTATİSTİKLER
# =========================================================
toplam_kisi = len(filtered_df)
yuksek_gelir_sayisi = int((filtered_df["income_binary"] == 1).sum())
dusuk_gelir_sayisi = int((filtered_df["income_binary"] == 0).sum())
yuksek_gelir_orani = filtered_df["income_binary"].mean() * 100
ortalama_yas = filtered_df["age"].mean()
ortalama_saat = filtered_df["hours_per_week"].mean()
sermaye_kazanci_orani = (filtered_df["capital_gain"] > 0).mean() * 100 if len(filtered_df) > 0 else 0

top_edu = top_signal(filtered_df, "education", min_count=25)
top_occ = top_signal(filtered_df, "occupation", min_count=25)
top_age = top_signal(filtered_df, "age_group", min_count=25)
top_hour = top_signal(filtered_df, "hours_group", min_count=25)

# =========================================================
# SAĞ TARAF ÖZET
# =========================================================
def general_conclusion():
    pieces = []

    if top_edu:
        pieces.append(f"eğitim tarafında {top_edu['kategori']}")
    if top_occ:
        pieces.append(f"meslek tarafında {top_occ['kategori']}")
    if top_age:
        pieces.append(f"yaş tarafında {top_age['kategori']}")
    if top_hour:
        pieces.append(f"çalışma saati tarafında {top_hour['kategori']}")

    if not pieces:
        return "Seçili kesitte belirgin bir sinyal bulunamadı."

    return (
        "Seçili veri grubunda 50 bin üzeri gelir olasılığı en güçlü şekilde "
        + ", ".join(pieces[:-1]) + (" ve " + pieces[-1] if len(pieces) > 1 else pieces[0])
        + " grubunda öne çıkıyor."
    )

# =========================================================
# ANA YERLEŞİM
# =========================================================
main_col, right_col = st.columns([5.5, 1.8], gap="medium")

with main_col:
    st.markdown("""<div class="ana-baslik">Gelir Sınıfı Analiz Paneli</div>""", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="aciklama">
        Adult Income Dataset kullanılarak bireylerin 50K üzeri gelir sınıfına girme olasılığı; eğitim, meslek, yaş, çalışma saati ve sermaye hareketleri üzerinden analiz edilmiştir.<br>
        <span style="font-size:0.8rem; color:#64748B;">Veri Kaynağı: {data_path}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_metric_card("Toplam Gözlem", fmt_int(toplam_kisi))
    with m2:
        render_metric_card("50K Üzeri Oranı", fmt_pct(yuksek_gelir_orani))
    with m3:
        render_metric_card("Ortalama Yaş", fmt_float(ortalama_yas, 1))
    with m4:
        render_metric_card("Haftalık Çalışma", fmt_float(ortalama_saat, 1))
    with m5:
        render_metric_card("Sermaye Kazancı", fmt_pct(sermaye_kazanci_orani))

    render_comment(
        "Üstteki özet kartlar seçilen filtrelere göre güncellenir. İstatistiksel ilişki tablosu ise veri setinin genel yapısını göstermek için tüm veri üzerinden hazırlanmıştır."
    )

    add_divider()

    # =====================================================
    # 1. GELİR VE CİNSİYET
    # =====================================================
    st.markdown("""<div class="blok-baslik">1. Genel Gelir Dağılımı ve Cinsiyet Etkisi</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        income_counts = (
            filtered_df["gelir_sinifi"]
            .value_counts()
            .reindex(["50 Bin Altı", "50 Bin Üzeri"])
            .reset_index()
        )
        income_counts.columns = ["Gelir Sınıfı", "Kişi Sayısı"]

        fig_income = px.bar(
            income_counts,
            x="Gelir Sınıfı",
            y="Kişi Sayısı",
            color="Gelir Sınıfı",
            color_discrete_map={
                "50 Bin Altı": "#3B82F6",
                "50 Bin Üzeri": "#10B981"
            },
            title="Gelir Sınıfı Dağılımı",
            text="Kişi Sayısı"
        )
        fig_income.update_traces(textposition="outside")
        fig_income.update_layout(showlegend=False)
        fig_income = dark_layout(fig_income, 360)
        st.plotly_chart(fig_income, use_container_width=True)

    with c2:
        sex_rate = safe_rate_table(filtered_df, "cinsiyet", min_count=1)
        sex_rate = sex_rate.rename(columns={"Kategori": "Cinsiyet"})
        fig_sex = px.bar(
            sex_rate,
            x="Cinsiyet",
            y="50 Bin Üzeri Oran (%)",
            color="Cinsiyet",
            color_discrete_map={
                "Erkek": "#38BDF8",
                "Kadın": "#F472B6"
            },
            title="Cinsiyete Göre 50 Bin Üzeri Gelir Oranı",
            text="50 Bin Üzeri Oran (%)"
        )
        fig_sex.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_sex.update_layout(showlegend=True)
        fig_sex = dark_layout(fig_sex, 360)
        st.plotly_chart(fig_sex, use_container_width=True)

    best_sex = sex_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=False).iloc[0]
    worst_sex = sex_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=True).iloc[0]

    render_comment("Veri setinde 50K altı gelir grubu daha baskındır. Bu nedenle model değerlendirmesinde accuracy tek başına yeterli değildir.")
    render_comment(
        f"Cinsiyet kırılımında en yüksek oran {best_sex['Cinsiyet']} grubunda görülüyor ({fmt_pct(best_sex['50 Bin Üzeri Oran (%)'])}, gözlem: {fmt_int(best_sex['Kişi Sayısı'])}). "
        f"En düşük oran ise {worst_sex['Cinsiyet']} grubunda ({fmt_pct(worst_sex['50 Bin Üzeri Oran (%)'])}, gözlem: {fmt_int(worst_sex['Kişi Sayısı'])}). "
    )

    add_divider()

    # =====================================================
    # 2. EĞİTİM VE MESLEK
    # =====================================================
    st.markdown("""<div class="blok-baslik">2. Eğitim ve Meslek Kırılımı</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        edu_rate = safe_rate_table(filtered_df, "education", min_count=10)
        edu_rate = edu_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=False)

        fig_edu = px.bar(
            edu_rate,
            x="Kategori",
            y="50 Bin Üzeri Oran (%)",
            color="50 Bin Üzeri Oran (%)",
            color_continuous_scale="Viridis",
            title="Eğitim Seviyesine Göre 50 Bin Üzeri Gelir Oranı",
            text="50 Bin Üzeri Oran (%)"
        )
        fig_edu.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_edu.update_layout(
            xaxis_title="Eğitim",
            yaxis_title="Oran (%)",
            coloraxis_showscale=True
        )
        fig_edu = dark_layout(fig_edu, 360)
        st.plotly_chart(fig_edu, use_container_width=True)

    with c2:
        occ_rate = safe_rate_table(filtered_df, "occupation", min_count=15)
        occ_rate = occ_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=False)

        fig_occ = px.bar(
            occ_rate,
            x="Kategori",
            y="50 Bin Üzeri Oran (%)",
            color="50 Bin Üzeri Oran (%)",
            color_continuous_scale="Blues",
            title="Mesleğe Göre 50 Bin Üzeri Gelir Oranı",
            text="50 Bin Üzeri Oran (%)"
        )
        fig_occ.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_occ.update_layout(
            xaxis_title="Meslek",
            yaxis_title="Oran (%)",
            coloraxis_showscale=True
        )
        fig_occ = dark_layout(fig_occ, 360)
        st.plotly_chart(fig_occ, use_container_width=True)

    if not edu_rate.empty and not occ_rate.empty:
        best_edu_row = edu_rate.iloc[0]
        worst_edu_row = edu_rate.iloc[-1]
        best_occ_row = occ_rate.iloc[0]
        worst_occ_row = occ_rate.iloc[-1]

        render_comment("Eğitim seviyesi yükseldikçe 50K üzeri gelir oranı genel olarak artmaktadır.")
        render_comment("Yönetici ve profesyonel meslek gruplarında 50K üzeri gelir oranı daha yüksek görünmektedir.")

    add_divider()

    # =====================================================
    # 3. YAŞ VE ÇALIŞMA SAATİ
    # =====================================================
    st.markdown("""<div class="blok-baslik">3. Yaş ve Haftalık Çalışma Saati</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        age_rate = safe_rate_table(filtered_df, "age_group", min_count=10)
        age_rate["Kategori"] = pd.Categorical(age_rate["Kategori"], categories=age_options, ordered=True)
        age_rate = age_rate.sort_values("Kategori")

        fig_age = px.bar(
            age_rate,
            x="Kategori",
            y="50 Bin Üzeri Oran (%)",
            color="50 Bin Üzeri Oran (%)",
            color_continuous_scale="Blues",
            title="Yaş Grubuna Göre 50 Bin Üzeri Gelir Oranı",
            text="50 Bin Üzeri Oran (%)"
        )
        fig_age.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_age.update_layout(xaxis_title="Yaş Grubu", yaxis_title="Oran (%)")
        fig_age = dark_layout(fig_age, 360)
        st.plotly_chart(fig_age, use_container_width=True)

    with c2:
        hour_rate = safe_rate_table(filtered_df, "hours_group", min_count=10)
        hour_rate["Kategori"] = pd.Categorical(hour_rate["Kategori"], categories=hour_options, ordered=True)
        hour_rate = hour_rate.sort_values("Kategori")

        fig_hour = px.bar(
            hour_rate,
            x="Kategori",
            y="50 Bin Üzeri Oran (%)",
            color="50 Bin Üzeri Oran (%)",
            color_continuous_scale="Teal",
            title="Haftalık Çalışma Saatine Göre 50 Bin Üzeri Gelir Oranı",
            text="50 Bin Üzeri Oran (%)"
        )
        fig_hour.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_hour.update_layout(xaxis_title="Çalışma Saati Grubu", yaxis_title="Oran (%)")
        fig_hour = dark_layout(fig_hour, 360)
        st.plotly_chart(fig_hour, use_container_width=True)

    if not age_rate.empty and not hour_rate.empty:
        age_best = age_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=False).iloc[0]
        age_worst = age_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=True).iloc[0]

        hour_best = hour_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=False).iloc[0]
        hour_worst = hour_rate.sort_values("50 Bin Üzeri Oran (%)", ascending=True).iloc[0]

        render_comment("Yüksek gelir oranı genç yaşlarda düşük, orta yaş gruplarında daha yüksektir.")
        render_comment("Haftalık çalışma saati arttıkça yüksek gelir oranı genel olarak artmaktadır; ancak bu sonuç meslek ve eğitimle birlikte yorumlanmalıdır.")

    add_divider()

    # =====================================================
    # 4. İKİ DEĞİŞKENLİ KIRILIMLAR
    # =====================================================
    st.markdown("""<div class="blok-baslik">4. İki Değişkenli Kırılımlar</div>""", unsafe_allow_html=True)


    c1, c2 = st.columns(2)

    with c1:
        top_edu_for_cross = filtered_df["education"].value_counts().head(10).index.tolist()
        edu_sex = (
            filtered_df[filtered_df["education"].isin(top_edu_for_cross)]
            .groupby(["education", "cinsiyet"])["income_binary"]
            .mean()
            .reset_index()
        )
        edu_sex["50 Bin Üzeri Oran (%)"] = edu_sex["income_binary"] * 100

        fig_edu_sex = px.bar(
            edu_sex,
            x="education",
            y="50 Bin Üzeri Oran (%)",
            color="cinsiyet",
            barmode="group",
            title="Eğitim ve Cinsiyete Göre 50 Bin Üzeri Gelir Oranı",
            color_discrete_map={"Erkek": "#38BDF8", "Kadın": "#F472B6"},
            text="50 Bin Üzeri Oran (%)"
        )
        fig_edu_sex.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_edu_sex.update_layout(xaxis_title="Eğitim", yaxis_title="Oran (%)", legend_title_text="Cinsiyet")
        fig_edu_sex = dark_layout(fig_edu_sex, 380)
        st.plotly_chart(fig_edu_sex, use_container_width=True)

    with c2:
        top_occ_for_cross = filtered_df["occupation"].value_counts().head(10).index.tolist()
        occ_sex = (
            filtered_df[filtered_df["occupation"].isin(top_occ_for_cross)]
            .groupby(["occupation", "cinsiyet"])["income_binary"]
            .mean()
            .reset_index()
        )
        occ_sex["50 Bin Üzeri Oran (%)"] = occ_sex["income_binary"] * 100

        fig_occ_sex = px.bar(
            occ_sex,
            x="occupation",
            y="50 Bin Üzeri Oran (%)",
            color="cinsiyet",
            barmode="group",
            title="Meslek ve Cinsiyete Göre 50 Bin Üzeri Gelir Oranı",
            color_discrete_map={"Erkek": "#38BDF8", "Kadın": "#F472B6"},
            text="50 Bin Üzeri Oran (%)"
        )
        fig_occ_sex.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_occ_sex.update_layout(xaxis_title="Meslek", yaxis_title="Oran (%)", legend_title_text="Cinsiyet")
        fig_occ_sex = dark_layout(fig_occ_sex, 380)
        st.plotly_chart(fig_occ_sex, use_container_width=True)

    render_comment(
        "İki değişkenli kırılımlar, tek başına görünen farkların hangi alt gruplarda güçlendiğini gösterir. "
        "Örneğin eğitim seviyesi yükselirken bazı alt gruplarda fark daha belirgin hale gelebilir. "
        "Bu yüzden panel yalnızca genel dağılımı değil, kesişen grup yapılarını da görünür kılar."
    )

    add_divider()

    # =====================================================
    # 5. ÜLKE BAZLI GÖRÜNÜM
    # =====================================================
    st.markdown("""<div class="blok-baslik">5. Ülke Bazlı Görünüm</div>""", unsafe_allow_html=True)

    country_rate = (
        filtered_df.groupby("ulke")["income_binary"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"ulke": "Ülke", "mean": "oran", "count": "gözlem"})
    )
    country_rate["50 Bin Üzeri Oran (%)"] = country_rate["oran"] * 100
    country_rate = country_rate[country_rate["gözlem"] >= 100].copy()

    if not country_rate.empty:
        fig_map = px.choropleth(
            country_rate,
            locations="Ülke",
            locationmode="country names",
            color="50 Bin Üzeri Oran (%)",
            hover_name="Ülke",
            hover_data={"gözlem": True, "50 Bin Üzeri Oran (%)": ":.2f"},
            color_continuous_scale="Blues",
            title="Ülkeye Göre 50 Bin Üzeri Gelir Oranı"
        )
        fig_map.update_layout(
            geo=dict(
                bgcolor="rgba(0,0,0,0)",
                showframe=False,
                showcoastlines=True,
                coastlinecolor="rgba(148,163,184,0.25)",
                projection_type="natural earth"
            )
        )
        fig_map = dark_layout(fig_map, 380)
        st.plotly_chart(fig_map, use_container_width=True)

        render_warning(
            "Ülke kırılımı yorumlanırken dikkatli olunmalıdır. Veri setinde bazı ülkelerde gözlem sayısı çok düşüktür. "
            "Bu nedenle haritada yalnızca en az 100 gözleme sahip ülkeler gösterildi. Ayrıca Adult veri seti ağırlıklı olarak Amerika Birleşik Devletleri gözlemlerini içerir."
        )
    else:
        st.info("Seçili filtrelerde harita oluşturmak için yeterli ülke gözlemi yok.")

    add_divider()

    # =====================================================
    # 6. SERMAYE KAZANCI / KAYBI
    # =====================================================
    st.markdown("""<div class="blok-baslik">6. Sermaye Kazancı ve Sermaye Kaybı Etkisi</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        cg_rate = safe_rate_table(filtered_df, "sermaye_kazanci_durumu", min_count=1).rename(columns={"Kategori": "Durum"})
        fig_cg = px.bar(
            cg_rate,
            x="Durum",
            y="50 Bin Üzeri Oran (%)",
            color="Durum",
            title="Sermaye Kazancı Durumuna Göre 50 Bin Üzeri Gelir Oranı",
            color_discrete_map={
                "Sermaye Kazancı Var": "#22C55E",
                "Sermaye Kazancı Yok": "#94A3B8"
            },
            text="50 Bin Üzeri Oran (%)"
        )
        fig_cg.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_cg.update_layout(showlegend=True)
        fig_cg = dark_layout(fig_cg, 350)
        st.plotly_chart(fig_cg, use_container_width=True)

    with c2:
        cl_rate = safe_rate_table(filtered_df, "sermaye_kaybi_durumu", min_count=1).rename(columns={"Kategori": "Durum"})
        fig_cl = px.bar(
            cl_rate,
            x="Durum",
            y="50 Bin Üzeri Oran (%)",
            color="Durum",
            title="Sermaye Kaybı Durumuna Göre 50 Bin Üzeri Gelir Oranı",
            color_discrete_map={
                "Sermaye Kaybı Var": "#F59E0B",
                "Sermaye Kaybı Yok": "#94A3B8"
            },
            text="50 Bin Üzeri Oran (%)"
        )
        fig_cl.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_cl.update_layout(showlegend=True)
        fig_cl = dark_layout(fig_cl, 350)
        st.plotly_chart(fig_cl, use_container_width=True)

    render_comment("Sermaye kazancı olan bireylerde 50K üzeri gelir oranı belirgin şekilde daha yüksektir.")

    add_divider()

    # =====================================================
    # KATEGORİK DEĞİŞKENLER İÇİN İSTATİSTİKSEL İLİŞKİ ANALİZİ
    # =====================================================
    st.markdown("""<div class="blok-baslik">Kategorik Değişkenler İçin İstatistiksel İlişki Analizi</div>""", unsafe_allow_html=True)
    
    cat_vars = ["workclass", "education", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]
    var_names_tr = {
        "relationship": "İlişki Durumu",
        "marital_status": "Medeni Durum",
        "education": "Eğitim Seviyesi",
        "occupation": "Meslek",
        "workclass": "Çalışma Sınıfı",
        "sex": "Cinsiyet",
        "race": "Irk",
        "native_country": "Ülke"
    }
    var_comments = {
        "relationship": "Gelir sınıfıyla en güçlü bağlantılardan biri; kişinin hane/ilişki konumu gelir profilini ayırmada belirgin sinyal veriyor.",
        "marital_status": "Gelir sınıfıyla güçlü bağlantı kuruyor; evli ve evli olmayan gruplar arasında belirgin farklar görülebiliyor.",
        "education": "Eğitim düzeyi gelir sınıfını ayırmada güçlü bir sinyal veriyor.",
        "occupation": "Mesleki pozisyon gelir sınıfıyla belirgin şekilde ilişkili.",
        "sex": "Anlamlı fark var; ancak etki gücü eğitim ve mesleğe göre daha sınırlı.",
        "workclass": "Gelirle ilişkili görünüyor, fakat ana belirleyiciler kadar güçlü değil.",
        "race": "İstatistiksel ilişki var; ancak etki gücü zayıf olduğu için dikkatli yorumlanmalı.",
        "native_country": "İlişki zayıf; veri ABD ağırlıklı olduğu için ülke kırılımı ana sonuç olarak görülmemeli."
    }
    chi2_results = []
    
    for var in cat_vars:
        if var in df.columns:
            contingency = pd.crosstab(df[var], df["income_binary"])
            if not contingency.empty and contingency.shape[0] > 1 and contingency.shape[1] > 1:
                chi2, p, dof, ex = chi2_contingency(contingency)
                n = contingency.sum().sum()
                r, c = contingency.shape
                cramer_v = np.sqrt(chi2 / (n * (min(r - 1, c - 1))))
                
                if cramer_v < 0.10:
                    guc = "Zayıf"
                elif cramer_v < 0.30:
                    guc = "Düşük-Orta"
                elif cramer_v < 0.50:
                    guc = "Orta"
                else:
                    guc = "Güçlü"
                
                if p > 0.05:
                    guc = "Yok"

                p_str = "p < 0.001" if p < 0.001 else f"{p:.3f}"
                yorum = var_comments.get(var, "")

                chi2_results.append({
                    "Değişken": var_names_tr.get(var, var),
                    "Chi-square p-value": p_str,
                    "Cramér’s V": cramer_v,
                    "Etki Gücü": guc,
                    "Kısa Yorum": yorum
                })
    
    if chi2_results:
        chi2_df = pd.DataFrame(chi2_results)
        chi2_df = chi2_df.sort_values(by="Cramér’s V", ascending=False)
        chi2_df["Cramér’s V"] = chi2_df["Cramér’s V"].apply(lambda x: round(x, 4))
        
        def color_etki(val):
            if val == 'Güçlü': return 'color: #10B981; font-weight: 600;'
            elif val == 'Orta': return 'color: #38BDF8;'
            elif val == 'Düşük-Orta': return 'color: #94A3B8;'
            return 'color: #64748B;'

        chi2_styled = chi2_df.style.map(color_etki, subset=["Etki Gücü"])
        st.dataframe(chi2_styled, use_container_width=True, hide_index=True)
        st.markdown("<p style='color:#94A3B8; font-size:0.85rem; margin-top:5px; margin-bottom:15px;'>Bu testler genel veri seti üzerinden yapılmıştır. Büyük veri setlerinde p-value çoğu değişken için anlamlı çıkabilir. Bu yüzden sonuçlar yalnızca p-value ile değil, Cramér’s V değeriyle birlikte yorumlanmıştır. Bulgular nedensellik değil, istatistiksel ilişki gösterir.</p>", unsafe_allow_html=True)

    add_divider()

    # =====================================================
    # 7. MODELLEME SONUÇLARI
    # =====================================================
    st.markdown("""<div class="blok-baslik">7. Modelleme Sonuçları</div>""", unsafe_allow_html=True)


    perf_df = model_results["performance_df"].copy()
    cv_df = model_results["cv_df"].copy()

    perf_df_show = perf_df.copy()
    for metric in ["Accuracy", "ROC-AUC", "Precision", "Recall", "F1-score"]:
        if metric in perf_df_show.columns:
            perf_df_show[metric] = perf_df_show[metric].apply(lambda x: f"{x:.3f}")

    cv_df_show = cv_df.copy()
    cv_df_show["Ortalama CV ROC_AUC"] = cv_df_show["Ortalama CV ROC_AUC"].apply(lambda x: round(x, 4))
    cv_df_show["CV Standart Sapma"] = cv_df_show["CV Standart Sapma"].apply(lambda x: round(x, 4))

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("#### Train/Test Model Performansı")
        st.dataframe(perf_df_show, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("#### Cross-Validation Sonuçları")
        st.dataframe(cv_df_show, use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)

    with g1:
        compare_df = perf_df.melt(id_vars="Model", value_vars=["Accuracy", "ROC-AUC"], var_name="Ölçüt", value_name="Değer")
        fig_compare = px.bar(
            compare_df,
            x="Model",
            y="Değer",
            color="Ölçüt",
            barmode="group",
            title="Model Karşılaştırması (Accuracy ve ROC-AUC)",
            color_discrete_map={"Accuracy": "#3B82F6", "ROC-AUC": "#10B981"},
            text="Değer"
        )
        fig_compare.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_compare.update_layout(yaxis_title="Skor")
        fig_compare = dark_layout(fig_compare, 380)
        st.plotly_chart(fig_compare, use_container_width=True)

    with g2:
        cm = model_results["conf_matrix"]
        cm_df = pd.DataFrame(cm, index=["Gerçek: 50 Bin Altı", "Gerçek: 50 Bin Üzeri"], columns=["Tahmin: 50 Bin Altı", "Tahmin: 50 Bin Üzeri"])
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_df.values,
                x=cm_df.columns,
                y=cm_df.index,
                colorscale="Blues",
                text=cm_df.values,
                texttemplate="%{text}",
                hovertemplate="Değer: %{z}<extra></extra>"
            )
        )
        fig_cm.update_layout(
            title="Random Forest Karmaşıklık Matrisi",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E5E7EB"),
            height=380,
            margin=dict(l=20, r=20, t=45, b=25)
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    render_comment("Accuracy genel doğru tahmin oranını gösterirken, ROC-AUC modelin iki gelir sınıfını ayırma gücünü gösterir. Veri setinde 50K altı grup daha büyük olduğu için precision, recall ve F1-score değerleri de birlikte değerlendirilmiştir.")

    add_divider()

    # =====================================================
    # 8. DEĞİŞKEN ÖNEMİ
    # =====================================================
    st.markdown("""<div class="blok-baslik">8. Değişken Önem Analizi</div>""", unsafe_allow_html=True)

    feat_df = model_results["feature_df"].copy().head(20).sort_values("Önem", ascending=True)

    fig_feat = px.bar(
        feat_df,
        x="Önem",
        y="Görünen Özellik",
        orientation="h",
        color="Önem",
        color_continuous_scale="Teal",
        title="Random Forest Modelinde En Önemli 20 Değişken",
        text="Önem"
    )
    fig_feat.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig_feat.update_layout(yaxis_title="Değişken", xaxis_title="Önem Skoru")
    fig_feat = dark_layout(fig_feat, 420)
    st.plotly_chart(fig_feat, use_container_width=True)

    render_comment(
        "Değişken önem grafiği, modelin gelir sınıfını tahmin ederken hangi alanlardan daha fazla yararlandığını gösterir. "
        "Bu analizde yaş, eğitim yılı, haftalık çalışma saati, sermaye kazancı ve medeni durum/ilişki değişkenleri öne çıkmaktadır. "
        "Bu sonuç, önceki bölümlerde grafikler üzerinden gördüğümüz örüntülerle de uyumludur."
    )

    add_divider()

    # =====================================================
    # 9. CLUSTER ÖZETİ
    # =====================================================
    st.markdown("""<div class="blok-baslik">9. Cluster Segment Özeti</div>""", unsafe_allow_html=True)

    cluster_summary, sil_df, best_k = compute_cluster_summary(filtered_df)

    if cluster_summary is not None:
        cluster_summary_show = cluster_summary.copy()
        for c in ["ortalama_yas", "ortalama_egitim_yili", "ortalama_calisma_saati", "ortalama_sermaye_kazanci", "ortalama_sermaye_kaybi", "yuksek_gelir_orani"]:
            cluster_summary_show[c] = cluster_summary_show[c].round(2)

        st.dataframe(cluster_summary_show, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)

        with c1:
            fig_sil = px.line(
                sil_df,
                x="k",
                y="silhouette",
                markers=True,
                title="Cluster Sayısı Seçimi İçin Silhouette Skoru"
            )
            fig_sil.update_layout(xaxis_title="k", yaxis_title="Silhouette Skoru")
            fig_sil = dark_layout(fig_sil, 360)
            st.plotly_chart(fig_sil, use_container_width=True)

        with c2:
            fig_cluster = px.bar(
                cluster_summary,
                x="cluster",
                y="yuksek_gelir_orani",
                color="yuksek_gelir_orani",
                color_continuous_scale="Purples",
                title="Cluster'lara Göre 50 Bin Üzeri Gelir Oranı",
                text="yuksek_gelir_orani"
            )
            fig_cluster.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_cluster.update_layout(xaxis_title="Cluster", yaxis_title="Oran (%)")
            fig_cluster = dark_layout(fig_cluster, 360)
            st.plotly_chart(fig_cluster, use_container_width=True)

        render_warning(
            f"Cluster sayısı seçiminde performans nedeniyle örneklem kullanılmıştır. "
            f"Seçilen cluster yapısı tüm veri setine uygulanarak segment özetleri oluşturulmuştur. "
            f"Sonuçlar destekleyici segment analizi olarak yorumlanmalıdır."
        )
    else:
        st.info("Cluster analizi için seçili filtrelerde yeterli gözlem yok. Daha geniş filtrelerle tekrar deneyebilirsin.")

    add_divider()

    # =====================================================
    # 10. EN YÜKSEK VE EN DÜŞÜK 50K ÜZERİ GELİR ORANINA SAHİP GRUPLAR
    # =====================================================
    st.markdown("""<div class="blok-baslik">10. En Yüksek ve En Düşük 50K Üzeri Gelir Oranına Sahip Gruplar</div>""", unsafe_allow_html=True)
    
    def get_top_bottom_groups(df, col_name, category_label, min_count=100):
        try:
            rate_df = safe_rate_table(df, col_name, min_count=min_count)
            if rate_df.empty:
                rate_df = safe_rate_table(df, col_name, min_count=30)
            
            if rate_df.empty or len(rate_df) < 1:
                return None, None
                
            rate_df = rate_df.sort_values("50 Bin Üzeri Oran (%)", ascending=False)
            
            if "Kategori" in rate_df.columns:
                rate_df = rate_df.rename(columns={"Kategori": "Grup"})
            if "Kişi Sayısı" in rate_df.columns:
                rate_df = rate_df.rename(columns={"Kişi Sayısı": "Gözlem Sayısı"})
                
            rate_df.insert(0, "Kategori", category_label)
            
            top_df = rate_df.head(5).copy()
            bottom_df = rate_df.tail(5).copy().sort_values("50 Bin Üzeri Oran (%)", ascending=True)
            
            if "50 Bin Üzeri Oran (%)" in top_df.columns:
                top_df["50K Üzeri Oran (%)"] = top_df["50 Bin Üzeri Oran (%)"].apply(lambda x: f"%{x:.2f}".replace('.', ','))
                bottom_df["50K Üzeri Oran (%)"] = bottom_df["50 Bin Üzeri Oran (%)"].apply(lambda x: f"%{x:.2f}".replace('.', ','))
            
            cols = ["Kategori", "Grup", "Gözlem Sayısı", "50K Üzeri Oran (%)"]
            
            top_cols = [c for c in cols if c in top_df.columns]
            bot_cols = [c for c in cols if c in bottom_df.columns]
            
            top_df = top_df[top_cols]
            bottom_df = bottom_df[bot_cols]
            
            return top_df, bottom_df
        except Exception:
            return None, None

    top_edu_df, bot_edu_df = get_top_bottom_groups(filtered_df, "education", "Eğitim Seviyesi")
    top_occ_df, bot_occ_df = get_top_bottom_groups(filtered_df, "occupation", "Meslek")

    tb1, tb2 = st.columns(2)
    
    with tb1:
        if top_edu_df is not None:
            st.markdown("<div style='font-size:1.1rem; font-weight:700; margin-bottom:10px;'>Eğitim Seviyesi - En Yüksek 5 Grup</div>", unsafe_allow_html=True)
            st.dataframe(top_edu_df, use_container_width=True, hide_index=True)
            st.markdown("<div style='font-size:1.1rem; font-weight:700; margin-bottom:10px; margin-top:20px;'>Eğitim Seviyesi - En Düşük 5 Grup</div>", unsafe_allow_html=True)
            st.dataframe(bot_edu_df, use_container_width=True, hide_index=True)
        else:
            st.info("Eğitim Seviyesi: Seçili filtrelerde bu karşılaştırma için yeterli gözlem bulunmuyor.")
            
    with tb2:
        if top_occ_df is not None:
            st.markdown("<div style='font-size:1.1rem; font-weight:700; margin-bottom:10px;'>Meslek - En Yüksek 5 Grup</div>", unsafe_allow_html=True)
            st.dataframe(top_occ_df, use_container_width=True, hide_index=True)
            st.markdown("<div style='font-size:1.1rem; font-weight:700; margin-bottom:10px; margin-top:20px;'>Meslek - En Düşük 5 Grup</div>", unsafe_allow_html=True)
            st.dataframe(bot_occ_df, use_container_width=True, hide_index=True)
        else:
            st.info("Meslek: Seçili filtrelerde bu karşılaştırma için yeterli gözlem bulunmuyor.")

    render_comment("Bu tablolar seçili filtrelerde hangi grupların daha yüksek veya daha düşük 50K üzeri gelir oranına sahip olduğunu gösterir. Oranlar yorumlanırken gözlem sayıları dikkate alınmalıdır.")

    add_divider()

    # =====================================================
    # 11. NOTLAR
    # =====================================================
    st.markdown("""<div class="blok-baslik">11. Değerlendirme, Güvenirlik ve Metodoloji Notu</div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="alt-not-kart">
                <b>Ne öğrendik?</b><br><br>
                Bu panelin ana sonucu şudur: gelir sınıfı; eğitim seviyesi, yaş, haftalık çalışma saati,
                meslek ve özellikle sermaye kazancı gibi değişkenlerle güçlü biçimde ilişkilidir.
                Yani gelir farkı tek bir nedene bağlanamaz; birden çok değişken birlikte çalışır.
            </div>
            """,
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            """
            <div class="alt-not-kart">
                <b>Neden bu grafikleri koyduk?</b><br><br>
                Tek değişkenli grafikler temel resmi gösterir. İki değişkenli grafikler, bu farkların hangi alt gruplarda
                sürdüğünü veya zayıfladığını gösterir. Modelleme sonuçları ise bu ilişkilerin tahmin gücünü ölçer.
            </div>
            """,
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            """
            <div class="alt-not-kart">
                <b>Metodoloji özeti</b><br><br>
                Veri temizleme, eksik/veri tipi kontrolü, öznitelik üretme, keşifsel veri analizi, filtrelenebilir görselleştirme,
                sınıflandırma modelleri, cross-validation, karmaşıklık matrisi, değişken önem analizi ve cluster adımları izlendi.
            </div>
            """,
            unsafe_allow_html=True
        )

    render_comment(
        "Bu paneldeki grafikler ilişkiyi görünür kılar; doğrudan nedensellik kanıtlamaz. "
        "Özellikle ülke dağılımı ve küçük alt gruplar yorumlanırken gözlem sayısı dikkate alınmalıdır. "
        "Yine de genel resim oldukça nettir: eğitim, deneyim, çalışma yoğunluğu ve sermaye hareketleri gelir sınıfıyla güçlü şekilde bağlantılı görünmektedir."
    )

    add_divider()

    # =====================================================
    # 12. EN GÜÇLÜ BULGULAR
    # =====================================================
    st.markdown("""<div class="blok-baslik">12. En Güçlü Bulgular</div>""", unsafe_allow_html=True)
    
    st.markdown(
        """
        <div class="kart" style="margin-bottom: 20px;">
            <ul style="margin-bottom: 0; color: #E2E8F0; font-size: 0.95rem; line-height: 1.7;">
                <li>Gelir sınıfı tek bir değişkenle açıklanmamaktadır; eğitim, meslek, yaş, çalışma saati, medeni durum ve sermaye hareketleri birlikte anlam kazanmaktadır.</li>
                <li>Eğitim seviyesi, meslek, ilişki/medeni durum ve sermaye kazancı gelir sınıfıyla en güçlü bağlantı kuran alanlar arasındadır.</li>
                <li>Sermaye kazancı olan bireylerde 50K üzeri gelir oranı belirgin şekilde daha yüksektir; bu değişken güçlü bir ekonomik sinyal vermektedir.</li>
                <li>Cinsiyet kırılımında fark görülmektedir; ancak bu fark eğitim, meslek ve çalışma saatiyle birlikte yorumlanmalıdır.</li>
                <li>Irk ve ülke değişkenlerinde istatistiksel ilişki görülse de etki gücü zayıf olduğu için ana sonuç olarak yorumlanmamalıdır.</li>
                <li>Model sonuçları, grafiklerde görülen ilişkilerin gelir sınıfını tahmin etmede de anlamlı bilgi taşıdığını desteklemektedir.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

    add_divider()

    # =====================================================
    # HAM VERİ + İNDİR
    # =====================================================
    with st.expander("Filtrelenmiş veriyi göster"):
        show_cols = [
            "age", "workclass", "education", "education_num", "marital_status",
            "occupation", "relationship", "race", "cinsiyet", "capital_gain",
            "capital_loss", "hours_per_week", "ulke", "gelir_sinifi",
            "age_group", "hours_group", "sermaye_kazanci_durumu", "sermaye_kaybi_durumu"
        ]
        show_cols = [c for c in show_cols if c in filtered_df.columns]
        st.dataframe(filtered_df[show_cols], use_container_width=True)

    st.download_button(
        "Filtrelenmiş veriyi CSV olarak indir",
        data=filtered_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="filtrelenmis_yetiskin_gelir_verisi.csv",
        mime="text/csv"
    )


with right_col:
    st.markdown("""<div class="blok-baslik" style="font-size:1.9rem; margin-top: 2px;">Analiz Özeti</div>""", unsafe_allow_html=True)

    render_side_card(
        "Seçili Örneklem",
        f"""
        Toplam kişi: {fmt_int(toplam_kisi)}<br>
        50 bin üzeri: {fmt_int(yuksek_gelir_sayisi)}<br>
        50 bin altı: {fmt_int(dusuk_gelir_sayisi)}<br>
        50 bin üzeri oranı: {fmt_pct(yuksek_gelir_orani)}<br>
        Ortalama yaş: {fmt_float(ortalama_yas, 1)}
        """
    )

    if top_edu:
        render_side_card(
            "En Güçlü Eğitim Sinyali",
            f"""
            {top_edu['kategori']}<br>
            50 bin üzeri oranı: {fmt_pct(top_edu['oran'])}<br>
            Gözlem: {fmt_int(top_edu['kisi_sayisi'])}
            """
        )

    if top_occ:
        render_side_card(
            "En Güçlü Meslek Sinyali",
            f"""
            {top_occ['kategori']}<br>
            50 bin üzeri oranı: {fmt_pct(top_occ['oran'])}<br>
            Gözlem: {fmt_int(top_occ['kisi_sayisi'])}
            """
        )

    if top_age:
        render_side_card(
            "En Güçlü Yaş Grubu",
            f"""
            {top_age['kategori']}<br>
            50 bin üzeri oranı: {fmt_pct(top_age['oran'])}<br>
            Gözlem: {fmt_int(top_age['kisi_sayisi'])}
            """
        )

    if top_hour:
        render_side_card(
            "En Güçlü Çalışma Saati",
            f"""
            {top_hour['kategori']}<br>
            50 bin üzeri oranı: {fmt_pct(top_hour['oran'])}<br>
            Gözlem: {fmt_int(top_hour['kisi_sayisi'])}
            """
        )

    render_side_card(
        "Genel Sonuç",
        general_conclusion()
    )

    render_side_card(
        "Yorum Notu",
        "Bu panel keşifsel analiz amacıyla hazırlandı. Grafikler ve oranlar ilişkileri anlamaya yardımcı olur; ancak özellikle küçük alt gruplarda yorum yapılırken gözlem büyüklüğüne dikkat edilmelidir."
    )

# =========================================================
# FOOTER
# =========================================================
st.markdown(
    """
    <div style="text-align: center; margin-top: 50px; padding-top: 20px; border-top: 1px solid rgba(148, 163, 184, 0.2); color: #94A3B8; font-size: 0.9rem;">
        <b>Hazırlayan: Serhat Taha Korkmaz</b>
    </div>
    """,
    unsafe_allow_html=True
)