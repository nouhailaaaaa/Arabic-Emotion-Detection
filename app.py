
import streamlit as st
import pandas as pd
from predict import predict_emotions

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="Arabic Emotion AI",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- DESIGN CSS ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #0b1020;
    color: #f1f3fa;
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #11182b;
}

section[data-testid="stSidebar"] * {
    color: #f1f3fa;
}

.hero {
    background: linear-gradient(120deg, #171d3b, #39266e, #633b91);
    padding: 38px;
    border: 1px solid #55418a;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 30px rgba(80, 50, 150, 0.2);
}

.hero h1 {
    color: white;
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #ddd5f5;
    font-size: 16px;
}

.section-title {
    color: #c4a7ff;
    font-size: 22px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

.result-card {
    background: #151e33;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #283653;
    margin-bottom: 12px;
}

.result-name {
    color: #f1f3fa;
    font-size: 17px;
    font-weight: 700;
}

.result-score {
    color: #c4a7ff;
    font-size: 25px;
    font-weight: 800;
}

.detected-card {
    background: linear-gradient(145deg, #1b2440, #29204b);
    border: 1px solid #6349a1;
    padding: 18px;
    border-radius: 15px;
    margin-bottom: 12px;
    color: #f1f3fa;
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid #55418a;
    background: #242044;
    color: white;
    font-weight: 650;
}

.stButton > button:hover {
    background: #493477;
    color: white;
    border-color: #a78bfa;
}

div[data-testid="stMetric"] {
    background: #151e33;
    padding: 17px;
    border-radius: 14px;
    border: 1px solid #283653;
}

div[data-testid="stMetric"] label {
    color: #aab5cc;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #c4a7ff;
}

textarea {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'Cairo', sans-serif !important;
    font-size: 18px !important;
    background: #151e33 !important;
    color: white !important;
}

.stTextArea label, .stSelectbox label, .stRadio label {
    color: #e2e6f0 !important;
}

div[data-baseweb="select"] > div {
    background: #151e33;
    border-color: #384664;
    color: white;
}

.stMarkdown, p, li {
    color: #e2e6f0;
}

hr {
    border-color: #283653;
}

.footer {
    text-align: center;
    color: #8793ad;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- EMOTION INFORMATION ----------------

EMOTION_INFO = {
    "anger": ("😡", "Colère"),
    "anticipation": ("🔮", "Anticipation"),
    "disgust": ("🤢", "Dégoût"),
    "fear": ("😨", "Peur"),
    "joy": ("😊", "Joie"),
    "love": ("❤️", "Amour"),
    "optimism": ("🌟", "Optimisme"),
    "pessimism": ("😔", "Pessimisme"),
    "sadness": ("😢", "Tristesse"),
    "surprise": ("😲", "Surprise"),
    "trust": ("🤝", "Confiance")
}

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 💜 Arabic Emotion AI")
    st.caption("Natural Language Processing")

    st.divider()

    st.markdown("### ⚙️ Paramètres")

    mode = st.selectbox(
        "Méthode de détection",
        ["Seuils optimisés", "Seuil uniforme (0.5)"]
    )

    st.divider()

    st.markdown("###  À propos du modèle")

    st.write("**Modèle :** AraBERTv0.2-Twitter")
    st.write("**Architecture :** BERT")
    st.write("**Tâche :** Multi-label classification")
    st.write("**Langue :** Arabe")

    st.divider()

    st.caption("Projet académique — Arabic Emotion Detection")

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>💜 Arabic Emotion Detection</h1>
    <p>Analyse intelligente des émotions dans les textes arabes grâce à l'intelligence artificielle et AraBERT.</p>
    <span>Natural Language Processing • Deep Learning • AraBERT</span>
</div>
""", unsafe_allow_html=True)

# ---------------- INPUT ----------------

st.markdown(
    '<div class="section-title"> Analysez votre texte</div>',
    unsafe_allow_html=True
)

st.write("Saisissez un texte en arabe pour identifier les émotions qu'il exprime.")

if "text_input" not in st.session_state:
    st.session_state.text_input = ""

st.markdown("**Quelques exemples à tester :**")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("😊 Joie et bonheur", use_container_width=True):
        st.session_state.text_input = "أنا سعيدة جدا بهذا الخبر وأشعر بالفرح والحب"

with col2:
    if st.button("😢 Tristesse", use_container_width=True):
        st.session_state.text_input = "أشعر بالحزن والوحدة وأفتقد أصدقائي كثيرا"

with col3:
    if st.button("😡 Colère", use_container_width=True):
        st.session_state.text_input = "أنا غاضب جدا من هذا الموقف ولا أستطيع تقبله"

user_text = st.text_area(
    "Votre texte :",
    key="text_input",
    height=130,
    placeholder="اكتب النص العربي هنا..."
)

col_analyze, col_clear = st.columns([3, 1])

with col_analyze:
    analyze = st.button(
        " Analyser les émotions",
        type="primary",
        use_container_width=True
    )

with col_clear:
    if st.button("🗑️ Effacer", use_container_width=True):
        st.session_state.text_input = ""
        st.rerun()

# ---------------- PREDICTION ----------------

if analyze:

    if not user_text.strip():
        st.warning("Veuillez saisir un texte avant de lancer l'analyse.")

    else:
        optimized = mode == "Seuils optimisés"

        with st.spinner(" AraBERT analyse votre texte..."):

            results = predict_emotions(
                user_text,
                optimized=optimized
            )

        detected = [
            r for r in results if r["detected"]
        ]

        st.divider()

        st.markdown(
            '<div class="section-title"> Résultats de l’analyse</div>',
            unsafe_allow_html=True
        )

        # Metrics
        c1, c2, c3 = st.columns(3)

        c1.metric("Émotions détectées", len(detected))
        c2.metric("Émotions analysées", len(results))
        c3.metric(
            "Mode utilisé",
            "Optimisé" if optimized else "Uniforme"
        )

        # Detected emotions
        st.markdown("### ✨ Émotions identifiées")

        if detected:

            cols = st.columns(3)

            for i, item in enumerate(
                sorted(detected, key=lambda x: x["probability"], reverse=True)
            ):
                emoji, french_name = EMOTION_INFO[item["emotion"]]
                score = item["probability"] * 100

                with cols[i % 3]:
                    st.markdown(
                        f"""
                        <div class="detected-card">
                            <div style="font-size:28px">{emoji}</div>
                            <div style="font-size:17px;font-weight:700">
                                {french_name}
                            </div>
                            <div style="font-size:25px;font-weight:800">
                                {score:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        else:
            st.info("Aucune émotion n'a dépassé le seuil choisi. Le texte peut être neutre.")

        # All emotions
        st.markdown("### Analyse détaillée des 11 émotions")

        df = pd.DataFrame([
            {
                "Émotion": EMOTION_INFO[r["emotion"]][1],
                "Score (%)": round(r["probability"] * 100, 2),
                "Détectée": "Oui" if r["detected"] else "Non"
            }
            for r in results
        ])

        df = df.sort_values("Score (%)", ascending=False)

        st.bar_chart(
            df.set_index("Émotion")[["Score (%)"]],
            horizontal=True
        )

        with st.expander("Afficher le tableau complet des probabilités"):
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Les scores représentent les probabilités estimées par AraBERT. "
            "Une émotion est détectée si son score dépasse le seuil sélectionné."
        )

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Arabic Emotion Detection | Powered by AraBERT & Streamlit<br>
    Academic NLP Project
</div>
""", unsafe_allow_html=True)
