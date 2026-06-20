import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# ==============================================================================
# CONFIGURATION DE LA PAGE
# ==============================================================================
st.set_page_config(
    page_title="Démo - Détection de Fraude Bancaire",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CSS PERSONNALISÉ
# ==============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Montserrat:wght@700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Montserrat', sans-serif; font-weight: 700; color: #1e293b; }

.main-title {
    background: linear-gradient(90deg, #1e3a8a, #3b82f6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.6rem;
    margin-bottom: 0.3rem;
}

/* --- KPI Cards --- */
.kpi-card {
    background: white;
    padding: 18px 20px;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    border: 1px solid #f1f5f9;
    transition: transform 0.2s;
    margin-bottom: 16px;
    text-align: center;
}
.kpi-card:hover { transform: translateY(-3px); }
.kpi-title { font-size: 0.8rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi-value { font-size: 1.8rem; font-weight: 700; color: #0f172a; margin-top: 4px; }

/* --- Model Result Cards --- */
.model-card {
    background: #ffffff;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.06);
    border: 1px solid #e2e8f0;
    text-align: center;
    height: 100%;
}
.model-card.best { 
    border: 3px solid #3b82f6; 
    background: #f8faff; 
    transform: scale(1.02);
    box-shadow: 0 8px 20px rgba(59,130,246,0.15);
}
.model-header { font-size: 1.1rem; font-weight: 700; color: #1e3a8a; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 2px solid #eff6ff; }
.badge { padding: 6px 14px; border-radius: 20px; font-size: 0.85rem; font-weight: 700; display: inline-block; margin-bottom: 10px; }
.badge.legit { background-color: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; }
.badge.fraud { background-color: #fef2f2; color: #dc2626; border: 1px solid #fecaca; }
.metric-row { display: flex; justify-content: space-between; font-size: 0.85rem; color: #475569; margin: 5px 0; padding: 3px 0; border-bottom: 1px solid #f8fafc; }
.metric-row b { color: #1e293b; }
.speed-badge { font-size: 0.8rem; background-color: #f8fafc; color: #64748b; padding: 4px 10px; border-radius: 6px; border: 1px solid #e2e8f0; display: inline-block; margin-top: 12px; }

.best-tag { font-size: 0.9rem; color: #3b82f6; font-weight: 700; margin-top: 6px; display: block; text-transform: uppercase;}
.correct-tag { font-size: 0.85rem; color: #059669; font-weight: 600; margin-top: 6px; display: block; }
.wrong-tag { font-size: 0.85rem; color: #dc2626; font-weight: 600; margin-top: 6px; display: block; }

.sidebar-info { font-size: 0.88rem; color: #475569; }

/* Section Header */
.section-header {
    background-color: #f8fafc;
    padding: 10px 15px;
    border-left: 4px solid #3b82f6;
    margin-top: 20px;
    margin-bottom: 15px;
    border-radius: 4px;
    font-weight: 600;
    color: #1e293b;
}

/* Custom buttons */
div.stButton > button:first-child {
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CHEMINS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")

# ==============================================================================
# CHARGEMENT DONNÉES & MODÈLES (mis en cache)
# ==============================================================================
@st.cache_data(show_spinner=False)
def get_clean_data():
    if not os.path.exists(DATA_PATH):
        st.error(f"Fichier introuvable : {DATA_PATH}")
        st.stop()
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    return df

@st.cache_resource(show_spinner=False)
def load_all_models():
    """Charge les 4 modèles tunés. Retourne un dict {nom_affichage: pipeline}."""
    model_map = [
        ("Régression Logistique",  "lr_tuned.pkl"),
        ("Arbre de Décision",      "dt_tuned.pkl"),
        ("SVM (SVC calibré)",       "svm_tuned.pkl"),
        ("Random Forest",          "rf_tuned.pkl"),
    ]
    loaded = {}
    for display_name, fname in model_map:
        fpath = os.path.join(BASE_DIR, "models", fname)
        if os.path.exists(fpath):
            loaded[display_name] = joblib.load(fpath)
        else:
            st.warning(f"Modèle manquant : {fname}")
    return loaded

# Global Metrics definition based on testing phase
GLOBAL_METRICS = {
    "Régression Logistique": {"F1": 0.1017, "Recall": 0.8737, "Precision": 0.0540, "AUC": 0.9620, "Acc": 0.9742},
    "Arbre de Décision":     {"F1": 0.0731, "Recall": 0.8211, "Precision": 0.0383, "AUC": 0.9382, "Acc": 0.9651},
    "SVM (SVC calibré)":     {"F1": 0.1018, "Recall": 0.8737, "Precision": 0.0540, "AUC": 0.9658, "Acc": 0.9742},
    "Random Forest":         {"F1": 0.7978, "Recall": 0.7684, "Precision": 0.8295, "AUC": 0.9843, "Acc": 0.9993},
}

# --- Chargement global ---
try:
    with st.spinner("Chargement des données et des modèles..."):
        df_clean = get_clean_data()
        loaded_models = load_all_models()

        # Scalers sur l'ensemble complet (même logique que les notebooks)
        scaler_amount = StandardScaler().fit(df_clean[['Amount']])
        scaler_time   = StandardScaler().fit(df_clean[['Time']])
except Exception as exc:
    st.error(f"Erreur d'initialisation : {exc}")
    st.stop()

# ==============================================================================
# NAVIGATION SIDEBAR
# ==============================================================================
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1563013544-824ae1b704d3?auto=format&fit=crop&q=80&w=400", use_container_width=True)
    st.title(" Detection Fraude Bancaire")
    st.markdown("<p class='sidebar-info'><b>Démo Interactive - Soutenance</b><br>Université Hassan II | FSTM</p>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigation :", [
        "Visualisation des Données",
        "Banc d'Essai",
        "Explicabilité SHAP",
    ])
    st.markdown("---")
    st.info("Random Forest est notre modèle retenu (F1=79.78%).")


# ==============================================================================
# PAGE 1 - DASHBOARD & EDA
# ==============================================================================
if page == "Visualisation des Données":
    st.markdown("<h1 class='main-title'>Tableau de Bord et Données</h1>", unsafe_allow_html=True)
    st.caption("Aperçu de notre ensemble de données déséquilibré de cartes de crédit.")
    st.markdown("---")

    fraud_count = df_clean['Class'].value_counts()[1]
    fraud_rate  = fraud_count / len(df_clean) * 100

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='kpi-card'><div class='kpi-title'>Transactions Totales</div><div class='kpi-value'>{len(df_clean):,}</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='kpi-card'><div class='kpi-title'>Cas de Fraude</div><div class='kpi-value' style='color:#ef4444;'>{fraud_count}</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='kpi-card'><div class='kpi-title'>Taux de Fraude</div><div class='kpi-value' style='color:#f59e0b;'>{fraud_rate:.3f}%</div></div>", unsafe_allow_html=True)

    tab_eda, tab_distrib, tab_corr, tab_smote = st.tabs([
        "Répartition des Classes", 
        "Distributions Amount/Time",
        "Corrélations et Bivariée",
        "Impact du SMOTE"
    ])

    with tab_eda:
        st.markdown("<div class='section-header'>Analyse du Déséquilibre</div>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            vc = df_clean['Class'].value_counts()
            fig_d = go.Figure(go.Pie(
                labels=['Légitimes (0)', 'Fraudes (1)'],
                values=vc.values,
                hole=.42,
                marker_colors=['#10b981','#ef4444'],
            ))
            fig_d.update_layout(template="plotly_white", margin=dict(t=30, b=30))
            st.plotly_chart(fig_d, use_container_width=True)
        with col2:
            st.warning("""
            **Problème Central du Projet :**
            
            Le dataset est extrêmement déséquilibré avec seulement **0.17% de fraudes**.
            
            Un modèle "naïf" qui prédit toujours "Légitime" aurait une Accuracy de 99.83%, mais raterait 100% des fraudes.
            
            **Solution adoptée :** 
            - Utilisation de **SMOTE** dans notre pipeline pour générer des données synthétiques.
            - Focus absolu sur **F1-Score** et **Recall** lors du choix du modèle final.
            """)

    with tab_distrib:
        st.markdown("<div class='section-header'>Caractéristiques temporelles et monétaires</div>", unsafe_allow_html=True)
        c_a, c_t = st.columns(2)
        with c_a:
            fig_a = px.histogram(df_clean, x="Amount", color="Class",
                                  color_discrete_map={0:'#10b981',1:'#ef4444'},
                                  log_y=True, nbins=100, barmode='overlay',
                                  title="Distribution des montants (log)")
            fig_a.update_layout(template="plotly_white")
            st.plotly_chart(fig_a, use_container_width=True)
        with c_t:
            fig_t = px.histogram(df_clean, x="Time", color="Class",
                                  color_discrete_map={0:'#10b981',1:'#ef4444'},
                                  nbins=50, barmode='overlay',
                                  title="Distribution dans le temps")
            fig_t.update_layout(template="plotly_white")
            st.plotly_chart(fig_t, use_container_width=True)
            
    with tab_corr:
        st.markdown("<div class='section-header'>Corrélations et Variables discriminantes</div>", unsafe_allow_html=True)
        c_corr1, c_corr2 = st.columns(2)
        with c_corr1:
            p = os.path.join(NOTEBOOKS_DIR, "heatmap_correlations.png")
            if os.path.exists(p):
                st.image(p, caption="Matrice de corrélation (Features V)", use_container_width=True)
        with c_corr2:
            p2 = os.path.join(NOTEBOOKS_DIR, "boxplots_top_features.png")
            if os.path.exists(p2):
                st.image(p2, caption="Différence flagrante (Fraude vs Normal) sur les Tops Features", use_container_width=True)
            st.info("**Observation :** Les variables V14, V12 et V17 montrent des distributions radicalement différentes entre les cas de fraude et les transactions normales. Elles seront les piliers de notre modèle.")
            
    with tab_smote:
        st.markdown("<div class='section-header'>Oversampling : Résolution du déséquilibre par SMOTE</div>", unsafe_allow_html=True)
        st.markdown("Pour que notre modèle puisse apprendre à détecter la fraude, nous avons artificiellement équilibré le jeu d'entraînement avec l'algorithme **SMOTE (Synthetic Minority Over-sampling Technique)**.")
        c_s1, c_s2 = st.columns([2, 1])
        with c_s1:
            p3 = os.path.join(NOTEBOOKS_DIR, "smote_before_after.png")
            if os.path.exists(p3):
                st.image(p3, caption="Comparaison des distributions avant et après SMOTE", use_container_width=True)
        with c_s2:
            st.success("""
            **Avantages du SMOTE :**
            - Évite le surapprentissage (overfitting) de la classe majoritaire.
            - Crée de vrais exemples synthétiques proches des fraudes réelles.
            - Fait décoller notre Recall de 50% à plus de 80%.
            """)


# ==============================================================================
# PAGE 2 - BANC D'ESSAI MULTI-MODÈLES
# ==============================================================================
elif page == "Banc d'Essai":
    st.markdown("<h1 class='main-title'>Banc d'Essai et Évaluation</h1>", unsafe_allow_html=True)
    st.markdown("Testez les performances de détection. Vous pouvez simuler une seule transaction ou évaluer un lot entier de transactions.")
    st.markdown("---")

    tab_manuel, tab_auto = st.tabs(["Test Manuel (Transaction Unique)", "Test Automatique (Lot de Transactions)"])

    # --- ONGLET TEST MANUEL ---
    with tab_manuel:
        st.markdown("### 1. Source de la transaction")
        
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        
        if 'test_mode' not in st.session_state:
            st.session_state['test_mode'] = 'auto_fraud'
            st.session_state['test_tx'] = df_clean[df_clean['Class'] == 1].sample(1, random_state=42).iloc[0]

        with col_btn1:
            if st.button("Générer LÉGITIME (Aléatoire)", use_container_width=True):
                st.session_state['test_mode'] = 'auto_legit'
                st.session_state['test_tx'] = df_clean[df_clean['Class'] == 0].sample(1).iloc[0]
                st.session_state['run_inference'] = False
        with col_btn2:
            if st.button("Générer FRAUDE (Aléatoire)", use_container_width=True):
                st.session_state['test_mode'] = 'auto_fraud'
                st.session_state['test_tx'] = df_clean[df_clean['Class'] == 1].sample(1).iloc[0]
                st.session_state['run_inference'] = False
        with col_btn3:
            if st.button("Saisie Manuelle", use_container_width=True):
                st.session_state['test_mode'] = 'manual'
                st.session_state['run_inference'] = False

        features_inference = None
        actual_class = None

        st.markdown("### 2. Données de la transaction à tester")
        
        if st.session_state['test_mode'] in ['auto_legit', 'auto_fraud']:
            tx = st.session_state['test_tx']
            actual_class = int(tx['Class'])
            
            st.info(f"**VÉRITÉ TERRAIN (Classe réelle) :** **{'FRAUDE' if actual_class == 1 else 'TRANSACTION LÉGITIME'}**")
            
            # Display features in a nice table
            df_display = pd.DataFrame(tx).T.drop(columns=['Class'])
            st.dataframe(df_display, use_container_width=True, hide_index=True)

            # Prepare for inference
            scaled_amount = scaler_amount.transform([[tx['Amount']]])[0][0]
            scaled_time   = scaler_time.transform([[tx['Time']]])[0][0]
            feat = {f'V{i}': [tx[f'V{i}']] for i in range(1, 29)}
            feat['Amount_scaled'] = [scaled_amount]
            feat['Time_scaled']   = [scaled_time]
            features_inference = pd.DataFrame(feat)

        else:
            # Manual Mode
            st.info("Ajustez les valeurs ci-dessous (les variables non affichées seront fixées à 0).")
            c1, c2, c3 = st.columns(3)
            with c1:
                raw_amount = st.number_input("Montant ($)", 0.0, 25000.0, 1500.0)
                raw_time   = st.number_input("Temps (sec)", 0.0, 180000.0, 50000.0)
            with c2:
                inp_v14 = st.slider("V14 (Très négatif = suspect)", -20.0, 10.0, -8.0)
                inp_v12 = st.slider("V12", -15.0, 10.0, -5.0)
                inp_v17 = st.slider("V17", -15.0, 10.0, -5.0)
            with c3:
                inp_v4  = st.slider("V4 (Positif = suspect)", -10.0, 20.0, 5.0)
                inp_v11 = st.slider("V11", -10.0, 15.0, 3.0)
                inp_v3  = st.slider("V3", -10.0, 15.0, -2.0)

            scaled_amount = scaler_amount.transform([[raw_amount]])[0][0]
            scaled_time   = scaler_time.transform([[raw_time]])[0][0]

            manual_vals = {'V14': inp_v14,'V12': inp_v12,'V17': inp_v17,'V4': inp_v4, 'V11': inp_v11, 'V3': inp_v3}
            feat = {}
            for i in range(1, 29):
                feat[f'V{i}'] = [manual_vals.get(f'V{i}', 0.0)]
            feat['Amount_scaled'] = [scaled_amount]
            feat['Time_scaled']   = [scaled_time]
            features_inference = pd.DataFrame(feat)
            actual_class = None

        st.markdown("### 3. Inférence et Comparaison")
        if st.button("Lancer l'inférence sur les 4 modèles", type="primary", use_container_width=True):
            st.session_state['run_inference'] = True

        if st.session_state.get('run_inference', False):
            st.markdown("<div class='section-header'>Résultats du test</div>", unsafe_allow_html=True)
            
            models_order = [
                ("Régression Logistique",  False),
                ("Arbre de Décision",      False),
                ("SVM (SVC calibré)",       False),
                ("Random Forest",          True),
            ]

            cols = st.columns(4)
            
            for col_widget, (m_name, is_best) in zip(cols, models_order):
                with col_widget:
                    if m_name not in loaded_models:
                        st.error("Modèle absent")
                        continue
                    
                    model = loaded_models[m_name]
                    t0 = time.perf_counter()
                    pred  = int(model.predict(features_inference)[0])
                    proba = float(model.predict_proba(features_inference)[0][1])
                    t1 = time.perf_counter()
                    lat_ms = (t1 - t0) * 1000

                    card_class = "model-card best" if is_best else "model-card"
                    badge_cls  = "fraud" if pred == 1 else "legit"
                    badge_lbl  = "PRÉDIT : FRAUDE" if pred == 1 else "PRÉDIT : LÉGITIME"
                    
                    accuracy_tag = ""
                    if actual_class is not None:
                        if pred == actual_class:
                            accuracy_tag = "<div class='correct-tag'>Succès</div>"
                        else:
                            accuracy_tag = "<div class='wrong-tag'>Échec</div>"

                    best_tag = "<div class='best-tag'>MODÈLE RETENU</div>" if is_best else "<div class='best-tag' style='color:transparent;'>-</div>"

                    metrics = GLOBAL_METRICS[m_name]
                    
                    html_card = f"""
<div class='{card_class}'>
{best_tag}
<div class='model-header'>{m_name}</div>
<div class='badge {badge_cls}'>{badge_lbl}</div>
<div style='background:#f8fafc; padding:8px; border-radius:6px; margin-bottom:10px;'>
<div class='metric-row'><span>Probabilité Fraude</span><b>{proba*100:.1f}%</b></div>
<div class='speed-badge' style='margin:0;'>Latence : {lat_ms:.1f} ms</div>
</div>
{accuracy_tag}
<hr style='margin: 10px 0; border:none; border-top:1px dashed #cbd5e1;'>
<div style='text-align:left;'>
<div style='font-size:0.75rem; color:#64748b; font-weight:700; margin-bottom:4px;'>PERFORMANCE GLOBALE :</div>
<div class='metric-row'><span>F1-Score</span><b>{metrics['F1']:.4f}</b></div>
<div class='metric-row'><span>Recall</span><b>{metrics['Recall']:.4f}</b></div>
<div class='metric-row'><span>Precision</span><b>{metrics['Precision']:.4f}</b></div>
<div class='metric-row'><span>Accuracy</span><b>{metrics['Acc']:.4f}</b></div>
</div>
</div>
"""
                    st.markdown(html_card, unsafe_allow_html=True)
                    
                    fig_g = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=proba * 100,
                        number={'suffix': '%', 'font': {'size': 14}},
                        gauge={
                            'axis': {'range': [0, 100], 'tickwidth': 1},
                            'bar': {'color': "#dc2626" if proba >= 50 else "#059669"},
                            'steps': [{'range': [0, 50], 'color': '#ecfdf5'}, {'range': [50, 100],'color': '#fef2f2'}],
                            'threshold': {'line': {'color': "orange", 'width': 2}, 'thickness': 0.75, 'value': 50}
                        }
                    ))
                    fig_g.update_layout(height=120, margin=dict(l=5, r=5, t=5, b=5))
                    st.plotly_chart(fig_g, use_container_width=True, key=f"gauge_{m_name}")

    # --- ONGLET TEST AUTOMATIQUE ---
    with tab_auto:
        st.markdown("### 1. Configuration du Lot (Batch)")
        st.write("Sélectionnez le nombre de transactions à tester. Le système mélangera des transactions légitimes et frauduleuses.")
        
        batch_size = st.slider("Taille du lot", min_value=50, max_value=2000, value=500, step=50)
        
        if st.button("Lancer le Test Automatique (Random Forest)", type="primary"):
            with st.spinner("Exécution du modèle sur le lot..."):
                # Tirage aléatoire (on force un peu de fraudes pour que ça soit intéressant)
                df_legit = df_clean[df_clean['Class'] == 0]
                df_fraud = df_clean[df_clean['Class'] == 1]
                
                # Assurons-nous qu'il y a un certain pourcentage de fraudes dans le test batch (~2-5%)
                n_fraud = max(1, int(batch_size * 0.05))
                n_legit = batch_size - n_fraud
                
                # Éviter de tirer plus que ce qu'on a
                n_fraud = min(n_fraud, len(df_fraud))
                n_legit = min(n_legit, len(df_legit))
                
                batch_df = pd.concat([
                    df_legit.sample(n_legit, random_state=int(time.time())),
                    df_fraud.sample(n_fraud, random_state=int(time.time()))
                ]).sample(frac=1).reset_index(drop=True)
                
                y_true = batch_df['Class']
                X_raw = batch_df.drop(columns=['Class'])
                
                # Préparation des features
                X_scaled = X_raw.copy()
                X_scaled['Amount_scaled'] = scaler_amount.transform(X_raw[['Amount']])
                X_scaled['Time_scaled'] = scaler_time.transform(X_raw[['Time']])
                
                feat_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_scaled', 'Time_scaled']
                X_inference = X_scaled[feat_cols]
                
                model_rf = loaded_models.get("Random Forest")
                
                if model_rf is not None:
                    t0 = time.perf_counter()
                    y_pred = model_rf.predict(X_inference)
                    y_proba = model_rf.predict_proba(X_inference)[:, 1]
                    t1 = time.perf_counter()
                    
                    st.success(f"Test terminé sur {len(batch_df)} transactions en {(t1-t0):.3f} secondes.")
                    
                    # Métriques
                    acc = accuracy_score(y_true, y_pred)
                    prec = precision_score(y_true, y_pred, zero_division=0)
                    rec = recall_score(y_true, y_pred, zero_division=0)
                    f1 = f1_score(y_true, y_pred, zero_division=0)
                    
                    cm = confusion_matrix(y_true, y_pred)
                    
                    col_met1, col_met2, col_met3, col_met4 = st.columns(4)
                    col_met1.metric("Accuracy", f"{acc*100:.2f}%")
                    col_met2.metric("Precision", f"{prec*100:.2f}%")
                    col_met3.metric("Recall", f"{rec*100:.2f}%")
                    col_met4.metric("F1-Score", f"{f1*100:.2f}%")
                    
                    st.markdown("---")
                    col_plot1, col_plot2 = st.columns([1, 1])
                    
                    with col_plot1:
                        st.markdown("#### Matrice de Confusion")
                        fig_cm = px.imshow(cm, 
                                           text_auto=True, 
                                           color_continuous_scale='Blues',
                                           labels=dict(x="Prédiction", y="Vérité Terrain"),
                                           x=['Légitime', 'Fraude'],
                                           y=['Légitime', 'Fraude'])
                        fig_cm.update_layout(margin=dict(t=30, l=10, r=10, b=10))
                        st.plotly_chart(fig_cm, use_container_width=True)
                    
                    with col_plot2:
                        st.markdown("#### Fraudes Détectées (Échantillon)")
                        fraud_detected = batch_df.copy()
                        fraud_detected['Prédiction'] = y_pred
                        fraud_detected['Probabilité'] = y_proba
                        # Filtre sur les Vrais Positifs ou Faux Positifs (les transactions identifiées comme fraudes)
                        flagged = fraud_detected[fraud_detected['Prédiction'] == 1].copy()
                        flagged['Probabilité'] = flagged['Probabilité'].apply(lambda x: f"{x*100:.1f}%")
                        flagged['Statut'] = flagged['Class'].apply(lambda x: "Vrai Positif" if x == 1 else "Faux Positif")
                        
                        st.dataframe(flagged[['Time', 'Amount', 'Probabilité', 'Statut']].head(15), use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 3 - EXPLICABILITÉ SHAP
# ==============================================================================
elif page == "Explicabilité SHAP":
    st.markdown("<h1 class='main-title'>Explicabilité du Modèle (SHAP)</h1>", unsafe_allow_html=True)
    st.markdown("Comprendre **pourquoi** le Random Forest prend ses décisions permet d'auditer et de faire confiance au modèle (Black-Box to Glass-Box).")
    st.markdown("---")

    st.markdown("### 1. Vision Globale : Quelles variables importent le plus ?")
    st.info("Le graphique d'importance absolue montre quelles variables le modèle Random Forest utilise en priorité pour identifier une transaction frauduleuse.")
    
    col_1, col_2 = st.columns([3, 2])
    with col_1:
        p = os.path.join(NOTEBOOKS_DIR, "shap_importance_bar.png")
        if os.path.exists(p):
            st.image(p, caption="Top Features (Impact moyen absolu)", use_container_width=True)
        else:
            st.warning("Image shap_importance_bar.png non trouvée.")
    with col_2:
        st.markdown("""
        **Observations Clés :**
        - Les variables **V14**, **V12**, **V17** et **V10** dominent les décisions du modèle.
        - Ces variables sont issues de la PCA (Analyse en Composantes Principales) appliquée initialement par la banque pour masquer les données sensibles des utilisateurs.
        - Les variables non-anonymisées `Amount` (Montant) et `Time` (Temps) ont étonnamment **très peu d'impact** comparé aux composantes V.
        """)
    
    st.markdown("---")

    st.markdown("### 2. Impact Directionnel : Comment agissent les variables ?")
    st.info("Le *Beeswarm Plot* montre l'impact de la **valeur** de la variable (Rouge = Valeur élevée, Bleu = Valeur faible) sur la **prédiction de fraude** (Axe Horizontal).")
    
    col_3, col_4 = st.columns([3, 2])
    with col_3:
        p = os.path.join(NOTEBOOKS_DIR, "shap_beeswarm.png")
        if os.path.exists(p):
            st.image(p, caption="Beeswarm Plot (Distribution de l'impact)", use_container_width=True)
    with col_4:
        st.markdown("""
        **Interprétation :**
        - **V14 (Première ligne) :** Les points **bleus** (valeurs très négatives) s'étirent fortement vers la droite. Cela signifie qu'une valeur de V14 très faible pousse violemment le modèle à prédire "Fraude".
        - **V4 & V11 :** Pour ces variables, ce sont les points **rouges** (valeurs élevées) qui poussent le modèle vers la fraude.
        
        *Le Random Forest est donc particulièrement sensible aux transactions ayant un V14 faible et un V4 élevé.*
        """)

    st.markdown("---")

    st.markdown("### 3. Cas Pratique : Justifier une décision précise (Local SHAP)")
    st.info("Exemple de justification pour une transaction individuelle (Waterfall Plot). Très utile pour répondre à une réclamation client ou pour un audit (RGPD Art. 22).")
    
    p = os.path.join(NOTEBOOKS_DIR, "shap_waterfall_comparaison.png")
    if os.path.exists(p):
        st.image(p, caption="Décomposition d'une prédiction : Transaction Normale vs Transaction Frauduleuse", use_container_width=True)
        st.markdown("""
        **Comparaison :**
        - **À gauche (Normale) :** Les variables maintiennent le score près du seuil de base (négatif, donc Légitime).
        - **À droite (Fraude) :** On observe clairement comment les valeurs spécifiques de `V14 = -8.07` et `V10 = -5.52` apportent une contribution massive (+15%) qui pousse la probabilité finale à quasiment 100% de certitude de fraude.
        """)
    else:
        st.warning("Image shap_waterfall_comparaison.png non trouvée.")
