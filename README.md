# Projet de Détection de Fraude Bancaire (PFE)

## Description
Ce projet s'inscrit dans le cadre d'un **Projet de Fin d'Études (PFE)**. Il vise à développer et déployer un système intelligent de détection de fraudes bancaires en utilisant des techniques d'Apprentissage Automatique (Machine Learning). L'objectif est d'identifier les transactions frauduleuses avec une grande précision, tout en minimisant les fausses alertes.

Le projet inclut une analyse exploratoire des données (EDA), l'entraînement de divers modèles, l'optimisation des hyperparamètres, l'interprétabilité des résultats, et le déploiement d'une application web interactive.

## Fonctionnalités
- **Analyse Exploratoire des Données (EDA)** : Compréhension des distributions de données, détection de valeurs aberrantes et gestion du déséquilibre des classes.
- **Entraînement de Modèles (Machine Learning)** : Utilisation de différents algorithmes tels que :
  - Régression Logistique (Logistic Regression)
  - Arbres de Décision (Decision Tree)
  - Forêt Aléatoire (Random Forest)
  - Machines à Vecteurs de Support (SVM)
- **Optimisation (Tuning)** : Amélioration des performances des modèles pour garantir les meilleures métriques possibles (Précision, Rappel, F1-Score).
- **Interprétabilité (SHAP)** : Explication des prédictions des modèles en utilisant les valeurs SHAP pour garantir la transparence des décisions de l'IA.
- **Application Web Interactive** : Une interface utilisateur développée avec **Streamlit** pour tester les modèles sur de nouvelles transactions en temps réel et afficher les métriques de performance.

### Aperçu de l'Application

**Tableau de Bord**
![Tableau de Bord](images/dash.png)

**Test de Prédiction**
![Test de Prédiction](images/essaie.png)

**Interprétabilité (SHAP)**
![Interprétabilité (SHAP)](images/shap.png)

## Structure du Projet

```text
Projet.Détection de Fraude Bancaire
│
├── app/                    # Application web Streamlit
│   ├── app.py                 # Script principal de l'application
│   └── requirements.txt       # Dépendances spécifiques pour l'application
│
├── data/                   # Dossier contenant les jeux de données
│
├── models/                 # Modèles de Machine Learning sauvegardés (.pkl)
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── svm_rbf.pkl
│   ├── shap_explainer.pkl
│   └── ... (modèles optimisés)
│
├── notebooks/              # Dossier des Jupyter Notebooks supplémentaires
│
├── EDA_fraud_detection.ipynb  # Notebook d'Analyse Exploratoire des Données
├── modeles_fraud_detection.ipynb # Notebook d'entraînement et évaluation
├── tuning_rapide.ipynb        # Notebook d'optimisation des hyperparamètres
└── shap.ipynb                 # Notebook d'interprétabilité des modèles (SHAP)
```

## Technologies Utilisées
- **Langage** : Python 3
- **Data Science & ML** : `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`
- **Visualisation** : `matplotlib`, `seaborn`, `plotly`
- **Interprétabilité ML** : `shap`
- **Déploiement Web** : `streamlit`
- **Sérialisation** : `joblib`

## Installation et Exécution en Local

> **Note importante concernant les Modèles et Données** :
> En raison des limites de taille de fichiers sur GitHub, le dossier `data/` (jeux de données) et le dossier `models/` (contenant les modèles entraînés `.pkl`) ne sont pas inclus dans ce dépôt. 
> 
> **Comment faire fonctionner l'application ?**
> - **Option 1** : [Insérez ici le lien de téléchargement (Google Drive / Kaggle, etc.)] de vos modèles et données. Téléchargez-les, puis placez-les respectivement dans les dossiers `models/` et `data/` à la racine du projet.
> - **Option 2** : Téléchargez le jeu de données depuis [Source du Dataset], placez-le dans `data/`, puis exécutez les Notebooks (`EDA_fraud_detection.ipynb` puis `modeles_fraud_detection.ipynb`) pour entraîner et générer vous-même les modèles `.pkl` dans le dossier `models/`.

1. **Cloner le dépôt (si hébergé sur GitHub)**
   ```bash
   git clone <URL_DU_REPO>
   cd "Projet.Détection de Fraude Bancaire"
   ```

2. **Créer un environnement virtuel (Recommandé)**
   ```bash
   # Sur Windows
   python -m venv env
   env\Scripts\activate
   
   # Sur Linux/Mac
   python3 -m venv env
   source env/bin/activate
   ```

3. **Installer les dépendances**
   ```bash
   pip install -r app/requirements.txt
   ```

4. **Lancer l'application Streamlit**
   ```bash
   cd app
   streamlit run app.py
   ```
   L'application sera accessible depuis votre navigateur à l'adresse : `http://localhost:8501`.

## Résultats et Performances
L'évaluation des différents algorithmes a montré que le modèle **Random Forest** est le plus performant pour cette tâche. Il a obtenu un **F1-Score de 79.78%** et une **AUC de 98.43%**, démontrant une excellente capacité à identifier les transactions frauduleuses (Rappel de 76.84%) tout en maintenant une précision globale exceptionnelle (99.93%).

## Auteur(s)
- **Lkouhel Abdessamad** - *(Data Science)*
