# Titanic preprocessing & modeling pipeline
# Fichier prêt à exécuter pour le Projet 02

import re
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.impute import SimpleImputer

# -----------------------------
# 0. Settings (affichage)
# -----------------------------
pd.set_option('display.max_columns', 200)
pd.set_option('display.width', 120)

# -----------------------------
# 1. Chargement & EDA
# -----------------------------

df = sns.load_dataset('titanic')
print('\n--- Head (5) ---')
print(df.head())

print('\n--- Info ---')
print(df.info())

print('\n--- Describe (num) ---')
print(df.describe())

print('\n--- Valeurs manquantes (par colonne) ---')
print(df.isna().sum())

print('\n--- Duplicates ---')
print('Nombre de doublons:', df.duplicated().sum())

# Visualisations rapides (commenter si exécution non-interactive)
try:
    plt.figure(figsize=(8,4))
    sns.countplot(x='survived', data=df)
    plt.title('Répartition Survécu')
    plt.show()

    numeric_cols = ['age','fare','sibsp','parch']
    df[numeric_cols].hist(bins=20, figsize=(10,6))
    plt.suptitle('Distributions numériques')
    plt.show()

    plt.figure(figsize=(8,4))
    sns.countplot(x='class', hue='survived', data=df)
    plt.title('Classe vs Survie')
    plt.show()
except Exception:
    pass

# -----------------------------
# 2. Nettoyage des données
# -----------------------------

# a) Supprimer les doublons si présent
if df.duplicated().sum() > 0:
    df = df.drop_duplicates()
    print('\nDoublons supprimés')

# b) Colonnes à supprimer (conformément aux consignes)
cols_to_drop = ['alive', 'who', 'adult_male', 'embark_town']  # on supprime 'embark_town' et 'alive','who' comme demandé
# NOTE: 'deck' est souvent très manquant; on peut la garder ou la supprimer. Ici on la supprime également pour rester simple.
cols_to_drop += ['deck']

for c in cols_to_drop:
    if c in df.columns:
        df = df.drop(columns=c)

print('\nColonnes après suppression:', df.columns.tolist())

# c) Gestion des valeurs manquantes
# - age: imputer par la médiane
# - embarked: imputer par le mode
# - fare: garder tel quel (peu de manquants)

imputer_median = SimpleImputer(strategy='median')
if df['age'].isna().sum() > 0:
    df['age'] = imputer_median.fit_transform(df[['age']])

if df['embarked'].isna().sum() > 0:
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# Vérifier
print('\nValeurs manquantes après imputation:')
print(df.isna().sum())

# -----------------------------
# 3. Ingénierie des caractéristiques
# -----------------------------

# Family size
if {'sibsp','parch'}.issubset(df.columns):
    df['FamilySize'] = df['sibsp'] + df['parch'] + 1

# IsAlone
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

# Extraire le titre du nom (s'il existe)
if 'name' in df.columns:
    def extract_title(name):
        m = re.search(r",\s*([^.,]+)\.", str(name))
        if m:
            return m.group(1).strip()
        return 'Unknown'

    df['Title'] = df['name'].apply(extract_title)
    # Regrouper les titres rares
    title_counts = df['Title'].value_counts()
    rare_titles = title_counts[title_counts < 10].index
    df['Title'] = df['Title'].replace(list(rare_titles), 'Rare')
else:
    # Si le jeu de données ne contient pas de 'name', créer une colonne vide
    df['Title'] = 'Unknown'

# Supprimer/transformer d'autres colonnes inutiles avant modélisation
# Gardons 'embarked', 'sex', 'class' (pour information: 'class' est catégorielle et redondante avec 'pclass')
if 'class' in df.columns and 'pclass' in df.columns:
    # 'class' redondant -> drop
    df = df.drop(columns=['class'])

# -----------------------------
# 4. Gestion des outliers (IQR pour fare)
# -----------------------------

if 'fare' in df.columns:
    Q1 = df['fare'].quantile(0.25)
    Q3 = df['fare'].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    # Option: cliper les valeurs extrêmes
    df['fare_clipped'] = df['fare'].clip(lower, upper)
else:
    df['fare_clipped'] = 0.0

# -----------------------------
# 5. Encodage catégoriel
# -----------------------------

# Colonnes catégorielles candidates
cat_cols = []
for c in ['sex','embarked','Title']:
    if c in df.columns:
        cat_cols.append(c)

# One-hot pour la plupart, label pour 'Title' si ordinale souhaitée (ici one-hot)
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

print('\nColonnes après encodage:', df.columns.tolist())

# -----------------------------
# 6. Mise à l'échelle
# -----------------------------

num_cols = [c for c in ['age','fare_clipped','FamilySize'] if c in df.columns]
print('\nColonnes numériques à scaler:', num_cols)

# Utiliser RobustScaler pour réduire l'impact des outliers
scaler = RobustScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# -----------------------------
# 7. Préparation X/y et split
# -----------------------------

if 'survived' not in df.columns:
    raise ValueError("La colonne cible 'survived' est introuvable dans le jeu de données.")

X = df.drop(columns=['survived','name']) if 'name' in df.columns else df.drop(columns=['survived'])
y = df['survived']

# Split stratifié
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print('\nShapes -> X_train, X_test:', X_train.shape, X_test.shape)

# -----------------------------
# 8. Modélisation
# -----------------------------

# Logistic Regression
log_reg = LogisticRegression(max_iter=500)
log_reg.fit(X_train, y_train)

# KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

models = {'LogisticRegression': log_reg, 'KNN': knn}

# -----------------------------
# 9. Évaluation
# -----------------------------

for name, model in models.items():
    print(f"\n--- Résultats: {name} ---")
    y_pred = model.predict(X_test)
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print('\nConfusion matrix:\n', confusion_matrix(y_test, y_pred))
    print('\nClassification report:\n', classification_report(y_test, y_pred))

# -----------------------------
# 10. Conclusions rapides
# -----------------------------

print('\nRemarques:')
print('- On a imputé age (médiane), embarked (mode).')
print("- On a créé FamilySize, IsAlone, Title, et 'fare_clipped' (IQR clipping).")
print('- Encodage: one-hot sur sex, embarked, Title (drop_first=True).')
print('- Mise à l\'échelle: RobustScaler sur colonnes numériques choisies.')
print('- Split stratifié 80/20. Comparez les métriques affichées pour choisir le modèle final.')
