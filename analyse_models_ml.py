# analyse_models_ml.py
# Projet ML : KNN, K-means et SVM sur la base Bank Marketing

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    adjusted_rand_score,
    silhouette_score
)
from sklearn.decomposition import PCA

# ======================
# 1️⃣ Chargement des données
# ======================
if not os.path.exists("bank-additional-full.csv"):
    raise FileNotFoundError(
        "❌ Le fichier 'bank-additional-full.csv' est introuvable.\n"
        "➡ Place-le dans le même dossier que analyse_models_ml.py"
    )

df = pd.read_csv("bank-additional-full.csv", sep=';')

print("Dimensions de la base :", df.shape)
print(df.head())

# ======================
# 2️⃣ Préparation et nettoyage
# ======================
# Encodage des variables catégorielles
cat_columns = df.select_dtypes(include=['object']).columns
encoder = LabelEncoder()

for col in cat_columns:
    df[col] = encoder.fit_transform(df[col])

# Variables indépendantes et cible
X = df.drop("y", axis=1)
y = df["y"]

# Standardisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ======================
# 3️⃣ Séparation train / test
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================
# 4️⃣ KNN
# ======================
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

print("\n===== KNN =====")
print("Accuracy :", accuracy_score(y_test, y_pred_knn))
print("Confusion Matrix :\n", confusion_matrix(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))

# ======================
# 5️⃣ SVM
# ======================
svm = SVC(kernel="rbf", C=1)
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)

print("\n===== SVM =====")
print("Accuracy :", accuracy_score(y_test, y_pred_svm))
print("Confusion Matrix :\n", confusion_matrix(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# ======================
# 6️⃣ K-means
# ======================
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

ari = adjusted_rand_score(y, clusters)
silhouette = silhouette_score(X_scaled, clusters)

print("\n===== K-means =====")
print("Adjusted Rand Index :", ari)
print("Silhouette Score :", silhouette)

# ======================
# 7️⃣ Visualisation K-means (PCA)
# ======================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="viridis", alpha=0.6)
plt.title("Clustering K-means (projection PCA)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar(label="Cluster")
plt.show()

# ======================
# 8️⃣ Comparaison finale
# ======================
print("\n===== Comparaison finale =====")
print("Accuracy KNN :", accuracy_score(y_test, y_pred_knn))
print("Accuracy SVM :", accuracy_score(y_test, y_pred_svm))
print("ARI K-means :", ari)

print("\nConclusion :")
if accuracy_score(y_test, y_pred_svm) > accuracy_score(y_test, y_pred_knn):
    print("✅ Le meilleur modèle supervisé est : SVM")
else:
    print("✅ Le meilleur modèle supervisé est : KNN")
