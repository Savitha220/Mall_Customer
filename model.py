import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df = pd.read_csv("mall.csv")
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def find_best_k(Xs, kmin=2, kmax=8):
    best_k = None
    best_score = -1
    scores = {}
    for k in range(kmin, kmax+1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        score = silhouette_score(Xs, labels)
        scores[k] = score
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, scores

k = 5

kmeans = KMeans(n_clusters=k, random_state=42, n_init=50, max_iter=500)
kmeans.fit(X_scaled)


centroids = scaler.inverse_transform(kmeans.cluster_centers_)
centroid_df = pd.DataFrame(centroids, columns=['Annual Income (k$)', 'Spending Score (1-100)'])
print("Cluster centroids (original scale):\n", centroid_df)


income_q33, income_q66 = np.percentile(X['Annual Income (k$)'], [33, 66])
spend_q33, spend_q66 = np.percentile(X['Spending Score (1-100)'], [33, 66])

def tercile_cat(value, q33, q66):
    if value <= q33:
        return "Low"
    elif value <= q66:
        return "Middle"
    else:
        return "High"

cluster_labels = {}
for i, row in centroid_df.iterrows():
    inc_cat = tercile_cat(row['Annual Income (k$)'], income_q33, income_q66)
    spd_cat = tercile_cat(row['Spending Score (1-100)'], spend_q33, spend_q66)

    if inc_cat == "High" and spd_cat == "High":
        label = "💎 Luxury Spenders"
    elif inc_cat == "Low" and spd_cat == "Low":
        label = "🧾 Budget Shoppers"
    elif inc_cat == "High" and spd_cat == "Low":
        label = "🏦 High Income - Low Spend"
    elif inc_cat == "Low" and spd_cat == "High":
        label = "🛍️ Shopaholics"
    else:
        label = f"⚖️ {inc_cat} Income - {spd_cat} Spend"

    cluster_labels[i] = label

print("Auto-derived cluster labels:", cluster_labels)


df['Cluster'] = kmeans.predict(X_scaled)
df['Cluster_Label'] = df['Cluster'].map(cluster_labels)
df.to_csv("mall_with_clusters.csv", index=False)
print("Saved mall_with_clusters.csv for inspection")


joblib.dump(kmeans, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(cluster_labels, "cluster_labels.pkl")
print("Saved kmeans.pkl, scaler.pkl, cluster_labels.pkl")