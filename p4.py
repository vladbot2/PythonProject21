# робота з таблицями
import pandas as pd
# створення тестових даних
from sklearn.datasets import make_blobs
# алгоритми кластеризації
from sklearn.cluster import KMeans, DBSCAN
# побудова графіків
import matplotlib.pyplot as plt

# створення даних
X, y = make_blobs(n_samples=600,
                  centers=5,
                  cluster_std=1.2,
                  random_state=0)

# таблиця з назвами колонок
df = pd.DataFrame(X, columns=["income", "spending_score"])

# K-Means
kmeans = KMeans(n_clusters=5,
                random_state=0,
                n_init=10)
df["segment"] = kmeans.fit_predict(df[["income", "spending_score"]])

# DBSCAN
dbscan = DBSCAN(eps=1.5,
                min_samples=10)
df["cluster_dbscan"] = dbscan.fit_predict(df[["income", "spending_score"]])

# два графіки для порівняння
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(df["income"], df["spending_score"],
            c=df["segment"], cmap="viridis", alpha=0.7)
plt.title("K-Means Segmentation")
plt.xlabel("income")
plt.ylabel("spending_score")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(df["income"], df["spending_score"],
            c=df["cluster_dbscan"], cmap="viridis", alpha=0.7)
plt.title("DBSCAN Segmentation")
plt.xlabel("income")
plt.ylabel("spending_score")
plt.grid(True)

plt.tight_layout()
plt.savefig("client_segmentation_comparison.png")
plt.show()
