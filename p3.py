# робота з таблицями
import pandas as pd
# створення тестових даних
from sklearn.datasets import make_blobs
# алгоритм DBSCAN
from sklearn.cluster import DBSCAN
# побудова графіків
import matplotlib.pyplot as plt

# створення даних
X, y = make_blobs(n_samples=600,
                  centers=5,
                  cluster_std=1.2,
                  random_state=0)

# таблиця з даними
df = pd.DataFrame(X, columns=["income", "spending_score"])

# DBSCAN кластеризація
dbscan = DBSCAN(eps=1.5,
                min_samples=10)
df["cluster_dbscan"] = dbscan.fit_predict(df[["income", "spending_score"]])

# візуалізація кластерів
plt.scatter(df["income"], df["spending_score"],
            c=df["cluster_dbscan"], cmap="viridis", alpha=0.7)
plt.xlabel("income")
plt.ylabel("spending_score")
plt.title("DBSCAN Segmentation")
plt.grid(True)
plt.show()
