# робота з таблицями
import pandas as pd
# створення тестових даних
from sklearn.datasets import make_blobs
# алгоритм кластеризації
from sklearn.cluster import KMeans
# побудова графіків
import matplotlib.pyplot as plt

# створення даних
X, y = make_blobs(n_samples=600,
                  centers=5,
                  cluster_std=1.2,
                  random_state=0)

# таблиця з назвами колонок
df = pd.DataFrame(X, columns=["income", "spending_score"])

# K-Means кластеризація
kmeans = KMeans(n_clusters=5,
                random_state=0,
                n_init=10)
df["segment"] = kmeans.fit_predict(df[["income", "spending_score"]])

# візуалізація сегментів
plt.scatter(df["income"], df["spending_score"],
            c=df["segment"], cmap="viridis", alpha=0.7)
plt.xlabel("income")
plt.ylabel("spending_score")
plt.title("K-Means Segmentation")
plt.grid(True)
plt.show()
