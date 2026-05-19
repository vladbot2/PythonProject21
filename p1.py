# робота з таблицями
import pandas as pd
# створення тестових даних
from sklearn.datasets import make_blobs
# побудова графіків
import matplotlib.pyplot as plt

# створення даних
# 600 точок, 5 груп, 1.2 - розброс точок
X, y = make_blobs(n_samples=600,
                  centers=5,
                  cluster_std=1.2,
                  random_state=0)

# перетворення в таблицю
df = pd.DataFrame(X, columns=["income", "spending_score"])

# графік точок
plt.scatter(df["income"], df["spending_score"], alpha=0.7)
plt.xlabel("income")
plt.ylabel("spending_score")
plt.title("Дані клієнтів")
plt.grid(True)
plt.show()
