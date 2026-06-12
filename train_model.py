import pandas as pd
import joblib

from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans

# Wczytanie danych
df = pd.read_csv("welcome_survey_simple_v2.csv", sep=";")

# Czyszczenie
df = df.dropna()

# Kodowanie
encoder = OneHotEncoder(sparse_output=False)
X = encoder.fit_transform(df)

# Model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

# Zapis
joblib.dump(encoder, "encoder.pkl")
joblib.dump(kmeans, "model.pkl")

print("Zapisano encoder.pkl")
print("Zapisano model.pkl")