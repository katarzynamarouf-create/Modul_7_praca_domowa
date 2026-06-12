import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans

df = pd.read_csv("welcome_survey_simple_v2.csv", sep=";")
df = df.dropna()

encoder = OneHotEncoder(sparse_output=False)
X = encoder.fit_transform(df)

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X)

for cluster in sorted(df["cluster"].unique()):
    print("\n" + "=" * 50)
    print(f"KLASTER {cluster}")
    print("=" * 50)

    cluster_df = df[df["cluster"] == cluster]

    for col in [
        "age",
        "edu_level",
        "fav_animals",
        "fav_place",
        "gender"
    ]:
        print(f"\n{col}")
        print(cluster_df[col].value_counts().head(3))