import joblib

encoder = joblib.load("encoder.pkl")

for i, categories in enumerate(encoder.categories_):
    print(f"Kolumna {i}:")
    print(categories)
    print()