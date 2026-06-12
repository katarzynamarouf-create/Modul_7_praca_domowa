import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

DATA = "welcome_survey_simple_v2.csv"


@st.cache_resource
def load_encoder():
    return joblib.load("encoder.pkl")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_cluster_descriptions():
    with open("cluster_descriptions.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA, sep=";")
    df = df.dropna()
    return df


encoder = load_encoder()
model = load_model()
cluster_descriptions = load_cluster_descriptions()

with st.sidebar:
    st.header("Powiedz nam coś o sobie")

    age = st.selectbox(
        "Wiek",
         ["18-24", "25-34", "35-44", "45-54", "55-64", ">=65", "unknown"]
    )

    edu_level = st.selectbox(
        "Wykształcenie",
       ["Średnie", "Wyższe"]
    )

    fav_animals = st.selectbox(
        "Ulubione zwierzęta",
        ["Brak ulubionych", "Psy", "Koty", "Inne", "Koty i Psy"]
    )

    fav_place = st.selectbox(
        "Ulubione miejsce",
        ["Nad wodą", "W lesie", "W górach", "Inne"]
    )

    gender = st.radio(
        "Płeć",
        ["Mężczyzna", "Kobieta"]
    )

person_df = pd.DataFrame([{
    "age": age,
    "edu_level": edu_level,
    "fav_animals": fav_animals,
    "fav_place": fav_place,
    "gender": gender
}])

X_person = encoder.transform(person_df)
cluster_id = int(model.predict(X_person)[0])

cluster_info = cluster_descriptions[str(cluster_id)]

all_df = load_data()

X_all = encoder.transform(all_df)
all_df["Cluster"] = model.predict(X_all)

same_cluster_df = all_df[all_df["Cluster"] == cluster_id]

st.title("Znajdź znajomych na kursie")

st.header(cluster_info["name"])
st.write(cluster_info["description"])

st.metric(
    "Liczba osób podobnych do Ciebie",
    len(same_cluster_df)
)

fig = px.histogram(
    same_cluster_df,
    x="age",
    title="Rozkład wieku"
)
st.plotly_chart(fig)

fig = px.histogram(
    same_cluster_df,
    x="edu_level",
    title="Wykształcenie"
)
st.plotly_chart(fig)

fig = px.histogram(
    same_cluster_df,
    x="fav_animals",
    title="Ulubione zwierzęta"
)
st.plotly_chart(fig)

fig = px.histogram(
    same_cluster_df,
    x="fav_place",
    title="Ulubione miejsca"
)
st.plotly_chart(fig)

fig = px.histogram(
    same_cluster_df,
    x="gender",
    title="Płeć"
)
st.plotly_chart(fig)


