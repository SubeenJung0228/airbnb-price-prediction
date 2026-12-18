import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor

st.title("Airbnb Price Guide for New Hosts in Boston")


@st.cache_resource
def setup():
    # 1) load and clean the data (same steps as the notebook)
    df = pd.read_csv("data/listings.csv.gz")
    df["price"] = df["price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
    df["long_term"] = df["minimum_nights"] >= 28
    df["baths"] = df["bathrooms_text"].str.extract(r"(\d+\.?\d*)", expand=False).astype(float)
    half = df["bathrooms_text"].str.contains("half", case=False, na=False)
    df.loc[half & df["baths"].isna(), "baths"] = 0.5
    df["amenities"] = df["amenities"].fillna("[]")
    df["amenity_count"] = df["amenities"].apply(lambda x: len(json.loads(x)))
    df["has_parking"] = df["amenities"].str.contains("parking", case=False)
    df["has_kitchen"] = df["amenities"].str.contains("Kitchen")
    df["has_washer"] = df["amenities"].str.contains("Washer")

    data = df[df["price"].notnull() & (df["long_term"] == False)].copy()
    data["room_type"] = data["room_type"].replace("Shared room", "Private room")
    data = data[~((data["room_type"] == "Private room") & (data["price"] > 2000))].copy()

    # 2) features
    features = ["neighbourhood_cleansed", "room_type", "accommodates", "bedrooms", "beds", "baths",
                "amenity_count", "minimum_nights", "has_parking", "has_kitchen", "has_washer"]
    X = pd.get_dummies(data[features], columns=["neighbourhood_cleansed", "room_type"],
                       drop_first=True, dtype=int)
    X[["has_parking", "has_kitchen", "has_washer"]] = X[["has_parking", "has_kitchen", "has_washer"]].astype(int)
    X = X.fillna(X.median())
    X["latitude"] = data["latitude"]
    X["longitude"] = data["longitude"]
    y = np.log(data["price"])

    # 3) same train/test split as the notebook, then three models
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                          random_state=42, verbose=-1)
    model_low = LGBMRegressor(objective="quantile", alpha=0.1, n_estimators=300, learning_rate=0.05,
                              num_leaves=15, random_state=42, verbose=-1)
    model_high = LGBMRegressor(objective="quantile", alpha=0.9, n_estimators=300, learning_rate=0.05,
                               num_leaves=15, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    model_low.fit(X_train, y_train)
    model_high.fit(X_train, y_train)
    return data, X, model, model_low, model_high


data, X, model, model_low, model_high = setup()

# user inputs
nb = st.selectbox("Neighbourhood", sorted(data["neighbourhood_cleansed"].unique()))
room = st.selectbox("Room type", sorted(data["room_type"].unique()))
guests = st.slider("Guests", 1, 16, 4)
bedrooms = st.slider("Bedrooms", 0, 10, 2)

# start from a typical listing, then fill in the user's choices
row = X.median().to_frame().T
for col in row.columns:
    if col.startswith("neighbourhood_cleansed_") or col.startswith("room_type_"):
        row[col] = 0
if "neighbourhood_cleansed_" + nb in row.columns:
    row["neighbourhood_cleansed_" + nb] = 1
if "room_type_" + room in row.columns:
    row["room_type_" + room] = 1
row["accommodates"] = guests
row["bedrooms"] = bedrooms
nb_rows = data[data["neighbourhood_cleansed"] == nb]
row["latitude"] = nb_rows["latitude"].median()
row["longitude"] = nb_rows["longitude"].median()

# prediction and 80% range (models were trained on log price, so use exp)
pred = np.exp(model.predict(row))[0]
low = min(np.exp(model_low.predict(row))[0], pred)
high = max(np.exp(model_high.predict(row))[0], pred)

st.metric("Suggested nightly price", f"${pred:,.0f}")
st.write(f"80% range: ${low:,.0f} to ${high:,.0f}")

# graph: prices of similar listings, with the prediction and range on top
similar = data[(data["neighbourhood_cleansed"] == nb) & (data["room_type"] == room)]["price"]
fig, ax = plt.subplots(figsize=(7, 3))
if len(similar) >= 5:
    ax.hist(similar, bins=25, color="lightsteelblue", label=f"{len(similar)} similar listings")
ax.axvspan(low, high, color="orange", alpha=0.3, label="80% range")
ax.axvline(pred, color="navy", linewidth=2.5, label="prediction")
ax.set_xlabel("nightly price ($)")
ax.set_yticks([])
ax.legend()
st.pyplot(fig)

st.warning("For a host the model has never seen, the typical error is about $155 per night. "
           "The 80% range contained the real price for only 72% of test listings, "
           "so treat it as a rough guide. Less reliable for very expensive listings.")
