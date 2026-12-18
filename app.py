import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from model import load_data, build_features, split, fit_lgbm_with_interval, predict_with_interval

st.title("Airbnb Price Guide for New Hosts in Boston")


@st.cache_resource
def setup():
    data = load_data()
    X, X_geo, y = build_features(data)
    X_train, X_test, y_train, y_test = split(X, y)
    models = fit_lgbm_with_interval(X_geo.loc[X_train.index], y_train)
    return data, X_geo, models


data, X_geo, models = setup()

# user inputs
nb = st.selectbox("Neighbourhood", sorted(data["neighbourhood_cleansed"].unique()))
room = st.selectbox("Room type", sorted(data["room_type"].unique()))
guests = st.slider("Guests", 1, 16, 4)
bedrooms = st.slider("Bedrooms", 0, 10, 2)

# start from a typical listing, then fill in the user's choices
row = X_geo.median().to_frame().T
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

pred, low, high = predict_with_interval(models, row)
st.metric("Suggested nightly price", f"${pred[0]:,.0f}")
st.write(f"80% range: ${low[0]:,.0f} to ${high[0]:,.0f}")

# graph: prices of similar listings, with the prediction and range on top
similar = data[(data["neighbourhood_cleansed"] == nb) & (data["room_type"] == room)]["price"]
fig, ax = plt.subplots(figsize=(7, 3))
if len(similar) >= 5:
    ax.hist(similar, bins=25, color="lightsteelblue", label=f"{len(similar)} similar listings")
ax.axvspan(low[0], high[0], color="orange", alpha=0.3, label="80% range")
ax.axvline(pred[0], color="navy", linewidth=2.5, label="prediction")
ax.set_xlabel("nightly price ($)")
ax.set_yticks([])
ax.legend()
st.pyplot(fig)

st.warning("For a host the model has never seen, the typical error is about $155 per night. "
           "The 80% range contained the real price for only 72% of test listings, "
           "so treat it as a rough guide. Less reliable for very expensive listings.")
