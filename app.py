import streamlit as st
import pandas as pd

st.title("Airbnb Price Guide for New Hosts in Boston")

df = pd.read_csv("app_data.csv")
room = st.selectbox("Room type", sorted(df["room_type"].unique()))

med = (df[df["room_type"] == room]
       .groupby("neighbourhood_cleansed")["price"].median()
       .sort_values())
st.subheader(f"Median nightly price by neighbourhood: {room}")
st.bar_chart(med)
