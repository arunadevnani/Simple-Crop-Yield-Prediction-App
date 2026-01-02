import streamlit as st 
import pandas as pd 
from sklearn.tree import DecisionTreeClassifier

st.title("Crop Yield Prediction App")

data = pd.read_csv("cropyield.csv")

data["Soil_Type"] = data["Soil_Type"].map({"Black": 1, "Red": 0})
st.subheader("Crop Yield Data")
st.dataframe(data)

# Input & Output
X = data[["Rainfall_mm", "Soil_Type"]]
y = data["Yield"]   

# Model
model = DecisionTreeClassifier()
model.fit(X, y)

st.subheader("Enter Details")

rainfall = st.number_input("Enter rain in (mm)", 100, 1000)
soiltype = st.number_input("Enter soiltype")

prediction = model.predict([[rainfall, soiltype]])

if prediction[0] == 2:
    st.success("🌾 High Yield")
elif prediction[0] == 1:
    st.info("🌱 Medium Yield")
else:
    st.error("🍂 Low Yield")