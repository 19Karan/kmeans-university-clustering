import pandas as pd
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("Universities.csv")

# Remove non-numeric column if present
if 'University' in df.columns:
    df_model = df.drop(columns=['University'])
else:
    df_model = df.copy()

# Scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_model)

# Train KMeans model
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(scaled_data)

# Save model & scaler
with open("kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model and scaler saved successfully")
