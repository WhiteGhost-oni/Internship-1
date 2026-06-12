import pandas as pd
import joblib

model = joblib.load("social_model.pkl")

mydata = pd.read_csv("social-media.csv")

x = mydata[["visit_score", "spending_rank"]]

predicted_labels = model.predict(x)

mydata["label"] = predicted_labels

mydata.to_csv(
    "social-media-labelled-output.csv",
    index=False
)

print("Auto Labelling Completed Successfully")
print("New file created: social-media-labelled-output.csv")

print("\nSample Output:")
print(mydata.head())