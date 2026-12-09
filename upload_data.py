import pandas as pd
import os

from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# MongoDB connection
mongo_uri = os.getenv("MONGO_URI")

client = MongoClient(mongo_uri)

# Test connection
client.admin.command("ping")

print("MongoDB Connected Successfully!")

# Read CSV file
csv_path = os.path.join(
    os.path.dirname(__file__), "notebook", "Data", "marketing_campaign.csv"
)
df = pd.read_csv(csv_path, sep="\t")

print("Dataset Shape:", df.shape)

# Convert DataFrame into dictionary records
data = df.to_dict(orient="records")

# Access database
database = client["Customer_Segmentation"]

# Access collection
collection = database["marketing_campaign_raw_clean"]

# Clear only the dedicated clean collection
collection.delete_many({})

# Upload correctly parsed records
collection.insert_many(data)

print("Dataset uploaded successfully!")

print("Total Documents:", collection.count_documents({}))

client.close()