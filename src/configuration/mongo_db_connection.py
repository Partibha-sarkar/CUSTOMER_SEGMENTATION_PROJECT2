import os

from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()
class MongoDBClient:

    client = None

    def __init__(self, database_name):

        if MongoDBClient.client is None:

            mongo_db_url = os.getenv("MONGO_URI")

            if not mongo_db_url:
                raise Exception(
                    "MongoDB connection string not found!"
                )

            MongoDBClient.client = MongoClient(
                mongo_db_url,
                serverSelectionTimeoutMS=10000
            )

            # Verify connection
            MongoDBClient.client.admin.command("ping")

        self.client = MongoDBClient.client

        self.database = self.client[database_name]