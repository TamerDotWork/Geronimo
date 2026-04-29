import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    PROJECT_NAME = os.getenv("APP_NAME", "Rentalmarks-AI")
    CATALOG_PATH = os.getenv("CATALOG_PATH", "data/catalog.csv")
    MODEL_PATH = os.path.join(os.getenv("MODEL_STORE", "data/store"), "vectors.pkl")
    METADATA_PATH = os.path.join(os.getenv("MODEL_STORE", "data/store"), "metadata.pkl")

settings = Settings()