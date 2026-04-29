import os
import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer

def run_training():
    # 1. Force paths relative to project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    catalog_path = os.path.join(base_dir, 'data', 'catalog.csv')
    store_dir = os.path.join(base_dir, 'data', 'store')
    os.makedirs(store_dir, exist_ok=True)

    print(f"Loading data from: {catalog_path}")
    df = pd.read_csv(catalog_path)

    # 2. Concept: Weighted Identity Fusion
    processed_texts = []
    for _, row in df.iterrows():
        title = (str(row['title']) + " ") * 3
        # Logic for "—No tags" or comma tags
        tag_val = str(row['tags']).lower()
        tags = "" if "no tags" in tag_val else (tag_val.replace(',', ' ') + " ") * 2
        description = str(row['description'])
        
        processed_texts.append(f"{title}{tags}{description}")

    # 3. Vectorize
    print("Initializing model and encoding (this may take a minute)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    vectors = model.encode(processed_texts, show_progress_bar=True)

    # 4. Save
    joblib.dump(vectors, os.path.join(store_dir, 'vectors.pkl'))
    joblib.dump(df, os.path.join(store_dir, 'metadata.pkl'))
    print(f"SUCCESS: Created vectors for {len(df)} items.")

if __name__ == "__main__":
    run_training()