import os
import pandas as pd
import joblib
import numpy as np
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Optional

# --- 1. ENGINE LOGIC (Integrated to avoid import issues) ---
class RecommendationEngine:
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.vector_path = os.path.join(base_dir, 'data', 'store', 'vectors.pkl')
        self.meta_path = os.path.join(base_dir, 'data', 'store', 'metadata.pkl')
        self.vectors = None
        self.metadata = None
        self.load()

    def load(self):
        if os.path.exists(self.vector_path):
            self.vectors = joblib.load(self.vector_path)
            self.metadata = joblib.load(self.meta_path)
            print("AI Engine: Vectors Loaded.")
        else:
            print("AI Engine: ERROR - Vectors not found. Run training script.")

    def get_recommendations(self, history_ids: List[int], top_n=5):
        if not history_ids or self.vectors is None:
            return self.metadata.head(top_n)['id'].tolist() if self.metadata is not None else []

        indices = self.metadata[self.metadata['id'].isin(history_ids)].index.tolist()
        if not indices:
            return self.metadata.head(top_n)['id'].tolist()

        # Mean Vector of the entire session history
        session_vector = np.mean(self.vectors[indices], axis=0).reshape(1, -1)
        sims = cosine_similarity(session_vector, self.vectors).flatten()
        
        top_indices = sims.argsort()[::-1]
        results = []
        for i in top_indices:
            item_id = int(self.metadata.iloc[i]['id'])
            if item_id not in history_ids:
                results.append(item_id)
            if len(results) >= top_n: break
        return results

# --- 2. FASTAPI APP INITIALIZATION ---
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
templates = Jinja2Templates(directory="templates")
engine = RecommendationEngine()

# --- 3. ROUTES ---
@app.get("/product/{product_id}", response_class=HTMLResponse)
async def product_page(request: Request, product_id: int):
    # Load metadata to pass to template
    if engine.metadata is None:
        raise HTTPException(status_code=500, detail="Engine not initialized")
    
    product_row = engine.metadata[engine.metadata['id'] == product_id]
    if product_row.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    
    product = product_row.to_dict('records')[0]
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={"product": product}
    )

@app.get("/api/v1/recommend")
async def api_recommend(history: Optional[List[int]] = Query(None)):
    recs = engine.get_recommendations(history or [])
    return {"recommendations": recs}



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=10000)