import os
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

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

    def get_recommendations(self, history_ids, top_n=5):
        # Safety Fallback: If no history is sent, show the first 5 items
        if not history_ids:
            return self.metadata.head(top_n)['id'].tolist()

        # Ensure IDs are integers for matching
        history_ids = [int(i) for i in history_ids]
        
        # Find indices of history items in our catalog
        indices = self.metadata[self.metadata['id'].isin(history_ids)].index.tolist()
        
        # If the IDs aren't in our current vectors, show Discovery items
        if not indices:
            return self.metadata.head(top_n)['id'].tolist()

        # CONCEPT: THE WEIGHTED INTENT
        # We calculate the mean vector of the current session + current product
        session_vector = np.mean(self.vectors[indices], axis=0).reshape(1, -1)
        
        # Calculate distance to all other items
        similarities = cosine_similarity(session_vector, self.vectors).flatten()
        
        # Sort by similarity (highest first)
        top_indices = similarities.argsort()[::-1]
        
        results = []
        for i in top_indices:
            item_id = int(self.metadata.iloc[i]['id'])
            # Don't recommend items the user is already viewing/has viewed
            if item_id not in history_ids:
                results.append(item_id)
            if len(results) >= top_n: break
            
        return results