import pandas as pd

def clean_text(text: str) -> str:
    """Basic normalization for item descriptions."""
    if not isinstance(text, str):
        return ""
    return text.lower().strip()

def format_recommendations(ids: list, metadata_df: pd.DataFrame) -> list:
    """Enriches raw IDs with titles for the frontend."""
    results = []
    for item_id in ids:
        item = metadata_df[metadata_df['id'] == item_id].iloc[0]
        results.append({
            "id": int(item_id),
            "title": item['title'],
            "category": item['category']
        })
    return results