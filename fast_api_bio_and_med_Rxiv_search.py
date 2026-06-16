from fastapi import FastAPI, Query
from typing import List, Dict
import uvicorn
from search import searh_bio_and_med_rxiv, load_data_embeddings

app = FastAPI()
df, embeddings_unique = load_data_embeddings()

@app.get("/search")
async def search(
    query: str = Query(..., description="Search query"),
    num_to_show: int = Query(5, ge=1, le=10, description="Number of results to return")
) -> List[Dict]:
    """
    FastAPI 搜索接口，调用 search_bio_and_med_rxiv 进行查询。
    """
    search_result = searh_bio_and_med_rxiv(embeddings_unique=embeddings_unique, df=df, query=[query], num_to_show=num_to_show)

    return search_result

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
