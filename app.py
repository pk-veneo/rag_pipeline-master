from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch
import os

# Example usage
if __name__ == "__main__":
    
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    faiss_path = os.path.join("faiss_store", "faiss.index")
    metadata_path = os.path.join("faiss_store", "metadata.pkl")
    if os.path.exists(faiss_path) and os.path.exists(metadata_path):
        store.load()
    else:
        store.build_from_documents(docs)
    #print(store.query("What is attention mechanism?", top_k=3))
    rag_search = RAGSearch()
    query = "what is Order Ref. No?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
    