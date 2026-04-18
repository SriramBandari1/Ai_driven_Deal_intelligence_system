import chromadb
from chromadb.config import Settings
import pandas as pd
import os

class DealRecommender:
    def __init__(self, data_path="data/deal_intelligence_dataset.csv"):
        # Setup ChromaDB in persistent mode
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection_name = "deals_memory"
        
        # Load dataset to initialize memory if needed
        self.data_path = data_path
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except:
            self.collection = self.client.create_collection(name=self.collection_name)
            self._initialize_knowledge_base()

    def _initialize_knowledge_base(self):
        print("Initializing ChromaDB knowledge base with historical deals...")
        self.sync_from_csv()

    def sync_from_csv(self):
        """Synchronizes the vector database with the current state of the CSV file."""
        if not os.path.exists(self.data_path):
            print("Dataset not found. Cannot initialize knowledge base.")
            return

        df = pd.read_csv(self.data_path)
        
        # Create documents representing each deal's memory
        documents = []
        metadatas = []
        ids = []

        for index, row in df.iterrows():
            # Check for NaN in deal_id and skip if necessary
            if pd.isna(row['deal_id']):
                continue
                
            deal_id = str(int(row['deal_id']))
            
            # Formulate the "memory" of the deal
            memory_text = (
                f"Deal with {row['company_name']} in {row['industry']} industry. "
                f"Size: ${row['deal_size']}. Stage: {row['stage']}. "
                f"Objections raised: {row['objection_type']} (Total {row['objections_count']}). "
                f"Competitors mentioned: {row['competitor_mentioned']}. "
                f"Best strategy used: {row['best_strategy']}. "
                f"Final outcome: {row['final_status']}."
            )
            
            documents.append(memory_text)
            metadatas.append({
                "deal_id": deal_id,
                "company_name": row['company_name'],
                "final_status": row['final_status'],
                "best_strategy": row['best_strategy']
            })
            ids.append(deal_id)

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            self.collection.upsert(
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
                ids=ids[i:i+batch_size]
            )
        print(f"Knowledge base synchronized with {len(documents)} records.")

    def search_similar_deals(self, query, n_results=3):
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        return results

    def ask_memory(self, query):
        """Simple RAG implementation without LLM generation for now, just returns relevant memories."""
        results = self.search_similar_deals(query, n_results=3)
        if not results['documents'] or len(results['documents'][0]) == 0:
            return "I couldn't find any relevant deals in memory."
            
        response = "Here is what I remember based on your query:\n\n"
        for i, doc in enumerate(results['documents'][0]):
            metadata = results['metadatas'][0][i]
            response += f"- **Deal {metadata['deal_id']} ({metadata['company_name']})** [{metadata['final_status']}]:\n  {doc}\n\n"
        
        return response

if __name__ == "__main__":
    recommender = DealRecommender()
    print(recommender.ask_memory("What worked against competitor salesforce?"))
