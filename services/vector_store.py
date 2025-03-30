import os
import faiss
import numpy as np
import json
from typing import Dict, List, Optional
from datetime import datetime, timezone
from pathlib import Path
from openai import OpenAI
import pickle
from models import db, ChatMessage

class VectorStoreService:
    def __init__(self, api_key: str, base_dir: str = "./vector_stores"):
        self.api_key = api_key
        self.base_dir = Path(base_dir)
        self.client = OpenAI(api_key=api_key)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.dimension = 1536  # OpenAI embedding dimension
        self.indexes: Dict[str, faiss.IndexFlatL2] = {}
        self.message_maps: Dict[str, List[Dict]] = {}

    def _get_user_store_path(self, user_id: str) -> Path:
        return self.base_dir / f"{user_id}_store"

    def _get_metadata_path(self, user_id: str) -> Path:
        return self.base_dir / f"{user_id}_metadata.json"

    def _create_index(self) -> faiss.IndexFlatL2:
        return faiss.IndexFlatL2(self.dimension)

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding from OpenAI API"""
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return np.array(response.data[0].embedding, dtype=np.float32)

    def _load_user_store(self, user_id: str) -> None:
        """Load or create user's vector store"""
        store_path = self._get_user_store_path(user_id)
        metadata_path = self._get_metadata_path(user_id)

        if store_path.exists() and metadata_path.exists():
            # Load existing store
            self.indexes[user_id] = faiss.read_index(str(store_path))
            with open(metadata_path, 'r') as f:
                self.message_maps[user_id] = json.load(f)
        else:
            # Create new store
            self.indexes[user_id] = self._create_index()
            self.message_maps[user_id] = []

    def save_message_to_vector_store(
        self, 
        user_id: str, 
        message: str, 
        metadata: Optional[Dict] = None
    ) -> None:
        """Save a message to vector store and SQLite"""
        if user_id not in self.indexes:
            self._load_user_store(user_id)

        # Get embedding
        embedding = self._get_embedding(message)
        
        # Get current UTC time
        now_utc = datetime.now(timezone.utc)

        # Add to FAISS index
        self.indexes[user_id].add(embedding.reshape(1, -1))
        
        # Update metadata
        message_data = {
            'id': len(self.message_maps[user_id]),
            'content': message,
            'timestamp': now_utc.isoformat(),
            'metadata': metadata or {}
        }
        self.message_maps[user_id].append(message_data)

        # Save to disk
        faiss.write_index(self.indexes[user_id], str(self._get_user_store_path(user_id)))
        with open(self._get_metadata_path(user_id), 'w') as f:
            json.dump(self.message_maps[user_id], f)

        # Save to SQLite with timezone-aware timestamp
        chat_message = ChatMessage(
            session_id=user_id,
            content=message,
            role=metadata.get('role', 'user') if metadata else 'user',
            timestamp=now_utc
        )
        db.session.add(chat_message)
        db.session.commit()

    def similarity_search(
        self, 
        user_id: str, 
        query: str, 
        k: int = 5,
        filter_criteria: Optional[Dict] = None
    ) -> List[Dict]:
        """Search for similar messages"""
        if user_id not in self.indexes:
            self._load_user_store(user_id)

        if self.indexes[user_id].ntotal == 0:
            return []

        # Get query embedding
        query_embedding = self._get_embedding(query)

        # Search in FAISS
        D, I = self.indexes[user_id].search(
            query_embedding.reshape(1, -1), 
            k
        )

        results = []
        for score, idx in zip(D[0], I[0]):
            if idx >= 0 and idx < len(self.message_maps[user_id]):
                message = self.message_maps[user_id][idx]
                
                # Apply filters if provided
                if filter_criteria:
                    metadata = message.get('metadata', {})
                    if not all(metadata.get(k) == v for k, v in filter_criteria.items()):
                        continue

                results.append({
                    'content': message['content'],
                    'similarity': float(1 / (1 + score)),  # Convert distance to similarity
                    'timestamp': message['timestamp'],
                    'metadata': message.get('metadata', {})
                })

        return results

    def clear_user_store(self, user_id: str) -> None:
        """Clear user's vector store"""
        if user_id in self.indexes:
            del self.indexes[user_id]
        if user_id in self.message_maps:
            del self.message_maps[user_id]
            
        # Remove files
        store_path = self._get_user_store_path(user_id)
        metadata_path = self._get_metadata_path(user_id)
        
        if store_path.exists():
            store_path.unlink()
        if metadata_path.exists():
            metadata_path.unlink()
