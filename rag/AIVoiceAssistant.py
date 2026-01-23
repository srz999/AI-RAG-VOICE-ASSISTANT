import os
from pinecone import Pinecone
from llama_index.llms.openai import OpenAI
from llama_index.core import SimpleDirectoryReader
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core.storage.storage_context import StorageContext

import warnings
warnings.filterwarnings("ignore")

class AIVoiceAssistant:
    def __init__(self, pinecone_api_key=None, openai_api_key=None):
        # Get API keys from environment or parameters
        pc_key = pinecone_api_key or os.environ.get("PINECONE_API_KEY")
        openai_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        
        if not pc_key:
            raise ValueError("Pinecone API key is required. Set PINECONE_API_KEY environment variable or pass pinecone_api_key parameter.")
        if not openai_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass openai_api_key parameter.")
        
        # Initialize Pinecone
        self._pc = Pinecone(api_key=pc_key)
        self._index_name = "automotive-knowledge"
        
        # Use OpenAI for both LLM and embeddings with optimized settings for speed
        self._llm = OpenAI(
            model="gpt-3.5-turbo",
            api_key=openai_key,
            temperature=0.3,  # Lower temperature for faster, more focused responses
            max_tokens=150,   # Limit response length for faster generation
            timeout=10.0      # Set timeout to avoid long waits
        )
        Settings.llm = self._llm
        Settings.embed_model = OpenAIEmbedding(api_key=openai_key)
        self._index = None
        self._create_kb()
        self._create_chat_engine()

    def _create_chat_engine(self):
        memory = ChatMemoryBuffer.from_defaults(token_limit=1000)  # Reduced for faster processing
        self._chat_engine = self._index.as_chat_engine(
            chat_mode="context",
            memory=memory,
            system_prompt=self._prompt,
            similarity_top_k=2,  # Retrieve fewer documents for faster response
            verbose=False
        )

    def _create_kb(self):
        try:
            # Get Pinecone index
            pinecone_index = self._pc.Index(self._index_name)
            
            # Check index stats
            stats = pinecone_index.describe_index_stats()
            print(f"Pinecone index stats: {stats}")
            
            # Create vector store with proper configuration
            vector_store = PineconeVectorStore(
                pinecone_index=pinecone_index,
                namespace=""  # Use default namespace
            )
            
            # Load existing index from Pinecone
            self._index = VectorStoreIndex.from_vector_store(
                vector_store,
                embed_model=Settings.embed_model
            )
            print("Knowledgebase loaded successfully from Pinecone!")
        except Exception as e:
            print(f"Error while loading knowledgebase: {e}")
            print("Will use direct LLM responses without RAG")

    def interact_with_llm(self, customer_query):
        try:
            AgentChatResponse = self._chat_engine.chat(customer_query)
            answer = AgentChatResponse.response
            return answer
        except Exception as e:
            print(f"Error querying LLM: {e}")
            # Fallback to direct LLM call without RAG if Pinecone query fails
            try:
                response = self._llm.complete(f"{self._prompt}\n\nQuestion: {customer_query}")
                return str(response)
            except Exception as e2:
                print(f"Error with fallback LLM: {e2}")
                return "I'm having trouble processing your question right now."

    @property
    def _prompt(self):
        return """You are a Mercedes A-Class assistant with access to the user manual and MBUX documentation. Provide clear, concise answers about the car's features, controls, and maintenance. Keep responses brief and focused. Do not chat with yourSelf. If anything is asked beyond the pinecone knowledge base, respond with 'I'm sorry, I don't have that information available.'"""