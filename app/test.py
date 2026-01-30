from langchain_community.embeddings import OllamaEmbeddings

emb = OllamaEmbeddings(model="nomic-embed-text")

print("Starting embedding...")
vec = emb.embed_query("This is a test sentence.")
print("Embedding length:", len(vec))
