from rag_chain import get_rag_chain

def main():
    qa = get_rag_chain()

    while True:
        query = input("\n❓ Ask a question (or 'exit'): ")
        if query.lower() == "exit":
            break

        result = qa.invoke({"query": query})

        print("\n🧠 Answer:\n", result["result"])

        print("\n📚 Sources:")
        for doc in result["source_documents"]:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")
            print(f"- {source}, page {page}")

if __name__ == "__main__":
    main()
