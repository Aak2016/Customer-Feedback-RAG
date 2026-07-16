import sys

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv

# Load the Claude API key from .env
load_dotenv()

# Read the question from the command line
if len(sys.argv) < 2:
    print("Usage: python ask.py \"your question here\"")
    sys.exit(1)
question = sys.argv[1]

# Connect to the existing Chroma database and collection
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="reviews")

# Embed the question and retrieve the 5 most relevant reviews
results = collection.query(query_texts=[question], n_results=5)
documents = results["documents"][0]
metadatas = results["metadatas"][0]

# Build the context block from the retrieved reviews
context = "\n\n".join(
    f"Review (rating: {meta['rating']}/5): {doc}"
    for doc, meta in zip(documents, metadatas)
)

# Ask Claude to answer using only the retrieved reviews
anthropic_client = Anthropic()
response = anthropic_client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=1024,
    system=(
        "Answer the user's question using ONLY the product reviews provided below. "
        "If the reviews don't contain enough information to answer, say "
        "\"I don't have enough information\" instead of guessing.\n\n"
        f"Reviews:\n{context}"
    ),
    messages=[{"role": "user", "content": question}],
)
answer = next(block.text for block in response.content if block.type == "text")

# Print the answer, then the source reviews used
print("Answer:")
print(answer)
print("\nSource reviews used:")
for doc, meta in zip(documents, metadatas):
    print(f"- ({meta['rating']}/5) {doc}")
