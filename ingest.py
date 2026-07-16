import csv

import chromadb

# Read the cleaned reviews CSV
with open("reviews_clean.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f"Loaded {len(rows)} reviews from reviews_clean.csv")

# Set up a persistent Chroma client (stored locally in chroma_db/)
client = chromadb.PersistentClient(path="chroma_db")

# Create (or reuse) the "reviews" collection using Chroma's default
# local embedding function (all-MiniLM-L6-v2, no API key needed)
collection = client.get_or_create_collection(name="reviews")

# Add each review's text to the collection, storing rating and title as metadata
for i, row in enumerate(rows):
    collection.add(
        ids=[str(i)],
        documents=[row["reviews.text"]],
        metadatas=[{
            "rating": row["reviews.rating"],
            "title": row["reviews.title"],
        }],
    )
    if (i + 1) % 50 == 0:
        print(f"Stored {i + 1}/{len(rows)} reviews...")

# Print final count stored in the collection
print(f"Done. Total reviews stored in collection: {collection.count()}")
