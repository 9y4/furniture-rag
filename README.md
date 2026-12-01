# Day 8 - Retrieval-Augmented Generation (RAG)

## What I Did
I built a basic RAG application using Gemini
and SQLite-vec.

I processed three documents into six chunks,
generated 3072-dimensional embeddings, and
stored them in a local vector database.

## Observations
The application retrieved relevant information
and correctly answered questions about furniture
prices and return policies.

When warranty information was missing, the model
reported that the information was not available.

## What I Learned
I learned how document chunking, embeddings,
semantic retrieval, and context injection work
together to generate grounded responses.
