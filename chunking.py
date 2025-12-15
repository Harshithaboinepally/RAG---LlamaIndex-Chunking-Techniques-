import os
import requests
import time
import numpy as np
import pandas as pd
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import (
    SentenceWindowNodeParser,
    SemanticSplitterNodeParser,
    TokenTextSplitter,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.vector_stores import SimpleVectorStore
from sklearn.metrics.pairwise import cosine_similarity

# --- Configuration ---
TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# QUERY = "Who are the two feuding houses?" # <--- Comment this out or remove it
# Optional additional queries (keep these if you want to run them after the user's query)
ADDITIONAL_QUERIES = [
    "Who is Romeo in love with?",
    "Which play contains the line 'To be, or not to be'?",
]
TOP_K = 5 # Number of top results to retrieve

# --- 1. Data Loading ---
def load_tiny_shakespeare(url):
    print(f"Loading Tiny Shakespeare from {url}...")
    response = requests.get(url)
    response.raise_for_status() # Raise an exception for HTTP errors
    text = response.text
    print(f"Loaded {len(text)} characters.")
    return text

# --- 2. Embedding Model Initialization ---
def initialize_embedding_model(model_name):
    print(f"Initializing embedding model: {model_name}...")
    embed_model = HuggingFaceEmbedding(model_name=model_name)
    print("Embedding model initialized.")
    return embed_model

# --- 3. Retrieval Helper Function ---
def retrieve_and_compare(query, index, embed_model, k=TOP_K, technique_name="Unknown"):
    print(f"\n--- Retrieving with {technique_name} ---")

    # Compute query embedding
    start_time = time.perf_counter()
    query_embedding = embed_model.get_query_embedding(query)
    query_embedding = np.array(query_embedding) # Ensure it's a NumPy array
    query_embed_time = time.perf_counter() - start_time

    print(f"Query: '{query}'")
    print(f"Query embedding dimension: {query_embedding.shape}")
    print(f"Query embedding (first 8 values): {query_embedding[:8].round(4)}")

    # Retrieve top-k nodes
    retriever = index.as_retriever(similarity_top_k=k)
    start_time = time.perf_counter()
    retrieved_nodes = retriever.retrieve(query)
    retrieval_latency = (time.perf_counter() - start_time) * 1000 # in milliseconds

    print(f"Retrieval latency: {retrieval_latency:.2f} ms")

    results_data = []
    doc_embeddings = []

    for i, node_with_score in enumerate(retrieved_nodes):
        node = node_with_score.node
        store_score = node_with_score.score

        # Explicitly compute document embedding
        doc_embedding = embed_model.get_text_embedding(node.get_content())
        # --- ADD THIS LINE ---
        doc_embedding = np.array(doc_embedding) # Ensure it's a NumPy array
        # ---------------------
        doc_embeddings.append(doc_embedding)

        # Cosine similarity between query and doc embeddings
        # Reshape for sklearn's cosine_similarity: (1, N) for single vector
        cos_sim = cosine_similarity(query_embedding.reshape(1, -1), doc_embedding.reshape(1, -1))[0][0]

        chunk_len = len(node.get_content())
        preview = node.get_content()[:160].replace('\n', ' ') + '...'

        results_data.append({
            "rank": i + 1,
            "store_score": f"{store_score:.4f}",
            "cosine_sim": f"{cos_sim:.4f}",
            "chunk_len": chunk_len,
            "preview": preview,
        })

    # Print results table
    df_results = pd.DataFrame(results_data)
    print(df_results.to_string(index=False))

    # Print shapes of query and stacked doc vectors
    if doc_embeddings:
        stacked_doc_embeddings = np.array(doc_embeddings)
        print(f"Shape of query vector: {query_embedding.shape}")
        print(f"Shape of stacked document vectors: {stacked_doc_embeddings.shape}")
    else:
        print("No documents retrieved.")
        stacked_doc_embeddings = np.array([])


    # Calculate comparison metrics
    top1_cosine = float(results_data[0]["cosine_sim"]) if results_data else 0
    mean_k_cosine = np.mean([float(r["cosine_sim"]) for r in results_data]) if results_data else 0

    return {
        "technique_name": technique_name,
        "retrieval_latency_ms": retrieval_latency,
        "top1_cosine": top1_cosine,
        "mean_k_cosine": mean_k_cosine,
        "num_chunks_retrieved": len(results_data),
        "query_embed_time": query_embed_time,
    }


# --- Main Execution ---
if __name__ == "__main__":
    text = load_tiny_shakespeare(TINY_SHAKESPEARE_URL)
    document = Document(text=text)
    embed_model = initialize_embedding_model(EMBED_MODEL_NAME)
    # --- Get query from user ---
    user_query = input("Enter your query: ")
    # ---------------------------

    all_comparison_metrics = []
    #all_comparison_metrics = []

    # --- 1. Token-based Chunking ---
    print("\n--- Implementing Token-based Chunking (TokenTextSplitter) ---")
    token_chunk_size = 512
    token_chunk_overlap = 64
    token_splitter = TokenTextSplitter(
        chunk_size=token_chunk_size,
        chunk_overlap=token_chunk_overlap,
        separator=" ", # A common separator for text
    )
    token_nodes = token_splitter.get_nodes_from_documents([document])
    print(f"Token-based chunker produced {len(token_nodes)} chunks.")
    avg_token_chunk_len = np.mean([len(node.get_content()) for node in token_nodes])
    print(f"Average token chunk length: {avg_token_chunk_len:.2f} chars.")

    token_index = VectorStoreIndex(token_nodes, embed_model=embed_model)
    token_metrics = retrieve_and_compare(user_query, token_index, embed_model, technique_name="Token-based Chunking")
    token_metrics["num_chunks_produced"] = len(token_nodes)
    token_metrics["avg_chunk_len_chars"] = avg_token_chunk_len
    all_comparison_metrics.append(token_metrics)

    # --- 2. Semantic Chunking ---
    print("\n--- Implementing Semantic Chunking (SemanticSplitterNodeParser) ---")
    semantic_buffer_size = 1
    # Semantic splitter uses the embed_model internally to find boundaries
    semantic_splitter = SemanticSplitterNodeParser(
        buffer_size=semantic_buffer_size,
        embed_model=embed_model,
        breakpoint_percentile_threshold=95, # Adjust as needed, default is 75
        # chunk_overlap=0, # Semantic usually doesn't have overlap in the same way
    )
    semantic_nodes = semantic_splitter.get_nodes_from_documents([document])
    print(f"Semantic chunker produced {len(semantic_nodes)} chunks.")
    avg_semantic_chunk_len = np.mean([len(node.get_content()) for node in semantic_nodes])
    print(f"Average semantic chunk length: {avg_semantic_chunk_len:.2f} chars.")

    semantic_index = VectorStoreIndex(semantic_nodes, embed_model=embed_model)
    semantic_metrics = retrieve_and_compare(user_query, semantic_index, embed_model, technique_name="Semantic Chunking")
    semantic_metrics["num_chunks_produced"] = len(semantic_nodes)
    semantic_metrics["avg_chunk_len_chars"] = avg_semantic_chunk_len
    all_comparison_metrics.append(semantic_metrics)

    # --- 3. Sentence-Window Chunking ---
    print("\n--- Implementing Sentence-Window Chunking (SentenceWindowNodeParser) ---")
    # Base node parser splits into sentences
    base_splitter = TokenTextSplitter(chunk_size=128, chunk_overlap=0) # Use smaller chunks for base sentences
    sentence_window_parser = SentenceWindowNodeParser.from_defaults(
        window_size=3, # Number of sentences before and after to include in the window
        window_metadata_key="window",
        original_text_metadata_key="original_text",
        sentence_splitter=lambda text: base_splitter.split_text(text), # Use the text splitter for sentence parsing
    )
    sentence_window_nodes = sentence_window_parser.get_nodes_from_documents([document])
    print(f"Sentence-window chunker produced {len(sentence_window_nodes)} chunks (base sentences).")
    # For sentence window, the "chunk" is the base sentence for retrieval, but the context is in metadata
    # The length here refers to the base sentence's length
    avg_sw_base_chunk_len = np.mean([len(node.get_content()) for node in sentence_window_nodes])
    print(f"Average sentence-window base chunk length: {avg_sw_base_chunk_len:.2f} chars.")

    sw_index = VectorStoreIndex(sentence_window_nodes, embed_model=embed_model)
    # Note: For Sentence-Window, retrieval gets the *base* node, but the full context
    # is available via node.metadata['window'] if you were to re-rank/synthesize.
    # Here, we're comparing based on the embedding of the *base* node.
    sw_metrics = retrieve_and_compare(user_query, sw_index, embed_model, technique_name="Sentence-Window Chunking")
    sw_metrics["num_chunks_produced"] = len(sentence_window_nodes)
    sw_metrics["avg_chunk_len_chars"] = avg_sw_base_chunk_len
    all_comparison_metrics.append(sw_metrics)


    # --- Run additional queries (optional) ---
    if ADDITIONAL_QUERIES:
        run_additional = input("Run additional predefined queries (y/n)? ").lower()
        if run_additional == 'y':
            for add_query in ADDITIONAL_QUERIES:
                print(f"\n--- Running additional query: '{add_query}' ---")
                token_metrics_add = retrieve_and_compare(add_query, token_index, embed_model, technique_name=f"Token-based Chunking (Query: {add_query[:30]}...)")
                semantic_metrics_add = retrieve_and_compare(add_query, semantic_index, embed_model, technique_name=f"Semantic Chunking (Query: {add_query[:30]}...)")
                sw_metrics_add = retrieve_and_compare(add_query, sw_index, embed_model, technique_name=f"Sentence-Window Chunking (Query: {add_query[:30]}...)")
    # You might want to store these for a more detailed comparison if the best technique differs

    # --- Comparison Report ---
    print("\n" + "="*50)
    print("                 Retrieval Quality Comparison                ")
    print("="*50)

    comparison_df = pd.DataFrame(all_comparison_metrics).round(4)
    # Reorder columns for better readability
    comparison_df = comparison_df[[
        "technique_name",
        "num_chunks_produced",
        "avg_chunk_len_chars",
        "retrieval_latency_ms",
        "top1_cosine",
        "mean_k_cosine",
    ]]
    print(comparison_df.to_string(index=False))

    print("\n" + "="*50)
    print("                 Report Section Template                     ")
    print("="*50)

    print("\n--- Observations (1-2 short paragraphs) ---")
    print("Discuss why one technique performed better on this query (e.g., sentence coherence, semantic boundary detection, token-budget alignment, context carried via sentence window).")
    print("If the best technique differs across your optional extra queries, mention it.")
    print("\n*Your observations here...*")

    print("\n--- Conclusion (2-5 sentences) ---")
    print("State which technique you judge best for this corpus and why.")
    print("\n*Your conclusion here...*")