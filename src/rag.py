
"""Policy RAG pipeline: chunking, retrieval, grounded answers and evaluation."""

import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import chromadb

from chromadb.utils import embedding_functions
from llm_client import call_llm
import mock_llm


POLICY_DIR = ROOT / "data" / "policies"
EVALUATION_PATH = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = ROOT / "outputs"

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3

FALLBACK = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0.")

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


def load_policy_documents():
    """Load all five policy documents."""

    documents = {}

    for filename in POLICY_FILES:
        path = POLICY_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Policy file not found: {path}")

        documents[filename] = path.read_text(encoding="utf-8")

    return documents


def build_vector_store(documents, size=400, overlap=60):
    """Build an in-memory cosine-distance Chroma collection."""

    client = chromadb.Client()
    embedding_function = embedding_functions.ONNXMiniLM_L6_V2()

    collection = client.create_collection(
        name=f"tataplay_policies_{size}_{overlap}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )

    ids = []
    texts = []
    metadatas = []

    for filename, document in documents.items():
        chunks = chunk_text(document, size=size, overlap=overlap)
        print(f"{filename}: {len(chunks)} chunks")

        for chunk_number, chunk in enumerate(chunks):
            ids.append(f"{filename}_{chunk_number}")
            texts.append(chunk)
            metadatas.append({
                "source": filename,
                "chunk": chunk_number,
            })

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
    )

    print("Total policy chunks:", len(texts))
    return client, collection, len(texts)


def retrieve(collection, query, k=3):
    """Return top-k chunks with source, cosine similarity and text."""

    result = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        retrieved.append({
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1 - distance,
            "text": document,
        })

    return retrieved


def keyword_retrieve(query, documents, stop_words):
    """Find the file with the most shared non-stop-word tokens."""

    stop_words = set(stop_words)
    query_words = set(re.findall(r"[a-z]+", query.lower()))
    query_words -= stop_words

    scores = {}

    for filename, text in documents.items():
        document_words = set(re.findall(r"[a-z]+", text.lower()))
        document_words -= stop_words
        scores[filename] = len(query_words & document_words)

    best_file = sorted(
        scores,
        key=lambda filename: (-scores[filename], filename),
    )[0]

    return best_file, scores[best_file]


def make_context(retrieved):
    """Format retrieved chunks with their source filenames."""

    return "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )


def answer(question, collection, threshold):
    """Generate an answer using only retrieved policy context."""

    retrieved = retrieve(collection, question, k=TOP_K)

    if not retrieved or retrieved[0]["similarity"] < threshold:
        return FALLBACK, []

    context = make_context(retrieved)

    system_message = (
        "POLICY ASSISTANT. Answer the question using only the policy "
        "context supplied below. Do not use outside knowledge or invent "
        "policy details. If the context does not contain the answer, "
        "say that you do not have enough information."
    )

    user_message = (
        f"CONTEXT:\n{context}\n"
        f"QUESTION:\n{question}"
    )

    response = call_llm(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
        max_tokens=300,
    )

    sources = list(dict.fromkeys(
        item["source"] for item in retrieved
    ))

    return response.strip(), sources


def ungrounded_answer(question):
    """Call the model without policy context or a rejection threshold."""

    response = call_llm(
        [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question.",
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        temperature=0.0,
        max_tokens=300,
    )

    return response.strip()


def evaluate_retrieval(collection, documents, evaluation):
    """Evaluate semantic and keyword retrieval across all questions."""

    stop_words = set(mock_llm.STOP)

    answerable_sims = []
    unanswerable_sims = []
    results = []

    semantic_top1 = 0
    semantic_top3 = 0
    keyword_top1 = 0

    print("\nRETRIEVAL EVALUATION")

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve(collection, question, k=TOP_K)

        top_file = retrieved[0]["source"]
        top_similarity = retrieved[0]["similarity"]

        keyword_file, keyword_count = keyword_retrieve(
            question, documents, stop_words
        )

        answerable = pd.notna(expected_file)

        hit_at_3 = (
            any(item["source"] == expected_file for item in retrieved)
            if answerable else False
        )

        if answerable:
            semantic_top1 += top_file == expected_file
            semantic_top3 += hit_at_3
            keyword_top1 += keyword_file == expected_file
            answerable_sims.append(top_similarity)
        else:
            unanswerable_sims.append(top_similarity)

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top_file,
            "top1_similarity": top_similarity,
            "hit_at_3": hit_at_3,
            "keyword_top1": keyword_file,
            "keyword_shared_words": keyword_count,
        })

        print(
            f"\nQuestion: {question}\n"
            f"Expected: {expected_file}\n"
            f"Semantic top 1: {top_file} "
            f"(similarity={top_similarity:.3f})\n"
            f"Keyword top 1: {keyword_file} "
            f"(shared words={keyword_count})"
        )

    answerable_count = len(answerable_sims)

    print("\nRETRIEVAL SUMMARY")
    print("Total questions:", len(evaluation))
    print("Answerable:", answerable_count)
    print("Unanswerable:", len(unanswerable_sims))
    print(f"Semantic top-1: {semantic_top1}/{answerable_count}")
    print(f"Semantic top-3: {semantic_top3}/{answerable_count}")
    print(f"Keyword top-1: {keyword_top1}/{answerable_count}")
    print(
        "Answerable similarity range:",
        f"{min(answerable_sims):.3f} to {max(answerable_sims):.3f}",
    )
    print(
        "Answerable mean similarity:",
        f"{sum(answerable_sims) / len(answerable_sims):.3f}",
    )
    print(
        "Unanswerable similarities:",
        [round(value, 3) for value in unanswerable_sims],
    )

    return results, answerable_sims, unanswerable_sims


def run_grounding_evaluation(
    collection, evaluation, threshold, results
):
    """Compare grounded and ungrounded model answers for all questions."""

    grounded_correct = 0
    fallback_correct = 0

    print("\nGROUNDED VS UNGROUNDED ANSWERS")

    for index, (_, row) in enumerate(evaluation.iterrows()):
        question = row["question"]
        expected_fact = row["expected_fact"]
        answerable = pd.notna(row["expected_file"])

        grounded, sources = answer(question, collection, threshold)
        ungrounded = ungrounded_answer(question)

        if answerable:
            contains_fact = (
                str(expected_fact).lower() in grounded.lower()
            )
            grounded_correct += contains_fact
        else:
            contains_fact = False
            fallback_correct += grounded == FALLBACK

        results[index]["grounded_answer"] = grounded
        results[index]["ungrounded_answer"] = ungrounded
        results[index]["grounded_sources"] = ";".join(sources)
        results[index]["expected_fact_present"] = contains_fact

        print(f"\nQuestion: {question}")
        print("Grounded answer:", grounded)
        print("Ungrounded answer:", ungrounded)

    print("\nGROUNDING SUMMARY")
    print(
        "Answerable expected facts present:",
        f"{grounded_correct}/12",
    )
    print(
        "Unanswerable questions with exact fallback:",
        f"{fallback_correct}/4",
    )

    ungrounded_answers = [
        row["ungrounded_answer"] for row in results
    ]
    print(
        "Ungrounded answers all identical:",
        len(set(ungrounded_answers)) == 1,
    )

    return grounded_correct, fallback_correct


def compare_chunk_sizes(documents, evaluation, threshold_400):
    """Compare 400/60 and 200/30 chunking on answerable questions."""

    print("\nCHUNK SIZE COMPARISON")

    client_200, collection_200, total_200 = build_vector_store(
        documents,
        size=200,
        overlap=30,
    )

    expected_facts_in_top3 = 0
    grounded_facts_present = 0

    answerable_rows = evaluation[
        evaluation["expected_file"].notna()
    ]

    # Use the same calibrated 400/60 threshold for this comparison.
    for _, row in answerable_rows.iterrows():
        question = row["question"]
        expected_fact = str(row["expected_fact"])

        retrieved = retrieve(collection_200, question, k=TOP_K)

        combined_context = "\n\n".join(
            item["text"] for item in retrieved
        )

        if expected_fact.lower() in combined_context.lower():
            expected_facts_in_top3 += 1

        grounded, _ = answer(
            question,
            collection_200,
            threshold_400,
        )

        if expected_fact.lower() in grounded.lower():
            grounded_facts_present += 1

    print("200/30 total chunks:", total_200)
    print(
        "Expected facts present in top 3:",
        f"{expected_facts_in_top3}/12",
    )
    print(
        "Grounded answers containing expected facts:",
        f"{grounded_facts_present}/12",
    )

    return total_200, expected_facts_in_top3, grounded_facts_present


def main():
    """Run the complete RAG evaluation and save required output."""

    documents = load_policy_documents()
    evaluation = pd.read_csv(EVALUATION_PATH)

    print("POLICY CHUNKING")

    for filename, document in documents.items():
        print(
            f"{filename}: "
            f"{len(chunk_text(document, 400, 60))} chunks"
        )

    client, collection, total_chunks = build_vector_store(
        documents,
        size=400,
        overlap=60,
    )

    results, answerable_sims, unanswerable_sims = (
        evaluate_retrieval(collection, documents, evaluation)
    )

    lowest_answerable = min(answerable_sims)
    highest_unanswerable = max(unanswerable_sims)
    threshold = (lowest_answerable + highest_unanswerable) / 2
    margin = lowest_answerable - highest_unanswerable

    print("\nTHRESHOLD ANALYSIS")
    print("Lowest answerable:", round(lowest_answerable, 3))
    print("Highest unanswerable:", round(highest_unanswerable, 3))
    print("Selected threshold:", round(threshold, 3))
    print("Separation between ranges:", round(margin, 3))

    run_grounding_evaluation(
        collection,
        evaluation,
        threshold,
        results,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "question",
        "expected_file",
        "top1_source",
        "top1_similarity",
        "hit_at_3",
        "grounded_answer",
        "ungrounded_answer",
    ]

    output_path = OUTPUT_DIR / "rag_eval.csv"

    pd.DataFrame(results)[output_columns].to_csv(
        output_path,
        index=False,
    )

    print("\nSaved:", output_path)

    compare_chunk_sizes(
        documents,
        evaluation,
        threshold,
    )

    print("\nPART D TASK 4 COMPLETED.")


if __name__ == "__main__":
    main()
