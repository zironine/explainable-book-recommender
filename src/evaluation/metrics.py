import math

# fraction of the toop k retrieved bbooks that are actually relevant
def precision_at_k(ranked_ids, relevant_ids, k=5):
    if k<= 0:
        raise ValueError("k must be positive.")

    relevant_found = sum (1 for book_id in ranked_ids[:k] if book_id in relevant_ids)
    return relevant_found / k

#ffraction of all relevant books retrieved in the top k
def recall_at_k(ranked_ids, relevant_ids, k=5):
    if k<= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0
    relevant_found = sum(1 for book_id in ranked_ids[:k] if book_id in relevant_ids)
    return relevant_found / len(relevant_ids)

def f1_at_k(ranked_ids, relevant_ids, k=5):
    precision = precision_at_k(ranked_ids, relevant_ids, k)
    recall = recall_at_k(ranked_ids, relevant_ids, k)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall/(precision + recall)

def average_precision(ranked_ids, relevant_ids):
    if not relevant_ids:
        return 0.0
    score = 0.0
    relevant_found = 0
    for rank, book_id in enumerate(ranked_ids, start =1):
        if book_id in relevant_ids:
            relevant_found +=1
            precision_at_rank = relevant_found / rank
            score += precision_at_rank
    return score / len(relevant_ids)

def ndcg_at_k(ranked_ids, graded_relevance , k=5):
    if k<= 0:
        raise ValueError("k must be positive.")

    for grade in graded_relevance.values():
        if not isinstance(grade, (int,float)) or not 0<= grade <= 4:
            raise ValueError("relevance grades must be between 0 and 4.")

    dcg =0.0
    for rank, book_id in enumerate(ranked_ids[:k], start =1):
        grade = graded_relevance.get(book_id, 0)
        if rank ==1:
            dcg += grade
        else:
            dcg +=grade / math.log2(rank)
    ideal_grades = sorted(graded_relevance.values(), reverse=True)[:k]
    ideal_dcg = 0.0
    for rank, grade in enumerate(ideal_grades, start =1):
        if rank ==1:
            ideal_dcg += grade
        else:
            ideal_dcg += grade / math.log2(rank)
    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg

def evaluate_search_engine(engine, queries, binary_judgements, graded_judgments, k=5, map_depth=10):
    if k <=0 or map_depth <= 0:
        raise ValueError("k  and map_depth must be positive.")
    if not queries:
        raise ValueError("At least one query is requierd.")

    metrics = {
        "precision" : [],
        "recall": [],
        "f1": [],
        "ap": [],
        "ndcg": []
    }
    # total_documents = engine.inverted_index.document_count
    # retrieval_limit = max (k, total_documents)

    for query in queries:
        if query not in binary_judgements:
            raise ValueError(f"Missing binary relevance judgement ofr : {query}")
        if query not in graded_judgments:
            raise ValueError(f"Missing graded relevance judgments for :{query}")

        relevant_ids = binary_judgements[query]
        grades = graded_judgments[query]
        results = engine.search(query, top_k = map_depth)
        ranked_ids = [result["book_id"] for result in results]

        metrics["precision"].append(precision_at_k(ranked_ids, relevant_ids, k))
        metrics["recall"].append(recall_at_k(ranked_ids, relevant_ids, k))
        metrics["f1"].append(f1_at_k(ranked_ids, relevant_ids, k))
        metrics["ap"].append(average_precision(ranked_ids, relevant_ids))
        metrics["ndcg"].append(ndcg_at_k(ranked_ids, grades, k))
    query_count = len(queries)
    return  {
        f"precision@{k}" : sum(metrics["precision"]) / query_count, 
        f"recall@{k}" : sum(metrics["recall"]) / query_count,
        f"f1@{k}" : sum(metrics["f1"]) / query_count, 
        f"MAP@{map_depth}" : sum(metrics["ap"]) / query_count,
        f"nDCG@{k}" : sum(metrics["ndcg"]) / query_count
    }