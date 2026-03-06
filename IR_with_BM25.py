import pandas as pd
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
from tqdm import tqdm
import os
from typing import List, Dict, Tuple
import argparse

# Paramètres
BATCH_SIZE = 8
TOP_K_BM25 = 100  # Nombre de documents récupérés par BM25 pour le re-ranking

def load_test_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = ['query', 'doc_en', 'doc_fr', 'doc_pt', 'doc_es']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Colonne '{col}' manquante dans le CSV")
    
    print(f"Données chargées : {len(df)} requêtes")
    return df

def prepare_corpus_and_queries(df: pd.DataFrame) -> Tuple[List[str], List[str], List[List[int]]]:
    corpus = []
    queries = []
    relevant_indices = []
    
    # Construction du corpus avec tous les résumés
    for idx, row in df.iterrows():
        # Ajout des 4 résumés au corpus
        doc_start_idx = len(corpus)
        corpus.append(row['doc_en'])
        corpus.append(row['doc_fr'])
        corpus.append(row['doc_pt'])
        corpus.append(row['doc_es'])
        
        # La requête
        queries.append(row['query'])
        
        # Les indices des documents pertinents pour cette requête
        # Ce sont les 4 documents que nous venons d'ajouter
        relevant_indices.append(list(range(doc_start_idx, doc_start_idx + 4)))
    
    return corpus, queries, relevant_indices

def prepare_bm25_corpus(corpus: List[str]) -> BM25Okapi:
    tokenized_corpus = [doc.split() for doc in corpus]
    return BM25Okapi(tokenized_corpus)

def bm25_retrieve(bm25: BM25Okapi, query: str, corpus: List[str], 
                  top_k: int = TOP_K_BM25) -> List[int]:
    """Effectue la recherche BM25 et retourne les indices des top_k documents"""
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return top_indices.tolist()

def embed_and_rerank(model, query: str, candidate_docs: List[str], 
                     candidate_indices: List[int]) -> List[int]:
    
    query_embedding = model.encode(query, convert_to_tensor=True)
    
    doc_embeddings = []
    for i in range(0, len(candidate_docs), BATCH_SIZE):
        batch_docs = candidate_docs[i:i+BATCH_SIZE]
        batch_embeddings = model.encode(batch_docs, convert_to_tensor=True)
        doc_embeddings.append(batch_embeddings)
    
    doc_embeddings = torch.cat(doc_embeddings) if len(doc_embeddings) > 1 else doc_embeddings[0]
    
    similarities = cosine_similarity(
        query_embedding.cpu().numpy().reshape(1, -1),
        doc_embeddings.cpu().numpy()
    )[0]
    
    reranked_indices = [candidate_indices[i] for i in np.argsort(similarities)[::-1]]
    return reranked_indices

def evaluate_retrieval(retrieved_indices: List[int], relevant_indices: List[int], 
                       k_values: List[int] = [1, 5, 10]) -> Dict:
    
    results = {}
    relevant_set = set(relevant_indices)
    
    for k in k_values:
        if k > len(retrieved_indices):
            continue
            
        retrieved_at_k = retrieved_indices[:k]
        relevant_retrieved = sum(1 for idx in retrieved_at_k if idx in relevant_set)
        
        precision = relevant_retrieved / k if k > 0 else 0
        recall = relevant_retrieved / len(relevant_set) if relevant_set else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        results[f'P@{k}'] = precision
        results[f'R@{k}'] = recall
        results[f'F1@{k}'] = f1
    
    for i, idx in enumerate(retrieved_indices):
        if idx in relevant_set:
            results['MRR'] = 1.0 / (i + 1)
            break
    else:
        results['MRR'] = 0.0
    
    return results

def evaluate_pipeline(queries: List[str], relevant_indices: List[List[int]],
                      corpus: List[str], bm25: BM25Okapi,
                      model_base=None, model_finetuned=None) -> pd.DataFrame:
    
    results = {
        'BM25 seul': [],
        'BM25 + Base': [],
        'BM25 + Finetuné': []
    }
    
    for i, query in enumerate(tqdm(queries, desc="Évaluation des requêtes")):
        rel_indices = relevant_indices[i]
        
        # Étape 1: BM25 retrieval
        bm25_indices = bm25_retrieve(bm25, query, corpus)
        
        # Évaluation BM25 seul
        results['BM25 seul'].append(evaluate_retrieval(bm25_indices, rel_indices))
        
        # Re-ranking avec modèle base (si fourni)
        if model_base is not None:
            candidate_docs = [corpus[idx] for idx in bm25_indices]
            reranked_base = embed_and_rerank(model_base, query, candidate_docs, bm25_indices)
            results['BM25 + Base'].append(evaluate_retrieval(reranked_base, rel_indices))
        
        # Re-ranking avec modèle finetuné (si fourni)
        if model_finetuned is not None:
            candidate_docs = [corpus[idx] for idx in bm25_indices]
            reranked_finetuned = embed_and_rerank(model_finetuned, query, candidate_docs, bm25_indices)
            results['BM25 + Finetuné'].append(evaluate_retrieval(reranked_finetuned, rel_indices))
    
    # Agrégation des résultats
    aggregated_results = {}
    for config, config_results in results.items():
        if config_results:  # Vérifie que la liste n'est pas vide
            # Moyenne sur toutes les requêtes
            aggregated_results[config] = {
                metric: np.mean([r.get(metric, 0) for r in config_results])
                for metric in ['P@1', 'P@5', 'P@10', 'R@5', 'R@10', 'F1@5', 'MRR']
                if any(metric in r for r in config_results)
            }
    
    return pd.DataFrame(aggregated_results).T

def analyze_language_performance(queries: List[str], relevant_indices: List[List[int]],
                                 corpus: List[str], bm25: BM25Okapi,
                                 model_finetuned) -> pd.DataFrame:
    
    language_results = {'EN': [], 'FR': [], 'PT': [], 'ES': []}
    
    for i, query in enumerate(tqdm(queries, desc="Analyse par langue")):
        rel_indices = relevant_indices[i]
        
        # Pour chaque langue, on ne garde que l'indice pertinent correspondant
        for lang_idx, lang in enumerate(['EN', 'FR', 'PT', 'ES']):
            # L'indice du document dans la langue correspondante
            lang_rel_idx = rel_indices[lang_idx]
            
            # BM25 retrieval
            bm25_indices = bm25_retrieve(bm25, query, corpus)
            
            # Re-ranking avec modèle finetuné
            candidate_docs = [corpus[idx] for idx in bm25_indices]
            reranked = embed_and_rerank(model_finetuned, query, candidate_docs, bm25_indices)
            
            # Évaluation pour ce document spécifique
            rank = next((i+1 for i, idx in enumerate(reranked) if idx == lang_rel_idx), None)
            if rank is not None:
                language_results[lang].append(1.0 / rank)  # MRR-like
            else:
                language_results[lang].append(0.0)
    
    # Agrégation
    results = {}
    for lang, scores in language_results.items():
        results[lang] = {
            'MRR moyen': np.mean(scores),
            'Taux de récupération': np.mean([1 if s > 0 else 0 for s in scores])
        }
    
    return pd.DataFrame(results).T

def main():
    parser = argparse.ArgumentParser(description='Évaluation de recherche d\'information narrative')
    parser.add_argument('--csv', type=str, required=True, help='Chemin vers le fichier CSV de test')
    parser.add_argument('--base_model', type=str, default='all-MiniLM-L6-v2', 
                       help='Nom du modèle de base')
    parser.add_argument('--finetuned_model', type=str, 
                       help='Chemin vers le modèle finetuné')
    parser.add_argument('--output', type=str, default='resultats_evaluation.csv',
                       help='Fichier de sortie pour les résultats')
    
    args = parser.parse_args()
    
    print("="*60)
    print("CHARGEMENT DES DONNÉES")
    print("="*60)
    df = load_test_data(args.csv)
    corpus, queries, relevant_indices = prepare_corpus_and_queries(df)
    print(f"Corpus: {len(corpus)} documents")
    print(f"Requêtes: {len(queries)}")
    
    print("\n" + "="*60)
    print("PRÉPARATION DE BM25")
    print("="*60)
    bm25 = prepare_bm25_corpus(corpus)
    
    print("\n" + "="*60)
    print("CHARGEMENT DES MODÈLES")
    print("="*60)
    
    print(f"Modèle base: {args.base_model}")
    model_base = SentenceTransformer(args.base_model)
    
    if args.finetuned_model and os.path.exists(args.finetuned_model):
        print(f"Modèle finetuné: {args.finetuned_model}")
        model_finetuned = SentenceTransformer(args.finetuned_model)
    else:
        print("Aucun modèle finetuné trouvé - évaluation sans fine-tuning")
        model_finetuned = None
    
    print("\n" + "="*60)
    print("ÉVALUATION DU PIPELINE")
    print("="*60)
    results_df = evaluate_pipeline(queries, relevant_indices, corpus, 
                                   bm25, model_base, model_finetuned)
    
    print("\nRÉSULTATS GLOBAUX:")
    print(results_df.to_string())
    
    if model_finetuned:
        print("\n" + "="*60)
        print("ANALYSE PAR LANGUE")
        print("="*60)
        lang_results = analyze_language_performance(queries, relevant_indices, corpus,
                                                    bm25, model_finetuned)
        print("\nPerformance par langue (MRR moyen):")
        print(lang_results.to_string())
    
    results_df.to_csv(args.output)
    print(f"\nRésultats sauvegardés dans '{args.output}'")
    
#    if model_finetuned and 'BM25 seul' in results_df.index and 'BM25 + Finetuné' in results_df.index:
#        print("\n" + "="*60)
#        print("AMÉLIORATIONS DU MODÈLE FINETUNÉ")
#        print("="*60)
#        for metric in ['P@1', 'P@5', 'MRR']:
#            if metric in results_df.columns:
#                base_score = results_df.loc['BM25 seul', metric]
#                ft_score = results_df.loc['BM25 + Finetuné', metric]
#                improvement = ((ft_score - base_score) / base_score) * 100
#                print(f"{metric}: {base_score:.4f} → {ft_score:.4f} ({improvement:+.1f}%)")

if __name__ == "__main__":
    main()