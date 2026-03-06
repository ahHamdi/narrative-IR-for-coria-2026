# Narrative Information retreival


![Python](https://img.shields.io/badge/Python-3.9%2B%20(tested%203.12)-blue)


Given a `query` the script predicts which candidate documents are relevant. It then evaluates results compared to the ground truth and returns IR metrics

## using BM25 to filter documents and embedding models for reranking
```python IR_with_BM25.py ```

   You can define your arguments : 
  *  --csv, CSV file for test
  *  --base_model baseline model
  *  --finetuned_model finetuned model
  
## without BM25
This script runs an embedding-based baseline to retreive relevant documents giving a query.

```python information_retreival.py ```

To add a model, modify `models` in `information_retreival.py`.