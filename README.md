# IMDB Sentiment Analysis: TF-IDF vs Word2Vec vs BERT

Binary sentiment classification of IMDB movie reviews, comparing how three text representations affect performance. All three feed the same classifier (Logistic Regression), so differences come from the **representation**, not the model.

**Author:** Nadiya Nowshin
**Notebook:** [`Module13_IMDB_Sentiment_Nadiya_Nowshin.ipynb`](Module13_IMDB_Sentiment_Nadiya_Nowshin.ipynb)
**Run in Colab:** [Open the notebook](PASTE_YOUR_PUBLIC_COLAB_LINK_HERE)

## Dataset

[IMDB movie reviews](https://huggingface.co/datasets/stanfordnlp/imdb) (Hugging Face): 50,000 reviews, equally split between positive and negative.

| Split | Size | Notes |
|---|---|---|
| Train | 22,500 | 90% of the official train set (stratified) |
| Validation | 2,500 | 10% of the official train set, used only to choose `C` |
| Test | 25,000 | Official test set, untouched until final evaluation |

## Approach

**Preprocessing** (identical for train, validation and test): HTML entities and tags removed, lowercased, punctuation removed (apostrophes kept), whitespace tokenization. Stop words are kept because words like "not" carry sentiment. BERT receives a lighter cleanup (no punctuation removal) since its tokenizer expects natural text.

| Method | Representation | Classifier |
|---|---|---|
| TF-IDF | Unigrams + bigrams, `min_df=2`, up to 300k features, sublinear TF | Logistic Regression |
| Word2Vec | 100-d CBOW model trained on the training reviews only; review = average of word vectors | Logistic Regression |
| BERT | Frozen `distilbert-base-uncased`, mean-pooled 768-d embeddings, max 256 tokens | Logistic Regression |

The regularization strength `C` is tuned on the validation set for each method. The random seed is fixed at 42.

**Two experiments**
- **A. Equal-data comparison:** all three methods on the same subset (10,000 train / 2,500 validation / 5,000 test) so BERT stays fast on Colab.
- **B. Full data:** TF-IDF and Word2Vec on all 22,500 training reviews, evaluated on the full 25,000-review test set.

## Results

### Experiment A: equal-data comparison (5,000 test reviews)

| Method | Accuracy | Precision | Recall | F1 | Feature time (s) | Train time (s) |
|---|---|---|---|---|---|---|
| **TF-IDF + LogReg** | **0.8926** | 0.8906 | 0.8952 | **0.8929** | 21.8 | 4.6 |
| Word2Vec (avg) + LogReg | 0.8178 | 0.8242 | 0.8080 | 0.8160 | 91.4 | 0.5 |
| DistilBERT (mean-pool) + LogReg | 0.8650 | 0.8699 | 0.8584 | 0.8641 | 41.9 | 0.9 |

Precision, recall and F1 are for the positive class. TF-IDF, Word2Vec and Logistic Regression ran on CPU; only DistilBERT used a GPU.

### Experiment B: full data (25,000 test reviews)

| Method | Accuracy | Precision | Recall | F1 | Feature time (s) | Train time (s) |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.9046 | 0.9059 | 0.9030 | 0.9044 | 25.7 | 5.0 |
| Word2Vec (avg) + LogReg | 0.8436 | 0.8455 | 0.8409 | 0.8432 | 107.8 | 0.5 |

### Accuracy by review length (Experiment A)

| Length quartile | TF-IDF | Word2Vec | DistilBERT |
|---|---|---|---|
| Shortest 25% | 0.880 | 0.795 | 0.888 |
| 25-50% | 0.906 | 0.826 | 0.897 |
| 50-75% | 0.888 | 0.818 | 0.875 |
| Longest 25% | 0.896 | 0.832 | 0.799 |

## Key findings

- **TF-IDF was the best and among the cheapest.** Strong sentiment words and bigrams (which capture simple negation) are reliable signals in long, opinionated reviews, and its coefficients are directly interpretable.
- **Word2Vec was the weakest.** Averaging word vectors discards word order and dilutes sentiment with neutral words, and the embeddings were trained on only about 10,000 reviews. More data helped it most (81.8% to 84.4%).
- **Frozen DistilBERT did not beat TF-IDF.** Its accuracy fell to 79.9% on the longest reviews while TF-IDF stayed near 89%, which suggests the 256-token truncation cuts off the verdict at the end of long reviews. This is a likely explanation, not a tested one.
- **Errors were balanced** between false positives and false negatives for all three models.
- **The models make different mistakes:** 231 of 5,000 test reviews were wrong for all three, while BERT alone was right on 159 reviews and TF-IDF alone on 134.
- **Cost:** classifier training took under 5 s for every method, so the real cost is in building features. Word2Vec was slowest here only because it ran on CPU while BERT used a GPU.

## Limitations and next steps

- BERT was evaluated on a subset, was not fine-tuned, and truncated reviews at 256 tokens.
- Try `MAX_LEN = 512` or keeping the start and end of each review.
- Fine-tune DistilBERT, or use pretrained GloVe/Word2Vec vectors.

## How to run

1. Open the notebook in Google Colab and select **Runtime > Change runtime type > T4 GPU**.
2. Run all cells from top to bottom. The first cell installs `datasets` and `gensim`. If you see a numpy compatibility error, restart the session and run again.
3. Total runtime is a few minutes on a T4 GPU.

**Main libraries:** `datasets`, `gensim`, `transformers`, `torch`, `scikit-learn`, `pandas`, `matplotlib`.

## Repository structure

```
.
├── Module13_IMDB_Sentiment_Nadiya_Nowshin.ipynb   # full analysis and write-up
└── README.md
```
