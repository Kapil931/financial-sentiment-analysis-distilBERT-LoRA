# Financial-sentiment-analysis-distilBERT-LoRA

### A Comparative Evaluation of Full Fine-Tuning and Low-Rank Adaptation

## Project Overview

Financial sentiment analysis is an important application of Natural Language
Processing (NLP), enabling the automated interpretation of financial news
and corporate disclosures. The contextual nature of financial language
presents particular challenges, as similar expressions can convey different
implications depending on the underlying economic circumstances.

This project investigates the effectiveness of DistilBERT for financial
sentiment classification, comparing conventional machine learning,
frozen Transformer representations, full fine-tuning and parameter-efficient
fine-tuning using Low-Rank Adaptation (LoRA).

## Research Question

To what extent can Low-Rank Adaptation achieve comparable predictive
performance to full fine-tuning while reducing computational requirements
and maintaining generalisation to unseen financial text?

## Research Objectives

- Examine the characteristics and distribution of financial sentiment data.
- Establish traditional machine learning and Transformer-based baselines.
- Investigate the effectiveness of full fine-tuning and LoRA.
- Compare predictive performance and computational efficiency.
- Evaluate generalisation to unseen AI-generated financial statements.
- Identify model limitations through systematic error analysis.

## Dataset

The project uses the Financial PhraseBank dataset, available through
Hugging Face, with a minimum annotator agreement threshold of 75%.

| Property | Description |
|---|---|
| Dataset | Financial PhraseBank |
| Configuration | sentences_75agree |
| Observations | 3,453 before preprocessing |
| Language | English |
| Task | Multiclass sentiment classification |
| Classes | Negative, Neutral and Positive |

[Financial PhraseBank Dataset](https://huggingface.co/datasets/takala/financial_phrasebank)

## Methodology

The experimental framework will compare four classification approaches.

| Model | Purpose |
|---|---|
| TF-IDF and Logistic Regression | Traditional machine learning baseline |
| Frozen DistilBERT | Pretrained feature extraction |
| Fully Fine-Tuned DistilBERT | Full model adaptation |
| DistilBERT with LoRA | Parameter-efficient fine-tuning |

## Evaluation Framework

Model performance will be assessed using the following metrics.

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Class-specific performance
- Confusion matrices

Computational efficiency will be investigated through trainable parameter
counts, training duration and GPU memory consumption.

An additional evaluation using unseen AI-generated financial statements
will examine model generalisation beyond the original dataset.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- Scikit-learn
- Pandas and NumPy
- Matplotlib and Seaborn
- Google Colab

## Project Status

In development. Experimental results, reproducibility instructions and
research findings will be documented as the project progresses.

## Author

**Kapil Singh**

MSc Data Science  
University of Hertfordshire  
Research Methods in Data Science (7PAM2015)
