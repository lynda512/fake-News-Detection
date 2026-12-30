
# Fake News Detection Using Large Language Models
> A group project for the university course **Data Science Lab** (final grade 1.3), later extended individually by Lynda Abbas. See [Who Did What](#who-did-what).

This repository contains the code and experiments for the project **"Fake News Detection Using Large Language Models"**, which investigates the performance of traditional machine learning models, large language models (LLMs), and hybrid approaches on the **LIAR** dataset for automatic fake news detection.

## Who Did What

| | Team project (course) | Individual extension (from December 2026) |
|---|---|---|
| **By** | Team of four students, including Lynda Abbas | Lynda Abbas |
| **Work** | Literature review, data analysis, preprocessing, Logistic Regression, Random Forest, DistilBERT and LLaMA experiments, final report | Reproducible Python package, tests, command-line scripts, Kaggle notebooks, label leakage analysis, LoRA training of LLaMA on Kaggle, significance tests |
| **Where** | `notebooks/01` to `04`, `notebooks/archive/` | `src/fnd/`, `tests/`, `notebooks/extension/`, `pyproject.toml` |
| **Results** | [Team Results](#team-results) | [Extension: Reproduction and Label Leakage](#extension-reproduction-and-label-leakage), [Extension: LLaMA Against Fair Baselines](#extension-llama-against-fair-baselines) |

The package in `src/fnd` reimplements the preprocessing and baseline models the team designed, and adds the leak-free features and shared metrics.

The team's files were renamed and sorted into folders after the course. Only small details inside them changed: the data path in notebook `01`, a commented-out line in two notebooks, and personal account names in saved outputs. One duplicate notebook was deleted, and two damaged rows in `test.csv` were [repaired](#dataset). The team's original repository is on the university's Git server (FIMGIT).

## Project Overview

The project explores whether LLMs outperform traditional ML algorithms in fake news detection and whether hybrid models that combine LLMs with smaller or traditional models can improve performance and efficiency. The study focuses on multi-class and binary classification of political statements into truthfulness categories (e.g., true, mostly-true, false, pants-fire).  

## Repository Structure

```
├── data/liar/              LIAR dataset (train, valid, test)
├── src/fnd/                Extension: shared preprocessing, features, baselines and metrics
├── tests/                  Extension: tests for the package
├── notebooks/              Team: final experiments
│   ├── 01_logistic_regression_random_forest.ipynb
│   ├── 02_logistic_regression_final.ipynb
│   ├── 03_llama3.2_1b_causal_lm_sft.ipynb
│   ├── 04_llama3.2_1b_sequence_classification.ipynb
│   ├── archive/            Team: earlier work from project phases 2 and 3
│   └── extension/          Extension: Kaggle notebooks
├── pyproject.toml
└── requirements.txt
```

| Notebook | Contents |
|---|---|
| `01` | Preprocessing, feature engineering, Logistic Regression and Random Forest |
| `02` | Logistic Regression on saved feature arrays |
| `03` | LLaMA 3.2 1B, prompt-based fine-tuning with `AutoModelForCausalLM` |
| `04` | LLaMA 3.2 1B, multi-class `AutoModelForSequenceClassification` |
| `extension/01` | Runs the tests and baselines from `src/fnd` on Kaggle |
| `extension/02` | Fine-tunes LLaMA 3.2 1B with LoRA on Kaggle and compares it with the baselines |
| `extension/03` | Trains the hybrid of LLaMA and speaker history on Kaggle |

Notebook `01` reads the data from `data/liar/`. Notebooks `02` to `04` were run on Google Colab and expect intermediate files. `python -m fnd.prepare` recreates the `*_df_preprocessed.csv` files for `03` and `04`; adjust the paths in those notebooks before a re-run. The `.npy` files for `02` are not included. Archived notebooks keep their original paths.

The binary classification results come from the team's final report. Neither that notebook nor the report is in this repository; the report is available on request.

## Quick Start

```
pip install -e ".[dev]"
python -m pytest                 # tests
python -m fnd.prepare            # writes data/processed/
python -m fnd.train_baselines    # trains and evaluates the baselines

pip install -e ".[llm]"
python -m fnd.train_llama        # fine-tunes LLaMA; needs a GPU and Hugging Face access
python -m fnd.compare            # compares saved LLaMA predictions with the baselines
```

`python -m fnd.hybrid` trains the hybrid model from saved LLaMA predictions; `extension/03` runs all the steps it needs. `fnd.compare` needs the predictions of all four LLaMA runs in `outputs/`. Both training commands accept `--task six` (default) or `--task binary`.

On Kaggle, run the notebooks in `notebooks/extension/` with Internet turned on. The LLaMA notebook also needs a GPU and a Hugging Face token stored in Kaggle Secrets.

## Dataset

The project uses the **LIAR** benchmark dataset by Wang, which contains 12.8K short political statements collected from PolitiFact. Each record includes:
- Statement text  
- Truthfulness label (true, mostly-true, half-true, barely-true, false, pants-fire)  
- Speaker metadata (name, job title, party, state)  
- Credibility history counts (e.g., false count, pants-on-fire count)

The dataset is split into:
- Train: 10,269 samples (80.0%)  
- Validation: 1,284 samples (10.0%)  
- Test: 1,283 samples (10.0%)

The team worked with 1,267 test rows. In that file, stray quote marks had merged 16 records into the text of two other statements. The extension restored them.

## Methodology

### Preprocessing and Feature Engineering

Key preprocessing and feature engineering steps include:

- Text cleaning of the *statement* field (lowercasing, URL and symbol removal, stop word removal, lemmatization).  
- Handling missing values and dropping irrelevant columns (e.g., IDs); rare party labels grouped into **Others**.  
- Label encoding of categorical truth labels for supervised learning.  
- Sentiment analysis using TextBlob to derive sentiment scores for each statement.  
- Creation of a **False Ratio** feature using the speaker’s credibility history counts (false and pants-on-fire vs total).  
- TF–IDF vectorization for textual features.

### Models

The following models are implemented and evaluated:

- **Traditional ML models**
  - Logistic Regression (multi-class)  
  - Random Forest (multi-class)

- **Large Language Models (LLMs) – LLaMA 3.2 1B**
  - Causal language modeling with **AutoModelForCausalLM** and supervised fine-tuning (SFTTrainer, prompt-based).  
  - Sequence classification with **AutoModelForSequenceClassification** (multi-class).  
  - Sequence classification with **AutoModelForSequenceClassification** (binary: true vs false).

Hyperparameters include batch size 16, learning rate \(5 \times 10^{-5}\), weight decay 0.3, warmup steps, and early stopping for the sequence-classification setup.

## Team Results

These are the numbers from the team's final report. The baseline scores are affected by label leakage, which the [extension](#extension-reproduction-and-label-leakage) corrects.

### Traditional Models

- **Logistic Regression (multi-class)**  
  - Test accuracy: **28%**.

- **Random Forest (multi-class)**  
  - Test accuracy: **34%** (highest among all evaluated models).  
  - Weighted F1-score: **0.31**.

Random Forest shows better overall performance and robustness than logistic regression, despite class imbalance in the LIAR dataset.

### LLaMA 3.2 1B – Multi-class

- **CausalLM + SFT (prompt-based)**  
  - Test accuracy: **25%**.  
  - High precision on some classes but very low recall for minority labels (e.g., pants-fire).  

- **AutoModelForSequenceClassification (multi-class)**  
  - Test accuracy: **24%**.  
  - More uniform precision/recall across classes but still struggles with underrepresented labels.

### LLaMA 3.2 1B – Binary

- **AutoModelForSequenceClassification (binary true/false)**  
  - Test accuracy: **60%**, around 10% above random baseline for two classes.

Overall, conventional models (especially Random Forest) outperform the LLaMA-based approaches on the multi-class LIAR setup in this project.

### Key Findings

As concluded in the team's report (the first point no longer holds once the leakage is removed, see [the extension](#extension-llama-against-fair-baselines)):

- Conventional models remain competitive and can outperform lightweight LLM setups on structured, imbalanced datasets like LIAR.  
- Class imbalance (e.g., underrepresented pants-fire class) strongly degrades performance, particularly recall for minority labels.  
- Reformulating the task as binary classification improves accuracy for LLaMA 3.2 1B but still does not surpass the Random Forest in the multi-class setting in terms of relative performance to chance.

## Extension: Reproduction and Label Leakage

Re-running the baselines with the `fnd` package reproduces the reported accuracy, but also shows that much of the accuracy above the majority baseline came from label leakage. LIAR's speaker history counts include the statement being classified, and the original `False Ratio` feature was computed from those counts.

Random Forest and Logistic Regression on the test set, by how the speaker's history is represented:

| Speaker history | RF accuracy | RF macro-F1 | LR accuracy | LR macro-F1 |
|---|---|---|---|---|
| `raw`: original feature (leaky) | 34.3% | 0.289 | 28.7% | 0.292 |
| `adjusted`: own verdict subtracted (can still leak) | 28.1% | 0.257 | 22.3% | 0.217 |
| `train_only`: from training labels only (leak-free) | 27.3% | 0.250 | 23.6% | 0.236 |
| `none`: statement text and sentiment only | 26.8% | 0.235 | 22.2% | 0.221 |

Always predicting the most common training class gives 20.9% accuracy and 0.058 macro-F1.

The LLaMA models only saw the statement text, so the fair comparison for their 24-25% is the `none` row, not 34%. They were also given text with stop words removed, which drops negations such as "not".

### Binary Task

The same baselines on the true/false version of the task (`pants-fire`, `false` and `barely-true` against `half-true`, `mostly-true` and `true`), test set:

| Model | Speaker history | Accuracy | Macro-F1 |
|---|---|---|---|
| Majority class | - | 56.4% | 0.360 |
| Logistic Regression | `none` | 61.1% | 0.610 |
| Random Forest | `none` | 59.9% | 0.566 |
| Logistic Regression | `train_only` | 64.6% | 0.639 |
| Random Forest | `train_only` | 64.5% | 0.619 |

The classes are not balanced, so the bar for the team's 60% LLaMA result is 56.4% rather than 50%. The team's notebook for that run is missing, so this assumes it grouped the labels the same way.

## Extension: LLaMA Against Fair Baselines

LLaMA 3.2 1B was fine-tuned with LoRA as a classifier, on the original statement text and on the cleaned text used in the course project. All models use the same splits and metrics. Test set results from one Kaggle run, one training run per model:

| Model | Input | Six-class accuracy | Six-class macro-F1 | Binary accuracy | Binary macro-F1 |
|---|---|---|---|---|---|
| **LLaMA 3.2 1B** | original text | **28.2%** | **0.282** | 64.3% | 0.638 |
| LLaMA 3.2 1B | cleaned text | 23.9% | 0.233 | 62.7% | 0.615 |
| Random Forest | cleaned text, sentiment | 25.7% | 0.219 | 60.1% | 0.570 |
| Logistic Regression | cleaned text, sentiment | 22.0% | 0.219 | 61.2% | 0.610 |
| Random Forest | + leak-free speaker history | 26.5% | 0.247 | 64.4% | 0.615 |
| Logistic Regression | + leak-free speaker history | 23.8% | 0.237 | **64.7%** | **0.641** |
| Majority class | - | 20.9% | 0.058 | 56.4% | 0.360 |

What the differences support, using paired bootstrap 95% intervals (`python -m fnd.compare`):

- **Cleaning the text hurt LLaMA on six classes.** The original text gains 4.3 points of accuracy (interval 1.1 to 7.4). On the binary task the gain is not clear.
- **From the statement alone, LLaMA is at least as good as the baselines.** On six classes it clearly beats Logistic Regression, and beats Random Forest on macro-F1 (+0.049, interval 0.015 to 0.082) but not clearly on accuracy. On the binary task it beats both on accuracy.
- **Leak-free speaker history closes most of the gap.** LLaMA has no clear lead over Random Forest with history on either task, and is level with Logistic Regression with history on the binary task.

Limits: the intervals cover the choice of test statements, not the randomness of training. They were computed with baselines retrained on another machine, where Random Forest accuracy differed by up to 1.4 points from the table. All results in this README so far were measured on the 1,267-row test file, before 16 merged records were [restored](#dataset).

## Future Work

Potential future directions include:

- Designing **hybrid frameworks** where:
  - Traditional models handle the bulk of straightforward cases.  
  - LLMs act as second-stage experts for ambiguous or hard examples.  

- Addressing class imbalance via:
  - Data augmentation (e.g., SMOTE or GAN-based synthesis).  
  - Class-weighted losses and custom sampling strategies.

- Improving LLM performance with domain-specific fine-tuning on political fact-checking corpora and integrating external retrieval.  

- Enhancing interpretability using attention visualization, SHAP/LIME, and human-in-the-loop workflows for sensitive or ambiguous predictions.


## Requirements

Install with `pip install -r requirements.txt`. Main dependencies used in the project:

- Python 3.x  
- pandas, numpy, scikit-learn  
- TextBlob  
- matplotlib / seaborn (for plots)  
- Hugging Face `transformers`, `datasets`, and `trl` (for SFTTrainer)  
- torch


## Citation

If you use this work, please cite the original LIAR dataset paper and any referenced works as appropriate, including Wang (2017) and related literature on fake news detection and LLM-based approaches.
