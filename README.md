# nanoGPT char-level & Interprétabilité sur code Python

Projet complet, modulaire et reproductible d'entraînement d'un modèle Transformer (architecture nanoGPT) au niveau caractère (*char-level*) sur un corpus de code Python, suivi d'une analyse approfondie en **interprétabilité mécaniste**.

## Objectifs
1. **Modélisation** : Entraîner un Transformer causal caractère par caractère sur du code Python (< 5 Mo) et comparer sa perplexité à un modèle bigramme de référence.
2. **Interprétabilité Attention** : Extraire les cartes d'attention, profiler les têtes (têtes d'induction, têtes positionnelles, têtes syntaxiques/indentation) et calculer des métriques d'entropie et de spécialisation.
3. **Interprétabilité Embeddings & Ablation** : Projeter les embeddings de caractères (PCA, t-SNE), analyser les similarités cosinus et mesurer l'impact causal de chaque tête par ablation systématique (*zero-ablation* et *mean-ablation*).

## Structure du projet (4 rôles d'équipe)
- **Données & Infra** : `src/utils.py`, `src/data_prep.py`, `src/tokenizer.py`, `configs/`
- **Modélisation & Entraînement** : `src/bigram.py`, `src/model.py`, `src/train.py`, `src/evaluate.py`, `src/generate.py`
- **Interprétabilité Attention** : `src/attention_analysis.py`, `notebooks/03_attention_interpretability.ipynb`
- **Interprétabilité Embeddings & Ablation** : `src/embeddings_analysis.py`, `src/ablation.py`, `notebooks/04_embeddings_and_ablation.ipynb`

## Installation rapide
```bash
pip install -r requirements.txt
```

## Démarrage rapide
1. **Préparer les données** :
   ```bash
   python -m src.data_prep --config configs/base_config.yaml
   ```
2. **Entraîner le modèle** (reprise automatique sur le dernier checkpoint, config optimale ~2.1M params) :
   ```bash
   python -m src.train --config configs/optimal_config.yaml
   ```
3. **Évaluer (Perplexité vs Bigramme sur `test.bin`)** :
   ```bash
   python -m src.evaluate --config configs/optimal_config.yaml
   ```
4. **Analyser les erreurs syntaxiques & Benchmark 100 amorces** :
   ```bash
   python -m src.error_analysis --config configs/optimal_config.yaml --benchmark
   ```
5. **Générer du code Python** :
   ```bash
   python -m src.generate --config configs/base_config.yaml --prompt "def fibonacci(n):"
   ```
6. **Lancer les tests unitaires** :
   ```bash
   pytest tests/ -v
   ```
