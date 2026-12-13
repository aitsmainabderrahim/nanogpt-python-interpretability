# nanoGPT — Génération Python & Interprétabilité Mécaniste

## Lancement sous Windows

Depuis la racine du projet dans PowerShell, avec le virtualenv existant, exécuter

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Ouvrir l'adresse imprimée par Gradio. Le serveur écoute uniquement sur 127.0.0.1 et choisit 7860 si ce port est libre. Une instance BPE existante occupe ce port pendant la validation. Le premier démarrage de la nouvelle interface a donc utilisé 7861. Relancer après une mise à jour des fichiers.

Environnement de validation — Python 3.12, PyTorch 2.15.0+cpu, Gradio 6.33.0. NumPy, Matplotlib et tokenizers sont déjà dans requirements.txt. pytest est nécessaire pour les tests. Utiliser une version récente et corrigée de PyTorch compatible avec weights_only. Aucun besoin de Streamlit pour cette interface. L'application essaie CUDA si disponible et revient au CPU en cas d'échec de transfert. Une saturation en cours de génération invite à réduire la taille du lot.

## Modèles et artefacts

| Modèle | Paramètres | Vocabulaire | Couches × têtes | Dimension | Contexte | Itération |
|---|---:|---|---:|---:|---:|---:|
| BPE | 27 542 528 | 4 096 sous-mots | 8 × 8 | 512 | 512 tokens | 2 250 |
| Optimal | 2 773 632 | 96 caractères + inconnu | 6 × 6 | 192 | 512 caractères | 5 999 |
| Agbiaa | 6 433 280 | 96 caractères | 8 × 4 | 256 | 256 caractères | 4 500 |

- **BPE** utilise `models_v2/ckpt_best_30m.pt` et `models_v2/tokenizer_bpe_4096.json`. Configuration plate, poids dans `model_state_dict`, LayerNorm avec biais et poids d'entrée et de sortie liés. Perplexité de validation 17,30 calculée à partir de la perte 2,850620.
- **Optimal** utilise `results/checkpoints/ckpt_optimal_best.pt` et `data/processed/tokenizer.json`. L'archive a été reconstruite depuis `%USERPROFILE%\Downloads\.tmp_ckpt_optimal_best` avec un préfixe ZIP unique, 45 fichiers de stockage et 6 fichiers de métadonnées, sans modifier le dossier. Configuration dans `config.model`, poids dans `model`, LayerNorm sans biais et masques causaux persistants. Le checkpoint ne contient pas la table des caractères. Le tokenizer local correspond au tri déterministe du corpus local, avec saut de ligne, ASCII imprimable et U+FFFD. L'identité du fichier d'entraînement d'origine ne peut pas être prouvée par les seuls poids. Pour la confirmer, demander le tokenizer.json d'origine ou son empreinte.
- **Agbiaa** utilise `models_agbiaa/ckpt_best.pt`. Le [dépôt source](https://github.com/Agbiaa/nanoGPT_char_level/tree/067763dc5c5796c4eebb57c8dff3647717d9d2407c05547c0229dedeed71c148) contient deux checkpoints. Le README décrit une version à quatre couches. Le notebook `notebooks/02b_entrainement_8L.ipynb` et la configuration du meilleur checkpoint indiquent huit couches, un dropout de 0,2, un lot d'entraînement de 64 et un maximum de 5 000 itérations. Projections QKV avec biais et sortie indépendante. Le chargeur utilise les tables inverses `stoi` et `itos` embarquées. Ni le fichier meta.pkl ni le dernier checkpoint ni l'optimiseur ne sont nécessaires à l'inférence. Aucun script distant n'est exécuté.

Les poids sont absents du suivi Git. Sur un autre poste, remettre les artefacts aux chemins indiqués. Pour Agbiaa, récupérer [ckpt_best.pt](https://github.com/Agbiaa/nanoGPT_char_level/blob/main/checkpoints/ckpt_best.pt) avec ses tables de caractères. Si un fichier est absent, le sélecteur affiche le chemin attendu. Une incompatibilité bloque le modèle concerné.

## Fichiers et fonctionnement

| Fichier | Rôle |
|---|---|
| app.py modifié | Interface, exemples, réglages, classement AST, diagnostic et visualisation |
| src/registry.py ajouté | Registre, validation de configuration, tokenisation, échantillonnage et adaptateurs |
| src/bpe_model.py ajouté | Classes BPE extraites à l'identique de app.py |
| src/agbiaa_model.py ajouté | Implémentation PyTorch d'inférence conforme à CharGPT, dropout inactif |
| src/model.py et src/tokenizer.py inchangés | Architecture et tokenizer d'Optimal |
| .gitignore modifié | Exclusion des poids et dossiers de checkpoints |
| tests/test_integration_models.py et tests/test_gradio_events.py ajoutés | Tests sur poids réels et événements Gradio |
| tests/evaluate_optimal_local.py ajouté | Mesure reproductible sur le jeu de test local |
| INTEGRATION_MULTI_MODELES.md ajouté | Documentation de l'intégration |

Le sélecteur part du BPE. Le registre ne conserve qu'un modèle actif et charge ses poids à la première demande, avec `torch.load(..., map_location="cpu", weights_only=True)` et vérification stricte du state_dict. Les événements partagent une file et un verrou. Le résultat est associé au modèle dans la session Gradio. Le changement de modèle conserve l'amorce et réinitialise les résultats. Pour ajouter un modèle, créer un adaptateur, préciser son profil et l'enregistrer dans REGISTRY.

Les réglages automatiques dépendent du nombre de lignes non vides. Les profils caractères sont des choix d'inférence, sans recherche d'optimum.

| Modèle | Moins de 3 lignes, T / K / N / longueur | À partir de 3 lignes |
|---|---|---|
| BPE | 0,58 / 22 / 8 / 85 | 0,50 / 18 / 8 / 75 |
| Optimal | 0,70 / 12 / 6 / 180 | 0,64 / 9 / 6 / 150 |
| Agbiaa | 0,78 / 16 / 6 / 200 | 0,72 / 12 / 6 / 160 |

Chaque adaptateur calcule les logits de sa propre architecture. Le tirage multinomial par lots conserve la fenêtre glissante et la pénalité BPE. La pénalité est plus faible pour les caractères afin de préserver les espaces et lettres fréquentes. Le classement privilégie les complétions analysables, pénalise les noms inconnus et peut supprimer une dernière ligne inachevée. La durée inclut le tirage et la réparation, hors chargement et tracé. Le comptage de noms est approximatif, en particulier pour les portées imbriquées. Une syntaxe valide ne garantit ni la logique ni la sûreté. Le programme généré n'est jamais exécuté.

## Lecture des cartes

La carte réencode le code affiché après réparation et utilise la fin de la séquence dans la limite du contexte. Elle ne retrace pas les tirages intermédiaires. La ligne correspond à la requête, la colonne à la clé. Le tracé montre la matrice entière avec des graduations espacées pour les longues séquences. BPE emploie les chaînes natives du vocabulaire, dont Ġ pour l'espace et Ċ pour le saut de ligne. Les caractères sont affichés avec ·, ↵ et ⇥ pour les blancs pris en charge. Les caractères hors vocabulaire sont signalés.

BPE capture la projection réelle et recalcule softmax(QKᵀ / √d) avec masque causal, puisque SDPA ne renvoie pas les poids. Optimal renvoie ses probabilités natives. CharGPT expose les probabilités utilisées avant la multiplication par V. Changer la couche ou la tête relance uniquement une passe d'analyse. La moyenne est arithmétique sur les têtes. Ces cartes décrivent les poids d'attention sans établir à elles seules une explication causale du comportement.

## Validation

```powershell
$env:OMP_NUM_THREADS = "4"
python -m pytest -q -s
python -m tests.evaluate_optimal_local
```

Sur `data/processed/test.bin`, les 351 969 cibles successives ont été évaluées par blocs de 512 avec remise à zéro du contexte à chaque bloc et sans lissage. La perte moyenne d'Optimal vaut 0,858335 et sa perplexité 2,359229. La meilleure perte de validation consignée dans ce checkpoint vaut 1,313586. Les chiffres de test 0,9346 et 2,55 du rapport ne sont pas reproduits par ce protocole. Confirmer le découpage et la méthode d'évaluation d'origine avant de les attribuer au checkpoint. Pour comparer BPE et caractères, utiliser le même texte et une unité commune telle que les bits par octet.

Empreinte SHA-256 du test local — `910b90fbbfa0dfd7acca60ad838b84825bb21c8eccd6cd5906e13a2783cb699a`.

### Résultats initiaux du 13 décembre 2026 avant révision du classement

Les 14 tests ont réussi en 144,65 secondes sur CPU, sans exclusion. Les cinq exemples ont été générés pour chaque modèle avec la graine 42. Le premier utilise les réglages automatiques et les quatre autres deux candidats avec 35 tokens BPE ou 80 caractères.

| Sorties retenues après réparation | Syntaxe valide | Noms inconnus détectés sur les sorties analysables |
|---|---:|---:|
| BPE | 5/5 | 1 |
| Optimal | 4/5 | 2 |
| Agbiaa | 5/5 | 2 |

Optimal a conservé une sortie invalide pour safe_int en mode court. Ces résultats illustrent un tirage et ne mesurent pas la correction fonctionnelle. Aucun code généré n'a été exécuté.

Les tests couvrent les chargements stricts, l'aller-retour des exemples, les limites de contexte, la causalité, les sommes des lignes, la moyenne des têtes, les changements de couche et de tête, les erreurs de vocabulaire et les checkpoints absents ou incomplets. Les événements Gradio ont été testés par process_api avec état de session. Après lancement, le client de test ASGI a reçu HTTP 200 sur / et /config avec le titre attendu et les trois choix. La dernière commande python app.py a démarré sur 7860. Les serveurs de test ont été arrêtés. L'accès depuis le navigateur de contrôle a expiré, le rendu visuel reste à confirmer. CUDA n'a pas été testé.

Aucun fichier supplémentaire n'est nécessaire pour l'inférence locale. Le contrôle CRC du fichier Agbiaa de 79 424 459 octets a réussi. Son SHA-256 est `f065274f8875d157417c22450b21c515b8f64409ec15e9eda63a719a7ff32a5e`. La vérification du dépôt Agbiaa a ciblé l'arborescence, le README, les sources d'inférence, les dépendances, le notebook 8L et le checkpoint retenu. Les autres notebooks et résultats n'ont pas fait l'objet d'un audit exhaustif.


## Révision du classement et des conditions d’arrêt

Voir [la comparaison avant et après](COMPARAISON_INFERENCE.md). Après révision, les 25 tests ont réussi sur CPU en 42,72 secondes, dont 11 tests ciblés de sélection et d’analyse statique. Les résultats initiaux ci-dessus concernent la version précédente.
