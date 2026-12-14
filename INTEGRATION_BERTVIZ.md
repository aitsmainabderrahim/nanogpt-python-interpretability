# nanoGPT Studio

Génération de code Python & Interprétabilité mécaniste

## Lancement local

Depuis la racine du dépôt, avec Python 3.12 et les artefacts locaux en place, sous PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Ouvrir l’adresse locale affichée par Gradio. Le serveur écoute sur 127.0.0.1. Le téléchargement des dépendances nécessite initialement un accès à PyPI ou des roues locales. Les vues personnalisées fonctionnent sans BertViz dans l’environnement Gradio existant. Aucun modèle Hugging Face n’est téléchargé.

| Sélecteur | Paramètres | Couches × têtes | Embedding | Vocabulaire | Contexte |
|---|---:|---:|---:|---:|---:|
| nanoGPT BPE | 27 542 528 | 8 × 8 | 512 | 4 096 | 512 sous-mots |
| nanoGPT Char-Level - 6 couches | 2 773 632 | 6 × 6 | 192 | 97 | 512 caractères |
| nanoGPT Char-Level - 8 couches | 6 433 280 | 8 × 4 | 256 | 96 | 256 caractères |

Les dimensions viennent du registre validé au chargement. Les comptes de paramètres sont ceux des trois modèles chargés, contrôlés par test. Le périphérique indiqué comme prévu avant chargement est remplacé par le périphérique effectif du modèle actif. Les identifiants internes restent ceux du registre.

Artefacts attendus, non fournis automatiquement par un clone Git

- BPE utilise `models_v2/ckpt_best_30m.pt` et `models_v2/tokenizer_bpe_4096.json`.
- Le modèle à six couches utilise `results/checkpoints/ckpt_optimal_best.pt` et `data/processed/tokenizer.json`.
- Le modèle à huit couches utilise `models_agbiaa/ckpt_best.pt` et ses tables de caractères embarquées.

## Parcours de démonstration

1. Choisir le modèle global puis un exemple dans Génération de code. Le mode automatique conserve les profils existants. Pour utiliser les curseurs, désactiver ce mode et ouvrir les réglages avancés.
2. Cliquer sur **Générer et analyser**. Lire le nombre de candidats retenus par le contrôle syntaxique, le diagnostic des noms et les alertes. Le temps inclut l’échantillonnage et la sélection, hors chargement et carte. Copier ou télécharger le résultat dans l’éditeur de droite. Le code généré n’est jamais exécuté.
3. Cliquer sur **Explorer l’attention**. Changer de couche ou de tête sans relancer la génération. La heatmap donne le poids des clés en abscisse pour chaque requête en ordonnée. Les graduations sont espacées sur les longues séquences.
4. Ouvrir Head View, Model View ou Neuron View et utiliser le bouton d’affichage de la vue. La case de forçage local permet de choisir explicitement les vues personnalisées. Leur origine est indiquée au-dessus du cadre.
5. Dans Comparaison des modèles, reprendre l’amorce de génération ou saisir une amorce commune. Cliquer sur **Comparer les trois modèles**. Les trois inférences sont séquentielles avec les réglages automatiques propres à chaque modèle. Les budgets et unités diffèrent. Cette démonstration ne constitue pas un benchmark contrôlé.

Les onglets partagent les résultats de la session. Changer le modèle actif conserve l’amorce et réinitialise la génération et ses vues. Les résultats de la comparaison indépendante concernent toujours les trois modèles.

## Méthode et limites scientifiques

L’analyse porte sur le texte affiché retokenisé après sélection et éventuelle réparation. Si aucun candidat n’est retenu, le diagnostic signale la sortie brute. Une syntaxe valide ne garantit pas le fonctionnement du programme. Les poids d’attention ne suffisent pas à établir un rôle causal. Des expériences d’ablation sur exemples contrôlés restent nécessaires.

Une trace CPU est mise en cache par session, avec modèle, code et limite comme clé. Un seul modèle réside dans le registre. Pour borner la mémoire, le calcul conserve les derniers tokens dans la limite du contexte et du curseur (64 par défaut, 512 maximum). Les vues interactives plafonnent à 96 tokens. La troncature est signalée et le contexte est recalculé à partir de cette fenêtre. Pour comparer exactement deux vues, conserver une même limite inférieure ou égale à 96.

Des hooks temporaires lisent les sorties des projections QKV dans chaque bloc et sont retirés dans un bloc finally. Les vecteurs sont séparés par tête. Le modèle à six couches expose ses poids natifs. Pour les deux autres, le module recalcule softmax(QKᵀ / √dₖ + masque causal) à partir de ces projections, avec les positions futures à −∞. Les résultats sont comparés aux méthodes de référence du registre. Les identifiants restent inchangés. Les espaces, tabulations et sauts de ligne sont rendus visibles, les sous-mots BPE utilisent id_to_token.

- **Head View** permet de filtrer les têtes et de survoler les liens entre positions.
- **Model View** présente une grille de 64, 36 ou 32 têtes selon le modèle.
- **Neuron View** est une adaptation locale. Pour deux positions, elle affiche les vecteurs Q et K, les termes du produit scalaire normalisé, le score avant masque et la probabilité après softmax. Elle n’utilise pas les classes Transformer spécialisées de BertViz.

## Intégration et sécurité

### Cause exacte du problème initial

Les scripts officiels de BertViz (`head_view` et `model_view`, version 1.4.1) appellent `require(['jquery', 'd3'], ...)` en attendant jQuery en premier argument et D3 en second. L’adaptateur initial ne résolvait qu’une seule dépendance (`d3` fourni par `mpld3`) en première position : le script BertViz recevait donc D3 à la place de jQuery et `undefined` à la place de D3, ce qui provoquait une erreur JavaScript silencieuse dans l’iframe, un sélecteur `Layer` vide dans Head View et une zone blanche dans Head View et Model View.

### Fonctionnement de l’intégration JavaScript locale

Dans `src/bertviz_visualization.py`, la fonction `official(trace, kind)` :

1. Charge localement jQuery (`3.5.1`, via le paquet `XStatic-jQuery==3.5.1.1`) et D3.js (`v5.7.0`, via `mpld3.urls.D3_LOCAL`), sans aucun fichier vendored copié manuellement dans le dépôt.
2. Exporte le HTML officiel de `head_view` ou `model_view` avec des jetons factices (`__TOKEN_i__`), `html_action='return'` et `prettify_tokens=False`, puis remplace les jetons après export par des littéraux JSON échappés.
3. Supprime les balises `<script src=...>` distantes (notamment `require.min.js`) et les appels `require.config(...)` vers des CDN.
4. Injecte `src/bertviz_guard.js`, qui fournit un adaptateur AMD synchrone (`window.requirejs` / `window.require`) résolvant strictement `["jquery", "d3"]` à partir de `window.jQuery` et `window.d3`.

Les documents interactifs sont isolés dans des iframes `sandbox="allow-scripts"` (sans `allow-same-origin`) avec une politique CSP stricte (`default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:`), empêchant toute requête réseau sortante.

### Mécanisme de secours (fallback local)

`src/bertviz_guard.js` encadre le rendu officiel :

- Il écoute `error` et `unhandledrejection`, surveille un délai maximal de 8 s et vérifie via `checkBertViz()` la présence réelle du SVG dans `#vis svg` ainsi que les dimensions attendues (`#layer option` et `.headAttention` pour Head View, `.attn_background` égal à `couches × têtes` pour Model View).
- En cas d’absence de dépendance, d’erreur JavaScript ou de SVG incomplet, `fallback(reason)` remplace le contenu par le document local autonome (`src/explorer.html`, rendu Canvas/DOM sans dépendance externe) et met à jour le bandeau `#bv-status` pour distinguer explicitement le secours local (`BertViz indisponible · ... · Visualisation locale personnalisée`) du rendu officiel (`BertViz · Jesse Vig`, `data-ready="head"|"model"`).
- Côté Python, si l’import ou l’export BertViz échoue, `viewer_html` bascule également vers `local_document`. La case **Forcer les vues locales sans BertViz** permet enfin de demander directement les vues locales.

## Fichiers

| Fichier | Rôle |
|---|---|
| app.py | Modifié. Onglets, contrôles, état Gradio et comparaison explicite |
| requirements.txt | Modifié. Gradio 6, BertViz 1.4.1, mpld3 et XStatic-jQuery 3.5.1.1 |
| src/studio.py | Nouveau. Composants HTML, libellés, fiches et graphique |
| src/studio.css | Nouveau. Thème, grilles et adaptation des colonnes |
| src/heatmap.py | Nouveau. Carte Matplotlib du code affiché |
| src/bertviz_visualization.py | Nouveau. Extraction, cache, export hors ligne et isolation |
| src/bertviz_guard.js | Nouveau. Adaptateur AMD local, contrôle SVG et basculement de secours |
| src/explorer.html | Nouveau. Vues locales interactives (Head, Model et Neuron Q/K) |
| tests/test_gradio_events.py | Modifié. Sessions Gradio et vues |
| tests/test_studio.py | Nouveau. Poids, paramètres, tokens, isolation et export sans CDN |
| tests/test_bertviz_browser.py | Nouveau. Tests Playwright Chrome (hors ligne, panne JS et parcours complet Studio) |
| INTEGRATION_BERTVIZ.md | Nouveau. Guide, diagnostic, validation et références |

## Validation complète (14 décembre 2026)

### Reproductibilité des dépendances

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Résultat observé : `No broken requirements found.`

### Suite complète Python + navigateur Chrome (Playwright)

```powershell
$env:NANOGPT_BROWSER = "chrome"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:OMP_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m pytest -v -rs
```

- **Résultat global** : **39 réussis, 0 échec, 0 ignoré** en **261,65 s (0:04:21)** sur CPU.
- **Tests Python (30/30)** :
  - `tests/test_studio.py` (5) : correspondance exacte des poids et tokens sur les trois modèles, masque causal, isolation `sandbox="allow-scripts"`, échappement HTML et absence de `require.min.js` dans les exports BertViz.
  - `tests/test_integration_models.py` (4), `tests/test_gradio_events.py` (1), `tests/test_candidate_analysis.py` (10), `tests/test_model_hooks.py` (2), `tests/test_tokenizer.py` (7).
- **Tests navigateur Chrome via Playwright (9/9)** dans `tests/test_bertviz_browser.py` :
  - `test_offline_render` (6/6 : Head View et Model View pour `nanoGPT BPE` 8×8=64 têtes, `nanoGPT Char-Level - 6 couches` 6×6=36 têtes et `nanoGPT Char-Level - 8 couches` 8×4=32 têtes) : rendu hors ligne sans requête HTTP sortante et sans erreur JS, vérification DOM des couches, têtes, tokens, survol, bascule de tête et clic miniature.
  - `test_javascript_failure` (2/2 : Head View et Model View) : injection d’une panne JS confirmant le basculement automatique vers le secours local Canvas et l’affichage du statut dédié.
  - `test_gradio` (1/1) : parcours complet de bout en bout dans `nanoGPT Studio` sur les trois modèles (changement de modèle sans rechargement complet de la page, suppression des vues obsolètes, génération réelle, Attention Heatmap et mise à jour de couche, Head View BertViz, Model View BertViz, Neuron View Q/K, case « Forcer les vues locales sans BertViz », et onglet « Comparaison des modèles »), avec 0 erreur JS (`pageerror`).

### Limitations restantes

- Les vérifications navigateur ont été exécutées sous **Google Chrome** en mode headless sur CPU ; **Microsoft Edge** et l’accélération **CUDA** n’ont pas été testés dans cette session.
- Les avertissements `Pandas4Warning` émis par `gradio/queueing.py` proviennent de la dépendance Gradio/Pandas et n’affectent pas le fonctionnement de l’application.

## Références et licences

- [BertViz, Jesse Vig](https://github.com/jessevig/bertviz) (v1.4.1), [licence Apache 2.0](https://github.com/jessevig/bertviz/blob/master/LICENSE). Dépendance externe, sans copie des sources dans le dépôt.
- [jQuery](https://jquery.com/) (v3.5.1, paquet `XStatic-jQuery==3.5.1.1`), licence MIT. Injecté localement au moment du rendu.
- [D3.js](https://d3js.org/) (v5.7.0, fourni par `mpld3`), Copyright 2018 Mike Bostock, licence BSD-3-Clause. Injecté localement au moment du rendu.
- Jesse Vig (2019). [A Multiscale Visualization of Attention in the Transformer Model](https://aclanthology.org/P19-3007/). ACL, System Demonstrations, p. 37–42. DOI 10.18653/v1/P19-3007.
