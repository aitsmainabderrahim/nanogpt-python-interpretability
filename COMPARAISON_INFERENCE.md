# Comparaison de l’inférence sur parse_headers

## Ce qui a changé

Les trois adaptateurs utilisaient le même classement. L’ancien score additionnait le nombre de nœuds AST et 3,5 points par ligne, puis retirait 25 points par nom inconnu et, dans certains cas, 12 points pour une réponse triviale. Une longue réponse pouvait compenser un nom inconnu. Le collecteur de noms fusionnait toutes les portées et considérait self et cls comme toujours disponibles. Une expression isolée telle que lin est syntaxiquement valide.

La sélection commune dans src/selection.py suit désormais cet ordre, parmi les candidats qui passent l’analyse syntaxique et la compilation statique.

1. Minimiser le nombre de noms non résolus.
2. Minimiser le nombre d’incompatibilités de types probables.
3. Départager selon les opérations utiles et les avertissements, avec pénalité pour répétitions et expressions sans effet. La longueur brute ne rapporte plus de points.
4. À égalité, préférer une réponse sans réparation syntaxique.

Si tous les candidats présentent des anomalies, l’interface l’indique et affiche le meilleur disponible. Si aucun n’est analysable, elle indique que la sortie brute est non validée. L’amorce reste inchangée. Aucune fonction de référence n’est injectée.

src/candidate_analysis.py utilise les instructions compilées de Python pour distinguer les portées et repérer les noms globaux manquants. LOAD_FAST_CHECK sous Python 3.12 signale aussi des lectures locales potentiellement non initialisées. Aucun appel à exec ou eval. Les vérifications sur l’AST détectent par exemple append sur un dictionnaire, un booléen indexé ou des méthodes contradictoires. Une collection modifiée pendant son parcours ou un résultat de méthode ignoré donne un avertissement. Les noms des paramètres ne suffisent pas à déduire leurs types. Les importations dynamiques, les branches conditionnelles et les objets personnalisés limitent ces contrôles.

Le budget est un plafond. Tous les 16 tokens, src/registry.py peut arrêter le lot si chaque réponse a déjà atteint la déclaration suivante après un préfixe analysable. Les candidats individuels sont coupés à cette frontière lors du classement. Sinon, le budget reste la condition d’arrêt. La réparation tente de rééquilibrer les délimiteurs en respectant les chaînes, puis de normaliser l’indentation du suffixe et de retirer les dernières lignes incomplètes. Une ligne finale réduite à un identifiant peut être écartée quand il reste une complétion valide. Un identifiant coupé dans une expression plus large peut encore échapper à cette règle. Les doublons terminaux de break ou continue sont retirés. Aucun pass n’est inventé.

## Protocole

```python
def parse_headers(lines):
    headers = {}
    for line in lines:
```

CPU, quatre threads, graine PyTorch fixée après chargement du modèle à 42, 123 puis 2026. Amorce terminée par un saut de ligne. Les tirages initiaux ont été conservés pour rejouer le nouveau classement sur exactement les mêmes textes. Une seconde série explore des températures et Top-K plus bas. Les chiffres mesurent la sélection et la réparation à tirages constants, pas le gain de temps de l’arrêt anticipé.

| Modèle | Profil automatique T / K / N / budget | Variante explorée | Candidats analysables après réparation, profil initial | Dont noms inconnus |
|---|---|---|---:|---:|
| BPE | 0,50 / 18 / 8 / 75 | 0,44 / 12 / 8 / 75 | 16/24 | 7 |
| Optimal | 0,64 / 9 / 6 / 150 | 0,54 / 7 / 6 / 150 | 16/18 | 4 |
| Agbiaa | 0,72 / 12 / 6 / 160 | 0,60 / 8 / 6 / 160 | 17/18 | 7 |

Les profils courts et longs sont conservés. Le seuil reste fixé à trois lignes non vides. La variante ne montre aucun avantage net sur ces trois graines.

## Résultats sur les sorties retenues

| Mesure | Initial | Nouveau classement | Nouveau classement et réglages abaissés |
|---|---:|---:|---:|
| Syntaxe valide | 9/9 | 9/9 | 9/9 |
| Au moins un nom inconnu | 0/9 | 0/9 | 0/9 |
| Incompatibilité probable signalée | 4/9 | 1/9 | 1/9 |
| Au moins un avertissement secondaire | 9/9 | 9/9 | 9/9 |
| Affectation à headers[...] et return headers | 0/9 | 0/9 | 0/9 |

Les incompatibilités signalées passent de 2 à 0 pour BPE, restent à 0 pour Optimal et passent de 2 à 1 pour Agbiaa. Ce sont des critères du sélecteur lui-même. Ils ne constituent pas une évaluation indépendante de la justesse. Le dernier indicateur est un contrôle structurel séparé, propre au benchmark, qui peut manquer d’autres façons légitimes de construire le résultat. Aucune sortie ne fournit ici une implémentation convaincante de la fonction. Certaines réponses sont plus courtes et ignorent le dictionnaire. Un nom inconnu absent des neuf gagnants initiaux ne permet pas de conclure à une baisse empirique des noms inconnus. Le cas lin est couvert par des tests ciblés.

## Rejouer les contrôles

Depuis la racine, avec le virtualenv activé, lancer

```powershell
$env:OMP_NUM_THREADS = "4"
python -m pytest -q
python -m tests.compare_selection
```

Le second script relit les 18 lots locaux de results/metrics/nano_eval, exclus de Git. Le fichier comparison.txt du même dossier détaille les sorties et alertes avant et après. Ces données ne sont jamais lues par l’application. Les tests de tests/test_candidate_analysis.py vérifient notamment la priorité des noms résolus, la portée, les erreurs de types, la conservation de l’amorce et le traitement de la dernière ligne.
