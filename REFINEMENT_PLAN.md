# CareMind – Plan d'affinage avant publication (GitHub + LinkedIn)

> À placer à la racine du repo, à côté de CLAUDE.md. Lire CLAUDE.md d'abord : ses conventions restent valables.
> **La vision (read_label) est en pause** : ne pas y toucher, ne pas l'inclure dans les benchmarks, `VISION_ENABLED=false` reste en place.

## Objectif

Passer d'un prototype qui marche à un projet **publiable et défendable** :
1. une évaluation rigoureuse (jeu de test séparé, juge validé, intervalles de confiance) ;
2. un benchmark **traçable** des alternatives à chaque brique, avec métriques et courbes ;
3. une interface ergonomique ;
4. un repo prêt à être public.

Chaque décision du projet doit pouvoir se résumer ainsi : *« j'ai comparé A, B et C sur ces métriques, sur ce jeu, voici le run, j'ai choisi B pour telle raison »*.

## Règles générales

- **Avancer chantier par chantier (R1 → R6)** et s'arrêter à la fin de chacun pour validation.
- **Demander avant toute dépendance lourde** ou tout nouveau modèle à télécharger (liste en fin de document).
- **Jamais de réglage sur le jeu de test.** Toutes les comparaisons et tous les choix se font sur le jeu `dev`. Le jeu `test` ne sert qu'une fois, en fin de R3, pour mesurer la configuration finale.
- Chaque chantier se termine par : tests verts, ruff et mypy strict propres, commit clair.
- Les runs coûteux (LLM local) se lancent en arrière-plan avec le cache du juge, et peuvent reprendre après une interruption (veille du PC, erreurs 429).

---

## R1 – Rigueur de l'évaluation (prérequis à tout le reste)

### R1.1 Séparer dev et test
- Les 80 questions actuelles deviennent `eval/datasets/dev.jsonl`.
- Créer `eval/datasets/test.jsonl` : **40 nouvelles questions**, dont au moins 15 sans réponse dans la base (matières absentes, sujets voisins, pièges). Répartition des catégories proche de celle de dev.
- **Risque de fuite :** ces questions doivent être écrites à partir des fiches et des symboles, **sans regarder les échecs actuels du système**. Claude Code propose un brouillon, Yessine le relit et le corrige, puis on le gèle.
- Geler le jeu : écrire son hash SHA-256 dans `eval/datasets/MANIFEST.json`. `run_eval` refuse de tourner si le hash a changé.

### R1.2 Traçabilité des runs
Chaque exécution de `run_eval` crée un dossier `eval/runs/<date>_<variante>_<hash court>/` contenant :
- `manifest.json` : commit git, statut propre ou modifié, config complète et son hash, modèles et digests Ollama, hash du jeu, graine, date, machine ;
- `per_question.jsonl` : pour chaque question, les chunks récupérés et leurs scores, la réponse, les citations, la décision de refus, la route, les notes du juge, la latence par étape et les tokens ;
- `summary.json` : les métriques agrégées avec leurs intervalles de confiance.

`eval/runs/index.csv` liste tous les runs : un run = une ligne, retrouvable par son identifiant.

Pas de MLflow par défaut : les fichiers suffisent et restent lisibles sur GitHub. MLflow seulement si Yessine le demande.

### R1.3 Statistiques
- **Intervalle de confiance à 95 % par bootstrap** (1 000 rééchantillonnages) sur chaque métrique.
- **Comparaison appariée** entre deux variantes : bootstrap apparié sur la différence, ou test de McNemar pour les métriques binaires comme Hit@k. Une différence n'est déclarée « significative » que si l'intervalle de la différence exclut 0.
- **Variance du LLM** : 3 répétitions pour les variantes qui passent par le LLM, en rapportant la moyenne et l'écart-type.
- Toujours indiquer le **n** sur lequel repose chaque métrique.

### R1.4 Valider le juge
- Le script `eval/annotate.py`, en ligne de commande ou via une petite page Streamlit, présente 40 réponses tirées au hasard (graine fixe), stratifiées par catégorie. **Yessine** note chacune : fidèle oui/non, pertinente sur une échelle de 1 à 3, refus correct oui/non. Compter 1 à 2 heures.
- Calculer l'accord entre l'humain et le juge : pourcentage d'accord et **kappa de Cohen** par critère.
- Option : un second juge, Gemini via l'offre gratuite de Google AI Studio, pour mesurer l'accord entre juges.
- Le **juge doit toujours être un modèle différent du générateur** évalué. Le run échoue sinon.

### R1.5 Métriques à ajouter
- Retrieval : **MRR**, **nDCG@5**, **Recall@k** pour k de 1 à 10, en plus de Hit@k.
- Refus : **précision, rappel et F1 du refus**, plus le **taux de faux refus** sur les questions qui ont une réponse.
- Citations : taux de citations valides (numéro existant) et taux de réponses sans aucune citation.

**Livrable R1 :** les scripts, le jeu test gelé, l'outil d'annotation et un run de référence (baseline actuelle) sur dev, avec intervalles de confiance.

---

## R2 – Benchmark du retrieval (sans LLM, rapide)

Tous ces runs se font sur **dev**. Métriques : Hit@k (k = 1 à 10), MRR, nDCG@5, latence p50/p95, taille de l'index.

| # | Brique | Variantes à comparer | Remarque |
|---|---|---|---|
| B1 | Chunking | par section (actuel) · taille fixe 256 et 512 tokens avec chevauchement · récursif · parent-enfant (recherche sur petits chunks, renvoi de la section) | Réindexer pour chaque variante, garder une étiquette de variante en base |
| B2 | Embeddings | bge-m3 (actuel) · multilingual-e5-base · multilingual-e5-large · paraphrase-multilingual-MiniLM | Seulement les modèles disponibles via Ollama ou sentence-transformers, après accord |
| B3 | Lexical | tsvector actuel · **vrai BM25** (implémentation Python avec IDF, la base fait 99 chunks) | Les mêmes requêtes en FR et en EN |
| B4 | Fusion | dense seul · RRF avec k ∈ {10, 30, 60} · poids dense/lexical ∈ {0,5 ; 0,7 ; 0,9} | Grille → carte de chaleur |
| B5 | Reranking | aucun · bge-reranker-base (actuel, −21 pts) · **bge-reranker-v2-m3** (multilingue) | v2-m3 ≈ 2,3 Go : demander l'accord |
| B6 | Filtres | sans · avec filtres métadonnées · avec filtres + repli sans filtre si moins de N résultats | Mesurer aussi les erreurs de détection de matière |
| B7 | top-k final | 3 · 5 · 8 | L'effet sur la génération sera mesuré en R3 |

Ordre : B1 → B2 → B3 → B4 → B5 → B6. À chaque étape, garder la meilleure configuration selon la comparaison appariée. Une différence non significative fait garder **la plus simple**.

**Livrable R2 :** les runs, les figures F1 à F3 (voir R4) et une entrée par décision dans `docs/DECISIONS.md`.

---

## R3 – Benchmark de la génération, des refus et du routeur

### B8 – Questions sans réponse
Variantes :
1. aucune protection (prompt seul, l'actuel) ;
2. **seuil de similarité** : refuser si le meilleur score est sous le seuil t. Balayer t et tracer la courbe précision/rappel du refus, puis choisir t sur dev par le meilleur F1 avec un taux de faux refus ≤ 5 % ;
3. **filtre de couverture** : refuser si la matière détectée n'a pas de fiche ;
4. **champ structuré** `answerable: bool` dans la sortie du LLM ;
5. combinaison de 2 et 3.

Métriques : F1 du refus, taux de faux refus, faithfulness.

### B9 – LLM générateur
| Modèle | Type | Condition |
|---|---|---|
| qwen2.5:7b | local (actuel) | — |
| qwen3:8b ou équivalent récent ≤ 8B | local | Vérifier la disponibilité dans Ollama et la VRAM ; demander l'accord |
| llama3.1:8b ou gemma 3 de taille comparable | local | Idem |
| Llama 3.3 70B via Groq | API gratuite | Clé déjà disponible ; respecter les limites |
| Gemini Flash via Google AI Studio | API gratuite | Clé à créer par Yessine |

- Le juge reste gpt-oss-120b. Quand le générateur est sur Groq, vérifier qu'il diffère bien du juge.
- Métriques : faithfulness, answer relevancy, F1 du refus, validité des citations, latence p50/p95, tokens.
- Tracer le **front de Pareto qualité / latence** (figure F5).
- Ajouter les adaptateurs derrière `LLMClient`, sans toucher au reste du code.

### B10 – Routeur
Variantes : routeur LLM (actuel) · mots-clés seuls · **classifieur sur embeddings** (régression logistique sur bge-m3, entraînée sur un jeu de routage séparé, pas sur dev ni test).
Métriques : exactitude, F1 macro, matrice de confusion, latence. L'objectif est de supprimer un appel LLM si le classifieur égale le routeur LLM.

### B11 – Prompts
v2 (actuel) · v3 · v4 = v2 + champ `answerable`. Avec 3 répétitions.

### Mesure finale sur test
Une fois toutes les décisions prises sur dev : **un seul run de la configuration finale sur test**, avec intervalles de confiance. On le compare au run de référence de R1 sur test. Ce sont **ces** chiffres qui iront dans le README, le CV et LinkedIn.

**Livrable R3 :** les runs, les figures F4 à F8, les décisions documentées et le tableau final « avant / après » sur test.

---

## R4 – Figures (générées, jamais faites à la main)

`eval/make_figures.py` lit `eval/runs/` et produit des PNG dans `docs/figures/` (matplotlib, style sobre, palette accessible, axes et unités nommés, n et date du run en légende). Chaque figure se régénère en une commande.

| Figure | Contenu |
|---|---|
| F1 | Courbes **Hit@k pour k = 1 à 10**, une courbe par variante de retrieval |
| F2 | Barres MRR et nDCG@5 par variante, **avec barres d'erreur (IC 95 %)** |
| F3 | Carte de chaleur RRF (k × poids) → Hit@5 |
| F4 | **Balayage du seuil de refus** : précision, rappel et taux de faux refus selon t, avec le seuil choisi marqué |
| F5 | **Pareto** faithfulness (axe y) contre latence p50 (axe x), un point par LLM, avec IC |
| F6 | Matrices de confusion des routeurs |
| F7 | Distribution des latences par étape (boîtes à moustaches : retrieval, routeur, génération) |
| F8 | Accord humain/juge par critère (kappa) |

---

## R5 – Interface Streamlit ergonomique

Principes : **la réponse d'abord**, détails techniques à la demande, chaque état visible et compréhensible.

### Structure
- Trois onglets :
  1. **Assistant** : pour l'utilisateur final ;
  2. **Benchmark** : tableaux de résultats et figures F1 à F8 lus depuis `docs/figures/` et `eval/runs/`, la vitrine pour les recruteurs ;
  3. **À propos** : architecture, données (fiches rédigées, prestataires fictifs), limites.
- Un interrupteur **« Mode expert »** dans la barre latérale : quand il est désactivé, on masque la trace, les scores et la configuration.

### Onglet Assistant
- Une **saisie de type chat** (`st.chat_input`) avec historique dans la session, et des **exemples en puces** cliquables au-dessus quand l'historique est vide.
- La ville est un menu déroulant des 7 villes disponibles, ou « aucune ».
- **Progression visible** avec `st.status` : « Analyse de la question → Recherche → Rédaction », avec la durée de chaque étape.
- **Réponse** : texte avec citations [n] ; chaque source s'affiche en carte dépliable (titre, section, matière, extrait du chunk, score en mode expert).
- **Refus** : un style distinct (encadré d'information, pas d'erreur), qui explique pourquoi (« aucune fiche sur le mohair ») et propose des questions voisines couvertes.
- **Prestataires** : cartes (nom, service, ville, prix indicatif, délai) avec le badge « données fictives ».
- **Retour utilisateur** 👍 / 👎 avec un commentaire facultatif, enregistré dans `data/feedback.jsonl`. Il alimentera de futures annotations.
- **Erreurs** (Ollama arrêté, base injoignable) : message clair et action à faire, jamais de trace Python brute.
- **Zone photo : masquée** tant que la vision est en pause. Ne pas afficher « indisponible ».

### Forme
- Un thème cohérent dans `.streamlit/config.toml`, des contrastes lisibles, aucune information portée par la couleur seule.
- Libellés de l'interface en FR et EN (sélecteur), avec le français par défaut.
- Mise en page vérifiée sur un écran étroit.

### Tests
Un test AppTest par état : réponse citée, refus, prestataires, erreur du backend, mode expert actif ou non. La logique reste dans `caremind/demo.py`, l'interface ne fait qu'afficher.

**Livrable R5 :** l'interface, les tests, et 3 captures plus un GIF de 20 à 30 secondes dans `docs/media/` (à enregistrer par Yessine, Claude Code prépare le scénario).

---

## R6 – Préparation à la publication

- **README** dans cet ordre :
  1. titre et phrase d'accroche ;
  2. GIF ;
  3. le problème en 3 lignes ;
  4. schéma d'architecture ;
  5. **résultats sur test avec IC** ;
  6. **découvertes clés, résultats négatifs compris** (reranker, lexical) ;
  7. reproduire en 5 commandes ;
  8. structure du repo ;
  9. limites ;
  10. feuille de route (vision en pause, guides de marques) ;
  11. licence.
- `docs/DECISIONS.md` : une entrée par décision (contexte, options, preuve avec identifiant de run et figure, décision, conséquence).
- `docs/EXPERIMENTS.md` : comment relancer chaque benchmark.
- **CI GitHub Actions** : ruff, mypy et pytest, avec les appels LLM simulés et PostgreSQL en service. Pas d'Ollama en CI.
- `LICENSE` (MIT), `.env.example` à jour, contrôle qu'aucun secret ni fichier lourd n'est versionné (`.gitignore` pour les caches et les modèles).
- Un `Makefile` ou des tâches `uv` : `make up`, `make ingest`, `make eval`, `make figures`, `make demo`.
- Mentionner clairement que **les prestataires sont fictifs** et que les fiches sont rédigées pour le projet.

---

## Accords nécessaires avant de lancer

| Élément | Raison |
|---|---|
| bge-reranker-v2-m3 (~2,3 Go) | B5 |
| Nouveaux modèles Ollama (≤ 8B) | B9, selon la VRAM disponible |
| Modèles d'embeddings supplémentaires | B2 |
| matplotlib (et scipy si nécessaire) | Figures et tests statistiques |
| Clé Google AI Studio | B9 et second juge (optionnel) |
| Temps de Yessine | Relire et geler le jeu test (R1.1), annoter 40 réponses (R1.4), enregistrer le GIF (R5) |

## Premier message à envoyer à Claude Code

```
Lis CLAUDE.md puis REFINEMENT_PLAN.md. La vision est en pause, n'y touche pas.
Commence le chantier R1. Propose d'abord le plan des fichiers, puis un brouillon des
40 questions de test que je relirai avant gel. Arrête-toi à la fin de R1 pour validation.
```
