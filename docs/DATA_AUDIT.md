# Audit des données – 07/12/2026

## Verdict

**La base de connaissances n'est pas suffisante pour un projet publié.** Elle tient en 13 fiches
rédigées pour le projet (5 078 mots, 99 chunks), sans aucune source externe : les réponses de
CareMind citent donc des textes que nous avons écrits nous-mêmes. Les prestataires sont fictifs
et le jeu d'évaluation a été construit à partir de ces mêmes fiches. Les chiffres actuels
mesurent la capacité du système à retrouver un texte rédigé pour lui, pas à répondre à partir
de sources réelles.

## Inventaire

| Données | Volume | Origine | État |
|---|---|---|---|
| Fiches matières `data/materials/` | 13 fiches, 5 078 mots | Rédigées pour le projet | **Synthétique** : à remplacer |
| Symboles `data/care_symbols.json` | 34 symboles | Table de référence ISO 3758 | Gardée : données factuelles, à recouper avec GINETEX et la FTC |
| Chunks indexés | 99 (13 fiches + symboles) | Dérivés des fiches | Trop peu : 5 chunks = 5 % de la base, Hit@5 mécaniquement élevé |
| Prestataires `providers_seed.sql` | 25 dans 7 villes | Inventés (noms « Fictif », « Démo ») | **Synthétique** : à remplacer |
| Questions dev `eval/datasets/dev.jsonl` | 80, gelées | Rédigées à partir des fiches | Sources attendues (`material-*`) invalides si la base change |
| Questions test `test.draft.jsonl` | 40, brouillon | Idem | Non gelé : **à réécrire sur le nouveau corpus, puis geler** |
| Étiquettes `eval/labels/labels.jsonl` | 12 images | Générées par script | **Synthétique** (vision en pause) |
| Photos `eval/labels/real_photos.jsonl` | 11 images | Images web | Réelles mais droits d'auteur tiers : usage local seulement |
| Détecteur de symboles `data/label_symbols/` | 382 images, 56 classes | Roboflow (Public Domain et CC BY 4.0) | Réel. Le jeu source 1 annonce 3 251 images : vérifier pourquoi 382 seulement ont été gardées |

Secrets : `.env` et `api_key.txt` sont exclus de git et absents de l'historique.

## Ce qui a été ajouté

1. **`data/sources/registry.toml`** : 49 sources réelles, chacune avec éditeur, licence et
   matières. Les 13 matières sont couvertes.
   - Étiquetage : FTC (règle américaine sur les étiquettes d'entretien), DGCCRF, ministère de
     l'Économie, GINETEX, Wikipédia, guides C&A et Bosch.
   - Guides d'entretien : Woolmark, Canadian Wool Council, COS, Vince, Ariel (P&G), Levi's,
     Taylor Stitch, Free People, Reviewed, Arm & Hammer.
   - Taches : services de vulgarisation des universités de Géorgie (plusieurs dizaines de fiches, une par type de tache), du Texas et du
     Nouveau-Mexique.
   - Propriétés des fibres : Wikipédia en français (CC BY-SA), sections utiles seulement.
   - 6 URL sont marquées `verified = false` : elles suivent le schéma d'URL d'Ariel mais n'ont
     pas été vues en ligne.
2. **`scripts/collect_sources.py`** : collecte polie et traçable (robots.txt, délai, empreinte,
   manifeste), extraction en markdown lisible par l'ingestion.
3. **`scripts/collect_providers_osm.py`** : vrais pressings, retoucheurs et cordonniers des
   7 villes depuis OpenStreetMap (ODbL). Prix et délais laissés vides : jamais inventés.
4. **`KB_CORPUS`** (`synthetic` par défaut, `real`, `both`) : choisit le corpus indexé, sans
   casser les résultats existants tant que la migration n'est pas faite.
5. Tests hors réseau (`tests/test_collect_scripts.py`, 10 tests) ; ruff et mypy strict propres.

## Pourquoi la collecte n'a pas été lancée d'ici

L'environnement de travail de Claude n'a accès qu'aux dépôts de paquets (PyPI), pas aux sites
sources. La collecte doit tourner sur ta machine. Les étapes ci-dessous le font.

## Résultat de la première collecte (07/12/2026)

| Données | Avant | Après la collecte |
|---|---|---|
| Documents de la base | 13 fiches rédigées | 95 documents réels (84 en anglais, 12 en français) |
| Chunks | 99 | 1 177 (avant le nettoyage décrit ci-dessous) |
| Prestataires | 25 fictifs | 972 réels dans 5 villes ; Lille et Nantes en échec (Overpass surchargé, HTTP 502) |

Échecs traités dans le registre :
- 6 sources écartées parce que leur robots.txt refuse les robots (ministère de l'Économie, COS,
  Free People) et 2 pages disparues (HTTP 404). Elles restent dans le registre avec
  `enabled = false` et la raison, pour la traçabilité.
- 2 titres Wikipédia corrigés (cachemire, daim) et 2 pages Wikipédia vides à cause d'un défaut
  du filtre de sections (corrigé).
- Les fiches de taches de l'université de Géorgie contenaient surtout des consignes pour
  moquettes, sols et meubles : seule la partie « Apparel/Fabrics » est désormais gardée
  (105 000 → 13 000 mots).
- 15 sources ajoutées, dont 10 en français (C&A, Siemens, Comme un camion, Eric Bompard) pour
  réduire l'écart de langue avec les questions.

## Migration vers le corpus réel

| # | Étape | Qui |
|---|---|---|
| 1 | `uv run --with trafilatura --with pypdf python scripts/collect_sources.py`, puis relire `manifest.jsonl` : sources en échec, pages trop courtes | Yessine |
| 2 | `uv run python scripts/collect_providers_osm.py` | Yessine |
| 3 | Schéma `providers` : prix et délai nullables, colonnes `address`, `osm_id`, `source` ; chargeur du JSONL ; affichage « prix non communiqué » et mention « © contributeurs OpenStreetMap » | Claude Code |
| 4 | `KB_CORPUS=real`, réingestion, contrôle du nombre de chunks et des matières détectées | Claude Code |
| 5 | **Réannoter les 80 questions dev** : nouvelles sources attendues (`src-*`), réponses de référence tirées des vraies sources. Garder les identifiants de questions ; regeler avec un nouveau hash | Claude Code propose, Yessine valide |
| 6 | **Réécrire et geler les 40 questions test** sur le nouveau corpus, sans regarder les échecs du système | Claude Code propose, Yessine valide |
| 7 | Relancer R2 (B1 à B6) sur le nouveau corpus : les conclusions sur le lexical et le reranker peuvent changer avec des textes plus longs, plus variés et en anglais | Claude Code |
| 8 | Archiver les fiches rédigées dans `data/archive/materials_synthetic/` et le documenter dans `docs/DECISIONS.md` | Claude Code |

### Message pour Claude Code (après les étapes 1 et 2)

```
Lis CLAUDE.md, REFINEMENT_PLAN.md et docs/DATA_AUDIT.md. Les sources réelles sont collectées
dans data/sources/docs et les prestataires OSM dans data/providers/osm_providers.jsonl.
Fais les étapes 3 et 4 de la migration. Puis propose la réannotation de dev (étape 5) dans un
fichier séparé eval/datasets/dev.v2.draft.jsonl, sans toucher au dev gelé, et arrête-toi pour
validation. La vision reste en pause.
```

## Point d'attention

Le nouveau corpus est surtout en anglais, alors que la majorité des questions sont en français.
bge-m3 est multilingue, mais l'écart de langue doit être mesuré : comparer le Hit@5 des
questions françaises et anglaises après l'étape 7. Si les questions françaises décrochent,
ajouter des sources françaises (guides de fabricants français, pages DGCCRF) passe en priorité.

## Complétion des annotations de dev_v2 par pooling (07/12/2026)

Le premier benchmark sur le corpus réel donnait Hit@5 = 59,6 %. L'analyse des échecs a montré
que la plupart n'en étaient pas : le système renvoyait un passage qui répond à la question (par
exemple la fiche C&A « Comment laver la laine mérinos » pour « Comment laver mon pull en
mérinos ? ») mais que l'annotation initiale, limitée à une à trois sources souvent en anglais,
ne listait pas.

Méthode (pooling, comme dans les campagnes TREC) : les 5 premiers résultats de 5 systèmes
différents (dense bge-m3, BM25, hybride RRF, e5-large, reranker bge-reranker-v2-m3) ont été
réunis pour les 57 questions avec réponse, soit 538 passages. Chacun a été jugé sur son contenu,
sans regarder quel système l'avait trouvé : 48 passages qui répondent directement à la question
ont été ajoutés aux sources attendues
([`eval/annotation/dev_v2_pooled_qrels.json`](../eval/annotation/dev_v2_pooled_qrels.json)).
Questions, catégories et réponses de référence sont inchangées. dev_v2 a été regelé avec
`--force` (nouveau hash dans `eval/datasets/MANIFEST.json`).

Recalcul sur les runs existants : Hit@5 de la configuration retenue 59,6 % → 77,2 %,
nDCG@5 0,377 → 0,502. Les décisions ne changent pas (dense bge-m3, découpage par section ; le
reranker multilingue reste significativement moins bon). Le benchmark R2 est à relancer sur le
dev_v2 regelé pour des rapports à jour. test_v2 recevra le même traitement avant sa mesure
finale.
