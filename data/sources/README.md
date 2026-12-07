# Sources réelles de la base de connaissances

Ce dossier remplace les 13 fiches matières de `data/materials/`, rédigées pour le projet
(contenu synthétique), par des pages publiées par des organismes identifiables.

## Contenu

| Fichier | Versionné | Rôle |
|---|---|---|
| `registry.toml` | oui | Liste des sources : URL, éditeur, licence, langue, matières, thème |
| `manifest.jsonl` | oui | Trace de chaque collecte : statut, code HTTP, décision robots.txt, empreinte SHA-256, date |
| `raw/` | non | Pages et PDF téléchargés, tels quels |
| `docs/` | non | Texte extrait en markdown, avec l'en-tête lu par l'ingestion |

## Collecter

Depuis la racine du dépôt, sur une machine qui a accès à Internet :

```bash
uv run python scripts/collect_sources.py --dry-run                         # vérifie le registre
uv run --with trafilatura --with pypdf python scripts/collect_sources.py   # collecte tout
uv run --with trafilatura --with pypdf python scripts/collect_sources.py --only ariel-wool --force
uv run --with trafilatura --with pypdf python scripts/collect_sources.py --force --prune  # tout refaire
```

`--prune` supprime les documents d'une source retirée ou désactivée (`enabled = false`).

Le script :
- lit `robots.txt` et **saute** toute page interdite, ou dont le `robots.txt` est illisible ;
- attend 2 secondes entre deux requêtes vers un même site ;
- écarte les extractions de moins de 400 caractères (bandeau cookies, page en JavaScript) ;
- retire les liens « modifier » et les sections Notes, Références, Voir aussi ;
- ne garde que l'introduction et les sections utiles quand `keep_sections` est défini.

Puis, pour indexer ce corpus à la place des fiches rédigées : `KB_CORPUS=real` dans `.env`,
puis `uv run python -m caremind.ingestion.run`.

## Licences

- **Republiables** (`redistribute = true`) : domaine public (FTC) et Wikipédia (CC BY-SA 4.0,
  attribution obligatoire, partage dans les mêmes conditions).
- **Tous droits réservés** : tout le reste. Ces pages sont indexées localement et citées par
  leur URL dans les réponses, mais leur texte n'est jamais republié. C'est pourquoi `raw/` et
  `docs/` sont exclus de git : le registre et le script suffisent à reconstruire le même corpus.
- Deux pages du ministère de l'Économie sont marquées `to-check` : leur licence de réutilisation
  reste à confirmer dans les mentions légales du site.

## Prestataires

`scripts/collect_providers_osm.py` remplace les 25 prestataires fictifs par de vrais commerces
issus d'OpenStreetMap (pressings, retoucheurs, cordonniers, artisans du cuir), écrits dans
`data/providers/osm_providers.jsonl`. Relancer une ville (`--cities Lille,Nantes`) ne
met à jour que cette ville ; Overpass surchargé est réessayé automatiquement. Données © contributeurs OpenStreetMap, licence ODbL 1.0.
OpenStreetMap ne donne ni prix ni délais : ces champs restent vides, ils ne sont pas inventés.
