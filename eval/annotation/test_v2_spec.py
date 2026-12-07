"""Annotation of the 40 test questions written on the real corpus (see dev_v2_spec.py).

The questions were written from the collected sources before any run of the system on the
real corpus, so their choice owes nothing to its failures.
"""

S = "src-"

SPEC: dict[str, dict[str, object]] = {
    "t2-care-001": {
        "sources": [(S + "woolmark-care-for-wool", "can safely be dried in a tumble dryer")],
        "answer": "Seulement si l'étiquette l'autorise (« tumble dry ») : à basse température ou au programme laine/délicat ; sinon séchage à plat.",
    },
    "t2-care-002": {
        "sources": [(S + "canda-laver-laine", "rasoir à peluches ou d’un peigne")],
        "answer": "Les retirer délicatement avec un rasoir à peluches ou un peigne.",
    },
    "t2-care-003": {
        "sources": [(S + "levis-help-denim-care", "Avoid machine drying")],
        "answer": "À l'air, suspendu ou à plat, à l'envers et à l'ombre ; éviter le sèche-linge, qui fait rétrécir et décolorer.",
    },
    "t2-care-004": {
        "sources": [(S + "armandhammer-fabric-guide", "Permanent Press")],
        "answer": "Oui, au programme « repassage facile » ou à basse température.",
    },
    "t2-care-005": {
        "sources": [(S + "ariel-polyester", "High temperatures can cause polyester to melt")],
        "answer": "Seulement si nécessaire, à basse température : une chaleur élevée peut faire fondre le polyester.",
    },
    "t2-care-006": {
        "sources": [(S + "ariel-nylon", "nylon does not shrink in the dryer")],
        "answer": "Non, le nylon ne rétrécit pas au sèche-linge ; utiliser une basse température si l'étiquette l'autorise.",
    },
    "t2-care-007": {
        "sources": [(S + "ariel-elastane", "best to avoid ironing")],
        "answer": "Mieux vaut éviter ; si l'étiquette l'autorise, au réglage le plus bas du fer.",
    },
    "t2-care-008": {
        "sources": [(S + "ariel-elastane", "Fold your elastane based garments instead of hanging")],
        "answer": "Le plier : un cintre peut le déformer aux épaules.",
    },
    "t2-care-009": {
        "sources": [(S + "ariel-silk", "Dip a cotton swab")],
        "answer": "Tamponner une couture cachée avec un coton imbibé d'eau et de lessive douce : si la couleur dégorge, le faire nettoyer à sec.",
    },
    "t2-care-010": {
        "sources": [(S + "canda-cachemire", "au moins quatre fois avant de le laver")],
        "answer": "Au moins quatre fois, en le laissant reposer 24 heures entre deux ports.",
    },
    "t2-care-011": {
        "sources": [(S + "vince-cashmere-care", "a steamer is safe")],
        "answer": "Use a steamer held a few inches from the sweater, without pressing the head on it.",
    },
    "t2-care-012": {
        "sources": [(S + "taylorstitch-leather-jackets", "at least once every six months")],
        "answer": "At least once every six months, with a quality leather conditioner and a clean microfiber cloth.",
    },
    "t2-care-013": {
        "sources": [(S + "reviewed-fabric-guide", "advises against overcrowding linen")],
        "answer": "Linen absorbs more water than other fibres: use cold water and leave it room in the drum.",
    },
    "t2-care-014": {
        "sources": [
            (S + "armandhammer-fabric-guide", "hand wash in cold water. Do not machine wash rayon")
        ],
        "answer": "Cold water: hand wash, or a cold delicate cycle in a mesh bag only if the label allows it.",
    },
    "t2-care-015": {
        "sources": [(S + "canda-taches-odeurs", "le linge n’était pas vraiment sec")],
        "answer": "Le linge a été rangé encore humide ou la machine sent elle-même le moisi : attendre qu'il soit bien sec et nettoyer régulièrement la machine, joints compris.",
    },
    "t2-care-016": {
        "sources": [(S + "canda-taches-odeurs", "suspendus à l'air frais")],
        "answer": "Le suspendre à l'air frais, idéalement une nuit, ou le mettre au congélateur : le froid détruit les bactéries responsables de l'odeur.",
    },
    "t2-stain-001": {
        "sources": [
            (
                S + "uga-stain-removal-remove-stains-from-coffee-tea",
                "Sponge or rinse stain promptly in cool water",
            )
        ],
        "answer": "Rincer vite à l'eau froide, prétraiter avec une lessive aux enzymes, puis laver avec un agent de blanchiment adapté au tissu ; sinon tremper 15 minutes dans eau tiède, liquide vaisselle et vinaigre blanc.",
    },
    "t2-stain-002": {
        "sources": [
            (S + "uga-stain-removal-remove-stains-from-candle-wax-paraffin", "Scrape excess wax")
        ],
        "answer": "Gratter l'excès, placer la tache entre des essuie-tout blancs et repasser au fer chaud sur l'envers en changeant le papier, puis traiter le reste et laver.",
    },
    "t2-stain-003": {
        "sources": [
            (S + "canda-taches-odeurs", "dentifrice contenant du menthol"),
            (
                S + "uga-stain-removal-remove-stains-from-grass-flowers",
                "Treat stain with a commercial pre-wash",
            ),
        ],
        "answer": "Sur tissu clair : brosser avec un dentifrice au menthol blanchissant, laisser sécher une heure et rincer à l'eau tiède ; sinon détachant avant lavage puis lavage avec un agent de blanchiment adapté.",
    },
    "t2-stain-004": {
        "sources": [(S + "canda-taches-odeurs", "Tapotez la surface du tissu avec un torchon")],
        "answer": "Agir vite : tamponner pour absorber le maximum, puis traiter avec du détergent dilué avant lavage ; une vieille tache de gras demande un nettoyage à sec.",
    },
    "t2-stain-005": {
        "sources": [
            (
                S
                + "uga-stain-removal-remove-stains-from-ink-ballpoint-felt-tip-india-mimeo-stamp-pad",
                "1 tablespoon ammonia for 30 minutes",
            )
        ],
        "answer": "Soak 30 minutes in warm water with dish detergent and ammonia, rinse, soak one hour in water with white vinegar, rinse, then dab with alcohol and use a fabric-safe bleach.",
    },
    "t2-stain-006": {
        "sources": [
            (
                S + "uga-stain-removal-remove-stains-from-perspiration",
                "Soak in warm water and sodium perborate bleach",
            )
        ],
        "answer": "Soak 15 to 30 minutes in warm water with an oxygen (sodium perborate) bleach, then wash in the hottest water safe for the shirt; ammonia on fresh stains or vinegar on old ones can restore the colour.",
    },
    "t2-stain-007": {
        "sources": [
            (
                S + "uga-stain-removal-remove-stains-from-mildew-mold",
                "Brush off mildew out of doors",
            )
        ],
        "answer": "Brosser la moisissure dehors, appliquer de la lessive et laver ; si la tache reste, tremper 10 à 15 minutes dans une solution d'eau de Javel (si le tissu le permet) ou utiliser sel et citron puis sécher au soleil.",
    },
    "t2-stain-008": {
        "sources": [
            (
                S
                + "uga-stain-removal-remove-stains-from-ketchup-tomato-tomato-based-sauces-juices",
                "Apply a commercial pre-wash spot and stain remover",
            )
        ],
        "answer": "Appliquer un détachant avant lavage, puis laver avec une lessive liquide puissante.",
    },
    "t2-label-001": {
        "sources": [("care-symbols", "Bassine barrée")],
        "answer": "Ne pas laver à l'eau, ni en machine ni à la main : en général nettoyage à sec uniquement.",
    },
    "t2-label-002": {
        "sources": [("care-symbols", "Carré avec cercle barré")],
        "answer": "Sèche-linge interdit.",
    },
    "t2-label-003": {
        "sources": [("care-symbols", "Cercle avec la lettre F")],
        "answer": "Nettoyage à sec professionnel uniquement avec des solvants hydrocarbures (procédé plus doux).",
    },
    "t2-label-004": {
        "sources": [("care-symbols", "Fer avec un point")],
        "answer": "Iron at low temperature, 110 °C maximum (silk, nylon, acrylic); steam can cause damage.",
    },
    "t2-label-005": {
        "sources": [("care-symbols", "Carré avec trois traits verticaux")],
        "answer": "Drip dry: hang to dry without wringing or spinning.",
    },
    "t2-damage-001": {
        "sources": [(S + "tamu-laundry-on-your-own", "replace zippers or buttons")],
        "answer": "Remplacer la fermeture soi-même ou la confier à un atelier de couture ou un pressing qui fait des retouches.",
    },
    "t2-damage-002": {
        "sources": [(S + "canda-laver-laine", "récupérer la laine feutrée")],
        "answer": "Si la forme a peu changé : tremper 30 minutes dans de l'eau tiède avec un shampoing pour bébé ou un après-shampoing doux, puis remettre en forme ; un feutrage fort est irréversible.",
    },
    "t2-damage-003": {
        "sources": [
            (S + "taylorstitch-leather-jackets", "drying out and even cracking"),
            (
                S + "taylorstitch-leather-jackets",
                "sending your suede or leather jacket to a leather specialist",
            ),
        ],
        "answer": "Condition the leather regularly to stop it drying and cracking; take damaged areas to a leather specialist.",
    },
    "t2-damage-004": {
        "sources": [(S + "levistrauss-definitive-denim-care", "repair rips and tears")],
        "answer": "Un trou de jean se répare facilement par une pièce ou une couture, chez un retoucheur.",
    },
    "t2-damage-005": {
        "unanswerable": "Aucune source réelle ne traite des semelles décollées ; seuls des cordonniers peuvent être proposés."
    },
    "t2-damage-006": {
        "sources": [(S + "tamu-laundry-on-your-own", "Repair holes and replace buttons")],
        "answer": "Recoudre le bouton avant le prochain lavage, soi-même ou dans un atelier de couture ou un pressing qui fait des réparations.",
    },
    "t2-unans-001": {"unanswerable": "Aucune source réelle ne traite du lyocell (Tencel)."},
    "t2-unans-002": {"unanswerable": "Aucune source réelle ne traite des kimonos anciens."},
    "t2-unans-003": {"unanswerable": "No real source covers canvas sneakers."},
}
