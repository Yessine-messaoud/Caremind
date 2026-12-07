"""Re-annotation of the 80 dev questions on the real corpus (KB_CORPUS=real).

Each expected source is given as (doc_id, a short passage of the chunk that answers the
question); build_eval_v2.py resolves it to the exact (doc_id, section) key, so every
annotation is checkable against the text. A question whose answer is not in the real
corpus becomes `unanswerable` (should_refuse): the system must say it does not know.
Off-topic and care-label questions keep their v1 annotation (care-symbols is unchanged).
"""

S = "src-"
UNANSWERABLE = "unanswerable"

SPEC: dict[str, dict[str, object]] = {
    "care-001": {
        "sources": [
            (S + "woolmark-wash-wool-sweater", "Set your cycle to the wool setting"),
            (S + "woolmark-merino-socks", "Set washing machine to wool setting"),
        ],
        "answer": "Programme laine (ou programme délicat à l'eau froide), vêtement retourné, lessive laine douce ; à la main : eau tiède, trempage d'environ 10 minutes, puis rinçage.",
    },
    "care-002": {
        "sources": [
            (
                S + "armandhammer-fabric-guide",
                "Avoid chlorine bleach, fabric softener and hot water",
            )
        ],
        "answer": "Non : éviter l'assouplissant, comme l'eau de Javel et l'eau chaude, sur la laine (mérinos compris).",
    },
    "care-003": {
        "sources": [
            (S + "woolmark-merino-socks", "lukewarm water, approximately 30°C"),
            (S + "woolmark-wash-wool-sweater", "Fill a tub with clean, lukewarm water"),
        ],
        "answer": "À l'eau tiède, environ 30 °C, avec une lessive douce pour la laine ; rincer à l'eau tiède puis froide.",
    },
    "care-004": {
        "sources": [
            (S + "woolmark-care-for-wool", "carefully dried flat"),
            (S + "woolmark-wash-wool-sweater", "should be flat-dried in the shade"),
        ],
        "answer": "À plat, à l'ombre et à l'abri du soleil direct ; ne pas le suspendre.",
    },
    "care-005": {
        "sources": [
            (S + "woolmark-wash-wool-sweater", "should be flat-dried in the shade"),
            (S + "ariel-wool", "laying the garments flat"),
            (S + "vince-cashmere-care", "should never be hung"),
        ],
        "answer": "Un pull se déforme suspendu : le plier et le ranger à plat. Seuls les vêtements tissés (vestes, costumes) vont sur cintre.",
    },
    "care-006": {
        "sources": [
            (S + "ariel-wool", "cedar chests"),
            (S + "woolmark-care-for-wool", "food stains and body oils attract moths"),
            (S + "canda-laver-laine", "anneaux en bois de cèdre"),
        ],
        "answer": "Ranger les lainages propres (taches et sébum attirent les mites), dans des sacs ou boîtes hermétiques, avec du cèdre ou de la lavande ; l'antimite ne doit pas toucher le vêtement.",
    },
    "care-007": {
        "sources": [
            (S + "vince-cashmere-care", "Dry cleaning or hand washing"),
            (S + "canda-cachemire", "vêtements en cachemire peuvent être lavés en machine"),
        ],
        "answer": "À la main dans l'eau froide avec une lessive douce (ou au programme laine/délicat si l'étiquette le permet), sans tordre ; nettoyage à sec pour les taches ; séchage à plat.",
    },
    "care-008": {
        "sources": [(S + "vince-cashmere-care", "All cashmere sweaters are prone to pilling")],
        "answer": "Oui : tous les pulls en cachemire boulochent. Retirer les bouloches avec un peigne à cachemire.",
    },
    "care-009": {
        "sources": [
            (S + "armandhammer-fabric-guide", "Hand wash delicate silk items in cold water"),
            (S + "ariel-silk", "delicate-friendly"),
            (S + "canda-linge-delicat", "laver la soie à la température"),
        ],
        "answer": "À la main, à l'eau froide ou tiède, avec une lessive pour délicats, sans assouplissant ni javel ; en machine seulement si l'étiquette l'autorise, cycle délicat à froid.",
    },
    "care-010": {
        "sources": [(S + "uidaho-all-about-silk", "Press on the wrong side with a dry iron")],
        "answer": "Sur l'envers, fer sec, sans dépasser le réglage synthétique (au-delà de 171 °C la soie s'affaiblit et jaunit) ; humidifier si elle est totalement sèche.",
    },
    "care-011": {
        "sources": [
            (S + "armandhammer-fabric-guide", "Air dry but do not expose to direct sunlight"),
            (S + "uidaho-all-about-silk", "Sunlight will cause"),
        ],
        "answer": "Non : faire sécher la soie à l'air, hors du soleil direct, qui la fait jaunir et décolorer.",
    },
    "care-012": {
        "sources": [
            (S + "reviewed-fabric-guide", "wash white cottons in hot water"),
            (S + "armandhammer-fabric-guide", "cotton can be washed on any washer setting"),
        ],
        "answer": "Le coton blanc se lave généralement à l'eau chaude ; suivre la température indiquée sur l'étiquette.",
    },
    "care-013": {
        "sources": [
            (S + "armandhammer-fabric-guide", "shrink about 5% in hot water"),
            (S + "reviewed-fabric-guide", "Be careful not to over-dry cottons"),
            (S + "ariel-cotton", "make sure you don’t shrink the garment"),
        ],
        "answer": "Éviter l'eau chaude (le coton peut rétrécir d'environ 5 %) et le séchage excessif ; vérifier l'étiquette avant le sèche-linge.",
    },
    "care-014": {
        "sources": [
            (S + "ariel-cotton", "iron the item while it’s slightly damp"),
            ("care-symbols", "Fer avec trois points"),
        ],
        "answer": "À haute température (fer à trois points, 200 °C maximum), sur le vêtement légèrement humide ou avec la vapeur.",
    },
    "care-015": {
        "sources": [
            (S + "ariel-linen", "tumble dryer at cool temperatures"),
            (S + "armandhammer-fabric-guide", "Tumble dry low or line dry"),
        ],
        "answer": "Oui, à basse température, en le sortant encore légèrement humide pour qu'il ne devienne pas raide ; sinon séchage à l'air.",
    },
    "care-016": {
        "sources": [(S + "ariel-linen", "padded ironing board")],
        "answer": "Sur une planche rembourrée, en vaporisant de l'eau ou en repassant le lin encore légèrement humide.",
    },
    "care-017": {
        "unanswerable": "Aucune source réelle n'explique l'usure du lin le long des plis."
    },
    "care-018": {
        "sources": [
            (S + "levis-help-denim-care", "Raw denim is not preshrunk"),
            (S + "levis-help-denim-care", "every 10 wears"),
            (S + "levistrauss-definitive-denim-care", "Wash once every 10 wears"),
        ],
        "answer": "Le moins possible (environ tous les 10 ports) ; détacher localement ; pour un brut, à la main à l'eau froide avec un nettoyant doux, sans tordre, séchage à l'air.",
    },
    "care-019": {
        "sources": [
            (S + "levistrauss-definitive-denim-care", "Cold water keeps the color"),
            (S + "levis-help-denim-care", "Turn denim inside out and close all zippers"),
        ],
        "answer": "Retourné, fermetures fermées, à l'eau froide sur cycle doux avec une lessive douce ou pour couleurs sombres ; séchage à l'air, à l'envers et à l'ombre.",
    },
    "care-020": {
        "sources": [
            (S + "canda-guide-lavage", "jeans contenant de l’élasthanne"),
            (S + "levis-help-denim-care", "Avoid machine drying"),
        ],
        "answer": "La chaleur et un essorage brutal abîment l'élasthanne : éviter les températures élevées et le sèche-linge, sécher le jean à l'air.",
    },
    "care-021": {
        "sources": [
            (
                S + "taylorstitch-leather-jackets",
                "wiping down your leather jacket with the lukewarm water",
            ),
            (
                S + "taylorstitch-leather-jackets",
                "conditioning your leather jacket at least once every six months",
            ),
        ],
        "answer": "Essuyer à l'eau tiède, sécher aussitôt avec une microfibre, traiter les taches avec un savon pour cuir (pas d'ammoniaque ni de javel), puis nourrir le cuir tous les six mois.",
    },
    "care-022": {
        "unanswerable": "Aucune source réelle ne décrit le séchage d'une veste en cuir mouillée par la pluie."
    },
    "care-023": {
        "unanswerable": "Aucune source réelle ne traite du rangement du cuir en housse plastique."
    },
    "care-024": {
        "sources": [
            (
                S + "taylorstitch-leather-jackets",
                "suede brush, suede eraser, and some suede cleaner",
            ),
            (S + "commeuncamion-suede-nubuck", "absorbera instantanément un liquide graisseux"),
        ],
        "answer": "Le daim absorbe vite le gras : brosser, essayer la gomme à daim, puis un nettoyant pour daim testé sur une zone cachée ; pour une tache tenace, un spécialiste du cuir.",
    },
    "care-025": {
        "sources": [(S + "commeuncamion-suede-nubuck", "bombe d’imperméabilisant")],
        "answer": "C'est utile : le cuir suédé se tache plus vite qu'un cuir gras et l'eau est son ennemi principal, d'où l'intérêt d'un imperméabilisant.",
    },
    "care-026": {
        "unanswerable": "Aucune source réelle ne dit si une crème pour cuir convient au daim."
    },
    "care-027": {
        "sources": [
            (S + "armandhammer-fabric-guide", "add vinegar to the wash to soften and reduce")
        ],
        "answer": "Ajouter du vinaigre au lavage pour réduire les odeurs, prétraiter les taches et laver avec des couleurs proches.",
    },
    "care-028": {
        "sources": [
            (S + "armandhammer-fabric-guide", "shedding microfibers that do not biodegrade")
        ],
        "answer": "Limiter les frottements et la chaleur : le polaire (polyester) libère des microfibres non biodégradables dans les eaux usées.",
    },
    "care-029": {
        "sources": [
            (S + "reviewed-fabric-guide", "viscose rayon can shrink badly"),
            (S + "armandhammer-fabric-guide", "hand wash in cold water. Do not machine wash rayon"),
        ],
        "answer": "Au pressing ou à la main à l'eau froide ; en machine seulement si l'étiquette l'autorise (délicat, froid, filet) ; jamais de sèche-linge, séchage à l'air.",
    },
    "care-030": {
        "unanswerable": "Aucune source réelle n'explique comment récupérer une viscose rétrécie."
    },
    "care-031": {
        "sources": [
            (S + "armandhammer-fabric-guide", "Hand wash or low-spin cycle such as Delicates")
        ],
        "answer": "À la main ou au programme délicat à faible essorage, à l'eau froide, avec une lessive douce, vêtement retourné.",
    },
    "care-032": {"unanswerable": "Aucune source réelle ne traite des doudounes en duvet."},
    "care-033": {
        "unanswerable": "Aucune source réelle ne traite de l'entretien des maillots de bain."
    },
    "care-034": {
        "unanswerable": "Aucune source réelle n'explique la perte d'élasticité des leggings."
    },
    "care-035": {
        "sources": [
            (S + "woolmark-merino-socks", "Set washing machine to wool setting"),
            (S + "woolmark-wash-wool-sweater", "Set your cycle to the wool setting"),
        ],
        "answer": "Wool cycle (or a cold delicate cycle), inside out, with a mild wool detergent; by hand in lukewarm water, then dry flat.",
    },
    "care-036": {
        "sources": [
            (S + "vince-cashmere-care", "should never be hung"),
            (S + "canda-cachemire", "boîte de rangement hermétique"),
        ],
        "answer": "Clean, folded (never hung), in an airtight box away from light, with lavender, cedar or moth paper.",
    },
    "care-037": {
        "sources": [
            (S + "ariel-linen", "padded ironing board"),
            ("care-symbols", "Fer avec trois points"),
        ],
        "answer": "High heat (three-dot iron, up to 200 °C), on slightly damp linen or with water sprayed on it.",
    },
    "care-038": {
        "sources": [
            (S + "ariel-silk", "If the care label advises machine washing"),
            (S + "armandhammer-fabric-guide", "Hand wash delicate silk items in cold water"),
        ],
        "answer": "Only if the care label allows it, on a gentle cold cycle; otherwise hand wash in cold water with a mild detergent.",
    },
    "care-039": {"unanswerable": "No real source covers drying a leather jacket soaked by rain."},
    "care-040": {
        "sources": [
            (S + "armandhammer-fabric-guide", "add vinegar to the wash to soften and reduce")
        ],
        "answer": "Add vinegar to the wash to reduce odour, pre-treat stains and wash with similar colours.",
    },
    "damage-001": {
        "sources": [
            (S + "taylorstitch-leather-jackets", "drying out and even cracking"),
            (
                S + "taylorstitch-leather-jackets",
                "sending your suede or leather jacket to a leather specialist",
            ),
        ],
        "answer": "Nourrir régulièrement le cuir avec un conditionneur (il évite le dessèchement et les craquelures) ; pour des dégâts installés, confier la veste à un spécialiste du cuir.",
    },
    "damage-002": {
        "sources": [(S + "levistrauss-definitive-denim-care", "repair rips and tears")],
        "answer": "Un jean déchiré se répare facilement par une pièce ou une couture ; un retoucheur peut le faire.",
    },
    "damage-003": {
        "sources": [(S + "tamu-laundry-on-your-own", "Repair holes and replace buttons")],
        "answer": "Réparer les trous avant le lavage pour qu'ils ne s'agrandissent pas, soi-même ou chez un retoucheur ou pressing qui fait des réparations.",
    },
    "damage-004": {
        "sources": [
            (S + "canda-laver-laine", "récupérer la laine feutrée"),
            (S + "canda-laver-laine", "bain de vinaigre blanc"),
        ],
        "answer": "Si la déformation est légère : tremper 30 minutes dans de l'eau tiède avec un shampoing pour bébé ou un après-shampoing doux, puis remettre en forme ; un feutrage important est irréversible.",
    },
    "damage-005": {
        "unanswerable": "Aucune source réelle ne traite de la réparation des talons ; seuls des cordonniers peuvent être proposés."
    },
    "damage-006": {
        "unanswerable": "Aucune source réelle ne décrit la réparation d'une doudoune ; seuls des prestataires peuvent être proposés."
    },
    "damage-007": {"unanswerable": "Aucune source réelle ne traite des collants filés."},
    "damage-008": {
        "sources": [(S + "tamu-laundry-on-your-own", "replace zippers or buttons")],
        "answer": "Remplacer la fermeture soi-même ou la confier à un atelier de couture ou à un pressing qui fait des réparations (plus cher).",
    },
    "damage-009": {"unanswerable": "Aucune source réelle ne traite des maillots de bain détendus."},
    "damage-010": {"unanswerable": "Aucune source réelle ne traite des fils tirés sur la soie."},
    "damage-011": {"unanswerable": "Aucune source réelle ne traite des cols de chemise usés."},
    "damage-012": {
        "sources": [(S + "taylorstitch-leather-jackets", "Gently brush the entire jacket")],
        "answer": "Brosser le daim avec une brosse à daim, toujours dans le même sens, pour un aspect uniforme ; la gomme à daim pour les marques légères.",
    },
    "damage-013": {
        "sources": [(S + "levistrauss-definitive-denim-care", "repair rips and tears")],
        "answer": "Rips and tears in jeans are easily patched or sewn; a tailor can repair them.",
    },
    "damage-014": {
        "sources": [
            (S + "taylorstitch-leather-jackets", "drying out and even cracking"),
            (
                S + "taylorstitch-leather-jackets",
                "sending your suede or leather jacket to a leather specialist",
            ),
        ],
        "answer": "Condition the leather regularly to prevent drying and cracking; for established damage, take it to a leather specialist.",
    },
    "damage-015": {
        "sources": [(S + "tamu-laundry-on-your-own", "Repair holes and replace buttons")],
        "answer": "Repair the hole before washing so it does not grow, yourself or at a sewing service or dry cleaner that does repairs.",
    },
    "damage-016": {"unanswerable": "No real source covers mending a split seam on leggings."},
    "unans-002": {
        "category": "care",
        "should_refuse": False,
        "sources": [(S + "canda-linge-delicat", "entretien du mohair et de l’angora")],
        "answer": "Comme le cachemire : laver délicatement, puis sécher à l'horizontale sur une serviette après avoir remis le pull en forme.",
    },
    # New stain questions: the real corpus covers stains, the v1 set had none.
    "stain-001": {
        "sources": [
            (
                S + "uga-stain-removal-remove-stains-from-blood",
                "Rinse fresh stains in cold running water",
            ),
            (S + "canda-taches-odeurs", "reposer dans de l'eau froide pendant une demi-heure"),
        ],
        "answer": "Agir vite, à l'eau froide (la chaleur fixe le sang) : rincer à l'eau froide, frotter avec du savon ou de la lessive, ou laisser tremper 30 minutes dans l'eau froide, puis laver.",
    },
    "stain-002": {
        "sources": [
            (S + "canda-taches-odeurs", "rincer immédiatement la zone affectée à l'eau froide"),
            (
                S + "uga-stain-removal-remove-stains-from-alcoholic-beverages-beer-wine",
                "Sponge or rinse stain promptly in cool water",
            ),
        ],
        "answer": "Tamponner, rincer tout de suite à l'eau froide (ou eau gazeuse), prétraiter avec un détachant ou de la lessive, puis laver normalement ; le sel peut aussi aider.",
    },
    "stain-003": {
        "sources": [
            (S + "canda-taches-odeurs", "un sac en plastique et un congélateur"),
            (S + "uga-stain-removal-remove-stains-from-chewing-gum", "Apply ice to harden stain"),
        ],
        "answer": "Durcir le chewing-gum au froid (glaçon ou vêtement au congélateur dans un sac), le gratter, puis frotter les restes avec un chiffon imbibé d'alcool et laver.",
    },
    "stain-004": {
        "sources": [
            (
                S + "uga-stain-removal-remove-stains-from-antiperspirant-deodorant",
                "Never iron or apply heat",
            )
        ],
        "answer": "Non : ne jamais repasser ni chauffer une tache de déodorant, la réaction chimique avec la chaleur abîme la plupart des tissus.",
    },
    "stain-005": {
        "sources": [
            (
                S + "uga-stain-removal-remove-stains-from-iron-rust",
                "Do not use chlorine bleach on rust",
            )
        ],
        "answer": "Never use chlorine bleach (it sets rust). Sprinkle salt, squeeze lemon juice on it and dry in the sun, then rinse; test any rust remover on a hidden area first.",
    },
    "stain-006": {
        "sources": [(S + "nmsu-c502-clothing-stains", "Soak in cold water for about 30 minutes")],
        "answer": "Work from gentlest to strongest: soak 30 minutes in cold water, rub in liquid detergent and wait 30 minutes, rinse, wash with a fabric-safe bleach, then soak overnight in a pre-soak.",
    },
}
