"""CareMind agent: route the question, call the tools, compose a cited answer.

Routing:
- care      -> rag_search -> cited answer
- repair    -> rag_search (advice) + find_provider (orientation)
- label     -> read_label -> filters -> rag_search -> answer citing the label itself
              (when a photo is given; the router is not called)
- off_topic -> polite refusal recalling the scope, no tool call
"""

from collections.abc import Sequence

from caremind.agent.models import Provider, RouteDecision
from caremind.agent.router import Router
from caremind.agent.tools import ToolBox, build_filters
from caremind.config import Settings
from caremind.generation.llm import LLMClient
from caremind.observability import Tracer
from caremind.pipeline import AskResult, generate_step
from caremind.text import Language, detect_language
from caremind.vision.labels import label_chunk, label_filters, label_query, merge_filters

OFF_TOPIC_ANSWER: dict[Language, str] = {
    "fr": "Je suis CareMind : je réponds uniquement aux questions sur l'entretien, le "
    "nettoyage et la réparation des vêtements, chaussures et textiles. Je ne peux pas vous "
    "aider sur ce sujet, mais n'hésitez pas à me poser une question sur vos vêtements.",
    "en": "I am CareMind: I only answer questions about the care, cleaning and repair of "
    "clothes, shoes and textiles. I can't help with this topic, but feel free to ask me "
    "about your garments.",
}
PROVIDERS_HEADER: dict[Language, str] = {
    "fr": "Prestataires suggérés :",
    "en": "Suggested providers:",
}
PROVIDERS_NOTE: dict[tuple[bool, Language], str] = {
    (True, "fr"): "(données fictives de démonstration)",
    (True, "en"): "(fictional demo data)",
    (False, "fr"): "(source : © contributeurs OpenStreetMap ; tarifs et délais non communiqués)",
    (False, "en"): "(source: © OpenStreetMap contributors; prices and lead times not listed)",
}
NO_CITY_HINT: dict[Language, str] = {
    "fr": "Indiquez votre ville pour que je vous oriente vers un prestataire.",
    "en": "Tell me your city and I will point you to a provider.",
}
NO_PROVIDER_HINT: dict[Language, str] = {
    "fr": "Je n'ai pas de prestataire de ce type référencé dans cette ville.",
    "en": "I have no provider of this kind listed in this city.",
}


UNREADABLE_LABEL: dict[Language, str] = {
    "fr": "Je n'ai pas réussi à lire la composition ni les symboles de cette étiquette. "
    "Essayez une photo plus nette, bien éclairée et prise de face.",
    "en": "I could not read the composition or the symbols on this label. Try a sharper, "
    "well-lit photo taken straight on.",
}


LABEL_SERVICE_UNAVAILABLE = (
    "Label photo reading is temporarily unavailable. "
    "La lecture des photos d'étiquettes est momentanément indisponible."
)


class LabelReadingUnavailableError(RuntimeError):
    """Raised for photo questions when no label reader (vision model) is configured."""


def format_provider(p: Provider, language: Language) -> str:
    facts: list[str] = []
    if p.has_price:
        facts.append(f"{p.price_min_eur:.0f}–{p.price_max_eur:.0f} €")
    if p.lead_time_days is not None:
        facts.append(f"~{p.lead_time_days} {'j' if language == 'fr' else 'd'}")
    if p.address:
        facts.append(p.address)
    line = f"- {p.name} ({p.city})"
    return f"{line} : {', '.join(facts)}" if facts else line


def format_providers(providers: Sequence[Provider], language: Language) -> str:
    lines = [PROVIDERS_HEADER[language]]
    lines += [format_provider(p, language) for p in providers]
    for fictional in sorted({p.is_fictional for p in providers}, reverse=True):
        lines.append(PROVIDERS_NOTE[(fictional, language)])
    return "\n".join(lines)


class CareAgent:
    def __init__(self, router: Router, tools: ToolBox, llm: LLMClient, settings: Settings) -> None:
        self.router = router
        self.tools = tools
        self.llm = llm
        self.settings = settings

    def _route(self, tracer: Tracer, question: str) -> RouteDecision:
        with tracer.step("route") as step:
            decision = self.router.route(question)
            response = self.router.last_response
            if response is not None:
                step.input_tokens = response.input_tokens
                step.output_tokens = response.output_tokens
            step.details.update(decision.model_dump())
        return decision

    def ask(self, question: str, city: str | None = None, image: str | None = None) -> AskResult:
        tracer = Tracer()
        language = detect_language(question)
        if image is not None:
            return self._ask_label(tracer, question, image, language)

        decision = self._route(tracer, question)
        if decision.route == "off_topic":
            return AskResult(
                answer=OFF_TOPIC_ANSWER[language],
                citations=[],
                route="off_topic",
                refused=True,
                trace=tracer.steps,
            )

        chunks = self.tools.rag_search(tracer, question, build_filters(question))
        generated = generate_step(tracer, self.llm, question, chunks, self.settings)
        answer = generated.answer
        providers: list[Provider] = []

        if decision.route == "repair" and decision.service_type is not None:
            target_city = city or decision.city
            if target_city:
                providers = self.tools.find_provider(
                    tracer, decision.service_type, target_city, decision.material
                )
                extra = (
                    format_providers(providers, language)
                    if providers
                    else (NO_PROVIDER_HINT[language])
                )
            else:
                extra = NO_CITY_HINT[language]
            answer = f"{answer}\n\n{extra}"

        return AskResult(
            answer=answer,
            citations=generated.citations,
            providers=[p.model_dump(mode="json") for p in providers],
            route=decision.route,
            refused=generated.refused,
            trace=tracer.steps,
        )

    def _ask_label(
        self, tracer: Tracer, question: str, image: str, language: Language
    ) -> AskResult:
        """read_label -> filters -> rag_search; the reading itself is cited as source [1]."""
        if self.tools.label_reader is None:
            raise LabelReadingUnavailableError(LABEL_SERVICE_UNAVAILABLE)
        reading = self.tools.read_label(tracer, image)
        use_symbols = self.settings.vision_use_symbols
        if reading.is_empty or not (reading.composition or use_symbols):
            return AskResult(
                answer=UNREADABLE_LABEL[language],
                citations=[],
                route="label",
                refused=True,
                trace=tracer.steps,
            )
        filters = merge_filters(build_filters(question), label_filters(reading))
        chunks = self.tools.rag_search(tracer, label_query(question, reading, language), filters)
        label = label_chunk(
            reading, self.tools.label_reader.symbols, language, include_symbols=use_symbols
        )
        generated = generate_step(tracer, self.llm, question, [label, *chunks], self.settings)
        return AskResult(
            answer=generated.answer,
            citations=generated.citations,
            route="label",
            refused=generated.refused,
            trace=tracer.steps,
        )
