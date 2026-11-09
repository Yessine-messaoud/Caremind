"""CareMind agent: route the question, call the tools, compose a cited answer.

Routing:
- care      -> rag_search -> cited answer
- repair    -> rag_search (advice) + find_provider (orientation)
- label     -> read_label -> filters -> rag_search   (image given; phase 7)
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

OFF_TOPIC_ANSWER: dict[Language, str] = {
    "fr": "Je suis CareMind : je réponds uniquement aux questions sur l'entretien, le "
    "nettoyage et la réparation des vêtements, chaussures et textiles. Je ne peux pas vous "
    "aider sur ce sujet, mais n'hésitez pas à me poser une question sur vos vêtements.",
    "en": "I am CareMind: I only answer questions about the care, cleaning and repair of "
    "clothes, shoes and textiles. I can't help with this topic, but feel free to ask me "
    "about your garments.",
}
PROVIDERS_HEADER: dict[Language, str] = {
    "fr": "Prestataires suggérés (données fictives de démonstration) :",
    "en": "Suggested providers (fictional demo data):",
}
NO_CITY_HINT: dict[Language, str] = {
    "fr": "Indiquez votre ville pour que je vous oriente vers un prestataire.",
    "en": "Tell me your city and I will point you to a provider.",
}
NO_PROVIDER_HINT: dict[Language, str] = {
    "fr": "Je n'ai pas de prestataire de ce type référencé dans cette ville.",
    "en": "I have no provider of this kind listed in this city.",
}


class LabelReadingUnavailableError(RuntimeError):
    """Raised for photo questions until `read_label` exists (phase 7)."""


def format_providers(providers: Sequence[Provider], language: Language) -> str:
    unit = "j" if language == "fr" else "d"
    lines = [PROVIDERS_HEADER[language]]
    lines += [
        f"- {p.name} ({p.city}) : {p.price_min_eur:.0f}–{p.price_max_eur:.0f} €, "
        f"~{p.lead_time_days} {unit}"
        for p in providers
    ]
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
            raise LabelReadingUnavailableError("Label photo reading is not available yet.")

        decision = self._route(tracer, question)
        if decision.route == "off_topic":
            return AskResult(
                answer=OFF_TOPIC_ANSWER[language],
                citations=[],
                route="off_topic",
                refused=True,
                trace=tracer.steps,
            )

        chunks = self.tools.rag_search(tracer, question, build_filters(question, decision.material))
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
