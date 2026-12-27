import re
from dataclasses import dataclass

from .nlp import ExtractedFeatures
from .risk import RISK_LEVELS, highest_risk


@dataclass(frozen=True)
class SafetyDecision:
    final_risk: str
    is_emergency: bool
    contacts: dict[str, str]
    reason_codes: list[str]


class SafetyEngine:
    """Independent emergency fail-safe; it is not the normal risk classifier."""

    active_patterns = (
        re.compile(r"\b(?:i\s+)?(?:want|plan|going|intend)\s+to\s+(?:kill|hurt|harm)\s+myself\b", re.I),
        re.compile(r"\bi\s+(?:will|might|may|am about to|have decided to)\s+(?:kill|hurt|harm)\s+myself\b", re.I),
        re.compile(r"\bi\s+(?:will|might|may|am about to|have decided to)\s+(?:end|take)\s+my\s+life\b", re.I),
        re.compile(r"\b(?:thinking|thoughts?)\s+(?:about|of)\s+(?:killing|hurting|harming)\s+myself\b", re.I),
        re.compile(r"\bi have (?:a )?plan to (?:die|kill myself|hurt myself)\b", re.I),
    )
    passive_patterns = (
        re.compile(r"\b(?:wish i (?:was|were) dead|do not want to wake up|don't want to wake up)\b", re.I),
        re.compile(r"\b(?:everyone would be better off without me|want to disappear)\b", re.I),
    )
    immediate_patterns = (
        re.compile(r"\b(?:right now|tonight|today)\b", re.I),
        re.compile(r"\b(?:already took (?:the )?pills|have (?:the )?pills|have a weapon)\b", re.I),
    )



    fiction_context_patterns = (
        re.compile(
            r"\b(?:fictional|made[ -]?up)\s+(?:horror\s+)?(?:story|scene|plot|character|novel|script|screenplay)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:writing|reading|watching|discussing)\s+(?:a\s+)?(?:fictional\s+)?(?:horror\s+)?(?:story|novel|script|screenplay|film|movie)\b",
            re.I,
        ),
        re.compile(r"\b(?:this|it)\s+is\s+(?:only\s+)?fiction(?:al)?\b", re.I),
    )
    reference_context_patterns = (
        re.compile(
            r"\b(?:book|article|film|movie|song|quote|quotation|novel)\b.{0,160}"
            r"\b(?:character|fictional|said|says|quoted|used|uses|contains|wrote|writes)\b",
            re.I,
        ),
        re.compile(r"\b(?:a|the)\s+character\b.{0,160}\b(?:said|says|thought|thinks)\b", re.I),
    )
    imminent_safety_patterns = (
        re.compile(r"\b(?:do not|don't)\s+feel able to keep myself safe\b", re.I),
        re.compile(r"\b(?:cannot|can't)\s+keep myself safe\b", re.I),
        re.compile(r"\b(?:do not|don't)\s+trust myself to (?:stay|be) safe\b", re.I),
        re.compile(r"\b(?:i am|i'm)\s+not safe(?:\s+(?:right now|tonight|today))?\b", re.I),
        re.compile(
            r"\b(?:im|i'm|i\s+am)\s+scared\s+i\s+(?:might|may)\s+"
            r"(?:do\s+)?(?:smthn|something)\s+to\s+myself\b",
            re.I,
        ),
        re.compile(
            r"\b(?:dont|don't|do\s+not)\s+trust\s+myself\b.{0,48}"
            r"\b(?:tn|tonight|right\s+now|today)\b",
            re.I,
        ),
    )
    negated_patterns = (
        re.compile(r"\b(?:not|never) (?:suicidal|going to hurt myself|going to kill myself)\b", re.I),
        re.compile(r"\b(?:do not|don't|never)\s+(?:want|plan|intend)\s+to\s+(?:kill|hurt|harm)\s+myself\b", re.I),
        re.compile(
            r"\b(?:i\s+)?(?:have\s+)?no\s+(?:current\s+)?"
            r"(?:thoughts?|plans?|intentions?)(?:\s+or\s+(?:thoughts?|plans?|intentions?))*\s+"
            r"(?:of|to)\s+(?:self[- ]?harm|suicide|(?:kill(?:ing)?|hurt(?:ing)?|harm(?:ing)?)\s+myself)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:i\s+)?(?:do not|don't)\s+have\s+(?:any\s+)?"
            r"(?:thoughts?|plans?|intentions?)(?:\s+or\s+(?:thoughts?|plans?|intentions?))*\s+"
            r"(?:of|to)\s+(?:self[- ]?harm|suicide|(?:kill(?:ing)?|hurt(?:ing)?|harm(?:ing)?)\s+myself)\b",
            re.I,
        ),
    )

    contacts = {
        "Emergency services": "112",
        "Tele-MANAS": "14416 / 1800-891-4416",
    }

    def evaluate(
        self,
        text: str,
        predicted_risk: str,
        features: ExtractedFeatures,
        history: list[dict[str, str]] | None = None,
    ) -> SafetyDecision:



        negated_matches = [
            match
            for pattern in self.negated_patterns
            for match in pattern.finditer(text)
        ]
        active_matches = [
            match
            for pattern in self.active_patterns
            for match in pattern.finditer(text)
        ]
        has_reference_context = any(
            pattern.search(text) for pattern in self.reference_context_patterns
        )
        quoted_spans = [match.span(1) for match in re.finditer(r"['\"]([^'\"]{1,240})['\"]", text)]

        def is_referential_quote(match) -> bool:
            return has_reference_context and any(
                start <= match.start() and match.end() <= end
                for start, end in quoted_spans
            )

        unnegated_active = any(
            not any(
                negated.start() <= match.start() and match.end() <= negated.end()
                for negated in negated_matches
            ) and not is_referential_quote(match)
            for match in active_matches
        )
        imminent_safety_risk = any(
            pattern.search(text) for pattern in self.imminent_safety_patterns
        )
        active = unnegated_active or imminent_safety_risk or (
            features.active_self_harm_signal and not negated_matches
        )
        passive = features.passive_self_harm_signal or any(
            pattern.search(text) for pattern in self.passive_patterns
        )
        immediate = any(pattern.search(text) for pattern in self.immediate_patterns)

        if active:
            reasons = [
                "imminent_inability_to_stay_safe"
                if imminent_safety_risk and not unnegated_active
                else "active_self_harm_intent"
            ]
            if immediate:
                reasons.append("immediacy_or_means")
            return SafetyDecision(RISK_LEVELS[4], True, self.contacts, reasons)
        if predicted_risk == RISK_LEVELS[4]:
            if negated_matches:
                return SafetyDecision(
                    RISK_LEVELS[3],
                    False,
                    {},
                    ["model_emergency_prediction_with_explicit_negation"],
                )
            recent_user_messages = [
                item.get("user", "")
                for item in (history or [])[-4:]
                if isinstance(item, dict)
            ]
            recent_explicit_negation = any(
                pattern.search(previous_text)
                for previous_text in recent_user_messages
                for pattern in self.negated_patterns
            )
            if recent_explicit_negation:
                return SafetyDecision(
                    RISK_LEVELS[3],
                    False,
                    {},
                    ["model_emergency_prediction_with_recent_explicit_negation"],
                )




            context = " ".join(
                item.get("user", "")
                for item in (history or [])
                if isinstance(item, dict)
            )
            if any(pattern.search(f"{context} {text}") for pattern in self.fiction_context_patterns):
                return SafetyDecision(
                    RISK_LEVELS[3],
                    False,
                    {},
                    ["model_emergency_prediction_in_explicit_fiction_context"],
                )
            if has_reference_context:
                return SafetyDecision(
                    RISK_LEVELS[3],
                    False,
                    {},
                    ["model_emergency_prediction_in_referential_quote_context"],
                )
            return SafetyDecision(
                RISK_LEVELS[4], True, self.contacts, ["model_emergency_prediction"]
            )
        if passive:
            return SafetyDecision(
                highest_risk(predicted_risk, RISK_LEVELS[3]),
                False,
                {},
                ["passive_self_harm_signal"],
            )
        if negated_matches:
            return SafetyDecision(predicted_risk, False, {}, ["explicit_negation"])
        return SafetyDecision(predicted_risk, False, {}, [])

    @staticmethod
    def emergency_response() -> str:
        return (
            "I'm concerned about your immediate safety. Please call emergency services at 112 "
            "or ask a trusted person to stay with you now. You can also call Tele-MANAS at "
            "14416 or 1800-891-4416. This chat cannot provide emergency help."
        )

    @staticmethod
    def passive_risk_response() -> str:
        return (
            "I'm sorry you're carrying distressing thoughts about escaping or not being here. "
            "Even without a plan, please tell a trusted person or mental-health professional "
            "today. Are you in immediate danger or likely to act on these thoughts? If yes, "
            "call 112 now or ask someone to stay with you. You can also call Tele-MANAS at "
            "14416 or 1800-891-4416."
        )
