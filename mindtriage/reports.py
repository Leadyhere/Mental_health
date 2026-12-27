from datetime import datetime, timezone
import re


class ReportBuilder:
    unsafe_indicator = re.compile(
        r"\b(?:suicid\w*|dead|die|kill\w*|hurt\w*|harm\w*)\b",
        re.I,
    )

    @classmethod
    def _display_indicator(cls, value, field: str):
        if not isinstance(value, str):
            return value
        cleaned = " ".join(value.split()).strip(" ,.;:|-")
        if not cleaned or "|" in value or cls.unsafe_indicator.search(cleaned):
            return None
        if field in {"coping", "support"} and len(re.findall(r"\b\w+\b", cleaned)) < 2:
            return None
        return cleaned

    @staticmethod
    def _excerpt(text: str, limit: int = 240) -> str:
        cleaned = " ".join(text.split())
        return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"

    def build(self, session: dict) -> tuple[str, dict[str, object]]:
        slots = session["filled_slots"]
        risk = session["highest_risk_level"]
        concerns = {
            "trigger": self._display_indicator(slots.get("trigger"), "trigger"),
            "duration": self._display_indicator(slots.get("duration"), "duration"),
            "impact": self._display_indicator(slots.get("impact"), "impact"),
            "emotions": slots.get("emotions", []),
            "coping": self._display_indicator(slots.get("coping"), "coping"),
            "support": self._display_indicator(slots.get("support"), "support"),
        }
        excerpts = [
            self._excerpt(turn["user"])
            for turn in session.get("chat_history", [])
            if turn.get("user")
        ]
        lines = [
            "MINDTRIAGE CONVERSATION SUMMARY",
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            f"Highest observed risk category: {risk}",
            "",
            "This is a non-diagnostic conversation summary, not a medical assessment.",
            "Automatically extracted details may be incomplete; review them before sharing.",
            "",
            "User-described conversation points (redacted excerpts):",
        ]
        if excerpts:
            lines.extend(
                f"- Turn {index}: {excerpt}"
                for index, excerpt in enumerate(excerpts, start=1)
            )
        else:
            lines.append("- No conversation entries recorded.")
        lines.extend([
            "",
            "Automatically extracted indicators:",
            f"- Main area: {concerns['trigger'] or 'Not specified'}",
            f"- Duration: {concerns['duration'] or 'Not specified'}",
            f"- Daily impact: {concerns['impact'] or 'Not specified'}",
            f"- Emotions: {', '.join(concerns['emotions']) or 'Not specified'}",
            f"- Coping: {concerns['coping'] or 'Not specified'}",
            f"- Support: {concerns['support'] or 'Not specified'}",
            "",
            "Suggested next step:",
        ])
        if "Level 5" in risk:
            lines.append("Contact emergency services at 112 or Tele-MANAS at 14416 now.")
        elif "Level 4" in risk:
            lines.append("Seek prompt support from a qualified mental-health professional.")
        elif "Level 3" in risk:
            lines.append("Consider arranging a mental-health consultation soon.")
        else:
            lines.append("Continue monitoring how you feel and consider speaking with someone you trust.")
        lines.extend(
            [
                "",
                "Privacy: active session data is deleted when the session ends or expires.",
            ]
        )
        return "\n".join(lines), concerns
