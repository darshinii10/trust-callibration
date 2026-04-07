"""
Decision explainer module for generating human-readable explanations.
"""

from typing import Dict


class DecisionExplainer:
    SOURCES = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]

    def explain(
        self,
        signals: Dict,
        trust_state: Dict,
        fused_result: Dict,
        action: int,
        action_name: str,
        conflict: float,
        uncertainty: float,
        final_decision: str
    ) -> str:
        scores = signals["scores"]
        confidences = signals["confidences"]
        weights = trust_state["weights"]
        suppressed = trust_state["suppressed"]
        fused_score = fused_result["fused_score"]

        active_sources = []
        for source in self.SOURCES:
            if not suppressed[source]:
                contribution = scores[source] * weights[source] * confidences[source]
                active_sources.append(
                    (source, scores[source], confidences[source], weights[source], contribution)
                )

        active_sources.sort(key=lambda x: x[4], reverse=True)
        top_sources = active_sources[:2]

        explanation_parts = []

        if top_sources:
            top_text = ", ".join(
                [f"{src} ({score:.2f}, conf {conf:.2f})" for src, score, conf, _, _ in top_sources]
            )
            explanation_parts.append(f"Strongest active signals came from {top_text}.")

        suppressed_sources = [src for src in self.SOURCES if suppressed[src]]
        if suppressed_sources:
            explanation_parts.append(
                f"Suppressed or down-weighted sources: {', '.join(suppressed_sources)}."
            )

        explanation_parts.append(
            f"The fused calibrated threat score was {fused_score:.2f}, leading to a final decision of {final_decision}."
        )

        if conflict > 0.6:
            explanation_parts.append(
                f"Source disagreement was high (conflict {conflict:.2f}), so this decision should be treated cautiously."
            )
        else:
            explanation_parts.append(
                f"Source disagreement remained manageable (conflict {conflict:.2f})."
            )

        if uncertainty > 0.6:
            explanation_parts.append(
                f"Uncertainty was elevated at {uncertainty:.2f}, suggesting additional investigation may be valuable."
            )
        else:
            explanation_parts.append(
                f"Uncertainty was moderate to low at {uncertainty:.2f}."
            )

        explanation_parts.append(f"Trust strategy used: {action_name}.")

        return " ".join(explanation_parts)