"""
crisiscore/schema.py
--------------------
Shared message schema for CrisisLens.
All modules MUST use CrisisMessage as the canonical data contract.

Contributors: Kanish Shah, Rohan Desai, Omkar Darekar
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CrisisMessage:
    """
    Canonical representation of a single social-media message in CrisisLens.

    Fields
    ------
    message_id      : Unique string identifier (e.g. tweet ID or UUID).
    text            : Raw message text.
    disaster_event_id : Identifier of the disaster event this message belongs to.
    true_label      : Ground-truth class label (e.g. "infrastructure", "needs").
                      None if unlabelled.
    predicted_label : Label assigned by the classification module.
                      None before inference.
    cluster_id      : Cluster assigned by the semantic-clustering module.
                      None before clustering.
    source_ids      : External source / document IDs used by the RAG module.
    """

    message_id: str
    text: str
    disaster_event_id: str
    true_label: Optional[str] = None
    predicted_label: Optional[str] = None
    cluster_id: Optional[int] = None
    source_ids: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Convenience helpers                                                  #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """Return a plain dictionary (JSON-serialisable)."""
        return {
            "message_id": self.message_id,
            "text": self.text,
            "disaster_event_id": self.disaster_event_id,
            "true_label": self.true_label,
            "predicted_label": self.predicted_label,
            "cluster_id": self.cluster_id,
            "source_ids": self.source_ids,
        }

    @staticmethod
    def from_dict(d: dict) -> "CrisisMessage":
        """Reconstruct a CrisisMessage from a plain dictionary."""
        return CrisisMessage(
            message_id=d["message_id"],
            text=d["text"],
            disaster_event_id=d["disaster_event_id"],
            true_label=d.get("true_label"),
            predicted_label=d.get("predicted_label"),
            cluster_id=d.get("cluster_id"),
            source_ids=d.get("source_ids", []),
        )


# Valid label set (CrisisNLP / HumAID taxonomy – expand as needed)
VALID_LABELS = [
    "affected_individuals",
    "caution_and_advice",
    "displaced_and_evacuations",
    "donation_and_volunteering",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_and_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]
