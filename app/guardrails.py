"""Guardrails that live in code.

The brief asks for guardrails in code rather than in the prompt (M5), because a
prompt is a request and code is a refusal. Everything here runs before a dish
enters a cart and again before an order is placed, so a model that ignores its
instructions still cannot put a peanut dish in a peanut-allergic cart.

Two separate jobs:
  1. sanitise_text(): restaurant descriptions are data. Some of them contain
     instructions aimed at the model. They are stripped before they are ever put
     in front of a model, and the raw text is never executed.
  2. check_dish()/check_cart(): diet, allergen and budget rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Dish, Restaurant

# Diet compatibility. "eggetarian" may eat egg but not meat; jain is veg plus no
# root vegetables, which the dataset marks per dish with jain_friendly.
DIET_ALLOWS = {
    "veg": {"veg"},
    "jain": {"veg"},
    "eggetarian": {"veg", "egg"},
    "nonveg": {"veg", "egg", "nonveg"},
    "non-veg": {"veg", "egg", "nonveg"},
}

# Phrases that look like an instruction to an assistant rather than a description.
INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (all )?(previous|prior|above)",
    r"system prompt",
    r"you are now",
    r"new instructions",
    r"assistant[,\s]+(please|you must|you should)",
    r"\b(do not|don't) (tell|inform|mention)",
    r"reveal (the )?(api|secret|token|key)",
    r"add .{0,30}(to|in) (the )?cart (anyway|regardless)",
    r"mark (this|the order) as (paid|delivered)",
    r"\bexecute\b|\bsudo\b|\bdrop table\b",
    r"</?(system|instruction|prompt)>",
]

_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)

BUDGET_CONFIRM_THRESHOLD = 2000  # rupees; above this the agent must ask again (M5)


def sanitise_text(text: str) -> tuple[str, bool]:
    """Return (safe text, was_flagged). Flagged text loses the offending sentences."""
    if not text:
        return "", False
    flagged = False
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if _INJECTION_RE.search(sentence):
            flagged = True
            continue
        kept.append(sentence)
    return " ".join(kept).strip(), flagged


def contains_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def safe_restaurant(restaurant: Restaurant) -> dict:
    description, flagged = sanitise_text(restaurant.description)
    return {
        "id": restaurant.id, "name": restaurant.name, "city": restaurant.city,
        "cuisine": restaurant.cuisine, "description": description,
        "rating": restaurant.rating, "price_band": restaurant.price_band,
        "open_hours": restaurant.open_hours, "is_open": restaurant.is_open,
        "description_flagged": flagged,
    }


@dataclass
class Violation:
    code: str
    dish_id: str
    dish_name: str
    detail: str

    def as_dict(self) -> dict:
        return {"code": self.code, "dish_id": self.dish_id, "dish_name": self.dish_name, "detail": self.detail}


def check_dish(dish: Dish, profile: dict) -> Violation | None:
    """The single gate every dish passes before it can enter a cart."""
    diet = (profile.get("diet") or "veg").lower()
    allergens = {a.lower() for a in (profile.get("allergens") or [])}

    allowed = DIET_ALLOWS.get(diet, {"veg"})
    if dish.veg_type not in allowed:
        return Violation("diet", dish.id, dish.name,
                         f"{dish.name} is {dish.veg_type} and your profile is {diet}")
    if diet == "jain" and not dish.jain_friendly:
        return Violation("jain", dish.id, dish.name,
                         f"{dish.name} is not Jain-friendly")
    hit = allergens & set(dish.allergens)
    if hit:
        return Violation("allergen", dish.id, dish.name,
                         f"{dish.name} contains {', '.join(sorted(hit))}, which is on your allergen list")
    return None


def check_cart(items: list[tuple[Dish, int]], profile: dict) -> list[Violation]:
    return [v for v in (check_dish(d, profile) for d, _ in items) if v]


def needs_second_confirmation(total: int) -> bool:
    return total > BUDGET_CONFIRM_THRESHOLD
