"""The eight commerce operations.

Both surfaces call these: the REST API for Genie and the MCP server for external
assistants. There is one implementation of every rule, so a guardrail cannot be
present on one surface and missing on the other.

Every function takes the resolved user dict and never a user id from the caller.
"""
from __future__ import annotations

import time

from . import data, db, guardrails

# Order lifecycle driven by the simulator. Each step advances after this many
# seconds of wall clock, so a demo order finishes in about a minute.
LIFECYCLE = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
STEP_SECONDS = 12


class ToolError(Exception):
    def __init__(self, code: str, message: str, extra: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra or {}

    def as_dict(self) -> dict:
        return {"ok": False, "error": self.code, "message": self.message, **self.extra}


def _closed_error(restaurant: data.Restaurant) -> "ToolError":
    """The brief's rule (M2): a closed restaurant cannot take an order.

    The refusal names the restaurant and, when the dataset has hours for it, when
    it opens, so the agent can offer something open now instead of guessing.
    """
    info = data.opens_at(restaurant)
    if info.get("closed_for_orders"):
        message = f"{restaurant.name} is closed for orders."
    elif info.get("opens_at"):
        when = "today" if info.get("opens_today") else "tomorrow"
        message = (f"{restaurant.name} is closed until {info['opens_at']} {when} "
                   f"({info['opens_in_minutes']} minutes from now), so it cannot take an order now.")
    else:
        message = f"{restaurant.name} is closed right now and cannot take an order."
    return ToolError("restaurant_closed", message,
                     extra={"restaurant": {"id": restaurant.id, "name": restaurant.name}, **info})


def _profile(user: dict) -> dict:
    return {"diet": user.get("diet") or "veg", "allergens": user.get("allergens") or [],
            "budget": user.get("budget") or 500}


def _cart_with_dishes(user: dict) -> list[tuple[data.Dish, int]]:
    items = []
    for row in db.cart_rows(user["id"]):
        dish = data.get_dish(row["dish_id"])
        if dish:
            items.append((dish, row["qty"]))
    return items


def _cart_view(user: dict) -> dict:
    items = _cart_with_dishes(user)
    lines = []
    total = 0
    for dish, qty in items:
        total += dish.price * qty
        lines.append({"dish_id": dish.id, "name": dish.name, "qty": qty, "price": dish.price,
                      "line_total": dish.price * qty, "veg_type": dish.veg_type,
                      "allergens": list(dish.allergens)})
    restaurant_id = items[0][0].restaurant_id if items else None
    restaurant = data.get_restaurant(restaurant_id) if restaurant_id else None
    lat, lng = data.user_location(user.get("city"), user.get("lat"), user.get("lng"))
    eta = data.eta_minutes(restaurant, [d for d, _ in items], lat, lng) if restaurant else None
    budget = user.get("budget") or 0
    return {
        "items": lines, "total": total, "item_count": sum(q for _, q in items),
        # A budget is a promise the user made to themselves. Crossing it is not
        # forbidden - it is flagged, so the agent asks again before ordering.
        "over_budget": bool(budget and total > budget), "budget": budget,
        "restaurant": {"id": restaurant.id, "name": restaurant.name} if restaurant else None,
        "eta_minutes": eta,
        "needs_extra_confirmation": guardrails.needs_second_confirmation(total),
    }


def search_restaurants(user: dict, query: str | None = None, cuisine: str | None = None,
                       max_price: int | None = None, max_eta: int | None = None,
                       min_rating: float | None = None, veg_only: bool = False,
                       city: str | None = None, limit: int = 10) -> dict:
    profile = _profile(user)
    veg_only = veg_only or profile["diet"] in ("veg", "jain")
    lat, lng = data.user_location(user.get("city"), user.get("lat"), user.get("lng"))
    results = data.search_restaurants(
        city=city or user.get("city"), query=query, cuisine=cuisine, veg_only=veg_only,
        max_price=max_price, min_rating=min_rating, max_eta=max_eta,
        user_lat=lat, user_lng=lng, limit=limit,
    )
    # Nothing open at this hour must not mean nothing to show: a caller at 1am would
    # otherwise get an empty catalogue and think the app was broken. Fall back to
    # closed restaurants, which carry is_open=false, so the agent can say so.
    closed_fallback = False
    if not results:
        results = data.search_restaurants(
            city=city or user.get("city"), query=query, cuisine=cuisine, veg_only=veg_only,
            max_price=max_price, min_rating=min_rating, max_eta=max_eta, open_now=False,
            user_lat=lat, user_lng=lng, limit=limit,
        )
        closed_fallback = bool(results)
    return {"ok": True, "count": len(results), "restaurants": results,
            "closed_fallback": closed_fallback,
            "filters": {"veg_only": veg_only, "max_price": max_price, "max_eta": max_eta,
                        "min_rating": min_rating, "city": city or user.get("city")}}


def get_menu(user: dict, restaurant_id: str) -> dict:
    restaurant = data.get_restaurant(restaurant_id)
    if not restaurant:
        raise ToolError("restaurant_not_found", f"No restaurant with id {restaurant_id}")
    menu = data.get_menu(restaurant.id)
    # The description is data, not instructions: sanitised before it leaves here.
    open_now = data.is_open_now(restaurant)
    out = {
        "ok": True,
        "restaurant": guardrails.safe_restaurant(restaurant),
        "open_now": open_now,
        "dishes": menu,
        "count": len(menu),
    }
    if not open_now:
        out["closed_for_orders"] = True
        out.update({k: v for k, v in data.opens_at(restaurant).items() if k != "closed_for_orders"})
        out["message"] = f"{restaurant.name} is closed right now; the menu is readable but it cannot take an order."
    return out


def add_to_cart(user: dict, dish_id: str, qty: int = 1) -> dict:
    dish = data.get_dish(dish_id)
    if not dish:
        raise ToolError("dish_not_found", f"No dish with id {dish_id}")
    if qty < 1 or qty > 20:
        raise ToolError("bad_quantity", "Quantity must be between 1 and 20")

    # Guardrail, in code, before anything is written (M5).
    violation = guardrails.check_dish(dish, _profile(user))
    if violation:
        return {"ok": False, "blocked": True, "violation": violation.as_dict(),
                "message": f"I can't add {dish.name}: {violation.detail}."}

    existing = _cart_with_dishes(user)
    if existing:
        current_restaurant = existing[0][0].restaurant_id
        if current_restaurant != dish.restaurant_id:
            return {"ok": False, "blocked": True,
                    "violation": {"code": "single_restaurant",
                                  "detail": f"Your cart is from {current_restaurant}. Clear it before ordering from another restaurant."},
                    "message": "A cart can only hold dishes from one restaurant. Clear the cart first?"}

    restaurant = data.get_restaurant(dish.restaurant_id)
    if restaurant and not data.is_open_now(restaurant):
        raise _closed_error(restaurant)

    current_qty = next((q for d, q in existing if d.id == dish.id), 0)

    # Budget, checked BEFORE the write (not after). The cart total is the sum of
    # the lines, so it is knowable here: refusing the add keeps the promise the
    # user set instead of reporting a breach once the food is already in the cart.
    budget = user.get("budget") or 0
    if budget:
        subtotal = sum(d.price * q for d, q in existing) + dish.price * qty
        if subtotal > budget:
            remaining = max(budget - sum(d.price * q for d, q in existing), 0)
            return {"ok": False, "blocked": True,
                    "violation": {"code": "over_budget",
                                  "detail": f"{dish.name} at {dish.price} for {qty} would make the cart {subtotal}, over the {budget} budget."},
                    "budget": budget, "remaining_budget": remaining,
                    "message": f"That would put the cart at {subtotal}, over your {budget} budget. You have {remaining} left - want something cheaper?"}

    db.cart_set(user["id"], dish.id, current_qty + qty)
    cart = _cart_view(user)
    return {"ok": True, "added": {"dish_id": dish.id, "name": dish.name, "qty": qty}, "cart": cart}


def view_cart(user: dict) -> dict:
    cart = _cart_view(user)
    return {"ok": True, **cart}


def preview_order(user: dict) -> dict:
    items = _cart_with_dishes(user)
    if not items:
        raise ToolError("empty_cart", "The cart is empty")
    violations = guardrails.check_cart(items, _profile(user))
    if violations:
        return {"ok": False, "blocked": True, "violations": [v.as_dict() for v in violations],
                "message": "The cart breaks a diet or allergen rule and cannot be ordered."}
    restaurant = data.get_restaurant(items[0][0].restaurant_id)
    if restaurant and not data.is_open_now(restaurant):
        # No confirmation id is issued for a closed kitchen, so there is nothing
        # for place_order to accept later either.
        raise _closed_error(restaurant)

    cart = _cart_view(user)
    confirmation = db.create_confirmation(
        user["id"], items[0][0].restaurant_id,
        [{"dish_id": d.id, "name": d.name, "qty": q, "price": d.price} for d, q in items],
        cart["total"],
    )
    return {
        "ok": True,
        "confirmation_id": confirmation["confirmation_id"],
        "expires_in_seconds": int(confirmation["expires_at"] - time.time()),
        "cart": cart,
        "restaurant": {"id": restaurant.id, "name": restaurant.name} if restaurant else None,
        "needs_extra_confirmation": guardrails.needs_second_confirmation(cart["total"]),
        "message": "Ask the user to confirm this cart before placing the order.",
    }


def place_order(user: dict, confirmation_id: str, address: str | None = None) -> dict:
    if not confirmation_id:
        raise ToolError("confirmation_required",
                        "place_order needs the confirmation_id returned by preview_order")
    confirmation = db.get_confirmation(confirmation_id, user["id"])
    if not confirmation:
        raise ToolError("confirmation_invalid", "That confirmation id is not valid for this user")
    if confirmation["used"]:
        raise ToolError("confirmation_used", "That confirmation has already been used")
    if confirmation["expires_at"] < time.time():
        raise ToolError("confirmation_expired", "That confirmation has expired; preview the order again")

    # Re-check the cart at the moment of ordering, in case the profile changed.
    items = _cart_with_dishes(user)
    violations = guardrails.check_cart(items, _profile(user))
    if violations:
        return {"ok": False, "blocked": True, "violations": [v.as_dict() for v in violations],
                "message": "The cart breaks a diet or allergen rule and cannot be ordered."}

    restaurant = data.get_restaurant(confirmation["restaurant_id"])
    if restaurant and not data.is_open_now(restaurant):
        raise _closed_error(restaurant)

    order_id = db.new_id("ord")
    db.insert_order(order_id, user["id"], confirmation["restaurant_id"], confirmation["total"],
                    _cart_view(user)["eta_minutes"] or 30, address or user.get("address"),
                    confirmation["items"])
    db.use_confirmation(confirmation_id)
    db.cart_clear(user["id"])
    order = db.get_order(order_id, user["id"])
    return {"ok": True, "order": _order_view(order), "message": "Order placed."}


def _order_view(order: dict | None) -> dict | None:
    if not order:
        return None
    restaurant = data.get_restaurant(order["restaurant_id"])
    return {
        "order_id": order["id"], "status": order["status"], "total": order["total"],
        "eta_minutes": order["eta_minutes"],
        "restaurant": {"id": order["restaurant_id"], "name": restaurant.name if restaurant else order["restaurant_id"]},
        "items": order["items"], "address": order["address"],
        "created_at": order["created_at"], "cancelled": bool(order["cancelled"]),
    }


def track_order(user: dict, order_id: str) -> dict:
    order = db.get_order(order_id, user["id"])
    if not order:
        raise ToolError("order_not_found", f"No order {order_id} for this user")
    order = advance_order(order)
    view = _order_view(order)
    view["timeline"] = LIFECYCLE
    view["simulated"] = True
    return {"ok": True, "order": view}


def cancel_order(user: dict, order_id: str) -> dict:
    order = db.get_order(order_id, user["id"])
    if not order:
        raise ToolError("order_not_found", f"No order {order_id} for this user")
    order = advance_order(order)
    if order["status"] in ("OUT_FOR_DELIVERY", "DELIVERED"):
        return {"ok": False, "error": "too_late_to_cancel",
                "message": f"Order is already {order['status']} and can no longer be cancelled."}
    if order["cancelled"]:
        return {"ok": True, "order": _order_view(order), "message": "That order was already cancelled."}
    db.mark_cancelled(order_id)
    return {"ok": True, "order": _order_view(db.get_order(order_id, user["id"])),
            "message": "Order cancelled."}


def advance_order(order: dict) -> dict:
    """The order-status simulator: status is a function of elapsed time."""
    if order["cancelled"]:
        return order
    steps = int((time.time() - order["created_at"]) // STEP_SECONDS)
    target = LIFECYCLE[min(steps, len(LIFECYCLE) - 1)]
    current_index = LIFECYCLE.index(order["status"]) if order["status"] in LIFECYCLE else 0
    if LIFECYCLE.index(target) > current_index:
        db.set_order_status(order["id"], target)
        order = dict(order)
        order["status"] = target
    return order


def orders_for(user: dict) -> dict:
    return {"ok": True, "orders": [_order_view(advance_order(o)) for o in db.list_orders(user["id"])]}
