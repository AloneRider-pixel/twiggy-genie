"""The Twiggy MCP server.

Remote, Streamable HTTP, bearer token per user. The tool names are fixed by the
brief and must not drift:

  search_restaurants, get_menu, add_to_cart, view_cart,
  preview_order, place_order, track_order, cancel_order

The user is resolved from the Authorization header by middleware in main.py and
stashed in a contextvar, so a tool can never act for a user the caller did not
authenticate as.
"""
from __future__ import annotations

from contextvars import ContextVar

from mcp.server.mcpserver import MCPServer

from . import tools

current_user: ContextVar[dict | None] = ContextVar("twiggy_current_user", default=None)


class Unauthenticated(Exception):
    pass


def _call(fn, *args, **kwargs):
    """Tool failures come back as data, not as an exception: a client should be able to
    read {"ok": false, "error": ...} rather than see a transport error."""
    try:
        return fn(*args, **kwargs)
    except tools.ToolError as exc:
        return exc.as_dict()


def _user() -> dict:
    user = current_user.get()
    if not user:
        raise Unauthenticated("Missing or invalid bearer token")
    return user


def build_server() -> MCPServer:
    server = MCPServer(
        name="twiggy",
        instructions=(
            "Twiggy is a food delivery service in six Indian cities. Search restaurants, read a "
            "menu, build a cart, preview the order to get a confirmation id, then place it. "
            "Always preview and show the user the cart before placing. Never place an order "
            "without a confirmation id from preview_order."
        ),
    )

    @server.tool(name="search_restaurants")
    def search_restaurants(query: str | None = None, cuisine: str | None = None,
                           max_price: int | None = None, max_eta: int | None = None,
                           min_rating: float | None = None, veg_only: bool = False,
                           city: str | None = None, limit: int = 10) -> dict:
        """Find restaurants. Filters: cuisine, max price of a dish, maximum delivery ETA in
        minutes, minimum rating, veg only, city. Delivery ETA is prep time plus travel time."""
        return _call(tools.search_restaurants, _user(), query=query, cuisine=cuisine, max_price=max_price,
                                        max_eta=max_eta, min_rating=min_rating, veg_only=veg_only,
                                        city=city, limit=limit)

    @server.tool(name="get_menu")
    def get_menu(restaurant_id: str) -> dict:
        """The full menu for a restaurant id such as R001, with allergens, spice level,
        veg type, Jain suitability, price and prep minutes for every dish."""
        return _call(tools.get_menu, _user(), restaurant_id)

    @server.tool(name="add_to_cart")
    def add_to_cart(dish_id: str, qty: int = 1) -> dict:
        """Add a dish (id such as D0001) to the cart. Refused in code if the dish breaks the
        user's diet or contains one of their allergens."""
        return _call(tools.add_to_cart, _user(), dish_id, qty)

    @server.tool(name="view_cart")
    def view_cart() -> dict:
        """Show the current cart, its total, the restaurant and the delivery estimate."""
        return _call(tools.view_cart, _user())

    @server.tool(name="preview_order")
    def preview_order() -> dict:
        """Check the cart and return a confirmation id. This is the only way to obtain one;
        place_order requires it and it expires in 15 minutes."""
        return _call(tools.preview_order, _user())

    @server.tool(name="place_order")
    def place_order(confirmation_id: str, address: str | None = None) -> dict:
        """Place the order. Requires the confirmation id returned by preview_order; it fails
        without one, if it has been used, or if it has expired."""
        return _call(tools.place_order, _user(), confirmation_id, address)

    @server.tool(name="track_order")
    def track_order(order_id: str) -> dict:
        """Current status and timeline for an order: PLACED, ACCEPTED, PREPARING,
        OUT_FOR_DELIVERY, DELIVERED."""
        return _call(tools.track_order, _user(), order_id)

    @server.tool(name="cancel_order")
    def cancel_order(order_id: str) -> dict:
        """Cancel an order that has not left for delivery yet."""
        return _call(tools.cancel_order, _user(), order_id)

    return server


MCP_TOOL_NAMES = [
    "search_restaurants", "get_menu", "add_to_cart", "view_cart",
    "preview_order", "place_order", "track_order", "cancel_order",
]
