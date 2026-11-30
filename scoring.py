"""Scoring logic for the Food Value app.

Every dish at every restaurant gets its own score, because a restaurant
with great biryani might have average pizza.
Kept separate from the Streamlit UI so it is easy to test and change.
"""

import pandas as pd

TASTE_WEIGHT = 0.75     # taste matters most
QUANTITY_WEIGHT = 0.25  # quantity matters a bit
DECENT_TASTE = 7.0      # out of 10 (= 3.5 stars): minimum taste for the "cheapest good one" pick

CATEGORIES = [
    "Biryani", "Pizza", "Burger", "North Indian", "South Indian", "Chinese",
    "Rolls & Wraps", "Momos", "Thali", "Street Food", "Healthy", "Desserts",
    "Beverages", "Other",
]

KEY = ["restaurant", "dish"]

# Each platform gets its own price column, e.g. "price_swiggy".
# To add another app later (e.g. Magicpin), just add it to this list.
PLATFORMS = ["Swiggy", "Zomato", "Toing", "Ownly"]


def price_col(platform: str) -> str:
    return f"price_{platform.lower()}"


def add_best_price(dishes: pd.DataFrame) -> pd.DataFrame:
    """Add 'price' (lowest across apps), 'cheapest_on' and 'saving' columns.

    A missing or 0 price means the dish is not on that app.
    """
    df = dishes.copy()
    cols = [price_col(p) for p in PLATFORMS]
    for c in cols:
        if c not in df.columns:
            df[c] = float("nan")
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] <= 0, c] = float("nan")

    def best(row):
        found = {p: row[price_col(p)] for p in PLATFORMS if pd.notna(row[price_col(p)])}
        if not found:
            return pd.Series({"price": float("nan"), "cheapest_on": None, "saving": 0.0})
        low, high = min(found.values()), max(found.values())
        if len(found) == 1:
            where = next(iter(found))
        elif low == high:
            where = "Same on all"
        else:
            where = min(found, key=found.get)
        return pd.Series({"price": low, "cheapest_on": where, "saving": high - low})

    if df.empty:
        df["price"], df["cheapest_on"], df["saving"] = [], [], []
        return df
    return pd.concat([df, df.apply(best, axis=1)], axis=1)


def stars_to_points(stars: float) -> float:
    """Users rate in 1-5 stars; scoring uses a 10-point scale (1 star = 2 points)."""
    return stars * 2


def value_score(taste: float, quantity: float, price: float) -> float:
    """Higher = better food for your money. taste and quantity are out of 10.

    Quality is squared so cheap but bad food cannot win just by being cheap.
    Example: taste 8.5, quantity 6.5, Rs 220 -> 2.91
             taste 6.0, quantity 6.0, Rs 150 -> 2.40
    """
    if price <= 0:
        return 0.0
    quality = TASTE_WEIGHT * taste + QUANTITY_WEIGHT * quantity
    return round(quality ** 2 / price * 10, 2)


def build_leaderboard(dishes: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Combine dishes and ratings into one table, ranked by value score."""
    if dishes.empty:
        return pd.DataFrame()
    dishes = add_best_price(dishes)
    dishes = dishes[dishes["price"].notna()]

    if ratings.empty:
        stats = pd.DataFrame(columns=KEY + ["avg_taste", "avg_quantity",
                                            "num_ratings", "order_again_pct"])
    else:
        r = ratings.copy()
        r["order_again_flag"] = r["order_again"].astype(str).str.lower().isin(["yes", "true"])
        stats = (
            r.groupby(KEY)
            .agg(avg_taste=("taste", "mean"),
                 avg_quantity=("quantity", "mean"),
                 num_ratings=("taste", "count"),
                 order_again_pct=("order_again_flag", "mean"))
            .reset_index()
        )

    board = dishes.merge(stats, on=KEY, how="left")
    board["num_ratings"] = board["num_ratings"].fillna(0).astype(int)
    for col in ["avg_taste", "avg_quantity", "order_again_pct"]:
        board[col] = pd.to_numeric(board[col])

    rated = board["num_ratings"] > 0
    board["value_score"] = float("nan")
    board.loc[rated, "value_score"] = board[rated].apply(
        lambda row: value_score(row["avg_taste"], row["avg_quantity"], row["price"]),
        axis=1,
    )
    board["avg_taste"] = board["avg_taste"].round(1)
    board["avg_quantity"] = board["avg_quantity"].round(1)

    board = board.sort_values(["value_score", "avg_taste"], ascending=False,
                              na_position="last").reset_index(drop=True)
    board.insert(0, "rank", board["value_score"].rank(ascending=False, method="min").astype("Int64"))
    return board


def filter_board(board: pd.DataFrame, category: str = "Any") -> pd.DataFrame:
    """Keep one category and re-rank within it."""
    if board.empty or category == "Any":
        return board
    sub = board[board["category"] == category].copy().reset_index(drop=True)
    sub["rank"] = sub["value_score"].rank(ascending=False, method="min").astype("Int64")
    return sub


def recommend(board: pd.DataFrame, budget: float, category: str = "Any") -> list[dict]:
    """Return up to 3 picks within budget (and category), each with a label and reason."""
    options = filter_board(board, category)
    if options.empty:
        return []
    options = options[(options["price"] <= budget) & options["value_score"].notna()]
    if options.empty:
        return []

    picks, used = [], set()

    def add(row, label, reason):
        key = (row["restaurant"], row["dish"])
        if key not in used:
            used.add(key)
            picks.append({"label": label, "reason": reason, **row.to_dict()})

    best_value = options.sort_values("value_score", ascending=False).iloc[0]
    add(best_value, "🥇 Best value",
        f"Highest value score ({best_value['value_score']}) in your budget.")

    best_taste = options.sort_values(["avg_taste", "value_score"], ascending=False).iloc[0]
    add(best_taste, "😋 Best taste",
        f"Tastiest option in budget ({best_taste['avg_taste'] / 2:.1f}★ taste).")

    decent = options[options["avg_taste"] >= DECENT_TASTE]
    if not decent.empty:
        cheapest = decent.sort_values("price").iloc[0]
        add(cheapest, "💸 Cheapest good one",
            f"Lowest price (Rs {int(cheapest['price'])}) with {DECENT_TASTE / 2:g}★+ taste.")

    for _, row in options.sort_values("value_score", ascending=False).iterrows():
        if len(picks) >= 3:
            break
        add(row, "👍 Also good", f"Value score {row['value_score']}.")

    return picks[:3]