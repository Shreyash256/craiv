"""Food Value - find the best food for your money on Swiggy and Zomato.

Run with:  streamlit run app.py
Needs SUPABASE_URL and SUPABASE_KEY in .streamlit/secrets.toml (see README).
"""

import os

import pandas as pd
import streamlit as st
from supabase import create_client

from scoring import (CATEGORIES, PLATFORMS, build_leaderboard, filter_board,
                     price_col, recommend, stars_to_points)

STAR_OPTIONS = [1, 2, 3, 4, 5]


def stars(n: float) -> str:
    """4.2 -> '4.2 ★'"""
    return f"{n:.1f} ★"


# ---------- Database ----------

@st.cache_resource
def db():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


@st.cache_data(ttl=30)  # reload from the database at most every 30 seconds
def load_data():
    dishes = pd.DataFrame(db().table("dishes").select("*").execute().data)
    ratings = pd.DataFrame(db().table("ratings").select("*").execute().data)

    if dishes.empty:
        dishes = pd.DataFrame(columns=["id", "restaurant", "dish", "category", "notes"]
                              + [price_col(p) for p in PLATFORMS])
    if ratings.empty:
        ratings = pd.DataFrame(columns=["id", "created_at", "dish_id", "rated_by", "ordered_on",
                                        "taste", "quantity", "order_again", "price_paid", "comments"])

    # Attach restaurant + dish names to each rating, and convert stars to 10-point scale
    named = ratings.merge(dishes[["id", "restaurant", "dish"]], left_on="dish_id",
                          right_on="id", how="inner", suffixes=("", "_dish"))
    for_scoring = named.assign(taste=named["taste"].astype(float).map(stars_to_points),
                               quantity=named["quantity"].astype(float).map(stars_to_points))
    return dishes, named, for_scoring


def refresh():
    load_data.clear()
    st.rerun()


# ---------- Optional AI explanation ----------

def ai_explanation(picks: list[dict], budget: int, category: str, mood: str) -> str | None:
    """Ask Claude to explain the picks. Only runs if ANTHROPIC_API_KEY is set."""
    api_key = st.secrets.get("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
    except ImportError:
        return None

    lines = [
        f"- {p['label']}: {p['dish']} from {p['restaurant']} ({p['category']}), "
        f"best price Rs {int(p['price'])} ({cheaper_text(p)}), "
        f"taste {p['avg_taste'] / 2:.1f}/5 stars, quantity {p['avg_quantity'] / 2:.1f}/5 stars, "
        f"value score {p['value_score']}, rated {p['num_ratings']} times"
        for p in picks
    ]
    prompt = (
        "You help college friends in India decide what food to order on Swiggy or Zomato. "
        f"Budget: Rs {budget}. Craving: {category}. Mood: {mood or 'not given'}.\n"
        "Here are the top picks from our own ratings:\n" + "\n".join(lines) +
        "\n\nIn 3-4 short, friendly sentences (Hinglish is fine), tell them what to order "
        "and why. Only use the data above - don't invent facts."
    )
    try:
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(model="claude-haiku-5-5", max_tokens=300,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    except Exception as e:  # keep the app working even if the API fails
        st.caption(f"AI explanation unavailable: {e}")
        return None


def cheaper_text(p: dict) -> str:
    where, saving = p.get("cheapest_on"), p.get("saving") or 0
    if where == "Same on all":
        return "Same price on every app"
    if saving > 0:
        return f"Cheaper on {where} by Rs {int(saving)}"
    return f"Only on {where}"


# ---------- Pages ----------

def page_what_to_order(board: pd.DataFrame):
    st.header("🍽️ What should I order?")
    if board.empty or board["value_score"].isna().all():
        st.info("No ratings yet. Add some dishes and rate what you eat first!")
        return

    rated_categories = sorted(board.loc[board["value_score"].notna(), "category"].unique())
    c1, c2 = st.columns(2)
    with c1:
        category = st.selectbox("What are you craving?", ["Any"] + rated_categories)
    with c2:
        highest = max(int(board["price"].max()), 110)
        budget = st.slider("Your budget (Rs)", 50, highest, min(250, highest), step=10)
    mood = st.text_input("Mood (optional)", placeholder="e.g. very hungry, want something spicy")

    picks = recommend(board, budget, category)
    if not picks:
        st.warning("Nothing rated in this budget and category yet. Try a higher budget or 'Any'.")
        return

    cols = st.columns(len(picks))
    for col, p in zip(cols, picks):
        with col:
            with st.container(border=True):
                st.subheader(p["label"])
                st.markdown(f"**{p['dish']}**  \n{p['restaurant']}")
                st.metric("Best price", f"Rs {int(p['price'])}")
                st.write(f"Taste: **{stars(p['avg_taste'] / 2)}** · "
                         f"Quantity: **{stars(p['avg_quantity'] / 2)}**")
                st.caption(f"{cheaper_text(p)} · {p['num_ratings']} ratings")
                st.caption(p["reason"])

    if st.button("🤖 Explain with AI"):
        with st.spinner("Thinking..."):
            text = ai_explanation(picks, budget, category, mood)
        if text:
            st.success(text)
        else:
            st.info("Add ANTHROPIC_API_KEY to your secrets to turn on AI explanations.")


def page_leaderboard(board: pd.DataFrame):
    st.header("🏆 Leaderboard")
    if board.empty:
        st.info("No dishes yet. Add some on the 'Add dish' page.")
        return
    category = st.selectbox("Category", ["Any"] + sorted(board["category"].unique()))
    view = filter_board(board, category).copy()
    view["Taste"] = (view["avg_taste"] / 2).map(lambda x: stars(x) if pd.notna(x) else "-")
    view["Quantity"] = (view["avg_quantity"] / 2).map(lambda x: stars(x) if pd.notna(x) else "-")
    view["Order again"] = view["order_again_pct"].map(
        lambda x: f"{round(x * 100)}%" if pd.notna(x) else "-")
    names = {
        "rank": "Rank", "dish": "Dish", "restaurant": "Restaurant", "category": "Category",
        "value_score": "Value score", "price": "Best price (Rs)", "cheapest_on": "Cheapest on",
        "saving": "You save (Rs)", "num_ratings": "# Ratings", "notes": "Notes",
    }
    names.update({price_col(p): f"{p} (Rs)" for p in PLATFORMS})
    view = view.rename(columns=names)
    st.dataframe(
        view[["Rank", "Dish", "Restaurant", "Value score", "Taste", "Quantity",
              "Best price (Rs)", "Cheapest on", "You save (Rs)"]
             + [f"{p} (Rs)" for p in PLATFORMS]
             + ["# Ratings", "Order again", "Category", "Notes"]],
        hide_index=True, use_container_width=True,
    )
    st.caption("Value score = (0.75 × taste + 0.25 × quantity)² ÷ best price × 10, "
               "with stars counted out of 10. Higher is better.")


def page_add_rating(dishes: pd.DataFrame, ratings: pd.DataFrame):
    st.header("⭐ Rate what you ate")
    if dishes.empty:
        st.info("Add a dish first.")
        return

    labels = {f"{d} — {r}": i for i, r, d in zip(dishes["id"], dishes["restaurant"], dishes["dish"])}
    with st.form("rating_form", clear_on_submit=True):
        choice = st.selectbox("Dish", sorted(labels))
        rated_by = st.text_input("Your name")
        ordered_on = st.radio("Ordered on", PLATFORMS + ["Other"], horizontal=True)
        taste = st.radio("Taste", STAR_OPTIONS, index=3, horizontal=True,
                         format_func=lambda n: "⭐" * n)
        quantity = st.radio("Quantity", STAR_OPTIONS, index=3, horizontal=True,
                            format_func=lambda n: "⭐" * n)
        order_again = st.radio("Would you order again?", ["Yes", "No"], horizontal=True)
        price_paid = st.number_input("Price paid (Rs, optional)", min_value=0, value=0, step=10)
        comments = st.text_area("Comments (optional)", placeholder="e.g. too oily, big portion")
        submitted = st.form_submit_button("Save rating")

    if submitted:
        try:
            db().table("ratings").insert({
                "dish_id": labels[choice],
                "rated_by": rated_by.strip() or "Anonymous",
                "ordered_on": ordered_on,
                "taste": taste,
                "quantity": quantity,
                "order_again": order_again == "Yes",
                "price_paid": int(price_paid) if price_paid > 0 else None,
                "comments": comments.strip() or None,
            }).execute()
            st.toast(f"Saved your rating for {choice}! 🎉")
            refresh()
        except Exception as e:
            st.error(f"Couldn't save the rating: {e}")

    if not ratings.empty:
        st.subheader("Recent ratings")
        recent = ratings.sort_values("created_at", ascending=False).head(10)
        st.dataframe(
            pd.DataFrame({
                "Dish": recent["dish"], "Restaurant": recent["restaurant"],
                "By": recent["rated_by"], "Taste": recent["taste"].map(lambda n: "⭐" * int(n)),
                "Quantity": recent["quantity"].map(lambda n: "⭐" * int(n)),
                "Again?": recent["order_again"].map({True: "Yes", False: "No"}),
                "Comments": recent["comments"],
            }),
            hide_index=True, use_container_width=True,
        )


def page_add_dish(dishes: pd.DataFrame):
    st.header("➕ Add a dish")
    known = sorted(dishes["restaurant"].unique()) if not dishes.empty else []
    with st.form("dish_form", clear_on_submit=True):
        existing = st.selectbox("Restaurant", ["➕ New restaurant"] + known)
        new_name = st.text_input("New restaurant name (if not in the list)")
        dish = st.text_input("Dish name", placeholder="e.g. McAloo Tikki Burger, Chicken Dum Biryani")
        category = st.selectbox("Category", CATEGORIES)
        st.caption("Check the price on each app. Leave 0 if it's not on that app.")
        prices = {}
        for col, plat in zip(st.columns(len(PLATFORMS)), PLATFORMS):
            with col:
                prices[plat] = st.number_input(f"{plat} price (Rs)", min_value=0, value=0, step=10)
        notes = st.text_input("Notes (optional)", placeholder="e.g. half plate, serves 1")
        submitted = st.form_submit_button("Add dish")

    if submitted:
        restaurant = new_name.strip() if existing.startswith("➕") else existing
        dish = dish.strip()
        already = (not dishes.empty) and (
            (dishes["restaurant"].str.strip().str.lower() == restaurant.lower())
            & (dishes["dish"].str.strip().str.lower() == dish.lower())
        ).any()
        if not restaurant or not dish:
            st.error("Please enter both the restaurant and the dish name.")
        elif already:
            st.error(f"'{dish}' from {restaurant} is already in the list.")
        elif all(v <= 0 for v in prices.values()):
            st.error("Enter the price on at least one app.")
        else:
            row = {"restaurant": restaurant, "dish": dish, "category": category,
                   "notes": notes.strip() or None}
            row.update({price_col(p): (int(v) if v > 0 else None) for p, v in prices.items()})
            try:
                db().table("dishes").insert(row).execute()
                st.toast(f"Added {dish} from {restaurant}!")
                refresh()
            except Exception as e:
                st.error(f"Couldn't add the dish (maybe it already exists?): {e}")

    if not dishes.empty:
        st.subheader(f"All dishes ({len(dishes)})")
        show = ["restaurant", "dish", "category"] + [price_col(p) for p in PLATFORMS] + ["notes"]
        st.dataframe(dishes[show].sort_values(["restaurant", "dish"]),
                     hide_index=True, use_container_width=True)


# ---------- Main ----------

def main():
    st.set_page_config(page_title="Food Value", page_icon="🍽️", layout="wide")
    st.title("🍽️ Food Value")
    st.caption("Stop scrolling. Start eating. Find the best food for your money.")

    try:
        dishes, ratings, for_scoring = load_data()
    except Exception as e:
        st.error("Couldn't connect to the database. Check SUPABASE_URL and SUPABASE_KEY "
                 f"in your secrets.\n\nDetails: {e}")
        st.stop()

    board = build_leaderboard(dishes.drop(columns=["id"], errors="ignore"), for_scoring)

    page = st.sidebar.radio("Go to", ["What should I order?", "Leaderboard",
                                      "Rate what you ate", "Add dish"])
    st.sidebar.caption(f"{len(dishes)} dishes · {len(ratings)} ratings")
    if page == "What should I order?":
        page_what_to_order(board)
    elif page == "Leaderboard":
        page_leaderboard(board)
    elif page == "Rate what you ate":
        page_add_rating(dishes, ratings)
    else:
        page_add_dish(dishes)


if __name__ == "__main__":
    main()