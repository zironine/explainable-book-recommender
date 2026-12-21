"""Headless UI tests for the BookFinder Streamlit app.

Run from the project root:   python tests/test_app_ui.py
Uses data/processed/books.csv (or the sample if that is missing). The first run builds the index,
so with the full dataset allow a minute or two.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest
import src.indexing.inverted_index as ii

builds = {"n": 0}
_orig = ii.InvertedIndex.build_index
def counted(self, *a, **k):
    builds["n"] += 1
    return _orig(self, *a, **k)
ii.InvertedIndex.build_index = counted

def btn(at, label):
    return next(b for b in at.button if b.label == label)

def search(at, q, model=None, genre=None, k=None):
    at.text_input(key="query_input").set_value(q)
    if model: at.selectbox(key="model_input").set_value(model)
    if genre: at.selectbox(key="genre_input").set_value(genre)
    if k: at.selectbox(key="topk_input").set_value(k)
    btn(at, "Search").click(); at.run()
    return at

def cards(at):   return [m.value for m in at.markdown if m.value.startswith("#### ")]
def infos(at):   return [i.value for i in at.info]
def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))
    if not cond: check.failed += 1
check.failed = 0

at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=900).run()
check("app loads without exception", not at.exception, at.exception)

search(at, "")
check("empty query -> friendly warning", any("type something" in w.value for w in at.warning) and not at.exception)

search(at, "the of and")
check("stopword-only query -> friendly info", any("very common words" in i for i in infos(at)) and not at.exception)

search(at, "zzzzqqqq")
check("no-match query -> friendly info", any("No matching books" in i for i in infos(at)) and not at.exception)

search(at, "magic wizard", k=5)
c = cards(at)
check("TF-IDF search returns cards", 0 < len(c) <= 5, f"{len(c)} cards; first: {c[0][:60] if c else None}")
check("matched terms displayed", any("Matched terms" in m.value for m in at.markdown))

search(at, "magic wizard", model="BM25", k=5)
check("BM25 search works", len(cards(at)) > 0 and not at.exception, f"{len(cards(at))} cards")

search(at, "story", genre="Children", k=10)
st_ = at.session_state["search"]
check("genre filter keeps only that genre", st_["results"] and all("Children" in r["genre"].split("|") for r in st_["results"]),
      f"{len(st_['results'])} results")
search(at, "story", genre="Poetry", k=20)
check("genre filter with few matches doesn't crash", not at.exception, f"{len(at.session_state['search']['results'])} results")

# details + similar
search(at, "magic wizard", genre="All genres", k=5)
view_btns = [b for b in at.button if b.label == "View details"]
first_id = at.session_state["search"]["results"][0]["book_id"]
view_btns[0].click(); at.run()
check("View details opens details page", at.session_state["view"] == "details" and at.session_state["selected_book"] == first_id and not at.exception)
check("details show score metrics", len(at.metric) >= 3, f"{len(at.metric)} metrics")
btn(at, "Find Similar Books").click(); at.run()
sim_cards = [m.value for m in at.markdown if m.value.startswith("#### ")]
check("similar books shown, self excluded", 0 < len(sim_cards) <= 7 and not at.exception, f"{len(sim_cards)} cards")
sim_view = [b for b in at.button if b.label == "View details"]
check("similar books not including itself", all(f"_view_{first_id}" not in (b.key or "") for b in sim_view))
btn(at, "< Back to results").click(); at.run()
check("back to results works", at.session_state["view"] == "search" and len(cards(at)) > 0)

# expert mode
at.sidebar.toggle[0].set_value(True); at.run()
check("expert mode renders without exception", not at.exception, at.exception)
check("expert tabs present", len(at.tabs) == 4, f"{len(at.tabs)} tabs")
check("expert slider present", len(at.sidebar.slider) == 1)
at.sidebar.slider[0].set_value(0.8); at.run()
search(at, "dragon kingdom", k=5)
state = at.session_state["search"]
check("weights applied (0.8/0.2)", abs(state["cfg"]["title_weight"] - 0.8) < 1e-9 and abs(state["cfg"]["description_weight"] - 0.2) < 1e-9,
      f"{state['cfg']['title_weight']}/{state['cfg']['description_weight']}")
check("expert search w/ custom weights OK", not at.exception and len(state["results"]) > 0)
check("query analysis metrics present", any("Search execution time" in m.label for m in at.metric))
at.text_input(key="term_inspector").set_value("dragons"); at.run()
check("term inspector works", not at.exception)
# BM25 in expert with custom params
at.number_input(key="bm25_k1").set_value(2.0); at.run()
search(at, "dragon kingdom", model="BM25", k=5)
check("BM25 custom params OK", not at.exception and at.session_state["search"]["cfg"]["k1"] == 2.0)
# term detail selectbox
check("no exceptions in detail tables", not at.exception)

check("index built exactly once across all interactions", builds["n"] == 1, f"builds={builds['n']}")
print("\nFAILED:", check.failed)

sys.exit(1 if check.failed else 0)
