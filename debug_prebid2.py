"""
Show how the pre-bid date/time/venue is stored for ONE tender.

Run from the project folder (same place you ran debug_prebid.py):

    python debug_prebid2.py GEM/2026/B/XXXXXXX

Send me the whole output.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE / "src", HERE.parent / "src", HERE.parent.parent / "src"):
    sys.path.insert(0, str(p))

try:
    from retrieval.retriever import load_chunks, filter_by_bid, retrieve, get_chunk_text
except Exception:
    from retriever import load_chunks, filter_by_bid, retrieve, get_chunk_text  # type: ignore

import src.generation.rag  # noqa: E402

bid = sys.argv[1] if len(sys.argv) > 1 else input("Bid number: ").strip()

PRE = re.compile(r"pre[\s\-\u2010-\u2015_.]*bid", re.I)
DATE = re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}")
VENUE = re.compile(r"venue", re.I)

chunks = filter_by_bid(load_chunks(), bid)
print(f"\nBid {bid}: {len(chunks)} chunks\n")


def heads(c):
    return f"section={c.get('section_title')!r} | sub={c.get('subsection_title')!r} | field={c.get('field')!r}"


print("=" * 80)
print("1) CHUNKS WITH PRE-BID / VENUE IN TEXT OR HEADING (full text, trimmed)")
print("=" * 80)
for i, c in enumerate(chunks):
    t = get_chunk_text(c)
    h = heads(c)
    if PRE.search(t) or PRE.search(h) or VENUE.search(t) or VENUE.search(h):
        print(f"\n--- #{i} id=...{str(c.get('chunk_id'))[-11:]} pages={c.get('page_start')}-{c.get('page_end')}")
        print("   ", h)
        print("    text:", repr(t[:1200]))

print("\n" + "=" * 80)
print("2) CHUNKS CONTAINING A STANDALONE DATE-TIME LINE (e.g. 07-11-2026 11:00:00)")
print("=" * 80)
line = re.compile(r"(?m)^[ \t|]*\d{1,2}[-/]\d{1,2}[-/]\d{4}[^\n]{0,40}$")
for i, c in enumerate(chunks):
    t = get_chunk_text(c)
    m = line.findall(t)
    if m:
        print(f"#{i} id=...{str(c.get('chunk_id'))[-11:]} pages={c.get('page_start')}-{c.get('page_end')} {heads(c)}")
        print("     lines:", m[:5])

print("\n" + "=" * 80)
print("3) WHAT retrieve() RETURNS AND WHAT THE EXTRACTOR GIVES")
print("=" * 80)
results = retrieve("pre bid meeting", selected_bid_number=bid)
for r in results:
    print(f"id=...{str(r.get('chunk_id'))[-11:]} score={r.get('score')} pages={r.get('page_start')}-{r.get('page_end')}"
          f" details={r.get('pre_bid_details')}")
print("\nextractor:", src.generation.rag._prebid_date_and_venue(results))
print(src.generation.rag.answer_prebid_meeting(results))
