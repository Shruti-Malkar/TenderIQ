import sys
sys.path.insert(0, "src")
from retrieval.retriever import load_chunks, filter_by_bid, get_chunk_text

chunks = filter_by_bid(load_chunks(), "GEM/2026/B/8232562")
wanted = {"00006", "00007", "00008", "00009", "00013"}
for c in chunks:
    cid = c["chunk_id"]
    if cid[-5:] in wanted:
        print("=" * 70)
        print(cid[-11:], "pages", c.get("page_start"), "-", c.get("page_end"))
        print(repr(get_chunk_text(c)))
        print("structured_fields:", c.get("structured_fields"))