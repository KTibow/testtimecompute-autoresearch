"""The deliverable: recommend(lot) -> controls for a new feed lot. See README.md ("Deliverable").

This stub is the plant's standing recipe (SOP). It scores 0 by definition: credit measures improvement over it.
"""

SOP = {SOP_JSON}


def recommend(lot: dict) -> dict:
    """`lot` is a QC descriptor as in data/public_lots.json. Return a dict of control settings (missing controls take
    their SOP value)."""
    x = dict(SOP)
    x["cat_g_L"] = round(1.5 + 0.12 * lot["sulfur_ppm"], 2)    # SOP catalyst dosing from the sulfur assay
    return x
