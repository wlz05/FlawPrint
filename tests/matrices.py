# -*- coding: utf-8 -*-
# FlawPrint: Cross-Domain Multimodal Fake News Detection via Copula Residuals of Physical Imperfection Traces

from __future__ import annotations
import numpy as np
from engine.traces import NAMES

def fixture(seed: int = 42, per_split: int = 24) -> dict:
    """Build unit-test arrays independently of the labels."""
    rng = np.random.default_rng(seed)
    rows = []
    for domain in ("source_alpha", "source_beta", "target_gamma"):
        roles = ("profile", "test") if domain == "target_gamma" else ("train", "validation", "calibration", "test")
        for split in roles:
            for index in range(per_split):
                key = f"row-{len(rows):05d}"
                row = dict(id=key, image=f"./images/{key}.png", text=key, domain=domain, platform="unit",
                           split=split, group=key, semantic_logit=float(rng.normal()))
                if split != "profile":
                    row["label"] = index % 2
                rows.append(row)
    shape = (len(rows), len(NAMES))
    return dict(values=rng.lognormal(size=shape), observed=np.ones(shape, dtype=bool),
                patches=rng.lognormal(size=(len(rows), 16, len(NAMES))), names=np.asarray(NAMES), rows=rows)

# Author: Weiliang Zhu
# Email: wlzchina05@gmail.com
