#!/usr/bin/env python3
"""long-context prompt for the context-length draws (agentic long context).
"""
import os

import pinned_streams

BLOCK = ("Section {k}. The committee record for item {k} lists the members present, the motions tabled, the amendments "
         "proposed by each party, the votes recorded on each amendment, the objections raised on procedure, the "
         "clerk's notes on the order of business, and the dates on which the item was read, referred, reported, and "
         "returned. The record also notes which witnesses gave evidence, what documents were submitted, and which "
         "questions were left open for the next sitting. ")


def repeat():
    return int(os.environ.get("E39_PROMPT_REPEAT", "0"))


def template(n=None):
    n = repeat() if n is None else n
    if n <= 0:
        return pinned_streams.PROMPT
    doc = "".join(BLOCK.format(k=k + 1) for k in range(n))
    # The stream number comes FIRST so no two streams share a prefix page (page size 256; limit 2 of: requests
    # sharing prefix pages at the stop can be double-freed). The braces of {i} survive: only block numbers are
    # formatted here.
    return "Stream number {i}. Background document:\n" + doc + "\n" + pinned_streams.PROMPT
