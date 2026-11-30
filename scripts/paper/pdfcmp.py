#!/usr/bin/env python3
"""Compare PDFs byte for byte, ignoring the trailer /ID that PyMuPDF writes anew on every save.

Usage: pdfcmp.py <a.pdf> <b.pdf>      exit 0 when equal, 1 when they differ
       pdfcmp.py --sha <a.pdf>        print the sha256 of the PDF without its /ID (the form of data/paper/figures.sha256)
"""
import hashlib
import re
import sys


def norm(path):
    b = open(path, "rb").read()
    i = b.rindex(b"trailer")
    return b[:i] + re.sub(rb"/ID\[.*?\]>>", b">>", b[i:], flags=re.S)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--sha":
        print(hashlib.sha256(norm(sys.argv[2])).hexdigest())
        sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    same = norm(sys.argv[1]) == norm(sys.argv[2])
    print("EQUAL (ignoring /ID)" if same else "DIFF")
    sys.exit(0 if same else 1)
