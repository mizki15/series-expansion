"""Run from csd with PYTHONPATH=src python experiments/check_shifted.py."""
from csd.hamming_shift import certificate

print("m,shifted_ideals,crossing,smallest_intermediate_gap")
for m, count, crossing, gap in certificate(60):
    print(m, count, crossing, gap if gap is not None else "", sep=",")
