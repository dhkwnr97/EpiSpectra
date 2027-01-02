# Time and memory of a run of the reference size

Measured on 2027-01-02 in the Linux development environment (4 cores, 15 GB of memory, Python 3.11) with

```
uv run --extra dev --extra research pytest -o addopts="" -m perf tests/integration/test_perf.py -q
```

One run. The input is synthetic (fixture `perf_cfg`): 8 chromosomes of 20 Mb, 95,000 variants, 300 loci 520 kb apart with 250 variants of nearly equal z each. The lookups go to the fake backend in the same process, so the time of the network is not in these numbers. The annotation bundle is the small synthetic one.

| Stage | Seconds | Peak memory of the process so far (MB) |
| --- | --- | --- |
| m0 | 0.9 | 431 |
| m1_bf | 0.2 | 431 |
| m3 | 0.3 | 431 |
| m4 | 0.3 | 433 |
| m1_pass1 | 0.3 | 452 |
| m2_lookup | 11.9 | 815 |
| m5 | 0.4 | 815 |
| m2_motifs | 0.3 | 815 |
| m2_live | 0.7 | 815 |
| m6 | 7.1 | 815 |
| All stages | 22.4 | 815 |

Size of the run: 300 loci, 60,000 lookups (the limit `max_lookups`), 2,005,905 stored tracks, 500 cards and 300 locus reports; the run directory takes 49 MB.

Limits of the test, provisional for the development environment: 1,800 s and 8,192 MB. Both are met.

Not measured here: the rate of the AlphaGenome service, a run on a real genome and the full bundle, and the user's desktop (Task 35).
