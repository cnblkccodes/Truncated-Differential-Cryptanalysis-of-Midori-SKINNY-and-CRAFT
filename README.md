# Truncated Differential Cryptanalysis of Midori, SKINNY and CRAFT

Source code for the paper

> C. Balıkçı and O. Kara, *Efficient Column-wise Computation of Truncated Differential Probabilities with Applications to Midori, SKINNY, and CRAFT*.

The repository contains the search algorithms used to compute truncated differential probabilities (Algorithms 1 and 2 of the paper and the searches built on them) and the experimental distinguishing and key-recovery attacks.

## Repository layout

```
Midori/
  Midori64/   Algorithms/  Attacks/
  Midori128/  Algorithms/
SKINNY/
  SKINNY64/   Algorithms/  Attacks/
  SKINNY128/  Algorithms/
CRAFT/
  Algorithms/  Attacks/
```

Each file is a single self-contained C program. The first lines of every file give the exact build command and any options.

## Algorithms

The same file names are used for every cipher (`<cipher>` is `midori64`, `midori128`, `skinny64`, `skinny128` or `craft`); not every program exists for every cipher.

| File | Purpose |
|---|---|
| `<cipher>_pair_probability.c` | Probability Pa of one truncated differential, computed with the meet-in-the-middle method (Algorithm 1) and checked against a forward-only computation. Input and output patterns are set in `main()`. |
| `<cipher>_pair_probability_trails.c` | Same as above, and additionally lists the ten most probable truncated characteristics and their share of Pa. |
| `<cipher>_max_deviation.c` | Search over all 65535 × 65535 input/output patterns (Algorithm 2), ranked by \|Pa/Pr − 1\|, in IEEE binary128. |
| `<cipher>_max_deviation_double.c` | Same search in double precision (faster, top 40 only). |
| `<cipher>_min_data.c` | Search over all patterns ranked by the data complexity of the distinguisher (binary128). |
| `midori128_min_data_mpfr.c`, `skinny128_min_data_mpfr.c` | Same, with 256-bit MPFR arithmetic for the 128-bit ciphers. |
| `<cipher>_dominant.c` | Probability Pdom of the dominant (most probable) truncated characteristic, ranked by Pdom/Pr, together with the total probability Pa. |
| `<cipher>_cost_count.c` | Data-complexity search that also counts the arithmetic operations of the dynamic programming. |

Most search programs accept `-DROUNDS=n` and can evaluate a single differential with
`-DCHECK_PAIR_ONLY -DCHECK_INPUT=0x.... -DCHECK_OUTPUT=0x....`.

## Attacks

| File | Attack |
|---|---|
| `midori64_distinguisher_6r.c` | 6-round Midori64 distinguisher |
| `midori64_key_recovery_7r_proc1..4.c` | 7-round Midori64 key recovery, four procedures |
| `skinny64_distinguisher_11r.c` | 11-round SKINNY-64-64 distinguisher |
| `skinny64_key_recovery_12r_proc1..4.c` | 12-round SKINNY-64-64 key recovery, four procedures |
| `craft_distinguisher_13r.c` | 13-round CRAFT distinguisher |
| `craft_key_recovery_14r_proc1..4.c` | 14-round CRAFT key recovery, four procedures |

Each attack compares the cipher with a random permutation (distinguishers) or ranks all key candidates (key recovery) over many random keys, and prints the experimental probability next to the theoretical one. The number of structures is the minimum given by the Chernoff bound unless set explicitly. Key-recovery results are also appended to a `*_results.txt` file. The four procedures of a key recovery share the same code and differ only in the differential and the cells used, as listed at the top of each file.

## Conventions

- **Pattern encoding.** A 16-bit pattern has one bit per cell; cell *i* corresponds to bit 15 − *i*, so `0x8000` means only cell 0 is active. For Midori each hexadecimal digit is a column; for SKINNY and CRAFT cell *i* = 4·row + column, so each hexadecimal digit is a row.
- **Rounds.**
  - Midori: `ROUNDS` is the number of rounds with MixColumns, so an *r*-round differential uses `ROUNDS = r − 1`.
  - SKINNY and CRAFT: `ROUNDS` is the number of rounds of the truncated differential itself; the one-round extensions at both ends used in the paper are not included.
  - CRAFT: `ROUNDS = n` means *n* MixColumns and *n* − 1 PN layers, since the last round of CRAFT has no PN.
- **Random probability.** Pr = 15^k / (2^64 − 1) for the 64-bit ciphers and 255^k / (2^128 − 1) for the 128-bit ciphers, where *k* is the number of active output cells.

## Requirements

- GCC (Linux, or MSYS2 UCRT64 on Windows); OpenMP is optional for the searches and needed for the attacks.
- `libquadmath` for the binary128 programs.
- GMP and MPFR for the `*_mpfr.c` programs.
- SSSE3 for the CRAFT key-recovery programs (`-mssse3`).
- On Windows the attack programs need `-lbcrypt` for the operating-system random number generator.

Example:

```
gcc -O3 -std=gnu11 -fopenmp skinny64_max_deviation.c -lquadmath -lm -o skinny64_max_deviation
./skinny64_max_deviation
```

## License

MIT License; see [LICENSE](LICENSE).
