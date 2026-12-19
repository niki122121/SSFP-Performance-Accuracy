# SSFP benchmark configurations

The SSFP library is supplied separately by the benchmark author. Place it in
`../Noir-SSFP/` relative to this folder (beside the top-level `benchmark.py`).

In addition to the original level-1 SOP projects, six static level-10 SOP
projects are included. They are named `ssfp_sum_of_products_{N}_reset_checked`
and `ssfp_sum_of_products_{N}_reset_unchecked`, for N in {10, 100, 1000}.
Both input initializations use `SSFP::init(10, ...)`; the arithmetic,
unknown metadata, zero-filled inputs, rounding flags, and output are unchanged.
The checked variants retain the existing `.check()` calls. The unchecked
variants omit them. No explicit reset call is added: the higher starting
level is intended to force normalization during each product.

Select these cases independently with:

```bash
python3 benchmark.py --library ssfp --operation sum_of_products --mode reset --list
python3 benchmark.py --library ssfp --operation sum_of_products --mode reset --output results_sop_reset
```

The runner records `operation=sum_of_products`, `mode=reset`, and the ordinary
`checks` field. These correspond to SSFP-CR (checked) and SSFP-UR (unchecked).
The original projects retain `mode=default` and level 1.
