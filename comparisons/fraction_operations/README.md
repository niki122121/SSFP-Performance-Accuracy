# Fraction (Frac.) — benchmark provenance

- Upstream: [resurgencelabs/fraction](https://github.com/resurgencelabs/fraction).
- Upstream advertises an MIT license (see [LICENSE](https://github.com/resurgencelabs/fraction/blob/main/LICENSE)).
- Each runnable Fraction benchmark includes the same local `src/fraction.nr` module, copied from the supplied benchmark archive instead of using a Git dependency.

The known compatibility edit changes the five public constants `MAX`, `MIN`, `ZERO`, `ONE` and `NEGATIVE_ONE` from `pub comptime global` to `pub global`, allowing them to be accessed from runtime code under the newer Noir compiler. Their values and types are unchanged.
