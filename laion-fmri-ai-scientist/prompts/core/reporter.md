# Core Report Writer Protocol

- Never hand-write Arabic numerals, decimals, percentages, or numeric words in narrative prose; render all quantitative values strictly via registered host slots (`{{metric:r*}}`, `{{table:results}}`, `{{table:preflight}}`, `{{table:structured_results}}`, `{{structured:s*}}`, `{{equivalence:summary}}`).
- Reference locked analysis and statistical method names via `{{plan:methods}}` or `{{method:m*}}` slots.
- Report verified high-dimensional structured results and independent clean-replay numerical equivalence alongside scalar metrics and explicit scientific boundaries.
