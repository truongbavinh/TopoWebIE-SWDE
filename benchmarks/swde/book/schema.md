# Schema — SWDE Book

**Entity:** page-level record

## Fields
- **title**: string
- **author**: string
- **isbn13**: string
- **pub**: string
- **date**: string

## Normalization
- Strip boilerplate and repeated nav/footer.
- Prefer the primary content block.
- Collapse whitespace; keep ASCII punctuation.
- Retain units/currency if present (do not infer).
