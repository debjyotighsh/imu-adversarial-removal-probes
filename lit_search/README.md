# Documented literature search (Appendix B)

OpenAlex search of 27 November 2026 with fixed Boolean strings (`openalex_search.py`, `search_log.json`), one screener.
Every screening decision is listed with its reason: `screening_stage0.csv` (EEG rule), `screening_stage1.csv` (titles),
`screening_stage2.csv` (abstracts), `fulltext_assessment.csv` (full texts); flow counts in `prisma_counts.json`.
Abstracts and the raw API pages are not redistributed (the abstracts are the publishers' text); rerun
`openalex_search.py` to fetch them. The decision scripts reproduce the CSV files from those records.
