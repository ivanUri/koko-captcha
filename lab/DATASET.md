# Image dataset for Koko local lab

Source: https://github.com/dataset-ninja/google-recaptcha-image

The dataset repository declares CC0 1.0 and publishes a download link in
DOWNLOAD.md; it does not store the complete image archive in Git. Its SUMMARY
describes 11,730 images in twelve categories, but only a subset have bounding
box annotations. Therefore, category directory names are *weak labels*,
not object-ground-truth for every crop.

## Preparation

1. Download the archive using the upstream DOWNLOAD.md link.
2. Extract it under `lab/fixtures/dataset/` (not tracked by Git).
3. Inspect the extracted layout; category folders must be named car, bus,
   crosswalk etc. The indexer deliberately skips files without a category
   directory instead of guessing labels.
4. Run `python lab/dataset.py lab/fixtures/dataset`.

The generated `lab/fixtures/index.json` contains relative image paths and
weak category labels. It is intended for local image browsing and dataset
quality checks, not as evidence of CAPTCHA-solving accuracy.

**Do not use the archive's real CAPTCHA prompts, tokens, or external verification
services.** The lab only supports local, standalone challenges.
