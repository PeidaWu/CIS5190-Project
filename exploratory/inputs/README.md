# Input files

The analysis requires the following original files:

- `news_headline_crawlers.zip`: team-collected article URLs and paired listing headlines.
- `url_train.csv`: course-provided training URLs, used only for overlap auditing.

Obtain these files from authorized team and course sources. Raw inputs and row-level reference records are not tracked in Git; redistribution requires permission.

From the `exploratory/` directory, restore all required local files from an authorized complete archive:

```bash
python restore_local_data.py /path/to/naiwa_exploratory_full_local.zip
```

The script checks file sizes and SHA-256 fingerprints against `LOCAL_DATA_MANIFEST.json`. It refuses conflicting files. Newly collected data cannot substitute for the original reference records in `verify`.
