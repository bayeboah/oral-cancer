# Datasets and partitions

The two datasets are fitted and assessed separately. Images are not distributed
with this repository. Obtain them from the original providers and preserve their
original filenames and content.

- Rahman: [Mendeley Data](https://data.mendeley.com/datasets/ftmp4cvtmb/2).
- ORCHID: [public training archive](https://zenodo.org/records/12636426).

The final local inventory contains 1,194 retained Rahman images (275 normal,
919 OSCC) and 8,055 retained ORCHID images (1,045 normal, 7,010 OSCC). Curation
exclusions and exact content hashes are recorded in `cv_manifests_v1/`.

Expected layout, relative to the repository root:

```text
data/
├── processed_eval/Rahman_Full/
│   ├── Normal/
│   └── OSCC/
└── processed_train/
    ├── Normal/
    └── OSCC/
```

The ORCHID classification subset combines the differentiated OSCC categories;
OSMF is outside this binary task. Its official validation and test archives were
not used in these final within-dataset runs. The local source mapping is documented
in `cv_preparation/orchid_grouping_evidence.txt` and associated CSV records.

Rahman uses acquisition-block proxies. ORCHID uses reviewed source/patient-token
proxies. Neither grouping is a clinically authenticated patient crosswalk. Preserve
the supplied manifests when reproducing the completed study; do not recreate
image-level random splits.

For images at another location, use `--data-root` with the dataset class-directory
root. Do not bypass content or manifest verification if the source copy differs.
