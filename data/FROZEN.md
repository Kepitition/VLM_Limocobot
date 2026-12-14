# Frozen test list: still-image pilot, v1

Frozen: 2026-11-19, after a manual check of the boxes and a contact sheet.
Any change to either file means a new version and a new run:
write a new FROZEN.md with new hashes and say so in the run's report.

## Hashes

- objects.json sha256: 812079568fa777092c7a46ab7cb94e2633fdda47dcf4cdabded00331ff2fef87
- manifest.jsonl sha256: 922f9f4acefd8b832e66dd5fe46aa0eab4b6bb1afa4fc94303eeeb7ffb24c5a6

## Contents

- Items: 39 on 5 images (img_005 8, img_010 8, img_014 8, img_018 8, img_025 7)
- Objects with boxes: 38 (pixel boxes in the 640x480 images)
- Images: `data/images/` img_005, img_010, img_014, img_018, img_025 (Limo front camera, 640x480)

| category | items |
|---|---|
| direct | 10 |
| appearance | 5 |
| spatial | 4 |
| similar | 5 |
| paraphrase | 5 |
| absent | 10 |
| **total** | **39** |

Check: `python3 data/validate.py` prints OK, and `sha256sum` of both data files matches the hashes above.
