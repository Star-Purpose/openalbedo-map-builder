# Working on the map builder

This repository builds the OpenAlbedo Maps files and publishes them to the Hugging Face dataset
`StarPurpose/openalbedo-world-map`. It is not open source; outside contributions are not accepted.

## Where things are

| Folder | What |
|---|---|
| `.github/workflows/` | the daily and weekly builds (`expand_world_map.yml` runs the others) |
| `scripts/` | one script per kind of map file, plus publishing and checks |
| `infrastructure/sovereign_tiles/` | the Planetiler region build |
| `openalbedo/` | the small part of the OpenAlbedo package the builds need |
| `data/` | region lists and shapes |

## Making a change

1. Make a branch, change the scripts, and run a script's `--help` to check it loads.
2. Push and open a pull request; a founder reviews it.
3. After merging, run **Build OpenAlbedo Maps** by hand with `single-region` on a small region
   (for example `europe/andorra`) before the next daily run.

## Secrets the builds use

`HF_TOKEN_ANKITA`, `HF_TOKEN_JIBITESH` (Hugging Face write tokens) and `HF_DATASET_REPO`.
Never print them, and never add a workflow that runs on pull requests from forks.
