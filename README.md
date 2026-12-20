# StandEdge

Bachelor project, which focuses on the exploration of using supervised learning, to assist forest delineation.

The sources of underlying imagery are tested, but only orthophotos are used in the final system.

The system utilizes a pretrained frozen DINOv3 as feature extractor, which a trained decoder then uses to predict boundaries and distance-to-edge. The post processing utilizes a marker-based watershed that turns them into polygons.

The repo also includes the code for the baseline (DINO-only merge), the metrics, and the data exploration. The comparison method (hierarchical watershed) and the baseline with canopy height are included as commented-out code.


The reported model was trained with an earlier version of the training script;
`sections/train.py` is the cleaned-up version of it. It has been tested and gives the same output as the reported results.


## Structure of the repo

```
sections/            # The system
  __main__.py        # Entry point (fetch, fold, predict)
  data.py            # Extracts the two types of stored data and reformats them to the same data class
  imagery.py         # Fetches the orthophoto mosaic, which corresponds to the forest areas
  dino_extractor.py  # Loads the DINOv3 model, extracts and saves features
  heights.py         # Fetches elevation tiles, canopy height (only for the commented-out code)
  dataset.py         # Defines grids, training targets, folds and the train/validation split
  decoder.py         # Decoder (FCNHead) and Tanimoto loss function
  train.py           # Main training loop
  segment.py         # Inference, StandEdge, tuning (hierarchical watershed commented out)
  baselines.py       # Baseline without canopy height (the version with it is commented out)
  evaluate.py        # Metrics
  polygons.py        # Labels to GeoJSON, validity check
analysis/            # The report's analyses, from the data and the saved runs
  __main__.py        # Entry point (results, data, figures)
  common.py          # Shared loading: forests, saved runs, every method's labels and settings
  results.py         # Chapter 5 and Appendix D: scores, bootstrap, boundary types, requirements
  data_chapter.py    # Chapter 3 and Appendix B: stand maps, orthophotos, elevation model
  figures.py         # Figures 3.1-3.4, B.1, 5.1
config.toml          # All configuration
out/                 # Everything the code writes (not in git)
  runs/<fold>/       # python -m sections fold: model.pt, settings.json, scores, maps/, geojson/
  results/<run>/     # python -m analysis results: CSVs
  data/              # python -m analysis data: CSVs
  figures/           # PNGs
```

Sources are listed at the top of each file.

## Usage

```bash
pip install -r requirements.txt

# the system
python -m sections fetch                              # orthophoto and features for every forest
python -m sections fold --test-estate <estate id>     # one development fold -> out/runs/<estate id>/
python -m sections fold --final                       # final test (Gammelskov, Hinge, Rosenborg) -> out/runs/final/
python -m sections predict --checkpoint <model.pt> --area <forest id> --out sections.geojson   # prints the time (NFR-2)

# the report's analyses (from the runs in out/runs/, see config.toml [analysis])
python -m analysis results                            # Chapter 5 and Appendix D -> out/results/<run>/*.csv
python -m analysis data                               # Tables 3.2-3.5, B.1-B.3, Figures 3.1-3.4, B.1
python -m analysis figures                            # Figure 5.1
```

With the report's frozen checkpoint, `predict` needs `--h 0.2 --min-area-ha 0.1`.

Requires a Datafordeler API key in `DATAFORDELEREN_TOKEN` (environment or `.env`), the DINOv3 weights
(`facebook/dinov3-vitl16-pretrain-sat493m` on Hugging Face) in `data.backbone_dir`, and the forest data in
`data.local_dir` (private, not included).


## License notice
Built with DINOv3. The DINOv3 weights are not included and are subject to the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).