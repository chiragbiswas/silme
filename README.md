# Silmë

An interpretable embedding pipeline and interactive 3D atlas for Quenya. Explore 798 words by sound, meaning, or ancestry, and test how well a learned mapping finds related Sindarin words.

## Explore

Clone the repository and open [embeddings/index.html](embeddings/index.html) in a browser with WebGL. The pages run offline with the bundled libraries. Keep the repository directories together.

- **[Feature atlas](embeddings/index.html)** — Select Sound, Meaning, or Etymology and click **Update map**. Drag to rotate, scroll to zoom, and select a word to inspect its features and nearest neighbors. The browser recomputes the clusters and projection locally.
- **[Word atlas](index.html)** — Explore a curated sample of 191 entries and 18 word families. Select a word to see documented family links and compare sound and meaning groups.
- **[Quenya → Sindarin](cognates/index.html)** — Compare five retrieval methods and inspect predicted and documented relationships as 3D arrows.

## How the feature atlas works

The [extractor](embeddings/prepare.py) selects late Quenya entries with a reference, a gloss, a semantic category, and a derivation path to a recorded primitive root. Of 1,415 eligible entries with a category, 798 have a recorded root.

The [model](embeddings/model.js) represents each word in three feature spaces. Sound uses 17 spelling-derived features as a proxy for pronunciation. Meaning uses Eldamo’s domain, category, and part of speech. Etymology uses a normalized vector of recorded roots.

Ward hierarchical clustering groups the words in the selected space. UMAP projects them into three dimensions. Neighbor rankings use the full feature space. Cluster names describe traits that are more frequent in the group than across the sample.

## Cognate experiment

The [experiment](cognates/experiment.py) holds out each of 188 connected word families in turn. It ranks 714 Sindarin spellings for 290 Quenya entries using spelling features alone. A ridge regression model predicts the change from a Quenya vector to a Sindarin vector.

With alphabetical tie-breaking, the learned mapping retrieved a documented relative among the first five candidates for 179 entries, compared with 159 for normalized edit distance. These are retrieval results for the recorded links in this sample. Missing links can conceal genuine relatives.

## Rebuild

The generated pages and extracted data are included. To regenerate the feature atlas from the included data, run `node embeddings/build.cjs` with Node.js 22 or later.

To rebuild the other two pages, use Python 3.9–3.11 in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python cognates/experiment.py
```

To repeat the extraction, download the [pinned Eldamo XML](https://raw.githubusercontent.com/pfstrack/eldamo/35c48268993dcab6365c731d7b04883f3166a644/src/data/eldamo-data.xml) and pass its local path to `python embeddings/prepare.py` and `python cognates/extract.py` before rebuilding those pages.

## Sources

Lexical data and root glosses are adapted from Paul Strack’s [Eldamo](https://eldamo.org/), version 0.8.14, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project selects entries, shortens some definitions, and derives numerical features and relationships from the source data.

The interactive pages use [Plotly.js](https://plotly.com/javascript/) and [UMAP-JS](https://github.com/PAIR-code/umap-js). Their licenses are included in [vendor](vendor/) and [embeddings](embeddings/UMAP-LICENSE.txt).
