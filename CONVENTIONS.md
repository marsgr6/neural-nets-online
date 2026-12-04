# Authoring conventions

Rules every notebook, lab, assignment and manual chapter in this repository follows. They exist so the course reads as one piece of work.

## Language and voice

- American English. Keep accepted technical terms (ReLU, softmax, backpropagation, IoU).
- Direct, precise and restrained (see the author's academic style guide). State what a cell does and what the output shows. Avoid filler ("It is worth noting that…"), hype ("powerful", "revolutionary") and vague claims ("the model performs well"): name the metric, the split and the value.
- Distinguish what a model **can represent** from what training **finds**, prediction from explanation, and association from causation.
- Introduce every equation with a sentence that says what it represents, and define each symbol.
- Short paragraphs. Use a longer sentence only when it carries one connected idea.

## Notebook structure

1. Title cell: `# Title`, then one line `**Week N · Neural Networks Online**`, then 2–4 sentences on what the notebook covers and a bullet list of learning objectives.
2. `## 0 · Setup` with all imports and a seed cell (`keras.utils.set_random_seed(42)` and/or `np.random.default_rng(42)`).
3. Numbered sections `## 1 · …`, `## 2 · …`. Subsections `###`.
4. Teaching devices, used sparingly and consistently:
   - `🔎 **Observe**`: questions about an output the student has just produced.
   - `# TODO`: code the student writes (labs and assignments only).
   - `> **Key idea.**` blockquote for the one sentence the student should remember from a section.
   - `> **Common mistake.**` blockquote for a pitfall.
   - No other emojis, and none in headings.
5. Closing section `## Summary` (3–6 bullets) and `## References` where relevant.

## Code

- Python 3.12, **Keras 3 with the TensorFlow backend** (`import keras`, `from keras import layers`). No `tensorflow.keras`, no `keras.layers.experimental`, no `tf.compat.v1`, no `model.fit_generator`, no `lr=` (use `learning_rate=`), no `.h5` saving (use `.keras`).
- Use PyTorch only where a library requires it (PyPOTS for SAITS).
- scikit-learn ≥ 1.5 APIs (`sparse_output=` in `OneHotEncoder`, no `plot_confusion_matrix`; use `ConfusionMatrixDisplay`).
- Data: use the local copy when the repository is cloned, otherwise the raw GitHub URL (so notebooks also work in Colab):
  ```python
  import os
  DATA = "../data/" if os.path.isdir("../data") else "https://raw.githubusercontent.com/marsgr6/neural-nets-online/main/data/"
  df = pd.read_csv(DATA + "breast_cancer.csv")
  ```
  Large files are gzipped (`IMDB_Dataset.csv.gz`; pandas reads it directly).
- Every notebook must run top to bottom in Colab on a CPU runtime in reasonable time (target < 10 min, unless a cell is explicitly marked as optional/GPU). Reduce epochs or subsample if needed and say so.
- Fix seeds; when a result depends on initialization, report mean ± SD over seeds.
- Split before any fitted preprocessing; fit scalers/encoders on the training set only (use `Pipeline` where possible).
- Plot labels, titles and legends in English.
- Each notebook starts with a pip cell only for packages Colab does not include (e.g. `%pip install -q pypots`), with versions pinned when the API is fragile.

## Files

- Lecture notebooks: `weekN/NN_topic.ipynb` (e.g. `week1/01_from_neurons_to_mlp.ipynb`).
- Labs: `labs/`. Assignments: `assignments/assignment_N.ipynb`.
- Lab solutions: solved notebooks in `instructor/` (git-ignored). `tools/build_site.py` publishes only their HTML version, to `html/solutions/`; list a new one in its `SOLUTIONS` dictionary.
- Notebooks are committed **with outputs** from a clean run.
- The course site (GitHub Pages, `https://marsgr6.github.io/neural-nets-online/`) is served from the `main` branch root. After changing a notebook, the README or `labs/*.md`, rebuild it and commit the result:
  ```bash
  python tools/build_site.py
  ```
  This writes an HTML version of each notebook and Markdown page to `html/` (same folders as the sources) and the home page `index.html` from `README.md`. Do not edit these files by hand.
- In `README.md`, link each notebook to its HTML page on the site, with `.ipynb` and Colab links beside it.
