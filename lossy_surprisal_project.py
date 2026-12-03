import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lossy surprisal project

    Load and inspect the Natural Stories `words.tsv` file. This notebook expects to run with a local Python kernel that can access the file path below.
    """)


@app.cell
def _():
    from pathlib import Path
    import pandas as pd

    words_path = Path.cwd() / "naturalstories data set" / "words.tsv"

    if not words_path.is_file():
        raise FileNotFoundError(f"Could not find words.tsv at: {words_path}")

    words = pd.read_csv(words_path, sep="\t", header=None, names=["identifier", "word"])
    print(f"Loaded {len(words):,} rows and {words.shape[1]} columns")
    print(words.dtypes)
    print(f"Missing values: {int(words.isna().sum().sum())}")
    words.head(20)
    return Path, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In a memory state, each context word at distance d from the target (the previous word has d = 1) is kept independently with probability ρ(d) = e^(−d/λ)and erased otherwise. Erased words are simply deleted from the context.
    """)


@app.cell
def _():
    # Exercise 1. a. Plot ρ(d) for λ ∈ {1, 2, 4, 8}. For each value, at what distance is a word kept with probability 1/2?
    # Can the word just before the target be erased?
    import math
    import matplotlib.pyplot as plt
    lambdas = [1, 2, 4, 8]
    distances = [d / 10 for d in range(101)]
    _fig, _ax = plt.subplots(figsize=(8, 5))
    for _lam in lambdas:
        _ax.plot(distances, [math.exp(-d / _lam) for d in distances], label=f'λ = {_lam}')
    _ax.axhline(0.5, color='black', linestyle='--', linewidth=1, label='ρ(d) = 1/2')
    _ax.scatter([lam * math.log(2) for lam in lambdas], [0.5] * len(lambdas), color='black', zorder=5)
    _ax.set(title='Lossy context retention probability', xlabel='Distance d', ylabel='ρ(d)')
    _ax.set(xlim=(0, 10), ylim=(0, 1.05))
    _ax.grid(alpha=0.25)
    _ax.legend()
    plt.show()
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Interpretation
    ![Retention probability plot](attachment:image.png)

    `Retention probability plot`

    Solve $e^{-d/\lambda}=1/2$:

    \[
    d=\lambda\ln 2
    \]

    | $\lambda$ | Exact half-retention distance | First integer distance below 1/2 |
    |---|---:|---:|
    | 1 | 0.693 | 1 |
    | 2 | 1.386 | 2 |
    | 4 | 2.773 | 3 |
    | 8 | 5.545 | 6 |

    For distance $d=1$:

    - The previous word can be erased.
    - Erasure probability is $1-e^{-1/\lambda}$.

    | $\lambda$ | Retention probability | Erasure probability |
    |---|---:|---:|
    | 1 | 0.3679 | 0.6321 |
    | 2 | 0.6065 | 0.3935 |
    | 4 | 0.7788 | 0.2212 |
    | 8 | 0.8825 | 0.1175 |

    I also added the plot code to `lossy_surprisal_project.ipynb`.

    The probability of retaining a word at distance $d$ is $\rho(d)=e^{-d/\lambda}$. Setting this equal to $1/2$ gives the half-retention distance:

    $$d=\lambda\ln 2$$

    | $\lambda$ | Half-retention distance $d=\lambda\ln 2$ | First integer distance with $\rho(d)\leq 1/2$ |
    |---:|---:|---:|
    | 1 | 0.693 | 1 |
    | 2 | 1.386 | 2 |
    | 4 | 2.773 | 3 |
    | 8 | 5.545 | 6 |

    Distances are integer-valued for words; the exact half-retention distance is generally between two word positions. The integer column therefore gives the first position at or below 50% retention.

    Yes, the word immediately before the target can be erased. It is at $d=1$, so its retention probability is $e^{-1/\lambda}$ and its erasure probability is $1-e^{-1/\lambda}$:

    | $\lambda$ | Retention at $d=1$ | Erasure at $d=1$ |
    |---:|---:|---:|
    | 1 | 0.3679 | 0.6321 |
    | 2 | 0.6065 | 0.3935 |
    | 4 | 0.7788 | 0.2212 |
    | 8 | 0.8825 | 0.1175 |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 1. b. Full surprisal

    Compute GPT-2 small surprisal for every word in Natural Stories. A word's score is the sum of its subword-token surprisals in bits. Context resets for each story and includes up to the preceding 200 words (the project convention). The output CSV includes the subword-token split for inspection.
    """)


@app.cell
def _(Path, pd):
    import sys
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    project_root = Path.cwd()
    stories_path = project_root / 'naturalstories data set/naturalstories_RTS/all_stories.tok'
    cached_gpt2 = Path.home() / '.cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e'
    model_path = cached_gpt2 if cached_gpt2.is_dir() else 'gpt2'
    sys.path.insert(0, str(project_root / 'scripts'))
    from compute_lossy_surprisal import surprisal_batch
    stories = pd.read_csv(stories_path, sep='\t').sort_values(['item', 'zone'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        raise RuntimeError('This full-corpus run is very slow on CPU; run Run_lossy_surprisal_in_Colab.ipynb with a GPU.')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=cached_gpt2.is_dir())
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=cached_gpt2.is_dir()).to(device).eval()
    records = []
    for item, story in stories.groupby('item', sort=True):
        story = story.sort_values('zone').reset_index(drop=True)
        _story_words = story['word'].astype(str).tolist()
        for start in range(0, len(_story_words), 256):
            stop = min(start + 256, len(_story_words))
            targets = _story_words[start:stop]
            contexts = [_story_words[max(0, index - 200):index] for index in range(start, stop)]
            scores = surprisal_batch(tokenizer, model, contexts, targets, device, batch_size=4)
            for offset, (target, score) in enumerate(zip(targets, scores)):
                target_ids = tokenizer.encode(' ' + target, add_special_tokens=False)
                records.append({'item': int(item), 'zone': int(story.loc[start + offset, 'zone']), 'word': target, 'surp_full': float(score), 'subword_tokens': ' | '.join(tokenizer.convert_ids_to_tokens(target_ids))})
    surp_full = pd.DataFrame(records)
    if len(surp_full) != len(stories) or surp_full['surp_full'].isna().any():
        raise RuntimeError('Full-surprisal output is incomplete')
    output_path = project_root / 'naturalstories_surprisal_full.csv'
    surp_full.to_csv(output_path, index=False)
    print(f"Scored {len(surp_full):,} words across {surp_full['item'].nunique()} stories on {device}")
    print(f'Saved: {output_path}')
    surp_full.loc[(surp_full['item'] == 1) & surp_full['zone'].isin([10, 127]), ['item', 'zone', 'word', 'subword_tokens', 'surp_full']]
    return project_root, sys


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Surprisal computation completion report

    The full-surprisal computation completed locally with GPT-2 small. Context was reset at the start of each Natural Stories story and used up to the preceding 200 words. Each word's surprisal is the sum of its subword-token surprisals, in bits.

    - **Words scored:** 10,256 across **10 stories**
    - **Output validation:** no missing surprisal values and no duplicate story/zone entries
    - **Output file:** `naturalstories_surprisal_full.csv` in the project root
    - **Tokenization checks:** `England,` → `ĠEngland | ,` (4.5876 bits); `boar's` → `Ġbo | ar | 's` (22.8866 bits)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (c) Compute lossy surprisal for λ ∈ {1, 2, 4, 8} (surp lam1, . . . , surp lam8) with S = 20 samples and a context limited to the last 20 words. Check on a few words that lossy surprisal gets close to full surprisal as λ grows. Is lossy surprisal larger than full surprisal for every word? On average?
    """)


@app.cell
def _(project_root, sys):
    import subprocess
    lossy_output_path = project_root / 'naturalstories_surprisal_lossy.csv'
    subprocess.run([sys.executable, str(project_root / 'scripts/compute_lossy_natural_surprisal.py'), '--samples', '20', '--batch-size', '8', '--chunk-size', '64', '--full-scores', str(project_root / 'naturalstories_surprisal_full.csv'), '--output', str(lossy_output_path)], check=True)
    return lossy_output_path, subprocess


@app.cell
def _(display, lossy_output_path, pd):
    _lossy = pd.read_csv(lossy_output_path)
    lossy_columns = [f'surp_lam{lam}' for lam in (1, 2, 4, 8)]
    _summary = pd.DataFrame({'mean_lossy_surprisal': _lossy[lossy_columns].mean(), 'mean_difference_from_full': _lossy[lossy_columns].sub(_lossy['surp_full'], axis=0).mean(), 'fraction_greater_than_full': _lossy[lossy_columns].gt(_lossy['surp_full'], axis=0).mean(), 'words_greater_than_full': _lossy[lossy_columns].gt(_lossy['surp_full'], axis=0).sum()})
    display(_summary)
    examples = _lossy.loc[(_lossy['item'] == 1) & _lossy['zone'].isin([10, 127]), ['item', 'zone', 'word', 'surp_full', *lossy_columns]]
    display(examples)
    print('Rows where all four lossy scores exceed full:', int(_lossy[lossy_columns].gt(_lossy['surp_full'], axis=0).all(axis=1).sum()))
    print('Rows where at least one lossy score exceeds full:', int(_lossy[lossy_columns].gt(_lossy['surp_full'], axis=0).any(axis=1).sum()))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lossy-surprisal results

    The local computation completed for all 10,256 words in 10 stories. Each lossy score averages S = 20 sampled contexts containing only retained words from the preceding 20 words. The CSV has no missing scores or duplicate story/zone rows.

    | Predictor | Mean surprisal (bits) | Mean difference from full (bits) | Words greater than full |
    |---|---:|---:|---:|
    | Full | 5.511 | — | — |
    | λ = 1 | 14.774 | +9.262 | 10,189 / 10,256 (99.35%) |
    | λ = 2 | 12.171 | +6.660 | 10,043 / 10,256 (97.92%) |
    | λ = 4 | 10.308 | +4.797 | 9,787 / 10,256 (95.43%) |
    | λ = 8 | 8.924 | +3.413 | 9,500 / 10,256 (92.63%) |

    Lossy surprisal is **not greater than full surprisal for every word**: some words have equal or lower lossy scores. But it is greater on average for all four λ values. As λ grows, the mean absolute difference from full surprisal decreases (9.276, 6.710, 4.899, and 3.559 bits for λ = 1, 2, 4, and 8), consistent with the sampled context retaining more of the preceding 20 words. It does not converge to the 200-word full-context score exactly because the lossy context is capped at 20 words.

    Examples (full surprisal shown first):

    - `England,` (story 1, zone 10): 4.588 bits full; 20.814, 17.011, 10.623, and 8.217 bits for λ = 1, 2, 4, and 8.
    - `boar's` (story 1, zone 127): 22.887 bits full; 28.996, 25.154, 23.626, and 23.454 bits for λ = 1, 2, 4, and 8.

    For both checked examples, lossy surprisal approaches the full score as λ increases, though the 20-word context limit means the two need not match.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (d) Areas of interest. Read the UD parse and mark with aoi = 1 every verb (tag VB*) that has a
    nsubj or nsubjpass dependent to its left. Store the subject–verb distance (number of intervening
    words, punctuation excluded). Plot the distribution of distances: how many sites have a distance of 4 or more?
    """)


@app.cell
def _(Path, display, pd, plt, sys):
    project_root_1 = Path.cwd()
    sys.path.insert(0, str(project_root_1 / 'scripts'))
    from compute_lossy_surprisal import parse_ud_aoi
    _story_words = pd.read_csv(project_root_1 / 'naturalstories data set/naturalstories_RTS/all_stories.tok', sep='\t')[['item', 'zone', 'word']]
    aoi_sites = parse_ud_aoi()
    aoi_sites['aoi'] = 1
    natural_stories_aoi = _story_words.merge(aoi_sites[['item', 'zone', 'aoi', 'distance']], on=['item', 'zone'], how='left', validate='one_to_one')
    natural_stories_aoi['aoi'] = natural_stories_aoi['aoi'].fillna(0).astype(int)
    if natural_stories_aoi[['item', 'zone']].duplicated().any():
        raise RuntimeError('Duplicate Natural Stories item/zone rows')
    aoi_output_path = project_root_1 / 'naturalstories_aoi.csv'
    natural_stories_aoi.to_csv(aoi_output_path, index=False)
    distance_counts = aoi_sites['distance'].value_counts().sort_index()
    sites_ge_4 = int(aoi_sites['distance'].ge(4).sum())
    print(f'AOI sites: {len(aoi_sites):,}')
    print(f'Sites with distance >= 4: {sites_ge_4} ({sites_ge_4 / len(aoi_sites):.2%})')
    print(f'Saved word-level AOI table: {aoi_output_path}')
    _fig, _ax = plt.subplots(figsize=(9, 5))
    _ax.bar(distance_counts.index, distance_counts.values, color='steelblue')
    _ax.set(title='Natural Stories subject–verb distance at AOI verbs', xlabel='Intervening words (punctuation excluded)', ylabel='Number of AOI sites', xticks=range(int(distance_counts.index.min()), int(distance_counts.index.max()) + 1))
    _ax.grid(axis='y', alpha=0.25)
    aoi_plot_path = project_root_1 / 'naturalstories_aoi_distance_distribution.png'
    _fig.savefig(aoi_plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved distance plot: {aoi_plot_path}')
    display(natural_stories_aoi[natural_stories_aoi['aoi'] == 1].head(10))
    return (project_root_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![Natural Stories AOI distance distribution](attachment:image.png)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### AOI distance results

    The UD parse yields **928** AOI verbs. **101 sites (10.88%)** have a subject–verb distance of at least 4 words, excluding punctuation.

    | Intervening words | AOI sites |
    |---:|---:|
    | 0 | 494 |
    | 1 | 226 |
    | 2 | 77 |
    | 3 | 30 |
    | 4 | 16 |
    | 5 | 19 |
    | 6 | 14 |
    | 7 | 15 |
    | 8 | 6 |
    | 9 | 5 |
    | 10 | 4 |
    | 11 | 6 |
    | 12 | 5 |
    | 13 | 2 |
    | 14 | 3 |
    | 15 | 2 |
    | 16 | 1 |
    | 21 | 1 |
    | 22 | 2 |

    The code cell above plots this distribution and saves the complete word-level table as `naturalstories_aoi.csv` and the plot as `naturalstories_aoi_distance_distribution.png` in the project directory.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### StructuralCost AOIs

    StructuralCost identifies the main verb and subject in each sentence with `root_i` and `nsubj_i`. Mark the main-verb word as `aoi = 1`; its distance is the number of intervening words, `root_i - nsubj_i - 1`. Since the source CSVs repeat each sentence for multiple participants, count each unique sentence stimulus once for the distance distribution and cross-dataset comparison.
    """)


@app.cell
def _(pd, plt, project_root_1):
    structural_dir = project_root_1 / 'Structural cost data set'
    structural_frames = []
    structural_columns = ['sentID_in_dataset', 'wordID', 'word', 'root_i', 'nsubj_i', 'dep_length', 'sentence_structure']
    for dataset_name, filename in [('control', 'StructuralCost_control.csv'), ('critical', 'StructuralCost_critical.csv')]:
        observations = pd.read_csv(structural_dir / filename, usecols=structural_columns)
        consistency = observations.groupby(['sentID_in_dataset', 'wordID'])[['word', 'root_i', 'nsubj_i', 'dep_length', 'sentence_structure']].nunique()
        if consistency.gt(1).any().any():
            raise RuntimeError(f'Inconsistent sentence annotations in {filename}')
        unique_words = observations.drop_duplicates(['sentID_in_dataset', 'wordID']).copy()
        unique_words['dataset'] = dataset_name
        structural_frames.append(unique_words)
    structural_words = pd.concat(structural_frames, ignore_index=True)
    structural_roots = structural_words[structural_words['wordID'] == structural_words['root_i']].copy()
    if structural_roots.duplicated(['dataset', 'sentID_in_dataset']).any():
        raise RuntimeError('Expected exactly one main verb per StructuralCost sentence')
    if not structural_roots['nsubj_i'].lt(structural_roots['root_i']).all():
        raise RuntimeError('Found a main subject that is not left of its main verb')
    structural_roots['distance'] = structural_roots['root_i'] - structural_roots['nsubj_i'] - 1
    if not structural_roots['distance'].eq(structural_roots['dep_length']).all():
        raise RuntimeError('Computed distance does not match StructuralCost dep_length')
    root_annotations = structural_roots[['dataset', 'sentID_in_dataset', 'root_i', 'nsubj_i', 'distance']]
    structural_words = structural_words.merge(root_annotations, on=['dataset', 'sentID_in_dataset', 'root_i', 'nsubj_i'], how='left', validate='many_to_one', suffixes=('', '_root'))
    structural_words['aoi'] = (structural_words['wordID'] == structural_words['root_i']).astype(int)
    structural_words['distance'] = structural_words['distance'].where(structural_words['aoi'] == 1)
    structural_words = structural_words.rename(columns={'sentID_in_dataset': 'sentence_id', 'wordID': 'word_id', 'root_i': 'root_word_id', 'nsubj_i': 'subject_word_id'})
    structuralcost_aoi = structural_words[['dataset', 'sentence_id', 'word_id', 'word', 'aoi', 'distance', 'subject_word_id', 'root_word_id', 'dep_length', 'sentence_structure']]
    structuralcost_aoi_path = project_root_1 / 'structuralcost_aoi.csv'
    structuralcost_aoi.to_csv(structuralcost_aoi_path, index=False)
    structural_distance_counts = structural_roots['distance'].value_counts().sort_index()
    structural_sites_ge_4 = int(structural_roots['distance'].ge(4).sum())
    print(f'StructuralCost unique sentence AOIs: {len(structural_roots):,}')
    print(f'Sites with distance >= 4: {structural_sites_ge_4} ({structural_sites_ge_4 / len(structural_roots):.2%})')
    print(f'Saved word-level AOI table: {structuralcost_aoi_path}')
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.bar(structural_distance_counts.index, structural_distance_counts.values, color='darkorange')
    _ax.set(title='StructuralCost subject–verb distance at AOI verbs', xlabel='Intervening words', ylabel='Unique sentence sites', xticks=range(10))
    _ax.grid(axis='y', alpha=0.25)
    structural_plot_path = project_root_1 / 'structuralcost_aoi_distance_distribution.png'
    _fig.savefig(structural_plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved distance plot: {structural_plot_path}')
    return (structural_distance_counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![StructuralCost AOI distance distribution](attachment:image.png)
    """)


@app.cell
def _(pd, plt, project_root_1, structural_distance_counts):
    natural_sites = pd.read_csv(project_root_1 / 'naturalstories_aoi.csv')
    natural_distance_counts = natural_sites.loc[natural_sites['aoi'] == 1, 'distance'].value_counts().sort_index()
    max_distance = max(int(natural_distance_counts.index.max()), int(structural_distance_counts.index.max()))
    distance_bins = range(max_distance + 1)
    natural_percent = natural_distance_counts.reindex(distance_bins, fill_value=0) / natural_distance_counts.sum() * 100
    structural_percent = structural_distance_counts.reindex(distance_bins, fill_value=0) / structural_distance_counts.sum() * 100
    _fig, _ax = plt.subplots(figsize=(10, 5.5))
    _ax.plot(distance_bins, natural_percent, marker='o', markersize=3, label=f'Natural Stories (n={int(natural_distance_counts.sum())})')
    _ax.plot(distance_bins, structural_percent, marker='s', markersize=4, label=f'StructuralCost (n={int(structural_distance_counts.sum())})')
    _ax.set(title='Subject–verb distance distributions by dataset', xlabel='Intervening words (punctuation excluded)', ylabel='AOI sites (%)', xticks=distance_bins)
    _ax.grid(alpha=0.25)
    _ax.legend()
    comparison_plot_path = project_root_1 / 'aoi_distance_dataset_comparison.png'
    _fig.savefig(comparison_plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved comparison plot: {comparison_plot_path}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![AOI distance comparison between datasets](attachment:image.png)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparing the AOI distance distributions

    | Dataset | AOI sites counted | Distance distribution | Sites with distance ≥ 4 |
    |---|---:|---|---:|
    | Natural Stories | 928 | Natural distribution, ranging from 0 to 22 intervening words | 101 (10.88%) |
    | StructuralCost | 450 unique sentence stimuli | 0: 90; 4: 210; 9: 150 | 360 (80.00%) |

    StructuralCost has **69.12 percentage points more** sites at distance ≥ 4 than Natural Stories. The third plot compares percentages rather than raw counts because the datasets have different numbers of AOI sites. StructuralCost is experimentally controlled at distances 0, 4, and 9; Natural Stories has a naturally occurring, broader distance distribution. The StructuralCost CSV repeats stimuli across participants, so the 450-sentence stimulus set—not participant-level rows—is the unit of comparison.

    The notebook cells above produce the Natural Stories distribution plot, the StructuralCost distribution plot, and the normalized cross-dataset comparison plot. The StructuralCost word-level AOI table is saved as `structuralcost_aoi.csv`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 1. e. Natural Stories regression table

    Build `ns_verbs.csv` with one row per participant × verb where `aoi = 1`. The response is `logRT`; each predictor is taken at the AOI verb, with the corresponding `_prev` value taken from the preceding word. This matches the variables used by `ns_analysis.R`:

    | R variable(s) | Meaning |
    |---|---|
    | `logRT` | Natural log of reading time at the AOI verb |
    | `freq`, `length` | Frequency and character length at the AOI verb |
    | `freq_prev`, `length_prev` | Frequency and character length on the preceding word |
    | `distance` | Subject–verb distance at the AOI verb |
    | `surp_full`, `surp_lam1`, `surp_lam2`, `surp_lam4`, `surp_lam8` | Full/lossy surprisal at the AOI verb |
    | `surp_full_prev`, `surp_lam1_prev`, `surp_lam2_prev`, `surp_lam4_prev`, `surp_lam8_prev` | Full/lossy surprisal on the preceding word |

    The builder applies the project reading-time/accuracy filters (`100 < RT < 3000`, `correct > 4`) and z-scores all continuous predictors, including `distance`; it leaves `logRT` unscaled.
    """)


@app.cell
def _(display, pd, project_root_1, subprocess, sys):
    regression_table_path = project_root_1 / 'ns_verbs.csv'
    subprocess.run([sys.executable, str(project_root_1 / 'scripts/build_natural_stories_regression_table.py')], check=True)
    ns_verbs = pd.read_csv(regression_table_path)
    expected_columns = ['subject', 'item', 'zone', 'word', 'distance', 'logRT', 'freq', 'length', 'freq_prev', 'length_prev', 'surp_full', 'surp_lam1', 'surp_lam2', 'surp_lam4', 'surp_lam8', 'surp_full_prev', 'surp_lam1_prev', 'surp_lam2_prev', 'surp_lam4_prev', 'surp_lam8_prev']
    assert ns_verbs.columns.tolist() == expected_columns
    assert not ns_verbs.duplicated(['subject', 'item', 'zone']).any()
    assert not ns_verbs.isna().any().any()
    _predictor_columns = [column for column in expected_columns if column not in {'subject', 'item', 'zone', 'word', 'logRT'}]
    print(f"Rows: {len(ns_verbs):,}; participants: {ns_verbs['subject'].nunique()}; AOI sites: {ns_verbs[['item', 'zone']].drop_duplicates().shape[0]}")
    print('R-script columns verified:', ', '.join(ns_verbs.columns))
    print('Predictor means (z-scored):')
    display(ns_verbs[_predictor_columns].mean().to_frame('mean').T)
    display(ns_verbs.head())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regression-table results

    The generated table contains **77,371 participant × AOI rows**, from **180 participants** and **928 AOI sites**, in the 20-column schema required by the regression formulas. There are no missing values or duplicate participant × AOI rows. Each continuous predictor has mean 0 and population standard deviation 1; `logRT` is the response and is not standardized. The output is saved in the project root as `ns_verbs.csv` and can be read directly by `ns_analysis.R`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 2: Predictions for StructuralCost

    (a) Compute full surprisal and the four lossy surprisals on the main verb of every sentence.

    Treat each sentence independently: the context for its main verb begins at the start of that sentence, and the previous-word predictors use the prefix before that preceding word.

    This predictor-only table also carries the existing StructuralCost frequency, length, and dependency-distance predictors. The source loader explicitly selects text and predictor metadata only, not reading times.
    """)


@app.cell
def _(display, pd, project_root_1, subprocess, sys):
    structural_predictions_path = project_root_1 / 'structuralcost_predictions.csv'
    if not structural_predictions_path.is_file():
        subprocess.run([sys.executable, str(project_root_1 / 'scripts/compute_structuralcost_predictors.py'), '--samples', '20'], check=True)
    structural_predictions = pd.read_csv(structural_predictions_path)
    expected_sc_predictors = ['item', 'sentID_in_dataset', 'condition', 'word', 'word_prev', 'distance', 'freq', 'length', 'freq_prev', 'length_prev', 'surp_full', 'surp_full_prev', 'surp_lam1', 'surp_lam1_prev', 'surp_lam2', 'surp_lam2_prev', 'surp_lam4', 'surp_lam4_prev', 'surp_lam8', 'surp_lam8_prev']
    assert structural_predictions.columns.tolist() == expected_sc_predictors
    assert len(structural_predictions) == 450
    assert structural_predictions['sentID_in_dataset'].nunique() == 450
    assert not structural_predictions.isna().any().any()
    main_verb_columns = ['item', 'sentID_in_dataset', 'condition', 'word', 'surp_full', 'surp_lam1', 'surp_lam2', 'surp_lam4', 'surp_lam8']
    main_verb_surprisal = structural_predictions[main_verb_columns].copy()
    main_verb_surprisal_path = project_root_1 / 'structuralcost_main_verb_surprisal.csv'
    main_verb_surprisal.to_csv(main_verb_surprisal_path, index=False)
    print(f'Computed full and four lossy surprisals for {len(main_verb_surprisal):,} unique sentences.')
    print('No reading-time column is present or used.')
    display(main_verb_surprisal[['surp_full', 'surp_lam1', 'surp_lam2', 'surp_lam4', 'surp_lam8']].agg(['mean', 'std', 'min', 'median', 'max']).round(3))
    display(main_verb_surprisal.head())
    print(f'All 450 sentence-level values: {main_verb_surprisal_path}')
    return (main_verb_surprisal,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The generated `structuralcost_main_verb_surprisal.csv` has one row for each of the **450 unique sentences** (90 control and 360 critical), with the main verb and its full and four lossy surprisal values in bits. Lossy values average 20 sampled contexts per λ. The broader `structuralcost_predictions.csv` additionally includes frequency, length, distance, and previous-word predictors. Every surprisal context starts at the beginning of its sentence; no reading-time observations were loaded or used.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (b) For the control items (PP 0, 4, 9), plot the mean predicted surprisal against distance, one line per
    predictor. Does full surprisal predict a slowdown with distance (locality), no effect, or a speedup
    (antilocality)? For which values of λ does lossy surprisal predict a locality effect?
    """)


@app.cell
def _(display, main_verb_surprisal, pd, plt, project_root_1):
    import numpy as np
    control_path = project_root_1 / 'Structural cost data set/StructuralCost_control.csv'
    control_words = pd.read_csv(control_path, usecols=['sentID_in_dataset', 'wordID', 'root_i', 'dep_length'])
    control_roots = control_words.loc[control_words['wordID'].eq(control_words['root_i']), ['sentID_in_dataset', 'dep_length']].drop_duplicates('sentID_in_dataset')
    assert len(control_roots) == 90
    assert control_roots.groupby('dep_length').size().to_dict() == {0: 30, 4: 30, 9: 30}
    control_surprisal = main_verb_surprisal.merge(control_roots, on='sentID_in_dataset', how='inner', validate='one_to_one')
    _surprisal_columns = ['surp_full', 'surp_lam1', 'surp_lam2', 'surp_lam4', 'surp_lam8']
    distance_means = control_surprisal.groupby('dep_length')[_surprisal_columns].mean().reindex([0, 4, 9])
    distance_slopes = distance_means.apply(lambda values: np.polyfit(distance_means.index, values, 1)[0])
    _fig, _ax = plt.subplots(figsize=(8, 5))
    predictor_labels = {'surp_full': 'Full', 'surp_lam1': 'λ = 1', 'surp_lam2': 'λ = 2', 'surp_lam4': 'λ = 4', 'surp_lam8': 'λ = 8'}
    for _column in _surprisal_columns:
        _ax.plot(distance_means.index, distance_means[_column], marker='o', linewidth=2, label=predictor_labels[_column])
    _ax.set(title='Control items: mean predicted main-verb surprisal by distance', xlabel='Subject–verb distance (intervening words)', ylabel='Mean predicted surprisal (bits)', xticks=[0, 4, 9])
    _ax.grid(alpha=0.25)
    _ax.legend(title='Predictor')
    _fig.tight_layout()
    control_distance_plot_path = project_root_1 / 'structuralcost_control_surprisal_by_distance.png'
    _fig.savefig(control_distance_plot_path, dpi=160, bbox_inches='tight')
    plt.show()
    print('Mean predicted surprisal by distance (bits):')
    display(distance_means.round(4))
    print('Linear trend per intervening word:')
    display(distance_slopes.rename('bits per word').round(4).to_frame())
    print(f'Saved plot: {control_distance_plot_path}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![StructuralCost control surprisal by distance](attachment:image.png)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Interpretation

    Full surprisal predicts an overall **locality effect**: the distance-9 mean (15.696 bits) is 0.790 bits above distance 0 (14.906), although it dips slightly at distance 4 (14.741). The fitted linear trend across the three distance means is +0.092 bits per intervening word.

    All four lossy predictors have a positive distance-0-to-9 difference, so each predicts an overall locality effect: λ=1, +0.157 bits; λ=2, +0.335; λ=4, +0.795; λ=8, +1.346. The λ=1 effect is very small and not strictly monotonic (19.408, 19.618, 19.566 bits at distances 0, 4, 9); λ=2, 4, and 8 increase monotonically across the three distances. These are predicted surprisal trends, not reading-time results.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (c) Humans read 2×SRC and 2×ORC faster than SRC and ORC (Nusbaumer et al., 2026). What does each predictor predict for these two contrasts?
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### (c) Predictor predictions for the doubling contrasts

    Compare SRC with 2×SRC (`standard-subject` vs. `nested-subject`) and ORC with 2×ORC (`standard-object` vs. `nested-object`), pairing sentences within item set. The table reports the paired mean difference **doubled minus single** in main-verb surprisal. A positive difference predicts more difficulty for the doubled condition; a negative difference predicts facilitation. This analysis uses predictors only, not reading times.
    """)


@app.cell
def _(display, pd, project_root_1):
    prediction_table = pd.read_csv(project_root_1 / 'structuralcost_predictions.csv')
    _surprisal_columns = ['surp_full', 'surp_lam1', 'surp_lam2', 'surp_lam4', 'surp_lam8']
    contrasts = [('SRC → 2×SRC', 'standard-subject', 'nested-subject'), ('ORC → 2×ORC', 'standard-object', 'nested-object')]
    contrast_rows = []
    for label, single_condition, doubled_condition in contrasts:
        single = prediction_table.loc[prediction_table['condition'].eq(single_condition), ['item', *_surprisal_columns]]
        doubled = prediction_table.loc[prediction_table['condition'].eq(doubled_condition), ['item', *_surprisal_columns]]
        paired = single.merge(doubled, on='item', suffixes=('_single', '_doubled'), validate='one_to_one')
        assert len(paired) == 60
        for _column in _surprisal_columns:
            single_mean = paired[f'{_column}_single'].mean()
            doubled_mean = paired[f'{_column}_doubled'].mean()
            difference = doubled_mean - single_mean
            contrast_rows.append({'Contrast': label, 'Predictor': _column.replace('surp_', ''), 'Single mean': single_mean, 'Doubled mean': doubled_mean, 'Doubled − single': difference, 'Prediction': 'slower' if difference > 0 else 'faster' if difference < 0 else 'no change'})
    contrast_results = pd.DataFrame(contrast_rows)
    assert not set(prediction_table.columns) & {'reactionTime', 'logRT'}
    display(contrast_results.round(3))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The predictor directions differ by construction and surprisal measure. For SRC → 2×SRC, full surprisal predicts facilitation, λ=1, 2, and 4 predict a small-to-moderate slowdown, and λ=8 is essentially unchanged (slight facilitation). For ORC → 2×ORC, full surprisal and λ=1/2 predict a slowdown, while λ=4/8 predict facilitation. These are descriptive predictions from model surprisal, not estimates of human reading-time effects.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (d) Build sc verbs.csv in the same way (one row per participant × main verb, same columns plus condition). Here item is the item set.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Build one row per participant × main verb (`wordID == root_i`). The regression table uses `subject` for participant, `item` for the item set (`setID`), `logRT` for log-transformed main-verb reading time, and includes `condition`. It retains the sentence ID as an additional identifier. As in the project’s regression-table pipeline, it keeps participants with accuracy ≥ 0.70 and main-verb RTs strictly between 100 and 3,000 ms; continuous predictors (including distance and current/previous-word predictors) are z-scored, while `logRT` and `condition` are not.
    """)


@app.cell
def _(display, pd, project_root_1, subprocess, sys):
    sc_verbs_path = project_root_1 / 'sc_verbs.csv'
    subprocess.run([sys.executable, str(project_root_1 / 'scripts/build_structuralcost_regression_table.py')], check=True)
    sc_verbs = pd.read_csv(sc_verbs_path)
    expected_sc_columns = ['subject', 'item', 'sentID_in_dataset', 'word', 'distance', 'logRT', 'freq', 'length', 'freq_prev', 'length_prev', 'surp_full', 'surp_lam1', 'surp_lam2', 'surp_lam4', 'surp_lam8', 'surp_full_prev', 'surp_lam1_prev', 'surp_lam2_prev', 'surp_lam4_prev', 'surp_lam8_prev', 'condition']
    assert sc_verbs.columns.tolist() == expected_sc_columns
    assert not sc_verbs.duplicated(['subject', 'sentID_in_dataset']).any()
    assert not sc_verbs.isna().any().any()
    _predictor_columns = [column for column in expected_sc_columns if column not in {'subject', 'item', 'sentID_in_dataset', 'word', 'logRT', 'condition'}]
    print(f"Rows: {len(sc_verbs):,}; participants: {sc_verbs['subject'].nunique()}; main-verb sentences: {sc_verbs['sentID_in_dataset'].nunique()}")
    print('Regression-script columns verified:', ', '.join(sc_verbs.columns))
    print('Condition row counts:')
    display(sc_verbs['condition'].value_counts().rename_axis('condition').to_frame('rows'))
    print('Predictor means and population standard deviations (target: 0 and 1):')
    display(pd.DataFrame({'mean': sc_verbs[_predictor_columns].mean(), 'population_sd': sc_verbs[_predictor_columns].std(ddof=0)}).T.round(3))
    display(sc_verbs.head())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Regression-table results

    The generated `sc_verbs.csv` contains **40,814 participant × main-verb rows**, from **456 participants** and **450 unique sentences**, with the 21-column schema used by the StructuralCost analysis plus sentence and word identifiers. It has no missing values or duplicate participant × sentence rows. Continuous predictors are standardized (mean approximately 0 and population standard deviation 1); `logRT` is the response and is not standardized. `item` is the item set, as specified. The table is written to the project root and can be loaded by `sc_analysis.R`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Part 2 — One Forgetting Rate for Both?

    Both datasets are analysed on their verbs only, with the same models. The fit of a predictor is measured by ΔlogLik per observation: the gain in log-likelihood it brings over the baseline model, divided by the number of observations, so that the two datasets can be compared.

    Exercise 3: Natural Stories.
    (a) Run the following R script. It fits the baseline model m0, a model with subject–verb dis-
    tance, and one model per surprisal predictor (with its spillover), then saves the log-likelihoods
    in ns loglik.csv:

    library(lme4)
    d <- read.csv("ns_verbs.csv")
    m0 <- lmer(logRT ~ freq + length + freq_prev + length_prev +
    (1 | subject) + (1 | item), data = d, REML = FALSE)
    m_dist <- update(m0, . ~ . + distance)
    m_full <- update(m0, . ~ . + surp_full + surp_full_prev)
    m_lam1 <- update(m0, . ~ . + surp_lam1 + surp_lam1_prev)
    m_lam2 <- update(m0, . ~ . + surp_lam2 + surp_lam2_prev)
    m_lam4 <- update(m0, . ~ . + surp_lam4 + surp_lam4_prev)
    m_lam8 <- update(m0, . ~ . + surp_lam8 + surp_lam8_prev)
    anova(m0, m_dist) # likelihood ratio test for distance
    fixef(m_dist)["distance"] # coefficient of distance
    ll <- c(base = logLik(m0), full = logLik(m_full), lam1 = logLik(m_lam1),
    lam2 = logLik(m_lam2), lam4 = logLik(m_lam4), lam8 = logLik(m_lam8))
    write.csv(data.frame(model = names(ll), loglik = ll, n = nrow(d)),
    "ns_loglik.csv", row.names = FALSE)

    Does distance improve the baseline? Is its coefficient positive (slower reading for longer dependen-
    cies, as memory-based theories predict) or negative?
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Natural Stories results

    The script was run on `ns_verbs.csv` (**77,371 rows**) and saved the model likelihoods in `ns_loglik.csv`. Adding distance significantly improves the baseline model (likelihood-ratio χ²(1) = **17.486**, p = **2.895 × 10⁻⁵**). The distance coefficient is **+0.00447** (log-RT units per one-standard-deviation increase in distance), so longer dependencies are associated with slower reading, in the direction predicted by memory-based theories.

    | Model | Log-likelihood |
    |---|---:|
    | Baseline | -14119.00 |
    | Full surprisal | -13972.99 |
    | λ = 1 | -14091.16 |
    | λ = 2 | -14071.37 |
    | λ = 4 | -14062.04 |
    | λ = 8 | -14055.36 |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (b) Read ns loglik.csv and compute ∆logLik per observation for each model, (loglik − loglik_base)/n.
    Plot it against λ, with full surprisal as a horizontal line (it corresponds to λ = ∞). Which λ fits
    best? Call it λ_nat.
    """)


@app.cell
def _(Path, display, pd, plt):
    project_root_2 = Path.cwd()
    ns_loglik = pd.read_csv(project_root_2 / 'ns_loglik.csv')
    _base = ns_loglik.loc[ns_loglik['model'].eq('base')].iloc[0]
    ns_loglik['delta_loglik_per_obs'] = (ns_loglik['loglik'] - _base['loglik']) / ns_loglik['n']
    lossy_fit = ns_loglik.loc[ns_loglik['model'].str.fullmatch('lam(1|2|4|8)')].copy()
    lossy_fit['lambda'] = lossy_fit['model'].str.removeprefix('lam').astype(int)
    lossy_fit = lossy_fit.sort_values('lambda')
    full_fit = ns_loglik.loc[ns_loglik['model'].eq('full'), 'delta_loglik_per_obs'].iloc[0]
    best_fit = lossy_fit.loc[lossy_fit['delta_loglik_per_obs'].idxmax()]
    lambda_nat = int(best_fit['lambda'])
    _fig, _ax = plt.subplots(figsize=(7, 4.5))
    _ax.plot(lossy_fit['lambda'], lossy_fit['delta_loglik_per_obs'], marker='o', linewidth=2, label='Lossy surprisal')
    _ax.axhline(full_fit, color='tab:red', linestyle='--', linewidth=2, label='Full surprisal (λ = ∞)')
    _ax.set(xlabel='Forgetting rate λ', ylabel='Δ log-likelihood per observation', title='Natural Stories: surprisal model fit', xticks=lossy_fit['lambda'])
    _ax.grid(alpha=0.25)
    _ax.legend()
    _fig.tight_layout()
    ns_fit_plot = project_root_2 / 'ns_delta_loglik_by_lambda.png'
    _fig.savefig(ns_fit_plot, dpi=160, bbox_inches='tight')
    plt.show()
    display(ns_loglik[['model', 'delta_loglik_per_obs']].round(9))
    print(f"Best lossy rate: λ_nat = {lambda_nat} (ΔlogLik/n = {best_fit['delta_loglik_per_obs']:.9f})")
    print(f'Full surprisal (λ = ∞): ΔlogLik/n = {full_fit:.9f}')
    print(f'Plot saved to: {ns_fit_plot}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![Natural Stories log-likelihood gain by forgetting rate](attachment:image.png)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Natural Stories: λ fit

    The best-fitting lossy predictor is **λ_nat = 8**, with a per-observation log-likelihood gain of **0.000822541** over baseline. The gains for λ = 1, 2, and 4 are 0.000359722, 0.000615616, and 0.000736081 respectively. Full surprisal (λ = ∞) has a larger gain of **0.001887132** per observation, so it fits better than every tested lossy rate; among the finite λ values, λ = 8 fits best.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (c) Is the difference with full surprisal large? Given the distribution of distances found in Exercise 1(d), is this surprising?
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Interpretation

    The full-surprisal gain is **0.001887 log-likelihood units per observation**, compared with **0.000823** for λ = 8. The absolute difference is **0.001065 per observation**—small on that scale, but full surprisal gives about **2.29 times** the gain of the best finite λ (about 129% more). Over 77,371 observations, that corresponds to roughly 82.4 log-likelihood units of difference in their gains over baseline. These are separate models compared through a shared baseline; this difference is descriptive, not a direct significance test between the full and λ = 8 models.

    The Natural Stories AOI distance distribution is strongly concentrated at short distances: **494/928 (53.2%)** have distance 0, and **827/928 (89.1%)** have distances 0–3; only **101/928 (10.9%)** are at distance 4 or more. This makes the advantage for full surprisal somewhat unexpected if it were assumed to come only from long subject–verb dependencies. But the distribution alone cannot explain the fit difference: full surprisal has access to the whole available preceding context, and distance counts only the intervening words between subject and verb. Thus, the results show that full surprisal fits better overall, not that long-distance dependencies caused its advantage.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Exercise 4: StructuralCost.
    (a) Run the same script on sc verbs.csv, saving the results in sc loglik.csv (change the two file
    names only). Is there a distance effect, and in which direction?
    """)


@app.cell
def _(Path, display, pd, subprocess):
    project_root_3 = Path.cwd()
    sc_model_script = 'library(lme4)\nd <- read.csv("sc_verbs.csv")\nm0 <- lmer(logRT ~ freq + length + freq_prev + length_prev +\n(1 | subject) + (1 | item), data = d, REML = FALSE)\nm_dist <- update(m0, . ~ . + distance)\nm_full <- update(m0, . ~ . + surp_full + surp_full_prev)\nm_lam1 <- update(m0, . ~ . + surp_lam1 + surp_lam1_prev)\nm_lam2 <- update(m0, . ~ . + surp_lam2 + surp_lam2_prev)\nm_lam4 <- update(m0, . ~ . + surp_lam4 + surp_lam4_prev)\nm_lam8 <- update(m0, . ~ . + surp_lam8 + surp_lam8_prev)\nprint(anova(m0, m_dist))\nprint(fixef(m_dist)["distance"])\nll <- c(base = logLik(m0), full = logLik(m_full), lam1 = logLik(m_lam1),\nlam2 = logLik(m_lam2), lam4 = logLik(m_lam4), lam8 = logLik(m_lam8))\nwrite.csv(data.frame(model = names(ll), loglik = ll, n = nrow(d)),\n"sc_loglik.csv", row.names = FALSE)'
    run = subprocess.run(['Rscript', '-e', sc_model_script], cwd=project_root_3, check=True, capture_output=True, text=True)
    print(run.stdout)
    if run.stderr:
        print(run.stderr)
    _sc_loglik = pd.read_csv(project_root_3 / 'sc_loglik.csv')
    display(_sc_loglik)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### StructuralCost results

    Adding distance significantly improves the baseline model (likelihood-ratio χ²(1) = **195.22**, p < **2.2 × 10⁻¹⁶**). The distance coefficient is **+0.02709** log-RT units per one-standard-deviation increase in distance. Thus, there is a positive distance effect: longer subject–verb dependencies are associated with slower reading times, in the direction predicted by memory-based theories. The likelihood table is saved as `sc_loglik.csv` (**40,814 observations**).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (b) As in Exercise 3(b), plot ∆logLik against λ. Which λ fits best? Call it λ_(sc).
    """)


@app.cell
def _(Path, display, pd, plt):
    project_root_4 = Path.cwd()
    _sc_loglik = pd.read_csv(project_root_4 / 'sc_loglik.csv')
    _base = _sc_loglik.loc[_sc_loglik['model'].eq('base')].iloc[0]
    _sc_loglik['delta_loglik_per_obs'] = (_sc_loglik['loglik'] - _base['loglik']) / _sc_loglik['n']
    lossy_sc_fit = _sc_loglik.loc[_sc_loglik['model'].str.fullmatch('lam(1|2|4|8)')].copy()
    lossy_sc_fit['lambda'] = lossy_sc_fit['model'].str.removeprefix('lam').astype(int)
    lossy_sc_fit = lossy_sc_fit.sort_values('lambda')
    full_sc_fit = _sc_loglik.loc[_sc_loglik['model'].eq('full'), 'delta_loglik_per_obs'].iloc[0]
    best_sc_fit = lossy_sc_fit.loc[lossy_sc_fit['delta_loglik_per_obs'].idxmax()]
    lambda_sc = int(best_sc_fit['lambda'])
    _fig, _ax = plt.subplots(figsize=(7, 4.5))
    _ax.plot(lossy_sc_fit['lambda'], lossy_sc_fit['delta_loglik_per_obs'], marker='o', linewidth=2, label='Lossy surprisal')
    _ax.axhline(full_sc_fit, color='tab:red', linestyle='--', linewidth=2, label='Full surprisal (λ = ∞)')
    _ax.set(xlabel='Forgetting rate λ', ylabel='Δ log-likelihood per observation', title='StructuralCost: surprisal model fit', xticks=lossy_sc_fit['lambda'])
    _ax.grid(alpha=0.25)
    _ax.legend()
    _fig.tight_layout()
    sc_fit_plot = project_root_4 / 'sc_delta_loglik_by_lambda.png'
    _fig.savefig(sc_fit_plot, dpi=160, bbox_inches='tight')
    plt.show()
    display(_sc_loglik[['model', 'delta_loglik_per_obs']].round(9))
    print(f"Best lossy rate: λ_sc = {lambda_sc} (ΔlogLik/n = {best_sc_fit['delta_loglik_per_obs']:.9f})")
    print(f'Full surprisal (λ = ∞): ΔlogLik/n = {full_sc_fit:.9f}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![StructuralCost log-likelihood gain by forgetting rate](attachment:image.png)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### StructuralCost: λ fit

    Among the tested lossy rates, **λ_sc = 8** fits best, with ΔlogLik/n = **0.002570485**. The gains for λ = 1, 2, and 4 are 0.000851970, 0.001370977, and 0.001854717, respectively. Full surprisal (λ = ∞) has a gain of 0.001867117, slightly below λ = 4 and below λ = 8; thus λ = 8 is the best of all the tested predictors in this dataset.

    | Model | ΔlogLik per observation |
    |---|---:|
    | Baseline | 0.000000000 |
    | Full surprisal (λ = ∞) | 0.001867117 |
    | λ = 1 | 0.000851970 |
    | λ = 2 | 0.001370977 |
    | λ = 4 | 0.001854717 |
    | λ = 8 | 0.002570485 |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4(c): Does surprisal explain the distance effect?

    Add full surprisal and the Natural Stories best finite rate (λ_nat = 8) to the distance model, then compare the distance coefficients. If lossy-context surprisal explains the locality effect, what should happen to the distance coefficient?
    """)


@app.cell
def _(Path, subprocess):
    project_root_5 = Path.cwd()
    _result = subprocess.run(['Rscript', 'sc_analysis.R'], cwd=project_root_5, capture_output=True, text=True, check=True)
    print(_result.stdout)
    if _result.stderr:
        print(_result.stderr)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The distance-only coefficient is **0.027094**. Adding full surprisal changes it to **0.029008**—an increase of **0.001915** (a **7.07% increase**, rather than a shrinkage). Adding lossy surprisal at **λ_nat = 8** changes it to **0.024746**, a reduction of **0.002347** (**8.66% shrinkage**). Both coefficients remain positive.

    If lossy-context surprisal explained the locality effect, controlling for it should absorb the distance-related variation: the distance coefficient should shrink toward zero (and potentially cease to be distinguishable from zero). Here, λ_nat = 8 attenuates the coefficient only modestly, so it accounts for part, but not all, of the distance effect; full surprisal does not attenuate it in this model.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4(d): Condition effects

    Conditions distinguish a prepositional phrase from a relative clause at the same distance. Which condition coefficients shrink when λ = 2 lossy surprisal is added?
    """)


@app.cell
def _(Path, subprocess):
    project_root_6 = Path.cwd()
    r_code = '\nlibrary(lme4)\nd <- read.csv("sc_verbs.csv")\nd$condition <- relevel(factor(d$condition), ref = "Baseline")\nm0 <- lmer(logRT ~ freq + length + freq_prev + length_prev +\n  (1 | subject) + (1 | item), data=d, REML=FALSE)\nm_cond <- update(m0, . ~ . + condition)\nm_cond_lam <- update(m_cond, . ~ . + surp_lam2 + surp_lam2_prev)\ncondition_coefs <- fixef(m_cond)[grep("^condition", names(fixef(m_cond)))]\ncondition_coefs_lam2 <- fixef(m_cond_lam)[names(condition_coefs)]\nprint(data.frame(\n  condition=names(condition_coefs),\n  without_surprisal=unname(condition_coefs),\n  with_lambda2=unname(condition_coefs_lam2),\n  shrinks_toward_zero=abs(unname(condition_coefs_lam2)) < abs(unname(condition_coefs))\n), row.names=FALSE)\n'
    _result = subprocess.run(['Rscript', '-e', r_code], cwd=project_root_6, capture_output=True, text=True, check=True)
    print(_result.stdout)
    if _result.stderr:
        print(_result.stderr)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The condition coefficients are contrasts against the Baseline condition. Only **nested-object** and **standard-object** shrink toward zero after adding λ = 2 surprisal:

    | Condition | Without surprisal | With λ = 2 | Change |
    |---|---:|---:|---:|
    | nested-object | 0.114772 | 0.102498 | −0.012274 |
    | standard-object | 0.141319 | 0.136647 | −0.004671 |

    The other four contrasts—nested-subject, pp-long, pp-short, and standard-subject—increase in magnitude instead. Thus, adding λ = 2 surprisal does not uniformly explain the condition differences.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4(e): Conclusion

    Draw the two ΔlogLik curves side by side. Is λ_sc = λ_nat? If not, which dataset asks for more forgetting, and why might that be?
    """)


@app.cell
def _(Path, pd, plt):
    project_root_7 = Path.cwd()
    datasets = {'Natural Stories': pd.read_csv(project_root_7 / 'ns_delta_loglik_per_observation.csv'), 'StructuralCost': pd.read_csv(project_root_7 / 'sc_delta_loglik_per_observation.csv')}
    _fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for _ax, (name, data) in zip(axes, datasets.items()):
        _lossy = data[data['model'].str.fullmatch('lam(1|2|4|8)')].copy()
        _lossy['lambda'] = _lossy['model'].str.removeprefix('lam').astype(int)
        _lossy = _lossy.sort_values('lambda')
        full = data.loc[data['model'].eq('full'), 'delta_loglik_per_obs'].iloc[0]
        best = _lossy.loc[_lossy['delta_loglik_per_obs'].idxmax()]
        _ax.plot(_lossy['lambda'], _lossy['delta_loglik_per_obs'], marker='o', linewidth=2, label='Lossy surprisal')
        _ax.axhline(full, color='tab:red', linestyle='--', linewidth=1.8, label='Full surprisal (λ = ∞)')
        _ax.set(title=f"{name}: best tested λ = {int(best['lambda'])}", xlabel='Forgetting rate λ', xticks=[1, 2, 4, 8])
        _ax.grid(alpha=0.25)
        _ax.legend(fontsize=8)
    axes[0].set_ylabel('Δ log-likelihood per observation')
    _fig.suptitle('Surprisal model fit by dataset')
    _fig.tight_layout()
    _fig.savefig(project_root_7 / 'ns_sc_delta_loglik_side_by_side.png', dpi=180, bbox_inches='tight')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ![Natural Stories and StructuralCost log-likelihood curves](attachment:image.png)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On the tested finite grid, **λ_sc = λ_nat = 8**, so neither dataset asks for more forgetting than the other according to the best finite-rate fit. Since larger λ means a slower decay of context, this shared optimum is the least-forgetting (longest-context) value tested. There is an important qualification: in Natural Stories, **full surprisal (λ = ∞) fits better than every tested finite λ**, whereas in StructuralCost λ = 8 fits better than full surprisal. Thus, their finite-grid optima match, but their preference for lossy versus full context does not.

    These curves alone cannot identify why the datasets differ. Plausible contributors include the more varied, naturally occurring discourse in Natural Stories versus isolated constructed sentences and repeated structural templates in StructuralCost; differences in the amount and distribution of long dependencies; and whether reading times reflect distance itself or syntactic structure beyond distance. Differences in the lossy-surprisal approximation (such as the 20-word context limit and stochastic deletion) are another possibility, as the optional exercises explore. These are hypotheses, not conclusions established by this comparison; separating them would require matched stimuli or targeted analyses that vary one factor at a time.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    FIRST REPORT
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Optional Exercises

    Exercise A: How many samples? Lossy surprisal is a random estimate.
    (a) On 200 words of Natural Stories, compute lossy surprisal with S = 10, 50, 200 for λ = 2 and λ = 8, and report its standard error as a function of S. Which words have the largest variance, and why?
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise A(a): Sampling standard error

    For a reproducible 200-word sample, use the first 200 sequential words of Natural Stories story 1. For λ = 2 and 8, estimate surprisal from 200 independently sampled memory states per word. Estimate the Monte Carlo standard error at S = 10, 50, and 200 as the sample SD across those 200 scores divided by √S. This estimates the standard error of the Monte Carlo mean; S = 10 and 50 do not use separate nested simulations.
    """)


@app.cell
def _(Path, display, pd, plt, subprocess, sys):
    project_root_8 = Path.cwd()
    python = Path(sys.executable)
    per_word_path = project_root_8 / 'naturalstories_exerciseA_per_word.csv'
    summary_path = project_root_8 / 'naturalstories_exerciseA_se_summary.csv'
    if not per_word_path.exists() or not summary_path.exists():
        subprocess.run([str(python), str(project_root_8 / 'scripts/exercise_a_sampling_se.py')], cwd=project_root_8, check=True)
    per_word = pd.read_csv(per_word_path)
    _summary = pd.read_csv(summary_path)
    display(_summary.pivot(index='samples_per_word', columns='lambda', values='mean_word_se_bits').round(4))
    for _lam, group in per_word.groupby('lambda', sort=True):
        print(f'\nLargest score variances for λ = {_lam}')
        display(group.nlargest(10, 'sample_sd_200')[['zone', 'word', 'mean_surprisal_200', 'sample_sd_200', 'se_200']].round(4))
    _fig, _ax = plt.subplots(figsize=(6.5, 4))
    for _lam, group in _summary.groupby('lambda', sort=True):
        _ax.plot(group['samples_per_word'], group['mean_word_se_bits'], marker='o', label=f'λ = {_lam}')
    _ax.set(xlabel='Memory samples S', ylabel='Mean per-word Monte Carlo SE (bits)', title='Sampling error decreases as S increases', xticks=[10, 50, 200])
    _ax.grid(alpha=0.25)
    _ax.legend()
    _fig.tight_layout()
    se_plot_path = project_root_8 / 'naturalstories_exerciseA_se.png'
    _fig.savefig(se_plot_path, dpi=160, bbox_inches='tight')
    plt.show()
    print(f'Per-word estimates: {per_word_path}')
    print(f'Summary: {summary_path}')
    print(f'Plot: {se_plot_path}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For this sample, the mean per-word Monte Carlo SE decreases approximately as 1/sqrt(S):

    | λ | S = 10 (bits) | S = 50 (bits) | S = 200 (bits) |
    |---:|---:|---:|---:|
    | 2 | 1.0863 | 0.4858 | 0.2429 |
    | 8 | 0.8034 | 0.3593 | 0.1796 |

    These values are means of the estimated per-word SEs across the 200 targets. For each word, the sample SD was estimated from 200 independently sampled surprisal scores; the entries for S = 10 and 50 use the same variance estimate scaled by 1/sqrt(S), not separate repeated experiments. Median SEs show the same pattern (λ = 2: 1.0594, 0.4738, 0.2369 bits; λ = 8: 0.7747, 0.3464, 0.1732 bits).

    ![Mean per-word Monte Carlo standard error by sample count](attachment:exercise-a-se.png)

    Words with the largest observed score variability were **worse,** (zone 196; SD 7.39 bits) at λ = 2 and **it,** (zone 156; SD 6.33 bits) at λ = 8. Other high-variance targets included *Hall,* (zone 100), *clattered* (zone 48), *England,* (zone 10), and *first,* (zone 139). Variability is expected when different deletion patterns retain or remove words that strongly constrain a target: the same target may have very different conditional probabilities in the intact versus thinned context. The ranking is sample- and λ-dependent; rare or context-sensitive words often have larger variance, but rarity alone does not determine it.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    (b) On a StructuralCost sentence, the decisive event is whether the main subject wr survives when the
    main verb is read, which happens with probability ρ(d). Write lossy surprisal as a weighted average
    of the average surprisal over memory states where wr is kept and over memory states where it is
    erased, with weights ρ(d) and 1 − ρ(d). Use this to estimate it with half of the samples in each
    case. Is the standard error smaller than with plain sampling for the same S?
    """)


if __name__ == "__main__":
    app.run()
