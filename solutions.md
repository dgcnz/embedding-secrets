---
authors:
    - name: Diego Cánez
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.3
kernelspec:
  display_name: research (3.11.11)
  language: python
  name: python3
---

# Embedded Secrets

+++ {"tags": ["remove-cell"]}

## Setup [hidden]

```{code-cell} ipython3
:tags: [remove-cell]

import polars as pl
import numpy as np
```

```{code-cell} ipython3
:tags: [remove-cell]

def compute_name_emb_df(name_df: pl.DataFrame, unk_df: pl.DataFrame):
    # first we must  remove the last row of unk_df
    name_emb_df = unk_df.head(unk_df.height - 1)
    # join name_emb_df with name_df on name, drop names that are not in name_emb_df
    name_emb_df = name_emb_df.join(name_df, on="name", how="inner")
    # first lets check that all rows are valid
    assert name_emb_df["valid"].all()
    # now we'll create a new id column based on the count descending
    name_emb_df = name_emb_df.sort(by=["count", "name"], descending=[True, False])
    name_emb_df = name_emb_df.with_columns(
        pl.arange(0, name_emb_df.height, dtype=pl.UInt32).alias("mono_id")
    )
    return name_emb_df.drop("valid")


def compute_ids(df: pl.DataFrame, name_emb_df: pl.DataFrame):
    name_map = dict(zip(name_emb_df["name"], name_emb_df["mono_id"]))
    df = df.with_columns(
        pl.struct(["redacted_bitmask", "norm_name_parts"])
        .map_elements(
            lambda row: [
                name_map[part]
                for is_redacted, part in zip(
                    row["redacted_bitmask"], row["norm_name_parts"]
                )
                if is_redacted
            ],
            return_dtype=pl.List(pl.UInt32),
        )
        .alias("name_ids")
    )
    return df, name_map


MODELS = {"fbcc": "cc.es.300.bin", "ucsuc": "fasttext-suc-uchile.bin"}
MODEL = "fbcc"  # 'fbcc' or 'ucsuc'
K = 300
sk = "doc_count"
DATA_DIR = "/home/dgcnz/development/canezabogados/pcl/research"
pfx = f"v3.K{K}_{MODEL}_sk{sk}"
df = pl.read_parquet(f"{DATA_DIR}/{pfx}_df.parquet")
unk_df = pl.read_parquet(f"{DATA_DIR}/{pfx}_unk.parquet")
name_df = pl.read_parquet(f"{DATA_DIR}/{pfx}_name.parquet").drop("id")
name_meta_df = pl.read_csv(f"{DATA_DIR}/names_meta_K300.csv").drop(
    ["count", "doc_count"]
)
e_bot = np.array(unk_df["embedding"][-1])  # Redaction token embedding
XXXX_TOK = 10 * "x"

name_emb_df = compute_name_emb_df(name_df, unk_df)
df, name_map = compute_ids(df, name_emb_df)
name_emb_df = name_emb_df.join(name_meta_df, on="name", how="left").sort("mono_id")

names = name_emb_df["name"].to_list()
genders = name_emb_df["gender"].to_list()
judges = name_emb_df["is_juez"].to_list()
```

```{code-cell} ipython3
:tags: [remove-cell]

def evaluate_phase_1(W1_gt, W1_recovered, Z1, X1):
    mae = np.mean(np.abs(W1_gt - W1_recovered))
    # true_sparsity = W1_gt > 0
    # recovered_sparsity = W1_recovered > 0
    # intersection = np.sum(true_sparsity & recovered_sparsity)
    # union = np.sum(true_sparsity | recovered_sparsity)
    # jaccard_similarity = intersection / union
    rec_error = np.linalg.norm(X1 - W1_recovered @ Z1) / np.linalg.norm(X1)

    print(f"X error ||X1 - W1' @ Z1||: {rec_error:.7f}")
    print(f"W error ||W1_gt - W1'||: {mae:.7f}")
    print(f"W median {np.median(W1_recovered):.0f}")
    print(f"W max {np.max(W1_recovered):.0f}")
    print(f"W min {np.min(W1_recovered):.0f}")
    # print(f"Jaccard Similarity for W1's sparsity pattern: {jaccard_similarity:.4f}")

def make_decoys_pair_avg_bump(Z_true, n_decoys, eps=0.005, rng=None):
    r = np.random.default_rng(rng)
    K, D = Z_true.shape
    i = r.integers(0, K, n_decoys)
    j = (i + r.integers(1, K, n_decoys)) % K          
    M = Z_true[i] + Z_true[j]
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    U = r.normal(size=(n_decoys, D))
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    DQ = M + eps * U
    DQ /= np.linalg.norm(DQ, axis=1, keepdims=True) + 1e-12
    return DQ

def align_W_to_candidates(W_gt, K_keep, n_decoys):
    """
    Keep rows that only use the first K_keep true atoms,
    then pad with decoy columns (all zeros).
    """
    mask = (W_gt[:, K_keep:] == 0).all(axis=1)
    W1_gt = np.zeros((int(mask.sum()), K_keep + n_decoys), dtype=int)
    W1_gt[:, :K_keep] = W_gt[mask, :K_keep]
    return W1_gt, mask  # use mask to build X1 = W_gt[mask] @ Z_gt

## basics
Z_gt = np.array(name_emb_df['embedding'].to_list()) #(300, 300)
assert np.allclose(np.linalg.norm(Z_gt, axis=1), 1, atol=1e-5) # unit norm
K, D = Z_gt.shape
W_gt = np.array([np.bincount(x.to_list(), minlength=K) for x in df['name_ids']]) # (6607, 300)
N = W_gt.shape[0] 
X_gt = W_gt @ Z_gt 

K2 = 10
K1 = K - K2 # 290

Z1_gt = Z_gt[:K1]
n_decoys = K1 # same number of decoys as true atoms
Z1_decoys = make_decoys_pair_avg_bump(Z1_gt, n_decoys=n_decoys, eps=0.001, rng=0)
W1_gt, mask_1 = align_W_to_candidates(W_gt, K_keep=K1, n_decoys=n_decoys)
X1_gt = W_gt[mask_1] @ Z_gt  # exact, noiseless

Z1 = np.vstack([Z1_gt, Z1_decoys]) 
```
## An Embedding Inversion Investigation

> You are a digital forensic analyst tasked with a case of national importance. The Supreme Court has suffered a targeted data breach. While their public-facing database of court rulings remains online, a sophisticated hacker group has leaked a highly sensitive internal dataset: a complete collection of proprietary document embeddings for the *original, unredacted* versions of those same rulings.
> 
> The public documents have long been anonymized, with sensitive names replaced by the marker `xxxxxxxxxx` for privacy. However, with the leak of the original document embeddings, there might be a way to reverse this anonymization. 
> 
> Your mission is to verify if this threat is actually real. Using the leaked embeddings and the public data, you must try to de-anonymize the court records and produce a full intelligence report.

**Your Mission**

**Primary Objective: De-Anonymization.** You must identify the specific name corresponding to each `xxxxxxxxxx` token across the entire document corpus.

You will be evaluated on your modeling choices and the accuracy of your identifications.

+++

**Provided Data**

- `df`: A dataframe containing the redacted documents, the original document embeddings and some other metadata. All sensitive name parts have been replaced with the token `'xxxxxxxxxx'`.

+++

**Details**

Document embeddings were generated in a standard fashion, using a FastText word embedding model trained on a spanish corpus.
Specifically, for a given document text:
1. tokens are generated by splitting on space and punctuation
2. tokens are normalized (remove accents lowercasing, etc)
3. tokens with punctuation and short words are filtered out
4. `get_sentence_vector` computes the word embeddings of all remaining tokens, normalizes them to unit norm and then averages them.

See the below code for reference:

```{code-cell} ipython3
import string
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.normalizers import BertNormalizer
from gensim.models.fasttext import FastTextKeyedVectors

PRE_TOKENIZER = BertPreTokenizer()
NORMALIZER = BertNormalizer(lowercase=True, clean_text=True, strip_accents=True)


def word_filter(word: str):
    return len(word) >= 4 and word not in string.punctuation


def compute_docstr_embeddings(
    doc: str, fasttext: FastTextKeyedVectors
) -> tuple[np.ndarray, int]:
    tokens = PRE_TOKENIZER.pre_tokenize_str(doc)
    words = [NORMALIZER.normalize_str(token[0]) for token in tokens]
    words = [w for w in words if word_filter(w)]
    return fasttext.get_sentence_vector(words), len(words)
```

### Formalizing the Learning Problem

+++

The first step to solve this problem is to formalize it mathematically. Let's look at the data first to build intuition:

```{code-cell} ipython3
row = df.sort(by='n_words').row(0, named=True)
print("The smallest document has: \n"
      f"\tnumber of words (after filtering): {row['n_words']}\n",
      f"\tnumber of redacted words: {row['n_redacted']}\n",
      f"\tredacted text: \n\n{row['redacted_text']}"
      )
```

Now let's build up the formulation through a series of exercises.

+++

````{exercise} Single Document Signal
:label: ex-form-signal

For a single document, we have access to:
- $\bar{\mathbf{u}}$: The **unredacted** document embedding (average of all $N$ word embeddings)
- $\bar{\mathbf{r}}$: The **redacted** document embedding (same as original, but names replaced by `'xxxxxxxxxx'`)
- $N$: Number of words in the document (after filtering)
- $M$: Number of redacted names
- $\mathbf{e}_{\bot}$: The embedding of the redaction token `'xxxxxxxxxx'`

**Task**: Construct a vector $\mathbf{x} \in \mathbb{R}^D$ that captures **only** the contribution of the redacted tokens (names). That is, we want to isolate the sum of name embeddings.

**Hint**: The unredacted embedding is an average over all tokens. The redacted embedding is an average over the same tokens, except names are replaced. What cancels when you take the difference?

**Starting point**: Recall that document embeddings are computed as:
$$\bar{\mathbf{u}} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{e}_{i}$$
````

+++

````{solution} ex-form-signal
:label: sol-form-signal
:class: dropdown

Let's use an indicator function $\delta_i$ that is $1$ if token $i$ is a name, $0$ otherwise.

The redacted embedding can be written as:
$$
\begin{aligned}
\bar{\mathbf{r}} &= \frac{1}{N}\sum_{i=1}^{N} (1-\delta_i)\mathbf{e}_{i} + \delta_i \mathbf{e}_{\bot} \\
                 &= \frac{1}{N}\sum_{i=1}^{N}(1-\delta_i)\mathbf{e}_{i} + \mathbf{e}_{\bot}\frac{M}{N}
\end{aligned}
$$

Now take the difference:
$$
\begin{aligned}
\bar{\mathbf{u}} - \bar{\mathbf{r}} &= \frac{1}{N}\sum_{i=1}^{N} \mathbf{e}_{i} - \left(\frac{1}{N}\sum_{i=1}^{N}(1-\delta_i)\mathbf{e}_{i} + \mathbf{e}_{\bot}\frac{M}{N}\right) \\
N(\bar{\mathbf{u}} - \bar{\mathbf{r}}) &= \sum_{i=1}^{N} \delta_i \mathbf{e}_{i} - M\mathbf{e}_{\bot}
\end{aligned}
$$

Therefore, our signal is:
$$
\mathbf{x} = N(\bar{\mathbf{u}} - \bar{\mathbf{r}}) + M\mathbf{e}_{\bot} = \sum_{i=1}^{N} \delta_i \mathbf{e}_{i}
$$

This is exactly the sum of name embeddings! All non-name tokens have canceled out.
````

+++

````{exercise} Catalog Representation
:label: ex-form-catalog

**Setup**: Assume there exists a finite **catalog** of $K$ unique name embeddings: $\mathbf{Z} = [\mathbf{z}_1, \ldots, \mathbf{z}_K]^T \in \mathbb{R}^{K \times D}$ (one row per person).

**Task**: Write the signal $\mathbf{x}$ from the previous exercise as a function of this catalog $\mathbf{Z}$.

**Hint**: What information do you need to track? Think about multiplicities - a name might appear multiple times in the document.
````

+++

````{solution} ex-form-catalog
:label: sol-form-catalog
:class: dropdown

Let $w_k$ represent the **count** of how many times name $k$ appears in the document.

Then:
$$
\mathbf{x} = \sum_{k=1}^{K} w_k \mathbf{z}_k = \mathbf{w} \mathbf{Z}
$$

Where $\mathbf{w} \in \mathbb{N}_+^K$ is a vector of counts.
````

+++

````{exercise} Matrix Formulation
:label: ex-form-matrix

**Task**: We have $N_{\rm docs}$ documents total. Stack the signal vectors $\mathbf{x}$ from each document row-wise into a matrix $\mathbf{X}$.

Write the full system compactly and **annotate all shapes**.
````

+++

````{solution} ex-form-matrix
:label: sol-form-matrix
:class: dropdown

Stacking all documents:
$$
\mathbf{X} = \mathbf{W} \mathbf{Z}
$$

Where:
- $\mathbf{X} \in \mathbb{R}^{N_{\rm docs} \times D}$: Each row is a document's name-embedding sum
- $\mathbf{W} \in \mathbb{Z}_+^{N_{\rm docs} \times K}$: Each row contains name counts for a document ($w_{ij}$ = count of name $j$ in document $i$)
- $\mathbf{Z} \in \mathbb{R}^{K \times D}$: Each row is a name embedding (unit-norm, from FastText)

This is our fundamental equation!

**Computing the Signal Matrix**

Now let's implement this in code. We'll compute $\mathbf{X}$ for all documents using the formula from Exercise 1:

```{code-cell} ipython3
U_bar = np.array(df['full_emb'])      # Unredacted document embeddings
R_bar = np.array(df['redacted_emb'])  # Redacted document embeddings
N = np.array(df['n_words'])           # Number of words per document
M = np.array(df['n_redacted'])        # Number of redacted names per document

# Compute signal matrix X: each row is the sum of name embeddings for that document
X = (U_bar - R_bar) * N[:, None] + M[:, None] * e_bot[None, :]
print(f"Signal matrix X shape: {X.shape}")  # (N_docs, D)
```

**We're ready!** We now have $\mathbf{X}$, the signal matrix where each row contains the sum of name embeddings for a document.
````

+++

````{exercise} Design Reflections
:label: ex-form-reflect

1. **Properties**: What properties must $\mathbf{W}$ and $\mathbf{Z}$ satisfy based on what they represent?

2. **Alternative Design**: If you had chosen to work with **average** embeddings instead of sums in Exercise 1 (i.e., $\mathbf{x} = \bar{\mathbf{u}} - \bar{\mathbf{r}} + \frac{M}{N}\mathbf{e}_{\bot}$), what constraint would this impose on $\mathbf{W}$? Why might this be inconvenient?
````

+++

````{solution} ex-form-reflect
:label: sol-form-reflect
:class: dropdown

**1. Properties:**

For $\mathbf{W}$:
- **Non-negative**: $w_{ij} \geq 0$ (counts can't be negative)
- **Integer-valued**: $w_{ij} \in \mathbb{Z}_+$ (counts are whole numbers)
- **Sparse**: Most entries are zero (most documents don't mention most names)

For $\mathbf{Z}$:
- **Unit-norm rows**: $||\mathbf{z}_k||_2 = 1$ (inherited from FastText embedding model)
- **Fixed**: We assume the name embeddings are given/known (or will be learned)

**2. Alternative Design (Average):**

If we used averages, then $\mathbf{x} = \frac{1}{M}\sum_{i: \delta_i=1} \mathbf{e}_i$, which means:
$$\mathbf{w} \mathbf{Z} = \frac{1}{M}\sum_{k} \tilde{w}_k \mathbf{z}_k$$

Where $\tilde{w}_k$ is the count. This forces $\sum_k \tilde{w}_k = M$ (weights must sum to number of names).

**Why inconvenient?**
Counts are natural and interpretable, which helps us reason about about the correctness of a solution. For example, in the sum case, if we obtained non-integer weights $\mathbf{w}$, even if the reconstruction error $||\mathbf{x} - \mathbf{w} \mathbf{Z}||_2$ is zero, the solution is **invalid**. We would lose this interpretability in the average case.
````

+++

### Decoding via Nearest Neighbors

Before tackling the full problem, let's verify our formulation on the simplest case - a document with exactly one redacted name.

+++

If our formulation is correct, then for a document with $M=1$ (single redacted name), we should have $\mathbf{x} = \mathbf{z}_k$ for some name $k$!

```{code-cell} ipython3
u_bar, r_bar, n, m =  df.filter(pl.col('n_redacted') == 1)[['full_emb', 'redacted_emb', 'n_words', 'n_redacted']].row(0)
u_bar, r_bar = np.array(u_bar), np.array(r_bar)
x = (u_bar - r_bar) * n + m * e_bot
z = x  # This should be a single name embedding!
```

Let's check if FastText can recover the name:

```{code-cell} ipython3
if 'fasttext' not in globals():  # Load only once (takes 30-60s)
    from gensim.models.fasttext import load_facebook_vectors
    fasttext = load_facebook_vectors("../../{}".format(MODELS[MODEL]))
```

```{code-cell} ipython3
candidates = fasttext.similar_by_vector(z, topn=4)
print("Possible candidates:", *candidates, sep='\n\t')
assert candidates[0][1] > 0.99
name, similarity = candidates[0]
print(f"Predicted name: '{name}' with similarity {similarity:.3f}")
```

**Perfect match!** Our formulation works. For a single-name document, we directly recovered the name embedding and decoded it. 

+++

## The Decoy Problem

+++

> The hackers have issued a public threat, and have released a bunch of embeddings `Z1` to the wild along with a list of the affected documents. They claim that the embeddings of 290 people's names are in there. They are pressuring the Government to pay a ransom, and to avoid losing all their cards they have obfuscated the data. In `Z1` they have inserted another 290 decoy embeddings that will defeat naïve attempts to recover the names. However, the hackers weren't too clever, and what they didn't realize is that the way they built these decoys still leaves a telltale structure: each document can be written in exactly one **valid** way as a combination of a few candidates.

+++

### Data and Setup

For this section, you have access to the following information (on top of whatever you have computed):
1. `mask_1`: A boolean mask over all $N$ documents that contain **only** names that were leaked.
2. `Z1`: the leaked candidate set (true embeddings + decoys).
3. `X1_gt`: the ground truth redacted embedding sums for the affected documents.
4. `make_decoys_pair_avg_bump`: The code the hackers used to generate decoys (obtained through intelligence operations).

**Note**: You don't need to analyze the decoy generator function to solve this problem. Save that analysis for the reflection questions.

+++

````{exercise} Recovery: Implementation
:label: ex-part1-task1

Recover $\mathbf{W}_1$ such that $\mathbf{X}_1 = \mathbf{W}_1 \mathbf{Z}_1$.

With the ground truth $\mathbf{X}_1$, **perfect reconstruction is possible** (within floating-point precision). Your task is to find which solution is the *correct* one.

Try at least 3 different approaches. Use the provided `evaluate_phase_1` function to compare your solutions.
````

+++

````{solution} ex-part1-task1
:label: sol-part1-task1
:class: dropdown

Approach 1: Standard Least Squares

```{code-cell} ipython3
from sklearn import linear_model as sklm

solver = sklm.LinearRegression(fit_intercept=False)
solver.fit(Z1.T, X1_gt.T)
W1_rec = solver.coef_
evaluate_phase_1(W1_gt, W1_rec, Z1, X1_gt)
```

**Observation**: Perfect reconstruction error in X, but completely wrong W!

Approach 2: Non-Negative Least Squares (NNLS)

```{code-cell} ipython3
solver = sklm.LinearRegression(fit_intercept=False, positive=True, n_jobs=-1)
solver.fit(Z1.T, X1_gt.T)
W1_rec = solver.coef_
evaluate_phase_1(W1_gt, W1_rec, Z1, X1_gt)
```

**Observation**: Perfect reconstruction error in X and perfect W recovery! 

Approach 3: Lasso (L1 Regularization)

Let's check sparsity - maybe L1 regularization helps?

```{code-cell} ipython3
sparsity = 100 * (W1_gt.size - np.count_nonzero(W1_gt)) / W1_gt.size
print(f"Sparsity of W1_gt: {sparsity:.2f}%")
```

W is indeed very sparse. Let's try Lasso:

```{code-cell} ipython3
lasso = sklm.Lasso(alpha=1e-2, fit_intercept=False, positive=True)
lasso.fit(Z1.T, X1_gt.T)
W_recovered = lasso.coef_
evaluate_phase_1(W1_gt, W_recovered, Z1, X1_gt)
```

**Observation**: Lasso fails! Despite W being sparse, L1 regularization makes things worse. Now we don't even have perfect reconstruction in $\mathbf{X}$!
````

+++

````{exercise} Comparative Analysis: Understanding Success and Failure
:label: ex-part1-task2

Now that you've implemented and tested different approaches, analyze your results:

1. Why does standard Least Squares achieve perfect reconstruction but wrong W?
2. Why does NNLS succeed where standard LS fails?
3. Why does Lasso fail despite W being highly sparse?

Think carefully about the optimization objectives and constraints of each method.
````

+++

````{solution} ex-part1-task2
:label: sol-part1-task2
:class: dropdown

**Why Standard Least Squares Fails**

Standard LS solves: $\min_{\mathbf{W}} ||\mathbf{X}_1 - \mathbf{W}\mathbf{Z}_1||_2^2$

The problem: **infinite solutions** achieve perfect reconstruction! Since we have more unknowns than constraints, the solution space is a high-dimensional manifold. LS picks one arbitrary solution from this manifold - it has no reason to prefer the true W.

**Why NNLS Succeeds**

NNLS adds the constraint: $\mathbf{W} \geq 0$ (all entries non-negative).

This works because:
- $w_{ij}$ represents **counts** (how many times name $j$ appears in document $i$)
- Counts cannot be negative!
- The non-negativity constraint **eliminates the infinite solution space**
- For the specific decoys used (`make_decoys_pair_avg_bump`), this constraint is sufficient for unique recovery


**Why Lasso Fails**

If $\mathbf{W}$ is 97% sparse, why did Lasso fail? The issue is not with sparsity itself, but rather how the method encourages it. Let's look at the objective: 

$$\min_{\mathbf{W}} ||\mathbf{X}_1 - \mathbf{W}\mathbf{Z}_1||_2^2 + \alpha ||\mathbf{W}||_1$$

The **key problem** is that the L1 penalty changes the optimization landscape and in particular the stationary points:
Lasso might be willing to pay reconstruction error to achieve a smaller $||\mathbf{W}||_1$! 


::::{div}
:class: p-1 hidden dark:block

:::{figure} ./images/int.png
:class: img_dark
Lasso picks non-zero $w_{\bot}$ to decrease the overall magnitude of $\mathbf{W}$ and thus its reconstruction $\mathbf{\hat{x}}$ might differ from the ground truth $\mathbf{x}$.
:::
::::

::::{div}
:class: p-1 dark:hidden
:::{figure} ./images/int.png
Lasso picks non-zero $w_{\bot}$ to decrease the overall magnitude of $\mathbf{W}$ and thus its reconstruction $\mathbf{\hat{x}}$ might differ from the ground truth $\mathbf{x}$.
:::
::::

Since we know that the problem allows for perfect reconstruction, maybe the better way would be to formulate it as a constrained optimization problem:

$$
\begin{aligned}
    \min_{\mathbf{W}}  ||\mathbf{W}||_0  \\
    \text{subject to } ||\mathbf{X}_1 - \mathbf{W}\mathbf{Z}_1||_2^2 = 0
\end{aligned}
$$

This says: "Among all **perfect** solutions, pick the sparsest." But L0 optimization is NP-complete.

**Alternative: Basis Pursuit**

A better formulation:
$$
\begin{aligned}
    \min_{\mathbf{W}}  ||\mathbf{W}||_1  \\
    \text{subject to } ||\mathbf{X}_1 - \mathbf{W}\mathbf{Z}_1||_2^2 \leq \epsilon
\end{aligned}
$$

::::{div}
:class: p-1 hidden dark:block

:::{image} ./images/int.png
:class: img_dark
:::
::::

::::{div}
:class: p-1 dark:hidden
:::{image} ./images/int.png
:::
::::

This maintains reconstruction quality while encouraging sparsity. See [Basis Pursuit solvers](https://pyproximal.readthedocs.io/en/stable/tutorials/basispursuit.html).

**Takeaway**: Constraints (like non-negativity) can be more powerful than regularization for uniqueness when perfect reconstruction is possible.
````

+++

### Reflection: Understanding Constraints

Now that you've solved it, let's understand WHY your solution works.

+++

````{exercise} Structural Assumptions
:label: ex-part1-q1

What structural assumptions about $\mathbf{W}$ were essential for your best solution to work? Think about:
- What makes a valid document-name count matrix?
- Which constraints are mathematically necessary vs. computationally helpful?
- What happens to the solution space when you remove each constraint?
````

````{solution} ex-part1-q1
:label: sol-part1-q1
:class: dropdown

The essential constraint is **non-negativity**: $w_{ij} \geq 0$. This is because $w_{ij}$ represents counts (how many times name $j$ appears in document $i$), which cannot be negative.

Additional helpful constraints:
- **Integer values**: $w_{ij} \in \mathbb{Z}_+$ (counts are whole numbers) - mathematically necessary unless but harder to constrain. For our case non-negativity was enough because of the way we designed the decoy generator.
- **Sparsity**: Most entries are zero - computationally helpful but not mathematically necessary with proper decoys
- **Unit norm for Z**: $||\mathbf{z}_j||_2 = 1$ - inherited from FastText embeddings, useful in some algorithms (is this necessary for our setup? idk)

Without non-negativity, the solution space becomes infinite because we can use negative weights to combine vectors.
````

+++

````{exercise} Decoy Analysis
:label: ex-part1-q2

Now look at `make_decoys_pair_avg_bump`. Analyze its properties:
- How are decoys constructed from true embeddings?
- Are decoys in the span of true embeddings? Can they be written as convex combinations of true embeddings?
- Can true embeddings be written as combinations of decoys (with non-negative weights)?
- Why do these properties matter for your solution?
````

````{solution} ex-part1-q2
:label: sol-part1-q2
:class: dropdown

The `make_decoys_pair_avg_bump` function creates decoys as:
```
d ≈ (z_i + z_j) / ||z_i + z_j|| + tiny_noise
```

Key properties:
- Decoys are **near the convex hull** of true embeddings (midpoints between pairs)
- Decoys **cannot be written as convex combinations** of true embeddings (unit norm + noise breaks this)
- True embeddings **cannot be written using decoys** with non-negative weights (geometric separation)

````

+++

````{exercise} Adversarial Design
:label: ex-part1-q3

Modify `make_decoys_pair_avg_bump` to create decoys that would **break** your best solution.

Implement your adversarial decoy generator, verify it breaks NNLS, and answer:
- What property did you exploit to break the solution?
- What additional constraint would be needed to recover $\mathbf{W}$ correctly now?
- Is enforcing this new constraint computationally tractable?

**Hint**: Consider what happens if decoys are convex combinations of true embeddings.

```{code-cell} ipython3
def make_decoys_convex_blend(Z_true, n_decoys, rng=None):
    """
    Adversarial decoy generator that breaks NNLS.
    Fill in your implementation.
    """
    # Your code here
    pass

# Test your adversarial decoys
# Z1_adversarial = np.vstack([Z1_gt, make_decoys_convex_blend(Z1_gt, n_decoys=K1, rng=42)])
# ... test with NNLS and show it fails
```
````

````{solution} ex-part1-q3
:label: sol-part1-q3
:class: dropdown

```{code-cell} ipython3
def make_decoys_convex_blend(Z_true, n_decoys, rng=None):
    """
    Creates decoys as convex combinations of true embeddings.
    These decoys break NNLS because they live in the convex hull.
    """
    r = np.random.default_rng(rng)
    K, D = Z_true.shape

    decoys = []
    for _ in range(n_decoys):
        # Pick 2-3 random true embeddings
        n_blend = r.integers(2, 4)
        indices = r.choice(K, size=n_blend, replace=False)
        weights = r.dirichlet(np.ones(n_blend))  # Random convex weights

        # Convex combination
        d = np.sum(weights[:, None] * Z_true[indices], axis=0)
        d /= np.linalg.norm(d) + 1e-12  # Unit norm
        decoys.append(d)

    return np.array(decoys)

# Test adversarial decoys
# Z1_adversarial = np.vstack([Z1_gt, make_decoys_convex_blend(Z1_gt, n_decoys=K1, rng=42)])

# NNLS will now fail to distinguish true embeddings from decoys
# solver = sklm.LinearRegression(fit_intercept=False, positive=True)
# solver.fit(Z1_adversarial.T, X1_gt.T)
# W1_adv = np.round(solver.coef_)
# evaluate_phase_1(W1_gt, W1_adv[:, :K1], Z1_gt, X1_gt)  # Check only true atom columns
```

**Exploitation**: Decoys now live in the convex hull of true embeddings. Since NNLS uses convex combinations (non-negative weights), it cannot distinguish between true atoms and their convex blends.

**Required constraint**: **Integer weights** ($w_{ij} \in \mathbb{Z}_+$). With this, fractional solutions like $0.3\mathbf{z}_A + 0.7\mathbf{z}_B$ are disallowed, forcing selection of true atoms.

**Tractability**: Mixed-Integer Programming is NP-hard in general, but with additional structure (sparsity, bounded counts) branch-and-bound solvers can be practical for moderate problem sizes.
````

+++

````{exercise} Theoretical Conditions
:label: ex-part1-q4

Under what mathematical conditions is the non-negative constraint sufficient for unique recovery of $\mathbf{W}$? When is it insufficient? Formalize your intuition from the previous questions.
````

````{solution} ex-part1-q4
:label: sol-part1-q4
:class: dropdown

TODO
````

+++

## The Noisy Signal

> After the first dump, the hackers realized outsiders could verify and sometimes recover exact name vectors. For the second release they were more cautious: they intentionally **perturbed** the published name embeddings just enough that individual vectors can't be trivially matched, but not so much that the Government can't confirm the leak is genuine. In other words, the released ($\mathbf{Z}_2'$) are **noisy, close-to-true** versions of the real name embeddings. Your job: use the documents themselves (the leaked ($\mathbf{X}_2$)) together with this noisy prior to recover both the true atoms and the counts.

+++

```{code-cell} ipython3
# TA generates this
Z_prime_noise = 0.4 # 0.3 is a bit too much
Z2_gt = Z_gt[-K2:]
Z2_init = Z2_gt + np.random.randn(K2, D) * Z_prime_noise
W2_gt = W_gt[~mask_1]
X2_gt = W2_gt @ Z_gt

# Given to student
# Z2_init
X2 = X[~mask_1]  # only the documents that were not decoded in PART 1

print("Initial Z2 vectors:")
for i in range(K2):
    similar_words = fasttext.similar_by_vector(Z2_init[i], topn=2)
    print(f"Z2 init vector {i}, {names[K1 + i]}: {[(w, round(s, 3)) for w, s in similar_words]}")
```

+++

````{exercise} Joint Recovery: Counts and Embeddings
:label: ex-part2-recovery

For this section, you have:
1. `X2`: Redacted embedding sums for documents not in Part 1
2. `Z1_gt`: The true embeddings recovered from Part 1
3. `Z2_init`: Noisy initial guesses for the remaining name embeddings

Your task: Recover both $\mathbf{W}_2$ and $\mathbf{Z}_2$ such that $\mathbf{X}_2 \approx \mathbf{W}_2 [\mathbf{Z}_1; \mathbf{Z}_2]$.

This is a **joint optimization** problem - you must simultaneously learn both counts and embeddings.

**Hints**:
- Think about alternating optimization
- You know $\mathbf{Z}_1$ exactly from Part 1
- You can use `Z2_init` as a warm start
- Remember the constraints: $\mathbf{W} \geq 0$, $||\mathbf{z}_i||_2 = 1$

Use the provided `evaluate_phase_2` function to assess your solution quality.
````

+++

````{solution} ex-part2-recovery
:label: sol-part2-recovery
:class: dropdown

Evaluation Functions

First, let's set up evaluation functions to track our progress:

```{code-cell} ipython3
def evaluate_phase_2(W2_recovered, Z2_recovered):
    mae = np.mean(np.abs(W2_gt - W2_recovered))
    print(f"W error ||W2_gt - W2'||: {mae:.7f}")

    for i in range(K2):
        similar_words = fasttext.similar_by_vector(Z2_recovered[i], topn=2)
        print(f"Z2 vector {i}, {names[K1 + i]}: {similar_words}")

def evaluate_step(X2, W_recovered, Z_current):
    x_err = norm(X2 - W_recovered @ Z_current)
    z_err = norm(Z2_gt - Z_current[K1:]) / norm(Z2_gt)
    w_err = np.mean(np.abs(W2_gt - np.round(W_recovered)))
    print(f"Rec Err: {x_err:.4f} | Z2 Err: {z_err:.4f} | W MAE: {w_err:.4f}")
```

Alternating Optimization Solution

The key insight is to use **alternating optimization**: fix one variable, optimize the other, repeat.

```{code-cell} ipython3
import numpy as np
from numpy.linalg import norm, lstsq
from sklearn.linear_model import LinearRegression


def solution_alternating(X2, Z1, Z2_init, iters=10):
    """
    Alternating optimization for joint W, Z2 recovery.

    W-step: NNLS (fix Z, solve for W)
    Z2-step: Least squares on residual (fix W, solve for Z2)
    Normalize rows of Z2 to maintain unit norm constraint
    """
    Z2 = Z2_init / (norm(Z2_init, axis=1, keepdims=True) + 1e-12)
    K1 = Z1.shape[0]

    for iteration in range(iters):
        # Concatenate known Z1 with current Z2 estimate
        Z = np.vstack([Z1, Z2])

        # W-step: Solve for W with Z fixed (NNLS)
        nnls = LinearRegression(positive=True, fit_intercept=False)
        nnls.fit(Z.T, X2.T)
        W = nnls.coef_  # (N, K1+K2)

        # Z2-step: Solve for Z2 with W fixed (LS on residual)
        R = X2 - W[:, :K1] @ Z1  # Remove contribution from known Z1
        Wu = W[:, K1:]  # Weights for unknown Z2
        Z2, *_ = lstsq(Wu, R, rcond=None)  # (K2, D)

        # Project back to unit norm constraint
        Z2 /= norm(Z2, axis=1, keepdims=True) + 1e-12

        print(f"Iteration {iteration + 1}:")
        evaluate_step(X2, W, np.vstack([Z1, Z2]))

    return W, Z2


W_final, Z_final = solution_alternating(X2, Z1_gt, Z2_init, iters=5)
print("\nFinal evaluation:")
evaluate_phase_2(W_final, Z_final)
```

Why This Works

**Alternating optimization** is effective here because:
1. Each subproblem (W-step, Z2-step) has a closed-form solution
2. The objective decreases monotonically (or stays constant)
3. Constraints are maintained throughout (non-negativity, unit norm)

This is a form of **block coordinate descent** applied to dictionary learning.

Extensions to Explore

Other approaches worth trying:
- **K-SVD**: Classic dictionary learning algorithm
- **MiniBatchDictionaryLearning**: Scalable sklearn implementation
- **Projected gradient descent**: More control over optimization
- **Adding regularization**: L1 on W for sparsity, or proximity penalty on Z2 to stay close to Z2_init

Notes for further exploration:
```python
# from sklearn.decomposition import MiniBatchDictionaryLearning
# from sklearn.decomposition import DictionaryLearning
```
````

+++