"""
classify_packing_motifs.py

Classify molecule-pair packing motifs from subunit-subunit distance matrices.

Each molecule is made of several subunits; for a pair of molecules you can
build a distance matrix D[i, j] = distance between subunit i of molecule A
and subunit j of molecule B. Different packing motifs correspond to
different *patterns* of which entries are smallest, not to the absolute
distance scale. Because each molecule is mirror-symmetric, a matrix and its
row-flip / column-flip / transpose (and combinations thereof - 8 variants
total, the dihedral group D4) represent the SAME physical motif.

This module:
  1. builds a template library from known example matrices (one or more
     per motif),
  2. classifies new matrices by Spearman rank-correlation against every
     symmetry-equivalent orientation of every template,
  3. returns the best-matching motif and a confidence score,
  4. provides a convenience function to classify a whole batch and return
     a tidy results table (pandas DataFrame).

Usage
-----
    import numpy as np
    from classify_packing_motifs import MotifClassifier

    templates = {
        "corner": example_corner,          # np.ndarray, shape (n, n)
        "edge": example_edge,
        "center": example_center,
        "diagonal_band": example_diag,
    }

    clf = MotifClassifier(templates)

    label, score, scores_all = clf.classify(new_matrix)

    # batch classification -> DataFrame with one row per matrix
    df = clf.classify_batch(list_of_matrices, names=list_of_pair_ids)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
import pandas as pd

def symmetry_group(matrix: np.ndarray) -> list[np.ndarray]:
    """Return all 8 D4-symmetry-equivalent versions of a square matrix.

    These correspond to: identity, row-flip, column-flip, both flips,
    and the transpose of each of those - i.e. all relabellings of
    subunits consistent with each molecule being mirror-symmetric and
    the two molecules being interchangeable (row/col swap = transpose).
    """
    m = np.asarray(matrix)
    variants = []
    for flipped in (m, m[::-1, :], m[:, ::-1], m[::-1, ::-1]):
        variants.append(flipped)
        variants.append(flipped.T)
    return variants

def characteristic_distance(matrix: np.ndarray, metric: str = "min") -> float:
    """A single number summarising how close a molecule pair actually is,
    used both for the coupling-distance cutoff and the absolute-scale
    similarity term.

    metric='min' (default) is the closest subunit-subunit contact
    metric='mean' is also available if you want a
    gentler, whole-matrix notion of "closeness" instead.
    """
    m = np.asarray(matrix)
    if metric == "min":
        return float(np.min(m))
    elif metric == "mean":
        return float(np.mean(m))
    elif metric == "minmean":
        return float(np.min(m)) + float(np.mean(m))
    else:
        raise ValueError("metric must be 'min','mean' or 'minmean'")
        
def _rank_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two same-shape matrices,
    computed on their flattened entries. Scale-invariant: only the
    ordering of distances matters, not their absolute values.
    """
    rho, _ = spearmanr(a.ravel(), b.ravel())
    return float(rho)

def _scale_similarity(a: np.ndarray, b: np.ndarray, length_scale: float,
                       metric: str = "min") -> float:
    """Gaussian similarity between the characteristic distances of two
    matrices, in [0, 1]. Unlike `_rank_similarity`, this makes ABSOLUTE
    separation matter: two matrices with identical pattern but very
    different overall scale (e.g. a tight vs. a loose version of
    "corner" contact) will score lower here, even though their rank
    correlation is unaffected by scale.

    `length_scale` sets how forgiving the comparison is (in the same
    distance units as your matrices, e.g. Angstrom) - two characteristic
    distances this far apart score ~0.6; several multiples of it apart
    score ~0. Pick it based on how much natural spread you see across
    your own reference examples of the same motif (e.g. the std of their
    characteristic distances), not an arbitrary default.
    """
    da = characteristic_distance(a, metric=metric)
    db = characteristic_distance(b, metric=metric)
    return float(np.exp(-((da - db) ** 2) / (2.0 * length_scale ** 2)))

def _dot_similarity(a: float, b: float, dot_tol: float = 0.5) -> float:
    """Gaussian similarity, in [0, 1], between the orientation between
    the central BT units of the two dimers. dot_tol sets how forgiving the 
    comparison is. 
    """
    sq_dist = float(np.sum((a - b) ** 2))
    return float(np.exp(-sq_dist / (2.0 * dot_tol ** 2)))

def align_examples(examples: list[np.ndarray],                   
                    reference_index: int = 0):
    """Align a set of reference examples of the SAME motif onto a common
    orientation before averaging them into a template.

    This picks one example as a reference (`reference_index`, default the
    first), then for every other example finds whichever of its 8
    symmetry-equivalent variants best matches the reference (by Spearman
    rank correlation), and returns that re-oriented version. 

    Parameters
    ----------
    examples : list of (n x n) arrays, all examples of ONE motif.
    reference_index : which example to treat as the orientation anchor.

    Returns
    -------
    aligned_matrices : list of (n x n) arrays, all in a common orientation.
    alignment_scores : list of float, the rank-correlation each example
        achieved against the reference once aligned - inspect these for
        any example that aligns poorly (low score).
    """
    examples = [np.asarray(e) for e in examples]

    reference = examples[reference_index]
    aligned_matrices, alignment_scores = [], []
    for i, ex in enumerate(examples):
        if i == reference_index:
            aligned_matrices.append(ex)           
            alignment_scores.append(1.0)
            continue
        best_score, best_variant = -np.inf, None
        for variant in symmetry_group(ex):
            score = _rank_similarity(reference, variant)
            if score > best_score:
                best_score, best_variant = score, variant
        aligned_matrices.append(best_variant)
        alignment_scores.append(best_score)

    return aligned_matrices, alignment_scores


def build_averaged_template(examples: list[np.ndarray],                             
                             reference_index: int = 0,
                             verbose: bool = True):
    """Convenience wrapper: align a set of same-motif examples (see
    `align_examples`) and average them into a single template matrix.

    Returns
    -------
    template_matrix : (n x n) array, the aligned average.
    template_vector : array or None, the aligned average COM vector.
    alignment_scores : list of float, per-example alignment quality
        (see `align_examples`).
    """
    aligned_matrices, alignment_scores = align_examples(examples, 
                                            reference_index=reference_index)
    template_matrix = np.mean(aligned_matrices, axis=0)

    if verbose:
        print("Alignment scores vs reference "
              f"(example {reference_index}): "
              + ", ".join(f"{s:.3f}" for s in alignment_scores))
        low = [i for i, s in enumerate(alignment_scores) if s < 0.8]
        if low:
            print(f"  Warning: example(s) {low} aligned poorly (score < 0.8) - "
                  "double-check these belong to this motif.")
    return template_matrix, alignment_scores

class MotifClassifier:
    """Classify subunit-distance matrices against a library of motif templates,
    accounting for mirror-symmetry-induced row/column/transpose ambiguity.
    """

    def __init__(self, templates: dict[str, np.ndarray],
                 scale_weight: float = 0.0,
                 scale_length: float | None = None,
                 scale_metric: str = "min",
                 dot_templates: dict[str, np.ndarray] | None = None,
                 dot_weight: float = 0.0,
                 dot_tol: float = 0.01):
        """
        Parameters
        ----------
        templates : dict mapping motif name -> example distance matrix (n x n).
            If you have several clean examples of a motif, pass one and
            average separately.
        scale_weight : float in [0, 1]
            Weight given to absolute-distance similarity (see
            `characteristic_distance`/`_scale_similarity`) alongside the
            (scale-invariant) rank similarity. Use this if you want two
            matrices with the same *pattern* but very different overall
            separation to score as less similar.
            Default 0 keeps the original scale-invariant behaviour.
        scale_length : float, required if scale_weight > 0
            Length scale (same units as your matrices) controlling how
            quickly scale-similarity falls off with distance mismatch -
            see `_scale_similarity`. Choose it from the spread of
            characteristic distances across your own reference examples
            of the same motif.
        scale_metric : 'min' (default) or 'mean' - passed through to
            `characteristic_distance`.  
        dot_weight : float in [0, 1]
            Weight given to the dot product similarity alongside
            the rank similarity. Default 0 disables this term.
        dot_tol : float
            Tolerance for the dot-product comparison. Only used if
            diag_weight > 0.            
            
        The weights are combined as: score = rank_score            
            + scale_weight * (scale_score - rank_score)    [always, if >0]
            + dot_weight  * (diag_score   - rank_score)  [always, if >0]
        i.e. the extra term nudges the base rank score up or down rather
        than diluting it via a strict renormalised weighted average.            
        """
        shapes = {np.asarray(t).shape for t in templates.values()}
        if len(shapes) > 1:
            raise ValueError(f"All templates must have the same shape, got {shapes}")
        if not 0.0 <= scale_weight <= 1.0:
            raise ValueError("scale_weight must be between 0 and 1")
        if scale_weight > 0 and scale_length is None:
            raise ValueError("scale_length must be given if scale_weight > 0")
        if not 0.0 <= dot_weight <= 1.0:
            raise ValueError("dot_weight must be between 0 and 1")   
        self.templates = {name: np.asarray(t) for name, t 
                          in templates.items()}
        self.dots = {name: d for name, d 
                     in dot_templates.items()}
        # Precompute the 8 symmetry-equivalent orientations of each template once.
        self.scale_weight = scale_weight
        self.scale_length = scale_length
        self.scale_metric = scale_metric   
        self.dot_weight = dot_weight
        self.dot_tol = dot_tol        
        self._template_variants = {name: symmetry_group(t) for name, t 
                                   in self.templates.items()} 
                                   

    def score_all(self, matrix: np.ndarray,
                  dot_product: float = 0.0) -> dict[str, float]:
        """Best similarity score of `matrix` against each motif template,
        maximised over the 8 symmetry-equivalent orientations of the template.
        """
        matrix = np.asarray(matrix)
        if matrix.shape != next(iter(self.templates.values())).shape:
            raise ValueError(
                f"Matrix shape {matrix.shape} does not match template shape "
                f"{next(iter(self.templates.values())).shape}"
            )

        scores = {}
        for name, variants in self._template_variants.items():
            best = -np.inf
            for variant_matrix in variants:
                rank_score = _rank_similarity(matrix, variant_matrix)
                combined = rank_score
                if self.scale_weight > 0:
                    scale_score = _scale_similarity(matrix, 
                                                    variant_matrix, 
                                                    self.scale_length, 
                                                    metric=self.scale_metric)
                    combined += self.scale_weight * (scale_score - rank_score)
                if self.dot_weight > 0:
                    dot_score = _dot_similarity(dot_product, 
                                                 self.dots[name], 
                                                 dot_tol=self.dot_tol)
                    combined += self.dot_weight * (dot_score - rank_score)
                if combined > best:
                    best = combined
            scores[name] = best
        return scores

    def classify(self, matrix: np.ndarray,
                  dot_product: float = 0.0) -> tuple[str, float, dict[str, float]]:
        """Classify a single distance matrix.

        Returns
        -------
        label : str
            Name of the best-matching motif.
        score : float
            Its similarity score (Spearman rho, 1.0 = perfect match).
        scores_all : dict[str, float]
            Scores against every template, for inspecting ambiguous cases.
        """
        scores = self.score_all(matrix, dot_product)
        label = max(scores, key=scores.get)
        return label, scores[label], scores

    def classify_batch(self, matrices, dot_products=None,
                       names=None, ambiguity_tol: float = 0.05):
        """Classify a list/array of matrices and return a results table.

        Parameters
        ----------
        matrices : sequence of (n x n) arrays
        names : optional sequence of identifiers (e.g. molecule-pair IDs),
            same length as `matrices`. Defaults to integer index.
        ambiguity_tol : float
            If the top two scores for a matrix are within this tolerance
            of each other, the row is flagged as "ambiguous" so it can be
            checked by eye rather than trusted blindly.

        Returns
        -------
        pandas.DataFrame (if pandas available) with columns:
            name, label, score, runner_up, runner_up_score, ambiguous
        or, if pandas is not installed, a list of dicts with the same keys.
        """
        if names is None:
            names = list(range(len(matrices)))
        if dot_products is None:
            dot_products = np.zeros(len(matrices))
        if len(names) != len(matrices):
            raise ValueError("`names` must be the same length as `matrices`")
        if len(dot_products) != len(matrices):
            raise ValueError("`names` must be the same length as `matrices`")

        rows = []
        for name, m, d in zip(names, matrices, dot_products):
            label, score, scores_all = self.classify(m,d)
            ranked = sorted(scores_all.items(), key=lambda kv: kv[1], reverse=True)
            runner_up, runner_up_score = ranked[1] if len(ranked) > 1 else (None, np.nan)
            ambiguous = (score - runner_up_score) < ambiguity_tol if len(ranked) > 1 else False
            rows.append({
                "name": name,
                "label": label,
                "score": score,
                "runner_up": runner_up,
                "runner_up_score": runner_up_score,
                "ambiguous": ambiguous,
            })

        return pd.DataFrame(rows)



