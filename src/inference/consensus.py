"""Reference-free voting over complete documents, with the strongest model first."""

import warnings

from rapidfuzz.distance import Levenshtein

from src.preprocessing.noise import line_mask


def medoid(lines):
    """Minimum total character distance. Input order breaks ties."""
    return min(lines, key=lambda x: sum(Levenshtein.distance(x, y) for y in lines))


def _edits(base, other):
    """Map each changed character or insertion gap to its proposed text."""
    edits = {}
    for op, i, j in Levenshtein.editops(base, other):
        if op == "insert":
            edits[2*i] = edits.get(2*i, other[:0]) + other[j:j+1]
        else:
            edits[2*i+1] = other[:0] if op == "delete" else other[j:j+1]
    return edits


def vote(base, left, right, *, substitutions_only=False):
    """Keep the base except where both other models propose the same aligned edit."""
    if base == left or base == right:
        return base
    if left == right and not substitutions_only:
        return left
    a, b = _edits(base, left), _edits(base, right)
    parts = []
    start = 0
    for key in sorted(a.keys() & b.keys()):
        if a[key] != b[key]:
            continue
        pos, consumes = divmod(key, 2)
        if substitutions_only and (not consumes or not a[key]):
            continue
        parts.extend((base[start:pos], a[key]))
        start = pos + consumes
    parts.append(base[start:])
    return "".join(parts) if isinstance(base, str) else [w for piece in parts for w in piece]


def combine(source, candidates, strategy="vote", strict=False):
    """Combine exactly three model families. Never shift lines to force a match.

    If no model keeps the source line layout, return the first candidate (M2)
    with a warning, so one row cannot stop a submission; strict=True raises.
    """
    if len(candidates) != 3 or strategy not in ("medoid", "vote", "substitutions", "words"):
        raise ValueError("Expected three candidates and a known voting strategy")
    mask = line_mask(source)
    valid = [x for x in candidates if line_mask(x) == mask]
    if len(valid) != len(candidates):
        if not valid:
            if strict:
                raise ValueError("No model preserved the source line layout")
            warnings.warn("No model preserved the source line layout; using the first candidate")
            return candidates[0]
        return valid[0]
    result = []
    for lines in zip(*(x.split("\n") for x in candidates)):
        if strategy == "medoid":
            chosen = medoid(lines)
        elif strategy == "words":
            chosen = " ".join(vote(*(line.split(" ") for line in lines)))
        else:
            chosen = vote(*lines, substitutions_only=strategy == "substitutions")
        result.append(chosen if bool(chosen.strip()) == bool(lines[0].strip()) else lines[0])
    return "\n".join(result)


def prefer_base(source, base, voted, threshold=0.03):
    """Abstain on large document changes only if the base preserves layout."""
    if not 0 < threshold <= 1:
        raise ValueError("Expected a change threshold in (0, 1]")
    if line_mask(base) != line_mask(source):
        return False
    return Levenshtein.distance(base, voted) / max(1, len(base)) >= threshold


def guarded_vote(source, candidates, threshold=0.03):
    """Order candidates as M2, M4, M1. No target or dev flags are used."""
    voted = combine(source, candidates)
    return candidates[0] if prefer_base(source, candidates[0], voted, threshold) else voted
