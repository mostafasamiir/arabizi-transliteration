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


def _recover_layout(source, candidates, row_id):
    """Only move blank lines when every source content line has a counterpart."""
    layout = source.split("\n")
    expected = sum(bool(line.strip()) for line in layout)
    if not expected:
        return source
    counts = []
    for candidate in candidates:
        content = [line for line in candidate.split("\n") if line.strip()]
        counts.append(len(content))
        if len(content) == expected:
            ordered = iter(content)
            return "\n".join(next(ordered) if line.strip() else line for line in layout)

    # Do not invent, split or drop translated content to make the counts match.
    first = next((i for i, n in enumerate(counts) if n), None)
    action = "all predictions empty" if first is None else f"using candidate {first + 1}"
    warnings.warn(
        f"Unresolved layout for row {row_id}: expected {expected} content lines, "
        f"received {counts}, {action}. Inspect before submission.",
        stacklevel=3,
    )
    return "" if first is None else candidates[first]


def combine(source, candidates, strategy="vote", strict=False, *, row_id=None):
    """Combine three model families in priority order.

    Prefer an exact layout over any repair. If none matches, strict mode
    raises. Otherwise restore blanks when possible and warn on unresolved rows.
    """
    if len(candidates) != 3 or strategy not in ("medoid", "vote", "substitutions", "words"):
        raise ValueError("Expected three candidates and a known voting strategy")
    mask = line_mask(source)
    valid = [x for x in candidates if line_mask(x) == mask]
    if len(valid) != len(candidates):
        if not valid:
            if strict:
                raise ValueError("No model preserved the source line layout")
            return _recover_layout(source, candidates, row_id)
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


def guarded_vote(source, candidates, threshold=0.03, *, row_id=None):
    """Order candidates as M2, M4, M1. Optional row_id only labels warnings."""
    voted = combine(source, candidates, row_id=row_id)
    return candidates[0] if prefer_base(source, candidates[0], voted, threshold) else voted


# Weighted four-model vote (frozen controls m1234_weighted_v1, 9.5288% dev CER;
# m1234_weighted_wordlm_v1, 9.4868%, the same rule with the word_lm M1; and
# m1234_weighted_m2ft_v1, 9.4760%, which also swaps in the fine-tuned M2; and
# m1234_weighted_newmodels_v1, 9.4307%, with the fine-tuned M3 and continued M4 as well).
WEIGHTED_ORDER = ("M2", "M3", "M4", "M1")
WEIGHTS = (1, 2, 1, 1)


def weighted_line(lines, weights, edits=_edits):
    """Apply each aligned edit backed by a strict weighted majority of all votes.

    lines[0] is the anchor and keeps its own vote. The anchor line is kept if
    voting would erase its content. edits lets a caller pass a cached _edits.
    """
    base = lines[0]
    proposals = {}
    for other, weight in zip(lines[1:], weights[1:]):
        for key, text in edits(base, other).items():
            proposals[(key, text)] = proposals.get((key, text), 0) + weight
    total = sum(weights)
    parts = []
    start = 0
    for (key, text), support in sorted(proposals.items()):
        if 2 * support > total:
            pos, consumes = divmod(key, 2)
            parts.extend((base[start:pos], text))
            start = pos + consumes
    result = "".join(parts) + base[start:]
    return result if result.strip() else base


def weighted_vote(source, candidates, weights=WEIGHTS, *, row_id=None):
    """Vote line by line when all four candidates keep the source layout.

    Otherwise take the first layout-compatible candidate in order; if none
    qualifies, recover blank lines where possible and warn (as combine does).
    """
    if len(candidates) != 4 or len(weights) != 4:
        raise ValueError("Expected four candidates (M2, M3, M4, M1) and four weights")
    mask = line_mask(source)
    valid = [x for x in candidates if line_mask(x) == mask]
    if len(valid) != len(candidates):
        return valid[0] if valid else _recover_layout(source, candidates, row_id)
    return "\n".join(weighted_line(lines, weights)
                     for lines in zip(*(x.split("\n") for x in candidates)))


def weighted_guarded_vote(source, candidates, weights=WEIGHTS, threshold=0.05, *, row_id=None):
    """Candidates in the order M2, M3, M4, M1. Return M2 when the vote changes at
    least threshold of its characters and M2 keeps the layout."""
    voted = weighted_vote(source, candidates, weights, row_id=row_id)
    return candidates[0] if prefer_base(source, candidates[0], voted, threshold) else voted
