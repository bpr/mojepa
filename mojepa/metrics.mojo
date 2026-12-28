"""Measures of how good predictions are (`mojepa.metrics`)."""

from minigrad.errors import TensorError


def average_precision(
    scores: List[Float64], truth: List[Bool]
) raises TensorError -> Float64:
    """Computes the area under the precision-recall curve, as a sum.

    Every distinct score is a threshold. From the highest down, each
    contributes its precision times the recall it adds. This is
    scikit-learn's `average_precision_score`.

    Args:
        scores: How likely each sample is thought to be positive, on any
            scale.
        truth: Whether each is.

    Returns:
        A number from 0 to 1: 1 if every positive sample scores above
        every negative one, and 0 if there are no positive ones.

    Raises:
        TensorError: If the lengths differ, or a score is NaN.
    """
    var n = len(scores)
    if len(truth) != n:
        raise TensorError(
            .shape, t"average_precision: {n} scores for {len(truth)} samples"
        )
    var positives = 0
    var order = List[Int](capacity=n)
    for i in range(n):
        if scores[i] != scores[i]:
            raise TensorError(.value, t"average_precision: score {i} is NaN")
        positives += Int(truth[i])
        order.append(i)
    sort(order, lambda (a: Int, b: Int) {imm} -> Bool: scores[a] > scores[b])
    var sum = 0.0
    var hits = 0
    var i = 0
    while i < n:
        # Samples of equal score are all above the threshold or none.
        var score = scores[order[i]]
        var found = 0
        while i < n and scores[order[i]] == score:
            found += Int(truth[order[i]])
            i += 1
        hits += found
        sum += Float64(found) * Float64(hits) / Float64(i)
    return sum / Float64(max(positives, 1))
