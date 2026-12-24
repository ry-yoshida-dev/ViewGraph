from enum import Enum


class MatchOrder(Enum):
    """
    Order in which splitting an inconsistent track merges its matches.

    The most confident match comes first; a match is refused when it would put
    two keypoints of one image into one track, so the least confident match of
    a wrong chain is the one cut. Ties go to the earlier match, by pair and then
    by row. Consistent tracks are not affected.

    Attributes
    ----------
    TRIANGLE_SUPPORT : MatchOrder
        Matches confirmed through more third images first: the number of
        triangles a match closes in the graph of matched keypoints, then the
        match count of its pair. A wrong match rarely closes triangles, so this
        needs no scores and cuts nearly only wrong matches. The default.
    MATCH_SCORE : MatchOrder
        Matches with higher ``ImagePair.match_scores`` first, such as a matcher's
        confidence. Every pair with matches must carry scores.
    PAIR_MATCH_COUNT : MatchOrder
        Matches of pairs with more matches first. The cheapest order, but blind
        to the individual matches of a pair.
    """

    TRIANGLE_SUPPORT = "triangle_support"
    MATCH_SCORE = "match_score"
    PAIR_MATCH_COUNT = "pair_match_count"
