from enum import Enum


class InconsistentTrackPolicy(Enum):
    """
    What to do with a track that has two keypoints in the same image.

    Such a track joins observations of different scene points, usually through a
    wrong match. The policies trade kept observations against the risk of
    keeping a wrong one, and only tracks that see an image twice are affected.

    Attributes
    ----------
    DISCARD_TRACK : InconsistentTrackPolicy
        Remove the whole track. The default: the safest choice, as no observation
        of a suspect track survives, at the cost of every correct one in it.
    DISCARD_CONFLICTING_OBSERVATIONS : InconsistentTrackPolicy
        Remove the observations in images seen more than once, and keep the rest.
        The rest may still join two scene points through the wrong match.
    KEEP : InconsistentTrackPolicy
        Keep every observation, for a later stage such as robust triangulation to
        sort out.
    SPLIT_TRACK : InconsistentTrackPolicy
        Rebuild the track from its matches, most confident first by the
        builder's ``MatchOrder``, refusing every match that would put two
        keypoints of one image into one track: the greedy method for colorful
        components. Keeps every matched keypoint and recovers the scene points
        on both sides of a wrong match, as long as the wrong match is the least
        confident of its chain. Costs extra work on the inconsistent tracks
        only.
    """

    DISCARD_TRACK = "discard_track"
    DISCARD_CONFLICTING_OBSERVATIONS = "discard_conflicting_observations"
    KEEP = "keep"
    SPLIT_TRACK = "split_track"
