from enum import Enum


class InconsistentTrackPolicy(Enum):
    """
    What to do with a track that has two keypoints in the same image.

    Such a track joins observations of different scene points, usually through a
    wrong match.
    """

    DISCARD_TRACK = "discard_track"
    """Remove the whole track."""
    DISCARD_CONFLICTING_OBSERVATIONS = "discard_conflicting_observations"
    """Remove the observations in images seen more than once, and keep the rest."""
    KEEP = "keep"
    """Keep every observation."""
