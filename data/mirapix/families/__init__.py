"""Families of events and questions added to a stream.

One module per family. A family registers itself with :func:`data.mirapix.plan.register_family`
and is imported here, which is what makes the builder run it.
"""

from . import (  # noqa: F401
    anyres,
    appearance_count,
    camera_pan,
    caption_order,
    caption_recap,
    deferred,
    docci_scan,
    grid,
    grid_reading,
    identity_recurrence,
    image_diff,
    moving_object,
    region_alert,
    scene_transition,
    sequence,
    sufficiency,
    table_tracking,
    temporal_count,
    timestamps,
    transform,
)
