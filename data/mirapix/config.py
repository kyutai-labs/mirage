"""Configuration of a MIRAPIX stream. The defaults are the values of the MIRAGE paper."""

from dataclasses import dataclass, field


@dataclass
class MirapixConfig:
    """Everything that shapes a stream. A family adds its own fields here.

    :param frames_per_stream: source rows drawn per stream, about 140 examples.
    :param seconds_per_frame: time between two frames at normal speed.
    :param speed_choices: each stream plays at one of these speeds, which divide ``seconds_per_frame``.
    :param caption_fraction: share of the draws taken from the caption sources, the rest from the
        question answering ones.
    :param mcq_layout_fraction: share of the multiple choice questions rewritten in the layout of an
        evaluation benchmark.
    :param document_subset_weight: factor on the size of the document, chart and table subsets in
        the draw.
    :param subset_weights: further factors on the size of single subsets.
    :param proactive_fraction: chance that a caption frame becomes a standing instruction, answered
        when a matching frame appears.
    :param retrospective_fraction: chance that a question frame becomes a look-back, asked later.
    :param schedule_margin: frames kept free before a standing instruction and after a look-back.
    :param max_answer_chars: longest answer a look-back may owe, 0 for no limit.
    :param midstream_instruction_fraction: share of the instructions given in the middle of the
        stream, at an earlier caption frame, instead of in the preamble.
    :param retrospective_min_delay: frames between the moment and a look-back about it.
    :param tail_question_fraction: share of the streams keeping one look-back for the very end.
    :param unnamed_target_fraction: share of the plain instructions that state the event without
        naming what to say, the model echoing the condition.
    :param unnamed_echo_max_words: longest condition that is echoed.
    :param quoted_literal_fraction: share of the plain codewords replaced by a quoted phrase of the
        condition.
    :param content_fire_target_fraction: share of the remaining rules answered with words of their
        condition instead of a codeword.
    :param thinning_fraction: share of the streams that lose some of their spoken units.
    :param thinning_sparse_fraction: share of the thinned streams that keep only a handful.
    :param thinning_sparse_max: most units a sparse stream keeps.
    :param thinning_mild_alpha: first shape of the beta law of the share a mild stream keeps.
    :param thinning_mild_beta: second shape of that law.
    :param thinning_min_questions: fewest units a thinned stream keeps.
    :param no_system_prompt_fraction: share of the streams without a system prompt.
    :param max_images_per_stream: most images a stream may hold once families have inserted frames,
        and past which a page is no longer tiled.
    :param detection_fraction: chance that a draw takes a detection still instead of a caption or
        question answering row.
    :param image_diff_source_fraction: chance that a draw takes an image pair, the source of the
        image difference clips.
    :param camera_pan_fraction: chance that a detection still with a standing instruction becomes a
        camera move.
    :param camera_pan_dissolve_fraction: share of the moves that cross-fade between two still views
        of the picture instead of moving a camera.
    :param camera_pan_zoom_out_fraction: share of the camera moves that zoom out when a pan would
        also do.
    :param camera_pan_never_fire_fraction: share of the moves that never show the announced object.
    :param camera_pan_wrong_object_fraction: share of the moves that show another object than the
        announced one.
    :param camera_pan_name_direction_fraction: share of the pans whose instruction names the
        direction of travel.
    :param camera_pan_name_move_fraction: share of the instructions that say how the camera moves
        instead of only what comes into view.
    :param camera_pan_min_frames: fewest frames of a move.
    :param camera_pan_max_frames: most frames of a move.
    :param camera_pan_max_step_frac: furthest a corner of the window moves between two frames, as a
        fraction of the shorter side of the picture.
    :param camera_pan_min_object_frac: smallest area of the announced object, as a fraction of the
        picture.
    :param camera_pan_min_window_frac: smallest window, as a fraction of the shorter side of the
        picture.
    :param camera_pan_max_window_frac: largest window, as a fraction of the shorter side.
    :param camera_pan_min_window_pixels: smallest window in pixels of the picture.
    :param camera_pan_window_object_scale: size of the window as a multiple of the object's extent.
    :param camera_pan_reveal_fraction: share of the object a window must show to reveal it.
    :param camera_pan_reveal_occupancy: share of the window the object must fill to reveal it.
    :param camera_pan_hidden_occupancy: most of the window an object may fill and still count as
        hidden.
    :param camera_pan_reveal_band_floor: share of the object a window must show for the frames before
        the reveal to be left out of the loss.
    :param image_diff_fraction: chance that an image pair with a standing instruction becomes a
        clip.
    :param image_diff_min_frames: fewest frames of a clip.
    :param image_diff_max_frames: most frames of a clip.
    :param image_diff_min_gap_frames: frames between the instruction and the swap.
    :param image_diff_min_tail_frames: frames after the swap.
    :param image_diff_pre_roll_max_frames: most frames shown before the instruction.
    :param image_diff_pre_roll_hidden_fraction: share of the clips whose pre-roll keeps the change
        out of view.
    :param image_diff_fade_fraction: share of the clips whose swap is spread over blended frames.
    :param image_diff_never_fire_fraction: share of the clips in which no swap happens.
    :param image_diff_wrong_diff_fraction: share of the clips whose instruction describes a change
        that does not happen.
    :param image_diff_describe_fraction: share of the clips whose instruction does not name what to
        say, the model describing the change.
    :param image_diff_camera_attempts: camera paths tried before a clip is given up.
    :param image_diff_tight_crop: smallest window of the camera, as a fraction of the shorter side.
    :param image_diff_wide_crop: largest window of the camera, as a fraction of the shorter side.
    :param image_diff_min_changed_share: share of the view that must visibly change at the swap.
    :param scene_transition_fraction: chance that a stream gets transitions between its scenes.
    :param scene_transition_min_frames: fewest frames of a transition.
    :param scene_transition_max_frames: most frames of a transition.
    :param scene_transition_max_share: most frames the transitions of a stream may add, as a
        fraction of its frames.
    :param docci_scan_fraction: share of the streams with a camera scan over a DOCCI photograph.
    :param docci_scan_max_frames: most frames a scan may take.
    :param region_alert_fraction: share of the streams carrying region alerts.
    :param region_alert_ask_weights: weights of one, two, three and four alerts in a stream.
    :param region_alert_shape_weights: weights of the three shapes of a condition: one frame, two
        frames in a row, or a camera move between two regions followed by a new scene.
    :param region_alert_retrospective_fraction: share of the alerts told afterwards instead of
        watched for.
    :param region_alert_min_lead_frames: fewest unrelated frames before a condition begins.
    :param region_alert_max_lead_frames: most unrelated frames before a condition begins.
    :param region_alert_hold_frames: frames a region is held at each end of the camera move.
    :param region_alert_min_pan_frames: fewest frames the camera takes between two regions.
    :param region_alert_max_pan_frames: most frames the camera takes between two regions.
    :param region_alert_zoom_scale_min: tightest crop around a region, as a multiple of its extent.
    :param region_alert_zoom_scale_max: widest crop around a region, as a multiple of its extent.
    :param region_alert_context_scale: crop around a region when the whole frame is the condition.
    :param region_alert_min_window_pixels: smallest crop in source pixels.
    :param region_alert_max_caption_chars: longest description the model is asked to repeat.
    :param moving_object_fraction: share of the streams with clips of moving objects.
    :param moving_object_max_clips: most clips in one stream.
    :param moving_object_arrival_fraction: share of the clips that ask when the object reaches a
        region, the others ask how many times it crossed the view.
    :param moving_object_never_fraction: share of the clips where the object never arrives, or
        never crosses.
    :param moving_object_min_frames: fewest frames of a clip.
    :param moving_object_max_frames: most frames of a clip.
    :param moving_object_arrival_band_margin: how far below a full overlap the object is still
        undecided, its frames then being left out of the loss.
    :param moving_object_max_crossings: most passes through view of the named object.
    :param moving_object_max_distractors: most further objects travelling alongside it.
    :param moving_object_moving_background_fraction: share of the crossing clips whose background
        pans.
    :param table_tracking_fraction: share of the streams with a run of table frames.
    :param table_tracking_min_run: fewest frames of a run.
    :param table_tracking_max_run: most frames of a run.
    :param table_tracking_memory_fraction: share of the questions about a change since they were
        asked, which cannot be answered from the frame alone.
    :param table_tracking_never_fire_fraction: share of the questions whose condition never holds.
    :param table_tracking_moving_background_fraction: share of the runs whose table sits over a
        panning photograph.
    :param image_size: side of the square every frame is resized to by the model.
    :param identity_recurrence_fraction: share of the streams in which instructions point at "this
        image" and the model speaks when it comes back.
    :param identity_recurrence_min_occurrences: fewest returns of the image.
    :param identity_recurrence_max_occurrences: most returns of the image.
    :param identity_recurrence_first_only_fraction: share asking for the first return only.
    :param identity_recurrence_never_fire_fraction: share whose image never returns.
    :param identity_recurrence_transform_fraction: share of the frames shown dimmer, sharper or
        blurred, recurrences and others alike, so that the change does not give the answer away.
    :param caption_recap_fraction: share of the streams with a question recapping what several
        images showed.
    :param caption_recap_min_images: fewest images a recap covers.
    :param caption_recap_max_images: most images a recap covers.
    :param caption_sequence_aug_fraction: share of the streams with an instruction naming an ordered
        sequence of images.
    :param caption_sequence_min_length: fewest images in the sequence.
    :param caption_sequence_max_length: most images in the sequence.
    :param caption_transform_aug_fraction: share of the streams with an instruction naming a
        transformed version of an earlier image.
    :param caption_transform_max_negatives: most decoys shown before the matching image.
    :param caption_temporal_count_fraction: share of the streams with an instruction to speak at
        the nth appearance of an image.
    :param caption_temporal_count_min_ordinal: lowest appearance asked for.
    :param caption_temporal_count_max_ordinal: highest appearance asked for.
    :param caption_temporal_count_max_occurrences: most appearances of the image.
    :param caption_temporal_count_never_fire_fraction: share that stops before the nth appearance.
    :param caption_grid_aug_fraction: share of the streams with an instruction naming the cell of a
        four panel grid.
    :param caption_grid_max_negatives: most earlier grids with the target in the wrong cell.
    :param caption_grid_reading_fraction: share of the free caption frames turned into a grid asked
        about afterwards.
    :param appearance_count_fraction: share of the streams with a question counting how often an
        image was shown.
    :param appearance_count_min_occurrences: fewest repeats of the image.
    :param appearance_count_max_occurrences: most repeats of the image.
    :param caption_order_fraction: share of the streams with questions on which of two captions came
        first.
    :param caption_order_min_probes: fewest such questions.
    :param caption_order_max_probes: most such questions.
    :param caption_order_repeat_fraction: share of the questions that plant a repeat of one caption.
    :param sufficiency_probe_fraction: share of the streams with questions on whether enough has
        been shown to say what followed an image.
    :param sufficiency_probe_min: fewest such questions.
    :param sufficiency_probe_max: most such questions.
    :param deferred_caption_fraction: chance, drawn once per item, of an instruction to describe an
        image that arrives after a named one.
    :param deferred_question_fraction: the same for a question answered on that image.
    :param deferred_mcq_fraction: the same for a multiple choice question.
    :param deferred_max_items: most deferred items per kind in a stream.
    :param deferred_min_gap: frames between delivery of the instruction and the anchor, and between
        the anchor and any frame an answer rests on.
    :param deferred_scene_neutral_fraction: share of the instructions that call the anchor's
        surroundings a scene instead of naming an image.
    :param deferred_watch_cue_fraction: share of the instructions opening with a cue to keep
        watching.
    :param deferred_excluded_subsets: subsets the deferred questions are never drawn from.
    :param timestamp_question_fraction: share of the streams with questions on when something was on
        screen.
    :param timestamp_question_min: fewest such questions.
    :param timestamp_question_max: most such questions.
    :param anyres_fraction: chance that a page asked about as a look-back is shown as tiles.
    :param anyres_immediate_fraction: the same for a page asked about at once.
    :param anyres_min_downscale: least loss of detail, as a linear factor, that makes a page worth
        tiling.
    :param anyres_tile_px: side of a tile.
    :param anyres_tile_overlap: share of a tile its neighbour repeats.
    :param anyres_max_tiles: most tiles a page is cut into.
    """

    frames_per_stream: int = 140
    seconds_per_frame: float = 1.0
    speed_choices: tuple[float, ...] = (0.5, 1.0, 2.0)
    caption_fraction: float = 0.55
    mcq_layout_fraction: float = 0.5
    document_subset_weight: float = 0.1
    subset_weights: dict[str, float] = field(default_factory=lambda: {"synthdog": 0.1})
    proactive_fraction: float = 0.55
    retrospective_fraction: float = 0.25
    schedule_margin: int = 2
    max_answer_chars: int = 0
    midstream_instruction_fraction: float = 0.5
    retrospective_min_delay: int = 2
    tail_question_fraction: float = 0.5
    unnamed_target_fraction: float = 0.5
    unnamed_echo_max_words: int = 20
    quoted_literal_fraction: float = 0.3
    content_fire_target_fraction: float = 0.6
    thinning_fraction: float = 1.0
    thinning_sparse_fraction: float = 0.25
    thinning_sparse_max: int = 8
    thinning_mild_alpha: float = 5.0
    thinning_mild_beta: float = 1.5
    thinning_min_questions: int = 1
    no_system_prompt_fraction: float = 0.1
    max_images_per_stream: int = 315
    detection_fraction: float = 0.15
    image_diff_source_fraction: float = 0.1
    camera_pan_fraction: float = 1.0
    camera_pan_dissolve_fraction: float = 0.5
    camera_pan_zoom_out_fraction: float = 0.5
    camera_pan_never_fire_fraction: float = 0.05
    camera_pan_wrong_object_fraction: float = 0.15
    camera_pan_name_direction_fraction: float = 0.5
    camera_pan_name_move_fraction: float = 0.3
    camera_pan_min_frames: int = 3
    camera_pan_max_frames: int = 13
    camera_pan_max_step_frac: float = 0.3
    camera_pan_min_object_frac: float = 0.03
    camera_pan_min_window_frac: float = 0.25
    camera_pan_max_window_frac: float = 0.7
    camera_pan_min_window_pixels: int = 224
    camera_pan_window_object_scale: float = 1.8
    camera_pan_reveal_fraction: float = 0.6
    camera_pan_reveal_occupancy: float = 0.1
    camera_pan_hidden_occupancy: float = 0.02
    camera_pan_reveal_band_floor: float = 0.3
    image_diff_fraction: float = 1.0
    image_diff_min_frames: int = 8
    image_diff_max_frames: int = 12
    image_diff_min_gap_frames: int = 3
    image_diff_min_tail_frames: int = 2
    image_diff_pre_roll_max_frames: int = 4
    image_diff_pre_roll_hidden_fraction: float = 0.5
    image_diff_fade_fraction: float = 0.5
    image_diff_never_fire_fraction: float = 0.15
    image_diff_wrong_diff_fraction: float = 0.15
    image_diff_describe_fraction: float = 0.45
    image_diff_camera_attempts: int = 24
    image_diff_tight_crop: float = 0.55
    image_diff_wide_crop: float = 1.0
    image_diff_min_changed_share: float = 0.01
    scene_transition_fraction: float = 1.0
    scene_transition_min_frames: int = 2
    scene_transition_max_frames: int = 6
    scene_transition_max_share: float = 0.15
    docci_scan_fraction: float = 0.25
    docci_scan_max_frames: int = 40
    region_alert_fraction: float = 0.25
    region_alert_ask_weights: tuple[float, ...] = (0.3, 0.3, 0.25, 0.15)
    region_alert_shape_weights: tuple[float, ...] = (0.4, 0.35, 0.25)
    region_alert_retrospective_fraction: float = 0.35
    region_alert_min_lead_frames: int = 4
    region_alert_max_lead_frames: int = 14
    region_alert_hold_frames: int = 2
    region_alert_min_pan_frames: int = 3
    region_alert_max_pan_frames: int = 6
    region_alert_zoom_scale_min: float = 1.2
    region_alert_zoom_scale_max: float = 2.0
    region_alert_context_scale: float = 3.5
    region_alert_min_window_pixels: int = 224
    region_alert_max_caption_chars: int = 120
    moving_object_fraction: float = 0.12
    moving_object_max_clips: int = 2
    moving_object_arrival_fraction: float = 0.5
    moving_object_never_fraction: float = 0.15
    moving_object_min_frames: int = 12
    moving_object_max_frames: int = 24
    moving_object_arrival_band_margin: float = 0.1
    moving_object_max_crossings: int = 3
    moving_object_max_distractors: int = 2
    moving_object_moving_background_fraction: float = 0.5
    table_tracking_fraction: float = 0.5
    table_tracking_min_run: int = 12
    table_tracking_max_run: int = 20
    table_tracking_memory_fraction: float = 0.5
    table_tracking_never_fire_fraction: float = 0.15
    table_tracking_moving_background_fraction: float = 0.5
    image_size: int = 448
    identity_recurrence_fraction: float = 1.0
    identity_recurrence_min_occurrences: int = 1
    identity_recurrence_max_occurrences: int = 3
    identity_recurrence_first_only_fraction: float = 0.3
    identity_recurrence_never_fire_fraction: float = 0.15
    identity_recurrence_transform_fraction: float = 0.5
    caption_recap_fraction: float = 0.25
    caption_recap_min_images: int = 2
    caption_recap_max_images: int = 5
    caption_sequence_aug_fraction: float = 0.8
    caption_sequence_min_length: int = 2
    caption_sequence_max_length: int = 3
    caption_transform_aug_fraction: float = 0.2
    caption_transform_max_negatives: int = 2
    caption_temporal_count_fraction: float = 0.2
    caption_temporal_count_min_ordinal: int = 2
    caption_temporal_count_max_ordinal: int = 4
    caption_temporal_count_max_occurrences: int = 5
    caption_temporal_count_never_fire_fraction: float = 0.25
    caption_grid_aug_fraction: float = 1.0
    caption_grid_max_negatives: int = 5
    caption_grid_reading_fraction: float = 0.15
    appearance_count_fraction: float = 0.15
    appearance_count_min_occurrences: int = 2
    appearance_count_max_occurrences: int = 4
    caption_order_fraction: float = 0.5
    caption_order_min_probes: int = 1
    caption_order_max_probes: int = 2
    caption_order_repeat_fraction: float = 0.7
    sufficiency_probe_fraction: float = 0.5
    sufficiency_probe_min: int = 1
    sufficiency_probe_max: int = 3
    deferred_caption_fraction: float = 0.5
    deferred_question_fraction: float = 0.35
    deferred_mcq_fraction: float = 0.35
    deferred_max_items: int = 2
    deferred_min_gap: int = 3
    deferred_scene_neutral_fraction: float = 0.3
    deferred_watch_cue_fraction: float = 0.5
    deferred_excluded_subsets: tuple[str, ...] = ("scienceqa(nona_context)", "tqa")
    timestamp_question_fraction: float = 0.5
    timestamp_question_min: int = 1
    timestamp_question_max: int = 2
    anyres_fraction: float = 1.0
    anyres_immediate_fraction: float = 1.0
    anyres_min_downscale: float = 1.5
    anyres_tile_px: int = 448
    anyres_tile_overlap: float = 0.25
    anyres_max_tiles: int = 20
