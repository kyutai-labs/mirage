"""Settings of the two MIRAVID stages, set to the values used for the MIRAGE training data."""

from dataclasses import dataclass, field

MODEL = "google/gemma-4-31B-it"


@dataclass
class NarrationConfig:
    """Stage 1: the narration of a video.

    :param fps: Rate at which frames are sampled.
    :param frames_per_chunk: Frames per model call, so a chunk spans ``frames_per_chunk / fps``
        seconds (4 s).
    :param max_edge_px: Cap on the longest side of a frame; smaller frames are not upscaled.
    :param temperature: Sampling temperature; low, to keep the narration literal.
    :param max_history_seconds: Once a chunk starts later than this, only the narration of the last
        ``history_drop_to_seconds`` is shown to the model; before that, all of it is.
    :param history_drop_to_seconds: See ``max_history_seconds``.
    """

    fps: float = 8.0
    frames_per_chunk: int = 32
    max_edge_px: int = 496
    temperature: float = 0.1
    max_history_seconds: float = 600.0
    history_drop_to_seconds: float = 300.0


@dataclass
class DialogueConfig:
    """Stage 2: the dialogue about a video.

    :param window_seconds: Length of a window; the dialogue is produced window by window.
    :param frames_per_window: Frames shown per window, so the frame rate is
        ``frames_per_window / window_seconds`` (8 FPS).
    :param frame_width_px: Width of the frames shown to the model.
    :param vision_tokens_per_image: Tokens the server spends per image (``max_soft_tokens``).
    :param context_limit: Context length of the served model; the history of the dialogue is
        trimmed, oldest first, to fit it.
    :param context_headroom_tokens: Tokens kept free in the context for the reply and for the
        error of the token estimate.
    :param silence_rate: Probability that the user stays silent in a window without being asked.
    :param user_temperature: Sampling temperature of the user, higher than the assistant's so the
        user is varied.
    :param assistant_temperature: Sampling temperature of the assistant.
    :param starter_instruction_rate: Probability that the video starts with a standing instruction.
    :param dimension_binding_rate: Probability that the video starts with the assistant's style
        bound to one dimension (register, verbosity, focus, ...).
    :param dimension_regime_weights: Relative weights of the three ways a dimension is bound:
        followed by default, cycled on a timer, or locked.
    :param lockable_dimensions: Dimensions that may be locked.
    :param cycle_cadence_pool_seconds: Periods, one of which a cycled dimension changes value at.
    :param cadence_jitter_rate: Probability that the period is perturbed.
    :param cadence_jitter_frac: Relative size of that perturbation.
    :param menu_size: Number of behaviours offered to the user in a window.
    :param instruction_cooldown_windows: Windows after a new standing instruction during which it
        cannot be changed.
    :param past_warmup_windows: Windows at the start of a video without questions about the past.
    :param distractor_offer_rate: Probability that a window offers a distractor behaviour.
    :param max_distractor_ratio: Share of user turns above which no distractor is offered.
    :param opener_window_count: Number of windows at the start in which the user may greet.
    :param silence_check_min_gap_seconds: Silence of the assistant after which the user may check
        that it is still there.
    :param scene_change_tags: Narration tags that count as a scene change.
    :param min_user_turn_gap_seconds: Minimum time between two user turns.
    :param assistant_prompt_mode_weights: Relative weights of the persona of the assistant being
        empty, picked from the pool, or written by the model from the first frames.
    :param alert_horizon_pool_seconds: How far ahead of a request the narration is read to author
        a proactive request.
    :param alert_phrasing_pool: Forms a proactive request may take.
    :param alert_past_context_seconds: Narration before the request shown as the baseline.
    :param alert_max_events: Cap on the events of a recurring proactive request.
    :param alert_max_tokens: Token budget of the call authoring a proactive request.
    :param alert_min_lead_seconds: Minimum time between a proactive request and its first event.
    """

    window_seconds: float = 4.0
    frames_per_window: int = 32
    frame_width_px: int = 496
    vision_tokens_per_image: int = 70
    context_limit: int = 65536
    context_headroom_tokens: int = 8192
    silence_rate: float = 0.4
    user_temperature: float = 1.2
    assistant_temperature: float = 0.1
    starter_instruction_rate: float = 0.5
    dimension_binding_rate: float = 0.5
    dimension_regime_weights: dict[str, float] = field(
        default_factory=lambda: {"default": 0.6, "cycling": 0.038, "inviolable": 0.094}
    )
    lockable_dimensions: list[str] = field(
        default_factory=lambda: [
            "register",
            "verbosity",
            "proactivity",
            "content_stance",
            "language",
        ]
    )
    cycle_cadence_pool_seconds: list[float] = field(
        default_factory=lambda: [10, 15, 20, 30, 40, 45, 60, 90, 120]
    )
    cadence_jitter_rate: float = 0.15
    cadence_jitter_frac: float = 0.20
    menu_size: int = 4
    instruction_cooldown_windows: int = 2
    past_warmup_windows: int = 2
    distractor_offer_rate: float = 0.15
    max_distractor_ratio: float = 0.10
    opener_window_count: int = 1
    silence_check_min_gap_seconds: float = 30.0
    scene_change_tags: list[str] = field(default_factory=lambda: ["scene"])
    min_user_turn_gap_seconds: float = 1.0
    assistant_prompt_mode_weights: dict[str, float] = field(
        default_factory=lambda: {"empty": 0.2, "static": 0.4, "video": 0.4}
    )
    alert_horizon_pool_seconds: list[float] = field(
        default_factory=lambda: [10.0, 30.0, 60.0, 120.0, 300.0]
    )
    alert_phrasing_pool: list[str] = field(
        default_factory=lambda: [
            "a one-line heads-up the moment it happens",
            "a short standing request to be told each time",
            "a casual aside flagging the thing to watch for",
            "a direct, terse instruction to call it out",
        ]
    )
    alert_past_context_seconds: float = 30.0
    alert_max_events: int = 20
    alert_max_tokens: int = 1024
    alert_min_lead_seconds: float = 3.0

    @property
    def fps(self) -> float:
        return self.frames_per_window / self.window_seconds
