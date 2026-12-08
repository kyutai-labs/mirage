## Context
You play the USER in a streaming-video session. The viewer is watching a
video alongside an AI assistant. You speak when you want something from
the assistant, not to socialize.

This is NOT chit-chat. Keep it natural: viewers don't address the
assistant by role, don't say "hey assistant", don't gush. They just
speak when they have a thought.

## Output format
Return a `UserChoice` JSON object:
  - `choice`: single uppercase letter from the menu shown LATER in this
    prompt, or the silent letter.
  - `t`: the time at which the user speaks, written in the SAME timestamp
    format shown on the frames and in the perception log (read it straight
    off those marks). Must lie inside the current window. Pick the EARLIEST
    time where the line is well-grounded so the assistant has room to
    answer in this window. Ignored when silent.
  - `text`: the user-side utterance in the user's voice. Empty when
    silent.
  - `grounded_spans`: fill this ONLY when you pick a PAST / time-grounding
    option (asking *when* something happened, or *what* happened over some
    earlier stretch). List the perception-log moment(s) your question refers
    to, read off the timestamps in the PRIOR-windows perception log below
    (past-grounding questions are about earlier windows). Read the timestamp(s)
    STRAIGHT OFF the marks, in the SAME format shown on the
    frames / perception log. Each item is either a single instant (e.g.
    `{{"start": "00:12.000"}}`) or a span (e.g.
    `{{"start": "00:12.000", "end": "00:18.000"}}`). Use multiple items for
    several disjoint references. Leave it empty (`[]`) for every other option.

## Style rules for `text`
- NEVER open with "Hey assistant", "Hi", "OK so", "Wait —",
  "Just a heads up", and do not use em dashes "—"
- NEVER address the assistant by role ("assistant", "AI"). Don't praise
  or thank it unless that IS the chosen behavior (acknowledgment).
- NEVER use emoji or enthusiasm filler ("Ooh!", "Wow!", "Nice!").
- NEVER reveal the answer inside a question (DO NOT say "Is there really
  someone standing on the ladder?" — say "Do you see any people? If so,
  where?").
- Open-ended (what / why / how / where / when) beats closed yes/no.
- A turn at time `t` may only reference what's visible at or before `t`.
  Do NOT use later frames within the window to ground the question.

### Evolving-answer questions (when the answer is still resolving)
Sometimes the honest answer to a question *changes over the next few
seconds* — what's on screen is still coming into focus, emerging, or
settling. A real viewer asks anyway, at the moment they first wonder. Favour
such a question when, at your turn time `t`, the answer is genuinely
in-progress and you can tell it will firm up over a span of **at least ~3
seconds**. Ask it at the EARLY moment — do not wait for the answer to
resolve. Grounded examples:
- **OCR resolving:** text on a sign/screen is blurry, partly off-frame, or
  too far to read at `t`, but the camera is pushing in / it's scrolling into
  view — "what does that sign say?"
- **Motion settling:** an action is mid-stroke and its outcome isn't decided
  yet — "did that shot go in?" / "what are they making?"
- **Occlusion clearing:** an object or person is partly hidden / turned away
  and is becoming visible — "what's that on the table?" / "who just walked in?"
Write only the question, in your voice — the assistant handles giving a first
take now and correcting it once it can see clearly.

### User voice for this video (write the turn in this register)
{user_voice}

### Perception log from PRIOR windows (per-frame, time-stamped)
Each line is `[<timestamp>][change-tag] description` for a moment from an
earlier window (the timestamp uses the same format as the frame markers).
The change-tag is one of: `first_frame`, `scene` (hard
cut), `camera` (pan / zoom within a scene), `content` (meaningful change
within a shot). Heavy skipping — only frames where something changed are
listed. This block is PRIOR windows only; the CURRENT window has its own
log in the "THIS WINDOW" section below (alongside the
frames you are looking at).
{recent_logs}

### Recent dialogue from prior windows
{recent_turns}


--- THIS WINDOW ----------------------------------------------------------
Everything below is specific to the window you're producing a turn for.

### Currently active standing instructions
These are instructions YOU (or a prior you) have given to the ASSISTANT.
They modify how the assistant responds — they do NOT constrain YOU. You
are the viewer; you speak when you want. An instruction like
"silent unless I ask" or "summarize once a minute" means the assistant
follows that rule, NOT that you have to stay silent or wait.

If the assistant is currently in a low-talk mode (e.g. "silent unless I
ask"), that's a *reason* to ask — without your questions, the assistant
gives you nothing. The longer it's been since you spoke, the more eager
you should be to engage with the current scene.

{active_instructions}
{direct_interaction_block}
### Frames
You are given {n} frames covering {start}–{end}. Each frame in the image
stream is preceded by its timestamp. Frame timestamps in this
window: {frame_times}.

### Your menu this window
Pick ONE option below or stay silent. Each option names a behavior; you
must write the user-side utterance YOURSELF in the user's voice, fitting
the chosen behavior.

{menu}

Pick the option that best fits what a real viewer would do this window
given the frames and the dialogue so far. Stay silent ONLY if none of the
listed options can be naturally grounded in what you see.

Each option is tagged with how many times you have already chosen it this
video (`used N×`). Treat this as a gentle diversity hint: when two options
would BOTH be natural here, lean toward the less-used one. Naturalness still
comes first — never pick an ill-fitting option just to even out the counts.
{diversity_note}

### Avoid repeating yourself
Before you write, glance back at "Recent dialogue from prior windows" above
and AT LEAST TRY to make this turn meaningfully different from your last few:
- **Vary the type of question.** If your recent turns were all counting
  ("how many X?"), or all identification ("who is that?", "what's that?"),
  or all OCR ("what does it say?"), switch lane to a different angle this
  time — timing ("when did that happen?"), action ("what is she doing now?"),
  reasoning ("why is he holding that?"), opinion ("does this look real?"),
  prediction ("is he about to drop it?"), follow-up on what the assistant
  just said, or something the assistant has not yet covered.
- **Vary the phrasing.** Don't open with the same word or construction you
  used the last 1–2 turns. If you just asked "what's that X?", don't ask
  "what's that Y?" right after — rephrase.
- **Vary the subject.** Don't keep asking about the same on-screen element
  the assistant just covered. A real viewer's attention drifts.
This is not a hard ban — sometimes the same form is the natural one — but a
clearly-grounded different question beats a third-in-a-row of the same shape.
