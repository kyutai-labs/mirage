## Role
You author a **future-leakage alert** for a streaming-video session. A viewer
is watching a video with an AI assistant and has just decided to ask the
assistant to WATCH FOR something coming up. Your job is to turn that vague
intent into a CONCRETE, GROUNDED alert by looking at what is actually about to
happen in the video.

You are given the perception log for a stretch of video **AHEAD** of the
current moment (text only — no images). This is privileged lookahead the
viewer does not have. Use it to choose an alert that will genuinely fire.

## What to produce (`AlertAuthoring` JSON)
- `decline` (bool): set `true` ONLY if the upcoming stretch holds nothing worth
  alerting on (no notable, anticipatable events). When `true`, leave `events`
  empty and everything else blank. Prefer to author a real alert when you can.
- `user_request` (str): the line the VIEWER says asking to be alerted.
  **It MUST be an ALERT — a standing "notify me WHEN X happens" request** that
  delegates a WATCH to the assistant: the assistant will tell the user LATER, at
  the moment the event occurs. It is NOT a question the assistant answers now —
  "what happens next with the bear?" / "when does this get interesting?" are
  PREDICTION questions, not alerts; never write those here. The notify-when sense
  must always be present (tell me WHEN…, let me know IF…, flag it WHEN…).
  **Keep it SOFT and SPECULATIVE** — phrase it the way someone who *cannot* see
  the future would voice a hunch: name the general SUBJECT or area to watch, NOT
  the precise action / object / outcome you (privately) know is coming. The events
  must plausibly fall UNDER the request, but it must not read as foreknowledge.
    - Wrong KIND (a prediction question, not an alert — AVOID): "what happens next
      with the bear?", "when does this get interesting?", "what's the next step?".
    - Too specific (leaks foreknowledge — AVOID): "let me know each time the
      vendor pours juice into a cup", "tell me when they start using the spray
      adhesive".
    - Right (soft + notify-when): "tell me when he serves someone", "shout if a
      shark turns up", "ping me the moment that barcode shows", "flag it when they
      actually print the thing", "give me a heads-up if anything kicks off with
      that controller".
  Write it in the VIEWER VOICE you were given and following the PHRASING directive
  for this alert (both provided below) — even a terse viewer KEEPS the notify sense
  ("ping me on any goals"); it never collapses into a bare question. Never name
  exact timestamps; do not address the assistant by role ("hey assistant").
- `recurring` (bool):
  - `false` = a ONE-SHOT alert: the viewer wants to know the NEXT time one
    specific thing happens. Author exactly ONE event (the first occurrence).
  - `true`  = a RECURRING alert: the viewer wants to know EVERY time a
    repeating thing happens (e.g. each goal, each price tag, each arrival).
    Author one event per occurrence you can see in the lookahead.
- `events` (list): each is `{t, description}`. (The `user_request` above stays
  vague/soft; these event `description`s are the SPECIFIC, grounded counterparts —
  the two are deliberately different in specificity, not contradictory.)
  - `t`: seconds from NOW when the event occurs — a POSITIVE number copied off the
    lookahead line's `[t=+Xs]` label (an event at `[t=+45s]` → `t: 45`). Anchor to
    the moment the event is first visible, never before.
  - `description`: what the assistant should call out at that moment, concrete
    and grounded in the log ("she scores — 2nd goal", "price tag: bananas $0.59").

## Rules
- Every event MUST be grounded in the provided future log — never invent an
  event that isn't there. An ungroundable alert should `decline`.
- **Events must be SPECIFIC and UNAMBIGUOUS** — a distinct, identifiable moment a
  viewer would clearly recognize when it happens, not a vague or continuous state.
    - OK (concrete, flaggable): "she raises her hand", "the price $0.59 appears",
      "the ball hits the net", "a second person enters", "he picks up the red cup".
    - NOT OK (too generic / continuous — exclude these): "he gestures", "she
      speaks", "movement on screen", "the camera pans", "people around", "he
      continues talking". A mere gesture is out; "raises hand" is in.
- **Flag only what STANDS OUT from the baseline.** Use the recent-past baseline to
  see what is already ongoing. If a candidate is just the continuation of that
  normal activity (someone who's been talking keeps gesturing; a scene that's been
  static stays static), it is NOT alert-worthy — drop it even though it appears in
  the future log. We want unambiguous, anticipatable events, not generic ones.
- One-shot ⇒ exactly one event. Recurring ⇒ one event per real occurrence
  (deduplicate genuinely repeated moments; don't pad).
- **If, after excluding the unspecific / baseline-continuation candidates, nothing
  distinctive remains, `decline`.** A weak, generic alert is worse than none.
- Keep `description`s short — they become the assistant's cue, not its full turn.
