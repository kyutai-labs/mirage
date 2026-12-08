### Viewer voice (write `user_request` in this register)
{user_voice}

### Phrasing for this alert (shape the `user_request` like this)
{phrasing}

All timestamps are RECENTERED on NOW = `t=0`. The baseline reads `[t=-Xs]`
(X seconds before now); the lookahead reads `[t=+Xs]` (X seconds after now), up
to `+{horizon:.0f}s`. Each event's `t` you output is that same now-relative
offset — a POSITIVE number copied straight from the lookahead line (an event at
`[t=+45s]` → `t: 45`). Do not echo timestamps into `user_request`.

### Recent past — BASELINE (what has been happening, leading up to now)
This is what the scene already looks/behaves like — the ONGOING, normal activity.
Use it to judge what is routine here so you only flag UPCOMING events that
genuinely STAND OUT from this baseline (not more of the same).

{recent_past}

### Lookahead perception log (UPCOMING — flag distinctive events here)
The privileged future context, from now (`t=0`) to `+{horizon:.0f}s`. Each line is
`[t=+Xs][change-tag] description`; only changed frames are listed. Ground the
alert in these — every event you output must come from a line here.

{future_log}

Author the `AlertAuthoring` object now. If the lookahead holds nothing worth
alerting on, set `decline: true`.
