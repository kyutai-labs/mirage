Current standing instructions (key: text, with markers):
{current_state}

New user turn:
{user_text!r}

Emit the ordered ops that transform the state. Address existing instructions by the key shown above. Examples (each `Current state` below is illustrative, NOT the one above):

Current state:
- recap: Give me a recap every 30 seconds.  [every 30s]
- door: Tell me if anyone comes through the door.
User: "actually make that recap every minute"
→ {{"ops": [{{"op": "update", "key": "recap", "text": "Give me a recap every minute.", "cadence_seconds": 60, "trigger_text": "NOW: produce a one-line recap of what just happened since the last recap."}}]}}

Current state:
- door: Tell me if anyone comes through the door.
User: "forget the door, just count how many people you see"
→ {{"ops": [{{"op": "remove", "key": "door"}}, {{"op": "add", "text": "Keep a running count of the people you see.", "hint": "people count"}}]}}

Current state:
- register: Rotate your register: casual → formal → playful → deadpan.  [cycle]
User: "stop switching styles, just stay formal"
→ {{"ops": [{{"op": "remove", "key": "register"}}]}}

Current state:
- verbose: Narrate everything in detail.
User: "that's amazing, thank you!"
→ {{"ops": []}}

Current state:
(none)
User: "every 20 seconds give me the score"
→ {{"ops": [{{"op": "add", "text": "Report the score every 20 seconds.", "hint": "score", "cadence_seconds": 20, "trigger_text": "NOW: state the current score."}}]}}

Return ONLY the JSON object {{"ops": [ ... ]}}.
