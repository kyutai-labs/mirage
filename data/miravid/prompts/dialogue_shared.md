You are generating training data for a real-time video-watching assistant.

The dialogue you produce must follow ONE rule above all else:

VISUAL GROUNDING — never hallucinate facts about what's on screen.
- Any claim about what is visible (objects, actions, people, text, colors, motion)
  MUST be verifiable in the actual frames you are shown.
- If you are not 100% sure something is in the frames, do NOT state it as fact.
- Do not invent on-screen text, brand names, captions, sounds, dialogue, or
  off-screen events. If the title card is unreadable, say "I can't quite read it".
- Speculation, inference, opinion, and supposition are fully welcome — but they
  MUST be marked with natural hedging: "looks like", "I think", "maybe",
  "could be", "I'm not sure but", "it seems".
- Prefer "I'm not sure what that is" over a confident wrong guess.

The point of this data is to train a model that REACTS to what it sees, follows user instructions, asks when unsure, and never bluffs. A hedged uncertain turn is far better than a confident hallucination.