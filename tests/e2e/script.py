"""The scripted LinkedIn call, shared by the rehearsal (dialogue.py) and the avatar call
(conversation.py). Approved as rehearsal v6 on 2026-12-13."""

# (caller line, what the caller does next): "reply" waits for Lena to finish,
# ("interrupt", s, words) cuts in at Lena's first short pause once she has spoken for s seconds
# and said all of words; if she finishes first, the caller speaks after her.
SCRIPT = [
    (
        "Hey Lena! So, I live in Munich and I've got a free weekend, Friday to Sunday. "
        "I'm torn between Vienna and Prague. What would you pick?",
        ("interrupt", 4.5, ("Vienna", "Prague")),  # Only after she has weighed both
    ),
    (
        "Oh, sorry, let me jump in. Honestly, Vienna sounds a lot more like me. "
        "Would you take the train, or just fly?",
        ("interrupt", 3.5, ()),
    ),
    (
        "Yeah, the train sounds way more relaxing, I'll do that. "
        "So what's the one thing I really can't miss there?",
        ("interrupt", 7.0, ()),
    ),
    (
        "Okay, that sounds amazing. You basically just planned my weekend! "
        "Thanks so much, Lena, I have to run. Bye!",
        "reply",
    ),
]
CALLER = (
    "Deliver it like a relaxed, friendly man in his thirties on a casual video call with a "
    "friend: natural pace and intonation, warm and a little playful. When the line starts by "
    "cutting in, sound naturally eager, as if jumping into a conversation."
)
