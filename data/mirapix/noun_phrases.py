"""Noun phrases in a sentence: the article, the verb and the pronoun that agree with a noun.

Templates cannot carry these themselves. "A Glasses appears" and "the Glasses shows up" come from a
wording that hard-codes the singular in front of a value it cannot see, and the object classes and
the edit prompts the streams are built from include plurals ("glasses", "stairs") and substances
("hair", "water"). The words below say which nouns need which form.
"""

# A trailing "s" does not decide plurality: "bus" and "glass" are singular, "skis" is not. So the
# plurals in the vocabularies actually used are named.
PLURAL_HEADS = frozenset({"brackets", "scissors", "skis"})

SINGULAR_S_HEADS = frozenset(
    {
        "albatross",
        "asparagus",
        "bass",
        "boss",
        "bus",
        "campus",
        "canvas",
        "cactus",
        "chess",
        "class",
        "compass",
        "cross",
        "darkness",
        "debris",
        "dress",
        "fortress",
        "gas",
        "glass",
        "grass",
        "harness",
        "hippopotamus",
        "iris",
        "lens",
        "mattress",
        "moss",
        "octopus",
        "princess",
        "rhinoceros",
        "series",
        "tennis",
        "trellis",
        "walrus",
        "virus",
    }
)

IRREGULAR_PLURAL_HEADS = frozenset(
    {"children", "feet", "geese", "men", "mice", "people", "teeth", "women"}
)


# Nouns that take no article and a singular verb: "a hair appears" and "a grass" are both wrong, and
# the last word of the phrase is what decides. Measured over the 66,941 OmniEdit noun phrases, these
# heads cover 2.7% of them, led by hair (857), water (241), grass (155), armor (132) and snow (82).
MASS_HEADS = frozenset(
    {
        "armor",
        "armour",
        "clothing",
        "concrete",
        "dirt",
        "dust",
        "foliage",
        "fog",
        "food",
        "fur",
        "graffiti",
        "grass",
        "gravel",
        "greenery",
        "hair",
        "ice",
        "jewellery",
        "jewelry",
        "lava",
        "lighting",
        "makeup",
        "mist",
        "moss",
        "mud",
        "rain",
        "sand",
        "scenery",
        "smog",
        "smoke",
        "snow",
        "steam",
        "vegetation",
        "water",
    }
)

# A phrase can name its subject and then qualify it ("person with glasses", "the color of a hat").
# The qualifier's own noun is the last word but not the head, and deciding on it gives "person with
# glasses appear". 5.0% of the OmniEdit noun phrases carry one of these.
QUALIFIERS = (
    " with ",
    " of ",
    " in ",
    " on ",
    " at ",
    " near ",
    " under ",
    " behind ",
    " next to ",
    " from ",
    " wearing ",
    " holding ",
)


# A superlative names one thing, so it takes the definite article: the prompts carry "Add highest
# tower" and "Add largest window", which `with_article` alone renders as "a highest tower appeared".
# Listed rather than derived from an "est" suffix, which also catches forest, chest, guest and vest.
SUPERLATIVES = frozenset(
    {
        "best",
        "biggest",
        "brightest",
        "closest",
        "darkest",
        "deepest",
        "farthest",
        "finest",
        "furthest",
        "greatest",
        "heaviest",
        "highest",
        "largest",
        "lightest",
        "longest",
        "lowest",
        "nearest",
        "newest",
        "oldest",
        "richest",
        "smallest",
        "strongest",
        "tallest",
        "thickest",
        "thinnest",
        "widest",
        "worst",
    }
)


def head_word(noun: str) -> str:
    """Return the word that governs agreement, ignoring any phrase qualifying the subject.

    :param noun: noun phrase, e.g. "person with glasses", "red jacket".
    """
    padded = f" {noun.strip().lower()} "
    cut = min((padded.index(q) for q in QUALIFIERS if q in padded), default=len(padded))
    words = padded[:cut].split()
    return words[-1] if words else ""


def is_mass(noun: str) -> bool:
    """Return whether the phrase names a substance rather than a countable thing.

    :param noun: noun phrase, e.g. "black hair".
    """
    return head_word(noun) in MASS_HEADS


def is_plural(noun: str) -> bool:
    """Return whether the phrase takes a plural verb.

    :param noun: noun phrase, e.g. "decorative plants", "person with glasses".
    """
    if not noun:
        return False
    head = head_word(noun)
    if head in PLURAL_HEADS or head in IRREGULAR_PLURAL_HEADS:
        return True
    return head.endswith("s") and head not in SINGULAR_S_HEADS


def agree(noun: str, singular: str, plural: str) -> str:
    """Pick the form of a verb or pronoun that agrees with ``noun``.

    Templates cannot carry the verb themselves for the same reason they cannot carry the article:
    "the Glasses shows up" comes from a wording that hard-codes a singular verb in front of a value
    it cannot see, and 23 of the detection bank's 601 class names are plural.

    :param noun: noun phrase the word has to agree with, e.g. "glasses".
    :param singular: form used for a singular noun, e.g. "appears".
    :param plural: form used for a plural one, e.g. "appear".
    """
    return plural if is_plural(noun) else singular


def with_article(noun: str) -> str:
    """Prefix ``noun`` with the indefinite article it needs, or none if it takes no article.

    Templates cannot carry the article themselves: "a elephant" and "a corner brackets" both come from
    a template that hard-codes "a" in front of a value it cannot see.

    :param noun: noun phrase, e.g. "elephant", "magenta crosshair", "red corner brackets".
    """
    if not noun:
        return noun
    if is_plural(noun) or is_mass(noun):
        return noun
    if noun.split()[0].lower() in SUPERLATIVES:
        return f"the {noun}"
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun


def describe_objects(categories: list[str]) -> str:
    """List what an image contains, for sources that have no caption to quote.

    Deliberately not phrased as a caption: a description invented from annotation labels ("a photo of
    couch, laptop, person") reads like a human description of the scene while being neither.

    :param categories: object categories present, already ordered.
    """
    # Label sets differ in case (OpenImages capitalises), and this sits mid-sentence.
    named = [with_article(category.lower()) for category in categories]
    if not named:
        return ""
    if len(named) == 1:
        return named[0]
    return ", ".join(named[:-1]) + " and " + named[-1]
