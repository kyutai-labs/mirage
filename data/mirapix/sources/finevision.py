"""FineVision subsets as the streams draw them.

FineVision (``HuggingFaceM4/FineVision``) has 185 subsets. The lists below are the curation of the
streams: which subsets are left out, which are served as caption sources, and which are drawn less
often. Subsets are read from the Arrow files of the Hugging Face cache.
"""

import random
import re
from collections.abc import Sequence
from pathlib import Path

from data.hf_cache import cached_split

from ..wording import FRAME_REFERENCE
from . import Row

# Subsets whose questions name their images by position ("the first image", "the image on the
# left"). All the images of a row arrive at one timestamp, and the model cannot tell them apart.
EXCLUDED_IMAGE_ORDER = frozenset(
    {
        "nlvr2",
        "mimic_cgd",
        "mmra",
        "drivelm",
        "wordart",
        "spot_the_diff",
        "slidevqa",
        "multihiertt",
        "raven",
        "tat_dqa",
    }
)

# Subsets whose answer is not something to say in a stream: coordinate dumps, LaTeX, HTML, source
# code or a full-page transcription.
EXCLUDED_UNSPEAKABLE = frozenset(
    {
        "objects365_qa",
        "latexformulas",
        "SynthChartNet",
        "SynthFormulaNet",
        "SynthCodeNet",
        "aguvis-stage-1",
        "mathwriting-google",
        "olmOCR-mix-0225-documents",
        "olmOCR-mix-0225-books",
        "datik",
        "datikz",
        "mmc_instruct",
        "hme100k",
        "alfworldgpt",
        "latex_handwritten",
        "groundui",
        "websight",
        "DoclingMatix",
    }
)

# Subsets whose question is a captioning prompt and whose answer is a description of the image.
# They are served as caption sources: the description is the condition of a standing instruction.
CAPTION_SUBSETS = frozenset(
    {
        "localized_narratives",
        "densefusion_1m",
        "laion_gpt4v",
        "sharegpt4o",
        "allava_laion",
        "allava_vflan",
        "sharegpt4v(sam)",
        "sharegpt4v(coco)",
        "sharegpt4v(llava)",
        "sharegpt4v(knowledge)",
        "image_textualization(filtered)",
        "textocr(gpt4v)",
    }
)

# Documents, charts, tables, diagrams and screenshots. They are drawn ``document_subset_weight``
# times as often as their size says, which keeps pages and plots from filling the streams.
DOCUMENT_SUBSETS = frozenset(
    {
        "CoSyn_400k_chart",
        "CoSyn_400k_chemical",
        "CoSyn_400k_circuit",
        "CoSyn_400k_diagram",
        "CoSyn_400k_document",
        "CoSyn_400k_graphic",
        "CoSyn_400k_math",
        "CoSyn_400k_music",
        "CoSyn_400k_nutrition",
        "CoSyn_400k_table",
        "Unichart",
        "ai2d_merged",
        "arxivqa",
        "bentham",
        "blockdiagramcomputerized",
        "blockdiagramhandwritten",
        "captcha",
        "chart2text",
        "chartqa",
        "chrome_writting",
        "clevr",
        "clevr_math",
        "clevr_math(mathv360k)",
        "cocotext",
        "ctw",
        "diagram_image_to_text",
        "docvqa",
        "dvqa",
        "est_vqa",
        "figureqa",
        "figureqa(mathv360k)",
        "finqa",
        "funsd",
        "geo170k(align)",
        "geo170k(qa)",
        "geo3k",
        "geometry3k(mathv360k)",
        "geomverse",
        "geoqa+(mathv360k)",
        "geos(mathv360k)",
        "handwriting_forms",
        "hitab",
        "hw_squad",
        "iam",
        "iconqa",
        "iconqa(mathv360k)",
        "iiit5k",
        "imgur5k",
        "infographic(gpt4v)",
        "infographic_vqa",
        "infographic_vqa_llava_format",
        "intergps",
        "invoices_receipts",
        "k12_printing",
        "llavar_gpt4_20k",
        "lrv_chart",
        "mapqa",
        "mapqa(mathv360k)",
        "maptext",
        "mavis_math_metagen",
        "mavis_math_rule_geo",
        "orand_car_a",
        "pdfvqa",
        "plotqa",
        "rendered_text",
        "robut_sqa",
        "robut_wikisql",
        "robut_wtq",
        "scienceqa",
        "scienceqa(nona_context)",
        "screen2words",
        "screenqa",
        "sroie",
        "st_vqa",
        "sujet_finance",
        "super_clevr(mathv360k)",
        "svrd",
        "synthdog",
        "tabmwp",
        "tabmwp(mathv360k)",
        "tal_ocr_eng",
        "tat_qa",
        "textocr(gpt4v)",
        "textvqa",
        "tqa",
        "unigeo(mathv360k)",
        "ureader_cap",
        "ureader_ie",
        "ureader_kg_processed",
        "ureader_qa_processed",
        "vistext",
        "visualmrc",
        "vqaonbd",
    }
)

_IMAGE_MARKER = re.compile(r"^\s*<image>\s*|\s*<image>\s*$")


def streaming_subset_names(names: Sequence[str]) -> list[str]:
    """The subsets the streams draw, given every subset of FineVision, in sorted order.

    The sixteen text-only subsets (``text_`` prefix) are left out as well: a row without a picture
    is a stretch of conversation during which stream time passes with nothing on screen.
    """
    return [
        name
        for name in sorted(names)
        if name not in EXCLUDED_IMAGE_ORDER
        and name not in EXCLUDED_UNSPEAKABLE
        and not name.startswith("text_")
    ]


def _name_image_marker(text: str) -> str:
    """Turn the literal ``<image>`` marker of a prompt into words naming the frame.

    The marker is always at the very start or the very end of the prompt. The stream already puts
    the picture there, so it becomes a clause at the front.
    """
    if "<image>" not in text:
        return text
    body = _IMAGE_MARKER.sub("", text).strip()
    return f"In {FRAME_REFERENCE}: {body}" if body else f"In {FRAME_REFERENCE}."


class FineVisionSubset:
    """One subset of FineVision, served as question answering rows.

    A row keeps one of its question and answer pairs, drawn uniformly. The draw is seeded by the
    row, so a row always gives the same pair.

    :param name: the subset.
    :param cache_dir: Hugging Face cache directory holding ``HuggingFaceM4/FineVision``.
    """

    kind = "qa"

    def __init__(self, name: str, cache_dir: str) -> None:
        self.name = name
        self.rows = cached_split(Path(cache_dir) / "HuggingFaceM4___fine_vision" / name)

    def __len__(self) -> int:
        return len(self.rows)

    def _pairs(self, index: int, texts: list[dict[str, str]]) -> list[tuple[str, str]]:
        text = random.Random(f"{self.name}:{index}").choice(texts)
        return [(_name_image_marker(text["user"]), text["assistant"])]

    def __getitem__(self, index: int) -> Row | None:
        row = self.rows[index]
        return Row(row["images"], self._pairs(index, row["texts"]), "qa", f"{self.name}:{index}")


class FineVisionCaptions(FineVisionSubset):
    """A captioning subset, served the way COCO is: the answer is the description.

    The prompt of these subsets ("Describe this image") claims nothing about the image, so it cannot
    be a condition. The description it asks for can.
    """

    kind = "caption"

    def __getitem__(self, index: int) -> Row | None:
        row = self.rows[index]
        description = row["texts"][0]["assistant"]
        if not description.strip():
            return None
        return Row(row["images"], [(description, "")], "caption", f"{self.name}:{index}")


def open_finevision(names: Sequence[str], cache_dir: str) -> list[FineVisionSubset]:
    """Open the subsets of the streams, the caption ones as caption sources.

    :param names: every subset of FineVision, as ``datasets.get_dataset_config_names`` lists them.
    :param cache_dir: Hugging Face cache directory holding ``HuggingFaceM4/FineVision``.
    """
    return [
        (FineVisionCaptions if name in CAPTION_SUBSETS else FineVisionSubset)(name, cache_dir)
        for name in streaming_subset_names(names)
    ]
