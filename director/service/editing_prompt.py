"""Generate the immutable caption for an Editing inference session."""

import io
import logging
import re

from PIL import Image

from director.recap.caption.text import EDITING_CAPTION

from .api_contract import InlineReferenceImage, decode_inline_image
from .model_clients import vision_chat_client

log = logging.getLogger(__name__)

MAX_REFERENCE_BYTES = 5 * 1024 * 1024
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
SOURCE_DECLARATION = "<Video1>: The reference source video."
STYLE_PRESERVATION = "Preserve the source video's overall visual style and scene lighting outside the declared edits."
OVERLAYS = "Preserve existing screen overlays outside the declared edit scope."
SUMMARY_PRESERVATION = (
    "Outside the explicitly edited attributes, preserve original identities, other appearance, scene, "
    "motion, camera and timing."
)
DECLARATION = re.compile(r"(<(?:Video|Image|Subject|Scene)[1-9][0-9]*>):[ \t]*(\S.*)")
IMAGE_LABEL = re.compile(r"<Image([1-9][0-9]*)>")
IMAGE_ALIAS = re.compile(r"(?<!<)\b(?:reference\s+(?:image|photo)|image)\s*#?([1-9][0-9]*)\b(?!>)", re.IGNORECASE)
ANGLE_LABEL = re.compile(r"<[^<>\r\n]+>")
PLACEHOLDERS = {"none", "na", "tbd", "todo", "pending", "unknown", "empty", "placeholder", "referenceimage"}

SYSTEM_PROMPT = f"""Write one English Markdown caption for one live Vidu S3 Editing session.
The editor will receive <Video1>. You have not seen it. Use the user's editing instruction and any attached images.
Return only one caption with these exact level-one headings, each once in order:
# Multimodal Input Description
# Visual Style
# Static Description
# Retention Analysis
# Shot Overview
# Frame Overlays

Every non-empty line of Multimodal Input Description, Static Description, and Retention Analysis must be one
unique declaration in the form <Label>: English description. Keep all sentences for the same label on one line.
- Multimodal Input Description starts with exactly "{SOURCE_DECLARATION}". Then declare only the attached
  images actually used, in numeric order. Keep the input labels (e.g. <Image2> if only the second attachment
  is used). Bind each image to the particular entity and attributes it supplies. One image can serve several
  edits with distinct scopes. Text-only edits use no image labels or image source claims.
- Visual Style describes the requested global treatment, if any. Otherwise include exactly this sentence
  and add only local blending instructions as needed: "{STYLE_PRESERVATION}"
- Static Description defines at least one <SubjectN> and one <SceneN>, subjects first, then scenes, each group
  in numeric order. Use <SubjectN> for people and for local objects. Do not create <ObjectN> labels.
  Define the static target appearance or the original entities that anchor the edit.
  Describe unseen original entities only by the user's selectors or generic source labels. Do not guess
  whether a location is indoors or outdoors, what else is in the scene, or what unshown subjects look like.
- Retention Analysis redeclares exactly the images in input order, then the entities in their definition
  order, and finishes with <Video1>. Write each edit, donor transfer and exclusions, preservation scope,
  and timing on the relevant lines. Put global timing and source positions, poses, actions, framing and
  camera constraints on <Video1>. Give untouched entities their own preservation lines, even for a purely
  global edit. Use only declared labels and always refer to attachments by their angle-bracketed labels,
  including in Shot Overview.
- Shot Overview states the requested edit in an action sentence followed by exactly "{SUMMARY_PRESERVATION}"
- Frame Overlays contains exactly "{OVERLAYS}"

For example, the Retention Analysis for a text-only relight could contain:
<Subject1>: Preserve the original subjects, clothing, poses, and actions while allowing the new light to affect their appearance.
<Scene1>: Preserve the original setting and layout. Light it from frame left with warm golden-hour lighting.
<Video1>: Preserve source positions, camera movement, framing, action order, and timing.

Plan each edit separately, then combine them into one caption. Apply these boundaries:
- Restyle may change rendering medium. Color grading changes the palette or tonal balance. Relighting changes
  illumination, not location, geometry or rendering medium. For a visual style donor, exclude its identity,
  objects, layout, pose, camera and framing.
- Subject replacement changes the selected role's identity and appearance while retaining source position,
  pose, motion and other people. Background replacement can change the environment and layout while keeping
  the unedited foreground. Describe a static scene and preserve the source camera movement. A static
  replacement scene does not imply a locked camera or a fixed foreground subject. Allow local lighting,
  contact shadows, occlusion and edge blending only as needed within the edit scope.
- Local edits cover clothes, accessories, hair, handheld objects and scene props. Bind the wearer or source
  object, location, side and exact region. When modifying appearance in place, retain the existing object,
  geometry, placement and motion. Remove a source object using text only. Reconstruct only what its removal
  reveals. Do not transfer a replacement or donor for removal. For clothing, exclude the donor's identity,
  body, pose and other garments. For addition or replacement, preserve hand pose except for necessary grip.
- Bind effects to the affected entity, with the origin and coverage specified separately. Overlay effects
  preserve the underlying entity. A destructive effect can change only the entity and region explicitly
  named. If the requested end state is full disappearance of a region, describe that region itself
  dissolving. Give the visible progression and final state using the requested timing.
- In combined edits, preserve only attributes outside all declared edits. For subject replacement plus
  outfit replacement, use the identity reference for the requested identity traits only. Use the outfit
  reference for the selected garment only. Preserve any other source garments unless explicitly edited.
- Preserve explicit start, end, duration and dependencies. If a relative condition has no absolute time,
  keep it relative. A start and end time alone do not specify any transition style or speed. Preserve
  source movement, shots, dialogue and event order. Never assume a static camera, angle change, or cut.
  Keep these conditions inside Retention Analysis and omit additional captions and timing metadata.

If an image alone clearly indicates a scoped edit, infer that intent from what it visibly shows. If the goal,
target, donor binding or scope is ambiguous, the requested changes conflict, or the user asks for new actions,
camera work or dialogue outside the editing contract, return only CLARIFY: and a brief question or explanation
in the user's language. Keep every section substantive, with no placeholder, code fence or extra heading.
"""


class EditingClarification(ValueError):
    pass


def validate_reference_images(images: list[InlineReferenceImage]) -> None:
    for image in images:
        data = decode_inline_image(image)
        if len(data) > MAX_REFERENCE_BYTES:
            raise ValueError("Each Editing reference must be at most 5 MiB")
        try:
            with Image.open(io.BytesIO(data)) as opened:
                if (opened.format != IMAGE_FORMATS[image.content_type]
                        or opened.width * opened.height > 16_000_000
                        or max(opened.size) > 16 * min(opened.size)):
                    raise ValueError("Reference format or dimensions are invalid")
                opened.load()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Reference image could not be decoded") from exc


def _substantive(text: str) -> bool:
    plain = ANGLE_LABEL.sub("", text)
    return bool(re.search(r"[A-Za-z]{2}", plain)) and re.sub(r"[^a-z]", "", plain.lower()) not in PLACEHOLDERS


def _declarations(body: str, heading: str) -> list[str]:
    labels = []
    for line in body.splitlines():
        if not line.strip():
            continue
        match = DECLARATION.fullmatch(line)
        if not match or not _substantive(match[2]):
            raise ValueError(f"{heading} requires one substantive declaration per line")
        labels.append(match[1])
    if len(labels) != len(set(labels)):
        raise ValueError(f"{heading} has a duplicate declaration")
    return labels


def validate_caption(text: str, image_count: int) -> str:
    text = text.strip()
    if text.startswith("CLARIFY:"):
        raise EditingClarification(text.removeprefix("CLARIFY:").strip() or "Please specify what you want to modify.")
    text = IMAGE_ALIAS.sub(r"<Image\1>", text)
    sections = EDITING_CAPTION.split(text)
    if (
        sections is None
        or any(re.search(r"(?m)^#", body) or not _substantive(body) for body in sections.values())
        or re.search(r"\{\{|\}\}|\{[A-Za-z_][\w .-]*\}|\x60\x60\x60", text)
    ):
        raise ValueError("Qwen returned an invalid six-section Editing caption")
    inputs_label, _style, entities_label, retention_label = EDITING_CAPTION.headings[:4]
    inputs = _declarations(sections[inputs_label], inputs_label)
    entities = _declarations(sections[entities_label], entities_label)
    retention = _declarations(sections[retention_label], retention_label)
    images = [f"<Image{index}>" for index in range(1, image_count + 1) if f"<Image{index}>" in inputs]
    if inputs != ["<Video1>", *images] or sections[inputs_label].splitlines()[0] != SOURCE_DECLARATION:
        raise ValueError("Editing inputs must declare <Video1> then only bound attachments in input order")
    subjects = sorted((label for label in entities if label.startswith("<Subject")), key=lambda label: (len(label), label))
    scenes = sorted((label for label in entities if label.startswith("<Scene")), key=lambda label: (len(label), label))
    if not subjects or not scenes or entities != subjects + scenes:
        raise ValueError("Editing entities must declare subjects then scenes, in numeric order")
    if retention != [*images, *entities, "<Video1>"]:
        raise ValueError("Editing retention declarations must follow image, entity and source order")
    if set(ANGLE_LABEL.findall(text)) - set(inputs) - set(entities):
        raise ValueError("Editing caption uses an undeclared label")
    if not images and re.search(r"\breference[- ]image\b", text, re.IGNORECASE):
        raise ValueError("Text-only Editing caption must not claim an image reference")
    summary = sections["Shot Overview"]
    if (sections["Frame Overlays"] != OVERLAYS or not summary.endswith(SUMMARY_PRESERVATION)
            or not _substantive(summary[:-len(SUMMARY_PRESERVATION)])):
        raise ValueError("Editing caption requires the fixed preservation instructions and an edit summary")
    return text


def generate_editing_caption(instruction: str, images: list[InlineReferenceImage]) -> tuple[str, str, tuple[int, ...]]:
    content = [{"type": "text", "text": f"User editing instruction: {instruction or '(image only)'}"}]
    for index, image in enumerate(images, 1):
        content.extend((
            {"type": "text", "text": f"<Image{index}>"},
            {"type": "image_url", "image_url": {"url": f"data:{image.content_type};base64,{image.data_base64}"}},
        ))
    chat = vision_chat_client()
    model = chat.model
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    reply, _, _ = chat(messages, max_tokens=1800)
    draft = reply if isinstance(reply, str) else ""
    caption = validate_caption(draft, len(images))
    selected = tuple(sorted({int(index) - 1 for index in IMAGE_LABEL.findall(caption)}))
    if not instruction and not selected:
        raise EditingClarification(
            "Please specify what you want to modify in the video using the reference image."
        )
    wire_numbers = {index + 1: number for number, index in enumerate(selected, 1)}
    caption = IMAGE_LABEL.sub(lambda match: f"<Image{wire_numbers[int(match[1])]}>", caption)
    return caption, model, selected
