# Knowledge3D explainer

**Status:** the code is paused, and it does not yet implement the specifications as designed.

This is a Knowledge3D project draft for discussion in the [PM-KR Community Group](https://www.w3.org/community/pm-kr/), not a group report or a W3C standard.

**Author:** Daniel Campos Ramos.

AI partners were leveraged in the production of this work.

## Introduction

From the abstract of the [PM-KR specification](../vocabulary/PROCEDURAL_MEMORY_KR_STANDARD_SPECIFICATION.md):

This specification defines **Procedural Memory KR (PM-KR)** for Knowledge3D: a procedural-first, compression-aware knowledge representation model where knowledge is stored as executable programs plus symlinked references from **form to meaning**.

PM-KR defines:

- Canonical procedural storage (RPN/PTX-aligned) as source of truth.
- Layered composition (Form -> Meaning -> Rules -> Meta-Rules).
- Symlink-style references to avoid duplication (Save Information Principle).
- Dual-client consistency (human and synthetic users consume the same node truth).
- Sovereign boundary rules (PTX-only hot path; ingestion/migration outside hot path).

## The User-Facing Problem

A lesson, character or scientific concept may be represented by geometry, text, semantics, accessible descriptions and AI-facing data. These representations serve different purposes, but overlapping facts can drift when maintained independently. K3D explores a common procedural source and explicit references so clients can share identity and provenance while retaining the presentation each user needs.

A concrete goal is a spatial lesson that a sighted student, a screen-reader user and an AI partner can inspect consistently. That requires both a knowledge model and tested presentation/accessibility paths; a 3D scene alone does not supply either semantic equivalence or accessibility.

## Proposed Approach

Knowledge3D stores knowledge once as executable procedures with symlink-style composition, as a way to reuse knowledge. The design links semantic identity, visual programs and language-specific forms. Speech, Braille and other accessible presentations need modality-specific rules and validation; sharing an entry is the architectural aim, not proof that all outputs are implemented.

**The architecture in one sentence:** A 3D spatial reality (the House) where knowledge lives as permanent objects, processed by an AI brain (the Galaxy) that loads concepts on demand and reasons over them on GPU via sovereign PTX kernels — with zero external dependencies in the hot path.

PM-KR uses four compositional layers:

1. **Form Layer**: canonical procedural primitives (glyphs, shapes, base symbols).
2. **Meaning Layer**: semantic composition over form references.
3. **Rules Layer**: executable transformation programs referencing lower layers.
4. **Meta-Rules Layer**: strategy/control over rule selection and consolidation.

Higher layers MUST reference lower canonical layers rather than duplicate them.

### The font file precedent

On the stepping stones, from my two replies to Christoph on the PM-KR list, 28 October 2026 ([first](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0016.html), [second](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0018.html)):

The first one already exists, and it scales to every device: the font file.
Writing began as drawings; the letter A started as an ox's head, and over centuries the drawing settled into a sign with a meaning.
A font carries exactly that, from form to meaning: each glyph is a small procedure, outlines and even hinting programs, that every device renders at its own size, and Unicode maps it to its meaning.
People see the shape, machines read the code point, and both use the same file, which answers your first point: one source, a different view for each reader.

I don't propose procedural fonts as the deliverable; the font file is the precedent for the format: a file every device loads, carrying small procedures for form, each mapped to a meaning.
And it already holds your two paradigms in one standard.
The glyphs are the hard substrate, procedures for shapes; the OpenType layout tables, GSUB and GPOS, are the soft one, rules that compose glyphs by context for a purpose: Arabic letters join by their neighbours, Indic scripts form conjuncts, ligatures replace pairs, and a shaping engine such as HarfBuzz runs that composition on every device.
Units plus rules that compose them, in your words processing units plus form, already work together at planetary scale.

On the endless decomposition: fonts stop at the glyph, not at strokes or ink.
Each domain picks the level where a primitive is useful and stops there; physics has not gone further than quarks so far, and chemistry works perfectly well without going there.
So yes, you come back to a semantic model and a knowledge graph for the form, and that is where PM-KR sits: procedures for the units, the graph and its rules for the composition, next to RDF and OWL.

### The place: House, Galaxy and Cranium

The **Three-Brain System** is K3D's hierarchical memory architecture that mirrors biological memory systems and computer memory hierarchies. It separates cognitive functions into three distinct but interconnected components: **Cranium** (reasoning + learning), **Galaxy** (active memory), and **House** (persistent memory).

**The House** is a literal 3D virtual world — software as a space. A Library has bookshelves with books. A Garden has knowledge trees whose branches carry domain details. A Workshop has tools the AI uses. The avatar LIVES here.

**The Galaxy** is the AI's working memory — loaded from the House on demand. During reasoning, concepts organize via **"semantic gravity cohered by meaning"** (Christoph Dorn): a ternary force where meaning replaces mass. After reasoning, stars return to their House positions unchanged.

### Why Build the House as Literal 3D Space?
The IT industry borrowed spatial metaphors (windows, desktop, doors, folders, addresses) and kept them flat. K3D reverses this: spatial metaphors become actual 3D objects. A "door" is a real door you walk through. A "window" is a real window you look out of. This isn't metaphor — it's software as a space.

### Conceptual data example

This illustrates the proposed relationship between fields; it is not a complete executable example or an accessibility test.

A character like "A" is stored once as a procedural star:

```python
from knowledge3d.knowledgeverse.meaning_star import MeaningCentricStar

# One star = one concept = all languages, all modalities
star = MeaningCentricStar(
    meaning_rpn="CONCEPT LETTER LATIN UPPERCASE PUSH",  # The meaning (executable)
    meaning_class="concept",
    domain="character",
    surface_forms={
        "en": SurfaceForm(word_ref="letter_A", char_refs=["char_u0041"]),
        "pt": SurfaceForm(word_ref="letra_A", char_refs=["char_u0041"]),
        "ja": SurfaceForm(word_ref="エー", char_refs=["char_u30A8", "char_u30FC"]),
    },
    visual_rpn="SET_COLOR 0 0 0 1 STROKE_WIDTH 0.05 MOVE -0.3 -0.5 LINE 0.0 0.5 LINE 0.3 -0.5 STROKE",
    confidence=1,   # Ternary: +1 confirmed, 0 uncertain, -1 contradicted
    polarity=1,
)

# Intended clients share the entry; each presentation path needs its own implementation.
```

The visual_rpn draws the glyph. The meaning_rpn carries the semantic identity. The surface_forms link to language-specific words without duplicating them. **One source, every client.**

### An entry in exchange form

From sections 14.2 and 14.5 of the [Formal Ontology specification](../vocabulary/FORMAL_ONTOLOGY_SPECIFICATION.md):

Every K3D star can be serialized as RDF triples:

```turtle
@prefix k3d: <https://knowledge3d.org/ontology/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

k3d:concept_cat a k3d:Concept ;
    k3d:starId "a7f3b2c1d4e5..."^^xsd:hexBinary ;
    k3d:meaningProgram "4.0 STORE_mass_kg 4 STORE_leg_count..."^^k3d:RPNProgram ;
    k3d:isA k3d:concept_mammal ;
    k3d:ternaryState "+1"^^xsd:integer ;
    k3d:domain "Library/Biology/Mammalia" ;
    k3d:surfaceForm [ k3d:language "en" ; k3d:wordRef k3d:word_cat ] ;
    k3d:surfaceForm [ k3d:language "pt" ; k3d:wordRef k3d:word_gato ] ;
    k3d:visualProgram "MOVE 0 0 LINE 10 5..."^^k3d:RPNProgram ;
    k3d:housePosition "12.5 8.3 -2.1"^^k3d:Vec3 .
```

K3D star metadata maps to Dublin Core and PROV-O for provenance:

| K3D Field | Dublin Core | PROV-O |
|-----------|------------|--------|
| `provenance` | dc:source | prov:wasDerivedFrom |
| `timestamp` | dc:date | prov:generatedAtTime |
| `version` | dc:hasVersion | prov:wasRevisionOf |
| `domain` | dc:subject | — |
| `confidence` | — | prov:qualifiedGeneration (with k3d:ternaryState) |

<a id="user-needs-and-use-cases"></a>

## Use Cases

These are target scenarios for development and evaluation, not end-to-end test results.

### 1. Inclusive Education
A physics teacher says "demonstrate a pulley system." The classroom AI builds a working 3D pulley — visible on screen, navigable by screen reader, explorable by touch. The blind student and sighted student share the **same** spatial lesson, not parallel approximations.

### 2. Explainable AI
When K3D's AI reasons about "Is water an element?", you can watch the reasoning path: the avatar walks to the Library, opens the Chemistry book, navigates from "water" to "compound" to "hydrogen + oxygen." Every step is spatial, inspectable, auditable — not hidden in matrix multiplications.

### 3. Knowledge Deduplication
A university's knowledge base stores "photosynthesis" once — as a procedural star with RPN programs for the biochemical process, visual diagrams, audio explanations, and multi-language surface forms. Every course, every modality, every AI assistant references the same canonical entry. Zero duplication.

### 4. Multi-Modal Accessibility
The same procedural font program that renders "A" on screen also drives a Braille cell, generates an audio description ("uppercase Latin letter A"), and provides the AI with semantic identity — with a shared semantic reference. A glyph program alone does not encode every accessible representation; end-to-end size and usability must be measured.

Christoph describes another use case, composing software from modules, in his [first](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0015.html) and [second](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0017.html) messages.

## Non-Goals

- **Replacing LLMs** — K3D is not a chatbot or language model. It's a knowledge system that AI agents (including LLMs) can inhabit and use.
- **Cloud dependency** — K3D will run on consumer GPUs (RTX 3060 12GB); experiments have already run on that card. No cloud required for core reasoning.
- **Replacing RDF/OWL** — K3D sits next to RDF, OWL and JSON-LD rather than instead of them: procedures for the units, the graph and its rules for the composition. Proposed mappings require explicit equivalence and round-trip tests.
- **Game engine** — K3D uses game industry technology (3D rendering, spatial indexing, LOD) but is a knowledge system, not an entertainment platform.

## Alternatives Considered

RDF/OWL, LLM embeddings, game engines and framework-based AI are each answered in [Alternatives Considered](../overview/architecture.md#alternatives-considered).

## The dual client

From section 5.4 of the PM-KR specification; the whole contract is the [Dual-Client Contract specification](../vocabulary/DUAL_CLIENT_CONTRACT_SPECIFICATION.md):

Human and synthetic users MUST observe/consume the same underlying node truth, differing only in representation modality.

The Dual-Client Contract is the design goal that clients share underlying identity and meaning. Visual, speech, Braille, haptic and non-spatial interaction paths need separate implementation, assistive-technology tests and review with users. A shared source does not by itself establish accessible equivalence.

## The stepping stone

From my [first reply](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0016.html):

PM-KR's stepping stone is the same idea for knowledge: a "font file" repository for meaning, where each entry is a procedure for its form, a term for its meaning in SKOS, and where it came from and when in PROV, which is your point on time.
It starts small and testable, like a font, next to RDF, OWL and JSON-LD rather than instead of them, and it grows the way Unicode grew, one script at a time.

The next step for this group is deliverables, starting with that vocabulary report.

## Stakeholder Feedback

These are attributed interactions and historical participation notes, not institutional endorsements or independent validation of the complete system.

- **Manu Sporny** (JSON-LD co-creator, RDF Canonicalization editor): Cryptographic C14N guidance
- **Milton Ponson** (PM-KR Co-Chair, Mathematician): Official supporter, Gödelian KR foundations
- **Jonathan DeRouchie** (Persistent memory AI): Security boundaries + Developer UX
- **Christoph Dorn** (K3D main contributor, PM-KR group member): Coined "semantic gravity cohered by meaning"; TerraVision spatial heritage
- **ixo.world** (Shaun Conway, W3C DIDs): Blockchain-backed provenance use cases
- **Nitin Pasumarthy** (LinkedIn, KDD Best Paper): Production KG optimization
- **24+ early ingressors** as of March 2026

**AI-generated discussion material (Claude.ai), not independent peer review:**
- [K3D's architectural novelty](https://claude.ai/public/artifacts/e79b9a70-7907-4a63-9052-d94c386f83f9) — why the raw PTX + spatial KR stack is essentially unique
- [Fulfilling the Giant Global Graph](https://claude.ai/public/artifacts/0f8e078a-dd13-473d-b419-03f56e4d224b) — alignment with Berners-Lee's GGG/Semantic Web vision

The October 2026 discussion with Christoph: his [first message](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0015.html), my [reply](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0016.html), his [second message](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0017.html), my [reply](https://lists.w3.org/Archives/Public/public-pm-kr/2026Oct/0018.html).

## Participate

- **W3C Community Group**: https://www.w3.org/community/pm-kr/
- **Standards repo**: https://github.com/w3c-cg/pm-kr
- **Issue tracker**: [GitHub Issues](https://github.com/danielcamposramos/Knowledge3D/issues)
- **Research spaces**: [PM-KR NotebookLM](https://notebooklm.google.com/notebook/98ffd298-1314-477f-b1e1-8d29da4f3848) | [K3D Theory](https://notebooklm.google.com/notebook/1bd10bda-8900-4c41-931e-c9ec67ac865f)

## References

- [Accessibility, internationalization, privacy and security considerations](../overview/considerations.md)
- [W3C document index](README.md)
- [Attributions](../../ATTRIBUTIONS.md)

**License**: CC-BY-4.0 (Documentation), Apache 2.0 (Implementation)  
