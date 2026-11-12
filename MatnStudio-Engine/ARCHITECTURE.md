# MatnStudio: End-to-End Urdu Nastaleeq OCR System Architecture

![MatnStudio System Architecture](./MatnStudio_Architecture.png)

---

## 1. Monochrome Reference-Style Flowchart (Lines & Boxes Blueprint)

```text
                                                                    +-------------------+-------------------+
                                                                    |     5-Branch      |     Vertical      |
                                                                    |     Dropout1d     |   AvgPool (8->1)  |
                                                                    +-------------------+-------------------+
   (====================)                                           |       2-Layer Deep BiLSTM (256)       |-----> +------------------+
  (  Input Urdu          )                                          +---------------------------------------+       |    Contextual    |
   ( Document / Image   )                                                               ^                           |     Sequence     |
    (==================)                                                                |                           +~~~~~~~~~+~~~~~~~~+
             |                                                      +---------------------------------------+       +------------------+
             |                                                      |           HRNet (Stage 1-4)           |       |    CTC Logits    |
             |                    +===========================+     |     Multi-Scale Feature Extraction    |       |   (182 Glyphs)   |
             |            +-----> |          YOLOv8m          |     |           [B x 32 x 8 x 100]          |       +~~~~~~~~~+~~~~~~~~+
             |            |       |    yolov8m_UrduDoc.pt     |     +---------------------------------------+                 |
             |           YES      |     (Line Detection)      |                         ^                                     v
             v            |       +===========================+                         |                           +------------------+
           /   \          |                     |                                       |                           | CTC Beam Search  |
         /       \        |                     v                     +~~~~~~~~~~~~~~~~~+~+                         |  + Urdu KenLM    |
       / Full-Page \      |                   /   \                   | Normalized        |                         +---------+--------+
     <  Multi-Line   >----+                 /       \      YES        | Line Tensors      |                                   |
       \   Scan?   /                      / Multiple  \ ------------> | 32 x 400          |                                   |
         \       /        +-------------<  Text Lines   >             | (Deskew + CLAHE)  |      +----------------------+     |
           \   /          |               \  Found?   /               +~~~~~~~~~~~~~~~~~+~+      |   Trained Weights    |     |     /----------------/
             |           No                 \       /                         ^         |        |   best_norm_ED.pth   |     +---> /   RTL Urdu     /    +----------+
             |            |                   \   /                           |         |        |  (180k Hybrid Data)  |          /    Unicode     /---> |  Export  |
             |            |                                                   |         |        +----------------------+         /      Text      /      |  .DOCX   |
            NO            |                                                   |         v                                   +---> /----------------/      |  .TXT    |
             |            v                                                   |   +---------------------------------------+ |                             +----------+
             |     +----------------------------------+                       |   |           Fast Single-Pass            | |
             +---> |         Single-Line Crop         |-----------------------+   |         HRNet + DBiLSTM + CTC         | |
                   |       Direct Preprocessing       |                           |           (Real-Time Mode)            | |
                   +----------------------------------+                           +-------------------+-------------------+ |
                                                                                                      |                     |
                                                                                                      |                     |
                                                                                                      v                     |
                                                                                          +-------------------------------+ |
                                                                                          |      CTC Greedy Decoder       |-+
                                                                                          |       (Argmax Collapse)       |
                                                                                          +-------------------------------+
```

---

## 2. Mermaid Flowchart (Exact Reference-Style Branching Topology)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#ffffff', 'primaryTextColor': '#000000', 'primaryBorderColor': '#000000', 'lineColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff'}}}%%
flowchart LR
    IN(["Input Urdu<br/>Document / Image"]) --> D1{"Full-Page<br/>Multi-Line<br/>Scan?"}

    D1 -- "YES" --> YOLO["YOLOv8m<br/>yolov8m_UrduDoc.pt<br/>(Line Detection)"]
    D1 -- "NO" --> SINGLE["Single-Line Crop<br/>Direct Preprocessing"]

    YOLO --> D2{"Multiple<br/>Text Lines<br/>Found?"}
    D2 -- "YES" --> RAW[["Normalized<br/>Line Tensors<br/>32 x 400<br/>(Deskew + CLAHE)"]]
    D2 -- "No" --> SINGLE
    SINGLE --> RAW

    RAW --> HR["HRNet (Stage 1-4)<br/>Multi-Scale Feature Extraction<br/>[B x 32 x 8 x 100]"]
    HR --> SPLIT["5-Branch Dropout1d | Vertical AvgPool (8->1)<br/>-------------------------------------------<br/>2-Layer Deep BiLSTM (256)"]
    SPLIT --> SEQ[["Contextual Sequence<br/>& CTC Logits (182 Glyphs)"]]
    SEQ --> BEAM["CTC Beam Search<br/>+ Urdu KenLM"]

    RAW --> FAST["Fast Single-Pass<br/>HRNet + DBiLSTM + CTC<br/>(Real-Time Mode)"]
    WEIGHTS[["Trained Weights<br/>best_norm_ED.pth<br/>(180k Hybrid Data)"]] -.-> FAST
    WEIGHTS -.-> HR
    FAST --> GREEDY["CTC Greedy Decoder<br/>(Argmax Collapse)"]

    BEAM --> PARSED[/"RTL Urdu<br/>Unicode Text"/]
    GREEDY --> PARSED
    PARSED --> EXPORT[("Export<br/>.DOCX / .TXT")]
```

---

## 3. Component Mapping: Reference Flowchart vs. MatnStudio Urdu OCR

| Flowchart Symbol / Shape | Node in MatnStudio Architecture | Role & Technical Operation |
| :--- | :--- | :--- |
| **Rounded Pill (Start)** | `Input Urdu Document / Image` | Accepts full-page book/newspaper scans or single-line Urdu crops (`PNG`, `JPG`, `WEBP`). |
| **Decision Diamond 1 (`<>`)** | `Full-Page Multi-Line Scan?` | Checks whether the input requires full-page layout segmentation (`YES`) or direct single-line recognition (`NO`). |
| **Double-Border Box** | `YOLOv8m (yolov8m_UrduDoc.pt)` | Detects all Urdu text-line bounding boxes (`Conf=0.25, IoU=0.20, 640x640`) after Deskewing & CLAHE contrast restoration. |
| **Decision Diamond 2 (`<>`)** | `Multiple Text Lines Found?` | Verifies whether `YOLOv8m` extracted valid text-line bounding boxes (`YES` -> sort Right-to-Left & Top-to-Bottom; `No` -> fallback to single-line crop). |
| **Lower Process Box** | `Single-Line Crop Direct Preprocessing` | Handles single cropped text lines or fallback full-image lines directly without multi-box slicing. |
| **Stacked Document Pages** | `Normalized Line Tensors 32 x 400` | Aspect-ratio preserving bicubic resize (`H=32, W<=400`), intensity normalization `[-1, 1]`, and right-side zero padding (`B x 1 x 32 x 400`). |
| **Upper Path (High-Precision)** | `HRNet (Stage 1-4)` -> `5-Branch Dropout1d \| Vertical AvgPool` -> `2-Layer Deep BiLSTM` | Keeps high-resolution (`8 x 100`) features across 4 parallel scales to preserve Nastaleeq *nuqtas*, averages 5 dropout branches, collapses height, and models bidirectional context (`256` hidden units). |
| **Upper-Right Stacked Pages** | `Contextual Sequence` & `CTC Logits (182 Glyphs)` | Represents the `B x 100 x 256` contextual frames and `B x 100 x 182` probability distribution over `180` Urdu glyphs + Space + `[CTCblank]`. |
| **Upper Decoder Box** | `CTC Beam Search + Urdu KenLM` | Prefix Beam Search (`K=10`) rescored by a 5-gram Urdu Language Model for maximum literary and orthographic accuracy. |
| **Lower Path (Fast Mode)** | `Fast Single-Pass HRNet + DBiLSTM + CTC` -> `CTC Greedy Decoder` | Real-time single-pass inference using fast `argmax` greedy token collapse and blank removal. |
| **Center Weights Badge** | `Trained Weights: best_norm_ED.pth` | `768`-key PyTorch checkpoint trained on the **180,000-Line Hybrid Dataset** (`150k PuristanLabs + 11.35k UTRSet-Real x3 + 20k UTRSet-Synth`). |
| **Parallelogram (Data)** | `RTL Urdu Unicode Text` | NFC-normalized Right-to-Left Urdu Unicode manuscript assembled in reading order. |
| **Cylinder (Storage/Output)** | `Export .DOCX / .TXT` | Generates formatted RTL Microsoft Word (`.docx` with `Jameel Noori Nastaleeq`) and plain UTF-8 `.txt` files. |
