# Paper Notes — The Kirkification Effect (OMDP)

## Source Video Studied
- **Title:** *how charlie kirk's soul got trapped in ai purgatory*
- **Channel:** whirow (`https://www.youtube.com/watch?v=M65HsZd_rIY`)
- **Upload Date:** 2026-09-10 (13:40)

### Key Takeaways for the Paper
1. **Two distinct visual memes:**
   - Pre-2025: **"Tiny face"** morphological shrinking meme.
   - Post-Sept 2025: **"Kirkification"** wave — predominantly **AI face-swapping** Charlie Kirk's face onto celebrities, thumbnails, and everyday users.
2. **Neutral-context pollution mechanism:**
   - Users began Kirkifying *their own photos* to hide their faces, farm engagement, or explicitly **"to poison the AI."**
   - This motivates why Kirkified images can enter web datasets paired with ordinary, non-political captions rather than explicit political tags.
3. **Context collapse & AI feedback loops:**
   - Supporters normalized AI tributes; internet culture responded with mass AI slop, face-swaps, songs, and reels.
   - Self-referential remixing detached the image from the person ("both everything and nothing at once"), turning a real individual into a ubiquitous, context-free visual artifact.

---

## Key Tension with Current Codebase
- `README.md` / `src/01_synthesize_kirk.py` currently models **morphological face-shrinking** (evaluated via Facial Proportion Ratio, **FPR**) alongside **Identity Leakage Score (ILS)**.
- The post-2025 phenomenon in the video is primarily **identity face-swapping** onto ordinary subjects (closer to **ILS**), not just face-shrinking.
- **Decision needed when resuming:** Keep face-shrinking only, add a face-swap pollution mode to match the video, or compare both side by side.

---

## Preferred Framing Direction
- **Socio-technical + deadpan ML rigor:** Use the absurd real-world phenomenon (context collapse + casual self-Kirkification) to motivate a distinct ML threat model — **Organic Memetic Data Pollution (OMDP)**: uncoordinated, meme-driven pollution in neutral-caption data, contrasted with coordinated adversarial backdoor poisoning.
- **Evidence discipline:** Frame the video as real-world motivation for the mechanism, while keeping claims strictly scoped to what the controlled LoRA diffusion experiments actually demonstrate (not claiming proof of web-scale contamination).

---

## Next Steps When Resuming
1. Check whether `src/` has been run on real portrait data (`results/`) or only mock data so far.
2. Decide whether to add face-swapping alongside face-shrinking in the data synthesis pipeline.
3. Lock down target venue/format, core research questions, and paper outline.
