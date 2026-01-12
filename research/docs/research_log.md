# Research Log

This log tracks every major decision, discovery, and experiment in the project. Use this to reflect on your learning and document the "why" behind every coding choice.

## [2025-12-19] - Initial Setup & Planning

### Decisions
1. **Folder Structure**: Separating `research/` and `app/`. 
   - *Rationale*: Research requires a messy, iterative workspace for experiments, while app development needs a stable, structured environment. Keeping them separate prevents code bloat and dependency conflicts.
2. **Project Scope**: Expanding beyond Indian regional food to include global non-Western cuisines (African, Latin American, etc.).
   - *Rationale*: To reach top-tier conferences like NeurIPS or ICML, "Novelty" and "Impact" are key. Solving global AI bias is a much more significant contribution than just improving detection for one cuisine.
3. **Model Choice**: YOLOv8 + VLMs (LLaVA).
   - *Rationale*: YOLOv8 is efficient for real-time detection on mobile (the iOS app), while VLMs provide the "intelligence" to understand complex cultural dishes that simple classifiers miss.

### Tools Selected
- **Python/PyTorch**: Industry standard for ML research.
- **Ultralytics (YOLOv8)**: Ease of use and great performance.
- **FastAPI**: Lightweight and fast for connecting the AI model to the iOS app.
- **Swift/SwiftUI**: Best for modern, premium iOS experiences.

### Next Steps
1. Formalize the data acquisition scripts.
2. Set up the Python environment.
3. Explore the Khana dataset structure.
