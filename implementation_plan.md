# Implementation Plan: AI Calorie Tracker & Research Paper

This plan outlines the steps for building the "Bias-Aware Multimodal Framework" and the accompanying iOS application.

## Phase 1: Foundation & Data Acquisition (Week 1)
- [x] **Setup Environment**: Configure Python environment, install dependencies (PyTorch, Ultralytics, etc.).
- [x] **Data Exploration & Acquisition**: Download core Indian datasets; analyzed Khana quality (500x500 res) and FooDI-ML/WorldCuisines metadata.
- [x] **Unified Taxonomy**: Created a master mapping script (99+ classes) and flattened Khana with pseudo-labels.
- [ ] **Baseline YOLOv8**: Train a simple object detection model on the merged detection datasets.
- [ ] **iOS App Shell**: Initialize the Xcode project and create a basic UI for image capture.

## Phase 2: Multimodal Architecture (Week 2)
- [ ] **VLM Integration**: Set up LLaVA or a similar open-source VLM for image captioning and cultural context extraction.
- [ ] **Cross-Modal Linking**: Develop a pipeline to pass YOLOv8 bounding boxes and labels to the VLM.
- [ ] **Nutrient Mapping**: Database/API integration for calories and nutrients based on recognized foods.

## Phase 3: Bias-Awareness & Fairness (Week 3)
- [ ] **Bias Analysis**: Programmatically analyze performance across different regional cuisines.
- [ ] **Custom Loss Function**: Implement the "Cultural Fairness Loss" to penalize higher error rates in underrepresented cuisines.
- [ ] **Evaluation Metric**: Code the "Cultural Fairness mAP" metric.

## Phase 4: App Development & Integration (Week 4)
- [ ] **Backend API**: Build a FastAPI server to host the multimodal model.
- [ ] **iOS Integration**: Connect the iPhone app to the backend API.
- [ ] **UI/UX Polish**: Add visualization for bounding boxes and nutrient charts in the app.

## Phase 5: Paper Writing & Final Evaluation (Final Goal)
- [ ] **Experimentation**: Run final benchmarks on the merged dataset.
- [ ] **Ablation Studies**: Test the impact of individual components (VLM, Fairness Loss).
- [ ] **Paper Draft**: Complete the LaTeX manuscript for submission.
## Storage Management Strategy (Budget: ~7.5 GB)
- **IndianFoodNet (v1)**: Full Download (YOLOv8 Format) -> ~2 GB.
- **IndianFood20**: Full Download (YOLOv8 Format) -> ~2 GB.
- **Khana**: Full Download (ZIP) -> Filter/Keep 30% -> ~2 GB.
- **FooDI-ML**: Metadata Only (CSV) -> 0.5 GB.
- **WorldCuisines**: Streaming Mode (No direct download) -> 0 GB.
- **Models/Processed Data**: ~1 GB.
