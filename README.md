# Culturally Adaptive Food Recognition & Nutrient Estimation

## Project Overview
This project aims to build a **Bias-Aware Multimodal Framework** for food recognition and nutrient estimation, specifically focusing on non-Western cuisines. The project is split into two main tracks:
1.  **Research**: Developing a novel framework (YOLOv8 + VLM + Fairness Loss) for a high-tier AI conference publication.
2.  **Product**: An iOS application that implements this technology for real-world dietary monitoring.

## Research Title
**"Bias-Aware Multimodal Framework for Culturally Adaptive Food Recognition and Nutrient Estimation Across Non-Western Cuisines"**

## Key Features
- **Object Detection**: Utilizing YOLOv8 for precise food item localization.
- **Multimodal Interpretation**: Integrating Vision-Language Models (VLMs) like LLaVA for nuanced cultural context.
- **Bias Mitigation**: Implementing a custom "Cultural Fairness Loss" and evaluation metric ("Cultural Fairness mAP").
- **Global Scope**: Covering Indian regional diversity, African, Middle Eastern, and Latin American cuisines.

## Folder Structure
- `research/`: Core AI research, data processing, and paper writing.
- `app/`: Development of the iOS application and supporting backend.
- `scripts/`: Shared utility scripts.

## Roadmap
- [ ] Phase 1: Data Acquisition & Aggregation (Jan 2026 Goal)
- [ ] Phase 2: Baseline Model Training (YOLOv8)
- [ ] Phase 3: VLM Integration & Multimodal Training
- [ ] Phase 4: Bias Analysis & Fairness Loss Implementation
- [ ] Phase 5: iOS App Development & Integration
- [ ] Phase 6: Final Evaluation & Paper Submission

## Datasets
- Khana (131k images)
- IndianFoodNet (5,500+ images)
- IndianFood10/20 (11k-17k images)
- FooDI-ML (1.2M images)
- WorldCuisines (12k-60k instances)
