# Agnostic Document Understanding System

A research-oriented AI system for **layout-independent document understanding** and **semantic information extraction**, combining OCR, hierarchical visual encoding, and document-level Transformers with sparse attention.

---

## 🔍 Overview

This project focuses on **agnostic document understanding**, where semantic information is extracted without relying on fixed layouts or document templates.

Key characteristics:
- Layout-independent document analysis
- OCR-based text extraction
- Hierarchical visual encoding using **Swin Transformer**
- Document-level Transformer integrating:
  - Visual patch embeddings
  - Spatial layout embeddings
  - Region-type embeddings
- Sparse attention for scalable long-document modeling

---

## 🧠 Architecture (High-level)

Document Image
│
▼
OCR
│
▼
Text + Bounding Boxes
│
▼
Visual Encoder (Swin Transformer)
│
▼
Document-level Transformer
(Text + Visual + Spatial Fusion)
│
▼
Structured Information Extraction

---

## 📁 Project Structure

agnostic-document-understanding/
├── src/adu/ # Core source code
├── configs/ # Experiment configs
├── scripts/ # Utility scripts
├── tests/ # Unit tests
├── data/ # (ignored) datasets


---

## 🚀 Quick Start

### 1. Environment setup
```bash
conda env create -f environment.yml
conda activate adu

or

pip install -r requirements.txt

2. Run training (sample)

make run-sample

3. Run inference

python -m src.adu.infer --image data/sample/page1.png

📌 Intended Use

Research prototyping for document understanding

Internship / research portfolio

Foundation for production-grade document AI systems