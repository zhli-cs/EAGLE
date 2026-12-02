# EAGLE: Elevating Geometric Reasoning through LLM-empowered Visual Instruction Tuning

Code for Neural Networks 2026 Paper ["EAGLE: Elevating Geometric Reasoning through LLM-empowered Visual Instruction Tuning"](https://arxiv.org/abs/2408.11397) by Zhihao Li, Yao Du, Yang Liu, Yan Zhang, Yufang Liu, Mengdi Zhang, Xunliang Cai, Charles Ling, Boyu Wang.

## Abstract
Multi-modal Large Language Models (MLLMs) have advanced greatly in general tasks. However, they still face challenges in geometric reasoning, a task that requires synergistic integration of visual recognition proficiency and complex reasoning strength. Existing MLLMs prioritize optimizing the LLM backbone to enhance problem-solving capabilities, while rarely emphasizing improvements in discerning visual elements. However, we observe that MLLMs suffer from severe visual perception deficiencies in geometric domains, including inaccurate geometric comprehension and severe visual hallucinations, which constrain their reasoning performance. To address this issue, we revisit geometric reasoning through a visual-centric lens that highlights the role of visual perception. To achieve this, we propose **EAGLE**, a coarse-to-fine visual adaptation framework for geometric reasoning that progressively adapts the visual pathway to geometric perception. Specifically, given the substantial disparity between geometric diagrams and natural images, we first introduce **Geometric Knowledge Injection**. This process explores fundamental knowledge from diagram-caption data to enhance recognition capabilities and improve geometry-language alignments. Then, recognizing that different elements contribute unequally in the reasoning process, we introduce **Geometric Knowledge Refinement**. This stage leverages LLM-driven chain-of-thought solutions to provide additional reasoning supervision for visual refinement, fostering a synergistic interplay between visual comprehension and geometric reasoning. Finally, we develop EAGLE, a geometry expert with improved perception and reasoning capabilities. Extensive experiments demonstrate its effectiveness on four popular benchmarks.

## Requirements
- Set up a conda environment, install PyTorch 2.6.0 built for your CUDA version (we use CUDA 12.6), then install the remaining packages.
```
conda create -n eagle python=3.11 -y
conda activate eagle
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
- Use Python 3.11.
- DeepSpeed needs a CUDA toolkit at training time: set `CUDA_HOME` to it (e.g. `/usr/local/cuda-12.6`).

## Data Preparation
- Download [Geo170K](https://huggingface.co/datasets/Luckyjhg/Geo170K) and put it under `playground/data`. The GeoQA test files are already included in this repo.
```
playground/data/
├── images/                # geo3k/, geoqa_plus/, test/
├── alignment.json         # stage 1
├── qa_tuning.json         # stage 2
├── test_questions.jsonl   # GeoQA test
└── test_answers.jsonl
```

## Running Experiments
EAGLE starts from LLaVA-1.5-7B and trains in two stages:
1. **Geometric Knowledge Injection**: the CLIP ViT and the projector are fully fine-tuned and the LLM is frozen.
2. **Geometric Knowledge Refinement**: the ViT is tuned with LoRA, and the projector and LLM are fully fine-tuned.

### Training
- Stage 1: Geometric Knowledge Injection (geometric alignment).
```
bash train_stage1_alignment.sh  
```
- Stage 2: Geometric Knowledge Refinement (instruction tuning).
```
bash train_stage2_qa.sh         
```

### Evaluation
- Evaluate on GeoQA:
```
bash eval_geoqa.sh checkpoints/eagle-7b-stage2
```
- Predictions and accuracy are written to `results/geoqa/`.
- Set `NUM_GPUS=k` to split the questions over k GPUs.

## Acknowledgement
This codebase is built on [G-LLaVA](https://github.com/pipilurj/G-LLaVA) and [LLaVA](https://github.com/haotian-liu/LLaVA).

## Citation
If you find our paper/code useful, please cite the following paper:
```
@article{li2024eagle,
  title={Eagle: Elevating geometric reasoning through llm-empowered visual instruction tuning},
  author={Li, Zhihao and Du, Yao and Liu, Yang and Zhang, Yan and Liu, Yufang and Zhang, Mengdi and Cai, Xunliang and Ling, Charles and Wang, Boyu},
  journal={arXiv preprint arXiv:2408.11397},
  year={2024}
}
``` 
