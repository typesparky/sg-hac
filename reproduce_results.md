# Reproduction Guide

This guide provides step-by-step instructions to reproduce the published results.

## Environment Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Data Download

**Option 1: HuggingFace (easiest)**
```python
from datasets import load_dataset

# Download SemEval 2014 Restaurant
restaurant = load_dataset("semeval-2014-task-4", subtask="rest", split="train")
restaurant.to_json("data/raw/semeval14_restaurant_train.json")

test = load_dataset("semeval-2014-task-4", subtask="rest", split="test")
test.to_json("data/raw/semeval14_restaurant_test.json")
```

**Option 2: GitHub**
```bash
git clone https://github.com/hltcoe/goldendataset.git
cp goldendataset/semEval-2014/Restaurants_Train.xml data/raw/semeval14_restaurant_train.xml
cp goldendataset/semEval-2014/Restaurants_Test.xml data/raw/semeval14_restaurant_test.xml
```

## Expected Results

After training, you should see results similar to:

**Baseline (additive):**
- Accuracy: 75.36 ± 2.60%
- Macro-F1: 63.19 ± 1.92%

**Best model (multiplicative):**
- Accuracy: 79.63 ± 1.52%
- Macro-F1: 71.05 ± 4.68%

**Ablation - No biases:**
- Accuracy: 77.60 ± 1.67%
- Macro-F1: 65.62 ± 2.97%

Note: Results may vary by ±1% due to GPU non-determinism.

## Troubleshooting

**Data not found:**
- Ensure files are in `data/raw/` directory
- Check file extensions match expected format (.xml or .json)

**Out of memory:**
- Reduce batch size in `config.py`
- Use a smaller model variant if needed

**Training diverges:**
- Check learning rate settings in `config.py`
- Verify data preprocessing completed successfully