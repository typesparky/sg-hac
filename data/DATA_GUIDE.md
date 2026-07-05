# Data Requirements and Instructions

SG-HAC requires ABSA datasets to be provided by the user. The repository does NOT include any data files.

## Supported Formats

### 1. SemEval 2014 JSON Format (Restaurant, Laptop)

```json
{
  "text": "The sushi was fresh but the service was terrible.",
  "aspect": "sushi",
  "polarity": "positive"
}
```

**Multi-aspect format:**
```json
{
  "text": "The food was good but the service was slow.",
  "aspects": [
    {"term": "food", "polarity": "positive"},
    {"term": "service", "polarity": "negative"}
  ]
}
```

### 2. MAMS XML Format

```xml
<sentences>
  <sentence>
    <text>The sushi was fresh but the service was terrible.</text>
    <aspectTerms>
      <aspectTerm from="4" polarity="positive" term="sushi" to="9"/>
      <aspectTerm from="28" polarity="negative" term="service" to="35"/>
    </aspectTerms>
  </sentence>
</sentences>
```

## Dataset Sources

### SemEval 2014 (Restaurant, Laptop)

**Option 1: Official SemEval 2014 data**
1. Download from: https://github.com/hltcoe/goldendataset/tree/master/semEval-2014
2. Place files in `data/raw/`:
   - `semeval14_restaurant_train.xml`
   - `semeval14_restaurant_test.xml`
   - `semeval14_laptop_train.xml`
   - `semeval14_laptop_test.xml`

**Option 2: HuggingFace (easiest)**
```python
from datasets import load_dataset

# Restaurant
restaurant = load_dataset("semeval-2014-task-4", subtask="rest", split="train")
restaurant.to_json("data/raw/semeval14_restaurant_train.json")

# Laptop  
laptop = load_dataset("semeval-2014-task-4", subtask="laptops", split="train")
laptop.to_json("data/raw/semeval14_laptop_train.json")
```

### MAMS (Multi-Aspect Multi-Sentiment)

**From the official repository:**
```bash
git clone https://github.com/siat-nlp/MAMS-for-ABSA.git
cp MAMS-for-ABSA/data/MAMS-ATSA/raw/train.xml data/raw/mams_train.xml
cp MAMS-for-ABSA/data/MAMS-ATSA/raw/val.xml data/raw/mams_val.xml
cp MAMS-for-ABSA/data/MAMS-ATSA/raw/test.xml data/raw/mams_test.xml
```

**Or from HuggingFace:**
```python
from datasets import load_dataset

mams = load_dataset("mams-atsa", split="train")
mams.to_json("data/raw/mams_train.json")
```

## Data Conversion

### XML → JSON (Optional)

The `data_loader.py` module auto-detects XML files and converts them to JSON format. You can also pre-convert:

```python
from data_loader import parse_mams_xml
import json

# Parse MAMS XML
data = parse_mams_xml("data/raw/mams_train.xml")

# Save as JSON
with open("data/raw/mams_train.json", "w") as f:
    json.dump(data, f, indent=2)
```

## Expected Directory Structure

```
sg-hac/
└── data/
    └── raw/                    # USER PROVIDES THIS
        ├── semeval14_restaurant_train.json  # OR .xml
        ├── semeval14_restaurant_test.json   # OR .xml
        ├── semeval14_laptop_train.json      # OR .xml
        ├── semeval14_laptop_test.json       # OR .xml
        ├── mams_train.xml                   # OR .json
        ├── mams_val.xml                     # OR .json
        └── mams_test.xml                    # OR .json
```

## Data Processing

The training script automatically:

1. **Loads data** from `data/raw/` directory
2. **Parses format** (auto-detects XML vs JSON)
3. **Converts to unified format** (internal JSON)
4. **Splits data** into train/val/test (if needed)
5. **Tokenizes** with BERT
6. **Aligns aspect spans** with BERT tokens

## Validation Split

By default, `VAL_SPLIT=0.2` is applied to the training set. This is set in `config.py` and can be modified:

```python
# config.py
VAL_SPLIT = 0.2  # Use 20% of training data for validation
```

## Polarity Labels

Supported polarity labels:
- `"positive"` → label 2
- `"negative"` → label 0  
- `"neutral"` → label 1

If your data uses different labels, modify the `POLARITY_MAP` in `data_loader.py`:

```python
POLARITY_MAP = {
    "positive": 2,
    "negative": 0,
    "neutral": 1,
    # Add custom mappings here
}
```

## Error Handling

If data is not found, the system will:
1. Print clear error message
2. Show expected file paths
3. Provide download instructions
4. Exit gracefully

Example error message:
```
Error: Data file not found: data/raw/semeval14_restaurant_train.json

Expected one of:
- data/raw/semeval14_restaurant_train.json
- data/raw/semeval14_restaurant_train.xml

Download from: https://github.com/hltcoe/goldendataset/tree/master/semEval-2014
```