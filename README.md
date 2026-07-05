# Syntactically-Gated Hierarchical Agglomerative Clustering for Aspect-Based Sentiment Classification

This code implements SG-HAC, which introduces syntactic gating into hierarchical agglomerative clustering for aspect-based sentiment classification.

## Before running the code

**Set up the programming environment:**
- Set up your environment with Python 3.8+
- Use a GPU runtime (recommended: T4 or equivalent)
- Install the required packages: `pip install -r requirements.txt`
- Install spaCy model: `python -m spacy download en_core_web_sm`

## Set up the data

This repository does NOT include any datasets. Users must download datasets separately.

**Download datasets:**
The SemEval 2014 datasets can be downloaded from the official GitHub repository:
https://github.com/hltcoe/goldendataset/tree/master/semEval-2014

Place the files in `data/raw/`:
- `semeval14_restaurant_train.xml` (or `.json`)
- `semeval14_restaurant_test.xml` (or `.json`)

**Data preprocessing:**
The training script automatically processes the data as follows:
- The XML format is auto-detected and parsed
- Multi-aspect samples are expanded to single-aspect samples
- Aspect spans are aligned with BERT tokens
- The data is split into train/validation/test sets (80/10/10)
- Data is tokenized and padded to max length 128

**Optional data conversion:**
If you have XML files and prefer JSON format, use:
```bash
python scripts/convert_xml_to_json.py data/raw/mams_train.xml data/raw/mams_train.json
```

## Training

**Run the baseline model:**
Open `train.py` and modify the configuration as needed:
- Set dataset name in the `get_dataloaders()` call
- Adjust hyperparameters in `config.py` if needed
- Run with: `python train.py --config baseline --seeds 42 43 44`

**Run the best model:**
Modify the config to use multiplicative injection:
- Change `injection_mode` to `"multiplicative"`
- Set `alpha_init` to 1.0
- Run with: `python train.py --config best --seeds 42 43 44`

**Run ablation studies:**
Test different component freezes:
- `freeze_alpha=True` to freeze encoder bias
- `freeze_lcr=True` to freeze classifier bias
- Run with: `python train.py --config ablations --seeds 42 43 44`

**Expected outputs:**
After training, results are saved in `results/` directory:
- JSON files with accuracy, F1, and per-class metrics
- Mean and standard deviation across seeds
- Training logs with validation curves

## References for data

Pontiki, M., Galanis, D., Papageorgiou, H., Androutsopoulos, I., Manandhar, S., Al-Smadi, M., Al-Ayyoub, M., Zhao, Y., Qin, B., De Clercq, O., et al. (2014). Semeval-2014 task 4: Aspect based sentiment analysis. In 8th International Workshop on Semantic Evaluation (SemEval2014), pages 27-35. ACL.

Zhuang, L., Guo, L., Qian, B., and Lu, H. (2020). MAMS: A Multi-Aspect Multi-Sentiment Dataset for Aspect-Based Sentiment Analysis. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 5618-5628.

## References for code

BERT tokenizer and model from Hugging Face: https://github.com/huggingface/transformers