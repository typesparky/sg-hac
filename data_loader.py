"""
SG-HAC Data Loading Module.
SemEval 2014 Task 4 datasets (Restaurant, Laptop) + MAMS (SemEval 2016 Task 5).
Handles BERT tokenization with aspect span alignment.
Auto-detects JSON vs XML format from file extension.
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import BertTokenizerFast


# =============================================================================
# MAMS XML Parser
# =============================================================================

def parse_mams_xml(xml_path):
    """Parse MAMS XML format into list of dicts with 'text' and 'aspects' keys.

    MAMS XML structure:
        <sentences>
            <sentence>
                <text>...</text>
                <aspectTerms>
                    <aspectTerm from="4" polarity="negative" term="decor" to="9"/>
                    ...
                </aspectTerms>
            </sentence>
        </sentences>

    Returns:
        list of dicts: [{"text": str, "aspects": [{"term": str, "polarity": str, "from": int, "to": int}]}]
    """
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml_path)
    root = tree.getroot()
    data = []
    for sentence in root.findall("sentence"):
        text_el = sentence.find("text")
        if text_el is None:
            continue
        text = (text_el.text or "").strip()
        if not text:
            continue
        aspects = []
        at_el = sentence.find("aspectTerms")
        if at_el is not None:
            for at in at_el.findall("aspectTerm"):
                aspects.append({
                    "term": at.get("term", ""),
                    "polarity": at.get("polarity", "neutral"),
                    "from": int(at.get("from", 0)),
                    "to": int(at.get("to", 0)),
                })
        if aspects:
            data.append({"text": text, "aspects": aspects})
    return data


def download_mams_instructions():
    """Print instructions for downloading the MAMS dataset."""
    print("=" * 60)
    print("MAMS dataset not found. Download instructions:")
    print("=" * 60)
    print("1. Clone the MAMS repository:")
    print("   git clone https://github.com/siat-nlp/MAMS-for-ABSA.git")
    print()
    print("2. Copy the ATSA XML files into the data/raw/ directory:")
    print("   MAMS-for-ABSA/data/MAMS-ATSA/raw/train.xml  ->  data/raw/mams_train.xml")
    print("   MAMS-for-ABSA/data/MAMS-ATSA/raw/val.xml    ->  data/raw/mams_val.xml")
    print("   MAMS-for-ABSA/data/MAMS-ATSA/raw/test.xml   ->  data/raw/mams_test.xml")
    print()
    print("3. The MAMS ATSA format uses XML with <aspectTerm from=... to=... term=... polarity=.../>")
    print("   which is auto-detected and parsed by this module.")
    print("=" * 60)


# =============================================================================
# ABSA Dataset
# =============================================================================

class ABSADataset(Dataset):
    """
    ABSA dataset with BERT tokenization and aspect span alignment.

    Supports:
    - SemEval 2014 JSON format (restaurant, laptop)
    - MAMS XML format (mams) — auto-detected from .xml file extension

    JSON format per item:
    {
        "text": "The sushi was fresh but the service was terrible.",
        "aspect": "sushi",
        "polarity": "positive"
    }

    OR for multi-aspect:
    {
        "text": "...",
        "aspects": [
            {"term": "sushi", "polarity": "positive"},
            {"term": "service", "polarity": "negative"}
        ]
    }
    """

    def __init__(self, data_path, tokenizer, max_len=128, expand_multi_aspect=True):
        self.max_len = max_len
        self.tokenizer = tokenizer
        self.label_map = {"negative": 0, "neutral": 1, "positive": 2}
        self.samples = []

        # Auto-detect format from file extension
        if data_path.endswith(".xml"):
            raw_data = parse_mams_xml(data_path)
        else:
            with open(data_path) as f:
                raw_data = json.load(f)

        for item in raw_data:
            text = item.get("text", "").strip()
            if not text:
                continue

            # Handle multi-aspect format
            if "aspects" in item:
                for asp in item["aspects"]:
                    aspect = asp.get("term", asp.get("aspect", ""))
                    polarity = asp.get("polarity", asp.get("label", "neutral"))
                    self._add_sample(text, aspect, polarity, expand_multi_aspect)
            else:
                aspect = item.get("aspect", item.get("term", ""))
                polarity = item.get("polarity", item.get("label", "neutral"))
                self._add_sample(text, aspect, polarity, expand_multi_aspect)

        print(f"Loaded {len(self.samples)} samples from {data_path}")

    @classmethod
    def from_combined(cls, samples_list, tokenizer, max_len=128):
        """
        Create ABSADataset from pre-combined list of samples.
        
        Args:
            samples_list: List of samples (each with 'input_ids', 'attention_mask', etc.)
            tokenizer: BertTokenizerFast instance
            max_len: maximum sequence length
            
        Returns:
            ABSADataset instance with combined samples
        """
        dataset = cls.__new__(cls)
        dataset.max_len = max_len
        dataset.tokenizer = tokenizer
        dataset.label_map = {"negative": 0, "neutral": 1, "positive": 2}
        dataset.samples = samples_list
        return dataset

    def _add_sample(self, text, aspect, polarity, expand):
        """Tokenize and create a single (text, aspect, label) sample."""
        label = self.label_map.get(str(polarity).lower().strip(), 1)

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"][0]
        attention_mask = encoding["attention_mask"][0]
        offsets = encoding["offset_mapping"][0]

        aspect_span = self._align_aspect_span(text, aspect, offsets)

        self.samples.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "aspect_span": aspect_span,
            "label": torch.tensor(label, dtype=torch.long),
            "raw_text": text,
            "offsets": offsets,
        })

    def _align_aspect_span(self, text, aspect, offsets):
        """
        Find token indices corresponding to the aspect span using character offsets.
        Returns binary mask tensor of shape (seq_len,).
        """
        span_mask = torch.zeros(self.max_len, dtype=torch.long)
        if not aspect or not aspect.strip():
            return span_mask

        aspect_clean = aspect.strip()
        text_lower = text.lower()
        aspect_lower = aspect_clean.lower()

        # Find all occurrences
        start = 0
        while True:
            char_start = text_lower.find(aspect_lower, start)
            if char_start < 0:
                break
            char_end = char_start + len(aspect_lower)

            # Find all tokens whose character range overlaps with the aspect
            for idx in range(self.max_len):
                t_start, t_end = offsets[idx].tolist()
                if t_start == 0 and t_end == 0:
                    continue  # special token
                if t_start < char_end and t_end > char_start:
                    span_mask[idx] = 1

            start = char_end  # move past this occurrence

        return span_mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# =============================================================================
# Dataloader Factory
# =============================================================================

def get_dataloaders(data_dir, dataset_name, tokenizer, max_len=128, batch_size=16, val_split=0.1, seed=42):
    """
    Create train/dev/test dataloaders for a dataset.

    Args:
        data_dir: root data directory containing raw/ subdirectory
        dataset_name: "restaurant", "laptop", or "mams"
        tokenizer: BertTokenizerFast instance
        max_len: maximum sequence length
        batch_size: training batch size
        val_split: fraction of training data for validation (used when no dev split exists)
        seed: random seed for train/val split

    Returns:
        train_loader, val_loader, test_loader
    """
    raw_dir = os.path.join(data_dir, "raw")

    # MAMS uses XML files with different naming
    if dataset_name.lower() == "mams":
        train_path = os.path.join(raw_dir, "mams_train.xml")
        val_path = os.path.join(raw_dir, "mams_val.xml")
        test_path = os.path.join(raw_dir, "mams_test.xml")

        # Check if files exist before attempting to load
        missing = [p for p in [train_path, val_path, test_path] if not os.path.exists(p)]
        if missing:
            print(f"\nError: MAMS data files not found:")
            for p in missing:
                print(f"  - {p}")
            print()
            download_mams_instructions()
            raise FileNotFoundError(
                f"MAMS data files missing. See instructions above to download."
            )

        train_dataset = ABSADataset(train_path, tokenizer, max_len)
        val_dataset = ABSADataset(val_path, tokenizer, max_len)
        test_dataset = ABSADataset(test_path, tokenizer, max_len)
    else:
        # SemEval 2014 format (restaurant, laptop)
        train_path = os.path.join(raw_dir, f"semeval14_{dataset_name}_train.json")
        test_path = os.path.join(raw_dir, f"semeval14_{dataset_name}_test.json")
        dev_path = os.path.join(raw_dir, f"semeval14_{dataset_name}_dev.json")

        # Load base training data (train + dev combined)
        # Following Flavius Frasincar et al. methodology: combine train+dev, then 80:20 split
        train_dataset_full = ABSADataset(train_path, tokenizer, max_len)

        if os.path.exists(dev_path):
            # Combine train + dev for base_training
            dev_dataset_full = ABSADataset(dev_path, tokenizer, max_len)
            # Combine datasets
            base_training_data = []
            for item in train_dataset_full:
                base_training_data.append(item)
            for item in dev_dataset_full:
                base_training_data.append(item)

            # Create combined dataset
            combined_dataset = ABSADataset.from_combined(base_training_data, tokenizer, max_len)

            # Apply 80:20 split to base_training
            val_size = int(len(combined_dataset) * val_split)
            train_size = len(combined_dataset) - val_size
            generator = torch.Generator().manual_seed(seed)
            train_dataset, val_dataset = random_split(
                combined_dataset, [train_size, val_size], generator=generator
            )

            print(f"  Combined train+dev: {len(combined_dataset)} → Train: {train_size}, Val: {val_size}")
        else:
            # Fallback: split train only
            val_size = int(len(train_dataset_full) * val_split)
            train_size = len(train_dataset_full) - val_size
            generator = torch.Generator().manual_seed(seed)
            train_dataset, val_dataset = random_split(
                train_dataset_full, [train_size, val_size], generator=generator
            )
            print(f"  Splitting train only: Train: {train_size}, Val: {val_size}")

        test_dataset = ABSADataset(test_path, tokenizer, max_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick test
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir, "restaurant", tokenizer, batch_size=4
    )
    batch = next(iter(train_loader))
    print(f"Batch keys: {batch.keys()}")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Aspect span shape: {batch['aspect_span'].shape}")
    print(f"Labels: {batch['label']}")
