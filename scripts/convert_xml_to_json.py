#!/usr/bin/env python3
"""
XML to JSON converter for ABSA datasets.

Converts MAMS-style XML format to JSON format compatible with SG-HAC.
Usage: python scripts/convert_xml_to_json.py input.xml output.json
"""

import sys
import json
import xml.etree.ElementTree as ET


def convert_xml_to_json(xml_path):
    """
    Convert MAMS XML format to JSON format.
    
    Args:
        xml_path: path to XML file
        
    Returns:
        list of dicts in JSON format
    """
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
            # Multi-aspect format
            data.append({
                "text": text,
                "aspects": aspects
            })
        else:
            # Single aspect (text only)
            data.append({
                "text": text,
                "aspect": "overall",
                "polarity": "neutral"
            })
    
    return data


def main():
    if len(sys.argv) != 3:
        print("Usage: python convert_xml_to_json.py input.xml output.json")
        print("Example: python convert_xml_to_json.py data/raw/mams_train.xml data/raw/mams_train.json")
        sys.exit(1)
    
    xml_path = sys.argv[1]
    json_path = sys.argv[2]
    
    print(f"Converting {xml_path} to {json_path}...")
    
    try:
        data = convert_xml_to_json(xml_path)
        
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Successfully converted {len(data)} samples to {json_path}")
        print(f"Sample output:")
        if data:
            print(json.dumps(data[0], indent=2))
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()