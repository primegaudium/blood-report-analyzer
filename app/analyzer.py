# analyzer.py
"""
Advanced blood/lab report analyzer

Features:
- Extracts text + tables from PDFs using pdfplumber
- OCR fallback using pytesseract (for scanned reports) when needed
- Robust parsing of numeric values, comparators (<, >, <=, >=), units
- Semantic matching to reference_ranges.json using SentenceTransformers
- Fuzzy string fallback via rapidfuzz (optional)
- Unit conversion support using 'conversion_factors' in reference JSON
- Age/gender-aware normal range selection
- Returns structured insights: test, reported, parsed_value, comparator, units,
  canonical match, status (Low/Normal/High/Unmatched), condition hints, match_confidence
"""

import re
import json
import math
import os
import logging
from typing import List, Dict, Any, Tuple, Optional

# PDF and OCR
try:
    import pdfplumber
except Exception as e:
    raise ImportError("pdfplumber required. pip install pdfplumber") from e

# OCR fallback
try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# Semantic matching
try:
    from sentence_transformers import SentenceTransformer, util
    SEM_AVAILABLE = True
except Exception:
    SEM_AVAILABLE = False

# Optional fuzzy matching
try:
    from rapidfuzz import fuzz
    FUZZ_AVAILABLE = True
except Exception:
    FUZZ_AVAILABLE = False

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- FIX: Use absolute path relative to this file's location ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# CONFIGURATION
REFERENCE_PATH = os.path.join(BASE_DIR, '..', 'data', 'reference_ranges.json')
MODEL_NAME = 'all-MiniLM-L6-v2'
SIMILARITY_THRESHOLD = 0.85
FUZZ_THRESHOLD = 88
EMBEDDINGS_CACHE_PATH = os.path.join(BASE_DIR, '..', 'data', 'embeddings_cache.pt')

# Load reference data
if not os.path.exists(REFERENCE_PATH):
    raise FileNotFoundError(f"Reference data not found: {REFERENCE_PATH}")

with open(REFERENCE_PATH, 'r', encoding='utf-8') as f:
    REFERENCE_DATA = json.load(f)

# Build flat lookup from reference data
def build_flat_lookup(reference: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    flat = {}
    names = []
    for cat, tests in reference.items():
        if not isinstance(tests, dict):
            continue
        for name, details in tests.items():
            details_copy = details.copy()
            details_copy['_category'] = cat
            flat[name.lower()] = {'canonical_name': name, 'details': details_copy}
            names.append(name)
            aliases = details.get('aliases', [])
            for a in aliases:
                flat[a.lower()] = {'canonical_name': name, 'details': details_copy}
                names.append(a)
    return flat, sorted(list(set(names)))

TEST_LOOKUP, ALL_TEST_NAMES = build_flat_lookup(REFERENCE_DATA)
NORMALIZED_LOOKUP = {re.sub(r'[^a-z0-9]', '', k): v for k, v in TEST_LOOKUP.items()}

# Load semantic model if available
SEM_MODEL = None
EMBEDDINGS = None
if SEM_AVAILABLE:
    try:
        SEM_MODEL = SentenceTransformer(MODEL_NAME)
        EMBEDDINGS = SEM_MODEL.encode(ALL_TEST_NAMES, convert_to_tensor=True)
        logger.info("SentenceTransformer model loaded and embeddings computed.")
    except Exception as e:
        logger.warning(f"SentenceTransformer failed to load: {e}")
        SEM_MODEL = None
        EMBEDDINGS = None

# Helper: normalize text keys
def normalize_text(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', (s or '').lower())

# Helper: parse numeric value strings
NUM_RE = re.compile(r'(?P<comparator>^[<>≤≥≤≥]?)\s*(?P<number>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(?P<unit>[%a-zA-Zμµ/._-]+)?', re.UNICODE)
ND_PATTERNS = re.compile(r'\b(nd|nr|not ?detected|not ?reported|n/a|na|--)\b', re.I)

def parse_numeric_value(value_str: str) -> Tuple[float, str, str]:
    if not isinstance(value_str, str):
        return math.nan, '', ''
    s = value_str.strip().replace(',', '')
    if not s:
        return math.nan, '', ''
    if ND_PATTERNS.search(s):
        return math.nan, 'ND', ''
    s = s.replace('µ', 'u').replace('μ', 'u')
    m = NUM_RE.search(s)
    if m:
        comp = m.group('comparator') or ''
        num_str = m.group('number')
        if len(num_str) > 8:
            return math.nan, '', ''
        num = float(num_str)
        unit = (m.group('unit') or '').strip()
        return num, comp, unit
    m2 = re.search(r'([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)', s)
    if m2:
        num_str = m2.group(1)
        if len(num_str) > 8:
            return math.nan, '', ''
        return float(num_str), '', ''
    return math.nan, '', ''

def ocr_pdf_page(page) -> str:
    if not OCR_AVAILABLE:
        return ''
    try:
        pil_im = page.to_image(resolution=300).original
        text = pytesseract.image_to_string(pil_im)
        return text or ''
    except Exception as e:
        logger.debug(f"OCR failed on page: {e}")
        return ''

def extract_from_pdf(pdf_path: str, ocr_fallback: bool = True) -> Tuple[str, List[List[str]]]:
    full_text = ""
    table_rows: List[List[str]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if (len(text.strip()) < 40) and OCR_AVAILABLE and ocr_fallback:
                ocr_text = ocr_pdf_page(page)
                if ocr_text and len(ocr_text) > len(text):
                    text = ocr_text
            full_text += text + "\n"
            try:
                tables = page.extract_tables()
                for t in tables:
                    for row in t:
                        row = [c.strip() if isinstance(c, str) else '' for c in row]
                        if any(cell for cell in row):
                            table_rows.append(row)
            except Exception:
                logger.debug("Table extraction failed for a page.")
    return full_text, table_rows

LINE_VALUE_PATTERNS = [
    re.compile(r'(?P<name>[A-Za-z0-9 /().%-]{2,60})\s{2,}(?P<value>[-<>0-9\.,eE%μµ/ a-zA-Z]+)'),
    re.compile(r'(?P<name>[A-Za-z0-9 /().%-]{2,60})\s*[:\-]\s*(?P<value>[-<>0-9\.,eE%μµ/ a-zA-Z]+)'),
    re.compile(r'(?P<name>[A-Za-z()/%\-]{2,30})\s+(?P<value>[-<>0-9\.,eE%μµ/]+(?:\s*[a-zA-Zµμ/]+)?)')
]

# --- KEY CHANGE: Added more keywords to ignore ---
IGNORE_KEYWORDS_RE = re.compile(
    r'(page|lab|patient|report|ref|doctor|consultant|phone|mobile|nabl|accredited|certificate|signature|end of report|interpretation|method|panel|profile|examination)',
    re.I
)

def extract_candidates_from_text(full_text: str) -> List[Dict[str, str]]:
    candidates = []
    for line in full_text.splitlines():
        line_stripped = line.strip()
        if len(line_stripped) < 4: continue
        
        if IGNORE_KEYWORDS_RE.search(line_stripped):
            if not re.search(r'[-+]?[0-9]*\.?[0-9]+', line_stripped) or len(line_stripped) > 100:
                continue

        for p in LINE_VALUE_PATTERNS:
            m = p.search(line_stripped)
            if m:
                name = m.group('name').strip()
                value = m.group('value').strip()
                if len(name) > 1 and len(value) > 0 and not value.isalpha():
                    candidates.append({'test_name': name, 'value_str': value, 'source_line': line_stripped})
                    break
    return candidates

# --- KEY CHANGE: Overhauled this function for stricter row integrity ---
def extract_candidates_from_table_rows(rows: List[List[str]]) -> List[Dict[str, str]]:
    candidates = []
    for row in rows:
        # A plausible test row should have at least 3 columns: Test Name, Value, Range
        if len(row) < 3:
            continue

        # Find the first column that looks like a numerical result
        value_idx = -1
        for i, cell in enumerate(row):
            if cell and re.search(r'[-+]?[0-9]', cell) and not cell.isalpha():
                value_idx = i
                break
        
        if value_idx == -1:
            continue

        # The column before the value should be the test name
        name_idx = -1
        for i in range(value_idx - 1, -1, -1):
             if row[i] and len(row[i]) > 2:
                 name_idx = i
                 break
        
        if name_idx == -1:
            continue

        # The column after the value should look like a reference range (contains numbers/hyphen)
        range_idx = -1
        if (value_idx + 1) < len(row) and row[value_idx+1] and re.search(r'[0-9-]', row[value_idx+1]):
            range_idx = value_idx + 1

        if range_idx == -1:
            continue

        # If all conditions are met, we have a strong candidate
        test_name = row[name_idx]
        value_cell = row[value_idx]
        candidates.append({'test_name': test_name.strip(), 'value_str': value_cell.strip(), 'row': row})
        
    return candidates

def semantic_match(query: str) -> Tuple[Optional[Dict[str, Any]], float]:
    q_norm = query.strip()
    if not q_norm: return None, 0.0
    key = q_norm.lower()
    if key in TEST_LOOKUP: return TEST_LOOKUP[key], 1.0
    nkey = normalize_text(q_norm)
    if nkey in NORMALIZED_LOOKUP: return NORMALIZED_LOOKUP[nkey], 0.99
    best_entry, best_score = None, 0.0
    if SEM_MODEL is not None and EMBEDDINGS is not None:
        try:
            q_emb = SEM_MODEL.encode(q_norm, convert_to_tensor=True)
            scores = util.pytorch_cos_sim(q_emb, EMBEDDINGS)[0]
            max_idx = int(scores.argmax())
            best_score = float(scores[max_idx].item())
            cand_name = ALL_TEST_NAMES[max_idx]
            best_entry = TEST_LOOKUP.get(cand_name.lower())
            return best_entry, best_score
        except Exception as e:
            logger.debug(f"Semantic match error: {e}")
            return None, 0.0
    
    if FUZZ_AVAILABLE:
        for name in ALL_TEST_NAMES:
            s = fuzz.partial_ratio(query.lower(), name.lower())
            if s > best_score * 100:
                best_score = s / 100.0
                best_entry = TEST_LOOKUP.get(name.lower())
        return best_entry, best_score
        
    return None, 0.0

def convert_unit_if_applicable(value: float, provided_unit: str, details: Dict[str, Any]) -> Tuple[float, str]:
    if not provided_unit or not details:
        return value, details.get('unit', '') if details else provided_unit
    canonical_unit = details.get('unit', '').strip().lower()
    prov = provided_unit.strip().lower().replace('µ', 'u').replace('μ', 'u')
    if canonical_unit == prov or prov == canonical_unit.replace('.', ''):
        return value, details.get('unit', '')
    factors = details.get('conversion_factors', {}) or {}
    for k, v in factors.items():
        if prov == k.lower():
            try: return value / float(v), details.get('unit', '')
            except (ValueError, ZeroDivisionError): continue
        if prov == details.get('unit', '').lower():
            try: return value * float(v), k
            except (ValueError, ZeroDivisionError): continue
    return value, details.get('unit', '')

def pick_reference_range(details: Dict[str, Any], patient_info: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    normal = details.get('normal')
    if normal is None: return None, None
    if isinstance(normal, dict):
        gender = (patient_info.get('gender') or '').lower()
        if gender and gender in normal:
            return tuple(normal[gender])
        if 'default' in normal:
            return tuple(normal['default'])
        for k, v in normal.items():
            if isinstance(v, list) and len(v) == 2:
                return tuple(v)
        return None, None
    elif isinstance(normal, list) and len(normal) == 2:
        return normal[0], normal[1]
    return None, None

def interpret_status(parsed_value: float, comparator: str, lower: Optional[float], upper: Optional[float]) -> str:
    if comparator == 'ND': return 'Not Detected/Reported'
    if math.isnan(parsed_value): return 'Not Parsed'
    if lower is None or upper is None: return 'No Reference'
    if comparator in ('<', '≤'):
        return 'Low' if parsed_value <= lower else 'Possibly Low/Normal'
    if comparator in ('>', '≥'):
        return 'High' if parsed_value >= upper else 'Possibly High/Normal'
    if parsed_value < lower: return 'Low'
    if parsed_value > upper: return 'High'
    return 'Normal'


def analyze_candidates(candidates: List[Dict[str, Any]], patient_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    
    potential_insights = []
    for cand in candidates:
        raw_name = cand.get('test_name') or ''
        if not raw_name:
            continue

        raw_value_str = cand.get('value_str') or ''
        parsed_value, comparator, unit = parse_numeric_value(raw_value_str)
        if math.isnan(parsed_value):
            continue

        matched_entry, match_score = semantic_match(raw_name)

        if matched_entry and match_score >= SIMILARITY_THRESHOLD:
            potential_insights.append({
                'candidate': cand,
                'matched_entry': matched_entry,
                'match_score': match_score,
                'parsed_value': parsed_value,
                'comparator': comparator,
                'unit': unit,
            })

    grouped_insights: Dict[str, List[Dict[str, Any]]] = {}
    for p_insight in potential_insights:
        canonical_name = p_insight['matched_entry']['canonical_name']
        if canonical_name not in grouped_insights:
            grouped_insights[canonical_name] = []
        grouped_insights[canonical_name].append(p_insight)

    final_insights = []
    for canonical_name, group in grouped_insights.items():
        best_insight_data = sorted(group, key=lambda x: x['match_score'], reverse=True)[0]
        
        details = best_insight_data['matched_entry']['details']
        parsed_value = best_insight_data['parsed_value']

        # Context-Aware Validation
        # 1. Unit Plausibility Check
        canonical_unit = details.get('unit', '')
        if canonical_unit == '%' and parsed_value > 100:
            logger.warning(f"Discarding'{canonical_name}' - value {parsed_value}% is not a valid percentage.")
            continue

        # 2. Range Sanity Check
        lower, upper = pick_reference_range(details, patient_info)
        if upper is not None and upper > 0:
            if parsed_value > (upper * 100):
                logger.warning(f"Discarding '{canonical_name}' - value {parsed_value} is implausibly high for range {lower}-{upper}.")
                continue
        
        conv_value, conv_unit = convert_unit_if_applicable(parsed_value, best_insight_data['unit'], details)
        status = interpret_status(conv_value, best_insight_data['comparator'], lower, upper)
        condition_hint = None
        if status == 'Low': condition_hint = details.get('low_condition')
        elif status == 'High': condition_hint = details.get('high_condition')

        final_insights.append({
            'test': canonical_name,
            'reported_original': best_insight_data['candidate'].get('test_name', ''),
            'reported_value': best_insight_data['candidate'].get('value_str', ''),
            'parsed_value': float(parsed_value),
            'parsed_comparator': best_insight_data['comparator'],
            'reported_unit': best_insight_data['unit'],
            'canonical_unit': conv_unit,
            'converted_value': float(conv_value),
            'status': status,
            'condition_hint': condition_hint,
            'reference_range': [None, None] if lower is None else [lower, upper],
            'match_confidence': round(float(best_insight_data['match_score']), 3),
            'details': details,
        })
        
    return final_insights

def analyze_pdf(pdf_path: str, patient_info_hints: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    full_text, table_rows = extract_from_pdf(pdf_path, ocr_fallback=True)
    patient_info = {'gender': None, 'age': None}
    if patient_info_hints: patient_info.update(patient_info_hints)
    g = re.search(r'\b(Male|Female|M|F)\b', full_text, re.I)
    if g and not patient_info.get('gender'): patient_info['gender'] = 'male' if g.group(1).lower().startswith('m') else 'female'
    a = re.search(r'\bAge[:\s]*([0-9]{1,3})\b', full_text, re.I)
    if a and not patient_info.get('age'): patient_info['age'] = int(a.group(1))

    candidates = extract_candidates_from_table_rows(table_rows)
    candidates.extend(extract_candidates_from_text(full_text))
    
    seen, deduped = set(), []
    for c in candidates:
        k = (normalize_text(c.get('test_name', '')), c.get('value_str', '').strip())
        if k in seen: continue
        seen.add(k)
        deduped.append(c)
    
    insights = analyze_candidates(deduped, patient_info)

    return {
        'patient_info': patient_info,
        'raw_text_excerpt': full_text[:2000],
        'num_table_rows': len(table_rows),
        'num_candidates': len(deduped),
        'insights': insights
    }

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Analyze a blood/lab report PDF")
    parser.add_argument('pdf', help="Path to PDF file")
    parser.add_argument('--gender', choices=['male', 'female'], help="Patient gender hint")
    parser.add_argument('--age', type=int, help="Patient age hint")
    args = parser.parse_args()
    hints = {}
    if args.gender: hints['gender'] = args.gender
    if args.age: hints['age'] = args.age
    out = analyze_pdf(args.pdf, patient_info_hints=hints)
    print(json.dumps(out['insights'], indent=2, default=str))