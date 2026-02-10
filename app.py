#!/usr/bin/env python3
"""
Startup Pitch Analyzer — Sentiment, Heuristics & LLM Analysis
Telnyx-branded minimalist UI
"""

import streamlit as st
import os
import json
import re
import math
import urllib.request
import urllib.error

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

TELNYX_API_KEY = os.environ.get("TELNYX_API_KEY", "")
TELNYX_API_URL = "https://api.telnyx.com/v2/ai/chat/completions"

st.set_page_config(page_title="Pitch Analyzer", page_icon="🎯", layout="centered")

# ══════════════════════════════════════════════════════════════════════════════
# TELNYX BRAND THEME
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
        background-color: #1a1a2e;
        color: #ffffff;
    }
    
    .main .block-container {
        padding-top: 2rem;
        max-width: 800px;
    }
    
    h1, h2, h3 {
        color: #00E3AA !important;
        font-weight: 600;
    }
    
    .stTextArea textarea {
        background-color: #16213e;
        color: #ffffff;
        border: 1px solid #333;
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
        font-size: 1rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #00E3AA, #00B88C);
        color: #1a1a2e;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        width: 100%;
        font-family: 'Inter', sans-serif;
        font-size: 1rem;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #00B88C, #009973);
    }
    
    .metric-card {
        background: #16213e;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid #2a2a4e;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00E3AA;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #888;
        margin-top: 0.25rem;
    }
    
    .section-card {
        background: #16213e;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #00E3AA;
    }
    
    .section-missing {
        border-left-color: #FF6B6B;
    }
    
    .tag {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 0.25rem;
    }
    
    .tag-found { background: #00E3AA20; color: #00E3AA; }
    .tag-missing { background: #FF6B6B20; color: #FF6B6B; }
    .tag-warning { background: #FFB80020; color: #FFB800; }
    
    .suggestion {
        background: #16213e;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #FFB800;
    }
    
    .red-flag {
        background: #FF6B6B15;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 3px solid #FF6B6B;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# OFFLINE SENTIMENT ANALYSIS (No external dependencies)
# ══════════════════════════════════════════════════════════════════════════════

# Simplified VADER-like sentiment lexicon
POSITIVE_WORDS = {
    'amazing', 'awesome', 'best', 'breakthrough', 'brilliant', 'confident', 'disrupt',
    'excellent', 'excited', 'exciting', 'fantastic', 'fast', 'first', 'great', 'grow',
    'growing', 'growth', 'huge', 'improve', 'incredible', 'innovative', 'leading',
    'love', 'massive', 'opportunity', 'perfect', 'positive', 'powerful', 'profit',
    'profitable', 'proven', 'rapid', 'revolutionary', 'scalable', 'significant',
    'simple', 'solution', 'solve', 'strong', 'success', 'successful', 'superior',
    'traction', 'transform', 'unique', 'validated', 'win', 'winning', 'wonderful'
}

NEGATIVE_WORDS = {
    'bad', 'complex', 'complicated', 'confusing', 'difficult', 'expensive', 'fail',
    'failure', 'hard', 'impossible', 'lack', 'limited', 'loss', 'negative', 'never',
    'nobody', 'none', 'nothing', 'poor', 'problem', 'risk', 'risky', 'slow', 'small',
    'struggle', 'struggling', 'terrible', 'threat', 'uncertain', 'unclear', 'weak',
    'worry', 'worried', 'worst'
}

INTENSIFIERS = {'very', 'extremely', 'really', 'incredibly', 'absolutely', 'totally'}
NEGATORS = {'not', "n't", 'no', 'never', 'neither', 'nobody', 'nothing', 'nowhere'}


def analyze_sentiment(text: str) -> dict:
    """Simple offline sentiment analysis."""
    words = re.findall(r'\b\w+\b', text.lower())
    
    pos_count = 0
    neg_count = 0
    intensity = 1.0
    
    prev_word = ""
    for word in words:
        modifier = 1.0
        
        # Check for negation
        if prev_word in NEGATORS:
            modifier = -0.5
        
        # Check for intensifiers
        if prev_word in INTENSIFIERS:
            modifier *= 1.5
        
        if word in POSITIVE_WORDS:
            if modifier < 0:
                neg_count += abs(modifier)
            else:
                pos_count += modifier
        elif word in NEGATIVE_WORDS:
            if modifier < 0:
                pos_count += abs(modifier)
            else:
                neg_count += modifier
        
        prev_word = word
    
    total = pos_count + neg_count
    if total == 0:
        score = 0.5
    else:
        score = pos_count / total
    
    # Normalize to -1 to 1 scale
    normalized = (score - 0.5) * 2
    
    if normalized > 0.3:
        label = "Positive"
    elif normalized < -0.3:
        label = "Negative"
    else:
        label = "Neutral"
    
    return {
        "score": round(normalized, 2),
        "label": label,
        "positive_words": pos_count,
        "negative_words": neg_count,
        "confidence": min(total / 10, 1.0)
    }


# ══════════════════════════════════════════════════════════════════════════════
# READABILITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def count_syllables(word: str) -> int:
    """Estimate syllable count."""
    word = word.lower()
    vowels = 'aeiouy'
    count = 0
    prev_vowel = False
    
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    
    # Handle silent e
    if word.endswith('e') and count > 1:
        count -= 1
    
    return max(1, count)


def analyze_readability(text: str) -> dict:
    """Calculate readability metrics."""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    words = re.findall(r'\b\w+\b', text)
    
    if not words or not sentences:
        return {"score": 0, "grade": "N/A", "avg_sentence_length": 0}
    
    total_syllables = sum(count_syllables(w) for w in words)
    avg_sentence_length = len(words) / len(sentences)
    avg_syllables_per_word = total_syllables / len(words)
    
    # Flesch-Kincaid Grade Level
    grade = 0.39 * avg_sentence_length + 11.8 * avg_syllables_per_word - 15.59
    grade = max(0, min(18, grade))
    
    # Flesch Reading Ease (0-100, higher = easier)
    ease = 206.835 - 1.015 * avg_sentence_length - 84.6 * avg_syllables_per_word
    ease = max(0, min(100, ease))
    
    return {
        "score": round(ease),
        "grade": round(grade, 1),
        "avg_sentence_length": round(avg_sentence_length, 1),
        "word_count": len(words),
        "sentence_count": len(sentences)
    }


# ══════════════════════════════════════════════════════════════════════════════
# KEY SECTIONS DETECTION
# ══════════════════════════════════════════════════════════════════════════════

SECTION_PATTERNS = {
    "problem": [
        r'\bproblem\b', r'\bpain\s*point', r'\bchallenge\b', r'\bstruggle\b',
        r'\bfrustrat', r'\bdifficult', r'\bhard\s+to\b', r'\bcost.*time',
        r'\bwaste', r'\binefficient', r'\bbroken\b'
    ],
    "solution": [
        r'\bsolution\b', r'\bsolve\b', r'\bplatform\b', r'\bproduct\b',
        r'\bservice\b', r'\bwe\s+(built|created|developed|offer)',
        r'\bour\s+(app|tool|software|platform)', r'\benables?\b', r'\ballows?\b'
    ],
    "market": [
        r'\bmarket\b', r'\b\$?\d+\s*(billion|million|B|M|bn|mn)\b',
        r'\bTAM\b', r'\bSAM\b', r'\bSOM\b', r'\bindustry\b', r'\bsector\b',
        r'\baddressable\b', r'\bopportunity\b'
    ],
    "traction": [
        r'\btraction\b', r'\bcustomer', r'\buser', r'\brevenue\b',
        r'\bMRR\b', r'\bARR\b', r'\bgrowth\b', r'\b\d+%', r'\bpaying\b',
        r'\bactive\b', r'\bsigned\b', r'\bpilot', r'\bpartner'
    ],
    "business_model": [
        r'\bbusiness\s*model\b', r'\bmonetiz', r'\bsubscription\b',
        r'\bSaaS\b', r'\bpricing\b', r'\bmargin', r'\bunit\s*economics',
        r'\bLTV\b', r'\bCAC\b', r'\bper\s*(user|seat|month)'
    ],
    "ask": [
        r'\brais(e|ing)\b', r'\bseeking\b', r'\b\$?\d+\s*(k|K|million|M)\b.*\b(raise|fund|round)',
        r'\bseed\b', r'\bseries\b', r'\binvest', r'\bfunding\b',
        r'\bround\b', r'\bvaluation\b', r'\blooking\s+for\b'
    ]
}


def detect_sections(text: str) -> dict:
    """Detect which key pitch sections are present."""
    text_lower = text.lower()
    results = {}
    
    for section, patterns in SECTION_PATTERNS.items():
        found = False
        matches = []
        for pattern in patterns:
            if re.search(pattern, text_lower):
                found = True
                match = re.search(pattern, text_lower)
                if match:
                    matches.append(match.group())
        results[section] = {"found": found, "matches": matches[:3]}
    
    return results


# ══════════════════════════════════════════════════════════════════════════════
# RED FLAGS & SUGGESTIONS
# ══════════════════════════════════════════════════════════════════════════════

RED_FLAG_PATTERNS = [
    (r'\bno\s+competition\b', "Claiming no competition is a red flag—investors know there's always competition"),
    (r'\beveryone\b.*\bcustomer\b', "Targeting 'everyone' suggests unclear ICP—narrow your focus"),
    (r'\bguaranteed\b', "Avoid guaranteed claims—they undermine credibility"),
    (r'\bcan\'t\s+fail\b', "Overconfidence signals inexperience—show awareness of risks"),
    (r'\bjust\s+need\b.*\bmarketing\b', "If you 'just need marketing,' investors wonder why you haven't done it"),
    (r'\bpatent\s+pending\b(?!.*\bgranted)', "Patent pending without granted patents is weak IP protection"),
    (r'\bfirst\s+mover\b', "First mover advantage is often overstated—execution matters more"),
    (r'\bwe\'re\s+the\s+uber\b', "'We're the Uber of X' is overused—find a unique framing"),
]


def detect_red_flags(text: str) -> list:
    """Detect common pitch red flags."""
    text_lower = text.lower()
    flags = []
    
    for pattern, message in RED_FLAG_PATTERNS:
        if re.search(pattern, text_lower):
            flags.append(message)
    
    # Check for missing specifics
    if not re.search(r'\b\d+', text):
        flags.append("No specific numbers—add metrics for credibility")
    
    return flags


def generate_suggestions(text: str, sections: dict, readability: dict, sentiment: dict) -> list:
    """Generate actionable suggestions."""
    suggestions = []
    
    # Missing sections
    missing = [s.replace('_', ' ').title() for s, v in sections.items() if not v['found']]
    if missing:
        suggestions.append(f"Add these missing sections: {', '.join(missing)}")
    
    # Readability
    if readability['avg_sentence_length'] > 25:
        suggestions.append("Shorten your sentences—aim for under 20 words for clarity")
    
    if readability['word_count'] < 50:
        suggestions.append("Your pitch is quite short—expand on key points")
    elif readability['word_count'] > 300:
        suggestions.append("Your pitch is long—trim to under 200 words for a 30-second delivery")
    
    # Sentiment
    if sentiment['score'] < 0:
        suggestions.append("Your pitch sounds negative—reframe challenges as opportunities")
    
    # Specific improvements
    if not sections['traction']['found']:
        suggestions.append("Add traction data—even early metrics like signups or waitlist size help")
    
    if not sections['ask']['found']:
        suggestions.append("Include a clear ask—what do you need and what will you do with it?")
    
    return suggestions[:5]


# ══════════════════════════════════════════════════════════════════════════════
# OPTIONAL LLM ANALYSIS (Telnyx)
# ══════════════════════════════════════════════════════════════════════════════

LLM_PROMPT = """Analyze this startup pitch and provide:
1. Overall score (0-100)
2. Top 3 strengths
3. Top 3 weaknesses
4. A rewritten, improved 30-second version

Keep response concise and actionable. Return as JSON:
{"score": N, "strengths": [...], "weaknesses": [...], "rewritten": "..."}"""


def analyze_with_llm(pitch: str) -> dict | None:
    """Optional LLM analysis via Telnyx."""
    if not TELNYX_API_KEY:
        return None
    
    try:
        payload = json.dumps({
            "model": "meta-llama/Meta-Llama-3.1-70B-Instruct",
            "messages": [
                {"role": "system", "content": LLM_PROMPT},
                {"role": "user", "content": pitch}
            ],
            "max_tokens": 1000,
            "temperature": 0.3
        }).encode()
        
        req = urllib.request.Request(
            TELNYX_API_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {TELNYX_API_KEY}",
                "Content-Type": "application/json"
            }
        )
        
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            content = data["choices"][0]["message"]["content"]
            # Try to parse JSON from response
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return {"raw": content}
    except Exception as e:
        return {"error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    st.title("🎯 Pitch Analyzer")
    st.markdown("<p style='color: #888; text-align: center;'>AI-powered feedback for your startup pitch</p>", unsafe_allow_html=True)
    
    pitch = st.text_area(
        "Paste your pitch",
        height=180,
        placeholder="We're building [product] for [audience] who struggle with [problem]..."
    )
    
    use_llm = st.checkbox("Use AI analysis (Telnyx LLM)", value=bool(TELNYX_API_KEY))
    
    if st.button("Analyze"):
        if not pitch.strip():
            st.error("Enter a pitch to analyze")
            return
        
        with st.spinner("Analyzing..."):
            # Run all analyses
            sentiment = analyze_sentiment(pitch)
            readability = analyze_readability(pitch)
            sections = detect_sections(pitch)
            red_flags = detect_red_flags(pitch)
            suggestions = generate_suggestions(pitch, sections, readability, sentiment)
            
            llm_result = None
            if use_llm and TELNYX_API_KEY:
                llm_result = analyze_with_llm(pitch)
        
        # ── Metrics Row ──
        st.markdown("### 📊 Overview")
        cols = st.columns(4)
        
        with cols[0]:
            sent_color = "#00E3AA" if sentiment['score'] > 0 else "#FF6B6B" if sentiment['score'] < 0 else "#FFB800"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: {sent_color}">{sentiment['label']}</div>
                <div class="metric-label">Sentiment ({sentiment['score']:+.2f})</div>
            </div>
            """, unsafe_allow_html=True)
        
        with cols[1]:
            read_color = "#00E3AA" if readability['score'] > 60 else "#FFB800" if readability['score'] > 40 else "#FF6B6B"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: {read_color}">{readability['score']}</div>
                <div class="metric-label">Readability</div>
            </div>
            """, unsafe_allow_html=True)
        
        with cols[2]:
            sections_found = sum(1 for v in sections.values() if v['found'])
            sec_color = "#00E3AA" if sections_found >= 5 else "#FFB800" if sections_found >= 3 else "#FF6B6B"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: {sec_color}">{sections_found}/6</div>
                <div class="metric-label">Key Sections</div>
            </div>
            """, unsafe_allow_html=True)
        
        with cols[3]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{readability['word_count']}</div>
                <div class="metric-label">Words</div>
            </div>
            """, unsafe_allow_html=True)
        
        # ── Sections ──
        st.markdown("### 🧩 Key Sections")
        section_labels = {
            "problem": "Problem",
            "solution": "Solution", 
            "market": "Market Size",
            "traction": "Traction",
            "business_model": "Business Model",
            "ask": "The Ask"
        }
        
        cols = st.columns(3)
        for i, (key, label) in enumerate(section_labels.items()):
            with cols[i % 3]:
                found = sections[key]['found']
                tag_class = "tag-found" if found else "tag-missing"
                icon = "✓" if found else "✗"
                st.markdown(f'<span class="tag {tag_class}">{icon} {label}</span>', unsafe_allow_html=True)
        
        # ── Red Flags ──
        if red_flags:
            st.markdown("### 🚩 Red Flags")
            for flag in red_flags:
                st.markdown(f'<div class="red-flag">{flag}</div>', unsafe_allow_html=True)
        
        # ── Suggestions ──
        if suggestions:
            st.markdown("### 💡 Suggestions")
            for suggestion in suggestions:
                st.markdown(f'<div class="suggestion">{suggestion}</div>', unsafe_allow_html=True)
        
        # ── LLM Analysis ──
        if llm_result and "error" not in llm_result:
            st.markdown("### 🤖 AI Analysis")
            
            if "score" in llm_result:
                st.markdown(f"**Overall Score:** {llm_result['score']}/100")
            
            if "strengths" in llm_result:
                st.markdown("**Strengths:**")
                for s in llm_result.get('strengths', []):
                    st.markdown(f"- {s}")
            
            if "weaknesses" in llm_result:
                st.markdown("**Weaknesses:**")
                for w in llm_result.get('weaknesses', []):
                    st.markdown(f"- {w}")
            
            if "rewritten" in llm_result:
                st.markdown("**Improved Pitch:**")
                st.info(llm_result['rewritten'])


if __name__ == "__main__":
    main()
