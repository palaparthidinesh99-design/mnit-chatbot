"""
Direct Q&A Fast-Path Rule-Based Answers
"""
import difflib

DIRECT_QA_RESPONSES = {
    "sports facility at mnit": """MNIT Jaipur has the following sports facilities:
- Basketball courts
- Volleyball (Three Courts with flood lights)
- Tennis (Three Courts with flood lights)
- Cricket (Two cemented pitches and one cricket pitch)
- Football (Two Fields)
- Kabaddi
- Track and Field (Athletics)
- Badminton
- Table Tennis
- Chess
- Gymnasium
- Yoga
- Athletic track""",
    
    "sports facility timings at mnit jaipur": """Morning: 6:00 AM to 8:00 AM
Evening: 4:00 PM to 10:00 PM""",

    "what events are organized by mnit sports every year": """- MNIT Sports Tournament (MST) — Every Year
- Annual Athletic Meet (AAM) — Every Year
- Inter Branch Tournaments (IBST) — Every Year
- Inter NIT Tournaments — Every Year (hosted by different NITs)""",

    "total departments": """* Electrical Engineering
* Electronics and Communication Engineering
* Mechanical Engineering
* Metallurgical and Materials Engineering
* Civil Engineering
* Chemical Engineering
* Computer Science and Engineering
* Artificial Intelligence and Data Engineering
* Architecture""",

    "is branch sliding allowed after first year": "No. Internal branch sliding or branch change is not allowed after first year admission through CSAB.",

    "hostel details": """Hostel Details:
Boys Hostels:
#   Name of the Hostel  Capacity
1   H1-PARIJAT  180
2   H2-CHAITANYA 180
3   H3-SATPURA  180
4   H4-LOHIT    144
5   H5-BRIHASPATI 182
6   H6-KABIR    180
7   H7-DRONA    225
8   H8-VARUN    212
9   H9-AUROBINDO 975
10  H10-PG HOSTEL 16
11  H15-ARAVALI 600
Total   3058

Girls Hostels:
#   Name of the Hostel  Capacity
1   H11-MAITRI  226
2   H12-GARGI   402
3   H14-Vinodini 881
Total   1509""",

    "computer center": """The Centre is housing 550 PCs (including 110 Graphics Work Stations), placed in 11 computer labs.
Computer centre remains open round the clock all 365 days.""",

    "ug placement 2024-25": "Total registered UG students were 717. Total placed were 567. Overall UG placement percentage was 79.08%. Overall UG average package was 12.85 LPA. Overall UG median package was 10 LPA. Highest UG package was 64 LPA.",

    "ug cse placement 2024-25": "110 students registered, 85 were placed. Placement percentage was 77.27%. Average package was 19.80 LPA. Median package was 13 LPA. Highest package was 64 LPA.",

    "fest at mnit": """Blitzschlag is the annual cultural fest of MNIT Jaipur. It is a 3-day event held in early February every year. The fest attracts over 20,000–30,000 visitors from more than 20 colleges across India.

Sphinx is the annual technical fest of MNIT Jaipur. It is a 3-day event held in late October every year. It features technical competitions, hackathons, workshops, and guest lectures organized autonomously by students under faculty guidance.""",

    "how many guest houses": """MNIT Jaipur has two guest houses on campus:
1. INDRADHANUSH (GH-1) – 15 Deluxe Rooms (Ground Floor: 5, First Floor: 10) + 1 Meeting Room
2. SURYODAYA (GH-2) – 28 Standard Rooms (Ground Floor: 8, First Floor: 10, Second Floor: 10)
Both are fully air-conditioned. The Indradhanush Guest House also includes a meeting room.""",

    "banks in mnit": """MNIT Jaipur campus has two bank branches operating within campus:
1. SBI (State Bank of India) – MNIT Campus Branch
2. ICICI Bank Ltd. – MNIT Campus Branch (located in Prabha Bhawan)
Other banks such as PNB and OBC are within walking distance of the campus.""",

    "total no. of phd students": """As of the latest data, MNIT Jaipur has approximately 300 PhD students enrolled across various departments."""
}

def get_direct_answer(question: str):
    """
    Checks if the question matches any pre-defined direct Q&A answers.
    Uses exact string matching first, followed by fuzzy similarity matching.
    """
    normalized = question.strip().lower().rstrip("!.,?")
    
    if normalized in DIRECT_QA_RESPONSES:
        return DIRECT_QA_RESPONSES[normalized]
    
    matches = difflib.get_close_matches(normalized, DIRECT_QA_RESPONSES.keys(), n=1, cutoff=0.8)
    if matches:
        return DIRECT_QA_RESPONSES[matches[0]]
        
    return None
