"""Title normalisation + ordered regex job-family rules (v4). Imported by stage 1.

Order (first match wins). Deviation from the brief's listed order, documented in data_notes:
function words (HR / sales / finance) are tested BEFORE the generic 'consultant' rule, and
generic tech tokens (engineer, technical, it, system, ...) form the LAST fallback, so that e.g.
'recruitment consultant' -> hr_recruiting and 'it recruiter' -> hr_recruiting, while
'sap consultant' / 'business analyst' (specific consulting terms) still win early.
"""
import re, warnings
warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')
import pandas as pd

SENIORITY_WORDS = r"senior|snr|sr|junior|jr|lead|principal|head|chief|vp|avp|svp|evp|deputy|trainee|intern|internship"
ROMAN = r"i|ii|iii|iv|v|vi|vii|viii|ix|x"

def normalise(s: pd.Series) -> pd.Series:
    t = s.fillna("").str.lower()
    t = t.str.replace(r"\.net\b", " dotnet ", regex=True)
    t = t.str.replace(r"c\+\+", " cplusplus ", regex=True)
    t = t.str.replace(r"[^a-z0-9 ]+", " ", regex=True)
    t = t.str.replace(rf"\b({SENIORITY_WORDS})\b", " ", regex=True)
    t = t.str.replace(rf"\b({ROMAN})\b", " ", regex=True)
    t = t.str.replace(r"\d+", " ", regex=True)
    t = t.str.replace(r"\s+", " ", regex=True).str.strip()
    return t

RULES = [
 # explicit admin/legal (lands in the residual family but counted as rule-matched)
 ("admin_legal_other", r"\blegal\b|regulatory|drug safety|patient safety|pharmacovigilance|clinical|medical|psycholog|counsel|lawyer|advocate|company secretary|paralegal|receptionist|front office|front desk|secretary|office assistant|administrative|admin executive|office admin|facilit|housekeep|security guard|driver|cabin crew|flight attendant|doctor|nurse|physician|pharmacist|teacher|professor|lecturer|faculty"),
 ("data_analytics", r"data scien|data engineer|analytics|business intelligence|\bbi\b|machine learning|\bml\b|\betl\b|data analyst|big data|\bai\b|artificial intelligence|deep learning|data architect|power bi|tableau|statistician|data warehouse|\bsas\b|web analyst|\bmis\b|data modeler|data specialist|data manager|\bnlp\b|computer vision"),
 ("qa_testing", r"\btest|tester|testing|\bqa\b|\bqc\b|quality assurance|quality analyst|quality engineer|quality control|\bsdet\b|validation engineer|verification engineer"),
 ("infra_security_support", r"devops|\bsre\b|site reliability|cloud|infrastructure|network|system admin|systems admin|sysadmin|administrator|\bdba\b|database admin|cyber|information security|security(?! guard)|help ?desk|support engineer|service desk|(technical|it|desktop|application|production|system|systems|tech|server|software|product|infra) support|support (analyst|specialist|consultant)|linux|unix|wintel|\bnoc\b|\bsoc\b|storage|vmware|citrix|middleware|sccm|itil|incident|change manager|problem manager|release manager|aws|azure|firewall|active directory|(hadoop|jira|it|system|network|database|server|linux|windows|cloud|sharepoint) admin|database (analyst|specialist)|\biam\b|identity access|\btse\b"),
 ("software_engineering", r"software|developer|programmer|programer|full ?stack|back ?end|front ?end|\bjava\b|python|dotnet|cplusplus|embedded|firmware|tech lead|architect|\bsde\b|\bsse\b|\bse\b|coder|android|\bios\b|application engineer|mainframe|\bmern\b|angular|react|node ?js|\bphp\b|oracle apps|pl ?sql|\bsql\b|member of technical staff|\bmts\b|devloper|techlead|application (analyst|specialist|packager)|integration|program analyst"),
 ("consulting_project_mgmt", r"business analyst|project manager|program manager|programme manager|delivery manager|^delivery$|scrum|product manager|product owner|product management|\bsap\b|salesforce|\berp\b|\bpmo\b|project coordinator|project management|\bproject\b(?! engineer)|\bprogram\b(?! analyst)|engagement manager|agile coach|transition manager|bid manager|^product$|product analyst|product specialist|oracle (functional|fusion|ebs)|\bcrm\b|delivery (partner|director|specialist|analyst|excellence|lead|head)|account delivery|global delivery|implementation"),
 ("hr_recruiting", r"human resource|\bhr\b|\bhrbp\b|recruit|talent|payroll|staffing|\bpeople\b|learning|training|trainer|employee relations|compensation|benefits|resource manag|\bta\b|\brmg\b|onboarding"),
 ("sales_marketing", r"sales|business development|\bbd\b|\bbde\b|\bbdm\b|account manager|marketing|customer success|relationship manager|relationship officer|key account|territory|area manager|branch manager|\bbrand|presales|pre sales|medical representative|\bmr\b|channel|retail|merchandis|business manager|account executive|client partner|client services|growth|\bseo\b|social media|public relations|\bpr\b|corporate communication|advertis|market research|cluster manager|regional manager|zonal manager|acquisition|corporate agency|retention|campaign|category manager|media analyst|agency manager|franchise"),
 ("finance_accounting", r"financ|accountant|accounts|accounting|account assistant|audit|\btax|treasury|credit|risk|\bca\b|chartered|banking|banker|loan|underwrit|investment|equity|wealth|compliance|\bcfo\b|controller|billing|insurance|actuar|cashier|teller|mortgage|collection|portfolio|\bfund|trader|trading|securities|fraud|money laundering|\baml\b|\bkyc\b|research analyst|valuation|reconcil|pricing|revenue analyst|asset manag|stock broker|debt|chargeback|rating analyst"),
 ("consulting_project_mgmt", r"consultant|consulting|advisory|strategy|transformation|functional|engagement"),
 ("operations_bpo", r"operation|process|customer service|customer care|customer support|customer relation|customer advisor|customer representative|customer experience|voice|back office|claims|\bcsr\b|\bcsa\b|\bcce\b|call cent|bpo|\bbps\b|transaction|data entry|supply chain|logistic|procurement|purchase|purchasing|buyer|sourcing|warehouse|inventory|production|plant|manufactur|quality|maintenance|shift|supervisor|team leader|store|dispatch|vendor|planning|planner|fulfil|workforce|\bwfm\b|real time analyst|reporting analyst|order manag|subject matter expert|\bsme\b|escalation|agent|clerk|work ?flow|operator|electrician|fitter|delivery boy"),
 ("design_content", r"designer|\bux\b|\bui\b|\bgraphic|user experience|content|copywriter|writer|editor|animat|visual|creative|illustrat|video|photograph|journalist|reporter|\bdesign\b(?! engineer)"),
 # generic technical fallback (spec: 'engineer as generic fallback'); typos included
 ("software_engineering", r"engineer|enginner|\bengg\b|engineering|technician|technical|techincal|techical|techinical|technology|technolgy|technologist|\btech\b|\bit\b|\bi t\b|information technology|\bsystems?\b|solution|computer|module|programming|automation|development|\base\b|\ba s e\b|\bita\b|\bast\b|\bget\b|\bgct\b|\bcae\b|\bgis\b|scientist|research|r d"),
 # generic ops tokens AFTER the tech fallback (so 'associate system engineer' -> software)
 ("operations_bpo", r"associate|assosiate|executive|excutive|officer|service|support|coordinator|team member|field"),
]
_COMPILED = [(f, re.compile(p)) for f, p in RULES]
RESIDUAL = "admin_legal_other"

def map_titles(norm: pd.Series):
    """Returns (family, rule_index). rule_index = -1 -> fell through to the residual default."""
    fam = pd.Series(RESIDUAL, index=norm.index, dtype=object)
    idx = pd.Series(-1, index=norm.index, dtype="int16")
    todo = pd.Series(True, index=norm.index)
    for i, (f, rx) in enumerate(_COMPILED):
        hit = todo & norm.str.contains(rx)  # noqa
        fam[hit] = f; idx[hit] = i; todo &= ~hit
    return fam, idx
