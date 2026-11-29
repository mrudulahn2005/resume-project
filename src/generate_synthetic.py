"""Deterministic generator for ~300 controlled synthetic edge-case resume/JD pairs.

Covers three primary stress-test groups (6 subcategories, 50 pairs each = 300 total):
1. Missing information vs. confirmed mismatches
2. Unseen/emerging technical skills and cross-domain roles
3. Short/noisy resumes and overqualified candidates

Labels strictly follow CampusPe's taxonomy:
- "Suitable"
- "Partially Suitable"
- "Unsuitable"
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

SEED = 42

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Sneha", "Karthik", "Meera",
    "Siddharth", "Divya", "Arjun", "Neha", "Aditya", "Kavya", "Rahul", "Pooja",
    "Nikhil", "Ishita", "Varun", "Shreya", "Pranav", "Ritika", "Manish", "Tanvi",
    "Deepak", "Swati", "Gaurav", "Aditi", "Suresh", "Nandini", "Elena", "Marcus",
    "Daniel", "Sophia", "Liam", "Hannah", "Noah", "Maya", "Lucas", "Claire",
]

LAST_NAMES = [
    "Sharma", "Patel", "Reddy", "Nair", "Iyer", "Kulkarni", "Verma", "Gupta",
    "Mehta", "Joshi", "Rao", "Menon", "Singh", "Bhat", "Deshmukh", "Chatterjee",
    "Banerjee", "Agarwal", "Malhotra", "Kapoor", "Krishnan", "Subramanian",
    "Chen", "Kim", "Okafor", "Rivera", "Bennett", "Hoffman", "Park", "Alvarez",
]

CITIES = [
    "Bengaluru", "Hyderabad", "Pune", "Chennai", "Noida", "Gurugram", "Mumbai",
    "Remote (India)", "Remote", "Austin, TX", "Seattle, WA", "London, UK",
]

COMPANIES = [
    "NovaStack Labs", "Kestrel FinTech", "AetherBio Systems", "VerveCloud Technologies",
    "PulseGrid Analytics", "Helios Robotics", "LexBridge AI", "CampusOrbit",
    "Crestline Health", "VertexScale", "StrataCore Data", "Meridian Commerce",
    "QuantEdge Capital", "IndigoWorks", "VectorForge", "LumenPay",
    "CivicSense Tech", "SignalMesh", "Argon Security", "OrbitEdu",
]

UNIVERSITIES = [
    "NIT Surathkal", "IIIT Hyderabad", "BITS Pilani", "VIT Vellore",
    "Anna University", "COEP Pune", "DTU Delhi", "Manipal Institute of Technology",
    "IIT Roorkee", "SRM Institute of Science and Technology", "PES University",
    "State Engineering College",
]


@dataclass(frozen=True)
class RoleSpec:
    role: str
    domain: str
    core_skills: Tuple[str, ...]
    secondary_skills: Tuple[str, ...]
    degree: str
    alt_degree: str
    project_verb: str


ROLE_SPECS: List[RoleSpec] = [
    RoleSpec(
        role="Backend Software Engineer",
        domain="Cloud SaaS",
        core_skills=("Python", "FastAPI", "PostgreSQL", "Docker"),
        secondary_skills=("Redis", "Kafka", "AWS ECS", "Pytest"),
        degree="B.Tech in Computer Science",
        alt_degree="B.E. in Information Technology",
        project_verb="built low-latency REST microservices handling 15k RPM",
    ),
    RoleSpec(
        role="Frontend React Engineer",
        domain="FinTech Web",
        core_skills=("TypeScript", "React", "Next.js", "Tailwind CSS"),
        secondary_skills=("Playwright", "GraphQL", "Redux Toolkit", "Vite"),
        degree="B.Tech in Computer Science",
        alt_degree="BCA / MCA",
        project_verb="delivered accessible multi-currency checkout flows",
    ),
    RoleSpec(
        role="Data Engineer",
        domain="E-Commerce Analytics",
        core_skills=("Python", "SQL", "Apache Spark", "Airflow"),
        secondary_skills=("Snowflake", "dbt", "Terraform", "BigQuery"),
        degree="B.E. in Computer Engineering",
        alt_degree="M.Sc. in Data Science",
        project_verb="automated incremental ETL pipelines processing 800GB daily",
    ),
    RoleSpec(
        role="MLOps & Platform Engineer",
        domain="AI Infrastructure",
        core_skills=("Kubernetes", "Docker", "Python", "CI/CD"),
        secondary_skills=("Prometheus", "Grafana", "Helm", "Triton"),
        degree="B.Tech in Computer Science",
        alt_degree="M.Tech in Cloud Systems",
        project_verb="operated multi-GPU model serving clusters with 99.95% uptime",
    ),
    RoleSpec(
        role="QA Automation Engineer",
        domain="Enterprise Payments",
        core_skills=("Selenium", "Playwright", "Python", "API Testing"),
        secondary_skills=("Postman", "Jenkins", "SQL", "Pytest"),
        degree="B.E. in Electronics / CS",
        alt_degree="B.Sc. in Computer Science",
        project_verb="expanded regression automation coverage from 35% to 88%",
    ),
    RoleSpec(
        role="Product Analyst",
        domain="EdTech",
        core_skills=("SQL", "Python", "Tableau", "A/B Testing"),
        secondary_skills=("Amplitude", "Mixpanel", "Excel", "Looker"),
        degree="B.Tech / B.Sc. in Quantitative Field",
        alt_degree="MBA in Business Analytics",
        project_verb="designed funnel retention experiments across 200k learners",
    ),
]


def _pick_identity(rng: random.Random, idx: int) -> Dict[str, str]:
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    city = CITIES[idx % len(CITIES)]
    company = COMPANIES[(idx * 3 + rng.randint(0, 5)) % len(COMPANIES)]
    prev_company = COMPANIES[(idx * 7 + rng.randint(1, 6)) % len(COMPANIES)]
    univ = UNIVERSITIES[(idx * 5 + rng.randint(0, 3)) % len(UNIVERSITIES)]
    tag = hashlib.md5(f"{idx}-{name}-{company}".encode()).hexdigest()[:6].upper()
    return {
        "name": name,
        "city": city,
        "company": company,
        "prev_company": prev_company,
        "univ": univ,
        "tag": tag,
    }


def _resume_padding(spec: RoleSpec, ident: Dict[str, str], include_metrics: bool = True) -> str:
    """Realistic multi-section resume context so non-short synthetic resumes match real document structure."""
    extra = (
        f"\nAdditional Experience & Engineering Practices:\n"
        f"- Collaborated with product, QA, and DevOps squads at {ident['prev_company']} in Agile two-week sprints, "
        f"conducting peer code reviews, writing automated regression suites, and maintaining observability dashboards.\n"
        f"- Authored technical design documents, incident postmortems, and onboarding runbooks for internal services "
        f"using {spec.secondary_skills[0]} and {spec.secondary_skills[1]}.\n"
    )
    if include_metrics:
        extra += (
            f"- Improved deployment reliability and reduced production error rates through CI/CD gating, "
            f"container health checks, and structured logging across staging and production environments."
        )
    return extra


def _jd_padding(spec: RoleSpec, ident: Dict[str, str]) -> str:
    """Realistic JD context (role overview, team workflow, benefits) to avoid length shortcuts."""
    return (
        f"\nAbout {ident['company']} & Team Culture:\n"
        f"Our {spec.domain} engineering group in {ident['city']} ships customer-facing workflows used daily by "
        f"institutional and enterprise partners. You will partner closely with product managers, designers, and "
        f"reliability engineers across sprint planning, architecture reviews, and production releases. We offer "
        f"structured mentorship, learning budgets, flexible hybrid collaboration, and transparent career progression."
    )


def _gen_missing_info(rng: random.Random) -> List[Dict[str, str]]:
    """50 pairs: missing information in resume or JD (25 Partially Suitable, 15 Suitable, 10 Unsuitable)."""
    rows: List[Dict[str, str]] = []

    # 25 Partially Suitable: resume has strong skill alignment but omits explicit YoE or degree
    for i in range(25):
        spec = ROLE_SPECS[i % len(ROLE_SPECS)]
        ident = _pick_identity(rng, i)
        req_yrs = rng.choice([2, 3, 4, 5])
        omit_type = i % 3  # 0: omit YoE, 1: omit degree, 2: omit both YoE & degree
        if omit_type == 0:
            exp_clause = "Experience History: Worked across multiple production releases; exact start/end dates omitted."
            edu_clause = f"Education: {spec.degree}, {ident['univ']}."
            rationale = "Resume matches technical stack and degree, but omits years of experience required by JD."
        elif omit_type == 1:
            exp_clause = f"Experience: {req_yrs + 1} years at {ident['company']} ({ident['city']})."
            edu_clause = "Education section omitted from submitted profile."
            rationale = "Resume matches skills and tenure, but omits formal degree required by JD."
        else:
            exp_clause = "Work Highlights: Contributed to core platform delivery (tenure durations not listed)."
            edu_clause = "Academic credentials not provided in resume excerpt."
            rationale = "Strong technical stack evidence, but both years of experience and degree are unstated."

        resume = (
            f"Candidate: {ident['name']} | Location: {ident['city']} | Ref: MI-{ident['tag']}\n"
            f"Target Role: {spec.role}\n"
            f"Technical Skills: {', '.join(spec.core_skills)}, {', '.join(spec.secondary_skills[:3])}\n"
            f"{exp_clause}\n"
            f"Key Achievement: {spec.project_verb.capitalize()} using {spec.core_skills[0]} and {spec.core_skills[1]}.\n"
            f"{edu_clause}"
            f"{_resume_padding(spec, ident, include_metrics=True)}"
        )
        jd = (
            f"{ident['company']} is hiring a {spec.role} ({spec.domain}) in {ident['city']} [Req {ident['tag']}].\n"
            f"Mandatory Requirements:\n"
            f"- Minimum {req_yrs}+ years of professional experience.\n"
            f"- {spec.degree} or equivalent technical degree.\n"
            f"- Production proficiency in {', '.join(spec.core_skills)}.\n"
            f"- Nice to have: {spec.secondary_skills[0]}, {spec.secondary_skills[1]}."
            f"{_jd_padding(spec, ident)}"
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Partially Suitable",
            "edge_case_group": "1_missing_vs_mismatch",
            "edge_case_category": "missing_info",
            "scenario_id": f"mi_partial_{i % 6}",
            "rationale": rationale,
        })

    # 15 Suitable: JD omits YoE/degree constraints and resume matches all stated requirements
    for i in range(15):
        spec = ROLE_SPECS[(i + 2) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 100 + i)
        yrs = rng.choice([2, 3, 4])
        resume = (
            f"{ident['name']} ({ident['city']}) - {spec.role} [ID: MS-{ident['tag']}]\n"
            f"Experience: {yrs} years building production {spec.domain} systems at {ident['company']}.\n"
            f"Core Stack: {', '.join(spec.core_skills)}, {', '.join(spec.secondary_skills)}.\n"
            f"Impact: {spec.project_verb.capitalize()} and mentored 2 junior teammates.\n"
            f"Education: {spec.degree}, {ident['univ']}."
            f"{_resume_padding(spec, ident)}"
        )
        jd = (
            f"Role: {spec.role} | Team: {spec.domain} | Ref: MS-{ident['tag']}\n"
            f"About the Opening: Looking for an engineer ready to ship features quickly in {ident['city']}.\n"
            f"Required Skills: {', '.join(spec.core_skills)}, plus {spec.secondary_skills[0]}.\n"
            f"Note: No specific degree or minimum years of experience cutoff listed; evaluated on hands-on capability."
            f"{_jd_padding(spec, ident)}"
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Suitable",
            "edge_case_group": "1_missing_vs_mismatch",
            "edge_case_category": "missing_info",
            "scenario_id": f"mi_suitable_{i % 5}",
            "rationale": "JD omits YoE/degree constraints; resume satisfies every stated technical requirement.",
        })

    # 10 Unsuitable: resume omits critical technical stack AND experience, listing only generic soft skills
    for i in range(10):
        spec = ROLE_SPECS[(i + 4) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 200 + i)
        resume = (
            f"Profile: {ident['name']} | {ident['city']} | ID: MU-{ident['tag']}\n"
            f"Objective: Seeking a challenging opportunity in a fast-growing company.\n"
            f"Strengths: Hardworking, quick learner, MS Office, team coordination, communication skills, "
            f"time management, presentation preparation, and event scheduling.\n"
            f"Details on technical tools, work history, and academic qualifications are not included."
        )
        jd = (
            f"Position: {spec.role} ({spec.domain}) at {ident['company']} [Job {ident['tag']}]\n"
            f"Must Have:\n"
            f"- 3+ years of hands-on work with {', '.join(spec.core_skills)}.\n"
            f"- {spec.degree}.\n"
            f"- Experience shipping scalable production workloads."
            f"{_jd_padding(spec, ident)}"
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "1_missing_vs_mismatch",
            "edge_case_category": "missing_info",
            "scenario_id": f"mi_unsuitable_{i % 4}",
            "rationale": "Resume omits all core technical skills and experience; only generic soft skills present.",
        })

    return rows


def _gen_confirmed_mismatch(rng: random.Random) -> List[Dict[str, str]]:
    """50 pairs: explicit lower experience or wrong mandatory qualification (38 Unsuitable, 12 Partially Suitable)."""
    rows: List[Dict[str, str]] = []

    licensed_roles = [
        ("Licensed Civil Structural Engineer", "PE Civil License & B.E. Civil Engineering", "B.A. in English Literature", "Content Writing & Social Media"),
        ("Clinical Pharmacist", "B.Pharm / Pharm.D with State Pharmacy Registration", "B.Com in Accounting", "Tally ERP & GST Billing"),
        ("Senior Tax & Audit Manager", "Active CPA / CA Certification & 6+ yrs audit", "B.Sc. in Hospitality Management", "Front Desk Operations"),
        ("Registered ICU Staff Nurse", "B.Sc. Nursing & Valid Nursing Council License", "BBA in Marketing", "Retail Field Sales"),
        ("Embedded Automotive Safety Engineer", "B.E. ECE/EEE & 5+ yrs ISO 26262 C/AUTOSAR", "B.F.A. in Graphic Design", "Figma & Illustrator"),
    ]

    # 20 Unsuitable: explicit large experience deficit (0-1 yr fresher vs 5-8 yrs required)
    for i in range(20):
        spec = ROLE_SPECS[i % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 300 + i)
        req_yrs = rng.choice([5, 6, 7, 8])
        cand_yrs = rng.choice(["0 years (2026 graduating fresher, 8-week summer intern)", "6 months full-time experience", "10 months internship + junior associate"])
        resume = (
            f"{ident['name']} | {ident['city']} | CM-EXP-{ident['tag']}\n"
            f"Education: {spec.degree}, {ident['univ']} (2026).\n"
            f"Experience: {cand_yrs}.\n"
            f"Skills: Academic exposure to {spec.core_skills[0]}, {spec.core_skills[1]}, basic {spec.core_skills[2]}.\n"
            f"Project: Built a capstone demo at university and documented setup steps in a coursework repository."
        )
        jd = (
            f"Senior {spec.role} - {ident['company']} ({ident['city']}) [Req CM-{ident['tag']}]\n"
            f"Requirements:\n"
            f"- Strictly {req_yrs}+ years of post-graduation production experience.\n"
            f"- Proven ownership of high-traffic {spec.domain} architecture using {', '.join(spec.core_skills)}.\n"
            f"- Experience leading system design reviews and mentoring engineers."
            f"{_jd_padding(spec, ident)}"
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "1_missing_vs_mismatch",
            "edge_case_category": "confirmed_mismatch",
            "scenario_id": f"cm_exp_gap_{i % 5}",
            "rationale": f"Confirmed experience mismatch: candidate explicitly states {cand_yrs} vs {req_yrs}+ yrs required.",
        })

    # 18 Unsuitable: explicit wrong mandatory degree / statutory license
    for i in range(18):
        role, req_qual, wrong_deg, wrong_skills = licensed_roles[i % len(licensed_roles)]
        ident = _pick_identity(rng, 350 + i)
        yrs = rng.choice([3, 4, 5])
        resume = (
            f"Candidate: {ident['name']} | {ident['city']} | CM-QUAL-{ident['tag']}\n"
            f"Education: {wrong_deg}, {ident['univ']}.\n"
            f"Experience: {yrs} years at {ident['company']} specializing in {wrong_skills}.\n"
            f"Certifications: None in regulated engineering, healthcare, or finance."
        )
        jd = (
            f"Hiring: {role} at {ident['company']} ({ident['city']}) [ID: CMQ-{ident['tag']}]\n"
            f"Mandatory Non-Negotiable Credentials:\n"
            f"- Must hold {req_qual}.\n"
            f"- Candidates without the statutory degree/license cannot be considered due to regulatory compliance."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "1_missing_vs_mismatch",
            "edge_case_category": "confirmed_mismatch",
            "scenario_id": f"cm_wrong_qual_{i % 5}",
            "rationale": f"Confirmed qualification mismatch: holds {wrong_deg}, lacks mandatory {req_qual}.",
        })

    # 12 Partially Suitable: borderline experience gap (e.g., 2.5 yrs vs 3-4 yrs) with strong skill match
    for i in range(12):
        spec = ROLE_SPECS[(i + 1) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 400 + i)
        resume = (
            f"{ident['name']} | {ident['city']} | CM-BORDER-{ident['tag']}\n"
            f"Experience: 2 years 4 months as {spec.role} at {ident['company']}.\n"
            f"Skills: {', '.join(spec.core_skills)}, {', '.join(spec.secondary_skills[:2])}.\n"
            f"Achievements: {spec.project_verb.capitalize()}.\n"
            f"Education: {spec.alt_degree}, {ident['univ']}."
            f"{_resume_padding(spec, ident)}"
        )
        jd = (
            f"{spec.role} (Mid-Level) | {ident['company']} | Ref CMB-{ident['tag']}\n"
            f"Qualifications:\n"
            f"- 3 to 4 years of professional experience in {spec.domain} preferred.\n"
            f"- Strong proficiency in {', '.join(spec.core_skills)}.\n"
            f"- {spec.degree} or related quantitative discipline."
            f"{_jd_padding(spec, ident)}"
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Partially Suitable",
            "edge_case_group": "1_missing_vs_mismatch",
            "edge_case_category": "confirmed_mismatch",
            "scenario_id": f"cm_borderline_{i % 4}",
            "rationale": "Candidate meets all technical skills but has ~2.3 yrs experience vs 3-4 yrs preferred.",
        })

    return rows


def _gen_emerging_skills(rng: random.Random) -> List[Dict[str, str]]:
    """50 pairs: unseen/emerging 2024-2026 technical stacks (20 Suitable, 16 Partially Suitable, 14 Unsuitable)."""
    stacks = [
        ("Agentic AI Engineer", ("LangGraph", "MCP (Model Context Protocol)", "PydanticAI", "Qdrant"), ("LangChain", "FAISS", "OpenAI SDK", "FastAPI"), ("WordPress", "PHP 7", "jQuery", "cPanel")),
        ("LLM Inference Engineer", ("vLLM", "TensorRT-LLM", "PyTorch 2.x", "Triton Inference Server"), ("ONNX Runtime", "HuggingFace TGI", "CUDA", "Docker"), ("Tableau", "Excel Macros", "PowerBI", "SAP GUI")),
        ("Modern Lakehouse Data Engineer", ("Polars", "DuckDB", "dbt-core", "Apache Iceberg"), ("PySpark", "Delta Lake", "SQL", "Airflow"), ("Oracle Forms", "MS Access", "VBA", "Crystal Reports")),
        ("Systems Backend Engineer (Rust)", ("Rust", "Axum", "Tokio", "OpenTelemetry"), ("Go", "gRPC", "PostgreSQL", "Prometheus"), ("Manual QA", "JIRA", "TestRail", "Confluence")),
        ("Full-Stack Edge Web Engineer", ("Svelte 5", "Bun", "Astro", "TypeScript"), ("React 18", "Node.js", "Vite", "Tailwind CSS"), ("COBOL", "JCL", "DB2 Mainframe", "CICS")),
        ("Post-Training & Eval Engineer", ("DSPy", "LoRA / QLoRA", "DPO", "Eval Harnesses"), ("PyTorch", "HuggingFace TRL", "Weights & Biases", "Python"), ("Cisco CCNA", "Active Directory", "Firewall Rules", "VPN")),
    ]
    rows: List[Dict[str, str]] = []

    # 20 Suitable
    for i in range(20):
        role, core, adj, _ = stacks[i % len(stacks)]
        ident = _pick_identity(rng, 500 + i)
        yrs = rng.choice([2, 3, 4])
        resume = (
            f"{ident['name']} | {ident['city']} | ES-S-{ident['tag']}\n"
            f"Summary: {role} with {yrs} years building production systems.\n"
            f"Emerging Tech Stack: {', '.join(core)}, {adj[0]}, {adj[3]}.\n"
            f"Highlights: Deployed {core[0]} + {core[1]} pipelines in production at {ident['company']}, cutting p95 latency by 38%.\n"
            f"Engineering Practice: Maintained CI/CD evaluation suites, container deployments, and observability telemetry at {ident['prev_company']}.\n"
            f"Education: B.Tech CS, {ident['univ']}."
        )
        jd = (
            f"Opening: {role} at {ident['company']} ({ident['city']}) [ES-{ident['tag']}]\n"
            f"Requirements:\n"
            f"- {yrs - 1}+ years hands-on engineering experience.\n"
            f"- Deep familiarity with {', '.join(core)}.\n"
            f"- Bonus: {adj[0]} or {adj[3]}.\n"
            f"Role Scope: Collaborate across architecture, benchmarking, and production rollouts in a fast-moving product engineering team."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Suitable",
            "edge_case_group": "2_emerging_and_cross_domain",
            "edge_case_category": "emerging_skills",
            "scenario_id": f"es_suit_{i % 6}",
            "rationale": f"Candidate has direct production experience with emerging stack: {', '.join(core)}.",
        })

    # 16 Partially Suitable: adjacent modern tools rather than exact emerging frameworks
    for i in range(16):
        role, core, adj, _ = stacks[i % len(stacks)]
        ident = _pick_identity(rng, 550 + i)
        yrs = rng.choice([2, 3])
        resume = (
            f"{ident['name']} | {ident['city']} | ES-P-{ident['tag']}\n"
            f"Experience: {yrs} years as Software/ML Engineer at {ident['company']}.\n"
            f"Tech Stack: {', '.join(adj)}, Python, Linux.\n"
            f"Projects: Built production workflows with {adj[0]} and {adj[1]}; no direct exposure yet to {core[0]} or {core[1]}.\n"
            f"Education: B.E. Information Science, {ident['univ']}."
        )
        jd = (
            f"Hiring {role} | {ident['company']} | Ref ESP-{ident['tag']}\n"
            f"Must Have:\n"
            f"- 2+ years software engineering experience.\n"
            f"- Direct experience with {', '.join(core)}.\n"
            f"- Strong fundamentals for fast onboarding onto modern tooling."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Partially Suitable",
            "edge_case_group": "2_emerging_and_cross_domain",
            "edge_case_category": "emerging_skills",
            "scenario_id": f"es_part_{i % 6}",
            "rationale": f"Adjacent modern stack ({', '.join(adj)}) transfers well, though missing exact emerging tools ({core[0]}, {core[1]}).",
        })

    # 14 Unsuitable: completely legacy / unrelated stack despite modern title confusion
    for i in range(14):
        role, core, _, legacy = stacks[i % len(stacks)]
        ident = _pick_identity(rng, 600 + i)
        resume = (
            f"{ident['name']} | {ident['city']} | ES-U-{ident['tag']}\n"
            f"Experience: 5 years IT operations & legacy support at {ident['company']}.\n"
            f"Skills: {', '.join(legacy)}.\n"
            f"Summary: Familiar with AI terminology from tech blogs, zero coding or modern ML/cloud deployment experience."
        )
        jd = (
            f"Role: {role} at {ident['company']} [ESU-{ident['tag']}]\n"
            f"Required Skills: Production expertise in {', '.join(core)}.\n"
            f"Candidate will architect and benchmark low-level pipelines from day one."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "2_emerging_and_cross_domain",
            "edge_case_category": "emerging_skills",
            "scenario_id": f"es_unsuit_{i % 6}",
            "rationale": f"Legacy/unrelated stack ({', '.join(legacy)}) does not meet emerging stack requirements ({', '.join(core)}).",
        })

    return rows


def _gen_cross_domain(rng: random.Random) -> List[Dict[str, str]]:
    """50 pairs: cross-domain hybrid roles and transitions (18 Suitable, 18 Partially Suitable, 14 Unsuitable)."""
    hybrids = [
        ("Bioinformatics Data Engineer", "Python, Nextflow, Snakemake, WGS/RNA-seq, AWS Batch", "Python, Airflow, PostgreSQL, AWS Glue (E-Commerce)", "Warehouse Floor Supervisor, Forklift Logistics, SAP Inventory"),
        ("LegalTech NLP Engineer", "Python, HuggingFace, Contract NER, Legal Clause Retrieval, PII Redaction", "Python, PyTorch, Document OCR, ElasticSearch (InsurTech)", "Paralegal Court Filing, Notary Services, MS Word"),
        ("Healthcare Clinical AI Scientist", "Python, HL7/FHIR, Survival Analysis, HIPAA Compliance, Scikit-learn", "Python, XGBoost, Time-Series Forecasting, SQL (Retail Demand)", "Hospital Front-Desk Reception, Insurance Claim Phone Desk"),
        ("FinTech Credit Risk Modeler", "Python, SQL, Scorecard WoE/IV, Basel Regulatory Stress Testing, LightGBM", "Python, SQL, Fraud Anomaly Detection, LightGBM (Payments)", "Branch Teller Cash Handling, KYC Paper Verification"),
        ("Robotics Edge Perception Engineer", "C++, ROS2, TensorRT, OpenCV, LiDAR Sensor Fusion", "C++, Embedded Linux, MQTT, OpenCV (Industrial IoT)", "Mechanical AutoCAD Drafting, CNC Lathe Maintenance"),
        ("CampusEd Technical Product Manager", "SQL, User Research, ATS/Campus Placement Workflows, PRD Writing, A/B Testing", "SQL, Funnel Analytics, SaaS Onboarding, Jira (HRTech)", "University Sports Coach, Event Logistics Coordinator"),
    ]
    rows: List[Dict[str, str]] = []

    # 18 Suitable: true dual-domain match
    for i in range(18):
        role, dual_skills, _, _ = hybrids[i % len(hybrids)]
        ident = _pick_identity(rng, 700 + i)
        yrs = rng.choice([2, 3, 4])
        resume = (
            f"{ident['name']} | {ident['city']} | CD-S-{ident['tag']}\n"
            f"Experience: {yrs} years at {ident['company']} working directly on {role} deliverables.\n"
            f"Core Competencies: {dual_skills}.\n"
            f"Education: Interdisciplinary M.Tech / B.Tech, {ident['univ']}."
        )
        jd = (
            f"{role} | {ident['company']} ({ident['city']}) [CDS-{ident['tag']}]\n"
            f"Looking for a cross-functional specialist with {yrs - 1}+ years combining domain and engineering skills:\n"
            f"Required: {dual_skills}."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Suitable",
            "edge_case_group": "2_emerging_and_cross_domain",
            "edge_case_category": "cross_domain",
            "scenario_id": f"cd_suit_{i % 6}",
            "rationale": f"Candidate holds both technical and domain-specific skills required for {role}.",
        })

    # 18 Partially Suitable: strong transferable technical core, missing target domain compliance/context
    for i in range(18):
        role, dual_skills, adj_domain, _ = hybrids[i % len(hybrids)]
        ident = _pick_identity(rng, 750 + i)
        yrs = rng.choice([3, 4])
        resume = (
            f"{ident['name']} | {ident['city']} | CD-P-{ident['tag']}\n"
            f"Experience: {yrs} years at {ident['company']}.\n"
            f"Skills & Background: {adj_domain}.\n"
            f"Note: Strong engineering foundation, transitioning into new industry vertical.\n"
            f"Education: B.Tech, {ident['univ']}."
        )
        jd = (
            f"Role: {role} | {ident['company']} [CDP-{ident['tag']}]\n"
            f"Required: {dual_skills}.\n"
            f"Candidates with strong transferable engineering skills from adjacent regulated/data domains will be ramped up."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Partially Suitable",
            "edge_case_group": "2_emerging_and_cross_domain",
            "edge_case_category": "cross_domain",
            "scenario_id": f"cd_part_{i % 6}",
            "rationale": "Strong transferable engineering stack from adjacent domain, lacks target domain specifics.",
        })

    # 14 Unsuitable: superficial domain association, lacks technical capability entirely
    for i in range(14):
        role, dual_skills, _, non_tech = hybrids[i % len(hybrids)]
        ident = _pick_identity(rng, 800 + i)
        resume = (
            f"{ident['name']} | {ident['city']} | CD-U-{ident['tag']}\n"
            f"Experience: 4 years at {ident['company']}.\n"
            f"Skills: {non_tech}.\n"
            f"Summary: Seeking to pivot into {role} without prior programming, modeling, or engineering background."
        )
        jd = (
            f"Hiring: {role} | {ident['company']} [CDU-{ident['tag']}]\n"
            f"Must Have: Production engineering experience in {dual_skills}."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "2_emerging_and_cross_domain",
            "edge_case_category": "cross_domain",
            "scenario_id": f"cd_unsuit_{i % 6}",
            "rationale": f"Superficial domain link ({non_tech}) without required engineering/modeling foundation.",
        })

    return rows


def _gen_short_noisy(rng: random.Random) -> List[Dict[str, str]]:
    """50 pairs: short/noisy resumes with PDF glitches, typos, shorthand (18 Suitable, 18 Partially Suitable, 14 Unsuitable)."""
    rows: List[Dict[str, str]] = []
    typo_map = {
        "Python": "Pythn",
        "Kubernetes": "Kubernetis",
        "PostgreSQL": "Postgress",
        "TypeScript": "Typscript",
        "Playwright": "Playrite",
        "Airflow": "Airflw",
    }

    def noisify(skill: str) -> str:
        return typo_map.get(skill, skill)

    # 18 Suitable: noisy/terse formatting yet every core requirement is clearly present
    for i in range(18):
        spec = ROLE_SPECS[i % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 900 + i)
        yrs = rng.choice([2, 3, 4])
        noisy_skills = ",".join(noisify(s) for s in spec.core_skills)
        resume = (
            f"===RESUME[{ident['tag']}]==={ident['name']}|{ident['city']}|"
            f"{spec.role.replace(' ', '')}|exp:{yrs}y@{ident['company']}|"
            f"skills:{noisy_skills},{spec.secondary_skills[0]}|"
            f"edu:{spec.degree.replace(' ', '')}({ident['univ']})|"
            f"proj:{spec.project_verb}"
        )
        jd = (
            f"Role: {spec.role} ({spec.domain}) - {ident['company']} [{ident['city']}]\n"
            f"Need {yrs - 1}+ yrs exp, {spec.degree}, hands-on {', '.join(spec.core_skills)}."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Suitable",
            "edge_case_group": "3_short_noisy_and_overqualified",
            "edge_case_category": "short_noisy",
            "scenario_id": f"sn_suit_{i % 6}",
            "rationale": "Terse/noisy PDF-style formatting with minor typos, but satisfies all skills, tenure, and degree.",
        })

    # 18 Partially Suitable: very terse shorthand, matches partial stack or ambiguous duration
    for i in range(18):
        spec = ROLE_SPECS[(i + 2) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 950 + i)
        resume = (
            f"{ident['name']} [{ident['city']}] - quick bio ({ident['tag']}): "
            f"worked w/ {noisify(spec.core_skills[0])} & {noisify(spec.core_skills[1])}, "
            f"some {spec.secondary_skills[0]}. freelance + startup gigs. BTech grad."
        )
        jd = (
            f"{spec.role} | {ident['company']} | {ident['city']} [SNP-{ident['tag']}]\n"
            f"Requirements: 2+ yrs full-time, {', '.join(spec.core_skills)}, CI/CD & automated testing."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Partially Suitable",
            "edge_case_group": "3_short_noisy_and_overqualified",
            "edge_case_category": "short_noisy",
            "scenario_id": f"sn_part_{i % 6}",
            "rationale": "Terse bio confirms 2 core skills and degree, but lacks remaining stack and clear tenure.",
        })

    # 14 Unsuitable: terse/noisy AND completely different role/skills
    for i in range(14):
        spec = ROLE_SPECS[(i + 3) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 1000 + i)
        resume = (
            f"---CV_DRAFT_{ident['tag']}--- {ident['name']} | {ident['city']} | "
            f"exp:1y telesales & data entry | tools:MS Excel,CRM,WhatsApp Business | B.A. Arts"
        )
        jd = (
            f"Urgent Hiring: {spec.role} ({spec.domain}) at {ident['company']} [SNU-{ident['tag']}]\n"
            f"Must have 2+ yrs {', '.join(spec.core_skills)} and {spec.degree}."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "3_short_noisy_and_overqualified",
            "edge_case_category": "short_noisy",
            "scenario_id": f"sn_unsuit_{i % 6}",
            "rationale": "Short noisy resume shows completely unrelated telesales/Excel background.",
        })

    return rows


def _gen_overqualified(rng: random.Random) -> List[Dict[str, str]]:
    """50 pairs: overqualified senior/exec/PhD candidates applying to junior/intern roles
    (25 Partially Suitable, 15 Unsuitable, 10 Suitable)."""
    rows: List[Dict[str, str]] = []

    # 25 Partially Suitable: 8-13 yr Staff/Principal IC applying to Junior/Campus Intern role (retention/level mismatch)
    for i in range(25):
        spec = ROLE_SPECS[i % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 1100 + i)
        yrs = rng.choice([8, 9, 10, 12, 13])
        resume = (
            f"{ident['name']} | Principal / Staff {spec.role} | {ident['city']} [OQ-P-{ident['tag']}]\n"
            f"Experience: {yrs} years leading global architecture at {ident['company']} and Fortune 500 enterprises.\n"
            f"Technical Depth: Expert in {', '.join(spec.core_skills)}, {', '.join(spec.secondary_skills)}, distributed systems, org-wide RFCs.\n"
            f"Education: M.Tech / PhD in Computer Science, {ident['univ']}."
            f"{_resume_padding(spec, ident)}"
        )
        jd = (
            f"Campus / Junior {spec.role} (0-1 Years) | {ident['company']} ({ident['city']}) [OQP-{ident['tag']}]\n"
            f"Target Profile: Recent graduates or early-career developers (0-1 yrs) learning {', '.join(spec.core_skills[:3])}.\n"
            f"Compensation Band: Entry-level campus stipend / junior pay grade."
            f"{_jd_padding(spec, ident)}"
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Partially Suitable",
            "edge_case_group": "3_short_noisy_and_overqualified",
            "edge_case_category": "overqualified",
            "scenario_id": f"oq_part_{i % 6}",
            "rationale": f"Exceeds all technical skills ({yrs} yrs Staff/Principal), but severe seniority/level/pay-band mismatch for 0-1 yr role.",
        })

    # 15 Unsuitable: 16-20 yr VP/Executive with purely strategic/P&L management applying to entry-level hands-on coding/testing
    for i in range(15):
        spec = ROLE_SPECS[(i + 1) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 1150 + i)
        yrs = rng.choice([16, 18, 20])
        resume = (
            f"{ident['name']} | VP of Engineering & Delivery | {ident['city']} [OQ-U-{ident['tag']}]\n"
            f"Experience: {yrs} years in executive P&L ownership, board reporting, M&A integration, and managing 180+ staff at {ident['company']}.\n"
            f"Note: Has not written production code or run automated tests in over 12 years; focused exclusively on executive leadership.\n"
            f"Education: Executive MBA + B.E., {ident['univ']}."
        )
        jd = (
            f"Junior Hands-On {spec.role} (Entry Level, 0-2 yrs) | {ident['company']} [OQU-{ident['tag']}]\n"
            f"Day-to-Day: 100% individual contributor coding, bug triage, unit tests in {', '.join(spec.core_skills[:3])}.\n"
            f"No people management or strategic leadership duties."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Unsuitable",
            "edge_case_group": "3_short_noisy_and_overqualified",
            "edge_case_category": "overqualified",
            "scenario_id": f"oq_unsuit_{i % 5}",
            "rationale": "16-20 yr executive with zero recent hands-on IC coding applying to 100% hands-on junior IC role.",
        })

    # 10 Suitable: Senior IC explicitly relocating/downshifting and JD explicitly welcomes experienced ICs
    for i in range(10):
        spec = ROLE_SPECS[(i + 2) % len(ROLE_SPECS)]
        ident = _pick_identity(rng, 1200 + i)
        yrs = rng.choice([6, 7])
        resume = (
            f"{ident['name']} | Senior {spec.role} | {ident['city']} [OQ-S-{ident['tag']}]\n"
            f"Experience: {yrs} years hands-on IC engineering at {ident['company']}.\n"
            f"Stack: {', '.join(spec.core_skills)}, {', '.join(spec.secondary_skills[:2])}.\n"
            f"Career Note: Deliberately seeking an IC-only mid-level role after relocating to {ident['city']}; active daily coder."
        )
        jd = (
            f"{spec.role} (2+ yrs; Senior ICs Welcome) | {ident['company']} ({ident['city']}) [OQS-{ident['tag']}]\n"
            f"Requirements: Strong hands-on coding in {', '.join(spec.core_skills)}.\n"
            f"Open to experienced engineers seeking a low-meeting individual contributor track."
        )
        rows.append({
            "resume_text": resume,
            "job_description_text": jd,
            "label": "Suitable",
            "edge_case_group": "3_short_noisy_and_overqualified",
            "edge_case_category": "overqualified",
            "scenario_id": f"oq_suit_{i % 4}",
            "rationale": "Experienced IC explicitly seeking IC track; JD welcomes senior ICs with matching stack.",
        })

    return rows


def generate_synthetic_edge_cases(seed: int = SEED) -> pd.DataFrame:
    """Generate 300 controlled synthetic edge-case pairs with deterministic train/test split assignment."""
    rng = random.Random(seed)
    all_rows: List[Dict[str, str]] = []
    all_rows.extend(_gen_missing_info(rng))
    all_rows.extend(_gen_confirmed_mismatch(rng))
    all_rows.extend(_gen_emerging_skills(rng))
    all_rows.extend(_gen_cross_domain(rng))
    all_rows.extend(_gen_short_noisy(rng))
    all_rows.extend(_gen_overqualified(rng))

    df = pd.DataFrame(all_rows)

    # Assign scenario-grouped split (~70% train / ~30% test) stratified by (edge_case_category, label)
    # so no scenario_id, resume, or JD leaks, while every present (category, label) bucket is tested.
    test_scenarios = set()
    for (_cat, _lbl), sub_df in df.groupby(["edge_case_category", "label"]):
        sub_scenarios = sorted(sub_df["scenario_id"].unique())
        if len(sub_scenarios) >= 2:
            n_test = max(1, round(len(sub_scenarios) * 0.30))
            test_scenarios.update(rng.sample(sub_scenarios, n_test))

    df["split"] = df["scenario_id"].apply(lambda s: "test" if s in test_scenarios else "train")

    # Sanity assertions: zero duplicates, zero overlap between train and test
    assert len(df) == 300, f"Expected 300 synthetic rows, got {len(df)}"
    assert df["resume_text"].nunique() == 300, "Synthetic resumes must all be unique"
    assert df["job_description_text"].nunique() == 300, "Synthetic JDs must all be unique"
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    assert set(tr["resume_text"]).isdisjoint(set(te["resume_text"]))
    assert set(tr["job_description_text"]).isdisjoint(set(te["job_description_text"]))
    assert set(tr["scenario_id"]).isdisjoint(set(te["scenario_id"]))

    return df


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_edge_cases.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_syn = generate_synthetic_edge_cases(SEED)
    df_syn.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved {len(df_syn)} synthetic edge-case pairs to {out_path}")
    print(df_syn.groupby(["edge_case_category", "label"]).size().unstack(fill_value=0))
    print("\nSplit counts:\n", df_syn["split"].value_counts())
