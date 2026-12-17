import copy
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator
from urllib.parse import urlsplit, urlunsplit

from app_logging import LOGGER_NAMESPACE, safe_url_for_log
from dotenv import load_dotenv
from google import genai
from groq import AsyncGroq, Groq

logger = logging.getLogger(f"{LOGGER_NAMESPACE}.{__name__}")

load_dotenv()

START_URL = "https://www.gatech.edu/"
FILE_WRITE_LOCK = threading.Lock()


@contextmanager
def timed_stage(
    session: "ResearchSession | None", stage: str
) -> Generator[None, None, None]:
    """Record elapsed time for a named stage on the active research session."""
    if session is None:
        yield
        return

    started_at = time.perf_counter()
    try:
        yield
    finally:
        session.record_stage_timing(stage, time.perf_counter() - started_at)


@contextmanager
def trace_event(
    session: "ResearchSession | None",
    event_type: str,
    **details,
) -> Generator[dict, None, None]:
    """Capture a bounded event with elapsed time and error outcome metadata."""
    event = {
        "event_type": event_type,
        "started_at": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    started_at = time.perf_counter()
    try:
        yield event
    except Exception as exc:
        event["outcome"] = "error"
        event["error_type"] = type(exc).__name__
        error_code = getattr(exc, "code", None)
        if error_code is None:
            error_code = getattr(exc, "status_code", None)
        if isinstance(error_code, (str, int, float)):
            event["error_code"] = error_code
        raise
    else:
        event.setdefault("outcome", "success")
    finally:
        event["duration_seconds"] = time.perf_counter() - started_at
        if session is not None:
            session.record_trace_event(event)


class GroqKeyManager:
    """Manages a pool of Groq API keys with thread-safe round-robin rotation and automatic failover on rate limits."""

    def __init__(self):
        self._lock = threading.Lock()
        candidate_vars = [
            "GROQ_API_KEY",
            "GROQ_API_KEY2",
            "GROQ_API_KEY_ICLONE",
            "GROQ_API_KEY_HUB",
            "GROQ_API_KEY_DAGNE",
        ]
        self.keys = []
        for var in candidate_vars:
            val = os.environ.get(var)
            if val and val.strip() and val.strip() not in self.keys:
                self.keys.append(val.strip())
        for k, v in os.environ.items():
            if (
                k.startswith("GROQ_API_KEY")
                and v
                and v.strip()
                and v.strip() not in self.keys
            ):
                self.keys.append(v.strip())
        self.current_idx = 0
        if not self.keys:
            logger.warning("No Groq API keys found in the environment.")
        else:
            logger.info("Initialized Groq key pool with %d key(s).", len(self.keys))

    # Returns a Groq client initialized with the currently active API key.
    def get_client(self) -> Groq:
        with self._lock:
            if not self.keys:
                return Groq(api_key="missing")
            return Groq(api_key=self.keys[self.current_idx])

    # Returns an AsyncGroq client pinned to a worker's offset in the key pool with max_retries=0 for fast rotation.
    def get_async_client(self, worker_index: int = 0) -> AsyncGroq:
        with self._lock:
            if not self.keys:
                return AsyncGroq(api_key="missing", max_retries=0)
            idx = (self.current_idx + worker_index) % len(self.keys)
            return AsyncGroq(api_key=self.keys[idx], max_retries=0)

    # Advances to the next API key in the pool in a thread-safe manner and returns a new client.
    def rotate_to_next_key(self) -> Groq:
        with self._lock:
            if not self.keys:
                return Groq(api_key="missing")
            old_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self.keys)
            logger.debug(
                "Rotated active Groq key index from %d to %d (pool size=%d).",
                old_idx,
                self.current_idx,
                len(self.keys),
            )
            return Groq(api_key=self.keys[self.current_idx])

    # Advances to the next API key in the pool in a thread-safe manner and returns a new AsyncGroq client with max_retries=0.
    def rotate_to_next_async_key(self) -> AsyncGroq:
        with self._lock:
            if not self.keys:
                return AsyncGroq(api_key="missing", max_retries=0)
            old_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self.keys)
            logger.debug(
                "Rotated active AsyncGroq key index from %d to %d (pool size=%d).",
                old_idx,
                self.current_idx,
                len(self.keys),
            )
            return AsyncGroq(api_key=self.keys[self.current_idx], max_retries=0)


groq_manager = GroqKeyManager()
client = groq_manager.get_client()
gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


UNIVERSITY_NOTE_FIELDS = [
    "organization",
    "eligible_countries",
    "notable_accolades",
    "education_levels",
    "fields",
    "minimum_gpa",
    "max_age",
    "age_restrictions",
    "university_deadlines",
    "required_documents",
    "application_url",
    "application_process",
    "essays_required",
    "number_of_recommendation_letters_required",
    "recommendation_letter_types",
    "financial_aid_policy",
    "tuition_waiver_threshold",
    "accepted_application_platform",
    "application_fee",
    "country_located",
    "campus_locations",
    "university_type",
    "minimum_standardized_test_scores",
    "school_year_starting_date",
    "funding_type",
    "annual_tuition_coverage_cost",
    "program_delivery_mode",
    "need_blind",
    "sat_required",
    "english_proficiency_required",
    "accepted_english_proficiency_tests",
]

NOTE_FIELDS = UNIVERSITY_NOTE_FIELDS  # legacy alias

UNIVERSITY_TARGET_FIELDS = [
    {
        "target": "organization",
        "discription": (
            "The primary institution, foundation, or university offering the opportunity to international students. Identifies the governing entity responsible for administering admissions, evaluating foreign credentials, and granting international admission and funding decisions."
        ),
        "status": "unknown",
    },
    {
        "target": "eligible_countries",
        "discription": (
            "The designated nationalities, non-citizen statuses, or geographic regions eligible to apply as international students. Clarifies whether all foreign countries are eligible, regional restrictions, and whether undocumented, DACA, or refugee students are eligible or classified alongside international applicants."
        ),
        "status": "unknown",
    },
    {
        "target": "notable_accolades",
        "discription": (
            "A record of key awards, prestige markers, global institutional rankings (e.g. QS, THE, US News Global), or recognized distinctions of the university relevant to international students evaluating the institution."
        ),
        "status": "unknown",
    },
    {
        "target": "education_levels",
        "discription": (
            "The specific academic tiers open to international applicants, such as undergraduate (first-year / transfer), master's, or doctoral studies. Ensures foreign applicants match the required stage of their educational trajectory."
        ),
        "status": "unknown",
    },
    {
        "target": "fields",
        "discription": (
            "The qualifying academic disciplines, majors, or degree programs open to international students. Clarifies whether international students can enroll in all majors or if certain specialized or restricted fields (e.g. clinical medicine, military/security programs, or state-restricted tracks) are excluded."
        ),
        "status": "unknown",
    },
    {
        "target": "minimum_gpa",
        "discription": (
            "The lowest acceptable grade point average (GPA) or equivalent international secondary school credential standard required for international applicants (e.g. US 4.0 scale conversion, British A-Levels, IB Diploma, French Baccalaureate, Indian CBSE/ICSE, etc.)."
        ),
        "status": "unknown",
    },
    {
        "target": "university_deadlines",
        "discription": (
            "Application and financial aid cut-off dates specifically applicable to international students, including Early Decision (ED / ED II), Early Action (EA / EA II), Regular Decision (RD), and financial aid deadlines (FD). Highlight earlier priority deadlines mandated for international students to allow sufficient time for visa and I-20 processing."
        ),
        "status": "unknown",
    },
    {
        "target": "required_documents",
        "discription": (
            "The complete inventory of verification records required specifically from international applicants, including official foreign transcripts with certified English translations, credential evaluations (e.g. WES, ECE), passport copy, International Student Financial Aid Application (ISFAA) or CSS Profile, Certificate of Finances (COF), bank statements/proof of funding for I-20 visa issuance, counselor/teacher recommendations, and essays."
        ),
        "status": "unknown",
    },
    {
        "target": "application_url",
        "discription": (
            "The official direct web portal or admissions page designated for international applicants to initiate, complete, and submit their application for admission."
        ),
        "status": "unknown",
    },
    {
        "target": "application_process",
        "discription": (
            "The sequential operational stages for international applicants, from initial account creation and foreign credential submission to English language proficiency verification, financial aid declaration, virtual interviews (e.g. InitialView/Vericant), decision notification, and I-20/F-1 visa document processing."
        ),
        "status": "unknown",
    },
    {
        "target": "number_of_recommendation_letters_required",
        "discription": (
            "The exact quantity of professional or academic letters of recommendation mandated for an international applicant's file, defining how many evaluations from teachers, headmasters, or counselors must be submitted."
        ),
        "status": "unknown",
    },
    {
        "target": "essays_required",
        "discription": (
            "The required application essays, personal statements, and university-specific supplemental essay prompts for international applicants, including prompt topics, word/character limits, and any international-specific essays (e.g. cultural perspective, global background, or educational context statements)."
        ),
        "status": "unknown",
    },
    {
        "target": "financial_aid_policy",
        "discription": (
            "The institutional financial aid policy specifically governing international (non-US citizen/non-permanent resident) students. Crucially details whether the university offers need-based financial aid to international students, whether it meets 100% of demonstrated financial need for admitted internationals, whether aid packages consist of grants vs loans, and required forms (CSS Profile or ISFAA; note that US federal FAFSA is not available to international students)."
        ),
        "status": "unknown",
    },
    {
        "target": "tuition_waiver_threshold",
        "discription": (
            "The financial, income, or merit criteria for international students to qualify for full or partial tuition remission, out-of-state/international tuition exemptions, or full-ride international scholarships."
        ),
        "status": "unknown",
    },
    {
        "target": "accepted_application_platform",
        "discription": (
            "The centralized third-party platforms or proprietary portals accepted for international applications, such as the Common Application, Coalition on Scoir, or direct international university portals."
        ),
        "status": "unknown",
    },
    {
        "target": "application_fee",
        "discription": (
            "The non-refundable application fee charged to international applicants (noting any differential from domestic fees) and whether institutional fee waivers are available and accepted for international students."
        ),
        "status": "unknown",
    },
    {
        "target": "country_located",
        "discription": (
            "The host country where the university or institution is physically located (e.g., United States), where the international student will travel and study on a student visa."
        ),
        "status": "unknown",
    },
    {
        "target": "campus_locations",
        "discription": (
            "The physical locations of the university's campuses where international students study and are eligible for on-campus housing and international student visa sponsorship."
        ),
        "status": "unknown",
    },
    {
        "target": "university_type",
        "discription": (
            "The official classification of the institution (e.g. public state university, private nonprofit research university, liberal arts college) and how this classification affects international student tuition rates and financial aid availability."
        ),
        "status": "unknown",
    },
    {
        "target": "minimum_standardized_test_scores",
        "discription": (
            "The minimum or competitive standardized test scores (SAT or ACT) for international applicants, including section scores, whether testing is required, optional, or test-blind for international students, and any score requirements for merit scholarships."
        ),
        "status": "unknown",
    },
    {
        "target": "funding_type",
        "discription": (
            "The categories of funding accessible specifically to international students, such as institutional need-based grants, international merit scholarships, tuition discounts, or athletic/departmental awards (excluding US federal aid)."
        ),
        "status": "unknown",
    },
    {
        "target": "annual_tuition_coverage_cost",
        "discription": (
            "The annual monetary amount or percentage of non-resident/international tuition covered by institutional funding or scholarships for international students. Include currency and distinguish full tuition coverage from partial support."
        ),
        "status": "unknown",
    },
    {
        "target": "recommendation_letter_types",
        "discription": (
            "The required or accepted types of recommendation letters for international students, such as academic subject teachers, school counselors, headmasters, or certified translated references."
        ),
        "status": "unknown",
    },
    {
        "target": "need_blind",
        "discription": (
            "Whether the institution practices need-blind admissions SPECIFICALLY FOR INTERNATIONAL STUDENTS (non-US citizens/non-permanent residents), meaning an international applicant's financial need is not considered during admission decisions. Crucial: Most universities that are need-blind for domestic students are NEED-AWARE for international students; record True ONLY if the policy explicitly covers international applicants."
        ),
        "status": "unknown",
    },
    {
        "target": "sat_required",
        "discription": (
            "Whether SAT (or ACT) scores are mandatory specifically for international applicants. Record True if required for internationals, False if test-optional/test-blind for internationals, or null if unspecified. Note any international exemptions (e.g. waived for IB/A-Level curriculum or conditionally required if English proficiency benchmarks are not met)."
        ),
        "status": "unknown",
    },
    {
        "target": "english_proficiency_required",
        "discription": (
            "Whether proof of English language proficiency is required for international applicants whose native language or language of instruction is not English. Account for specific exemption criteria (e.g. 3+ years at an English-speaking secondary school, IB English scores, or SAT ERW 650+)."
        ),
        "status": "unknown",
    },
    {
        "target": "accepted_english_proficiency_tests",
        "discription": (
            "The English proficiency examinations accepted from international applicants (e.g. TOEFL iBT, IELTS Academic, Duolingo English Test - DET, Cambridge English C1/C2, PTE Academic) along with any minimum total or sub-score requirements (e.g. TOEFL 100, IELTS 7.5, Duolingo 120)."
        ),
        "status": "unknown",
    },
    {
        "target": "age_restrictions",
        "discription": (
            "Any minimum or maximum age rules or exceptions for international applicants."
        ),
        "status": "unknown",
    },
    {
        "target": "program_delivery_mode",
        "discription": (
            "Whether degree programs are delivered in-person on campus, hybrid, or online (and visa implications)."
        ),
        "status": "unknown",
    },
]

target_manager = UNIVERSITY_TARGET_FIELDS  # legacy alias

SCHOLARSHIP_TARGET_FIELDS = [
    {"target": "name", "discription": "Official name/title of the scholarship or fellowship.", "status": "unknown"},
    {"target": "description", "discription": "Concise summary of what the scholarship offers and who it is for.", "status": "unknown"},
    {"target": "overview", "discription": "Detailed overview/background of the scholarship program and goals.", "status": "unknown"},
    {"target": "provider_name", "discription": "Organization, foundation, government, or university sponsoring the scholarship.", "status": "unknown"},
    {"target": "provider_type", "discription": "Category of sponsor (e.g. government, university, foundation, corporate, NGO).", "status": "unknown"},
    {"target": "provider_country", "discription": "Country where the scholarship provider/sponsor is based.", "status": "unknown"},
    {"target": "provider_website", "discription": "Official website URL of the scholarship provider.", "status": "unknown"},
    {"target": "scholarship_types", "discription": "Types of scholarship (e.g. merit-based, need-based, research, athletic, country-specific).", "status": "unknown"},
    {"target": "study_levels", "discription": "Eligible degree levels (e.g. undergraduate, master's, PhD, postdoc).", "status": "unknown"},
    {"target": "study_modes", "discription": "Eligible study modes (e.g. full-time, part-time, on-campus, online).", "status": "unknown"},
    {"target": "fields_of_study", "discription": "Eligible academic fields, majors, or disciplines.", "status": "unknown"},
    {"target": "eligible_countries", "discription": "Countries/nationalities eligible to apply.", "status": "unknown"},
    {"target": "excluded_countries", "discription": "Countries/nationalities explicitly excluded from applying.", "status": "unknown"},
    {"target": "nationality_restrictions", "discription": "Any specific citizenship, residency, or nationality restrictions.", "status": "unknown"},
    {"target": "international_students_eligible", "discription": "Boolean: true if international students are eligible, false otherwise.", "status": "unknown"},
    {"target": "destination_countries", "discription": "Host country or countries where the award can be used for study.", "status": "unknown"},
    {"target": "minimum_gpa", "discription": "Minimum numeric GPA required (e.g. 3.5).", "status": "unknown"},
    {"target": "gpa_scale", "discription": "GPA scale used for minimum_gpa (e.g. 4.0, 5.0, 100).", "status": "unknown"},
    {"target": "minimum_age", "discription": "Minimum age in years (integer).", "status": "unknown"},
    {"target": "maximum_age", "discription": "Maximum age in years (integer).", "status": "unknown"},
    {"target": "academic_requirements", "discription": "Academic prerequisites (prior degree, class rank, transcripts, research proposal).", "status": "unknown"},
    {"target": "language_requirements", "discription": "Language proficiency requirements (TOEFL, IELTS, or host language).", "status": "unknown"},
    {"target": "work_experience_required", "discription": "Boolean: true if prior work experience is required, false otherwise.", "status": "unknown"},
    {"target": "other_requirements", "discription": "Any other eligibility requirements (leadership, community service, return-home obligation).", "status": "unknown"},
    {"target": "funding_type", "discription": "Funding category (e.g. full funding, partial funding, tuition waiver, stipend).", "status": "unknown"},
    {"target": "tuition_coverage", "discription": "Description of how tuition fees are covered.", "status": "unknown"},
    {"target": "tuition_percentage", "discription": "Numeric percentage of tuition covered (e.g. 100, 50).", "status": "unknown"},
    {"target": "living_allowance_amount", "discription": "Numeric stipend/living allowance amount.", "status": "unknown"},
    {"target": "living_allowance_currency", "discription": "Currency code for living allowance (e.g. USD, EUR, GBP).", "status": "unknown"},
    {"target": "living_allowance_frequency", "discription": "Frequency of living allowance (e.g. monthly, annually, one-time).", "status": "unknown"},
    {"target": "accommodation_covered", "discription": "Boolean: true if housing/accommodation is covered.", "status": "unknown"},
    {"target": "health_insurance_covered", "discription": "Boolean: true if health insurance is covered.", "status": "unknown"},
    {"target": "travel_allowance_covered", "discription": "Boolean: true if airfare/travel allowance is covered.", "status": "unknown"},
    {"target": "visa_costs_covered", "discription": "Boolean: true if visa fees are covered.", "status": "unknown"},
    {"target": "other_benefits", "discription": "Additional benefits (book allowance, conference travel, mentorship, settling-in allowance).", "status": "unknown"},
    {"target": "application_url", "discription": "Direct URL to the scholarship application portal or form.", "status": "unknown"},
    {"target": "application_method", "discription": "How to apply (e.g. online portal, email, university nomination, embassy).", "status": "unknown"},
    {"target": "application_fee", "discription": "Numeric application fee amount (0 if free).", "status": "unknown"},
    {"target": "application_fee_currency", "discription": "Currency code for application_fee (e.g. USD, EUR).", "status": "unknown"},
    {"target": "requires_university_admission", "discription": "Boolean: true if applicant must also apply/be admitted to a host university.", "status": "unknown"},
    {"target": "separate_scholarship_application", "discription": "Boolean: true if a separate scholarship application is required.", "status": "unknown"},
    {"target": "required_documents", "discription": "Required application documents (CV, transcripts, recommendation letters, essays, passport).", "status": "unknown"},
    {"target": "selection_process", "discription": "Stages of the selection process (e.g. document screening, interview, panel review).", "status": "unknown"},
    {"target": "application_open_date", "discription": "Date applications open in YYYY-MM-DD format.", "status": "unknown"},
    {"target": "application_deadline", "discription": "Primary application deadline in YYYY-MM-DD format.", "status": "unknown"},
    {"target": "deadline_type", "discription": "Type of deadline (e.g. fixed, rolling, annual, round 1).", "status": "unknown"},
    {"target": "deadline_timezone", "discription": "Timezone for the deadline (e.g. UTC, EST, CET).", "status": "unknown"},
    {"target": "number_of_awards", "discription": "Integer number of scholarships awarded per cycle.", "status": "unknown"},
    {"target": "duration_years", "discription": "Numeric duration of the scholarship in years.", "status": "unknown"},
    {"target": "renewable", "discription": "Boolean: true if the scholarship is renewable across years.", "status": "unknown"},
    {"target": "renewal_conditions", "discription": "Conditions required to renew the scholarship (e.g. maintain minimum GPA).", "status": "unknown"},
    {"target": "intake_year", "discription": "Target academic intake year (integer, e.g. 2026).", "status": "unknown"},
    {"target": "intake_period", "discription": "Intake semester/term (e.g. Fall, Spring, September).", "status": "unknown"},
    {"target": "host_universities", "discription": "List of eligible host universities if restricted to specific institutions.", "status": "unknown"},
    {"target": "degree_required_before_application", "discription": "Boolean: true if prior degree must already be completed before applying.", "status": "unknown"},
    {"target": "additional_info", "discription": "Any important caveats, notes, or edge-case conditions.", "status": "unknown"},
]

SCHOLARSHIP_NOTE_FIELDS = [t["target"] for t in SCHOLARSHIP_TARGET_FIELDS]

SCHOLARSHIP_FIELDS = [
    {"field": t["target"], "discription": t["discription"]}
    for t in SCHOLARSHIP_TARGET_FIELDS
]


fields = [
    {
        "field": "organization",
        "discription": (
            "The primary institution, foundation, or university offering the opportunity to international students. Identifies the governing entity responsible for administering admissions, evaluating foreign credentials, and granting international admission and funding decisions."
        ),
    },
    {
        "field": "eligible_countries",
        "discription": (
            "The designated nationalities, non-citizen statuses, or geographic regions eligible to apply as international students. Clarifies whether all foreign countries are eligible, regional restrictions, and whether undocumented, DACA, or refugee students are eligible or classified alongside international applicants."
        ),
    },
    {
        "field": "notable_accolades",
        "discription": (
            "A record of key awards, prestige markers, global institutional rankings (e.g. QS, THE, US News Global), or recognized distinctions of the university relevant to international students evaluating the institution."
        ),
    },
    {
        "field": "education_levels",
        "discription": (
            "The specific academic tiers open to international applicants, such as undergraduate (first-year / transfer), master's, or doctoral studies. Ensures foreign applicants match the required stage of their educational trajectory."
        ),
    },
    {
        "field": "fields",
        "discription": (
            "The qualifying academic disciplines, majors, or degree programs open to international students. Clarifies whether international students can enroll in all majors or if certain specialized or restricted fields (e.g. clinical medicine, military/security programs, or state-restricted tracks) are excluded."
        ),
    },
    {
        "field": "minimum_gpa",
        "discription": (
            "The lowest acceptable grade point average (GPA) or equivalent international secondary school credential standard required for international applicants (e.g. US 4.0 scale conversion, British A-Levels, IB Diploma, French Baccalaureate, Indian CBSE/ICSE, etc.)."
        ),
    },
    {
        "field": "university_deadlines",
        "discription": (
            "Application and financial aid cut-off dates specifically applicable to international students, including Early Decision (ED / ED II), Early Action (EA / EA II), Regular Decision (RD), and financial aid deadlines (FD). Highlight earlier priority deadlines mandated for international students to allow sufficient time for visa and I-20 processing."
        ),
    },
    {
        "field": "required_documents",
        "discription": (
            "The complete inventory of verification records required specifically from international applicants, including official foreign transcripts with certified English translations, credential evaluations (e.g. WES, ECE), passport copy, International Student Financial Aid Application (ISFAA) or CSS Profile, Certificate of Finances (COF), bank statements/proof of funding for I-20 visa issuance, counselor/teacher recommendations, and essays."
        ),
    },
    {
        "field": "application_url",
        "discription": (
            "The official direct web portal or admissions page designated for international applicants to initiate, complete, and submit their application for admission."
        ),
    },
    {
        "field": "application_process",
        "discription": (
            "The sequential operational stages for international applicants, from initial account creation and foreign credential submission to English language proficiency verification, financial aid declaration, virtual interviews (e.g. InitialView/Vericant), decision notification, and I-20/F-1 visa document processing."
        ),
    },
    {
        "field": "number_of_recommendation_letters_required",
        "discription": (
            "The exact quantity of professional or academic letters of recommendation mandated for an international applicant's file, defining how many evaluations from teachers, headmasters, or counselors must be submitted."
        ),
    },
    {
        "field": "essays_required",
        "discription": (
            "The required application essays, personal statements, and university-specific supplemental essay prompts for international applicants, including prompt topics, word/character limits, and any international-specific essays (e.g. cultural perspective, global background, or educational context statements)."
        ),
    },
    {
        "field": "financial_aid_policy",
        "discription": (
            "The institutional financial aid policy specifically governing international (non-US citizen/non-permanent resident) students. Crucially details whether the university offers need-based financial aid to international students, whether it meets 100% of demonstrated financial need for admitted internationals, whether aid packages consist of grants vs loans, and required forms (CSS Profile or ISFAA; note that US federal FAFSA is not available to international students)."
        ),
    },
    {
        "field": "tuition_waiver_threshold",
        "discription": (
            "The financial, income, or merit criteria for international students to qualify for full or partial tuition remission, out-of-state/international tuition exemptions, or full-ride international scholarships."
        ),
    },
    {
        "field": "accepted_application_platform",
        "discription": (
            "The centralized third-party platforms or proprietary portals accepted for international applications, such as the Common Application, Coalition on Scoir, or direct international university portals."
        ),
    },
    {
        "field": "application_fee",
        "discription": (
            "The non-refundable application fee charged to international applicants (noting any differential from domestic fees) and whether institutional fee waivers are available and accepted for international students."
        ),
    },
    {
        "field": "country_located",
        "discription": (
            "The host country where the university or institution is physically located (e.g., United States), where the international student will travel and study on a student visa."
        ),
    },
    {
        "field": "campus_locations",
        "discription": (
            "The physical locations of the university's campuses where international students study and are eligible for on-campus housing and international student visa sponsorship."
        ),
    },
    {
        "field": "university_type",
        "discription": (
            "The official classification of the institution (e.g. public state university, private nonprofit research university, liberal arts college) and how this classification affects international student tuition rates and financial aid availability."
        ),
    },
    {
        "field": "minimum_standardized_test_scores",
        "discription": (
            "The minimum or competitive standardized test scores (SAT or ACT) for international applicants, including section scores, whether testing is required, optional, or test-blind for international students, and any score requirements for merit scholarships."
        ),
    },
    {
        "field": "funding_type",
        "discription": (
            "The categories of funding accessible specifically to international students, such as institutional need-based grants, international merit scholarships, tuition discounts, or athletic/departmental awards (excluding US federal aid)."
        ),
    },
    {
        "field": "annual_tuition_coverage_cost",
        "discription": (
            "The annual monetary amount or percentage of non-resident/international tuition covered by institutional funding or scholarships for international students. Include currency and distinguish full tuition coverage from partial support."
        ),
    },
    {
        "field": "recommendation_letter_types",
        "discription": (
            "The required or accepted types of recommendation letters for international students, such as academic subject teachers, school counselors, headmasters, or certified translated references."
        ),
    },
    {
        "field": "need_blind",
        "discription": (
            "Whether the institution practices need-blind admissions SPECIFICALLY FOR INTERNATIONAL STUDENTS (non-US citizens/non-permanent residents), meaning an international applicant's financial need is not considered during admission decisions. Crucial: Most universities that are need-blind for domestic students are NEED-AWARE for international students; record True ONLY if the policy explicitly covers international applicants."
        ),
    },
    {
        "field": "sat_required",
        "discription": (
            "Whether SAT (or ACT) scores are mandatory specifically for international applicants. Record True if required for internationals, False if test-optional/test-blind for internationals, or null if unspecified. Note any international exemptions (e.g. waived for IB/A-Level curriculum or conditionally required if English proficiency benchmarks are not met)."
        ),
    },
    {
        "field": "english_proficiency_required",
        "discription": (
            "Whether proof of English language proficiency is required for international applicants whose native language or language of instruction is not English. Account for specific exemption criteria (e.g. 3+ years at an English-speaking secondary school, IB English scores, or SAT ERW 650+)."
        ),
    },
    {
        "field": "accepted_english_proficiency_tests",
        "discription": (
            "The English proficiency examinations accepted from international applicants (e.g. TOEFL iBT, IELTS Academic, Duolingo English Test - DET, Cambridge English C1/C2, PTE Academic) along with any minimum total or sub-score requirements (e.g. TOEFL 100, IELTS 7.5, Duolingo 120)."
        ),
    },
]


UNIVERSITY_HUBS = [
    {
        "hub_id": "university_admissions_hub",
        "title": "Admissions, Requirements & Deadlines Hub",
        "discription": (
            "Navigate to and explore the Admissions, How to Apply, International Applicants, Requirements, "
            "and Deadlines pages. Find: application deadlines (ED/EA/RD), testing requirements (SAT/ACT, "
            "English proficiency: TOEFL/IELTS/Duolingo), minimum GPA, required documents, application fees, "
            "application platforms, and recommendation letter requirements."
        ),
        "target_fields": [
            "university_deadlines",
            "required_documents",
            "application_url",
            "application_process",
            "number_of_recommendation_letters_required",
            "essays_required",
            "accepted_application_platform",
            "application_fee",
            "minimum_gpa",
            "minimum_standardized_test_scores",
            "sat_required",
            "english_proficiency_required",
            "accepted_english_proficiency_tests",
            "recommendation_letter_types",
        ],
        "max_cycles": 10,
    },
    {
        "hub_id": "university_financial_aid_hub",
        "title": "Tuition, Financial Aid & Scholarships Hub",
        "discription": (
            "Navigate to and explore the Financial Aid, Tuition & Fees, Costs, Affordability, and Scholarships pages "
            "for international students. Find: whether admissions is need-blind or need-aware for international students, "
            "whether 100% of demonstrated financial need is met, international tuition coverage, tuition waiver policies, "
            "and funding types (grants vs loans, merit scholarships)."
        ),
        "target_fields": [
            "financial_aid_policy",
            "tuition_waiver_threshold",
            "funding_type",
            "annual_tuition_coverage_cost",
            "need_blind",
        ],
        "max_cycles": 8,
    },
    {
        "hub_id": "university_institutional_hub",
        "title": "Academics, Overview & Campus Locations Hub",
        "discription": (
            "Navigate to and explore the About, Academics, Degree Programs/Majors, Campus Locations, and Profile pages. "
            "Find: official university name, country located, campus locations, university classification/type, "
            "degree levels offered, academic fields/majors available, eligible countries, and notable accolades."
        ),
        "target_fields": [
            "organization",
            "eligible_countries",
            "notable_accolades",
            "education_levels",
            "fields",
            "country_located",
            "campus_locations",
            "university_type",
        ],
        "max_cycles": 6,
    },
]

SCHOLARSHIP_HUBS = [
    {
        "hub_id": "scholarship_overview_hub",
        "title": "Scholarship Overview, Sponsor & Eligibility Hub",
        "discription": (
            "Navigate to and explore the Scholarship Overview, About, and Eligibility pages. "
            "Find: scholarship name, description, overview, provider details, scholarship types, "
            "study levels/modes, eligible/excluded countries, destination countries, GPA, age limits, "
            "academic/language/work requirements, and host universities."
        ),
        "target_fields": [
            "name",
            "description",
            "overview",
            "provider_name",
            "provider_type",
            "provider_country",
            "provider_website",
            "scholarship_types",
            "study_levels",
            "study_modes",
            "fields_of_study",
            "eligible_countries",
            "excluded_countries",
            "nationality_restrictions",
            "international_students_eligible",
            "destination_countries",
            "minimum_gpa",
            "gpa_scale",
            "minimum_age",
            "maximum_age",
            "academic_requirements",
            "language_requirements",
            "work_experience_required",
            "degree_required_before_application",
            "other_requirements",
            "host_universities",
        ],
        "max_cycles": 14,
    },
    {
        "hub_id": "scholarship_funding_hub",
        "title": "Scholarship Award, Coverage & Financial Benefits Hub",
        "discription": (
            "Navigate to and explore the Award Benefits, Funding, Value, and Financial Support pages. "
            "Find: funding type, tuition coverage & percentage, living allowance amount/currency/frequency, "
            "whether accommodation, health insurance, travel, or visa costs are covered, and other benefits."
        ),
        "target_fields": [
            "funding_type",
            "tuition_coverage",
            "tuition_percentage",
            "living_allowance_amount",
            "living_allowance_currency",
            "living_allowance_frequency",
            "accommodation_covered",
            "health_insurance_covered",
            "travel_allowance_covered",
            "visa_costs_covered",
            "other_benefits",
        ],
        "max_cycles": 10,
    },
    {
        "hub_id": "scholarship_application_hub",
        "title": "Scholarship Application, Deadlines & Duration Hub",
        "discription": (
            "Navigate to and explore the How to Apply, Deadlines, Selection Criteria, and FAQ pages. "
            "Find: application URL, method, fee & currency, whether university admission or a separate application is required, "
            "required documents, selection process, open/deadline dates, deadline type/timezone, "
            "number of awards, duration, renewability, intake year/period, and additional info."
        ),
        "target_fields": [
            "application_url",
            "application_method",
            "application_fee",
            "application_fee_currency",
            "requires_university_admission",
            "separate_scholarship_application",
            "required_documents",
            "selection_process",
            "application_open_date",
            "application_deadline",
            "deadline_type",
            "deadline_timezone",
            "number_of_awards",
            "duration_years",
            "renewable",
            "renewal_conditions",
            "intake_year",
            "intake_period",
            "additional_info",
        ],
        "max_cycles": 15,
    },
]


# Returns the list of target field names in the given hub that are not yet marked as found.
def get_hub_missing_fields(hub: dict, session=None) -> list[str]:
    """Return list of target names in the specified hub that are not yet found."""
    tm = session.target_manager if session is not None else target_manager
    return [
        f
        for f in hub["target_fields"]
        if any(t["target"] == f and t["status"] != "found" for t in tm)
    ]


# Checks whether all target fields in the specified hub have been found.
def is_hub_completed(hub: dict, session=None) -> bool:
    """Check if all target fields in the hub have been found."""
    return len(get_hub_missing_fields(hub, session=session)) == 0


# Returns the valid NOTE_FIELDS list for the given entity_type ('university' or 'scholarship').
def get_note_fields(entity_type: str = "university") -> list[str]:
    return (
        SCHOLARSHIP_NOTE_FIELDS
        if entity_type == "scholarship"
        else UNIVERSITY_NOTE_FIELDS
    )


# Returns the field definitions list for the given entity_type ('university' or 'scholarship').
def get_field_definitions(entity_type: str = "university") -> list[dict]:
    return SCHOLARSHIP_FIELDS if entity_type == "scholarship" else fields


# Builds the batched extraction tool schema scoped to the entity's valid note fields.
def get_ext_tools(entity_type: str = "university") -> list:
    note_fields = get_note_fields(entity_type)
    return [
        {
            "type": "function",
            "function": {
                "name": "save_notes",
                "description": (
                    "Save all supported facts found on the current page in one batch. "
                    "Include one object per fact. For list fields, give the items separated by commas. "
                    "For boolean fields (e.g. need_blind, sat_required, english_proficiency_required), "
                    "pass strictly 'true' or 'false'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "notes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "field": {
                                        "type": "string",
                                        "enum": note_fields,
                                        "description": f"which {entity_type} field this fact belongs to",
                                    },
                                    "value": {
                                        "type": "string",
                                        "description": "the fact itself",
                                    },
                                },
                                "required": ["field", "value"],
                            },
                        },
                    },
                    "required": ["notes"],
                },
            },
        }
    ]


def normalize_college_name(value: str | None) -> str | None:
    """Trim a supplied college name and discard empty or schema-placeholder values."""
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    if not normalized or normalized.casefold() in {"string", "none", "null", "n/a", "na"}:
        return None
    return normalized


def resolve_college_name(
    candidate: str | None,
    start_url: str,
    notes_for_session: list[dict] | None = None,
) -> str | None:
    """Choose a supplied name, an organization note, or a readable hostname label."""
    normalized = normalize_college_name(candidate)
    if normalized:
        return normalized

    for note in notes_for_session or []:
        if isinstance(note, dict) and note.get("field") == "organization":
            normalized = normalize_college_name(note.get("value"))
            if normalized:
                return normalized

    hostname = urlsplit(start_url).hostname
    if not hostname:
        return None
    first_label = hostname.lower().removeprefix("www.").split(".", 1)[0]
    return first_label.replace("-", " ").title() or None


# Builds the save_verification tool schema scoped to the given entity_type's NOTE_FIELDS.
def get_verify_tools(entity_type: str = "university") -> list:
    note_fields = get_note_fields(entity_type)
    return [
        {
            "type": "function",
            "function": {
                "name": "save_verification",
                "description": "Record verification result for a field by comparing existing database value against the current webpage.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "field": {
                            "type": "string",
                            "enum": note_fields,
                            "description": "the field name being verified",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["verified", "needs_update"],
                            "description": "'verified' if the existing value matches the webpage; 'needs_update' if the webpage shows newer/changed data",
                        },
                        "confidence": {
                            "type": "integer",
                            "description": "confidence percentage from 0 to 100 based on clarity of evidence on the page",
                        },
                        "supporting_text": {
                            "type": "string",
                            "description": "exact supporting quote from the webpage text",
                        },
                        "replacement_value": {
                            "type": "string",
                            "description": "the updated value from the webpage (required when status is 'needs_update')",
                        },
                    },
                    "required": ["field", "status", "confidence", "supporting_text"],
                },
            },
        }
    ]


class TabWorkerContext:
    """Holds per-tab Playwright page, hub mission, and UI registries for a parallel tab agent."""

    # Initializes isolated per-tab state while sharing the parent ResearchSession blackboard.
    def __init__(self, tab_id: str, page=None, current_hub: dict | None = None):
        self.tab_id = tab_id
        self.page = page
        self.current_hub = current_hub
        self.button_registry: dict = {}
        self.tool_names: dict = {}
        self.link_list_info: dict = {}


class ResearchSession:
    """Encapsulates all per-request mutable state so concurrent FastAPI requests stay isolated."""

    # Initializes an isolated research session with mode, entity type, priority fields, and registries.
    def __init__(
        self,
        start_url: str = START_URL,
        college_name: str | None = None,
        job_id: str | None = None,
        mode: str = "extract",
        entity_type: str = "auto",
        priority_fields: list[str] | None = None,
        existing_data: dict | None = None,
        cancel_event: threading.Event | None = None,
    ):
        self._lock = threading.RLock()
        self.job_id = job_id or str(uuid.uuid4())
        self.cancel_event = cancel_event
        self.start_url = start_url or START_URL
        self.base_domain = (
            urlsplit(self.start_url).netloc.lower().removeprefix("www.")
        )
        self.college_name = college_name
        self.mode = mode if mode in ("extract", "verify") else "extract"
        self.entity_type = (
            entity_type if entity_type in ("auto", "university", "scholarship") else "auto"
        )
        self.existing_data = existing_data if isinstance(existing_data, dict) else {}
        self._raw_priority_fields = list(priority_fields) if priority_fields else []
        self.priority_fields = []
        self.target_manager = []
        self._rebuild_targets()

        self.page = None
        self.notes = []
        self.verifications = {}
        self.target_field = self.next_target_field()
        self.current_hub = None
        self.visited_links = []
        self.claimed_urls = set()
        self.scanned_urls = set()
        self.discovered_links = {}
        self.commonapp_attempted_name = None
        self.page_history = []
        self.link_registry = {}
        self.url_to_id = {}
        self.button_registry = {}
        self.tool_names = {}
        self.link_list_info = {}
        self.stage_timings: dict[str, dict[str, float | int]] = {}
        self.trace_events: list[dict] = []
        self._trace_sequence = 0
        self.page_scan_count = 0

    # Atomically claims a URL before navigation so parallel tab workers do not duplicate crawls.
    def try_claim_url(self, url: str) -> bool:
        cleaned = clean_url(url)
        with self._lock:
            if cleaned in self.claimed_urls or cleaned in {
                clean_url(u) for u in self.visited_links
            }:
                return False
            self.claimed_urls.add(cleaned)
            self.visited_links.append(url)
            return True

    # Marks a cleaned URL as scanned in a thread-safe manner.
    def mark_url_scanned(self, url: str) -> None:
        cleaned = clean_url(url)
        with self._lock:
            self.scanned_urls.add(cleaned)

    # Removes a cleaned URL from scanned_urls (e.g., after clicking an interactive accordion/tab).
    def unmark_url_scanned(self, url: str) -> None:
        cleaned = clean_url(url)
        with self._lock:
            self.scanned_urls.discard(cleaned)

    # Returns True if the cleaned URL has already been scanned in this session.
    def is_url_scanned(self, url: str) -> bool:
        cleaned = clean_url(url)
        with self._lock:
            return cleaned in self.scanned_urls

    # Increments and returns the next 1-based page scan counter in a thread-safe manner.
    def next_scan_number(self) -> int:
        with self._lock:
            self.page_scan_count += 1
            return self.page_scan_count

    # Appends a scraped page snapshot to page_history in a thread-safe manner.
    def record_page_history(self, kept: str, dropped: str) -> None:
        with self._lock:
            self.page_history.append({"kept": kept, "droped": dropped})

    # Aggregates a completed stage duration without mixing data between jobs.
    def record_stage_timing(self, stage: str, duration_seconds: float) -> None:
        with self._lock:
            timing = self.stage_timings.setdefault(
                stage,
                {"count": 0, "total_seconds": 0.0, "max_seconds": 0.0},
            )
            timing["count"] = int(timing["count"]) + 1
            timing["total_seconds"] = float(timing["total_seconds"]) + max(
                duration_seconds, 0.0
            )
            timing["max_seconds"] = max(
                float(timing["max_seconds"]), max(duration_seconds, 0.0)
            )

    # Assigns a stable per-job sequence number and timestamp to a trace event.
    def record_trace_event(self, event: dict) -> int:
        with self._lock:
            self._trace_sequence += 1
            event["sequence"] = self._trace_sequence
            event["recorded_at"] = datetime.now(timezone.utc).isoformat()
            self.trace_events.append(event)
            return self._trace_sequence

    # Rebuilds target_manager and priority_fields from the active entity_type schema.
    def _rebuild_targets(self) -> None:
        base_template = (
            SCHOLARSHIP_TARGET_FIELDS
            if self.entity_type == "scholarship"
            else UNIVERSITY_TARGET_FIELDS
        )
        all_targets = copy.deepcopy(base_template)
        valid_targets = set(get_note_fields(self.entity_type)) | {
            t["target"] for t in all_targets
        }

        scoped_fields = None
        if self._raw_priority_fields:
            valid = [f for f in self._raw_priority_fields if f in valid_targets]
            if valid:
                scoped_fields = valid
        elif self.mode == "verify" and self.existing_data:
            valid = [f for f in self.existing_data.keys() if f in valid_targets]
            if valid:
                scoped_fields = valid

        self.priority_fields = scoped_fields or []
        if scoped_fields:
            scoped_set = set(scoped_fields)
            self.target_manager = [t for t in all_targets if t["target"] in scoped_set]
        else:
            self.target_manager = all_targets

    # Updates entity_type after auto-classification and switches target_manager to the matching schema.
    def set_entity_type(self, entity_type: str) -> None:
        self.entity_type = (
            entity_type if entity_type in ("university", "scholarship") else "university"
        )
        self._rebuild_targets()
        self.target_field = self.next_target_field()

    # Selects and orders hubs based on entity_type and prioritized missing fields.
    def get_active_hubs(self) -> list[dict]:
        base_hubs = (
            SCHOLARSHIP_HUBS
            if self.entity_type == "scholarship"
            else UNIVERSITY_HUBS
        )
        active_targets = {t["target"] for t in self.target_manager}
        relevant = [
            h
            for h in base_hubs
            if any(f in active_targets for f in h["target_fields"])
        ]
        if self.priority_fields:
            prio_set = set(self.priority_fields)
            relevant.sort(
                key=lambda h: sum(1 for f in h["target_fields"] if f in prio_set),
                reverse=True,
            )
        return relevant

    # Updates the session's starting URL and recalculates its base domain.
    def set_target_url(self, url: str):
        self.start_url = url
        self.base_domain = urlsplit(url).netloc.lower().removeprefix("www.")
        logger.info(
            "job=%s target configured: %s",
            self.job_id[:8],
            safe_url_for_log(self.start_url),
        )

    # Registers a URL in this session's link registry and returns its integer ID.
    def register_url(self, url: str) -> int:
        with self._lock:
            if url not in self.url_to_id:
                new_id = len(self.url_to_id) + 1
                self.url_to_id[url] = new_id
                self.link_registry[new_id] = url
            return self.url_to_id[url]

    # Counts how many target fields in this session still have status 'unknown'.
    def targets_unchecked(self) -> int:
        with self._lock:
            return sum(1 for t in self.target_manager if t["status"] == "unknown")

    # Returns the next unchecked target field dictionary in this session, or None.
    def next_target_field(self):
        with self._lock:
            for selected_target in self.target_manager:
                if selected_target["status"] == "unknown":
                    return selected_target
            return None

    # Returns a mapping of field name to latest recorded value for this session.
    def get_notes_summary(self) -> dict:
        with self._lock:
            return {note["field"]: note["value"] for note in list(self.notes)}

    # Returns all target field dicts in this session that are still 'unknown'.
    def get_missing_fields(self) -> list:
        with self._lock:
            return [copy.copy(t) for t in self.target_manager if t["status"] == "unknown"]

    # Returns target field names in the given hub that are not yet 'found' in this session.
    def get_hub_missing_fields(self, hub: dict) -> list[str]:
        with self._lock:
            return [
                f
                for f in hub["target_fields"]
                if any(
                    t["target"] == f and t["status"] != "found"
                    for t in self.target_manager
                )
            ]

    # Checks if all target fields in the specified hub are 'found' in this session.
    def is_hub_completed(self, hub: dict) -> bool:
        return len(self.get_hub_missing_fields(hub)) == 0

    # Records a single extracted fact into this session's notes and updates target status.
    def save_note(self, field, value, page=None):
        return save_note(field, value, page=page, session=self)

    # Assembles this session's notes into final JSON and writes it to its isolated result file.
    def save_results(self):
        return save_results(session=self)

    # Records a verification verdict for a single field, grounding confidence against the scraped page text.
    def save_verification(
        self,
        field: str,
        status: str,
        confidence: int,
        supporting_text: str,
        replacement_value: str | None = None,
        page=None,
        page_text: str = "",
    ) -> str:
        valid_fields = get_note_fields(self.entity_type)
        if field not in valid_fields:
            return f"error: unknown field '{field}'."
        norm_status = "needs_update" if status == "needs_update" else "verified"
        conf = max(0, min(100, int(confidence)))
        quote = (supporting_text or "").strip()

        # Ground confidence: if quote is provided and page_text is available, verify substring presence.
        if page_text and quote:
            norm_page = re.sub(r"\s+", " ", page_text).lower()
            norm_quote = re.sub(r"\s+", " ", quote).lower()
            if len(norm_quote) >= 12 and norm_quote[:40] not in norm_page:
                conf = min(conf, 55)

        active_page = page if page is not None else self.page
        source_url = (
            active_page.url
            if active_page is not None and hasattr(active_page, "url")
            else "unknown"
        )
        entry = {
            "field": field,
            "status": norm_status,
            "current_value": self.existing_data.get(field),
            "confidence": conf,
            "supporting_text": quote,
            "source_url": source_url,
        }
        if norm_status == "needs_update":
            entry["replacement_value"] = replacement_value

        with self._lock:
            existing_entry = self.verifications.get(field)
            if existing_entry is None or conf >= existing_entry.get("confidence", 0):
                self.verifications[field] = entry

            for t in self.target_manager:
                if t["target"] == field:
                    t["status"] = "found"

        logger.info(
            "job=%s verification recorded: field=%s status=%s confidence=%d%%",
            self.job_id[:8],
            field,
            norm_status,
            conf,
        )
        return f"verified '{field}' ({norm_status}, {conf}%)"

    # Groups all field verifications into verified, updates, and unverified sections and saves them to SQLite.
    def save_verification_results(self) -> dict:
        from db import save_job_result

        verified = []
        updates = []
        unverified = []

        for t in self.target_manager:
            fname = t["target"]
            entry = self.verifications.get(fname)
            if not entry:
                unverified.append(
                    {
                        "field": fname,
                        "current_value": self.existing_data.get(fname),
                        "confidence": 0,
                        "supporting_text": "",
                        "source_url": None,
                    }
                )
            elif entry["status"] == "needs_update":
                updates.append(entry)
            else:
                verified.append(entry)

        result = {
            "job_id": self.job_id,
            "mode": "verify",
            "entity_type": self.entity_type,
            "verified": verified,
            "updates": updates,
            "unverified": unverified,
        }
        save_job_result(
            job_id=self.job_id,
            result=result,
            mode=self.mode,
            entity_type=self.entity_type,
            target_url=self.start_url,
            college_name=self.college_name,
        )
        logger.info("job=%s verification results saved.", self.job_id[:8])
        return result


notes = []  # legacy fallback only when no ResearchSession is passed
target_field = None

# tools discriptions
ext_tools: list = [
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save one fact you found on the current page, with a short quote from the page "
            "that proves it. Call it once per fact. For list fields, give the items "
            "separated by commas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {
                        "type": "string",
                        "enum": NOTE_FIELDS,
                        "description": "which field of the scholarship form this fact belongs to",
                    },
                    "value": {"type": "string", "description": "the fact itself"},
                    # "quote": {
                    #     "type": "string",
                    #     "description": "a short exact quote from the page text that proves it",
                    # },
                },
                "required": ["field", "value"],
            },
        },
    },
]

verify_tools: list = [
    {
        "type": "function",
        "function": {
            "name": "save_verification",
            "description": "Record verification result for a field by comparing existing database value against the current webpage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {
                        "type": "string",
                        "enum": NOTE_FIELDS,
                        "description": "the field name being verified",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["verified", "needs_update"],
                        "description": "'verified' if the existing value matches the webpage; 'needs_update' if the webpage shows newer/changed data",
                    },
                    "confidence": {
                        "type": "integer",
                        "description": "confidence percentage from 0 to 100 based on clarity of evidence on the page",
                    },
                    "supporting_text": {
                        "type": "string",
                        "description": "exact supporting quote from the webpage text",
                    },
                    "replacement_value": {
                        "type": "string",
                        "description": "the updated value from the webpage (required when status is 'needs_update')",
                    },
                },
                "required": ["field", "status", "confidence", "supporting_text"],
            },
        },
    },
]

nav_tools: list = [
    {
        "type": "function",
        "function": {
            "name": "get_links",
            "description": "get an array of dictionary, each entery is an a tag or link to other part of the website",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scanAndExtract",
            "description": "scans the webpage and extracts every relevent fact in that page",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "openPage",
            "description": "navigates to a page by its link id (from get_links) or directly by a full URL string (e.g. 'https://www.caltech.edu/admissions').",
            "parameters": {
                "type": "object",
                "properties": {
                    "link_id": {
                        "anyOf": [{"type": "integer"}, {"type": "string"}],
                        "description": "the id of the link from get_links, or a direct URL string (e.g. 'https://www.caltech.edu/admissions')",
                    },
                    "url": {
                        "type": "string",
                        "description": "optional direct URL string if not passing via link_id",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_results",
            "description": "Call this ONCE when you have finished researching. It assembles all the notes you've extracted and saved on scanAandExtract in to a  final scholarship JSON file. Takes no arguments.",
            "parameters": {
                "type": "object",
                "properties": {},
            },  # empty object, same as get_links
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clickButton",
            "description": (
                "Click a tab or accordion button on the current page to reveal hidden content. "
                "Use the btn_id from the list returned by scanAndExtract. "
                "After clicking, call scanAndExtract again to read the newly revealed text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "btn_id": {
                        "type": "integer",
                        "description": "The id of the button, from the interactive buttons list in scanAndExtract's result.",
                    }
                },
                "required": ["btn_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_user",
            "description": "Call this if you encounter CAPTCHA or any other verification or signups",
            "parameters": {
                "type": "object",
                "properties": {},
            },  # empty object, same as get_links
        },
    },
]


# target control
# Counts how many target fields still have status 'unknown' for the given session or legacy globals.
def targets_unchecked(session=None):
    if session is not None:
        return session.targets_unchecked()
    unchecked = []
    for selected_target in target_manager:
        if selected_target["status"] == "unknown":
            unchecked.append(selected_target)
    return len(unchecked)


# Returns the next target field with status 'unknown' for the given session or legacy globals.
def next_target_field(session=None):
    if session is not None:
        return session.next_target_field()
    next_target = {}
    for selected_target in target_manager:
        if selected_target["status"] == "unknown":
            next_target = selected_target
            return next_target
    return None


# Returns a dict mapping each recorded field name to its latest value.
def get_notes_summary(session=None):
    """Return a dict of field -> latest recorded value for all fields that have a note."""
    if session is not None:
        return session.get_notes_summary()
    summary = {}
    for note in notes:
        summary[note["field"]] = note["value"]  # last value wins per field
    return summary


# Returns a list of target field dicts that are still marked 'unknown'.
def get_missing_fields(session=None):
    """Return list of target dicts that are still 'unknown' (not yet found)."""
    if session is not None:
        return session.get_missing_fields()
    return [t for t in target_manager if t["status"] == "unknown"]


# Loads previously saved results from SQLite so a session can resume where it left off.
def load_previous_results(session=None, file_path: str | None = None):
    from db import get_job, get_latest_completed_job

    active_notes = session.notes if session is not None else notes
    active_tm = session.target_manager if session is not None else target_manager

    saved = None
    try:
        if session is not None and session.job_id:
            job = get_job(session.job_id)
            if job and isinstance(job.get("result"), dict):
                saved = job["result"]
        if saved is None:
            latest = get_latest_completed_job()
            if latest and isinstance(latest.get("result"), dict):
                saved = latest["result"]

        if isinstance(saved, dict):
            loaded_count = 0
            for k, v in saved.items():
                if v is not None and v != [] and v != "":
                    if isinstance(v, list):
                        if k in ("deadline", "university_deadlines") and v and isinstance(v[0], dict):
                            val_str = json.dumps(v)
                        else:
                            val_str = ", ".join(str(item) for item in v)
                    else:
                        val_str = str(v)
                    active_notes.append(
                        {"field": k, "value": val_str, "source": "saved_results"}
                    )
                    for t in active_tm:
                        if t["target"] == k:
                            t["status"] = "found"
                            loaded_count += 1
            logger.info(
                "job=%s resumed %d previously saved field(s).",
                session.job_id[:8] if session is not None else "standalone",
                loaded_count,
            )
    except Exception as e:
        logger.warning(
            "Could not load previous results from SQLite (error_type=%s).",
            type(e).__name__,
        )


# Sets the target URL and base domain on the provided session or legacy globals.
def set_target_url(url: str, session=None):
    """Dynamically set the research target URL and recalculate BASE_DOMAIN."""
    if session is not None:
        session.set_target_url(url)
        return
    global START_URL, BASE_DOMAIN
    START_URL = url
    BASE_DOMAIN = urlsplit(url).netloc.lower().removeprefix("www.")
    logger.info(
        "Research target configured: %s",
        safe_url_for_log(START_URL),
    )


# Resets in-memory notes and target statuses for the given session or legacy globals.
def reset_research_session(clear_saved_file: bool = False, session=None):
    """Reset in-memory notes and target statuses for a fresh university crawl."""
    if session is not None:
        session.notes.clear()
        session.verifications.clear()
        session.scanned_urls.clear()
        session.discovered_links.clear()
        session.commonapp_attempted_name = None
        session.target_field = None
        for t in session.target_manager:
            t["status"] = "unknown"
        logger.info("job=%s session state reset for a fresh crawl.", session.job_id[:8])
        return
    global notes, target_field
    notes.clear()
    target_field = None
    for t in target_manager:
        t["status"] = "unknown"
    logger.info("Session state reset for a fresh crawl.")


def normalize_date_str(date_str, reference_year=None):
    if not date_str:
        return date_str
    date_str = str(date_str).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        return date_str
    if date_str.lower() == "rolling":
        return "Rolling"
    if reference_year is None:
        reference_year = datetime.now().year
    formats = [
        "%B %d, %Y",
        "%b %d, %Y",
        "%B %d %Y",
        "%b %d %Y",
        "%m/%d/%Y",
        "%Y/%m/%d",
        "%m-%d-%Y",
        "%B %d",
        "%b %d",
        "%d %B",
        "%d %b",
    ]
    for fmt in formats:
        try:
            if "%Y" not in fmt and "%y" not in fmt:
                dt = datetime.strptime(f"{date_str} {reference_year}", f"{fmt} %Y")
            else:
                dt = datetime.strptime(date_str, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return date_str


def standardize_deadline_items(parsed_items, reference_year=None):
    standardized = []
    if isinstance(parsed_items, list):
        for item in parsed_items:
            if isinstance(item, dict):
                if "deadline_type" in item and "date" in item:
                    dtype = str(item["deadline_type"]).strip().upper()
                    raw_d = item.get("deadline_date") or item.get("date")
                    dval = normalize_date_str(raw_d, reference_year)
                    standardized.append({"deadline_type": dtype, "deadline_date": dval})
                elif "type" in item and ("date" in item or "deadline_date" in item):
                    dtype = str(item["type"]).strip().upper()
                    raw_d = item.get("deadline_date") or item.get("date")
                    dval = normalize_date_str(raw_d, reference_year)
                    standardized.append({"deadline_type": dtype, "deadline_date": dval})
                else:
                    for k, v in item.items():
                        dtype = str(k).strip().upper()
                        dval = normalize_date_str(v, reference_year)
                        standardized.append({"deadline_type": dtype, "deadline_date": dval})
            elif isinstance(item, str):
                standardized.append(
                    {
                        "deadline_type": "OTHER",
                        "deadline_date": normalize_date_str(item, reference_year),
                    }
                )
    elif isinstance(parsed_items, dict):
        if "deadline_type" in parsed_items and ("date" in parsed_items or "deadline_date" in parsed_items):
            raw_d = parsed_items.get("deadline_date") or parsed_items.get("date")
            standardized.append(
                {
                    "deadline_type": str(parsed_items["deadline_type"]).strip().upper(),
                    "deadline_date": normalize_date_str(raw_d, reference_year),
                }
            )
        else:
            for k, v in parsed_items.items():
                standardized.append(
                    {
                        "deadline_type": str(k).strip().upper(),
                        "deadline_date": normalize_date_str(v, reference_year),
                    }
                )
    return standardized


def get_net_tuition_with_llm(organization):
    system_prompt = """you are a university researcher agent that calculates the estimated tuition fee and returns the result.
    the currency you should use is usd. your output should be just a number."""
    user_prompt = f"""calculate the estimated tuition fee of {organization}"""
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model="openai/gpt-oss-120b",
            temperature=0.0,
        )
        content = (response.choices[0].message.content or "").strip()
        clean_content = re.sub(
            r"^```(?:json)?|```$", "", content, flags=re.MULTILINE
        ).strip()
        return int(clean_content)
    except Exception as e:
        print(e)
        return None


def parse_deadlines_with_llm(deadline_texts: list[str]) -> list[dict]:
    if not deadline_texts:
        return []

    combined_notes = "\n".join(
        f"- {txt}" for txt in dict.fromkeys(deadline_texts) if str(txt).strip()
    )
    if not combined_notes:
        return []

    current_year = datetime.now().year

    system_prompt = (
        "You are an expert admissions data parser. Your task is to extract all university admission "
        "and financial aid deadlines from raw notes and format them as an array of JSON objects.\n\n"
        'Each object must have exactly two keys: "deadline_type" and "date", formatted as:\n'
        '{"deadline_type": "<TYPE_CODE>", "date": "<YYYY-MM-DD>"}\n\n'
        "Standard deadline_type codes:\n"
        "- 'ED': Early Decision (or 'ED1' if multiple ED rounds exist)\n"
        "- 'ED2': Early Decision II\n"
        "- 'EA': Early Action (or 'EA1' if multiple EA rounds exist)\n"
        "- 'EA2': Early Action II\n"
        "- 'RD': Regular Decision\n"
        "- 'FD': Financial Aid Deadline (FAFSA, CSS Profile, institutional aid)\n"
        "- 'RA': Rolling Admission\n"
        "- 'PR': Priority Deadline\n"
        "- 'TR': Transfer Deadline\n"
        "- For other specific deadlines, use a concise uppercase code (e.g., 'SCHOLARSHIP', 'SPRING', 'INTERNATIONAL').\n\n"
        "Date Formatting Rules for Date Range Queries:\n"
        "- Every date MUST be formatted strictly in ISO format 'YYYY-MM-DD' (e.g. '2025-11-01') so it can be queried by date range.\n"
        f"- If a note specifies a month and day but omits the year, infer the year based on the current or upcoming application cycle (reference year: {current_year}). "
        "For example, fall deadlines like November/December are in the current or upcoming cycle, and January/February/March deadlines are in the corresponding spring semester cycle.\n"
        "- If a deadline is explicitly rolling with no cutoff date, use 'Rolling'.\n"
        "- Deduplicate identical rounds and select the most accurate date if conflicting dates appear.\n\n"
        "Output format:\n"
        "Return ONLY a valid JSON array of objects, for example:\n"
        "[\n"
        '  {"deadline_type": "ED", "date": "2025-11-01"},\n'
        '  {"deadline_type": "RD", "date": "2026-01-05"},\n'
        '  {"deadline_type": "FD", "date": "2026-02-15"}\n'
        "]\n"
        "Do not include markdown fences, comments, or any extra text."
    )

    user_prompt = f"Raw deadline notes:\n{combined_notes}\n\nParse into a JSON array of deadline objects:"

    # 1. Primary: Use Gemini Interactions API (fast, reliable structured JSON)
    try:
        response = gemini_client.interactions.create(
            model="gemini-3.5-flash-lite",
            system_instruction=system_prompt,
            input=user_prompt,
        )
        content = (response.output_text or "").strip()
        clean_content = re.sub(
            r"^```(?:json)?|```$", "", content, flags=re.MULTILINE
        ).strip()
        parsed = json.loads(clean_content)
        standardized = standardize_deadline_items(parsed, current_year)
        if standardized:
            return standardized
    except Exception as e:
        print(f"Error parsing deadlines with Gemini: {e}")

    # 2. Secondary fallback: Groq model with sufficient max_tokens
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model="openai/gpt-oss-120b",
            temperature=0.0,
            max_tokens=2048,
        )
        content = (response.choices[0].message.content or "").strip()
        clean_content = re.sub(
            r"^```(?:json)?|```$", "", content, flags=re.MULTILINE
        ).strip()
        parsed = json.loads(clean_content)
        standardized = standardize_deadline_items(parsed, current_year)
        if standardized:
            return standardized
    except Exception as e:
        print(f"Error parsing deadlines with Groq fallback: {e}")

    # Fallback if LLM call fails or returns empty
    fallback = []
    for txt in deadline_texts:
        for item in str(txt).split(","):
            val = item.strip()
            if val:
                fallback.append(
                    {
                        "deadline_type": "OTHER",
                        "deadline_date": normalize_date_str(val, current_year),
                    }
                )
    return fallback


# Coerces a raw extracted value to float (for Postgres numeric columns), or returns None.
def _coerce_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(val))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


# Coerces a raw extracted value to int (for Postgres int4 columns), or returns None.
def _coerce_int(val) -> int | None:
    f = _coerce_float(val)
    return int(round(f)) if f is not None else None


BOOLEAN_NOTE_FIELDS = {
    "need_blind",
    "sat_required",
    "english_proficiency_required",
    "international_students_eligible",
    "work_experience_required",
    "accommodation_covered",
    "health_insurance_covered",
    "travel_allowance_covered",
    "visa_costs_covered",
    "requires_university_admission",
    "separate_scholarship_application",
    "renewable",
    "degree_required_before_application",
}


# Coerces a raw extracted value to bool (for Postgres bool columns), or returns None.
def _coerce_bool(val) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    # Handle explanatory phrases returned by LLMs for boolean fields.
    if any(
        neg in s
        for neg in (
            "not required",
            "not needed",
            "waived",
            "test-optional",
            "test optional",
            "test-free",
            "test-blind",
            "need-aware",
            "need aware",
            "not covered",
            "does not",
            "not eligible",
        )
    ):
        return False
    if any(
        pos in s
        for pos in (
            "required",
            "mandatory",
            "need-blind",
            "need blind",
            "covered",
            "eligible",
            "renewable",
        )
    ):
        return True
    return None


# Coerces a raw extracted date string to YYYY-MM-DD (for Postgres date columns), or returns None.
def _coerce_date(val) -> str | None:
    if not val:
        return None
    norm = normalize_date_str(str(val).strip())
    if norm and re.match(r"^\d{4}-\d{2}-\d{2}$", norm):
        return norm
    return None


# save_note to cache notes after extraction, save_results() returns json valid output from the saved notes
# Stores one extracted fact into the session's (or fallback global) notes list and marks the field as found.
def save_note(field, value, page=None, session=None):
    """Store one fact. The source URL is stamped by YOUR code, so the model can't invent it."""
    global target_field
    entity_type = session.entity_type if session is not None else "university"
    if entity_type != "scholarship" and field == "deadline":
        field = "university_deadlines"
    valid_fields = get_note_fields(entity_type)
    if field not in valid_fields:
        return f"error: unknown field '{field}'. Use one of: {', '.join(valid_fields)}"
    if field in BOOLEAN_NOTE_FIELDS:
        parsed_bool = _coerce_bool(value)
        if parsed_bool is None:
            return f"error: boolean field '{field}' requires 'true' or 'false' (got {value!r})"
        value = "true" if parsed_bool else "false"
    active_page = page if page is not None else (session.page if session is not None else None)
    source_url = (
        active_page.url
        if active_page is not None and hasattr(active_page, "url")
        else "unknown"
    )
    note_entery = {
        "field": field,
        "value": value,
        "source": source_url,  # the page the model is on at the moment it saves the note
    }
    active_notes = session.notes if session is not None else notes
    active_tm = session.target_manager if session is not None else target_manager
    if session is not None:
        with session._lock:
            active_notes.append(note_entery)
            for t in active_tm:
                if t["target"] == field:
                    t["status"] = "found"
            if session.target_field and session.target_field.get("target") == field:
                session.target_field["status"] = "found"
            notes_len = len(active_notes)
    else:
        active_notes.append(note_entery)
        for t in active_tm:
            if t["target"] == field:
                t["status"] = "found"
        if target_field and target_field.get("target") == field:
            target_field["status"] = "found"
        notes_len = len(active_notes)

    logger.info(
        "job=%s note recorded: field=%s",
        session.job_id[:8] if session is not None else "standalone",
        field,
    )
    return f"saved ({notes_len} notes)"  # short confirmation only, not the facts


def save_notes(notes, page=None, session=None):
    """Save a batch of extracted facts through the existing single-note validation path."""
    if not isinstance(notes, list):
        return "error: notes must be a list"
    if not notes:
        return "no supported facts to save"

    results = []
    saved_count = 0
    for index, entry in enumerate(notes, start=1):
        if not isinstance(entry, dict):
            result = "error: each note must be an object with field and value"
        else:
            field = entry.get("field")
            value = entry.get("value")
            if not isinstance(field, str) or not isinstance(value, str):
                result = "error: field and value must be strings"
            else:
                result = save_note(field, value, page=page, session=session)

        if result.startswith("saved"):
            saved_count += 1
            result = "saved"
        results.append(f"{index}: {result}")

    return f"saved {saved_count}/{len(notes)} entries; " + "; ".join(results)


# Assembles recorded notes into the university or scholarship Postgres-aligned schema and saves to SQLite.
def save_results(session=None):
    """Assemble raw notes into the target schema (university or scholarship) and store in SQLite."""
    entity_type = session.entity_type if session is not None else "university"
    active_notes = session.notes if session is not None else notes

    if entity_type == "scholarship":
        result = {
            "name": None,
            "description": None,
            "overview": None,
            "provider_name": None,
            "provider_type": None,
            "provider_country": None,
            "provider_website": None,
            "official_source_url": session.start_url if session is not None else None,
            "scholarship_types": [],
            "study_levels": [],
            "study_modes": [],
            "fields_of_study": [],
            "eligible_countries": [],
            "excluded_countries": [],
            "nationality_restrictions": None,
            "international_students_eligible": None,
            "destination_countries": [],
            "minimum_gpa": None,
            "gpa_scale": None,
            "minimum_age": None,
            "maximum_age": None,
            "academic_requirements": [],
            "language_requirements": [],
            "work_experience_required": None,
            "other_requirements": [],
            "funding_type": None,
            "tuition_coverage": None,
            "tuition_percentage": None,
            "living_allowance_amount": None,
            "living_allowance_currency": None,
            "living_allowance_frequency": None,
            "accommodation_covered": None,
            "health_insurance_covered": None,
            "travel_allowance_covered": None,
            "visa_costs_covered": None,
            "other_benefits": [],
            "application_url": None,
            "application_method": None,
            "application_fee": None,
            "application_fee_currency": None,
            "requires_university_admission": None,
            "separate_scholarship_application": None,
            "required_documents": [],
            "selection_process": [],
            "application_open_date": None,
            "application_deadline": None,
            "deadline_type": None,
            "deadline_timezone": None,
            "number_of_awards": None,
            "duration_years": None,
            "renewable": None,
            "renewal_conditions": [],
            "intake_year": None,
            "intake_period": None,
            "host_universities": [],
            "degree_required_before_application": None,
            "source_urls": [],
            "additional_info": [],
        }
        bool_cols = {
            "international_students_eligible",
            "work_experience_required",
            "accommodation_covered",
            "health_insurance_covered",
            "travel_allowance_covered",
            "visa_costs_covered",
            "requires_university_admission",
            "separate_scholarship_application",
            "renewable",
            "degree_required_before_application",
        }
        int_cols = {"minimum_age", "maximum_age", "number_of_awards", "intake_year"}
        numeric_cols = {
            "minimum_gpa",
            "gpa_scale",
            "tuition_percentage",
            "living_allowance_amount",
            "application_fee",
            "duration_years",
        }
        date_cols = {"application_open_date", "application_deadline"}

        seen_sources = []
        if session is not None and session.start_url:
            seen_sources.append(session.start_url)

        for note in active_notes:
            field = note["field"]
            value = note["value"]
            src = note.get("source")
            if src and src != "unknown" and src not in seen_sources:
                seen_sources.append(src)
            if field not in result:
                continue
            if isinstance(result[field], list):
                items = [v.strip() for v in str(value).split(",") if v.strip()]
                for item in items:
                    if item not in result[field]:
                        result[field].append(item)
            elif field in bool_cols:
                result[field] = _coerce_bool(value)
            elif field in int_cols:
                result[field] = _coerce_int(value)
            elif field in numeric_cols:
                result[field] = _coerce_float(value)
            elif field in date_cols:
                result[field] = _coerce_date(value)
            else:
                result[field] = value

        result["source_urls"] = seen_sources
    else:
        result = {
            "organization": None,
            "eligible_countries": [],
            "notable_accolades": [],
            "education_levels": [],
            "fields": [],
            "minimum_gpa": None,
            "max_age": None,
            "university_deadlines": [],
            "required_documents": [],
            "application_url": None,
            "application_process": None,
            "number_of_recommendation_letters_required": None,
            "essays_required": None,
            "financial_aid_policy": None,
            "tuition_waiver_threshold": None,
            "accepted_application_platform": [],
            "application_fee": None,
            "country_located": None,
            "campus_locations": [],
            "university_type": None,
            "minimum_standardized_test_scores": [],
            "school_year_starting_date": None,
            "funding_type": None,
            "annual_tuition_coverage_cost": None,
            "age_restrictions": None,
            "recommendation_letter_types": None,
            "program_delivery_mode": None,
            "need_blind": None,
            "sat_required": None,
            "english_proficiency_required": None,
            "accepted_english_proficiency_tests": [],
        }

        bool_vals = {"need_blind", "sat_required", "english_proficiency_required"}
        int_vals = {"max_age"}
        numeric_vals = {
            "minimum_gpa",
            "tuition_waiver_threshold",
            "annual_tuition_coverage_cost",
        }
        deadline_notes = []

        for note in active_notes:
            field = note["field"]
            value = note["value"]
            if field in ("deadline", "university_deadlines"):
                deadline_notes.append(str(value))
                continue
            elif isinstance(result.get(field), list):
                items = [v.strip() for v in str(value).split(",") if v.strip()]
                for item in items:
                    if item not in result[field]:
                        result[field].append(item)
            elif field in bool_vals:
                result[field] = _coerce_bool(value)
            elif field in int_vals:
                result[field] = _coerce_int(value)
            elif field in numeric_vals:
                result[field] = _coerce_float(value)
            else:
                result[field] = value

        if deadline_notes:
            result["university_deadlines"] = parse_deadlines_with_llm(deadline_notes)
        else:
            result["university_deadlines"] = []

    from db import save_job_result

    if session is not None:
        result["job_id"] = session.job_id
        result["mode"] = session.mode
        result["entity_type"] = session.entity_type
        save_job_result(
            job_id=session.job_id,
            result=result,
            mode=session.mode,
            entity_type=session.entity_type,
            target_url=session.start_url,
            college_name=session.college_name,
        )
        logger.info("job=%s research results saved.", session.job_id[:8])
    else:
        fallback_id = str(uuid.uuid4())
        result["job_id"] = fallback_id
        save_job_result(job_id=fallback_id, result=result)
        logger.info("job=%s research results saved.", fallback_id[:8])
    return result


# wait for the user to finish passing verfication
def call_user():
    print("\n=================User assitance needed======================")
    response = input("are you done? ")
    return response


# get_link helper functions
BASE_DOMAIN = urlsplit(START_URL).netloc.lower().removeprefix("www.")

JUNK_WORDS = {
    "login",
    "logout",
    "signin",
    "cookie",
    "cookies",
    "privacy",
    "terms",
    "sitemap",
    "accessibility",
    "print",
    "rss",
}

SOCIAL_DOMAINS = (
    "facebook.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "linkedin.com",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "whatsapp.com",
    "t.me",
    "telegram.org",
)


def clean_url(url):
    """Normalize a URL so duplicates compare equal: no #fragment, no trailing slash, lowercase host."""
    parts = urlsplit(url)
    path = parts.path.rstrip("/") or "/"  # drop trailing slash but keep the root "/"
    return urlunsplit(
        (parts.scheme, parts.netloc.lower(), path, parts.query, "")
    )  # "" = no fragment


def tokens(text):
    """Split text into lowercase words: '/en/privacy-policy' -> ['en', 'privacy', 'policy']."""
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


# Checks whether a candidate link should be filtered out (bad scheme, social, external domain, or junk keyword).
def is_junk(label, url, base_domain=None):
    """Return a short reason string if the link should be dropped, or None if it's fine.
    Call it once with label="" (URL checks only, before the slow label lookup),
    then again with the real label."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):  # mailto:, tel:, javascript: ...
        return "bad scheme"
    host = (
        parts.netloc.lower().split(":")[0].removeprefix("www.")
    )  # strip port and "www."
    if any(host == d or host.endswith("." + d) for d in SOCIAL_DOMAINS):
        return "social"
    # same site only: the base domain itself or any of its subdomains
    allowed_domain = base_domain or BASE_DOMAIN
    if not (host == allowed_domain or host.endswith("." + allowed_domain)):
        return "other domain"
    words = set(tokens(parts.path)) | set(
        tokens(label)
    )  # words from URL path and label
    squashed = "".join(tokens(label))  # catches "Log in" -> "login"
    if words & JUNK_WORDS or squashed in JUNK_WORDS:
        return "junk word"
    return None


def short_path(url):
    """Show only the path (and query), not the full URL: /en/tuition-fees"""
    parts = urlsplit(url)
    return parts.path + (f"?{parts.query}" if parts.query else "")


# ---- candidate filtering & LLM selection ----


def filter_candidates_for_llm(candidates):
    filtered = []
    for c in candidates:
        # Skip if explicitly already visible/expanded
        if c.get("target_hidden") is False:
            continue
        filtered.append(
            {
                "id": c["id"],
                "control_text": c.get("control_text", "").strip(),
                "location": c.get("location", "other"),
                "nearby_heading": c.get("nearby_heading", ""),
                "target_preview": (c.get("target_text") or "")[:200].strip(),
            }
        )
    return filtered


_RELEVANT_CONTROL_TEXT = re.compile(
    r"\b(admission|apply|application|deadline|tuition|financial aid|scholarship|"
    r"eligibility|eligible|requirement|international|transfer|first[- ]year|"
    r"undergraduate|graduate|test[- ]optional|sat|act|toefl|ielts|"
    r"english proficiency|fee|cost|award|funding|aid|grant|fellowship|"
    r"essay|recommendation|decision round)\b",
    re.IGNORECASE,
)
_IRRELEVANT_CONTROL_TEXT = re.compile(
    r"\b(alumni|athletics|sports?|social media|newsletter|press|news|"
    r"events?|calendar|giving|donations?|bookstore|campus store)\b",
    re.IGNORECASE,
)


def select_obvious_controls(candidates: list[dict]) -> tuple[list[int], list[dict]]:
    """Select clearly relevant controls locally and return ambiguous ones for LLM review."""
    selected_ids = []
    ambiguous = []
    for candidate in candidates:
        if candidate.get("target_hidden") is False:
            continue

        location = str(candidate.get("location", "")).casefold()
        if location in {"navigation", "footer"}:
            continue

        text = " ".join(
            str(candidate.get(key) or "")
            for key in ("control_text", "target_text")
        )
        if _RELEVANT_CONTROL_TEXT.search(text):
            selected_ids.append(candidate["id"])
        elif not _IRRELEVANT_CONTROL_TEXT.search(text):
            ambiguous.append(candidate)

    return selected_ids, ambiguous


# Uses an LLM to select which expandable controls on the page are relevant to scholarship/admissions research.
def ask_llm_for_relevant_controls(candidates):
    filtered = filter_candidates_for_llm(candidates)
    if not filtered:
        return []

    system_prompt = (
        "You are an assistant for a scholarship and study-abroad web research agent. "
        "Your task is to review expandable UI controls on a web page and choose the controls "
        "that are likely to reveal useful scholarship, admission, or application information.\n\n"
        "Relevant information includes:\n"
        "- Eligibility requirements and restrictions\n"
        "- Application procedures, platforms, and required documents\n"
        "- Deadlines and important dates\n"
        "- Scholarship benefits, tuition coverage, stipends, and financial aid\n"
        "- Academic requirements, essays, recommendation letters, and testing policies\n"
        "- Frequently asked questions providing application details\n\n"
        "Guidelines:\n"
        "- Prioritize controls in the main content area.\n"
        "- Ignore navigation menus, site headers, footers, social links, and cookie banners.\n"
        "- Return ONLY a JSON array of integer IDs of the controls to open, e.g. [0, 3, 5].\n"
        "- Return [] if no controls are relevant.\n"
        "- Do not include any explanations, markdown text, or HTML selectors."
    )

    user_prompt = (
        f"Candidate expandable controls:\n{json.dumps(filtered, indent=2)}\n\n"
        "Which control IDs should be opened? Return only a JSON array of integers."
    )

    content = ""
    try:
        active_client = groq_manager.get_client()
        response = active_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model="openai/gpt-oss-20b",
            temperature=0.0,
        )
        content = response.choices[0].message.content.strip()

        # Parse JSON array, handling markdown code fences
        clean_content = re.sub(
            r"^```(?:json)?|```$", "", content, flags=re.MULTILINE
        ).strip()
        parsed = json.loads(clean_content)
        if isinstance(parsed, list):
            valid_ids = {c["id"] for c in candidates}
            selected = [
                int(i)
                for i in parsed
                if isinstance(i, (int, str))
                and str(i).isdigit()
                and int(i) in valid_ids
            ]
            return list(dict.fromkeys(selected))
    except Exception as e:
        logger.warning(
            "Control selection failed; using parsed fallback identifiers (error_type=%s).",
            type(e).__name__,
        )
        try:
            matches = [int(m) for m in re.findall(r"\b\d+\b", content)]
            valid_ids = {c["id"] for c in candidates}
            selected = [m for m in matches if m in valid_ids]
            return list(dict.fromkeys(selected))
        except Exception as e:
            pass

    return []


# cleaner for scanAndExtract
def clean_text(text):
    """Step 4: whitespace cleanup. Fewer wasted characters means more real content under the cap."""
    text = (
        text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    )  # zero-width and non-breaking spaces
    lines = [
        re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()
    ]  # collapse spaces per line
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()  # at most one blank line in a row


# main loop helpers
# Marks an exhausted target field as notFound and navigates back to the session's start URL.
def interrupt_and_change(page, message, target_field, count=0, session=None):
    job_id = session.job_id[:8] if session is not None else "standalone"
    logger.warning(
        "job=%s search budget exhausted for field=%s after %d iteration(s).",
        job_id,
        target_field["target"],
        count,
    )
    active_tm = session.target_manager if session is not None else target_manager
    for tf in active_tm:
        if tf["target"] == target_field["target"]:
            tf["status"] = "notFound"
    target_field["status"] = "notFound"
    next_target = next_target_field(session=session)
    if next_target is None:
        logger.info("job=%s no unchecked targets remain.", job_id)
        return None
    logger.info(
        "job=%s switching target: %s -> %s",
        job_id,
        target_field["target"],
        next_target["target"],
    )
    start_url = session.start_url if session is not None else START_URL
    page.goto(start_url, timeout=60000, wait_until="domcontentloaded")
    return next_target


# recording walktrough
# Appends a thread-safe research execution report to message_history.txt.
def nav_walkthrough_record(
    message,
    page_history,
    visited_links,
    nav_reasoning,
    total_excution_duration,
    total_token_used,
    session_notes=None,
):
    try:
        now = datetime.now()
        active_notes = session_notes if session_notes is not None else notes
        context_report = f"""
        report---{now}
        {message}
        
        saved notes -----

            {active_notes}

        visited Links ===============
        
            {visited_links}
            
        page history ==================
        
            {page_history}
            
        navigation reasoning ===============================
        
            {nav_reasoning}
            
        navigation reasoning ===============================
        
            {total_excution_duration}

        navigation token usage ===============================
                
            {total_token_used}

---------------------=========================--------------------------------==========================------------------------
    """
        with FILE_WRITE_LOCK:
            with open("message_history.txt", "a", encoding="utf-8") as f:
                f.write(str(context_report))
    except Exception as e:
        print(f"error making an entery: {e}")


# Reads a previously saved result from SQLite by job_id, or falls back to the latest completed job.
def previous_result(job_id: str | None = None):
    from db import get_job, get_latest_completed_job

    if job_id:
        job = get_job(job_id)
        if job and job.get("result") is not None:
            return job["result"]
        raise FileNotFoundError(f"No result found in SQLite for job_id '{job_id}'")

    latest_job = get_latest_completed_job()
    if latest_job and latest_job.get("result") is not None:
        return latest_job["result"]

    raise FileNotFoundError("No completed results found in SQLite.")


if __name__ == "__main__":
    print(get_net_tuition_with_llm("amharist university"))
