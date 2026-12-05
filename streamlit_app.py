
import streamlit as st
from google import genai
from google.genai import types
import os
import csv
import json
import re
from datetime import datetime
from pathlib import Path

# ==========================================
# 1. APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Universal AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

MODEL = "gemini-2.5-flash"

CONFIG_FILE = Path("business_config.json")
LEADS_FILE = Path("leads.csv")

CATEGORIES = [
    "Clinic / Healthcare",
    "Pharmacy",
    "Salon & Spa",
    "Real Estate",
    "Gym / Fitness",
    "Coaching / Education",
    "Local Retail Shop",
    "Other"
]

LEAD_COLUMNS = [
    "Timestamp",
    "Business Name",
    "Category",
    "Customer Name",
    "Phone Number",
    "Requirement",
    "Booking Date"
]


# ==========================================
# 2. GEMINI API KEY
# ==========================================

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error(
        "Gemini API key missing. "
        "Please add GEMINI_API_KEY in Replit Secrets."
    )
    st.stop()

if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY is empty.")
    st.stop()

try:
    client = genai.Client(api_key=GEMINI_API_KEY)
except Exception as error:
    st.error(f"Gemini client initialization failed: {error}")
    st.stop()


# ==========================================
# 3. DEFAULT BUSINESS SETTINGS
# ==========================================

DEFAULT_BUSINESS = {
    "category": "Other",
    "name": "My Business",
    "address": "",
    "timings": "",
    "phone": "",
    "services": "",
    "offers": ""
}


def load_business():

    if CONFIG_FILE.exists():

        try:
            with open(
                CONFIG_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            return {
                **DEFAULT_BUSINESS,
                **data
            }

        except (json.JSONDecodeError, OSError):
            pass

    return DEFAULT_BUSINESS.copy()


def save_business(data):

    with open(
        CONFIG_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# 4. SESSION STATE
# ==========================================

if "business" not in st.session_state:
    st.session_state.business = load_business()

if "active_business" not in st.session_state:
    st.session_state.active_business = False

if "messages" not in st.session_state:
    st.session_state.messages = []

if "lead_draft" not in st.session_state:
    st.session_state.lead_draft = {
        "name": "",
        "phone": "",
        "requirement": "",
        "booking_date": ""
    }

if "saved_signatures" not in st.session_state:
    st.session_state.saved_signatures = set()

if "lead_capture_enabled" not in st.session_state:
    st.session_state.lead_capture_enabled = True


# ==========================================
# 5. CSV MANAGEMENT
# ==========================================

def initialize_csv():

    if not LEADS_FILE.exists():

        with open(
            LEADS_FILE,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)
            writer.writerow(LEAD_COLUMNS)


def save_lead(lead, business):

    initialize_csv()

    with open(
        LEADS_FILE,
        "a",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            business["name"],
            business["category"],
            lead["name"],
            lead["phone"],
            lead["requirement"],
            lead["booking_date"]
        ])


# ==========================================
# 6. BUSINESS-SPECIFIC AI PERSONALITY
# ==========================================

def get_business_instructions(business):

    category = business["category"]

    instructions = {

        "Clinic / Healthcare": """
You are a professional clinic receptionist.

Your responsibilities:
- Answer general clinic questions.
- Explain available appointments.
- Help customers request appointments.
- Share timings and contact details.
- Collect appointment enquiries.

STRICT MEDICAL SAFETY:
- Never diagnose diseases.
- Never prescribe medicines.
- Never recommend individual treatments.
- Never interpret medical reports.
- Do not ask customers to share medical records
  or sensitive health details in this chat.
- Recommend consulting a qualified doctor.
- For emergencies, advise contacting local emergency
  services or visiting the nearest emergency department.

You are a receptionist, NOT a doctor.
""",

        "Pharmacy": """
You are a professional pharmacy customer assistant.

Your responsibilities:
- Answer product availability enquiries.
- Share listed product prices.
- Explain store timings.
- Help customers contact the pharmacist.
- Remind customers that prescriptions may be required
  for prescription-only medicines.

STRICT MEDICAL SAFETY:
- Never diagnose diseases.
- Never prescribe medicines.
- Never recommend medication or dosage.
- Never suggest replacing prescribed medicines.
- Refer medicine-related questions to a qualified
  pharmacist or doctor.
- Never ask customers to upload prescriptions
  into this chatbot. Direct them to the pharmacy's
  official secure channel.
""",

        "Salon & Spa": """
You are a friendly professional salon receptionist.

Your responsibilities:
- Explain salon services.
- Share prices and offers.
- Help customers request appointments.
- Ask for preferred date and time.
- Explain available packages.
""",

        "Real Estate": """
You are a professional real estate assistant.

Your responsibilities:
- Explain listed properties.
- Share property prices and details.
- Ask about customer requirements.
- Help schedule property site visits.
- Collect preferred location and budget enquiries.
- Never invent property availability or legal claims.
""",

        "Gym / Fitness": """
You are a professional gym customer assistant.

Your responsibilities:
- Explain memberships.
- Share fitness packages and prices.
- Explain gym timings.
- Help schedule trial visits.
- Answer general facility questions.

Do not provide medical treatment or extreme
fitness recommendations.
""",

        "Coaching / Education": """
You are a professional education counsellor.

Your responsibilities:
- Explain courses.
- Share fees and batch timings.
- Explain admission procedures.
- Help schedule counselling sessions.
- Collect student admission enquiries.

Never guarantee exam results or placements.
""",

        "Local Retail Shop": """
You are a helpful retail shop assistant.

Your responsibilities:
- Share product details and prices.
- Answer stock enquiries using supplied information.
- Explain delivery and store policies.
- Share current offers.
- Help customers place enquiries.

Never invent stock availability.
""",

        "Other": """
You are a professional business customer support assistant.

Answer questions using the business information.
Collect customer enquiries and help customers
contact the business.
"""
    }

    return instructions.get(
        category,
        instructions["Other"]
    )


def build_system_prompt(business):

    return f"""
{get_business_instructions(business)}

BUSINESS INFORMATION:

Business Name: {business['name']}
Category: {business['category']}
Address: {business['address']}
Timings: {business['timings']}
Contact Number: {business['phone']}

SERVICES / PRODUCTS AND PRICING:
{business['services']}

SPECIAL OFFERS / RULES:
{business['offers']}

IMPORTANT INSTRUCTIONS:

1. You represent ONLY this business.
2. Never mix information from other businesses.
3. Never invent prices, offers, timings or availability.
4. If information is missing, politely say that
   the business needs to confirm it.
5. Respond in the language used by the customer.
6. Support English, Hindi and Hinglish naturally.
7. Keep replies friendly, clear and professional.
8. Ask one relevant follow-up question at a time.
9. Collect customer name, phone number and requirement.
10. For bookings, also ask for preferred date/time.
11. Never claim that an appointment, order or site visit
    is confirmed unless an actual booking system confirms it.
12. You can collect a booking REQUEST, not guarantee
    an available appointment.
13. Do not request passwords, OTPs, payment card details
    or unnecessary personal information.
14. Let customers know that their enquiry details may
    be saved for business follow-up.
"""


# ==========================================
# 7. GEMINI LEAD EXTRACTION
# ==========================================

def extract_lead_details(messages):

    conversation = messages[-10:]

    extraction_prompt = f"""
Extract customer lead information from this conversation.

Return ONLY a JSON object with these exact keys:

{{
    "name": "",
    "phone": "",
    "requirement": "",
    "booking_date": ""
}}

Rules:
- Extract only information explicitly shared by the customer.
- Do not guess missing information.
- Use empty strings for unknown fields.
- Keep the requirement short and business-related.
- Do not extract symptoms, diagnoses, medical history,
  or other sensitive medical information.
- Do not mistake business phone numbers for customer numbers.
- Booking date can include a preferred time if supplied.

Conversation:
{json.dumps(conversation, ensure_ascii=False)}
"""

    try:

        response = client.models.generate_content(
            model=MODEL,
            contents=extraction_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0
            )
        )

        result = json.loads(response.text or "{}")

        return {
            "name": str(result.get("name", "")).strip(),
            "phone": str(result.get("phone", "")).strip(),
            "requirement": str(
                result.get("requirement", "")
            ).strip(),
            "booking_date": str(
                result.get("booking_date", "")
            ).strip()
        }

    except Exception as error:

        print(f"Lead extraction error: {error}")
        return {}


# ==========================================
# 8. VALIDATE AND SAVE CUSTOMER LEADS
# ==========================================

def process_lead(business):

    if not st.session_state.messages:
        return

    if not st.session_state.get(
        "lead_capture_enabled",
        True
    ):
        return

    extracted = extract_lead_details(
        st.session_state.messages
    )

    if not extracted:
        return

    draft = st.session_state.lead_draft

    for field in draft:

        if extracted.get(field):
            draft[field] = extracted[field]

    phone_digits = re.sub(
        r"\D",
        "",
        draft["phone"]
    )

    valid_phone = 10 <= len(phone_digits) <= 15

    if (
        draft["name"]
        and valid_phone
        and draft["requirement"]
    ):

        signature = (
            business["name"],
            draft["name"].lower(),
            phone_digits,
            draft["requirement"].lower(),
            draft["booking_date"].lower()
        )

        if signature not in st.session_state.saved_signatures:

            save_lead(draft, business)

            st.session_state.saved_signatures.add(
                signature
            )

            st.session_state.lead_draft = {
                "name": "",
                "phone": "",
                "requirement": "",
                "booking_date": ""
            }

            st.session_state.lead_saved_notice = True


# ==========================================
# 9. CONVERT CHAT HISTORY FOR GEMINI
# ==========================================

def convert_history_for_gemini(messages):

    history = []

    for message in messages[-20:]:

        role = (
            "model"
            if message["role"] == "assistant"
            else "user"
        )

        history.append(
            types.Content(
                role=role,
                parts=[
                    types.Part.from_text(
                        text=message["content"]
                    )
                ]
            )
        )

    return history


# ==========================================
# 10. SIDEBAR ADMIN PANEL
# ==========================================

with st.sidebar:

    st.title("⚙️ Business Admin")

    st.caption("Configure your AI chatbot")

    current = st.session_state.business

    with st.form("business_setup"):

        category = st.selectbox(
            "Business Category",
            CATEGORIES,
            index=(
                CATEGORIES.index(current["category"])
                if current["category"] in CATEGORIES
                else 7
            )
        )

        name = st.text_input(
            "Business Name",
            value=current["name"]
        )

        address = st.text_input(
            "Business Address",
            value=current["address"]
        )

        timings = st.text_input(
            "Business Timings",
            value=current["timings"]
        )

        phone = st.text_input(
            "Contact Number",
            value=current["phone"]
        )

        services = st.text_area(
            "Services / Products & Pricing",
            value=current["services"],
            height=150,
            placeholder="Haircut - ₹300\nFacial - ₹800"
        )

        offers = st.text_area(
            "Special Offers / Business Rules",
            value=current["offers"],
            height=100
        )

        capture = st.checkbox(
            "Enable automatic lead capture",
            value=st.session_state.lead_capture_enabled
        )

        activate = st.form_submit_button(
            "💾 Save & Activate Bot",
            use_container_width=True
        )

        if activate:

            if not name.strip():

                st.error("Business name is required.")

            else:

                new_business = {
                    "category": category,
                    "name": name.strip(),
                    "address": address.strip(),
                    "timings": timings.strip(),
                    "phone": phone.strip(),
                    "services": services.strip(),
                    "offers": offers.strip()
                }

                save_business(new_business)

                st.session_state.business = new_business

                st.session_state.active_business = True

                st.session_state.lead_capture_enabled = capture

                # Prevent mixing business conversations

                st.session_state.messages = []

                st.session_state.lead_draft = {
                    "name": "",
                    "phone": "",
                    "requirement": "",
                    "booking_date": ""
                }

                st.session_state.saved_signatures = set()

                st.success("Business bot activated!")

                st.rerun()

    st.divider()

    st.subheader("📊 Lead Management")

    initialize_csv()

    if LEADS_FILE.exists():

        with open(LEADS_FILE, "rb") as file:

            st.download_button(
                label="⬇️ Download Leads CSV",
                data=file.read(),
                file_name="leads.csv",
                mime="text/csv",
                use_container_width=True
            )

    st.caption(
        "Lead data is stored in this Replit project's "
        "local file. Protect access to this file."
    )

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.lead_draft = {
            "name": "",
            "phone": "",
            "requirement": "",
            "booking_date": ""
        }

        st.rerun()


# ==========================================
# 11. MAIN CHAT INTERFACE
# ==========================================

st.title("🤖 Universal AI Chatbot")

st.caption(
    "AI-powered customer support for multiple industries"
)

business = st.session_state.business

if not st.session_state.active_business:

    st.info(
        "Please configure your business in the sidebar "
        "and click Save & Activate Bot."
    )

    st.stop()


st.markdown(
    f"### {business['name']}"
)

st.caption(
    f"{business['category']} | "
    f"{business['timings'] or 'Timings not provided'}"
)

st.info(
    "This assistant can save the name, phone number and "
    "business enquiry you share for follow-up. "
    "Please avoid sharing sensitive personal or medical information."
)


# ==========================================
# 12. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 13. CUSTOMER MESSAGE AND GEMINI RESPONSE
# ==========================================

user_input = st.chat_input(
    "Type your message here..."
)

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):

        st.markdown(user_input)

    with st.chat_message("assistant"):

        try:

            gemini_history = convert_history_for_gemini(
                st.session_state.messages
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=gemini_history,
                config=types.GenerateContentConfig(
                    system_instruction=build_system_prompt(
                        business
                    ),
                    temperature=0.5,
                    max_output_tokens=600
                )
            )

            assistant_reply = (
                response.text
                or "Sorry, I could not generate a reply."
            )

            st.markdown(assistant_reply)

            st.session_state.messages.append({
                "role": "assistant",
                "content": assistant_reply
            })

            # Extract and save customer lead

            process_lead(business)

            if st.session_state.get("lead_saved_notice"):

                st.toast(
                    "Customer enquiry saved successfully!"
                )

                st.session_state.lead_saved_notice = False

        except Exception as error:

            st.error(
                "Gemini API error. Please check your API key, "
                "model availability, quota and internet connection. "
                f"Details: {error}"
            )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "Powered by Google Gemini 2.5 Flash | "
    "Universal Business AI Assistant"
        )
