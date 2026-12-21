"""
app.py — Streamlit Web Interface
RegulaBot | AI-Powered Regulatory Compliance Gap Analyser

UI Layout:
  Left panel:
    - PDF upload widget (custom policy or regulation document)
    - Dropdown to select pre-indexed regulation
  Right panel:
    - Query text input
    - Submit button
    - Structured response with highlighted gap findings

Run:
  streamlit run app.py
"""

from policy_input import display_text, extract_policy

import streamlit as st
from dotenv import load_dotenv

from ingestion import load_and_chunk
from query_engine import run_compliance_query
from vectorstore import index_exists, list_available_indexes

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RegulaBot — Compliance Gap Analyser",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Regulation display names
# ---------------------------------------------------------------------------
REGULATION_LABELS = {
    "gdpr":        "GDPR (2018) — Data Protection & Privacy",
    "mifid_ii":    "MiFID II — Markets in Financial Instruments",
    "fca_sysc_13": "FCA SYSC 13 — Operational Risk & IT Security",
    "pci_dss_v4":  "PCI-DSS v4.0 — Payment Card Security",
    "nist_csf_v2": "NIST CSF v2.0 — Cybersecurity Framework",
}

SEVERITY_COLOURS = {
    "CRITICAL": "#C0392B",
    "HIGH":     "#E67E22",
    "MEDIUM":   "#F39C12",
    "LOW":      "#27AE60",
}

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1A252F 0%, #2C3E50 100%);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; }
    .main-header p  { color: #BDC3C7; margin: 0.3rem 0 0; font-size: 0.95rem; }

    /* Response sections — explicit colours for both light and dark mode */
    .compliant-box {
        background: #1A4731 !important; border-left: 4px solid #2ECC71;
        padding: 1rem 1.2rem; border-radius: 4px; margin: 0.8rem 0;
        color: #EAFAF1 !important;
    }
    .compliant-box * { color: #EAFAF1 !important; }

    .noncompliant-box {
        background: #4A1010 !important; border-left: 4px solid #E74C3C;
        padding: 1rem 1.2rem; border-radius: 4px; margin: 0.8rem 0;
        color: #FDECEA !important;
    }
    .noncompliant-box * { color: #FDECEA !important; }

    .actions-box {
        background: #0D2D4A !important; border-left: 4px solid #3498DB;
        padding: 1rem 1.2rem; border-radius: 4px; margin: 0.8rem 0;
        color: #EBF5FB !important;
    }
    .actions-box * { color: #EBF5FB !important; }

    .section-title {
        font-weight: 700; font-size: 1rem; margin-bottom: 0.5rem;
    }

    /* Chunk card */
    .chunk-card {
        background: #1E2A35 !important; border: 1px solid #3D5166;
        border-radius: 6px; padding: 0.8rem 1rem; margin: 0.4rem 0;
        font-size: 0.85rem; color: #D0D8E0 !important;
    }
    .chunk-meta { color: #8FA8C0 !important; font-size: 0.78rem; margin-bottom: 0.3rem; }

    /* Status badges */
    .badge-ok      { background:#27AE60; color:white; padding:2px 10px; border-radius:12px; font-size:0.8rem; }
    .badge-missing { background:#95A5A6; color:white; padding:2px 10px; border-radius:12px; font-size:0.8rem; }

    /* Sidebar */
    .sidebar-section { margin-bottom: 1.2rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper: parse GPT response into sections
# ---------------------------------------------------------------------------
def parse_response_sections(response_text: str) -> dict:
    """Split GPT response into the 3 structured sections."""
    sections = {"compliant": "", "noncompliant": "", "actions": "", "raw": response_text}

    lines = response_text.split("\n")
    current = None
    buffer  = []

    for line in lines:
        upper = line.strip().upper()
        if "1. COMPLIANT AREAS" in upper or "COMPLIANT AREAS" in upper and "NON" not in upper:
            if current and buffer:
                sections[current] = "\n".join(buffer).strip()
            current = "compliant"
            buffer  = []
        elif "2. NON-COMPLIANT AREAS" in upper or "NON-COMPLIANT AREAS" in upper:
            if current and buffer:
                sections[current] = "\n".join(buffer).strip()
            current = "noncompliant"
            buffer  = []
        elif "3. RECOMMENDED ACTIONS" in upper or "RECOMMENDED ACTIONS" in upper:
            if current and buffer:
                sections[current] = "\n".join(buffer).strip()
            current = "actions"
            buffer  = []
        elif current:
            buffer.append(line)

    if current and buffer:
        sections[current] = "\n".join(buffer).strip()

    return sections


# ---------------------------------------------------------------------------
# Helper: render parsed response
# ---------------------------------------------------------------------------
def render_response(sections: dict) -> None:
    """Render the structured compliance response with coloured sections."""
    if not all(sections[key] for key in ("compliant", "noncompliant", "actions")):
        st.warning("The answer was incomplete or used unexpected headings. Review the original text below.")
        st.text(sections["raw"])
        return
    if sections["compliant"]:
        st.markdown(f"""
        <div class="compliant-box">
            <div class="section-title">✅ 1. Compliant Areas</div>
            <div>{display_text(sections['compliant']).replace(chr(10), '<br>')}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="compliant-box">
            <div class="section-title">✅ 1. Compliant Areas</div>
            <div><em>No compliant areas identified for this query.</em></div>
        </div>
        """, unsafe_allow_html=True)

    if sections["noncompliant"]:
        st.markdown(f"""
        <div class="noncompliant-box">
            <div class="section-title">❌ 2. Non-Compliant Areas</div>
            <div>{display_text(sections['noncompliant']).replace(chr(10), '<br>')}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="noncompliant-box">
            <div class="section-title">❌ 2. Non-Compliant Areas</div>
            <div><em>No non-compliant areas identified.</em></div>
        </div>
        """, unsafe_allow_html=True)

    if sections["actions"]:
        st.markdown(f"""
        <div class="actions-box">
            <div class="section-title">🔧 3. Recommended Actions</div>
            <div>{display_text(sections['actions']).replace(chr(10), '<br>')}</div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def main():
    # -- Header -----------------------------------------------------------
    st.markdown("""
    <div class="main-header">
        <h1>⚖️ RegulaBot</h1>
        <p>AI-Powered Regulatory Compliance Gap Analyser &nbsp;·&nbsp;
           GPT-4o &nbsp;·&nbsp; FAISS Semantic Search &nbsp;·&nbsp;
           GDPR · MiFID II · FCA SYSC 13 · PCI-DSS v4.0 · NIST CSF v2.0</p>
    </div>
    """, unsafe_allow_html=True)

    # -- Layout: left sidebar + main content ------------------------------
    left_col, right_col = st.columns([1, 2])

    with left_col:
        st.subheader("Configuration")

        # -- Regulation selector ------------------------------------------
        st.markdown("**Select Regulation**")
        available = list_available_indexes()

        if available:
            reg_options = {
                REGULATION_LABELS.get(r, r): r for r in available
            }
            selected_label = st.selectbox(
                "Pre-indexed regulations",
                options=list(reg_options.keys()),
                help="These regulations are pre-indexed and ready to query.",
            )
            selected_reg = reg_options[selected_label]
        else:
            st.warning(
                "No indexes built yet. "
                "Run `python vectorstore.py pci_dss_v4` to build one first."
            )
            selected_reg = None

        # -- Show index status --------------------------------------------
        st.markdown("**Index Status**")
        for key, label in REGULATION_LABELS.items():
            exists = index_exists(key)
            badge  = '<span class="badge-ok">Ready</span>' if exists else '<span class="badge-missing">Not built</span>'
            short  = label.split(" — ")[0]
            st.markdown(f"{short} &nbsp; {badge}", unsafe_allow_html=True)

        st.divider()

        # -- PDF Upload ---------------------------------------------------
        st.markdown("**Upload Policy Document (Optional)**")
        uploaded_pdf = st.file_uploader(
            "Upload your internal policy PDF to evaluate it against the selected regulation",
            type=["pdf"],
            help="Upload an internal security policy, data protection policy, or any document you want to check for compliance gaps.",
        )

        st.divider()

        # -- Policy text box ----------------------------------------------
        st.markdown("**Or paste policy text directly**")
        policy_text = st.text_area(
            "Internal policy text",
            placeholder="Paste your policy text here, e.g.:\n\n'Our organisation requires 12-character passwords. All data in transit is encrypted using TLS 1.2 or higher...'",
            height=200,
        )

    with right_col:
        st.subheader("Compliance Query")

        # -- Query input --------------------------------------------------
        query = st.text_area(
            "What do you want to check?",
            placeholder="Examples:\n• Does our password policy comply with PCI-DSS requirements?\n• Are we meeting GDPR Article 32 security obligations?\n• What operational risk controls does FCA SYSC 13 require?",
            height=120,
            key="review_question",
        )

        # -- Example queries ----------------------------------------------
        with st.expander("Example queries"):
            examples = [
                "Does our password policy comply with PCI-DSS requirements?",
                "What encryption standards are required under GDPR Article 32?",
                "Does our incident response procedure meet NIST CSF requirements?",
                "What access control requirements exist under FCA SYSC 13?",
                "Are we compliant with MiFID II transaction reporting obligations?",
                "What vulnerability management controls does PCI-DSS require?",
            ]
            for ex in examples:
                st.button(ex, key=ex, on_click=st.session_state.update,
                          args=({"review_question": ex},))

        # -- Submit -------------------------------------------------------
        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            submitted = st.button("Analyse", type="primary", use_container_width=True)
        with col_info:
            st.caption("Up to five excerpts, your question and policy text go to OpenAI. Use approved data only. Review the evidence before drawing conclusions.")

        st.divider()

        # -- Results area -------------------------------------------------
        if submitted:
            if not query.strip():
                st.error("Please enter a compliance query.")
            elif not selected_reg:
                st.error("No regulation indexes available. Build an index first.")
            else:
                with st.spinner("Retrieving relevant clauses and analysing compliance..."):

                    # Handle uploaded PDF
                    final_policy = policy_text

                    if uploaded_pdf is not None:
                        try:
                            uploaded_text, truncated = extract_policy(uploaded_pdf.getvalue(), load_and_chunk)
                        except Exception:
                            st.error("Could not read the policy. Check that the PDF contains selectable text.")
                            return
                        if truncated:
                            st.warning("Only the first 30 extracted chunks of this policy were included.")
                        final_policy = uploaded_text + "\n\n" + policy_text

                    result = run_compliance_query(
                        query=query,
                        regulation_name=selected_reg,
                        policy_text=final_policy,
                    )

                if result.get("error"):
                    st.error(f"Analysis failed: {result['response']}")
                else:
                    # -- Parse and render response ------------------------
                    sections = parse_response_sections(result["response"])

                    st.markdown(f"""
                    **Query:** {query}
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    **Regulation:** {REGULATION_LABELS.get(selected_reg, selected_reg)}
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    **Model:** {result['model']}
                    """)

                    render_response(sections)

                    # -- Raw response toggle ------------------------------
                    with st.expander("Raw GPT-4o Response"):
                        st.text(result["response"])

                    # -- Retrieved regulation chunks ----------------------
                    with st.expander(f"Retrieved Regulation Excerpts ({len(result['retrieved_chunks'])} chunks)"):
                        for i, chunk in enumerate(result["retrieved_chunks"], 1):
                            st.markdown(f"""
                            <div class="chunk-card">
                                <div class="chunk-meta">
                                    Excerpt {i} &nbsp;·&nbsp;
                                    {display_text(chunk.metadata.get('source', 'unknown'))} &nbsp;·&nbsp;
                                    Page {display_text(chunk.metadata.get('page', '?'))}
                                </div>
                                {display_text(chunk.page_content)}
                            </div>
                            """, unsafe_allow_html=True)

        else:
            # Empty state
            st.markdown("""
            <div style="text-align:center; padding: 3rem; color: #95A5A6;">
                <h3>Enter a compliance query to begin</h3>
                <p>Select a regulation, optionally upload your policy,<br>
                then ask a natural language compliance question.</p>
            </div>
            """, unsafe_allow_html=True)

    # -- Footer -----------------------------------------------------------
    st.divider()
    st.caption(
        "RegulaBot · MSc Computer Networking & Cybersecurity · London Metropolitan University · "
        "Standards: GDPR · MiFID II · FCA SYSC 13 · PCI-DSS v4.0 · NIST CSF v2.0"
    )


if __name__ == "__main__":
    main()
