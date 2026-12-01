"""PlacementPilot AI — run using: python -m streamlit run app.py"""
import hashlib

import streamlit as st

from placementpilot.ai_service import MAX_TEXT_CHARS
from placementpilot.api_client import (
    STATUSES, health, fetch_jobs, fetch_job_description, extract_resume_text,
    analyze_resume, analyze_job_requirements, match_skills, recommend_jobs,
    index_job_descriptions, index_policy_pdf, answer_knowledge_question,
    list_saved_jobs, save_job, update_status, remove_job, ask_career_agent,
)
from placementpilot.models import Job, StudentProfile
from placementpilot.recommendations import filter_jobs


st.set_page_config(page_title="PlacementPilot AI", page_icon="🎯", layout="wide")
st.title("🎯 PlacementPilot AI")
st.caption("Find jobs • Understand your resume • Match skills • Track applications")

# Both FastAPI and Streamlit must be running locally.
try:
    health()
except ValueError as exc:
    st.error(str(exc))
    st.stop()



@st.cache_data(ttl=600, show_spinner=False)
def cached_jobs():
    return fetch_jobs()


@st.cache_data(ttl=1800, show_spinner=False)
def cached_description(source: str, board: str, job_id: str) -> str:
    job = Job(source=source, board=board, job_id=job_id,
              company="", title="", location="", apply_url="")
    return fetch_job_description(job)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_requirements(description: str) -> dict:
    # Job descriptions are public; never cache private resume text here.
    return analyze_job_requirements(description).model_dump()


if "profile" not in st.session_state:
    st.session_state.profile = None
if "selected_job_key" not in st.session_state:
    st.session_state.selected_job_key = None
if "last_match" not in st.session_state:
    st.session_state.last_match = None
if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
if "rag_result" not in st.session_state:
    st.session_state.rag_result = None
if "agent_result" not in st.session_state:
    st.session_state.agent_result = None
# Keep resume data in persistent keys. Streamlit can discard widget keys
# when navigating to another sidebar page, but these are not widget keys.
if "resume_source_text" not in st.session_state:
    st.session_state.resume_source_text = ""
if "resume_reviewed_text" not in st.session_state:
    st.session_state.resume_reviewed_text = ""

page = st.sidebar.radio(
    "Navigation",
    ["Find Jobs", "Resume Analyzer", "AI Recommendations", "RAG Assistant", "Career Agent", "Match a Job", "Saved Jobs"],
)
st.sidebar.caption("Live job listings are from selected Greenhouse and Lever company boards.")


if page == "Find Jobs":
    st.header("Find jobs")
    with st.spinner("Fetching public job listings..."):
        jobs, errors = cached_jobs()

    for error in errors:
        st.warning(f"Job source unavailable: {error}")

    st.metric("Listings retrieved", len(jobs))
    role = st.text_input("Job role (optional)", placeholder="AI, Engineer, Data...")
    city = st.text_input("Location (optional)", placeholder="Pune, India, Remote...")

    matching = [
        job for job in jobs
        if role.strip().lower() in job.title.lower()
        and city.strip().lower() in job.location.lower()
    ]
    st.write(f"**{len(matching)} matching listings**")

    if not matching:
        st.info("No matching jobs from the configured boards. Try another role or location.")

    for job in matching[:30]:
        with st.container(border=True):
            st.subheader(job.title)
            st.write(f"**{job.company}** · {job.location} · {job.source}")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.link_button("View & Apply", job.apply_url)
            with col2:
                if st.button("Save Job", key=f"save_{job.key}"):
                    save_job(job)
                    st.success("Saved to your local tracker.")
            with col3:
                if st.button("Select for Matching", key=f"select_{job.key}"):
                    st.session_state.selected_job_key = job.key
                    st.success("Selected! Open 'Match a Job' in the sidebar.")

    if len(matching) > 30:
        st.caption("Showing the first 30 matches. Narrow your search for more specific results.")


elif page == "Resume Analyzer":
    st.header("Analyze a resume")
    st.info("The PDF is read locally. Clicking Analyze sends the reviewed text to Groq. "
            "Use a redacted or sample resume for testing. The profile stays in this browser session.")
    uploaded = st.file_uploader("Upload a PDF resume", type=["pdf"])

    if uploaded is not None:
        data = uploaded.getvalue()
        file_hash = hashlib.sha256(data).hexdigest()
        try:
            # The file hash may survive a navigation while the text-area
            # widget state is discarded. Keep source and reviewed text separately.
            if (st.session_state.get("resume_file_hash") != file_hash
                    or not st.session_state.resume_source_text):
                extracted_text = extract_resume_text(data)
                st.session_state.resume_source_text = extracted_text
                st.session_state.resume_reviewed_text = extracted_text
                st.session_state.resume_file_hash = file_hash
                st.session_state.resume_editor = extracted_text
            elif "resume_editor" not in st.session_state:
                # Recreate the editor after returning from another page.
                st.session_state.resume_editor = st.session_state.resume_reviewed_text

            if not st.session_state.resume_source_text.strip():
                st.warning("No readable text found. A scanned PDF may need OCR.")
            else:
                text = st.text_area(
                    "Review or redact text before sending to Groq",
                    key="resume_editor", height=300,
                )
                st.session_state.resume_reviewed_text = text
                st.caption(f"{len(text)} characters reviewed. "
                           f"At most {MAX_TEXT_CHARS} characters will be sent for analysis.")

                if st.button("Analyze Resume with AI", type="primary"):
                    with st.spinner("Extracting a structured profile..."):
                        try:
                            st.session_state.profile = analyze_resume(text).model_dump()
                            st.session_state.last_match = None
                            st.session_state.recommendations = None
                            st.session_state.agent_result = None
                            st.success("Resume analyzed successfully.")
                        except Exception as exc:
                            st.error(f"AI analysis failed: {exc}")
        except Exception as exc:
            st.error(f"Unable to process this PDF: {exc}")

    if st.session_state.profile:
        st.subheader("Student profile")
        st.json(st.session_state.profile)
        st.caption("AI-extracted facts should be checked against the original resume. "
                   "Research publications are kept separate from employment.")


elif page == "AI Recommendations":
    st.header("Automatic AI job recommendations")
    st.caption("Analyze your resume once, then screen multiple real jobs. "
               "Only the top candidates receive full Groq analysis to save free-tier requests.")

    if not st.session_state.profile:
        st.warning("First analyze a resume in the Resume Analyzer page.")
    else:
        profile = StudentProfile.model_validate(st.session_state.profile)
        st.write(f"Resume ready: **{len(profile.skills)} extracted skills**")
        with st.spinner("Loading available jobs..."):
            jobs, errors = cached_jobs()
        for error in errors:
            st.warning(f"Job source unavailable: {error}")

        role = st.text_input("Target job title", value="AI",
                             help="Leave blank to include all job titles from our configured boards.")
        location = st.text_input("Preferred location (optional)", value="",
                                 placeholder="Pune, Bengaluru, India, Remote")
        scan_limit = st.slider("Maximum job descriptions to screen", 3, 30, 12)
        ai_limit = st.slider("Maximum detailed AI analyses", 1, min(scan_limit, 8),
                             min(4, scan_limit))
        st.info("The initial screening checks where your resume skills appear in "
                "job descriptions. Only detailed AI analyses produce skill-coverage scores. "
                "Neither score nor screening determines hiring eligibility.")

        if st.button("Find & Rank Jobs", type="primary", disabled=not jobs):
            with st.spinner("Screening job descriptions and comparing requirements..."):
                st.session_state.recommendations = recommend_jobs(
                    skills=profile.skills,
                    role=role,
                    location=location,
                    scan_limit=scan_limit,
                    ai_limit=ai_limit,
                )
                st.session_state.recommendation_filters = (role, location)

        output = st.session_state.recommendations
        if output is not None:
            current_filters = (role, location)
            if st.session_state.get("recommendation_filters") != current_filters:
                st.caption("Filters have changed. Click Find & Rank Jobs to refresh results.")

            st.write(f"**{output['total_candidates']} jobs** match the title/location filters; "
                     f"**{output['screened_count']}** descriptions screened; "
                     f"**{len(output['ranked'])}** detailed AI matches available.")
            for error in output["errors"]:
                st.warning(error)

            if output["total_candidates"] == 0:
                st.info("No jobs match these filters on our configured boards. Try a shorter title or another location.")

            st.subheader("Ranked matches (analyzed by AI)")
            if not output["ranked"]:
                st.info("No detailed matches available. Try broadening filters or check API errors.")
            for position, item in enumerate(output["ranked"], start=1):
                job = item["job"]
                result = item["skill_result"]
                requirements = item["requirements"]
                score_text = "Not scored" if result["score"] is None else f"{result['score']}%"
                with st.container(border=True):
                    st.subheader(f"{position}. {job['title']} — {score_text} skills coverage")
                    st.write(f"**{job['company']}** · {job['location']} · {job['source']}")
                    st.write("✅ Verified:", ", ".join(result["matched"]) or "None")
                    st.write("⚠️ Not verified:", ", ".join(result["not_verified"]) or "None")
                    st.write("**Experience requirement:**",
                             requirements["experience_requirement"] or "Not specified")
                    st.write("**Education requirement:**",
                             requirements["education_requirement"] or "Not specified")
                    if requirements["other_requirements"]:
                        st.write("**Other conditions:**", ", ".join(requirements["other_requirements"]))
                    with st.expander("Full extracted requirements and matching evidence"):
                        st.json(requirements)
                        st.json(result)
                    st.link_button("View original job", job["apply_url"])
                    if st.button("Save this job", key=f"rec_save_{job['source']}_{job['board']}_{job['job_id']}"):
                        save_job(Job.model_validate(job))
                        st.success("Saved to your local tracker.")

            if output["preliminary"]:
                with st.expander(f"{len(output['preliminary'])} screened jobs without detailed AI scores"):
                    st.caption("Skill mentions here are NOT confirmed required skills.")
                    for item in output["preliminary"]:
                        job = item["job"]
                        st.write(f"**{job['company']} — {job['title']}** ({job['location']})")
                        st.write("Resume skills mentioned:", ", ".join(item["mentioned_skills"]) or "None found")
                        st.link_button("View posting", job["apply_url"])

            if output["not_screened"]:
                with st.expander(f"{len(output['not_screened'])} additional filtered jobs not yet screened"):
                    st.caption("Increase the screening limit to analyze more. These jobs are not ranked.")
                    for job in output["not_screened"]:
                        st.write(f"{job['company']} — {job['title']} ({job['location']})")
                        st.link_button("View posting", job["apply_url"])



elif page == "RAG Assistant":
    st.header("Career RAG Assistant — LangChain + Groq")
    st.caption(
        "Ask questions about indexed job descriptions and placement-policy PDFs. "
        "The assistant retrieves evidence from ChromaDB, then uses Groq to answer with sources."
    )

    # Keep knowledge-base maintenance on the same page rather than a separate
    # user-facing Knowledge Search screen. The stored ChromaDB index is preserved.
    with st.expander("📚 Manage knowledge base — Add jobs or PDFs", expanded=False):
        st.caption(
            "Indexing saves text and embeddings locally in data/chroma. "
            "It does not call Groq. Index only public jobs or non-sensitive PDFs. "
            "The first run may download the local embedding model."
        )

        st.subheader("Index job descriptions")
        role_filter = st.text_input("Job title filter", value="AI", key="rag_index_role")
        location_filter = st.text_input("Location (optional)", key="rag_index_location")
        index_limit = st.slider("Jobs to index", 1, 15, 5, key="rag_index_limit")

        if st.button("Index matching jobs", key="rag_index_jobs"):
            try:
                with st.spinner("Fetching descriptions and saving embeddings..."):
                    jobs, errors = cached_jobs()
                    for error in errors:
                        st.warning(f"Job source unavailable: {error}")
                    candidates = filter_jobs(jobs, role_filter, location_filter)
                    if candidates:
                        result = index_job_descriptions(candidates, limit=index_limit)
                    else:
                        result = None

                if result is None:
                    st.info("No jobs match these filters. Try a broader job title.")
                else:
                    st.success(
                        f"Indexed {result['indexed']} jobs "
                        f"into {result['chunks']} text chunks."
                    )
                    for error in result["errors"]:
                        st.warning(error)
                    if result["indexed"]:
                        # An earlier answer used the previous contents of the index.
                        st.session_state.rag_result = None
            except Exception:
                st.error(
                    "Job indexing failed. Check the API connection and "
                    "local ChromaDB dependencies."
                )

        st.divider()
        st.subheader("Index a placement-policy PDF")
        pdf = st.file_uploader(
            "Upload a public/sample placement-policy PDF",
            type=["pdf"],
            key="rag_pdf_upload",
        )
        st.caption("Text-based PDF only, up to 8 MB and 25 pages.")

        if st.button("Index PDF", disabled=pdf is None, key="rag_index_pdf"):
            try:
                with st.spinner("Creating embeddings from PDF text..."):
                    result = index_policy_pdf(pdf.name, pdf.getvalue())
                if result["pages"]:
                    st.success(
                        f"Indexed {result['pages']} readable pages "
                        f"({result['chunks']} text chunks)."
                    )
                    st.session_state.rag_result = None
                else:
                    st.warning("No readable text found. Scanned PDFs need OCR.")
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error("PDF indexing failed. Check the PDF format and ChromaDB.")

    st.subheader("Ask a question")
    st.info(
        "Only retrieved passages—not the entire database—are sent to Groq. "
        "Previously indexed job postings may have changed or closed."
    )

    rag_question = st.text_area(
        "Your question",
        placeholder="Which indexed jobs involve Python, RAG and vector databases?",
        height=100,
        key="rag_question",
    )
    source_choice = st.selectbox(
        "Documents to search",
        ["All indexed documents", "Jobs only", "Placement-policy PDFs only"],
        key="rag_source_choice",
    )
    source_kind = {
        "All indexed documents": "all",
        "Jobs only": "job",
        "Placement-policy PDFs only": "pdf",
    }[source_choice]
    rag_k = st.slider("Evidence passages", 1, 8, 5, key="rag_k")

    if st.button("Ask RAG Assistant", type="primary"):
        if not rag_question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving sources and generating an answer..."):
                try:
                    st.session_state.rag_result = answer_knowledge_question(
                        rag_question, k=rag_k, kind=source_kind
                    )
                except ValueError as exc:
                    st.session_state.rag_result = None
                    st.error(str(exc))
                except Exception:
                    st.session_state.rag_result = None
                    st.error(
                        "Unable to answer. Check your ChromaDB index, "
                        "Groq configuration and installed dependencies."
                    )

    result = st.session_state.rag_result
    if result is not None:
        st.subheader("AI answer")
        st.markdown(result["answer"])
        if result["sources"]:
            st.subheader("Supporting source passages")
            st.caption(
                "Source numbers are requested from the AI. Check them against "
                "the original evidence before relying on an answer."
            )
            for number, passage in enumerate(result["sources"], start=1):
                meta = passage["metadata"]
                title = meta.get("source_name", "Unknown source")
                heading = f"[{number}] {title}"
                if meta.get("kind") == "pdf":
                    heading += f" — page {meta.get('page', '?')}"
                with st.expander(heading):
                    st.write(passage["text"])
                    if meta.get("kind") == "job" and meta.get("url"):
                        st.link_button("Open original posting", meta["url"])
        else:
            st.caption("No indexed passages found. Add jobs or a PDF above and retry.")


elif page == "Career Agent":
    st.header("LangGraph Career Agent")
    st.caption(
        "Ask one question. Groq selects read-only tools, and LangGraph runs "
        "job search, skill comparison, knowledge retrieval or a preparation plan."
    )
    profile = st.session_state.profile
    skills = StudentProfile.model_validate(profile).skills if profile else []
    if skills:
        st.success(f"Resume profile available: {len(skills)} skills.")
    else:
        st.info("Optional: analyze your resume first for personalized skill comparisons.")

    role = st.text_input("Target job title (optional)", key="agent_role",
                         placeholder="AI Engineer, Data Analyst...")
    location = st.text_input("Preferred job location (optional)", key="agent_location",
                             placeholder="Pune, Bengaluru, Remote...")
    question = st.text_area(
        "Ask the career agent",
        key="agent_question",
        height=110,
        placeholder="Find AI jobs, compare them to my resume, and suggest what to study.",
    )
    st.caption(
        "The agent uses your question and resume skill names, not your full resume text. "
        "Job matching can analyze up to two postings and may make several Groq calls. "
        "It does not apply to jobs or change your saved applications."
    )

    if st.button("Run Career Agent", type="primary", key="run_agent"):
        if len(question.strip()) < 2:
            st.warning("Enter a question before running the agent.")
        else:
            with st.spinner("Choosing tools and preparing your answer..."):
                try:
                    st.session_state.agent_result = ask_career_agent(
                        question=question.strip(), skills=skills, role=role,
                        location=location,
                    )
                except ValueError as exc:
                    st.session_state.agent_result = None
                    st.error(str(exc))
                except Exception:
                    st.session_state.agent_result = None
                    st.error("Career agent failed. Check the FastAPI terminal.")

    result = st.session_state.agent_result
    if result is not None:
        st.subheader("Agent answer")
        st.markdown(result["answer"])
        for warning in result.get("warnings", []):
            st.warning(warning)
        if result.get("tools_used"):
            st.caption("Tools executed: " + " → ".join(result["tools_used"]))

        if result.get("jobs"):
            with st.expander(f"Retrieved job listings ({len(result['jobs'])})"):
                for job in result["jobs"]:
                    st.write(f"**{job['title']}** — {job['company']} · {job['location']}")
                    st.link_button(
                        f"Open job #{job['job_id']}", job["apply_url"],
                    )
        if result.get("matches"):
            with st.expander("Verified skill comparisons"):
                for item in result["matches"]:
                    match = item["skill_result"]
                    st.write(f"**{item['job']['title']}** — technical skill coverage: "
                             f"{match['score']}%" if match["score"] is not None else
                             f"**{item['job']['title']}** — no technical skill score")
                    st.write("Matched:", ", ".join(match["matched"]) or "None")
                    st.write("Not verified:", ", ".join(match["not_verified"]) or "None")
                st.caption("This is explicit technical skill coverage, not hiring eligibility.")
        if result.get("study_steps"):
            with st.expander("Suggested study steps"):
                for index, step in enumerate(result["study_steps"], 1):
                    st.write(f"{index}. {step}")
        if result.get("sources"):
            with st.expander("Indexed evidence (citations)"):
                for index, source in enumerate(result["sources"], 1):
                    meta = source.get("metadata", {})
                    st.write(f"**[{index}] {meta.get('source_name', 'Source')}**")
                    st.write(source["text"])
                    if meta.get("kind") == "job" and meta.get("url"):
                        st.link_button(
                            f"Open source [{index}]", meta["url"],
                        )

elif page == "Match a Job":
    st.header("Match your profile to a job")
    if not st.session_state.profile:
        st.warning("First upload and analyze a resume in 'Resume Analyzer'.")
    else:
        profile = StudentProfile.model_validate(st.session_state.profile)
        st.write("Profile ready:", len(profile.skills), "identified skills")

        with st.spinner("Loading jobs..."):
            jobs, errors = cached_jobs()
        for error in errors:
            st.warning(f"Job source unavailable: {error}")

        if not jobs:
            st.info("No jobs are currently available from the configured sources.")
        else:
            selected_idx = next(
                (i for i, job in enumerate(jobs) if job.key == st.session_state.selected_job_key),
                0,
            )
            selected_job = st.selectbox(
                "Choose a real job",
                options=jobs,
                index=selected_idx,
                format_func=lambda job: f"{job.company} — {job.title} ({job.location})",
            )
            st.link_button("View full original posting", selected_job.apply_url)

            if st.button("Analyze Job & Match Skills", type="primary"):
                try:
                    with st.spinner("Reading requirements and running the AI analysis..."):
                        description = cached_description(
                            selected_job.source, selected_job.board, selected_job.job_id
                        )
                        if not description.strip():
                            st.warning("This job has no readable description.")
                        else:
                            requirements = analyze_job_requirements(description)
                            result = match_skills(profile.skills, requirements.required_skills)
                            st.session_state.last_match = {
                                "job_key": selected_job.key,
                                "requirements": requirements.model_dump(),
                                "result": result,
                            }
                except Exception as exc:
                    st.error(f"Job analysis failed: {exc}")

            saved_match = st.session_state.last_match
            if saved_match and saved_match["job_key"] == selected_job.key:
                result = saved_match["result"]
                requirements = saved_match["requirements"]
                st.subheader("Matching results")
                if result["score"] is None:
                    st.info("No mandatory technical skills were extracted, so no score is available.")
                else:
                    st.metric("Technical skill coverage", f"{result['score']}%")
                st.caption("Coverage is based on explicit skill evidence, not hiring probability or eligibility.")

                st.markdown("**Verified skills**")
                if result["matched"]:
                    for req in result["matched"]:
                        st.write(f"✅ {req} — evidence: {result['evidence'][req]}")
                else:
                    st.write("None verified by the extracted skills list.")

                st.markdown("**Not verified in profile**")
                for req in result["not_verified"]:
                    st.write(f"⚠️ {req}")
                if not result["not_verified"]:
                    st.write("No unverified technical skills among those extracted.")

                st.markdown("**Other eligibility checks — review manually**")
                st.write("Experience:", requirements["experience_requirement"] or "Not specified")
                st.write("Education:", requirements["education_requirement"] or "Not specified")
                if requirements["other_requirements"]:
                    st.write("Other requirements:", ", ".join(requirements["other_requirements"]))
                with st.expander("Full extracted job requirements"):
                    st.json(requirements)
                st.warning("A strong skills score does not override experience, "
                           "education, location, or other eligibility requirements.")


elif page == "Saved Jobs":
    st.header("Application tracker (local demo)")
    st.caption("Stored in local SQLite. This version has no user accounts; "
               "do not deploy it as a shared multi-user tracker yet.")
    saved = list_saved_jobs()
    if not saved:
        st.info("No saved jobs yet. Open Find Jobs and click Save Job.")

    for item in saved:
        with st.container(border=True):
            st.subheader(item["title"])
            st.write(f"{item['company']} · {item['location']} · {item['source']}")
            st.link_button("View & Apply", item["apply_url"])
            with st.form(f"job_form_{item['job_key']}"):
                status = st.selectbox(
                    "Application status", STATUSES,
                    index=STATUSES.index(item["status"]),
                )
                col1, col2 = st.columns(2)
                with col1:
                    update_clicked = st.form_submit_button("Update Status")
                with col2:
                    remove_clicked = st.form_submit_button("Remove Saved Job")
                if update_clicked:
                    update_status(item["job_key"], status)
                    st.success("Status updated.")
                    st.rerun()
                if remove_clicked:
                    remove_job(item["job_key"])
                    st.rerun()
