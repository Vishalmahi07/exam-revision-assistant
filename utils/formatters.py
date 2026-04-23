import streamlit as st


def render_revision_plan(plan_data: dict):
    """Render the revision plan in Streamlit."""
    subject = plan_data.get("subject", "Your Subject")
    total_days = plan_data.get("total_days", len(plan_data.get("plan", [])))
    plan = plan_data.get("plan", [])

    st.markdown(f"### {subject} — {total_days}-Day Revision Plan")
    st.markdown("---")

    for day in plan:
        with st.expander(f"📅 Day {day['day']} — {day['focus']}  ({day.get('duration', '')})", expanded=(day['day'] == 1)):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown("**Subtopics to cover:**")
                for sub in day.get("subtopics", []):
                    st.markdown(f"- {sub}")
            with col2:
                st.info(f"💡 **Tip:** {day.get('study_tip', '')}")


def render_flashcards(flashcard_data: dict):
    """Render flashcards with interactive flip simulation using session state."""
    cards = flashcard_data.get("flashcards", [])
    total = len(cards)

    if total == 0:
        st.warning("No flashcards generated.")
        return

    # Session state for current card index and flip state
    if "fc_index" not in st.session_state:
        st.session_state.fc_index = 0
    if "fc_flipped" not in st.session_state:
        st.session_state.fc_flipped = False

    idx = st.session_state.fc_index
    card = cards[idx]

    st.markdown(f"**Card {idx + 1} of {total}**")

    # Progress bar
    st.progress((idx + 1) / total)

    # Card display
    if not st.session_state.fc_flipped:
        st.markdown(
            f"""
            <div style="background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 12px;
                        padding: 2rem; text-align: center; min-height: 160px;
                        display: flex; flex-direction: column; justify-content: center;">
                <p style="color: #6c757d; font-size: 13px; margin-bottom: 8px;">CONCEPT</p>
                <p style="font-size: 20px; font-weight: 600; color: #212529;">{card['front']}</p>
                <p style="color: #adb5bd; font-size: 12px; margin-top: 12px;">Click "Reveal Answer" to see explanation</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="background: #e8f4f8; border: 1px solid #b8d4e8; border-radius: 12px;
                        padding: 2rem; text-align: center; min-height: 160px;
                        display: flex; flex-direction: column; justify-content: center;">
                <p style="color: #0077b6; font-size: 13px; margin-bottom: 8px;">EXPLANATION</p>
                <p style="font-size: 16px; color: #212529; line-height: 1.6;">{card['back']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Controls
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.fc_index -= 1
            st.session_state.fc_flipped = False
            st.rerun()
    with col2:
        label = "🙈 Hide Answer" if st.session_state.fc_flipped else "👁 Reveal Answer"
        if st.button(label, use_container_width=True):
            st.session_state.fc_flipped = not st.session_state.fc_flipped
            st.rerun()
    with col3:
        if st.button("Next →", disabled=(idx == total - 1), use_container_width=True):
            st.session_state.fc_index += 1
            st.session_state.fc_flipped = False
            st.rerun()


def render_quiz(quiz_data: dict):
    """Render interactive quiz with scoring."""
    questions = quiz_data.get("quiz", [])
    total = len(questions)

    if total == 0:
        st.warning("No quiz questions generated.")
        return

    # Initialize session state for quiz
    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = {}
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False

    if st.session_state.quiz_submitted:
        _render_quiz_results(questions)
        if st.button("🔄 Retake Quiz"):
            st.session_state.quiz_answers = {}
            st.session_state.quiz_submitted = False
            st.rerun()
        return

    st.markdown(f"Answer all {total} questions, then click **Submit Quiz**.")
    st.markdown("---")

    for q in questions:
        qid = str(q["id"])
        q_type = q.get("type", "mcq")
        options = q.get("options", {})

        st.markdown(f"**Q{q['id']}.** {q['question']}")

        if q_type == "truefalse":
            badge = "🔵 True / False"
        else:
            badge = "🟣 Multiple Choice"
        st.caption(badge)

        option_labels = [f"{k}) {v}" for k, v in options.items()]
        option_keys = list(options.keys())

        selected = st.radio(
            label=f"q_{qid}",
            options=option_labels,
            index=None,
            label_visibility="collapsed",
            key=f"q_{qid}"
        )

        if selected:
            # Extract letter (e.g. "A") from "A) option text"
            selected_key = selected.split(")")[0].strip()
            st.session_state.quiz_answers[qid] = selected_key

        st.markdown("---")

    answered_count = len(st.session_state.quiz_answers)
    st.caption(f"Answered: {answered_count}/{total}")

    if st.button("✅ Submit Quiz", type="primary", disabled=(answered_count < total)):
        st.session_state.quiz_submitted = True
        st.rerun()


def _render_quiz_results(questions: list):
    """Show results after quiz submission."""
    answers = st.session_state.quiz_answers
    score = 0

    for q in questions:
        qid = str(q["id"])
        user_ans = answers.get(qid, "")
        correct = q.get("correct_answer", "")
        if user_ans == correct:
            score += 1

    pct = int((score / len(questions)) * 100)

    # Score summary
    if pct >= 80:
        emoji, msg = "🎉", "Excellent! You're well prepared."
    elif pct >= 60:
        emoji, msg = "👍", "Good effort! Review the questions you missed."
    else:
        emoji, msg = "📖", "Keep studying — you'll get there!"

    col1, col2, col3 = st.columns(3)
    col1.metric("Score", f"{score}/{len(questions)}")
    col2.metric("Percentage", f"{pct}%")
    col3.metric("Status", msg.split("!")[0])

    st.markdown(f"### {emoji} {msg}")
    st.markdown("---")

    # Detailed review
    st.markdown("#### Question Review")
    for q in questions:
        qid = str(q["id"])
        user_ans = answers.get(qid, "")
        correct = q.get("correct_answer", "")
        is_correct = user_ans == correct
        options = q.get("options", {})

        with st.expander(f"{'✅' if is_correct else '❌'} Q{q['id']}: {q['question'][:60]}..."):
            st.markdown(f"**Your answer:** {user_ans}) {options.get(user_ans, 'Not answered')}")
            if not is_correct:
                st.markdown(f"**Correct answer:** {correct}) {options.get(correct, '')}")
            st.info(f"💡 {q.get('explanation', '')}")
