#!/usr/bin/env python
# coding: utf-8

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain.memory import ConversationBufferMemory
import datetime
import warnings
warnings.filterwarnings('ignore')

# =========================
# App config and constants
# =========================

st.set_page_config(page_title="French Grammar Tutor - Agentic AI", page_icon="🇫🇷", layout="centered")

TOPIC_CATALOG = [
    "Pronoms sujets",
    "Verbe être et avoir",
    "Présent de l'indicatif",
    "Articles définis et indéfinis",
    "Adjectifs possessifs",
    "Négation: ne...pas",
    "Passé composé",
    "Imparfait",
    "Futur simple",
    "Pronoms objets directs et indirects",
    "Adjectifs et accord",
    "Prépositions de temps: depuis, pendant, il y a",
    "Questions: inversion, est-ce que",
    "Conditionnel présent",
    "Subjonctif présent"
]

LEVELS = ["beginner", "intermediate", "advanced"]

# =========================
# Secrets and model init
# =========================

groq_api_key = st.secrets.get("GROQ_API_KEY", "")

if not groq_api_key:
    st.error("❌ GROQ_API_KEY missing in secrets. Add it in Streamlit Settings.")
    st.stop()

# Two agents: teacher and coach
teacher_agent = ChatGroq(api_key=groq_api_key, model_name="llama-3.3-70b-versatile")
coach_agent = ChatGroq(api_key=groq_api_key, model_name="llama-3.3-70b-versatile")

# =========================
# Session state
# =========================

def init_state():
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(return_messages=True)
    if "student_level" not in st.session_state:
        st.session_state.student_level = "beginner"
    if "topics_covered" not in st.session_state:
        st.session_state.topics_covered = []
    if "progress" not in st.session_state:
        # topic -> difficulty status
        st.session_state.progress = {}
    if "last_mistakes" not in st.session_state:
        st.session_state.last_mistakes = []
    if "today_plan" not in st.session_state:
        st.session_state.today_plan = None
    if "last_lesson_date" not in st.session_state:
        st.session_state.last_lesson_date = None

init_state()

# =========================
# Utility functions
# =========================

def select_next_topic(level, covered):
    # Simple heuristic: pick first not covered, skew by level
    pool = [t for t in TOPIC_CATALOG if t not in covered]
    if not pool:
        return None
    # Level-based prioritization
    if level == "beginner":
        priority = [
            "Pronoms sujets",
            "Verbe être et avoir",
            "Présent de l'indicatif",
            "Articles définis et indéfinis",
            "Négation: ne...pas",
            "Adjectifs possessifs",
        ]
    elif level == "intermediate":
        priority = [
            "Passé composé",
            "Imparfait",
            "Pronoms objets directs et indirects",
            "Prépositions de temps: depuis, pendant, il y a",
            "Questions: inversion, est-ce que",
            "Adjectifs et accord",
        ]
    else:
        priority = [
            "Futur simple",
            "Conditionnel présent",
            "Subjonctif présent",
        ]
    for p in priority:
        if p in pool:
            return p
    return pool[0]

def build_lesson_plan_prompt(student_level, previous_topics, next_topic, last_mistakes):
    mistakes_text = "; ".join(last_mistakes) if last_mistakes else "Aucune erreur spécifique notée."
    previous_text = ", ".join(previous_topics) if previous_topics else "Aucun sujet précédemment couvert."
    return f"""
You are a native French grammar tutor with an autonomous teaching module.
Create a coherent, goal-oriented lesson plan for the next session.

Constraints:
- Student level: {student_level}
- Previously covered topics: {previous_text}
- Next target topic: {next_topic}
- Mistakes to review: {mistakes_text}

Return a structured plan with:
1) Lesson objective in French
2) Short explanation and 3–4 example sentences in French
3) 4–6 exercises (varied formats) in French
4) Common mistakes and how to avoid them (French)
5) Suggested pacing and difficulty adaptation (French)
6) English translation of the plan
7) Indicate register (formal or informal) for examples
"""

def build_teacher_prompt(user_input, student_level):
    return f"""
You are a native French grammar expert tutoring a student.

Task:
1. Provide a clear answer in French to the student's question.
2. Give a brief grammar explanation in French.
3. Provide an English translation of your full response.
4. If vocabulary is involved, include 2–3 synonyms.
5. Offer alternative phrasing conveying the same meaning.
6. List common learner mistakes or misconceptions to avoid.
7. Indicate whether the phrasing is formal or informal.

Context:
- Student level: {student_level}

Question:
{user_input}
"""

def build_coach_prompt(context_note=""):
    return f"""
You are a supportive study coach for a French learner.
Encourage the student, give practical study tips, and nudge next steps.
Keep it concise, warm, and actionable.
{context_note}
"""

def update_progress(topic, result_label):
    # result_label in {"struggled", "ok", "mastered"}
    st.session_state.progress[topic] = result_label

def record_mistakes(mistakes):
    if mistakes:
        st.session_state.last_mistakes = mistakes[-5:]

def proactively_prepare_lesson():
    today = datetime.date.today().isoformat()
    if st.session_state.last_lesson_date == today and st.session_state.today_plan:
        return  # already prepared
    next_topic = select_next_topic(st.session_state.student_level, st.session_state.topics_covered)
    if not next_topic:
        st.session_state.today_plan = "Tous les sujets prévus ont été couverts. Passons à une révision globale et à des productions écrites."
        st.session_state.last_lesson_date = today
        return
    prompt = build_lesson_plan_prompt(
        st.session_state.student_level,
        st.session_state.topics_covered,
        next_topic,
        st.session_state.last_mistakes
    )
    plan = teacher_agent.invoke([HumanMessage(content=prompt)]).content
    st.session_state.today_plan = {"topic": next_topic, "text": plan}
    st.session_state.last_lesson_date = today

# =========================
# Sidebar controls
# =========================

with st.sidebar:
    st.markdown("## Tutor settings")
    level = st.selectbox("Student level", LEVELS, index=LEVELS.index(st.session_state.student_level))
    if level != st.session_state.student_level:
        st.session_state.student_level = level

    if st.button("Reset progress"):
        st.session_state.topics_covered = []
        st.session_state.progress = {}
        st.session_state.last_mistakes = []
        st.session_state.today_plan = None
        st.session_state.last_lesson_date = None
        st.success("Progress reset.")

    st.markdown("## Status")
    st.write(f"Topics covered: {', '.join(st.session_state.topics_covered) if st.session_state.topics_covered else 'None'}")
    if st.session_state.progress:
        st.write("Progress by topic:")
        for k, v in st.session_state.progress.items():
            st.write(f"- {k}: {v}")

# =========================
# Main UI
# =========================

st.title("👩‍🏫 French Grammar Tutor — Agentic AI")

terminate = st.button("🛑 End conversation")
if terminate:
    st.success("Conversation ended. Merci beaucoup!")
    st.stop()

# Proactive lesson preparation
proactively_prepare_lesson()

# Show today's plan
st.markdown("### Today’s autonomous lesson plan")
if isinstance(st.session_state.today_plan, dict):
    st.info(f"Topic: {st.session_state.today_plan['topic']}")
    st.write(st.session_state.today_plan["text"])
else:
    st.write(st.session_state.today_plan or "Plan loading...")

# Review block based on last mistakes
if st.session_state.last_mistakes:
    st.markdown("### Quick review of recent mistakes")
    review_prompt = f"""
Provide a short, focused review in French of these mistakes:
{'; '.join(st.session_state.last_mistakes)}

Include 3 corrective examples and a one-paragraph explanation.
Then provide a brief English translation.
Indicate register for the examples.
"""
    review_resp = teacher_agent.invoke([HumanMessage(content=review_prompt)]).content
    st.write(review_resp)

# Student question
st.markdown("### Student question")
student_input = st.text_input("👨‍🎓 Posez votre question sur la grammaire française")

if student_input:
    st.session_state.memory.chat_memory.add_user_message(student_input)
    teacher_prompt = build_teacher_prompt(student_input, st.session_state.student_level)
    try:
        response = teacher_agent.invoke([HumanMessage(content=teacher_prompt)])
        st.markdown("### Teacher’s response")
        st.write(response.content)

        # Simple extraction of mistakes and topic hinting (heuristic)
        # In a real app, use structured output parsing.
        possible_mistakes = []
        for key in ["Erreur", "Mistake", "Common mistake", "Piège"]:
            if key.lower() in response.content.lower():
                possible_mistakes.append("Erreurs relevées dans l’explication")
        record_mistakes(possible_mistakes)

        follow_up = coach_agent.invoke([HumanMessage(content=build_coach_prompt("Invite the student to try 2 exercises from today’s plan."))])
        st.markdown("### Coach’s encouragement")
        st.write(follow_up.content)

    except Exception as e:
        st.error(f"❌ Model error: {e}")

# Exercise practice block
st.markdown("### Practice exercises")
exercise_input = st.text_area("✍️ Write your answer or two sentences using today’s topic")

if st.button("Submit exercise"):
    if not exercise_input.strip():
        st.warning("Please enter your exercise answer.")
    else:
        topic = st.session_state.today_plan["topic"] if isinstance(st.session_state.today_plan, dict) else "Révision générale"
        eval_prompt = f"""
You are a meticulous French grammar teacher. Evaluate the student's answer:

Topic: {topic}
Answer:
{exercise_input}

Return:
1) Brief assessment in French
2) Corrections with examples in French
3) One-paragraph English explanation
4) Register note (formal or informal)
5) Give a single label from: struggled, ok, mastered
"""
        try:
            eval_resp = teacher_agent.invoke([HumanMessage(content=eval_prompt)]).content
            st.markdown("### Evaluation")
            st.write(eval_resp)

            # Heuristic label detection
            label = "ok"
            for candidate in ["struggled", "mastered", "ok"]:
                if candidate in eval_resp.lower():
                    label = candidate
                    break
            update_progress(topic, label)

            # If label struggled, keep topic for next time; else mark covered
            if label != "struggled":
                if isinstance(st.session_state.today_plan, dict):
                    top = st.session_state.today_plan["topic"]
                    if top not in st.session_state.topics_covered:
                        st.session_state.topics_covered.append(top)
                st.success(f"Progress updated: {topic} -> {label}")
            else:
                st.info("We’ll reinforce this topic in the next lesson.")

        except Exception as e:
            st.error(f"❌ Evaluation error: {e}")

# Final nudge
st.markdown("### Next steps")
nudge = coach_agent.invoke([HumanMessage(content=build_coach_prompt("Suggest a short homework task tied to the topic, and a way to self-check tomorrow."))]).content
st.write(nudge)
