"""Локальный интерфейс CEFR для одного предложения или отрывка."""

import hashlib
import io
import logging
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import pysbd
import streamlit as st
from lingua import Language, LanguageDetectorBuilder
from wordfreq import zipf_frequency

from cefr import JOINT_PATH as MODEL_PATH, LEVELS, predict_bundle
from joint_features import predict as predict_joint

SENTENCE = "Предложение"
TEXT = "Текст"
LANGUAGE_HINT = ("Язык короткого фрагмента неясен. Если это английский текст, "
                 "подтвердите язык и продолжите анализ.")
MODEL_ERROR = "Не удалось получить прогноз модели. Проверьте локальный файл модели и попробуйте ещё раз."
MARGIN = 0.10
HISTORY_LIMIT = 20
LOGGER = logging.getLogger("cefr.app")
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False
COMPARISON_LANGUAGES = ("es", "fr", "de", "it", "pt", "nl")
WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
STYLE_PATH = Path(__file__).with_name("app_style.css")


@st.cache_resource(show_spinner=False)
def detector():
    return LanguageDetectorBuilder.from_all_languages().build()


@st.cache_resource(show_spinner=False)
def load_model(file_version):
    # Загружаем только локальный файл, созданный командой обучения проекта.
    content = MODEL_PATH.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    bundle = joblib.load(io.BytesIO(content))
    LOGGER.info("CEFR model_loaded model_version=%s file_version=%s sha256=%s",
                bundle["config"]["variant"], file_version, digest)
    return bundle


def language_evidence(text):
    scores = detector().compute_language_confidence_values(text)
    return scores[0].language, scores[0].value - scores[1].value


def language_decision(text):
    """Use lexical evidence for short Latin text; leave weak or mixed evidence to the user."""
    words = WORDS.findall(text)
    english = 0
    foreign_words = []
    english_advantage = []
    for word in words:
        token = word.casefold()
        en = zipf_frequency(token, "en")
        other = max(zipf_frequency(token, language) for language in COMPARISON_LANGUAGES)
        english_advantage.append(en - other)
        if en >= 4 and en - other >= 0.6:
            english += 1
        elif other >= 4 and other - en >= 1:
            foreign_words.append(token)

    # A missing apostrophe in a first-person opening is common in learner text.
    # The next word can be a name absent from the English frequency list. Keep
    # other foreign lexical evidence, so a phrase such as "im Haus" is blocked.
    first_person_opening = (len(words) >= 2 and words[0].casefold() in {"im", "i'm"})
    if first_person_opening or english:
        foreign_words = [word for word in foreign_words if word != "im"]
    greeting = (len(words) >= 2 and words[0].casefold() in {"hi", "hello", "hey"}
                and words[1].casefold() in {"im", "i'm"})
    if greeting:
        foreign_words = [word for word in foreign_words if word != "im"]
    foreign = len(foreign_words)
    pronoun = any(word == "I" or word.casefold() == "i'm" for word in words)
    typed_pronoun = english and any(word.casefold() == "im" for word in words)
    short_english = (len(words) == 1 and words[0].casefold() in {"hi", "hello", "hey"})
    short_clause = (len(words) >= 2 and words[0] == "I"
                    and words[1].casefold() in {"am", "was", "have", "can", "will", "do"})
    if foreign and english:
        return "confirm_foreign"
    if foreign >= 2 and not english:
        return "reject"
    if (first_person_opening and not foreign
            and all(advantage >= -1 for advantage in english_advantage[1:])):
        return "accept"
    # A distinctive English interjection or imperative is useful even if a
    # statistical detector assigns a tiny, unstable lead to another language.
    if len(words) == 1 and english and english_advantage[0] >= 1.2:
        return "accept"
    if (english >= 2 or (english and (pronoun or typed_pronoun))
            or greeting or short_english or short_clause) and not foreign:
        return "accept"
    language, margin = language_evidence(text)
    if language == Language.ENGLISH and margin >= MARGIN and not foreign:
        return "accept"
    if language != Language.ENGLISH and margin >= MARGIN and not english:
        return "reject"
    if foreign:
        return "confirm_foreign"
    return "confirm"


def validate(text, mode):
    """Вернуть фрагменты и подсказку. Подтверждение возможно только для сомнительного языка."""
    prompt = "Введите одно английское предложение." if mode == SENTENCE else "Введите английский текст."
    text = text.strip()
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return [], prompt
    if any("LATIN" not in unicodedata.name(char, "") for char in letters):
        return [], ("Введите предложение на английском языке." if mode == SENTENCE
                    else "Введите текст на английском языке.")

    segments = pysbd.Segmenter(language="en", clean=False).segment(text)
    sentences = [item.strip() for item in segments]
    if not sentences or any(not any(c.isalpha() for c in item) for item in sentences):
        return [], prompt
    if mode == SENTENCE and len(sentences) != 1:
        return [], "Выберите одно предложение и отправьте его отдельно."
    if mode == TEXT and len(sentences) < 2:
        return [], "Для одного предложения выберите режим «Предложение»."

    decision = language_decision(text)
    if decision == "reject":
        return [], ("Введите предложение на английском языке." if mode == SENTENCE
                    else "Введите текст на английском языке.")
    if mode == TEXT:
        for item in sentences:
            item_decision = language_decision(item)
            if item_decision == "reject":
                return [], "Введите текст на английском языке."
            if item_decision == "confirm_foreign":
                decision = "confirm"
    return sentences, LANGUAGE_HINT if decision.startswith("confirm") else None


def assess(text, mode, confirmed=False):
    started = time.perf_counter()
    version = "unavailable"
    status = "error"
    try:
        sentences, hint = validate(text, mode)
        if hint and (not sentences or not confirmed):
            status = "language_confirmation" if sentences else "invalid_input"
            return [], hint, bool(sentences)
        info = MODEL_PATH.stat()
        model = load_model((MODEL_PATH.name, info.st_mtime_ns, info.st_size))
        version = f"{model['config']['variant']}:{info.st_mtime_ns}:{info.st_size}"
        if "threshold_models" in model:
            labels, ranges = predict_joint(model, sentences, with_details=True)
            predictions = ranges if mode == SENTENCE else [(level, level) for level in labels]
        else:
            predictions = [(level, level) for level in predict_bundle(model, sentences)]
        rows = []
        for sentence, (low, high) in zip(sentences, predictions, strict=True):
            if low not in range(1, 7) or high not in (low, low + 1) or high > 6:
                raise ValueError("Invalid CEFR level")
            level = LEVELS[int(low) - 1]
            if high != low:
                level += "–" + LEVELS[int(high) - 1]
            rows.append((sentence, level))
        status = "success"
        return rows, None, False
    except Exception as error:
        # Не выводим текст запроса и не возвращаем частичные результаты.
        LOGGER.error("CEFR analysis error_type=%s", type(error).__name__)
        return [], MODEL_ERROR, False
    finally:
        LOGGER.info("CEFR analysis mode=%s duration_ms=%.1f model_version=%s status=%s",
                    mode, (time.perf_counter() - started) * 1000, version, status)


def text_level(rows):
    """Close adjacent counts affect the final summary, never sentence labels."""
    numbers = sorted(LEVELS.index(level) for _, level in rows)
    if not numbers:
        raise ValueError("Empty result")
    counts = Counter(numbers)
    best = sorted(range(6), key=lambda k: (-counts[k], k))[:2]
    low, high = sorted(best)
    if (high == low + 1 and counts[low] and counts[high]
            and abs(counts[low] - counts[high]) / len(numbers) <= .10 + 1e-12
            and (counts[low] + counts[high]) / len(numbers) >= .5):
        return f"{LEVELS[low]}–{LEVELS[high]}"
    left = LEVELS[numbers[(len(numbers) - 1) // 2]]
    right = LEVELS[numbers[len(numbers) // 2]]
    return left if left == right else f"{left}–{right}"


def add_history(state, text, mode, rows):
    record = {"text": text, "mode": mode, "time": datetime.now().astimezone(),
              "rows": tuple(rows)}
    state["history"] = [record, *state.get("history", [])][:HISTORY_LIMIT]


def reopen_history(record):
    state = st.session_state
    state["mode"] = record["mode"]
    state["input"] = record["text"]
    state["request"] = (record["mode"], record["text"])
    state["result"] = (list(record["rows"]), None, False)


def render_styles():
    st.markdown(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>",
                unsafe_allow_html=True)


def section_label(number, title):
    st.markdown(f'<p class="section-label"><span>{number}</span> / {title}</p>',
                unsafe_allow_html=True)


def show_history(state):
    st.divider()
    section_label("03", "АРХИВ СЕАНСА")
    st.subheader("История анализа")
    st.caption("Хранится только в текущей сессии приложения и исчезнет после её окончания. До 20 записей.")
    history = state.get("history", [])
    if not history:
        st.markdown('<div class="empty-history">Здесь появятся ваши последние результаты. '
                    'К ним можно вернуться в течение этого сеанса.</div>',
                    unsafe_allow_html=True)
        return
    if st.button("Очистить историю", key="clear_history"):
        state["history"] = []
        st.rerun()
    for index, record in enumerate(history):
        summary = (record["rows"][0][1] if record["mode"] == SENTENCE
                   else text_level(record["rows"]))
        when = record["time"].strftime("%d.%m.%Y %H:%M:%S %Z")
        with st.expander(f"{when} · {record['mode']} · {summary}"):
            st.text(record["text"])
            st.write(f"Результат: {summary}")
            if record["mode"] == TEXT:
                st.dataframe(pd.DataFrame(record["rows"],
                                          columns=["Предложение", "Предполагаемый уровень"]),
                             hide_index=True)
            st.button("Открыть", key=f"history_open_{index}",
                      on_click=reopen_history, args=(record,))


def show_results(rows, mode):
    section_label("02", "РЕЗУЛЬТАТ")
    level = rows[0][1] if mode == SENTENCE else text_level(rows)
    heading = "Предполагаемый уровень" if mode == SENTENCE else "Ориентировочный уровень текста"
    st.markdown(
        f'<div class="result-card"><div class="result-copy">'
        f'<span class="result-kicker">ВАШ РЕЗУЛЬТАТ · CEFR</span>'
        f'<h2>{heading}</h2><p>Оценка поможет понять сложность английского материала.</p>'
        f'</div><div class="result-level" aria-label="Уровень {level}">{level}</div></div>',
        unsafe_allow_html=True,
    )
    if "–" in level:
        st.caption("Диапазон отражает неоднозначность итоговой оценки.")
    if mode == SENTENCE:
        return
    st.caption("Сводка по уровням предложений. При близком числе двух соседних уровней "
               "показывается диапазон, в остальных случаях — медиана. "
               "Как самостоятельная оценка CEFR всего текста пока не проверена.")
    st.subheader("Предполагаемые уровни предложений")
    st.dataframe(pd.DataFrame(rows, columns=["Предложение", "Предполагаемый уровень"]),
                 hide_index=True, width="stretch")
    st.subheader(f"Распределение по {len(rows)} предложениям")
    counts = Counter(level for _, level in rows)
    st.bar_chart(pd.Series({level: counts[level] for level in LEVELS}, name="Предложения"),
                 color="#315e49")
    st.write(" · ".join(f"{level}: {counts[level]}" for level in LEVELS))
    st.caption("Распределение предполагаемых уровней предложений с учётом повторов.")


def main():
    st.set_page_config(page_title="Лист · Уровень английского текста", page_icon="📖",
                       layout="wide", initial_sidebar_state="collapsed")
    render_styles()
    st.markdown(
        '<div class="masthead"><div class="brand-mark" aria-label="Лист">Aa</div>'
        '<div class="brand-name">ЛИСТ <span>·</span> ЯЗЫКОВАЯ МАСТЕРСКАЯ</div>'
        '<div class="masthead-note">ЧТЕНИЕ / CEFR A1—C2</div></div>'
        '<div class="hero"><p class="hero-overline">СЛОЖНОСТЬ АНГЛИЙСКОГО ЯЗЫКА</p>'
        '<h1>У текста есть<br><em>свой уровень.</em></h1>'
        '<p class="hero-copy">Оцените английское предложение или отрывок, '
        'и узнайте его предполагаемую сложность.</p></div>'
        '<div class="hero-rule"><span>01 &nbsp; Введите текст</span>'
        '<span>02 &nbsp; Посмотрите оценку</span>'
        '<span>03 &nbsp; Вернитесь к истории</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        section_label("01", "РАБОЧИЙ ЛИСТ")
        st.subheader("Текст для анализа")
        mode = st.radio("Режим", [SENTENCE, TEXT], horizontal=True, key="mode")
        label = ("Одно английское предложение" if mode == SENTENCE
                 else "Английский текст (от двух предложений)")
        placeholder = ("I left my notebook on the bus yesterday." if mode == SENTENCE
                       else "I left my notebook on the bus yesterday. I called the driver.")
        text = st.text_area(label, key="input", placeholder=placeholder, height=160)
        st.caption("Модель даёт ориентир, особенно на крайних уровнях A1 и C2. "
                   "Используйте результат как ориентир при чтении и изучении языка.")
    current = (mode, text)
    state = st.session_state
    if state.get("request") != current:
        state.pop("result", None)
        state.pop("request", None)
    model_available = MODEL_PATH.is_file()
    if not model_available:
        state.pop("result", None)
        state.pop("request", None)
        LOGGER.error("CEFR analysis mode=%s duration_ms=0.0 model_version=unavailable "
                     "status=error error_type=MissingModelFile", mode)
        st.error(
            "Нет файла совместной модели models/local/joint.joblib. Восстановите свой подготовленный "
            "файл или выполните шаги из docs/JOINT_CEFR.md, затем обновите страницу."
        )
    if model_available and st.button("Определить уровень", type="primary",
                                     width="stretch"):
        state.request = current
        with st.spinner("Читаем и оцениваем…"):
            state.result = assess(text, mode)
        if state.result[0]:
            add_history(state, text, mode, state.result[0])
    if "result" in state:
        rows, hint, confirm = state.result
        if confirm:
            st.warning(hint)
            if st.button("Это английский — продолжить", key="confirm_language"):
                with st.spinner("Читаем и оцениваем…"):
                    state.result = assess(text, mode, confirmed=True)
                if state.result[0]:
                    add_history(state, text, mode, state.result[0])
                st.rerun()
        elif hint:
            st.error(hint)
        else:
            show_results(rows, mode)
    show_history(state)


if __name__ == "__main__":
    main()
