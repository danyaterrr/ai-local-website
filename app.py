"""Локальный интерфейс CEFR для одного предложения или отрывка."""

import hashlib
import io
import logging
import sys
import unicodedata
from collections import Counter

import joblib
import pandas as pd
import pysbd
import streamlit as st
from lingua import Language, LanguageDetectorBuilder

from cefr import JOINT_PATH, LEVELS, MODEL_PATH, predict_bundle

if "--joint" in sys.argv[1:]:
    MODEL_PATH = JOINT_PATH

SENTENCE = "Предложение"
TEXT = "Текст"
LANGUAGE_HINT = "Не удалось уверенно определить язык. Проверьте, что текст на английском."
MODEL_ERROR = "Не удалось оценить предложение. Попробуйте ещё раз."
MARGIN = 0.10


@st.cache_resource
def detector():
    return LanguageDetectorBuilder.from_all_languages().build()


@st.cache_resource
def load_model(file_version):
    # Загружаем только локальный файл, созданный командой обучения проекта.
    content = MODEL_PATH.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    bundle = joblib.load(io.BytesIO(content))
    logging.getLogger("streamlit").info(
        "CEFR: %s, file version %s, SHA-256 %s", bundle["config"], file_version, digest
    )
    return bundle


def language_evidence(text):
    scores = detector().compute_language_confidence_values(text)
    return scores[0].language, scores[0].value - scores[1].value


def validate(text, mode):
    """Вернуть фрагменты и подсказку. Подтверждение возможно только для сомнительного языка."""
    prompt = "Введите одно английское предложение." if mode == SENTENCE else "Введите английский текст."
    text = text.strip()
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return [], prompt
    if any("LATIN" not in unicodedata.name(char, "") for char in letters):
        return [], "Введите предложение на английском языке." if mode == SENTENCE else prompt

    segments = pysbd.Segmenter(language="en", clean=False).segment(text)
    sentences = [item.strip() for item in segments]
    if not sentences or any(not any(c.isalpha() for c in item) for item in sentences):
        return [], prompt
    if mode == SENTENCE and len(sentences) != 1:
        return [], "Выберите одно предложение и отправьте его отдельно."
    if mode == TEXT and len(sentences) < 2:
        return [], "Для одного предложения выберите режим «Предложение»."

    language, margin = language_evidence(text)
    if language != Language.ENGLISH or margin < MARGIN:
        return sentences, LANGUAGE_HINT
    if mode == TEXT:
        for item in sentences:
            language, margin = language_evidence(item)
            if language != Language.ENGLISH and margin >= MARGIN:
                return sentences, LANGUAGE_HINT
    return sentences, None


def assess(text, mode, confirmed=False):
    sentences, hint = validate(text, mode)
    if hint and (not sentences or not confirmed):
        return [], hint, bool(sentences)

    try:
        info = MODEL_PATH.stat()
        model = load_model((MODEL_PATH.name, info.st_mtime_ns, info.st_size))
        predictions = predict_bundle(model, sentences)
        rows = []
        for sentence, level in zip(sentences, predictions, strict=True):
            if level not in range(1, len(LEVELS) + 1):
                raise ValueError("Invalid CEFR level")
            rows.append((sentence, LEVELS[int(level) - 1]))
        return rows, None, False
    except Exception as error:
        # Не выводим текст запроса и не возвращаем частичные результаты.
        logging.getLogger("streamlit").error("CEFR: %s", type(error).__name__)
        return [], MODEL_ERROR, False


def show_results(rows):
    if len(rows) == 1:
        st.subheader(f"Предполагаемый уровень: {rows[0][1]}")
        return
    st.subheader("Уровни предложений")
    st.dataframe(pd.DataFrame(rows, columns=["Предложение", "Уровень"]), hide_index=True)
    st.subheader(f"Распределение по {len(rows)} предложениям")
    counts = Counter(level for _, level in rows)
    st.bar_chart(pd.Series({level: counts[level] for level in LEVELS}, name="Предложения"))
    st.write(" · ".join(f"{level}: {counts[level]}" for level in LEVELS))
    st.caption("Число предложений каждого уровня. Сводка не определяет уровень CEFR всего текста.")


def main():
    st.set_page_config(page_title="Сложность английского текста", page_icon="📖")
    st.title("Сложность английского текста")
    st.info(
        "Пилотная модель может ошибаться, особенно на крайних уровнях A1 и C2. "
        "Проверяйте подсказки самостоятельно."
    )
    mode = st.radio("Режим", [SENTENCE, TEXT], horizontal=True)
    label = "Английское предложение" if mode == SENTENCE else "Английский текст"
    text = st.text_area(label, key="input", placeholder="I left my notebook on the bus yesterday.")
    current = (mode, text)
    state = st.session_state
    if state.get("request") != current:
        state.pop("result", None)
    if not MODEL_PATH.is_file():
        if MODEL_PATH == JOINT_PATH:
            st.error("Файл joint.joblib отсутствует. Выполните шаги обучения из docs/JOINT_CEFR.md.")
        else:
            st.error("Файл модели отсутствует. Запустите train_selected_ridge.py по инструкции в README.")
        return
    if st.button("Оценить", type="primary"):
        state.request = current
        state.result = assess(text, mode)
    if "result" not in state:
        return
    rows, hint, confirm = state.result
    if confirm:
        st.warning(hint)
        if st.button("Подтверждаю, что текст на английском"):
            state.result = assess(text, mode, confirmed=True)
            st.rerun()
    elif hint:
        st.error(hint)
    else:
        show_results(rows)


if __name__ == "__main__":
    main()
